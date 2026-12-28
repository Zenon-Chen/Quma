#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Quma-5800H — Exact Full-Vocab PPL, KL Divergence, JSD, Top-1/Top-5 & Logit Cosine Evaluator
Reads binary .qlog files emitted by `quma-cli --eval-ppl <file> --dump-logits <out.qlog>`.

Binary .qlog V1 layout (exact match to QumaEngine::eval_ppl):
  Header (32 B):
    magic[8]    = b"QMLG0001"
    n_scored    = uint32
    vocab_size  = uint32
    dtype       = uint32 (1 = FP16, 0 = FP32)
    reserved0   = uint32
    mean_nll    = float64 (exact FP32-computed mean NLL from quma-cli)
  Payload:
    target_tokens[n_scored]            : int32
    logits[n_scored, vocab_size]       : float16 (if dtype==1) or float32 (if dtype==0)
"""
import argparse, math, os, struct, sys, tempfile
import numpy as np

QLOG_MAGIC = b"QMLG0001"

def read_qlog(path: str):
    with open(path, "rb") as f:
        hdr = f.read(32)
        if len(hdr) != 32:
            raise ValueError(f"Truncated .qlog header in {path}")
        magic, n_scored, vocab_size, dtype, _r0, mean_nll = struct.unpack("<8s4Id", hdr)
        if magic != QLOG_MAGIC:
            raise ValueError(f"Bad .qlog magic in {path}: {magic!r}")
        targets = np.frombuffer(f.read(n_scored * 4), dtype=np.int32).copy()
        np_dt = np.float16 if dtype == 1 else np.float32
        item_b = 2 if dtype == 1 else 4
        raw = f.read(n_scored * vocab_size * item_b)
        if len(raw) != n_scored * vocab_size * item_b:
            raise ValueError(f"Truncated logits payload in {path}: got {len(raw)}")
        logits = np.frombuffer(raw, dtype=np_dt).reshape(n_scored, vocab_size)
    return {
        "n_scored": n_scored,
        "vocab_size": vocab_size,
        "dtype": dtype,
        "hdr_mean_nll": mean_nll,
        "targets": targets,
        "logits": logits,
    }

def _log_softmax_f64(row: np.ndarray) -> np.ndarray:
    x = row.astype(np.float64, copy=False)
    m = float(np.max(x))
    z = x - m
    lse = m + math.log(float(np.sum(np.exp(z))))
    return x - lse

def evaluate_pair(ref: dict, cand: dict):
    assert ref["n_scored"] == cand["n_scored"], "n_scored mismatch"
    assert ref["vocab_size"] == cand["vocab_size"], "vocab_size mismatch"
    assert np.array_equal(ref["targets"], cand["targets"]), "target token sequence mismatch"

    T = ref["n_scored"]
    V = ref["vocab_size"]
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    kl_sum = 0.0
    jsd_sum = 0.0
    top1_agree = 0
    top1_hit_cand = 0
    top5_ov_sum = 0.0
    cos_sum = 0.0

    for t in range(T):
        r_row = ref["logits"][t].astype(np.float64)
        c_row = cand["logits"][t].astype(np.float64)
        tgt = int(ref["targets"][t])

        r_lsm = _log_softmax_f64(r_row)
        c_lsm = _log_softmax_f64(c_row)
        p_ref = np.exp(r_lsm)
        p_cnd = np.exp(c_lsm)

        ref_nll_sum += -float(r_lsm[tgt])
        cand_nll_sum += -float(c_lsm[tgt])

        # Exact forward KL(P_ref || P_cand) = sum P_ref * (log P_ref - log P_cand)
        kl = float(np.sum(p_ref * (r_lsm - c_lsm)))
        kl_sum += max(0.0, kl)

        # Exact JSD(P_ref, P_cand)
        m_prob = 0.5 * (p_ref + p_cnd)
        log_m = np.log(np.maximum(m_prob, 1e-300))
        jsd = 0.5 * float(np.sum(p_ref * (r_lsm - log_m))) + 0.5 * float(np.sum(p_cnd * (c_lsm - log_m)))
        jsd_sum += max(0.0, jsd)

        r_arg = int(np.argmax(r_row))
        c_arg = int(np.argmax(c_row))
        if r_arg == c_arg:
            top1_agree += 1
        if c_arg == tgt:
            top1_hit_cand += 1

        k = min(5, V)
        r_t5 = set(np.argpartition(r_row, V - k)[V - k:].tolist())
        c_t5 = set(np.argpartition(c_row, V - k)[V - k:].tolist())
        top5_ov_sum += len(r_t5 & c_t5) / float(k)

        rc = r_row - np.mean(r_row)
        cc = c_row - np.mean(c_row)
        nr = float(np.linalg.norm(rc))
        nc = float(np.linalg.norm(cc))
        cos_sum += float(np.dot(rc, cc) / (nr * nc)) if (nr > 0.0 and nc > 0.0) else 1.0

    ref_ppl  = math.exp(ref["hdr_mean_nll"]) if ref["hdr_mean_nll"] > 0.0 else math.exp(ref_nll_sum / T)
    cand_ppl = math.exp(cand["hdr_mean_nll"]) if cand["hdr_mean_nll"] > 0.0 else math.exp(cand_nll_sum / T)
    return {
        "T": T,
        "V": V,
        "ref_ppl": ref_ppl,
        "cand_ppl": cand_ppl,
        "delta_ppl": cand_ppl - ref_ppl,
        "kl_nats": kl_sum / T,
        "jsd_nats": jsd_sum / T,
        "top1_agree_pct": 100.0 * top1_agree / T,
        "top1_acc_pct": 100.0 * top1_hit_cand / T,
        "top5_overlap_pct": 100.0 * top5_ov_sum / T,
        "logit_cos": cos_sum / T,
    }

def run_self_test():
    rng = np.random.default_rng(42)
    T, V = 16, 1024
    targets = rng.integers(0, V, size=T, dtype=np.int32)
    ref_l = rng.standard_normal((T, V)).astype(np.float32) * 2.0
    for t in range(T):
        ref_l[t, targets[t]] += 3.0
    noisy_l = ref_l + rng.standard_normal((T, V)).astype(np.float32) * 0.25

    def write_qlog(path, logits, dt):
        arr = logits.astype(np.float16 if dt == 1 else np.float32)
        nll = float(np.mean([-_log_softmax_f64(logits[t])[targets[t]] for t in range(T)]))
        with open(path, "wb") as f:
            f.write(struct.pack("<8s4Id", QLOG_MAGIC, T, V, dt, 0, nll))
            f.write(targets.tobytes())
            f.write(arr.tobytes())

    with tempfile.TemporaryDirectory(prefix="quma_kl_test_") as td:
        p_ref = os.path.join(td, "ref.qlog")
        p_eq  = os.path.join(td, "eq.qlog")
        p_ns  = os.path.join(td, "noisy.qlog")
        write_qlog(p_ref, ref_l, 0)
        write_qlog(p_eq,  ref_l, 0)
        write_qlog(p_ns,  noisy_l, 1)

        r = read_qlog(p_ref)
        m_eq = evaluate_pair(r, read_qlog(p_eq))
        assert m_eq["kl_nats"] < 1e-12 and m_eq["top1_agree_pct"] == 100.0 and abs(m_eq["logit_cos"] - 1.0) < 1e-12, m_eq
        m_ns = evaluate_pair(r, read_qlog(p_ns))
        assert m_ns["kl_nats"] > 0.0 and m_ns["kl_nats"] < 0.2 and m_ns["logit_cos"] > 0.98, m_ns
        print(f"[PASS] eval_kl_ppl.py self-test: identical=(KL={m_eq['kl_nats']:.2e}, Top1={m_eq['top1_agree_pct']:.1f}%, Cos={m_eq['logit_cos']:.6f}) | "
              f"noisy=(KL={m_ns['kl_nats']:.4f}, JSD={m_ns['jsd_nats']:.4f}, Top1={m_ns['top1_agree_pct']:.1f}%, Top5={m_ns['top5_overlap_pct']:.1f}%, Cos={m_ns['logit_cos']:.5f})")

def main():
    ap = argparse.ArgumentParser(description="Evaluate exact PPL, KL divergence, Top-1/Top-5 & Logit Cosine from .qlog files")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ref", help="Reference .qlog file (e.g. BF16 or Large W4G64)")
    ap.add_argument("--ref-name", default="Ref")
    ap.add_argument("--cand", action="append", default=[], help="Candidate as NAME=path.qlog (repeatable)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.ref or not args.cand:
        ap.error("Provide --ref <ref.qlog> and at least one --cand NAME=path.qlog (or --self-test)")

    ref = read_qlog(args.ref)
    ref_ppl = math.exp(ref["hdr_mean_nll"]) if ref["hdr_mean_nll"] > 0.0 else evaluate_pair(ref, ref)["ref_ppl"]
    print(f"Reference [{args.ref_name}]: T={ref['n_scored']} scored tokens, V={ref['vocab_size']}, PPL={ref_ppl:.4f}")
    print("| Candidate | PPL | dPPL | KL(Ref||Cand) | JSD | Top-1 Agree | Top-5 Overlap | Logit Cos | Top-1 Acc |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in args.cand:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            name, path = os.path.basename(item), item
        m = evaluate_pair(ref, read_qlog(path))
        print(f"| {name} | {m['cand_ppl']:.4f} | {m['delta_ppl']:+.4f} | {m['kl_nats']:.5f} | {m['jsd_nats']:.5f} | "
              f"{m['top1_agree_pct']:.2f}% | {m['top5_overlap_pct']:.2f}% | {m['logit_cos']:.5f} | {m['top1_acc_pct']:.2f}% |")

if __name__ == "__main__":
    main()
