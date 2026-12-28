#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Quma-5800H Phase 7 — Full 5-Layer DFlash2 Numerical Parity & Precision Verifier
Runs an exact end-to-end 5-layer DFlash2 forward pass (target feature inject + 5L dynamic-conv
causal GQA + SwiGLU + output_norm + selector gate) on REAL incoai/Qwen4-35B-A3B-DFlash2 weights
comparing:
  - Exact FP32 Reference (exact dflash2.cpp / sglang DFlash2DraftModel equations)
  - Quma-KFD Native F16 (--fmt f16: FP16 weights, FP32 acts, FP16 KV)
  - Quma-KFD W8A16_G32  (--fmt w8g32: W8G32 SoA + G32 FP16 acts + FP16 KV)
  - Quma-KFD W4A16_G32  (--fmt w4g32: W4G32 SoA + G32 FP16 acts + FP16 KV)
"""
import math, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "converter"))
import quma_dflash_convert as qdc

ST_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("QUMA_DFLASH_SAFETENSORS", ""))

def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * w

def silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-xc))

def rope_neox_128(x: np.ndarray, positions: np.ndarray, theta: float = 1e7) -> np.ndarray:
    # x: [T, H, 128]
    pair = np.arange(64, dtype=np.float32)
    freq = 1.0 / (theta ** ((pair * 2.0) / 128.0))
    ang = positions[:, None].astype(np.float32) * freq[None, :]  # [T, 64]
    cs = np.cos(ang)[:, None, :]
    sn = np.sin(ang)[:, None, :]
    xa, xb = x[..., :64], x[..., 64:]
    return np.concatenate([xa * cs - xb * sn, xa * sn + xb * cs], axis=-1)

def dyn_conv2(hidden: np.ndarray, dyn: np.ndarray, base: np.ndarray, side: int) -> np.ndarray:
    # hidden: [B, 2048], dyn: [B, 512], base: [2, 2, 2048]
    B = hidden.shape[0]
    w0 = np.repeat(dyn[:, side * 256 + 0 * 128 : side * 256 + 1 * 128], 16, axis=1) + base[side, 0][None, :]
    w1 = np.repeat(dyn[:, side * 256 + 1 * 128 : side * 256 + 2 * 128], 16, axis=1) + base[side, 1][None, :]
    v_prev = np.zeros_like(hidden)
    if B > 1:
        v_prev[1:] = hidden[:-1]
    return w0 * hidden + w1 * v_prev

def quant_act_g32(x: np.ndarray) -> np.ndarray:
    # Exact match to quant_g32_sub32 in kernels/quma_core_ops.hip
    orig = x.shape
    g = x.reshape(-1, 32)
    am = np.max(np.abs(g), axis=1, keepdims=True)
    inv = np.where(am > 0.0, 1.0 / np.where(am > 0.0, am, 1.0), 0.0)
    xf16 = (g * inv).astype(np.float16).astype(np.float32)
    return (xf16 * am).reshape(orig)

def make_mat_op(w_f32: np.ndarray, mode: str):
    if mode == "fp32":
        w = w_f32
        return lambda x: x @ w.T
    if mode == "f16":
        w = w_f32.astype(np.float16).astype(np.float32)
        return lambda x: x @ w.T
    if mode == "w8g32":
        qs, sc = qdc.pack_w8a16_g32_soa(w_f32)
        w = qdc.unpack_w8a16_g32_soa_ref(qs, sc, w_f32.shape[0], w_f32.shape[1])
        return lambda x: quant_act_g32(x) @ w.T
    if mode == "w4g32":
        qs, sc = qdc.pack_w4a16_g32_soa(w_f32)
        w = qdc.unpack_w4a16_g32_soa_ref(qs, sc, w_f32.shape[0], w_f32.shape[1])
        return lambda x: quant_act_g32(x) @ w.T
    raise ValueError(mode)

def run_dflash2_forward(st, taps_ctx: np.ndarray, block_emb: np.ndarray, mode: str, swa: int = 2048):
    # mode controls heavy projections:
    #   f16 / w8g32 / w4g32: homogeneous
    #   f16_attn_w8_mlp / f16_attn_w4_mlp: F16 for fc/qkv/o and W8G32/W4G32 for ffn_gu/ffn_down
    if mode == "f16_attn_w8_mlp":
        attn_mode, mlp_mode = "f16", "w8g32"
    elif mode == "f16_attn_w4_mlp":
        attn_mode, mlp_mode = "f16", "w4g32"
    else:
        attn_mode, mlp_mode = mode, mode
    ctrl_f16 = (mode != "fp32")
    kv_f16   = (mode != "fp32")
    n_ctx = taps_ctx.shape[0]
    B     = block_emb.shape[0]

    # 1. Inject target features: fc -> hidden_norm
    fc_op = make_mat_op(st.read_f32("fc.weight"), attn_mode)
    inj_h = rms_norm(fc_op(taps_ctx), st.read_f32("hidden_norm.weight"))

    cur = block_emb.copy()
    ctx_pos = np.arange(n_ctx, dtype=np.int32)
    blk_pos = np.arange(n_ctx, n_ctx + B, dtype=np.int32)

    for L in range(5):
        p = f"layers.{L}."
        # Load layer tensors
        an_w  = st.read_f32(p + "input_layernorm.weight")
        ac_b  = st.read_f32(p + "attention_conv.base_kernel")
        ac_p  = st.read_f32(p + "attention_conv.kernel_projection.weight")
        if ctrl_f16: ac_p = ac_p.astype(np.float16).astype(np.float32)
        qn_w  = st.read_f32(p + "self_attn.q_norm.weight")
        kn_w  = st.read_f32(p + "self_attn.k_norm.weight")
        wqkv  = np.concatenate([
            st.read_f32(p + "self_attn.q_proj.weight"),
            st.read_f32(p + "self_attn.k_proj.weight"),
            st.read_f32(p + "self_attn.v_proj.weight"),
        ], axis=0)
        qkv_op = make_mat_op(wqkv, attn_mode)
        kv_op  = make_mat_op(wqkv[2048:], attn_mode)
        o_op   = make_mat_op(st.read_f32(p + "self_attn.o_proj.weight"), attn_mode)

        # Inject KV for context tokens
        kv_ctx = kv_op(inj_h)  # [n_ctx, 512]
        k_ctx = rope_neox_128(rms_norm(kv_ctx[:, :256].reshape(n_ctx, 2, 128), kn_w), ctx_pos)
        v_ctx = kv_ctx[:, 256:].reshape(n_ctx, 2, 128)
        if kv_f16:
            k_ctx = k_ctx.astype(np.float16).astype(np.float32)
            v_ctx = v_ctx.astype(np.float16).astype(np.float32)

        # Attention block on draft tokens
        xn = rms_norm(cur, an_w)
        adyn = xn @ ac_p.T
        xc = dyn_conv2(xn, adyn, ac_b, side=0)
        qkv = qkv_op(xc)  # [B, 2560]
        q_blk = rope_neox_128(rms_norm(qkv[:, :2048].reshape(B, 16, 128), qn_w), blk_pos)
        k_blk = rope_neox_128(rms_norm(qkv[:, 2048:2304].reshape(B, 2, 128), kn_w), blk_pos)
        v_blk = qkv[:, 2304:].reshape(B, 2, 128)
        if kv_f16:
            k_blk = k_blk.astype(np.float16).astype(np.float32)
            v_blk = v_blk.astype(np.float16).astype(np.float32)

        k_all = np.concatenate([k_ctx, k_blk], axis=0)  # [n_ctx+B, 2, 128]
        v_all = np.concatenate([v_ctx, v_blk], axis=0)

        # Exact causal SWA GQA (16Q / 2KV)
        scale = 1.0 / math.sqrt(128.0)
        attn_o = np.zeros((B, 16, 128), dtype=np.float32)
        for t in range(B):
            q_pos = n_ctx + t
            kp0 = max(0, q_pos - swa + 1)
            kp1 = n_ctx + t + 1
            for qh in range(16):
                kvh = qh >> 3
                sc = (k_all[kp0:kp1, kvh, :] @ q_blk[t, qh, :]) * scale
                sc = sc - np.max(sc)
                pr = np.exp(sc)
                pr /= np.sum(pr)
                attn_o[t, qh, :] = pr @ v_all[kp0:kp1, kvh, :]
        proj_o = o_op(attn_o.reshape(B, 2048))
        cur = cur + dyn_conv2(proj_o, adyn, ac_b, side=1)

        # FFN block
        fn_w = st.read_f32(p + "post_attention_layernorm.weight")
        fc_b = st.read_f32(p + "mlp_conv.base_kernel")
        fc_p = st.read_f32(p + "mlp_conv.kernel_projection.weight")
        if ctrl_f16: fc_p = fc_p.astype(np.float16).astype(np.float32)
        gu_op = make_mat_op(np.concatenate([
            st.read_f32(p + "mlp.gate_proj.weight"),
            st.read_f32(p + "mlp.up_proj.weight"),
        ], axis=0), mlp_mode)
        dn_op = make_mat_op(st.read_f32(p + "mlp.down_proj.weight"), mlp_mode)

        fxn = rms_norm(cur, fn_w)
        fdyn = fxn @ fc_p.T
        fxc = dyn_conv2(fxn, fdyn, fc_b, side=0)
        gu = gu_op(fxc)
        mid = silu(gu[:, :6144]) * gu[:, 6144:]
        fproj = dn_op(mid)
        cur = cur + dyn_conv2(fproj, fdyn, fc_b, side=1)

    # Final output_norm on mask positions [1..B-1] + selector gate
    out_h = rms_norm(cur[1:], st.read_f32("norm.weight"))
    sh_w = st.read_f32("candidate_selector.hidden_projection.weight")
    if ctrl_f16: sh_w = sh_w.astype(np.float16).astype(np.float32)
    gate = out_h @ sh_w.T
    return out_h, gate

def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))

def main():
    if not str(ST_PATH) or not ST_PATH.is_file():
        print("SKIP: pass <dflash_model.safetensors> as argv[1] or set QUMA_DFLASH_SAFETENSORS")
        return
    st = qdc.SafetensorsDflashReader(ST_PATH, None)
    rng = np.random.default_rng(2026)
    # Realistic activation magnitudes (~0.5 RMS target taps + ~0.1 RMS token embeddings)
    taps_ctx  = (rng.standard_normal((6, 10240)) * 0.5).astype(np.float32)
    block_emb = (rng.standard_normal((6, 2048))  * 0.1).astype(np.float32)

    print("=== Phase 7 Full 5-Layer DFlash2 Numerical Parity (Real incoai/Qwen4-35B-A3B-DFlash2 Weights) ===")
    ref_h, ref_g = run_dflash2_forward(st, taps_ctx, block_emb, "fp32")
    for mode in ["f16", "f16_attn_w8_mlp", "w8g32", "f16_attn_w4_mlp", "w4g32"]:
        h, g = run_dflash2_forward(st, taps_ctx, block_emb, mode)
        sq = qdc.sqnr_db(ref_h, h)
        cs = cos_sim(ref_h, h)
        print(f"  mode={mode:15s} | 5L out_norm: SQNR={sq:6.2f} dB, cos={cs:.6f} | "
              f"sel_gate: SQNR={qdc.sqnr_db(ref_g, g):6.2f} dB, cos={cos_sim(ref_g, g):.6f}")
        if mode == "f16":
            assert sq > 55.0 and cs > 0.99999
        elif mode == "f16_attn_w8_mlp":
            assert sq > 35.0 and cs > 0.9999
        elif mode == "w8g32":
            assert sq > 25.0 and cs > 0.999
        elif mode == "f16_attn_w4_mlp":
            assert sq > 14.0 and cs > 0.98
        elif mode == "w4g32":
            assert sq > 4.0 and cs > 0.80
    print("[PASS] Full 5-layer DFlash2 numerical parity verified!")

if __name__ == "__main__":
    main()
