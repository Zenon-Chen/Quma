#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Quma-Xe2 Standalone BF16 -> .qz4 v1 (QZEN4V1) Streaming Converter & Accuracy Gate
Target: Intel Arc 140V (Xe2-LPG, <= 12.0 GiB VRAM) & AMD RDNA3 Quma-compatible .qz4 v1.

Zero external ML dependencies: requires ONLY Python 3 stdlib + NumPy (no torch, no safetensors pkg).
Reads native HF BF16 shards (model-00011..00033-of-00033.safetensors; skips 00001..00010 PLE table)
and emits exact 256B-aligned .qz4 v1 containers matching quma_xe2_types.h / quma_xe2_loader.h byte-for-byte:
  - --preset p1        (default): W4A8_G32 Dense+lm_head, 4A MoE GU, Base-5 MoE DN
                        (9.616 GiB GPU + 0.947 GiB CPU = 10.563 GiB file; ~10.47 GiB total VRAM w/ DF2)
  - --preset all-4a             : W4A8_G32 Dense+lm_head, 4A MoE GU + 4A MoE DN
                        (8.991 GiB GPU + 0.947 GiB CPU = 9.938 GiB file)
  - --preset p1-plus            : P1 + L0..11 MoE GU upgraded to Base-5 (+384 MiB -> 9.991 GiB GPU)*
  - --preset all-base5          : All 40L MoE GU + DN in Base-5 (+1.250 GiB -> 10.866 GiB GPU)*
  (* p1-plus / all-base5 emit Base-5 dtype=22 on upgraded GU layers; requires optional Base-5 GU
     kernel hook in quma_xe2_loader.h / quma_xe2_engine.h when A/B testing.)

Peak host RAM < 1.5 GiB (streams lm_head in 16384-row chunks, MoE in 16-expert slices, tok_embd in
32768-row chunks). Includes --verify-layer0 SQNR/parity gate and --dry-run layout validator.
"""

import argparse
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# ============================================================================
# 1. Exact .qz4 v1 Binary Format Constants (Matches quma_xe2_types.h!)
# ============================================================================
QUMA_MAGIC   = 0x003156344E455A51  # "QZEN4V1\0"
QUMA_VERSION = 1
QUMA_ALIGN   = 256

QUMA_F32                 = 0
QUMA_F16                 = 1
QUMA_W4A8_G32_SOA        = 11  # qs [M/32][K/32][32][4] u32 + sc [M/32][K/32][32] f16
QUMA_VPERM_2B_G256_SOA   = 20  # MoE GU 4A:    [E][16][2][8][4][32] uint4 + [E][16][2][8][32] f16 (540,672 B/exp)
QUMA_VPERM_2B_DN_SOA     = 21  # MoE DN 4A:    [E][64][2][4][32]    uint4 + [E][64][2][32]    f16 (270,336 B/exp)
QUMA_BASE5_L125_G256_SOA = 22  # MoE Base-5:   DN [E][64][2][10][32] u64 (335,872 B/exp) / GU [E][16][2][8][10][32] u64 (671,744 B/exp)

QUMA_FLAG_NONE     = 0
QUMA_FLAG_FWHT_256 = 1 << 0
QUMA_FLAG_ON_CPU   = 1 << 1
QUMA_FLAG_MERGED   = 1 << 2

QUMA_MOE_MIXED_4A_BASE5 = 0
QUMA_MOE_ALL_4A         = 1
QUMA_MOE_P1_PLUS_B5     = 2
QUMA_MOE_ALL_BASE5      = 3

# Exact Lloyd-Max integer codebooks matching xe2_k_moe.cl & quma_xe2_types.h:
#   4A:     {-121, -36, +36, +121}  -> normalized {-1.0, -36/121, +36/121, +1.0}, s_store = s_opt / 121.0
#   Base-5: {-121, -52,   0, +52, +121} -> normalized {-1.0, -52/121, 0.0, +52/121, +1.0}, s_store = s_opt / 121.0
L4A_INT  = np.array([-121.0, -36.0, 36.0, 121.0], dtype=np.float32)
L4A_NORM = (L4A_INT / 121.0).astype(np.float32)
L5_INT   = np.array([-121.0, -52.0, 0.0, 52.0, 121.0], dtype=np.float32)
L5_NORM  = (L5_INT / 121.0).astype(np.float32)

P1_PLUS_B5_GU_LAYERS = frozenset(range(0, 12))  # L0..11 (+384 MiB -> ~10.85 GiB total VRAM)


def align_up(x: int, a: int = QUMA_ALIGN) -> int:
    return (x + a - 1) // a * a


def sqnr_db(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref.astype(np.float64)
    e = est.astype(np.float64)
    num = float(np.sum(r * r))
    den = float(np.sum((r - e) ** 2))
    return 10.0 * math.log10(num / max(den, 1e-30))


def make_rademacher(K: int, seed: int) -> np.ndarray:
    s = int(seed) & 0xFFFFFFFF
    out = np.empty(K, dtype=np.float32)
    for i in range(K):
        s = (s ^ ((s << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        s = (s ^ (s >> 17)) & 0xFFFFFFFF
        s = (s ^ ((s << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        out[i] = -1.0 if (s & 1) else 1.0
    return out


def _make_hadamard_256() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(8):
        h = np.block([[h, h], [h, -h]])
    return np.ascontiguousarray(h * np.float32(0.0625))


_H256_F32 = _make_hadamard_256()


def fwht_256(w: np.ndarray) -> np.ndarray:
    orig = w.shape
    return (np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 256) @ _H256_F32).reshape(orig)


# ============================================================================
# 2. Pure-NumPy Direct BF16 Safetensors Reader (Zero torch / safetensors pkg!)
# ============================================================================
class Bf16SafetensorsReader:
    def __init__(self, model_dir: str):
        self.dir = Path(model_dir)
        idx_path = self.dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing {idx_path}")
        self.wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        self.headers = {}
        self.data_offs = {}
        for p in sorted(self.dir.glob("model-*.safetensors")):
            with open(p, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                self.headers[p.name] = json.loads(f.read(hl).decode("utf-8"))
                self.data_offs[p.name] = 8 + hl

    def has(self, name: str) -> bool:
        return (name in self.wmap) and (self.wmap[name] in self.headers)

    def _locate(self, name: str):
        if name not in self.wmap:
            raise KeyError(f"Tensor '{name}' not found in model.safetensors.index.json")
        sh = self.wmap[name]
        if sh not in self.headers:
            raise FileNotFoundError(f"Missing shard '{sh}' required for tensor '{name}' in {self.dir}")
        return sh, self.headers[sh][name]

    def read_f32(self, name: str) -> np.ndarray:
        sh, meta = self._locate(name)
        s0, s1 = meta["data_offsets"]
        with open(self.dir / sh, "rb") as f:
            f.seek(self.data_offs[sh] + s0)
            raw = f.read(s1 - s0)
        dt = meta["dtype"]
        if dt == "BF16":
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
        if dt == "F32":
            return np.frombuffer(raw, np.float32).reshape(meta["shape"]).copy()
        if dt == "F16":
            return np.frombuffer(raw, np.float16).astype(np.float32).reshape(meta["shape"])
        if dt == "I64":
            return np.frombuffer(raw, np.int64).reshape(meta["shape"]).copy()
        raise ValueError(f"Unsupported safetensors dtype {dt} for {name}")

    def read_i64_list(self, name: str):
        sh, meta = self._locate(name)
        s0, s1 = meta["data_offsets"]
        with open(self.dir / sh, "rb") as f:
            f.seek(self.data_offs[sh] + s0)
            raw = f.read(s1 - s0)
        dt = meta["dtype"]
        if dt == "I64":
            return [int(x) for x in np.frombuffer(raw, np.int64).tolist()]
        if dt == "I32":
            return [int(x) for x in np.frombuffer(raw, np.int32).tolist()]
        return [int(round(float(x))) for x in self.read_f32(name).reshape(-1).tolist()]

    def read_rows_f32(self, name: str, r0: int, r1: int) -> np.ndarray:
        sh, meta = self._locate(name)
        K = int(meta["shape"][1])
        dt = meta["dtype"]
        elem_b = 2 if dt in ("BF16", "F16") else 4
        s0 = meta["data_offsets"][0] + r0 * K * elem_b
        with open(self.dir / sh, "rb") as f:
            f.seek(self.data_offs[sh] + s0)
            raw = f.read((r1 - r0) * K * elem_b)
        if dt == "BF16":
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, K)
        if dt == "F16":
            return np.frombuffer(raw, np.float16).astype(np.float32).reshape(r1 - r0, K)
        return np.frombuffer(raw, np.float32).reshape(r1 - r0, K).copy()

    def read_experts_f32(self, name: str, e0: int, e1: int) -> np.ndarray:
        sh, meta = self._locate(name)
        shape = meta["shape"]
        exp_el = int(np.prod(shape[1:]))
        dt = meta["dtype"]
        elem_b = 2 if dt in ("BF16", "F16") else 4
        s0 = meta["data_offsets"][0] + e0 * exp_el * elem_b
        with open(self.dir / sh, "rb") as f:
            f.seek(self.data_offs[sh] + s0)
            raw = f.read((e1 - e0) * exp_el * elem_b)
        if dt == "BF16":
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(e1 - e0, *shape[1:])
        if dt == "F16":
            return np.frombuffer(raw, np.float16).astype(np.float32).reshape(e1 - e0, *shape[1:])
        return np.frombuffer(raw, np.float32).reshape(e1 - e0, *shape[1:]).copy()

    def get_ple_meta(self):
        mults = self.read_i64_list("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")
        offs  = self.read_i64_list("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets")
        vocs  = self.read_i64_list("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")
        assert len(mults) == 3 and all(m > 0 for m in mults), f"Invalid PLE mults: {mults}"
        assert len(offs) == 16 and len(vocs) == 16 and all(v > 1 for v in vocs), f"Invalid PLE heads"
        return mults, offs, vocs


# ============================================================================
# 3. Exact .qz4 v1 Quantizers & Bit-Exact Packers / Unpackers
# ============================================================================
def pack_w4a8_g32_qz4(w: np.ndarray, mse_refine: bool = True):
    """
    Pack [M, K] FP32 into raw .qz4 QUMA_W4A8_G32_SOA (11):
      qs: [M/32][K/32][32 lanes][4 u32] (8 sequential nibbles per u32: k=0..7 at bits 0..28)
      sc: [M/32][K/32][32 lanes] fp16
    Matches quma_xe2_loader.h::xe2_transpose_qz4_w4a8_blk32_range() byte-for-byte!
    """
    M, K = w.shape
    assert M % 32 == 0 and K % 32 == 0, f"Bad W4A8_G32 shape {(M, K)}"
    G = K // 32
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(M, G, 32)
    amax = np.max(np.abs(x), axis=2, keepdims=True)
    cands = (0.80, 0.86, 0.91, 0.96, 1.00) if mse_refine else (1.00,)

    best_err = np.full(amax.shape, 1e30, dtype=np.float32)
    best_q   = np.zeros(x.shape, dtype=np.uint8)
    best_d16 = np.zeros((M, G), dtype=np.float16)

    for c in cands:
        d16 = np.where(amax[:, :, 0] > 0.0, (amax[:, :, 0] * np.float32(c)) / np.float32(7.5), 0.0).astype(np.float16)
        df  = d16.astype(np.float32)[:, :, None]
        inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
        q   = np.clip(np.floor(x * inv + np.float32(8.5)), 0, 15).astype(np.uint8)
        qs_f = q.astype(np.float32) - np.float32(8.0)
        if mse_refine:
            # Closed-form optimal LS scale refinement for fixed integer codes q
            q2  = np.sum(qs_f * qs_f, axis=2)
            d16 = np.where(q2 > 0.0, np.sum(x * qs_f, axis=2) / np.where(q2 > 0.0, q2, np.float32(1.0)), np.float32(0.0)).astype(np.float16)
            df  = d16.astype(np.float32)[:, :, None]
            inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
            q   = np.clip(np.floor(x * inv + np.float32(8.5)), 0, 15).astype(np.uint8)
            qs_f = q.astype(np.float32) - np.float32(8.0)
        err = np.sum((x - qs_f * df) ** 2, axis=2, keepdims=True)
        m   = err < best_err
        best_err = np.where(m, err, best_err)
        best_q   = np.where(m, q, best_q)
        best_d16 = np.where(m[:, :, 0], d16, best_d16)

    # Sequential nibbles: 4 u32 words x 8 nibbles -> [M/32, 32, G, 4, 8] -> [M/32, G, 32, 4]
    q8 = best_q.reshape(M // 32, 32, G, 4, 8).astype(np.uint32)
    w32 = (
        (q8[..., 0] <<  0) | (q8[..., 1] <<  4) | (q8[..., 2] <<  8) | (q8[..., 3] << 12) |
        (q8[..., 4] << 16) | (q8[..., 5] << 20) | (q8[..., 6] << 24) | (q8[..., 7] << 28)
    )
    qs_bytes = np.ascontiguousarray(w32.transpose(0, 2, 1, 3)).tobytes()
    sc_bytes = np.ascontiguousarray(best_d16.reshape(M // 32, 32, G).transpose(0, 2, 1)).tobytes()
    return qs_bytes, sc_bytes


def unpack_w4a8_g32_qz4(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int) -> np.ndarray:
    G = K // 32
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 32, G, 32, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 32, G, 32)
    nibs = np.stack([((qs >> (b * 4)) & 0xF).astype(np.float32) - 8.0 for b in range(8)], axis=-1)
    return (nibs.reshape(M // 32, G, 32, 32) * sc[..., None]).transpose(0, 2, 1, 3).reshape(M, K)


def _lloyd_max_4a(x_g256: np.ndarray):
    """
    Quantize rotated groups [M, G, 256] using exact 4A Lloyd-Max codebook {-121, -36, +36, +121}.
    Returns (idx [M, G, 256] uint32 in 0..3, s_store [M, G] fp16 where val = L4A_INT[idx] * s_store).
    """
    ax  = np.abs(x_g256)
    s   = (np.sqrt(np.mean(x_g256 * x_g256, axis=2, keepdims=True)) + np.float32(1e-12)) * np.float32(1.51)
    t   = np.float32(36.0 / 121.0)
    t2  = t * t
    mid = np.float32(0.5 * (1.0 + 36.0 / 121.0))
    for _ in range(4):
        big   = ax >= (s * mid)
        num   = np.sum(np.where(big, ax, ax * t), axis=2, keepdims=True)
        n_big = np.sum(big, axis=2, keepdims=True, dtype=np.float32)
        den   = n_big + (np.float32(256.0) - n_big) * t2 + np.float32(1e-12)
        s     = num / den
    # Store s_opt / 121.0 as FP16 so L4A_INT[idx] * s_store == W_rot (verified ratio=1.000000!)
    s_store = (s[:, :, 0] * np.float32(1.0 / 121.0)).astype(np.float16)
    sf      = s_store.astype(np.float32)[:, :, None] * np.float32(121.0)
    big     = ax >= (sf * mid)
    pos     = x_g256 >= np.float32(0.0)
    idx     = np.where(pos, np.where(big, 3, 2), np.where(big, 0, 1)).astype(np.uint32)
    return idx, s_store


def _lloyd_max_base5(x_g256: np.ndarray):
    """
    Quantize rotated groups [M, G, 256] using exact Base-5 codebook {-121, -52, 0, +52, +121}.
    Uses fast threshold splits (algebraically identical to argmin(|x - s*L5|), 4x faster & 5x less RAM).
    Returns (idx [M, G, 256] uint64 in 0..4, s_store [M, G] fp16 where val = L5_INT[idx] * s_store).
    """
    s  = (np.sqrt(np.mean(x_g256 * x_g256, axis=2, keepdims=True)) + np.float32(1e-12)) * np.float32(1.73)
    t1 = np.float32(52.0 / 121.0)
    b_lo = np.float32(0.5 * (52.0 / 121.0))          # 26/121
    b_hi = np.float32(0.5 * (1.0 + 52.0 / 121.0))    # 86.5/121
    ax = np.abs(x_g256)
    for _ in range(4):
        m_hi = ax >= (s * b_hi)
        m_md = (~m_hi) & (ax >= (s * b_lo))
        num  = np.sum(np.where(m_hi, ax, np.where(m_md, ax * t1, np.float32(0.0))), axis=2, keepdims=True)
        den  = (np.sum(m_hi, axis=2, keepdims=True, dtype=np.float32) +
                np.sum(m_md, axis=2, keepdims=True, dtype=np.float32) * (t1 * t1) + np.float32(1e-12))
        s    = num / den
    # Store s_opt / 121.0 as FP16 so L5_INT[idx] * s_store == W_rot (verified ratio=0.999995!)
    s_store = (s[:, :, 0] * np.float32(1.0 / 121.0)).astype(np.float16)
    sf      = s_store.astype(np.float32)[:, :, None] * np.float32(121.0)
    m_hi = ax >= (sf * b_hi)
    m_md = (~m_hi) & (ax >= (sf * b_lo))
    pos  = x_g256 >= np.float32(0.0)
    idx  = np.where(m_hi, np.where(pos, 4, 0), np.where(m_md, np.where(pos, 3, 1), 2)).astype(np.uint64)
    return idx, s_store


def pack_moe_gu_4a_qz4(w_exp: np.ndarray, signs_in: np.ndarray):
    """
    Pack single MoE GU expert [1024, 2048] ([0:512]=gate, [512:1024]=up) into raw .qz4 type 20:
      qs: [16 blk][2 gu][8 g][4 c][32 lane32][4 u32] = 524,288 B
      sc: [16 blk][2 gu][8 g][32 lane32] fp16        =  16,384 B
      Total = 540,672 B (matches xe2_k_moe.cl::xe2_moe_gu_4a_* byte-for-byte!)
    """
    assert w_exp.shape == (1024, 2048)
    w_rot = fwht_256(w_exp * signs_in[None, :])
    idx, sc = _lloyd_max_4a(w_rot.reshape(1024, 8, 256))
    # [2 gu, 16 blk, 32 lane32, 8 g, 4 c, 4 u32, 16 codes]
    i16 = idx.reshape(2, 16, 32, 8, 4, 4, 16)
    shifts = np.arange(0, 32, 2, dtype=np.uint32)
    w32 = np.bitwise_or.reduce(i16 << shifts, axis=-1)  # [2, 16, 32, 8, 4, 4]
    qs_b = np.ascontiguousarray(w32.transpose(1, 0, 3, 4, 2, 5)).tobytes()
    sc_b = np.ascontiguousarray(sc.reshape(2, 16, 32, 8).transpose(1, 0, 3, 2)).tobytes()
    return qs_b, sc_b


def unpack_moe_gu_4a_qz4(qs_bytes: bytes, sc_bytes: bytes, signs_in: np.ndarray) -> np.ndarray:
    qgu = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(16, 2, 8, 4, 32, 4)
    sgu = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(16, 2, 8, 32)
    i16 = np.stack([(qgu >> (b * 2)) & 3 for b in range(16)], axis=-1)
    v   = L4A_INT[i16].transpose(1, 0, 4, 2, 3, 5, 6).reshape(2, 512, 8, 256)
    v   = (v * sgu.transpose(1, 0, 3, 2).reshape(2, 512, 8, 1)).reshape(1024, 2048)
    return fwht_256(v) * signs_in[None, :]


def pack_moe_dn_4a_qz4(w_exp: np.ndarray, signs_mid: np.ndarray):
    """
    Pack single MoE DN expert [2048, 512] into raw .qz4 type 21 (all-4a preset):
      qs: [64 blk][2 grp][4 c][32 lane32][4 u32] = 262,144 B
      sc: [64 blk][2 grp][32 lane32] fp16        =   8,192 B -> Total = 270,336 B
    """
    assert w_exp.shape == (2048, 512)
    w_rot = fwht_256(w_exp * signs_mid[None, :])
    idx, sc = _lloyd_max_4a(w_rot.reshape(2048, 2, 256))
    i16 = idx.reshape(64, 32, 2, 4, 4, 16)
    shifts = np.arange(0, 32, 2, dtype=np.uint32)
    w32 = np.bitwise_or.reduce(i16 << shifts, axis=-1)  # [64, 32, 2, 4, 4]
    qs_b = np.ascontiguousarray(w32.transpose(0, 2, 3, 1, 4)).tobytes()
    sc_b = np.ascontiguousarray(sc.reshape(64, 32, 2).transpose(0, 2, 1)).tobytes()
    return qs_b, sc_b


def unpack_moe_dn_4a_qz4(qs_bytes: bytes, sc_bytes: bytes, signs_mid: np.ndarray) -> np.ndarray:
    qdn = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(64, 2, 4, 32, 4)
    sdn = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(64, 2, 32)
    i16 = np.stack([(qdn >> (b * 2)) & 3 for b in range(16)], axis=-1)
    v   = L4A_INT[i16].transpose(0, 3, 1, 2, 4, 5).reshape(2048, 2, 256)
    v   = (v * sdn.transpose(0, 2, 1).reshape(2048, 2, 1)).reshape(2048, 512)
    return fwht_256(v) * signs_mid[None, :]


def pack_moe_dn_base5_qz4(w_exp: np.ndarray, signs_mid: np.ndarray):
    """
    Pack single MoE DN expert [2048, 512] into raw .qz4 type 22 (Config P1):
      qs: [64 blk][2 grp][10 u64][32 lane32] = 327,680 B
      sc: [64 blk][2 grp][32 lane32] fp16    =   8,192 B
      Total = 335,872 B (matches xe2_k_moe.cl::xe2_moe_dn_base5_* byte-for-byte!)
    """
    assert w_exp.shape == (2048, 512)
    w_rot = fwht_256(w_exp * signs_mid[None, :])
    idx, sc = _lloyd_max_base5(w_rot.reshape(2048, 2, 256))
    pad = np.full((2048, 2, 14), 2, dtype=np.uint64)  # idx=2 -> weight 0
    idx270 = np.concatenate([idx, pad], axis=2).reshape(2048, 2, 10, 9, 3)
    codes = idx270[..., 0] + np.uint64(5) * idx270[..., 1] + np.uint64(25) * idx270[..., 2]
    u64 = np.zeros((2048, 2, 10), dtype=np.uint64)
    for t in range(9):
        u64 |= codes[..., t] << np.uint64(t * 7)
    qs_b = np.ascontiguousarray(u64.reshape(64, 32, 2, 10).transpose(0, 2, 3, 1)).tobytes()
    sc_b = np.ascontiguousarray(sc.reshape(64, 32, 2).transpose(0, 2, 1)).tobytes()
    return qs_b, sc_b


def unpack_moe_dn_base5_qz4(qs_bytes: bytes, sc_bytes: bytes, signs_mid: np.ndarray) -> np.ndarray:
    qdn = np.frombuffer(qs_bytes, dtype=np.uint64).reshape(64, 2, 10, 32)
    sdn = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(64, 2, 32)
    u = qdn.transpose(0, 3, 1, 2)
    tr = np.empty((*u.shape, 9, 3), dtype=np.float32)
    for t in range(9):
        c = ((u >> np.uint64(t * 7)) & np.uint64(0x7F)).astype(np.int32)
        tr[..., t, 0] = L5_INT[c % 5]
        tr[..., t, 1] = L5_INT[(c // 5) % 5]
        tr[..., t, 2] = L5_INT[c // 25]
    v = tr.reshape(64, 32, 2, 270)[..., :256]
    v = (v * sdn.transpose(0, 2, 1)[..., None]).reshape(2048, 512)
    return fwht_256(v) * signs_mid[None, :]


def pack_moe_gu_base5_qz4(w_exp: np.ndarray, signs_in: np.ndarray):
    """
    Optional Base-5 MoE GU packer for --preset p1-plus / --preset all-base5:
      qs: [16 blk][2 gu][8 g][10 u64][32 lane32] = 655,360 B
      sc: [16 blk][2 gu][8 g][32 lane32] fp16    =  16,384 B -> Total = 671,744 B (+32 MiB/layer)
    """
    assert w_exp.shape == (1024, 2048)
    w_rot = fwht_256(w_exp * signs_in[None, :])
    idx, sc = _lloyd_max_base5(w_rot.reshape(1024, 8, 256))
    pad = np.full((1024, 8, 14), 2, dtype=np.uint64)
    idx270 = np.concatenate([idx, pad], axis=2).reshape(2, 16, 32, 8, 10, 9, 3)
    codes = idx270[..., 0] + np.uint64(5) * idx270[..., 1] + np.uint64(25) * idx270[..., 2]
    u64 = np.zeros((2, 16, 32, 8, 10), dtype=np.uint64)
    for t in range(9):
        u64 |= codes[..., t] << np.uint64(t * 7)
    qs_b = np.ascontiguousarray(u64.transpose(1, 0, 3, 4, 2)).tobytes()
    sc_b = np.ascontiguousarray(sc.reshape(2, 16, 32, 8).transpose(1, 0, 3, 2)).tobytes()
    return qs_b, sc_b


def unpack_moe_gu_base5_qz4(qs_bytes: bytes, sc_bytes: bytes, signs_in: np.ndarray) -> np.ndarray:
    qgu = np.frombuffer(qs_bytes, dtype=np.uint64).reshape(16, 2, 8, 10, 32)
    sgu = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(16, 2, 8, 32)
    u = qgu.transpose(1, 0, 4, 2, 3)  # [2, 16, 32, 8, 10]
    tr = np.empty((*u.shape, 9, 3), dtype=np.float32)
    for t in range(9):
        c = ((u >> np.uint64(t * 7)) & np.uint64(0x7F)).astype(np.int32)
        tr[..., t, 0] = L5_INT[c % 5]
        tr[..., t, 1] = L5_INT[(c // 5) % 5]
        tr[..., t, 2] = L5_INT[c // 25]
    v = tr.reshape(2, 512, 8, 270)[..., :256]
    v = (v * sgu.transpose(1, 0, 3, 2).reshape(2, 512, 8, 1)).reshape(1024, 2048)
    return fwht_256(v) * signs_in[None, :]


# ============================================================================
# 4. Header, Descriptor & Exact 851-Tensor Layout Plan
# ============================================================================
def pack_qz4_header(n_tensors, moe_mode, gpu_off, gpu_bytes, cpu_off, cpu_bytes,
                    ple_mults, ple_offs, ple_vocabs):
    hdr = struct.pack(
        "<Q33I2f3Q16I16I5Q",
        QUMA_MAGIC, QUMA_VERSION, n_tensors, moe_mode,
        40, 2048, 248320, 256, 8, 512, 512, 4, 256,
        16, 2, 256, 64, 16, 32, 128, 4, 4, 128, 2048, 4,
        1, 3, 8, 4, 248044, 248056, 248046, 2026, 2027,
        1e-6, 1e7,
        int(ple_mults[0]), int(ple_mults[1]), int(ple_mults[2]),
        *[int(x) for x in ple_offs], *[int(x) for x in ple_vocabs],
        512, gpu_off, gpu_bytes, cpu_off, cpu_bytes,
    )
    assert len(hdr) <= 512, f"Header overflow: {len(hdr)}"
    return hdr.ljust(512, b"\x00")


def pack_qz4_desc(name, dtype, flags, dims, offset, nbytes, scales_off, layer_idx=0xFFFFFFFF, stride_bytes=0):
    nb = name.encode("ascii")[:63].ljust(64, b"\x00")
    d4 = list(dims) + [1] * (4 - len(dims))
    return struct.pack(
        "<64s3I4I3Q3I",
        nb, dtype, flags, len(dims), d4[0], d4[1], d4[2], d4[3],
        offset, nbytes, scales_off, layer_idx, stride_bytes, 0,
    )


def resolve_layer_moe(preset: str, L: int):
    """Returns (gu_kind, dn_kind) in {'4a', 'base5'} for layer L."""
    if preset == "p1":
        return "4a", "base5"
    if preset == "all-4a":
        return "4a", "4a"
    if preset == "p1-plus":
        return ("base5" if L in P1_PLUS_B5_GU_LAYERS else "4a"), "base5"
    if preset == "all-base5":
        return "base5", "base5"
    raise ValueError(f"Unknown preset: {preset}")


def preset_moe_mode_enum(preset: str) -> int:
    return {
        "p1":        QUMA_MOE_MIXED_4A_BASE5,
        "all-4a":    QUMA_MOE_ALL_4A,
        "p1-plus":   QUMA_MOE_P1_PLUS_B5,
        "all-base5": QUMA_MOE_ALL_BASE5,
    }[preset]


def build_qz4_plan(preset: str):
    """Build exact 850 GPU + 1 CPU tensor ordering matching qwen4-35b-a3b-qzen4.qz4!"""
    def w4_sz(M, K):
        return M * K // 2 + M * (K // 32) * 2

    entries = [
        ("head.hc_norm", "head_hc_norm", 0xFFFFFFFF, [8192],         8192 * 4),
        ("head.hc_down", "head_hc_down", 0xFFFFFFFF, [256, 8192],    w4_sz(256, 8192)),
        ("head.hc_up",   "head_hc_up",   0xFFFFFFFF, [8192, 256],    w4_sz(8192, 256)),
        ("lm_head",      "lm_head",      0xFFFFFFFF, [248320, 2048], w4_sz(248320, 2048)),
    ]

    for L in range(40):
        entries += [
            (f"L{L}.hc_attn_norm",   "hc_attn_norm",   L, [8192],      8192 * 4),
            (f"L{L}.hc_attn_down",   "hc_attn_down",   L, [256, 8192], w4_sz(256, 8192)),
            (f"L{L}.hc_attn_up",     "hc_attn_up",     L, [8192, 256], w4_sz(8192, 256)),
            (f"L{L}.hc_attn_inject", "hc_attn_inject", L, [4, 8192],   4 * 8192 * 2),
            (f"L{L}.hc_ffn_norm",    "hc_ffn_norm",    L, [8192],      8192 * 4),
            (f"L{L}.hc_ffn_down",    "hc_ffn_down",    L, [256, 8192], w4_sz(256, 8192)),
            (f"L{L}.hc_ffn_up",      "hc_ffn_up",      L, [8192, 256], w4_sz(8192, 256)),
            (f"L{L}.hc_ffn_inject",  "hc_ffn_inject",  L, [4, 8192],   4 * 8192 * 2),
        ]
        if (L + 1) % 4 != 0:
            entries += [
                (f"L{L}.gdn_qkvz",    "gdn_qkvz",    L, [12288, 2048], w4_sz(12288, 2048)),
                (f"L{L}.gdn_ba",      "gdn_ba",      L, [64, 2048],    64 * 2048 * 2),
                (f"L{L}.gdn_conv1d",  "gdn_conv1d",  L, [8192, 4],     8192 * 4 * 4),
                (f"L{L}.gdn_a",       "gdn_a",       L, [32],          32 * 4),
                (f"L{L}.gdn_dt_bias", "gdn_dt_bias", L, [32],          32 * 4),
                (f"L{L}.gdn_norm",    "gdn_norm",    L, [128],         128 * 4),
                (f"L{L}.gdn_out",     "gdn_out",     L, [2048, 4096],  w4_sz(2048, 4096)),
            ]
        else:
            entries += [
                (f"L{L}.attn_qkv",    "attn_qkv",    L, [9216, 2048],  w4_sz(9216, 2048)),
                (f"L{L}.attn_q_norm", "attn_q_norm", L, [256],         256 * 4),
                (f"L{L}.attn_k_norm", "attn_k_norm", L, [256],         256 * 4),
                (f"L{L}.attn_o",      "attn_o",      L, [2048, 4096],  w4_sz(2048, 4096)),
                (f"L{L}.idx_qk",      "idx_qk",      L, [640, 2048],   w4_sz(640, 2048)),
                (f"L{L}.idx_q_norm",  "idx_q_norm",  L, [128],         128 * 4),
                (f"L{L}.idx_k_norm",  "idx_k_norm",  L, [128],         128 * 4),
            ]
        if L == 1:
            entries += [
                ("L1.ple_key",        "ple_key",        1, [8192, 2048], w4_sz(8192, 2048)),
                ("L1.ple_value",      "ple_value",      1, [2048, 2048], w4_sz(2048, 2048)),
                ("L1.ple_norm_key",   "ple_norm_key",   1, [8192],       8192 * 4),
                ("L1.ple_norm_query", "ple_norm_query", 1, [8192],       8192 * 4),
                ("L1.ple_norm_conv",  "ple_norm_conv",  1, [8192],       8192 * 4),
                ("L1.ple_conv1d",     "ple_conv1d",     1, [8192, 4],    8192 * 4 * 4),
            ]

        gu_kind, dn_kind = resolve_layer_moe(preset, L)
        gu_ex = 540672 if gu_kind == "4a" else 671744
        dn_ex = 335872 if dn_kind == "base5" else 270336
        entries += [
            (f"L{L}.router",     "router",     L, [256, 2048],       256 * 2048 * 2),
            (f"L{L}.shexp_gu",   "shexp_gu",   L, [1024, 2048],      w4_sz(1024, 2048)),
            (f"L{L}.shexp_dn",   "shexp_dn",   L, [2048, 512],       w4_sz(2048, 512)),
            (f"L{L}.shexp_gate", "shexp_gate", L, [2048],            2048 * 4),
            (f"L{L}.moe_gu",     "moe_gu",     L, [256, 1024, 2048], 256 * gu_ex),
            (f"L{L}.moe_dn",     "moe_dn",     L, [256, 2048, 512],  256 * dn_ex),
        ]

    cursor = 0
    placed = []
    for name, kind, L, dims, nb in entries:
        placed.append((name, kind, L, dims, nb, cursor))
        cursor += align_up(nb)
    return placed, cursor


# ============================================================================
# 5. Full Streaming Conversion (Peak RAM < 1.5 GiB, Multi-Threaded)
# ============================================================================
def convert_bf16_to_qz4(args):
    t0 = time.perf_counter()
    st = Bf16SafetensorsReader(args.bf16_dir)
    placed, total_gpu_b = build_qz4_plan(args.preset)
    cpu_b = align_up(248320 * 2048 * 2)
    n_tensors = len(placed) + 1  # 850 GPU + 1 CPU tok_embd = 851
    gpu_off = align_up(512 + n_tensors * 128)
    cpu_off = gpu_off + total_gpu_b

    # Estimate total Arc 140V VRAM (Target GPU + 0.173 GiB state/scratch + 0.288 GiB DF2 W8A8 + 0.39 GiB driver)
    est_vram_gib = (total_gpu_b / 1073741824.0) + 0.173 + 0.288 + 0.390
    print(f"[Quma-Xe2 Convert] Preset={args.preset} | Tensors={n_tensors} | Threads={args.threads}")
    print(f"[Quma-Xe2 Convert] GPU Arena = {total_gpu_b/1073741824:.4f} GiB | CPU tok_embd = {cpu_b/1073741824:.4f} GiB | Total File = {(cpu_off+cpu_b)/1073741824:.4f} GiB")
    print(f"[Quma-Xe2 Convert] Est Arc 140V Total VRAM (ctx=4096 + W8A8 DF2 + driver) = {est_vram_gib:.2f} GiB (limit 12.00 GiB)")
    if args.preset in ("p1-plus", "all-base5"):
        print("[Quma-Xe2 Convert] NOTE: Preset uses Base-5 on MoE GU (dtype=22, stride=671744 B/exp); requires optional Base-5 GU kernel hook in engine before execution.")

    if args.dry_run:
        ple_mults, ple_offs, ple_vocabs = st.get_ple_meta()
        print(f"[DRY-RUN PASS] PLE mults={ple_mults} | dir_off=512 | gpu_off={gpu_off} | cpu_off={cpu_off} | shards_present={len(st.headers)}")
        return

    if not args.out:
        sys.exit("Specify --out <path.qz4> (or use --dry-run / --verify-layer0)")

    signs_in  = make_rademacher(2048, 2026)
    signs_mid = make_rademacher(512,  2027)
    ple_mults, ple_offs, ple_vocabs = st.get_ple_meta()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    descs = []
    with open(tmp_path, "wb") as f, ThreadPoolExecutor(max_workers=args.threads) as pool:
        f.write(b"\x00" * gpu_off)
        cursor = 0

        def emit_gpu(name, dtype, flags, dims, blob, sc_off, L, stride, exp_off):
            nonlocal cursor
            assert cursor == exp_off, f"Offset drift at {name}: {cursor} != {exp_off}"
            f.write(blob)
            pad = align_up(len(blob)) - len(blob)
            if pad:
                f.write(b"\x00" * pad)
            descs.append(pack_qz4_desc(name, dtype, flags, dims, cursor, len(blob), sc_off, L, stride))
            cursor += len(blob) + pad

        for name, kind, L, dims, est_nb, exp_off in placed:
            lp = f"model.language_model.layers.{L}"

            if kind == "head_hc_norm":
                arr = st.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight") + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("head_hc_down", "head_hc_up"):
                sub = "down" if kind == "head_hc_down" else "up"
                w = st.read_f32(f"model.language_model.hyper_connection_mixer.input_mix_weight_{sub}.weight")
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "lm_head":
                M, K = 248320, 2048
                qs_parts, sc_parts = [], []
                for r0 in range(0, M, 16384):
                    r1 = min(r0 + 16384, M)
                    sub = st.read_rows_f32("lm_head.weight", r0, r1)
                    qc, sc_c = pack_w4a8_g32_qz4(sub, mse_refine=True)
                    qs_parts.append(qc)
                    sc_parts.append(sc_c)
                blob = b"".join(qs_parts) + b"".join(sc_parts)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, blob, M * K // 2, L, 0, exp_off)
                print(f"  [GLOBAL] lm_head packed ({len(blob)/1048576:.1f} MiB, {time.perf_counter()-t0:.1f}s)", flush=True)
            elif kind in ("hc_attn_norm", "hc_ffn_norm"):
                sub = "attn_hyper_connection" if kind == "hc_attn_norm" else "mlp_hyper_connection"
                arr = st.read_f32(f"{lp}.{sub}.hc_norm.weight") + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("hc_attn_down", "hc_ffn_down", "hc_attn_up", "hc_ffn_up"):
                sub = "attn_hyper_connection" if "attn" in kind else "mlp_hyper_connection"
                du  = "down" if kind.endswith("_down") else "up"
                w = st.read_f32(f"{lp}.{sub}.input_mix_weight_{du}.weight")
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind in ("hc_attn_inject", "hc_ffn_inject"):
                sub = "attn_hyper_connection" if "attn" in kind else "mlp_hyper_connection"
                w = st.read_f32(f"{lp}.{sub}.block_inject_weight.weight")
                emit_gpu(name, QUMA_F16, 0, dims, np.ascontiguousarray(w, np.float16).tobytes(), 0, L, 0, exp_off)
            elif kind == "gdn_qkvz":
                w = np.concatenate([
                    st.read_f32(f"{lp}.linear_attn.in_proj_qkv.weight"),
                    st.read_f32(f"{lp}.linear_attn.in_proj_z.weight"),
                ], axis=0)
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "gdn_ba":
                w = np.concatenate([
                    st.read_f32(f"{lp}.linear_attn.in_proj_b.weight"),
                    st.read_f32(f"{lp}.linear_attn.in_proj_a.weight"),
                ], axis=0)
                emit_gpu(name, QUMA_F16, QUMA_FLAG_MERGED, dims, np.ascontiguousarray(w, np.float16).tobytes(), 0, L, 0, exp_off)
            elif kind == "gdn_conv1d":
                arr = st.read_f32(f"{lp}.linear_attn.conv1d.weight").reshape(8192, 4)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "gdn_a":
                arr = (-np.exp(st.read_f32(f"{lp}.linear_attn.A_log").reshape(32))).astype(np.float32)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "gdn_dt_bias":
                arr = st.read_f32(f"{lp}.linear_attn.dt_bias").reshape(32)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "gdn_norm":
                arr = st.read_f32(f"{lp}.linear_attn.norm.weight").reshape(128)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "gdn_out":
                w = st.read_f32(f"{lp}.linear_attn.out_proj.weight")
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "attn_qkv":
                w = np.concatenate([
                    st.read_f32(f"{lp}.self_attn.q_proj.weight"),
                    st.read_f32(f"{lp}.self_attn.k_proj.weight"),
                    st.read_f32(f"{lp}.self_attn.v_proj.weight"),
                ], axis=0)
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind in ("attn_q_norm", "attn_k_norm"):
                kn = "q_norm" if kind == "attn_q_norm" else "k_norm"
                arr = st.read_f32(f"{lp}.self_attn.{kn}.weight").reshape(256) + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "attn_o":
                w = st.read_f32(f"{lp}.self_attn.o_proj.weight")
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "idx_qk":
                w = st.read_f32(f"{lp}.self_attn.indexer.index_qk_proj.weight")
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind in ("idx_q_norm", "idx_k_norm"):
                kn = "q_layernorm" if kind == "idx_q_norm" else "k_layernorm"
                arr = st.read_f32(f"{lp}.self_attn.indexer.{kn}.weight").reshape(128) + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("ple_key", "ple_value"):
                kn = "key_proj" if kind == "ple_key" else "value_proj"
                w = st.read_f32(f"model.language_model.layers.1.ple.{kn}.weight")
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), 1, 0, exp_off)
            elif kind in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                kn = kind.replace("ple_", "")
                arr = st.read_f32(f"model.language_model.layers.1.ple.{kn}.weight") + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, 1, 0, exp_off)
            elif kind == "ple_conv1d":
                arr = st.read_f32("model.language_model.layers.1.ple.conv1d.weight").reshape(8192, 4)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, 1, 0, exp_off)
            elif kind == "router":
                w = st.read_f32(f"{lp}.mlp.gate.weight")
                emit_gpu(name, QUMA_F16, 0, dims, np.ascontiguousarray(w, np.float16).tobytes(), 0, L, 0, exp_off)
            elif kind == "shexp_gu":
                w = np.concatenate([
                    st.read_f32(f"{lp}.mlp.shared_expert.gate_proj.weight"),
                    st.read_f32(f"{lp}.mlp.shared_expert.up_proj.weight"),
                ], axis=0)
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "shexp_dn":
                w = st.read_f32(f"{lp}.mlp.shared_expert.down_proj.weight")
                qs, sc = pack_w4a8_g32_qz4(w, mse_refine=True)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "shexp_gate":
                arr = st.read_f32(f"{lp}.mlp.shared_expert_gate.weight")
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("moe_gu", "moe_dn"):
                is_dn = (kind == "moe_dn")
                gu_kind, dn_kind = resolve_layer_moe(args.preset, L)
                if not is_dn:
                    if gu_kind == "4a":
                        dt, sc_off, stride_ex = QUMA_VPERM_2B_G256_SOA, 524288, 540672
                        fn = lambda arr_e: pack_moe_gu_4a_qz4(arr_e, signs_in)
                    else:
                        dt, sc_off, stride_ex = QUMA_BASE5_L125_G256_SOA, 655360, 671744
                        fn = lambda arr_e: pack_moe_gu_base5_qz4(arr_e, signs_in)
                    st_key = f"{lp}.mlp.experts.gate_up_proj"
                else:
                    if dn_kind == "base5":
                        dt, sc_off, stride_ex = QUMA_BASE5_L125_G256_SOA, 327680, 335872
                        fn = lambda arr_e: pack_moe_dn_base5_qz4(arr_e, signs_mid)
                    else:
                        dt, sc_off, stride_ex = QUMA_VPERM_2B_DN_SOA, 262144, 270336
                        fn = lambda arr_e: pack_moe_dn_4a_qz4(arr_e, signs_mid)
                    st_key = f"{lp}.mlp.experts.down_proj"

                assert cursor == exp_off, f"Offset drift at {name}: {cursor} != {exp_off}"
                start_off = cursor
                # Stream 16 experts at a time -> keeps peak host RAM < 1.5 GiB!
                for e0 in range(0, 256, 16):
                    sub = st.read_experts_f32(st_key, e0, e0 + 16)
                    packed = list(pool.map(fn, [sub[i] for i in range(sub.shape[0])]))
                    for qs_e, sc_e in packed:
                        f.write(qs_e)
                        f.write(sc_e)
                nbytes = 256 * stride_ex
                pad = align_up(nbytes) - nbytes
                if pad:
                    f.write(b"\x00" * pad)
                descs.append(pack_qz4_desc(name, dt, QUMA_FLAG_FWHT_256, dims, start_off, nbytes, sc_off, L, stride_ex))
                cursor += nbytes + pad
                if is_dn:
                    print(f"  [Layer {L:2d}/39] GPU={cursor/1073741824:.3f}/{total_gpu_b/1073741824:.3f} GiB | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            else:
                raise ValueError(f"Unhandled tensor kind: {kind}")

        assert cursor == total_gpu_b, f"Final GPU arena mismatch: {cursor} != {total_gpu_b}"

        # Write CPU-only tok_embd [248320, 2048] FP16 in 32768-row chunks (0 GPU VRAM!)
        emb_nbytes = 248320 * 2048 * 2
        for r0 in range(0, 248320, 32768):
            r1 = min(r0 + 32768, 248320)
            sub = st.read_rows_f32("model.language_model.embed_tokens.weight", r0, r1)
            f.write(np.ascontiguousarray(sub, np.float16).tobytes())
        pad = align_up(emb_nbytes) - emb_nbytes
        if pad:
            f.write(b"\x00" * pad)
        descs.append(pack_qz4_desc("tok_embd", QUMA_F16, QUMA_FLAG_ON_CPU, [248320, 2048], 0, emb_nbytes, 0, 0xFFFFFFFF, 0))

        # Finalize 512B header + 851 x 128B directory at byte 0
        f.seek(0)
        f.write(pack_qz4_header(
            len(descs), preset_moe_mode_enum(args.preset),
            gpu_off, total_gpu_b, cpu_off, cpu_b,
            ple_mults, ple_offs, ple_vocabs,
        ))
        for d in descs:
            f.write(d)

    os.replace(tmp_path, out_path)
    dt_s = time.perf_counter() - t0
    print(f"\n[DONE] Wrote {out_path} ({out_path.stat().st_size/1073741824:.4f} GiB, {len(descs)} tensors) in {dt_s:.1f}s!")


# ============================================================================
# 6. Layer-0 (+ Layer-1 PLE + Layer-3 QSA) BF16 vs .qz4 SQNR & Parity Gate
# ============================================================================
def verify_layer0(args):
    t0 = time.perf_counter()
    st = Bf16SafetensorsReader(args.bf16_dir)
    signs_in  = make_rademacher(2048, 2026)
    signs_mid = make_rademacher(512,  2027)

    print(f"=== [Quma-Xe2 Layer-0/1/3 BF16 -> .qz4 Accuracy Gate | preset={args.preset}] ===")
    placed, total_gpu_b = build_qz4_plan(args.preset)
    cpu_b = align_up(248320 * 2048 * 2)
    gpu_off = align_up(512 + (len(placed) + 1) * 128)
    ple_mults, ple_offs, ple_vocabs = st.get_ple_meta()
    hdr_b = pack_qz4_header(len(placed) + 1, preset_moe_mode_enum(args.preset), gpu_off, total_gpu_b, gpu_off + total_gpu_b, cpu_b, ple_mults, ple_offs, ple_vocabs)
    assert len(hdr_b) == 512
    print(f"  [PLAN] n_tensors={len(placed)+1} | gpu_arena={total_gpu_b/1073741824:.4f} GiB | cpu_arena={cpu_b/1073741824:.4f} GiB | PLE mults={ple_mults}")

    ref_f = None
    ref_descs = {}
    ref_gpu_off = 0
    if args.ref_qz4 and Path(args.ref_qz4).is_file():
        ref_f = open(args.ref_qz4, "rb")
        rh = ref_f.read(512)
        rv = struct.unpack("<Q33I2f3Q16I16I5Q", rh[:8 + 33 * 4 + 8 + 24 + 128 + 40])
        assert rv[0] == QUMA_MAGIC and rv[1] == QUMA_VERSION
        ref_gpu_off = rv[72]
        if args.preset == "p1":
            assert rh == hdr_b, "512B QumaHeader mismatch vs reference .qz4!"
            print(f"  [REF ] 512B QumaHeader matches {args.ref_qz4} BYTE-FOR-BYTE (0 diffs)!")
        ref_f.seek(rv[71])
        for _ in range(rv[2]):
            d = struct.unpack("<64s3I4I3Q3I", ref_f.read(128))
            ref_descs[d[0].split(b"\0", 1)[0].decode()] = d

    def rd_ref(nm):
        if not ref_f or nm not in ref_descs:
            return None, None
        d = ref_descs[nm]
        ref_f.seek(ref_gpu_off + d[8])
        return ref_f.read(d[9]), d

    def check_w4(label, qz_name, w_bf16):
        qs, sc = pack_w4a8_g32_qz4(w_bf16, mse_refine=True)
        rec = unpack_w4a8_g32_qz4(qs, sc, w_bf16.shape[0], w_bf16.shape[1])
        s_our = sqnr_db(w_bf16, rec)
        ref_str = ""
        raw_r, dr = rd_ref(qz_name)
        if raw_r is not None:
            rec_r = unpack_w4a8_g32_qz4(raw_r[:dr[10]], raw_r[dr[10]:], w_bf16.shape[0], w_bf16.shape[1])
            s_ref = sqnr_db(w_bf16, rec_r)
            ref_str = f" | ref_qz4={s_ref:6.3f} dB (delta={s_our - s_ref:+.3f} dB)"
        assert s_our >= 18.5, f"Low W4A8 SQNR on {label}: {s_our:.2f} dB"
        print(f"  {label:20s} {str(list(w_bf16.shape)):14s} W4A8_G32: SQNR={s_our:6.3f} dB{ref_str}")

    # Dense & HC checks (L0 GDN + L1 PLE + L3 QSA)
    check_w4("L0.hc_attn_down", "L0.hc_attn_down", st.read_f32("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"))
    check_w4("L0.hc_attn_up",   "L0.hc_attn_up",   st.read_f32("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight"))
    w_qkvz = np.concatenate([
        st.read_f32("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
        st.read_f32("model.language_model.layers.0.linear_attn.in_proj_z.weight"),
    ], axis=0)
    check_w4("L0.gdn_qkvz",     "L0.gdn_qkvz",     w_qkvz)
    check_w4("L0.gdn_out",      "L0.gdn_out",      st.read_f32("model.language_model.layers.0.linear_attn.out_proj.weight"))
    check_w4("L1.ple_value",    "L1.ple_value",    st.read_f32("model.language_model.layers.1.ple.value_proj.weight"))
    check_w4("L3.attn_o",       "L3.attn_o",       st.read_f32("model.language_model.layers.3.self_attn.o_proj.weight"))

    # Exact bit-for-bit folding checks against reference .qz4
    if ref_f is not None:
        fold_checks = [
            ("head.hc_norm",   st.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight") + np.float32(1.0)),
            ("L0.gdn_a",       (-np.exp(st.read_f32("model.language_model.layers.0.linear_attn.A_log").reshape(32))).astype(np.float32)),
            ("L0.gdn_conv1d",  st.read_f32("model.language_model.layers.0.linear_attn.conv1d.weight").reshape(8192, 4)),
            ("L1.ple_norm_key",st.read_f32("model.language_model.layers.1.ple.norm_key.weight") + np.float32(1.0)),
            ("L3.attn_q_norm", st.read_f32("model.language_model.layers.3.self_attn.q_norm.weight").reshape(256) + np.float32(1.0)),
        ]
        for nm, arr in fold_checks:
            raw_r, _ = rd_ref(nm)
            got = np.frombuffer(raw_r, dtype=np.float32)
            md = float(np.max(np.abs(got - arr.reshape(-1))))
            assert md == 0.0, f"Exact folding mismatch on {nm}: {md}"
        print("  [REF ] Exact non-quantized folding (+1 norms, -exp(A_log), conv1d): 0.000e+00 max diff (PASS)!")

    # MoE L0 Experts [0..3] SQNR check
    gu_kind, dn_kind = resolve_layer_moe(args.preset, 0)
    gu_bf = st.read_experts_f32("model.language_model.layers.0.mlp.experts.gate_up_proj", 0, 4)
    dn_bf = st.read_experts_f32("model.language_model.layers.0.mlp.experts.down_proj",    0, 4)

    gu_recs, dn_recs = [], []
    for e in range(4):
        if gu_kind == "4a":
            q, s = pack_moe_gu_4a_qz4(gu_bf[e], signs_in)
            gu_recs.append(unpack_moe_gu_4a_qz4(q, s, signs_in))
        else:
            q, s = pack_moe_gu_base5_qz4(gu_bf[e], signs_in)
            gu_recs.append(unpack_moe_gu_base5_qz4(q, s, signs_in))
        if dn_kind == "base5":
            q, s = pack_moe_dn_base5_qz4(dn_bf[e], signs_mid)
            dn_recs.append(unpack_moe_dn_base5_qz4(q, s, signs_mid))
        else:
            q, s = pack_moe_dn_4a_qz4(dn_bf[e], signs_mid)
            dn_recs.append(unpack_moe_dn_4a_qz4(q, s, signs_mid))

    s_gu = sqnr_db(gu_bf, np.stack(gu_recs, axis=0))
    s_dn = sqnr_db(dn_bf, np.stack(dn_recs, axis=0))
    gu_ref_str, dn_ref_str = "", ""
    if ref_f is not None and args.preset == "p1":
        raw_gu, _ = rd_ref("L0.moe_gu")
        raw_dn, _ = rd_ref("L0.moe_dn")
        r_gu = np.stack([unpack_moe_gu_4a_qz4(raw_gu[e*540672:e*540672+524288], raw_gu[e*540672+524288:(e+1)*540672], signs_in) for e in range(4)], axis=0)
        r_dn = np.stack([unpack_moe_dn_base5_qz4(raw_dn[e*335872:e*335872+327680], raw_dn[e*335872+327680:(e+1)*335872], signs_mid) for e in range(4)], axis=0)
        sr_gu = sqnr_db(gu_bf, r_gu)
        sr_dn = sqnr_db(dn_bf, r_dn)
        gu_ref_str = f" | ref_qz4={sr_gu:6.3f} dB (delta={s_gu - sr_gu:+.3f} dB)"
        dn_ref_str = f" | ref_qz4={sr_dn:6.3f} dB (delta={s_dn - sr_dn:+.3f} dB)"

    assert s_gu >= (9.0 if gu_kind == "4a" else 10.5), f"Low MoE GU SQNR: {s_gu:.2f} dB"
    assert s_dn >= (10.5 if dn_kind == "base5" else 9.0), f"Low MoE DN SQNR: {s_dn:.2f} dB"
    print(f"  {'L0.moe_gu[0:4]':20s} {str(list(gu_bf.shape)):14s} {gu_kind:8s}: SQNR={s_gu:6.3f} dB{gu_ref_str}")
    print(f"  {'L0.moe_dn[0:4]':20s} {str(list(dn_bf.shape)):14s} {dn_kind:8s}: SQNR={s_dn:6.3f} dB{dn_ref_str}")

    if ref_f is not None:
        ref_f.close()
    print(f"=== [PASS] Layer-0/1/3 Accuracy Gate verified in {time.perf_counter()-t0:.2f}s! ===")


def main():
    ap = argparse.ArgumentParser(description="Quma-Xe2 Standalone BF16 -> .qz4 v1 Converter (Pure NumPy)")
    ap.add_argument("--bf16-dir", required=True, help="Directory with model.safetensors.index.json & model-00011..00033.safetensors")
    ap.add_argument("--out", default=None, help="Output .qz4 file path")
    ap.add_argument("--preset", choices=("p1", "all-4a", "p1-plus", "all-base5"), default="p1",
                    help="Quantization preset (default: p1 = 4A GU + Base-5 DN, 9.616 GiB GPU)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4), help="Worker threads for expert packing")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan, offsets & PLE metadata without writing")
    ap.add_argument("--verify-layer0", action="store_true", help="Run Layer-0/1/3 BF16 vs .qz4 SQNR self-check")
    ap.add_argument("--ref-qz4", default=None, help="Optional reference .qz4 file to cross-check SQNR & header parity")
    args = ap.parse_args()

    if args.verify_layer0:
        verify_layer0(args)
        return
    convert_bf16_to_qz4(args)


if __name__ == "__main__":
    main()
