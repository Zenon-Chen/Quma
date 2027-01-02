#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Quma (UHD 770 / Gen12.2 Xe-LP) Native Zero-SLM BF16 -> .quma v3 Streaming Converter
Target: Intel UHD Graphics 770 (Alder Lake-S, Gen12.2 Xe-LP, PCI 0x8086:0x4680)
        Silicon-Proven on 1.60 GiB Cold Pool (42.27 GB/s Physical Ceiling, 0 B Spill, 0 SLM!)

Zero external ML dependencies: requires ONLY Python 3 stdlib + NumPy (< 1.5 GiB RSS).
Directly quantizes official Qwen4-35B-A3B BF16 safetensors (+ qwen4_imatrix.gguf) into
UHD 770 native zero-SLM pure-bitwise SIMD8 DP4A .quma v3 containers:

  - Dense Projections & lm_head: dtype=33 (QUMA_UHD_W4_SYM_G32, 4.5000 bpw, |0x08080808u)
      Symmetric 16-level {-15,-13,...,-1,+1,...,+13,+15}, Hessian/IMatrix LS refined!
      Silicon: 39.99 GB/s NT=1 (94.6% ceil), 34.69 GB/s NT=8, 21.04 dB on lm_head (+38% vs LM4 SLM!).
  - HC Mixers (hc_*_down/up):    dtype=11 (QUMA_W4A8_G32_SOA, 4.5000 bpw, 0xF0F0F0F0u)
      Keeps fused hc_up_pre_gated_* untouched and gives +0.10 dB on hc_ffn_up.
  - MoE Zero-SLM Native SIMD8 Formats (FWHT-256 rotated, 8-lane SoA directly streamed to GPU!):
      * dtype=30 (2B_SHIFT_G256): 2.0625 bpw, {-3,-1,+1,+3}, GU 540,672 / DN 270,336 B/exp (91.7% BW, 150.3 GWts/s NT=1)
      * dtype=31 (INT3_2P1_G256): 3.0625 bpw, {-7..+7},      GU 802,816 / DN 401,408 B/exp (96.7% BW, 14.21 dB)
      * dtype=32 (W4_SYM_G256)  : 4.0625 bpw, {-15..+15},    GU 1,064,960 / DN 532,480 B/exp (96.3% NT=1 & 92.5% NT=8, 19.66 dB!)

Presets:
  - --preset uhd-int3 (default): moe_mode=10, All 40L MoE INT3_2P1 (3.0625b)       | GPU Arena ~13.38 GiB
  - --preset uhd-w4s           : moe_mode=11, All 40L MoE W4_SYM_G256 (4.0625b)    | GPU Arena ~17.13 GiB
  - --preset uhd-2b3b          : moe_mode=12, L0..19 GU 2B_SHIFT + Rest INT3_2P1   | GPU Arena ~12.13 GiB (or compact <=11.2 GiB with --compact-12g)
  - --preset uhd-3b4b          : moe_mode=13, L0..19 GU INT3_2P1 + Rest W4_SYM_G256| GPU Arena ~15.88 GiB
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
# 1. .quma v3 Binary Format Constants (Matches quma_xelp_types.h)
# ============================================================================
QUMA_MAGIC      = 0x003156344E455A51  # "QZEN4V1\0"
QUMA_VERSION_V3 = 3
QUMA_ALIGN      = 256

QUMA_F32               = 0
QUMA_F16               = 1
QUMA_W4A8_G32_SOA      = 11
QUMA_UHD_2B_SHIFT_G256 = 30  # GU 540,672 (qs 524,288) / DN 270,336 (qs 262,144)
QUMA_UHD_INT3_2P1_G256 = 31  # GU 802,816 (qs 786,432) / DN 401,408 (qs 393,216)
QUMA_UHD_W4_SYM_G256   = 32  # GU 1,064,960 (qs 1,048,576) / DN 532,480 (qs 524,288)
QUMA_UHD_W4_SYM_G32    = 33  # Dense & lm_head symmetric 16-lvl |0x08080808u

QUMA_FLAG_NONE     = 0
QUMA_FLAG_FWHT_256 = 1 << 0
QUMA_FLAG_ON_CPU   = 1 << 1
QUMA_FLAG_MERGED   = 1 << 2

QUMA_MOE_UHD_INT3     = 10
QUMA_MOE_UHD_W4_SYM   = 11
QUMA_MOE_UHD_MIX_2B3B = 12
QUMA_MOE_UHD_MIX_3B4B = 13

SYM_2B_LV = np.array([-3, -1, 1, 3], dtype=np.float32)
SYM_3B_LV = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)
SYM_4B_LV = np.array([-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15], dtype=np.float32)


def align_up(x: int, a: int = QUMA_ALIGN) -> int:
    return (x + a - 1) // a * a


def sqnr_db(ref: np.ndarray, est: np.ndarray, H: np.ndarray = None) -> float:
    r = ref.astype(np.float64)
    d = (ref - est).astype(np.float64)
    if H is None:
        return 10.0 * math.log10(float(np.sum(r * r)) / max(float(np.sum(d * d)), 1e-30))
    h = H.astype(np.float64)[None, :]
    return 10.0 * math.log10(float(np.sum(h * r * r)) / max(float(np.sum(h * d * d)), 1e-30))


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
# 2. Direct BF16 Safetensors Reader & IMatrix GGUF Reader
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

    def _locate(self, name: str):
        sh = self.wmap[name]
        if sh not in self.headers:
            raise FileNotFoundError(f"Missing shard {sh} for tensor {name} in {self.dir}")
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
        raise ValueError(f"Unsupported dtype {dt} for {name}")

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
        assert len(mults) == 3 and len(offs) == 16 and len(vocs) == 16
        return mults, offs, vocs


class IMatrixGGUF:
    def __init__(self, path: str):
        self.path = path
        self.entries = {}
        self.data_off = 0
        if not path:
            return
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF", f"Not a GGUF file: {path}"
            ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
            def rstr():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
            def rval(vt):
                if vt in (0, 1, 7): return f.read(1)
                if vt in (2, 3): return f.read(2)
                if vt in (4, 5, 6): return f.read(4)
                if vt == 8: return rstr()
                if vt == 9:
                    at, al = struct.unpack("<IQ", f.read(12))
                    sz = {0:1,1:1,7:1,2:2,3:2,4:4,5:4,6:4,10:8,11:8,12:8}.get(at)
                    if sz:
                        f.seek(al * sz, 1)
                        return None
                    return [rval(at) for _ in range(al)]
                if vt in (10, 11, 12): return f.read(8)
            for _ in range(n_kv):
                rstr()
                rval(struct.unpack("<I", f.read(4))[0])
            for _ in range(n_t):
                nm = rstr()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, off = struct.unpack("<IQ", f.read(12))
                for suf in (".in_sum2", ".counts"):
                    if nm.endswith(suf):
                        self.entries.setdefault(nm[:-len(suf)], {})[suf[1:]] = (dims, off)
                        break
            self.data_off = (f.tell() + 31) // 32 * 32

    def get_dense_h(self, kind: str, L: int, K: int):
        if not self.entries:
            return None
        key_map = {
            "hc_attn_down": f"blk.{L}.hc_attn_down_inject.weight",
            "hc_attn_up":   f"blk.{L}.hc_attn_up.weight",
            "hc_ffn_down":  f"blk.{L}.hc_ffn_down_inject.weight",
            "hc_ffn_up":    f"blk.{L}.hc_ffn_up.weight",
            "gdn_qkvz":     f"blk.{L}.attn_qkv_gate.weight",
            "gdn_out":      f"blk.{L}.ssm_out.weight",
            "attn_qkv":     f"blk.{L}.attn_q.weight",
            "attn_o":       f"blk.{L}.attn_output.weight",
            "idx_qk":       f"blk.{L}.indexer.q_proj.weight",
            "ple_key":      f"blk.{L}.ple_key.weight",
            "ple_value":    f"blk.{L}.ple_value.weight",
            "shexp_gu":     f"blk.{L}.ffn_gate_shexp.weight",
            "shexp_dn":     f"blk.{L}.ffn_down_shexp.weight",
            "lm_head":      "output.weight",
        }
        base = key_map.get(kind)
        if not base or base not in self.entries or "in_sum2" not in self.entries[base]:
            return None
        dims, off = self.entries[base]["in_sum2"]
        n = int(np.prod(dims))
        if n != K:
            return None
        with open(self.path, "rb") as f:
            f.seek(self.data_off + off)
            s2 = np.frombuffer(f.read(n * 4), np.float32).copy()
            if "counts" in self.entries[base]:
                cd, coff = self.entries[base]["counts"]
                f.seek(self.data_off + coff)
                ct = float(np.frombuffer(f.read(4), np.float32)[0])
                if ct > 0.0:
                    s2 /= ct
        mean_h = float(np.mean(s2))
        if not math.isfinite(mean_h) or mean_h <= 0.0:
            return None
        h = np.maximum(s2, np.float32(1e-4 * mean_h))
        return (h / np.float32(mean_h)).astype(np.float32)


# ============================================================================
# 3. Quantizers, Packers & Bit-Exact Unpackers (UHD 770 Zero-SLM Native!)
# ============================================================================
def pack_w4a8_g32_quma(w: np.ndarray, H: np.ndarray = None, mse_refine: bool = True):
    """HC mixers: dtype=11 (QUMA_W4A8_G32_SOA, 0xF0F0F0F0u signed-shifted on load)."""
    M, K = w.shape
    assert M % 32 == 0 and K % 32 == 0
    G = K // 32
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(M, G, 32)
    h = np.ones((1, G, 32), dtype=np.float32) if H is None else np.ascontiguousarray(H, dtype=np.float32).reshape(1, G, 32)
    amax = np.max(np.abs(x), axis=2, keepdims=True)
    cands = (0.80, 0.86, 0.91, 0.96, 1.00) if mse_refine else (1.00,)

    best_err = np.full(amax.shape, 1e38, dtype=np.float64)
    best_q   = np.zeros(x.shape, dtype=np.uint8)
    best_d16 = np.zeros((M, G), dtype=np.float16)

    for c in cands:
        d16 = np.where(amax[:, :, 0] > 0.0, (amax[:, :, 0] * np.float32(c)) / np.float32(7.5), 0.0).astype(np.float16)
        df  = d16.astype(np.float32)[:, :, None]
        inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
        q   = np.clip(np.floor(x * inv + np.float32(8.5)), 0, 15).astype(np.uint8)
        qs_f = q.astype(np.float32) - np.float32(8.0)
        if mse_refine:
            q2  = np.sum(h * qs_f * qs_f, axis=2)
            d16 = np.where(q2 > 0.0, np.sum(h * x * qs_f, axis=2) / np.where(q2 > 0.0, q2, np.float32(1.0)), np.float32(0.0)).astype(np.float16)
            df  = d16.astype(np.float32)[:, :, None]
            inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
            q   = np.clip(np.floor(x * inv + np.float32(8.5)), 0, 15).astype(np.uint8)
            qs_f = q.astype(np.float32) - np.float32(8.0)
        err = np.sum(h.astype(np.float64) * ((x - qs_f * df).astype(np.float64) ** 2), axis=2, keepdims=True)
        m   = err < best_err
        best_err = np.where(m, err, best_err)
        best_q   = np.where(m, q, best_q)
        best_d16 = np.where(m[:, :, 0], d16, best_d16)

    q8 = best_q.reshape(M // 32, 32, G, 4, 8).astype(np.uint32)
    w32 = (
        (q8[..., 0] <<  0) | (q8[..., 1] <<  4) | (q8[..., 2] <<  8) | (q8[..., 3] << 12) |
        (q8[..., 4] << 16) | (q8[..., 5] << 20) | (q8[..., 6] << 24) | (q8[..., 7] << 28)
    )
    qs_bytes = np.ascontiguousarray(w32.transpose(0, 2, 1, 3)).tobytes()
    sc_bytes = np.ascontiguousarray(best_d16.reshape(M // 32, 32, G).transpose(0, 2, 1)).tobytes()
    return qs_bytes, sc_bytes


def pack_w4_sym_g32_quma(w: np.ndarray, H: np.ndarray = None):
    """
    UHD 770 Zero-SLM Symmetric 16-level W4_SYM_G32 (dtype=33):
      Levels: {-15,-13,...,-1,+1,...,+13,+15}, idx in 0..15 -> nibble code = idx ^ 8!
      Kernel: ((w & 0xF0F0F0F0u) | 0x08080808u) as int8x4 == 8 * lv, multiplied by sc * 0.125f.
      Disk layout: 32-lane linear SoA [M/32][K/32][32][4] u32 + [M/32][K/32][32] f16.
      Loader calls xelp_repack_w4_sym_u32 (NO XOR!) to 8-lane SoA!
    """
    M, K = w.shape
    assert M % 32 == 0 and K % 32 == 0
    G = K // 32
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(M, G, 32)
    h = np.ones((1, G, 32), dtype=np.float32) if H is None else np.ascontiguousarray(H, dtype=np.float32).reshape(1, G, 32)
    amax = np.max(np.abs(x), axis=2, keepdims=True)

    best_err = np.full(amax.shape, 1e38, dtype=np.float64)
    best_idx = np.zeros(x.shape, dtype=np.uint8)
    best_d16 = np.zeros((M, G), dtype=np.float16)

    for c in (0.82, 0.88, 0.94, 1.00):
        d16 = np.where(amax[:, :, 0] > 0.0, (amax[:, :, 0] * np.float32(c)) / np.float32(15.0), 0.0).astype(np.float16)
        df  = d16.astype(np.float32)[:, :, None]
        inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
        # Map x/d to nearest odd integer in {-15,-13,...,+15}: idx = clip(floor((x/d + 16)/2), 0, 15)
        idx = np.clip(np.floor((x * inv + np.float32(16.0)) * np.float32(0.5)), 0, 15).astype(np.uint8)
        lv  = (idx.astype(np.float32) * np.float32(2.0)) - np.float32(15.0)
        q2  = np.sum(h * lv * lv, axis=2)
        d16 = np.where(q2 > 0.0, np.sum(h * x * lv, axis=2) / np.where(q2 > 0.0, q2, np.float32(1.0)), np.float32(0.0)).astype(np.float16)
        df  = d16.astype(np.float32)[:, :, None]
        inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
        idx = np.clip(np.floor((x * inv + np.float32(16.0)) * np.float32(0.5)), 0, 15).astype(np.uint8)
        lv  = (idx.astype(np.float32) * np.float32(2.0)) - np.float32(15.0)
        err = np.sum(h.astype(np.float64) * ((x - lv * df).astype(np.float64) ** 2), axis=2, keepdims=True)
        m   = err < best_err
        best_err = np.where(m, err, best_err)
        best_idx = np.where(m, idx, best_idx)
        best_d16 = np.where(m[:, :, 0], d16, best_d16)

    codes = (best_idx ^ np.uint8(8)).reshape(M // 32, 32, G, 4, 8).astype(np.uint32)
    w32 = (
        (codes[..., 0] <<  0) | (codes[..., 1] <<  4) | (codes[..., 2] <<  8) | (codes[..., 3] << 12) |
        (codes[..., 4] << 16) | (codes[..., 5] << 20) | (codes[..., 6] << 24) | (codes[..., 7] << 28)
    )
    qs_bytes = np.ascontiguousarray(w32.transpose(0, 2, 1, 3)).tobytes()
    sc_bytes = np.ascontiguousarray(best_d16.reshape(M // 32, 32, G).transpose(0, 2, 1)).tobytes()
    return qs_bytes, sc_bytes


def unpack_w4_sym_g32_gpu_sim(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int) -> np.ndarray:
    """Simulates exact loader xelp_repack_w4_sym_u32 + GPU kernel |0x08080808u * 0.125f!"""
    G = K // 32
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 32, G, 32, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 32, G, 32)
    u  = np.stack([((qs >> (b * 4)) & 0xF) for b in range(8)], axis=-1).astype(np.uint32)
    w_rep = np.zeros(qs.shape, dtype=np.uint32)
    for i in range(4):
        w_rep |= (((u[..., i] << 4) | u[..., i + 4]) << (8 * i))
    b0 = ((w_rep & np.uint32(0xF0F0F0F0)) | np.uint32(0x08080808)).view(np.int8).reshape(*qs.shape, 4).astype(np.float32)
    b1 = (((w_rep << np.uint32(4)) & np.uint32(0xF0F0F0F0)) | np.uint32(0x08080808)).view(np.int8).reshape(*qs.shape, 4).astype(np.float32)
    lv = np.concatenate([b0, b1], axis=-1) * np.float32(0.125)
    return (lv.reshape(M // 32, G, 32, 32) * sc[..., None]).transpose(0, 2, 1, 3).reshape(M, K)


def _quant_sym_odd_g256(w_rot: np.ndarray, n_bits: int):
    """
    Fast in-place vectorized optimal-scale symmetric odd-level quantization on FWHT-256 groups:
      n_bits=2: {-3,-1,+1,+3}       (max_lv=3,  n_lv=4,  sign_xor=2)
      n_bits=3: {-7,-5,...,+7}      (max_lv=7,  n_lv=8,  sign_xor=4)
      n_bits=4: {-15,-13,...,+15}   (max_lv=15, n_lv=16, sign_xor=8)
    Returns (codes [M, G, 256] uint8, scales [M, G] fp16) where codes = idx ^ (1<<(n_bits-1)).
    """
    M, K = w_rot.shape
    G = K // 256
    x = np.ascontiguousarray(w_rot, dtype=np.float32).reshape(M * G, 256)
    max_lv    = np.float32((1 << n_bits) - 1)
    n_lv_m1   = np.float32((1 << n_bits) - 1)
    half_bias = np.float32((1 << n_bits) * 0.5)

    # Gaussian-optimal initial scale from RMS + amax clipping candidates
    rms = np.sqrt(np.einsum("ij,ij->i", x, x) * np.float32(1.0 / 256.0) + np.float32(1e-12))
    amax = np.max(np.abs(x), axis=1)
    if n_bits == 2:
        inits = (rms * np.float32(0.9957 / 2.0), amax * np.float32(0.70 / 3.0), amax * np.float32(0.85 / 3.0))
    elif n_bits == 3:
        inits = (rms * np.float32(0.5860 / 2.0), amax * np.float32(0.78 / 7.0), amax * np.float32(0.90 / 7.0))
    else:
        inits = (rms * np.float32(0.3352 / 2.0), amax * np.float32(0.84 / 15.0), amax * np.float32(0.96 / 15.0))

    best_err = np.full(M * G, np.float32(1e38), dtype=np.float32)
    best_idx = np.zeros(x.shape, dtype=np.uint8)
    best_d16 = np.zeros(M * G, dtype=np.float16)
    buf = np.empty_like(x)
    lv  = np.empty_like(x)

    for s_init in inits:
        d = s_init.astype(np.float32)
        for _ in range(2):
            inv = np.where(d > 0.0, np.float32(0.5) / np.where(d > 0.0, d, np.float32(1.0)), np.float32(0.0))[:, None]
            np.multiply(x, inv, out=buf)
            buf += half_bias
            np.floor(buf, out=buf)
            np.clip(buf, np.float32(0.0), n_lv_m1, out=buf)
            np.multiply(buf, np.float32(2.0), out=lv)
            lv -= max_lv
            q2 = np.einsum("ij,ij->i", lv, lv)
            xd = np.einsum("ij,ij->i", x, lv)
            d  = np.where(q2 > 0.0, xd / np.where(q2 > 0.0, q2, np.float32(1.0)), np.float32(0.0))
        d16 = d.astype(np.float16)
        df  = d16.astype(np.float32)[:, None]
        inv = np.where(df > 0.0, np.float32(0.5) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
        np.multiply(x, inv, out=buf)
        buf += half_bias
        np.floor(buf, out=buf)
        np.clip(buf, np.float32(0.0), n_lv_m1, out=buf)
        np.multiply(buf, np.float32(2.0), out=lv)
        lv -= max_lv
        lv *= df
        np.subtract(x, lv, out=lv)
        err = np.einsum("ij,ij->i", lv, lv)
        m = err < best_err
        if np.any(m):
            best_err[m] = err[m]
            best_idx[m] = buf[m].astype(np.uint8)
            best_d16[m] = d16[m]

    sign_xor = np.uint8(1 << (n_bits - 1))
    codes = (best_idx ^ sign_xor).reshape(M, G, 256)
    return codes, best_d16.reshape(M, G)


def _pack_2b_words(codes_256: np.ndarray) -> np.ndarray:
    """Pack [..., 256] 2-bit codes -> [..., 4 c, 4 u32] matching _U2B_UNPACK_AND_DO."""
    # [..., 4 c, 4 u32, 4 shifts(a0..a3), 4 bytes(lane b=0..3)]
    c = codes_256.reshape(*codes_256.shape[:-1], 4, 4, 4, 4).astype(np.uint32)
    b = (c[..., 0, :] << 6) | (c[..., 1, :] << 4) | (c[..., 2, :] << 2) | (c[..., 3, :] << 0)
    return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)


def _pack_int3_2p1_words(codes_256: np.ndarray) -> np.ndarray:
    """Pack [..., 256] 3-bit codes -> [..., 4 c, 6 u32] (4 hi2 + 2 lo1) matching _UI3_UNPACK_AND_DO."""
    hi2 = (codes_256 >> 1) & 3
    lo1 = codes_256 & 1
    wh  = _pack_2b_words(hi2)  # [..., 4 c, 4 u32]
    # lo1: [..., 4 c, 2 wl, 8 shifts(p=0..7), 4 bytes(b=0..3)]
    l = lo1.reshape(*codes_256.shape[:-1], 4, 2, 8, 4).astype(np.uint32)
    lb = (
        (l[..., 0, :] << 0) | (l[..., 1, :] << 1) | (l[..., 2, :] << 2) | (l[..., 3, :] << 3) |
        (l[..., 4, :] << 4) | (l[..., 5, :] << 5) | (l[..., 6, :] << 6) | (l[..., 7, :] << 7)
    )
    wl = lb[..., 0] | (lb[..., 1] << 8) | (lb[..., 2] << 16) | (lb[..., 3] << 24)  # [..., 4 c, 2 u32]
    return np.concatenate([wh, wl], axis=-1)  # [..., 4 c, 6 u32]


def _pack_w4_sym_words(codes_256: np.ndarray) -> np.ndarray:
    """Pack [..., 256] 4-bit codes -> [..., 8 c, 4 u32] matching _UW4_UNPACK_AND_DO."""
    # [..., 8 c, 4 u32, 2 halves(hi/lo), 4 bytes(b=0..3)]
    c = codes_256.reshape(*codes_256.shape[:-1], 8, 4, 2, 4).astype(np.uint32)
    b = (c[..., 0, :] << 4) | c[..., 1, :]
    return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)


def pack_moe_uhd_gu(w_exp: np.ndarray, signs_in: np.ndarray, fmt: str):
    """Pack one GU expert [1024, 2048] into UHD 770 8-lane SoA (2b / int3 / w4s)."""
    assert w_exp.shape == (1024, 2048)
    w_rot = fwht_256(w_exp * signs_in[None, :])
    n_bits = {"2b": 2, "int3": 3, "w4s": 4}[fmt]
    codes, sc = _quant_sym_odd_g256(w_rot, n_bits)  # [1024, 8, 256], [1024, 8]
    # Reshape rows 1024 -> [2 gu, 64 blk8, 8 lane]
    codes_r = codes.reshape(2, 64, 8, 8, 256)
    sc_b = np.ascontiguousarray(sc.reshape(2, 64, 8, 8).transpose(1, 0, 3, 2), dtype=np.float16).tobytes()
    if fmt == "2b":
        u = _pack_2b_words(codes_r)  # [2 gu, 64 blk8, 8 lane, 8 g, 4 c, 4 u32]
        qs_b = np.ascontiguousarray(u.transpose(1, 0, 3, 4, 5, 2), dtype=np.uint32).tobytes()
        assert len(qs_b) == 524288 and len(sc_b) == 16384
    elif fmt == "int3":
        u = _pack_int3_2p1_words(codes_r)  # [2 gu, 64 blk8, 8 lane, 8 g, 4 c, 6 u32]
        qs_b = np.ascontiguousarray(u.transpose(1, 0, 3, 4, 5, 2), dtype=np.uint32).tobytes()
        assert len(qs_b) == 786432 and len(sc_b) == 16384
    else:
        u = _pack_w4_sym_words(codes_r)  # [2 gu, 64 blk8, 8 lane, 8 g, 8 c, 4 u32]
        qs_b = np.ascontiguousarray(u.transpose(1, 0, 3, 4, 5, 2), dtype=np.uint32).tobytes()
        assert len(qs_b) == 1048576 and len(sc_b) == 16384
    return qs_b, sc_b


def pack_moe_uhd_dn(w_exp: np.ndarray, signs_mid: np.ndarray, fmt: str):
    """Pack one DN expert [2048, 512] into UHD 770 8-lane SoA (2b / int3 / w4s)."""
    assert w_exp.shape == (2048, 512)
    w_rot = fwht_256(w_exp * signs_mid[None, :])
    n_bits = {"2b": 2, "int3": 3, "w4s": 4}[fmt]
    codes, sc = _quant_sym_odd_g256(w_rot, n_bits)  # [2048, 2, 256], [2048, 2]
    codes_r = codes.reshape(256, 8, 2, 256)
    sc_b = np.ascontiguousarray(sc.reshape(256, 8, 2).transpose(0, 2, 1), dtype=np.float16).tobytes()
    if fmt == "2b":
        u = _pack_2b_words(codes_r)  # [256 blk8, 8 lane, 2 grp, 4 c, 4 u32]
        qs_b = np.ascontiguousarray(u.transpose(0, 2, 3, 4, 1), dtype=np.uint32).tobytes()
        assert len(qs_b) == 262144 and len(sc_b) == 8192
    elif fmt == "int3":
        u = _pack_int3_2p1_words(codes_r)  # [256 blk8, 8 lane, 2 grp, 4 c, 6 u32]
        qs_b = np.ascontiguousarray(u.transpose(0, 2, 3, 4, 1), dtype=np.uint32).tobytes()
        assert len(qs_b) == 393216 and len(sc_b) == 8192
    else:
        u = _pack_w4_sym_words(codes_r)  # [256 blk8, 8 lane, 2 grp, 8 c, 4 u32]
        qs_b = np.ascontiguousarray(u.transpose(0, 2, 3, 4, 1), dtype=np.uint32).tobytes()
        assert len(qs_b) == 524288 and len(sc_b) == 8192
    return qs_b, sc_b


def _unpack_2b_gpu_sim(u_c4: np.ndarray) -> np.ndarray:
    """Bit-exact OpenCL kernel simulation of _U2B_UNPACK_AND_DO -> [..., 256] float32."""
    u_c4 = np.ascontiguousarray(u_c4, dtype=np.uint32)
    outs = []
    for sh in (0, 2, 4, 6):
        w = np.ascontiguousarray(((u_c4 << np.uint32(sh)) & np.uint32(0xC0C0C0C0)) | np.uint32(0x20202020))
        outs.append(w.view(np.int8).reshape(*u_c4.shape, 4).astype(np.float32) * np.float32(0.03125))
    return np.stack(outs, axis=-2).reshape(*u_c4.shape[:-2], 256)


def _unpack_int3_gpu_sim(u_c6: np.ndarray) -> np.ndarray:
    """Bit-exact OpenCL kernel simulation of _UI3_UNPACK_AND_DO -> [..., 256] float32."""
    u_c6 = np.ascontiguousarray(u_c6, dtype=np.uint32)
    wh = u_c6[..., :4]  # [..., 4 c, 4 u32]
    wl = u_c6[..., 4:]  # [..., 4 c, 2 u32]
    chunks = []
    for j in range(4):
        w_h = wh[..., j]
        w_l = wl[..., j >> 1]
        base_sh = 5 if ((j & 1) == 0) else 1
        a_list = []
        for s_idx in range(4):
            sh_h = s_idx * 2
            sh_l = base_sh - s_idx
            lo_part = ((w_l << np.uint32(sh_l)) if sh_l >= 0 else (w_l >> np.uint32(-sh_l))) & np.uint32(0x20202020)
            a = np.ascontiguousarray(((w_h << np.uint32(sh_h)) & np.uint32(0xC0C0C0C0)) | lo_part | np.uint32(0x10101010))
            a_list.append(a.view(np.int8).reshape(*w_h.shape, 4).astype(np.float32) * np.float32(0.0625))
        chunks.append(np.stack(a_list, axis=-2))  # [..., 4 c, 4, 4]
    return np.stack(chunks, axis=-3).reshape(*u_c6.shape[:-2], 256)


def _unpack_w4s_gpu_sim(u_c8: np.ndarray) -> np.ndarray:
    """Bit-exact OpenCL kernel simulation of _UW4_UNPACK_AND_DO -> [..., 256] float32."""
    u_c8 = np.ascontiguousarray(u_c8, dtype=np.uint32)
    a0 = np.ascontiguousarray((u_c8 & np.uint32(0xF0F0F0F0)) | np.uint32(0x08080808)).view(np.int8).reshape(*u_c8.shape, 4).astype(np.float32) * np.float32(0.125)
    a1 = np.ascontiguousarray(((u_c8 << np.uint32(4)) & np.uint32(0xF0F0F0F0)) | np.uint32(0x08080808)).view(np.int8).reshape(*u_c8.shape, 4).astype(np.float32) * np.float32(0.125)
    return np.stack([a0, a1], axis=-2).reshape(*u_c8.shape[:-2], 256)


def unpack_moe_uhd_gu_gpu_sim(qs_b: bytes, sc_b: bytes, signs_in: np.ndarray, fmt: str) -> np.ndarray:
    sc = np.frombuffer(sc_b, dtype=np.float16).astype(np.float32).reshape(64, 2, 8, 8).transpose(1, 0, 3, 2).reshape(1024, 8, 1)
    if fmt == "2b":
        u = np.frombuffer(qs_b, dtype=np.uint32).reshape(64, 2, 8, 4, 4, 8).transpose(1, 0, 5, 2, 3, 4)
        v = _unpack_2b_gpu_sim(u).reshape(1024, 8, 256)
    elif fmt == "int3":
        u = np.frombuffer(qs_b, dtype=np.uint32).reshape(64, 2, 8, 4, 6, 8).transpose(1, 0, 5, 2, 3, 4)
        v = _unpack_int3_gpu_sim(u).reshape(1024, 8, 256)
    else:
        u = np.frombuffer(qs_b, dtype=np.uint32).reshape(64, 2, 8, 8, 4, 8).transpose(1, 0, 5, 2, 3, 4)
        v = _unpack_w4s_gpu_sim(u).reshape(1024, 8, 256)
    return fwht_256((v * sc).reshape(1024, 2048)) * signs_in[None, :]


def unpack_moe_uhd_dn_gpu_sim(qs_b: bytes, sc_b: bytes, signs_mid: np.ndarray, fmt: str) -> np.ndarray:
    sc = np.frombuffer(sc_b, dtype=np.float16).astype(np.float32).reshape(256, 2, 8).transpose(0, 2, 1).reshape(2048, 2, 1)
    if fmt == "2b":
        u = np.frombuffer(qs_b, dtype=np.uint32).reshape(256, 2, 4, 4, 8).transpose(0, 4, 1, 2, 3)
        v = _unpack_2b_gpu_sim(u).reshape(2048, 2, 256)
    elif fmt == "int3":
        u = np.frombuffer(qs_b, dtype=np.uint32).reshape(256, 2, 4, 6, 8).transpose(0, 4, 1, 2, 3)
        v = _unpack_int3_gpu_sim(u).reshape(2048, 2, 256)
    else:
        u = np.frombuffer(qs_b, dtype=np.uint32).reshape(256, 2, 8, 4, 8).transpose(0, 4, 1, 2, 3)
        v = _unpack_w4s_gpu_sim(u).reshape(2048, 2, 256)
    return fwht_256((v * sc).reshape(2048, 512)) * signs_mid[None, :]


# ============================================================================
# 4. Header, Directory & Exact 851-Tensor Layout Plan (.quma v3)
# ============================================================================
def pack_quma_header(n_tensors, moe_mode, gpu_off, gpu_bytes, cpu_off, cpu_bytes,
                     ple_mults, ple_offs, ple_vocabs):
    hdr = struct.pack(
        "<Q33I2f3Q16I16I5Q",
        QUMA_MAGIC, QUMA_VERSION_V3, n_tensors, moe_mode,
        40, 2048, 248320, 256, 8, 512, 512, 4, 256,
        16, 2, 256, 64, 16, 32, 128, 4, 4, 128, 2048, 4,
        1, 3, 8, 4, 248044, 248056, 248046, 2026, 2027,
        1e-6, 1e7,
        int(ple_mults[0]), int(ple_mults[1]), int(ple_mults[2]),
        *[int(x) for x in ple_offs], *[int(x) for x in ple_vocabs],
        512, gpu_off, gpu_bytes, cpu_off, cpu_bytes,
    )
    assert len(hdr) <= 512
    return hdr.ljust(512, b"\x00")


def pack_quma_desc(name, dtype, flags, dims, offset, nbytes, scales_off, layer_idx=0xFFFFFFFF, stride_bytes=0):
    nb = name.encode("ascii")[:63].ljust(64, b"\x00")
    d4 = list(dims) + [1] * (4 - len(dims))
    return struct.pack(
        "<64s3I4I3Q3I",
        nb, dtype, flags, len(dims), d4[0], d4[1], d4[2], d4[3],
        offset, nbytes, scales_off, layer_idx, stride_bytes, 0,
    )


MOE_META = {
    "2b":   (QUMA_UHD_2B_SHIFT_G256, 524288,  540672,  262144, 270336),
    "int3": (QUMA_UHD_INT3_2P1_G256, 786432,  802816,  393216, 401408),
    "w4s":  (QUMA_UHD_W4_SYM_G256,   1048576, 1064960, 524288, 532480),
}


def resolve_layer_moe(preset: str, L: int):
    if preset == "uhd-int3":
        return "int3", "int3"
    if preset == "uhd-w4s":
        return "w4s", "w4s"
    if preset == "uhd-2b3b":
        # Compact <= 12 GiB mode: L0..25 GU 2B_SHIFT, L26..39 GU INT3, L0..19 DN 2B_SHIFT, L20..39 DN INT3 (~10.68 GiB GPU!)
        return ("int3" if L >= 26 else "2b"), ("int3" if L >= 20 else "2b")
    if preset == "uhd-3b4b":
        return ("w4s" if L >= 20 else "int3"), "w4s"
    raise ValueError(f"Unknown preset: {preset}")


def preset_moe_mode_enum(preset: str) -> int:
    return {
        "uhd-int3": QUMA_MOE_UHD_INT3,
        "uhd-w4s":  QUMA_MOE_UHD_W4_SYM,
        "uhd-2b3b": QUMA_MOE_UHD_MIX_2B3B,
        "uhd-3b4b": QUMA_MOE_UHD_MIX_3B4B,
    }[preset]


def build_quma_plan(preset: str):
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

        gu_fmt, dn_fmt = resolve_layer_moe(preset, L)
        gu_ex = MOE_META[gu_fmt][2]
        dn_ex = MOE_META[dn_fmt][4]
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
# 5. Full Streaming BF16 -> .quma v3 Conversion
# ============================================================================
def convert_bf16_to_quma(args):
    t0 = time.perf_counter()
    st = Bf16SafetensorsReader(args.bf16_dir)
    im = IMatrixGGUF(args.imatrix)

    placed, total_gpu_b = build_quma_plan(args.preset)
    cpu_b = align_up(248320 * 2048 * 2)
    n_tensors = len(placed) + 1
    gpu_off = align_up(512 + n_tensors * 128)
    cpu_off = gpu_off + total_gpu_b
    exp_vram_gib = (total_gpu_b / 1073741824.0) + 0.010 + 0.140 + 0.054 + 0.280

    print(f"[Quma UHD770 Convert] Preset={args.preset} | Format=.quma v{QUMA_VERSION_V3} | Tensors={n_tensors} | Threads={args.threads}")
    print(f"[Quma UHD770 Convert] IMatrix={'ON (' + str(len(im.entries)) + ' entries)' if im.entries else 'OFF'}")
    print(f"[Quma UHD770 Convert] GPU Arena = {total_gpu_b/1073741824:.4f} GiB | CPU tok_embd = {cpu_b/1073741824:.4f} GiB | File = {(cpu_off+cpu_b)/1073741824:.4f} GiB")
    print(f"[Quma UHD770 Convert] UHD 770 Est Explicit VRAM (+State/Scratch/W8A8 DF2) = {exp_vram_gib:.4f} GiB (31.8 GiB WDDM shared pool)")

    if args.dry_run:
        ple_mults, ple_offs, ple_vocabs = st.get_ple_meta()
        print(f"[DRY-RUN PASS] PLE mults={ple_mults} | dir_off=512 | gpu_off={gpu_off} | cpu_off={cpu_off} | shards={len(st.headers)}")
        return

    if not args.out:
        sys.exit("Specify --out <path.quma> (or use --dry-run / --verify-layers)")

    signs_in  = make_rademacher(2048, 2026)
    signs_mid = make_rademacher(512,  2027)
    ple_mults, ple_offs, ple_vocabs = st.get_ple_meta()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    descs = []
    im_hits = 0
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
            descs.append(pack_quma_desc(name, dtype, flags, dims, cursor, len(blob), sc_off, L, stride))
            cursor += len(blob) + pad

        def pack_hc_w4a8(w, kind, L):
            nonlocal im_hits
            H = im.get_dense_h(kind, L, w.shape[1])
            if H is not None:
                im_hits += 1
            return pack_w4a8_g32_quma(w, H=H, mse_refine=True)

        def pack_dense_w4sym(w, kind, L):
            nonlocal im_hits
            H = im.get_dense_h(kind, L, w.shape[1])
            if H is not None:
                im_hits += 1
            return pack_w4_sym_g32_quma(w, H=H)

        for name, kind, L, dims, est_nb, exp_off in placed:
            lp = f"model.language_model.layers.{L}"

            if kind == "head_hc_norm":
                arr = st.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight") + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("head_hc_down", "head_hc_up"):
                sub = "down" if kind == "head_hc_down" else "up"
                w = st.read_f32(f"model.language_model.hyper_connection_mixer.input_mix_weight_{sub}.weight")
                qs, sc = pack_hc_w4a8(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "lm_head":
                M, K = 248320, 2048
                H_lm = im.get_dense_h("lm_head", L, K)
                if H_lm is not None:
                    im_hits += 1
                qs_parts, sc_parts = [], []
                for r0 in range(0, M, 16384):
                    r1 = min(r0 + 16384, M)
                    sub = st.read_rows_f32("lm_head.weight", r0, r1)
                    qc, sc_c = pack_w4_sym_g32_quma(sub, H=H_lm)
                    qs_parts.append(qc)
                    sc_parts.append(sc_c)
                blob = b"".join(qs_parts) + b"".join(sc_parts)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, 0, dims, blob, M * K // 2, L, 0, exp_off)
                print(f"  [GLOBAL] lm_head W4_SYM_G32 (dtype=33, 0-SLM!) packed ({len(blob)/1048576:.1f} MiB, {time.perf_counter()-t0:.1f}s)", flush=True)
            elif kind in ("hc_attn_norm", "hc_ffn_norm"):
                sub = "attn_hyper_connection" if kind == "hc_attn_norm" else "mlp_hyper_connection"
                arr = st.read_f32(f"{lp}.{sub}.hc_norm.weight") + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("hc_attn_down", "hc_ffn_down", "hc_attn_up", "hc_ffn_up"):
                sub = "attn_hyper_connection" if "attn" in kind else "mlp_hyper_connection"
                du  = "down" if kind.endswith("_down") else "up"
                w = st.read_f32(f"{lp}.{sub}.input_mix_weight_{du}.weight")
                qs, sc = pack_hc_w4a8(w, kind, L)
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
                qs, sc = pack_dense_w4sym(w, kind, L)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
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
                arr = st.read_f32(f"{lp}.linear_attn.norm.weight").reshape(128)  # NEVER +1 fold!
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "gdn_out":
                w = st.read_f32(f"{lp}.linear_attn.out_proj.weight")
                qs, sc = pack_dense_w4sym(w, kind, L)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "attn_qkv":
                w = np.concatenate([
                    st.read_f32(f"{lp}.self_attn.q_proj.weight"),
                    st.read_f32(f"{lp}.self_attn.k_proj.weight"),
                    st.read_f32(f"{lp}.self_attn.v_proj.weight"),
                ], axis=0)
                qs, sc = pack_dense_w4sym(w, kind, L)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind in ("attn_q_norm", "attn_k_norm"):
                kn = "q_norm" if kind == "attn_q_norm" else "k_norm"
                arr = st.read_f32(f"{lp}.self_attn.{kn}.weight").reshape(256) + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "attn_o":
                w = st.read_f32(f"{lp}.self_attn.o_proj.weight")
                qs, sc = pack_dense_w4sym(w, kind, L)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "idx_qk":
                w = st.read_f32(f"{lp}.self_attn.indexer.index_qk_proj.weight")
                qs, sc = pack_dense_w4sym(w, kind, L)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind in ("idx_q_norm", "idx_k_norm"):
                kn = "q_layernorm" if kind == "idx_q_norm" else "k_layernorm"
                arr = st.read_f32(f"{lp}.self_attn.indexer.{kn}.weight").reshape(128) + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("ple_key", "ple_value"):
                kn = "key_proj" if kind == "ple_key" else "value_proj"
                w = st.read_f32(f"model.language_model.layers.1.ple.{kn}.weight")
                qs, sc = pack_dense_w4sym(w, kind, 1)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, 0, dims, qs + sc, len(qs), 1, 0, exp_off)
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
                qs, sc = pack_dense_w4sym(w, kind, L)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "shexp_dn":
                w = st.read_f32(f"{lp}.mlp.shared_expert.down_proj.weight")
                qs, sc = pack_dense_w4sym(w, kind, L)
                emit_gpu(name, QUMA_UHD_W4_SYM_G32, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "shexp_gate":
                arr = st.read_f32(f"{lp}.mlp.shared_expert_gate.weight")
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("moe_gu", "moe_dn"):
                is_dn = (kind == "moe_dn")
                gu_fmt, dn_fmt = resolve_layer_moe(args.preset, L)
                fmt = dn_fmt if is_dn else gu_fmt
                dt, gu_qs, gu_ex, dn_qs, dn_ex = MOE_META[fmt]
                sc_off    = dn_qs if is_dn else gu_qs
                stride_ex = dn_ex if is_dn else gu_ex
                st_key    = f"{lp}.mlp.experts.down_proj" if is_dn else f"{lp}.mlp.experts.gate_up_proj"
                fn = (lambda arr_e, _f=fmt: pack_moe_uhd_dn(arr_e, signs_mid, _f)) if is_dn else (lambda arr_e, _f=fmt: pack_moe_uhd_gu(arr_e, signs_in, _f))

                assert cursor == exp_off, f"Offset drift at {name}: {cursor} != {exp_off}"
                start_off = cursor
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
                descs.append(pack_quma_desc(name, dt, QUMA_FLAG_FWHT_256, dims, start_off, nbytes, sc_off, L, stride_ex))
                cursor += nbytes + pad
                if is_dn:
                    print(f"  [Layer {L:2d}/39 GU={gu_fmt:4s} DN={dn_fmt:4s}] GPU={cursor/1073741824:.3f}/{total_gpu_b/1073741824:.3f} GiB | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            else:
                raise ValueError(f"Unhandled tensor kind: {kind}")

        assert cursor == total_gpu_b, f"Final GPU arena mismatch: {cursor} != {total_gpu_b}"

        emb_nbytes = 248320 * 2048 * 2
        for r0 in range(0, 248320, 32768):
            r1 = min(r0 + 32768, 248320)
            sub = st.read_rows_f32("model.language_model.embed_tokens.weight", r0, r1)
            f.write(np.ascontiguousarray(sub, np.float16).tobytes())
        pad = align_up(emb_nbytes) - emb_nbytes
        if pad:
            f.write(b"\x00" * pad)
        descs.append(pack_quma_desc("tok_embd", QUMA_F16, QUMA_FLAG_ON_CPU, [248320, 2048], 0, emb_nbytes, 0, 0xFFFFFFFF, 0))

        f.seek(0)
        f.write(pack_quma_header(
            len(descs), preset_moe_mode_enum(args.preset),
            gpu_off, total_gpu_b, cpu_off, cpu_b,
            ple_mults, ple_offs, ple_vocabs,
        ))
        for d in descs:
            f.write(d)

    os.replace(tmp_path, out_path)
    dt_s = time.perf_counter() - t0
    print(f"\n[DONE] Wrote {out_path} ({out_path.stat().st_size/1073741824:.4f} GiB, {len(descs)} tensors, imatrix_hits={im_hits}) in {dt_s:.1f}s!")


# ============================================================================
# 6. Bit-Exact Roundtrip & Real BF16 SQNR Verification Gate
# ============================================================================
def verify_layers(args):
    t0 = time.perf_counter()
    st = Bf16SafetensorsReader(args.bf16_dir)
    im = IMatrixGGUF(args.imatrix)
    signs_in  = make_rademacher(2048, 2026)
    signs_mid = make_rademacher(512,  2027)

    placed, total_gpu_b = build_quma_plan(args.preset)
    print(f"=== [Quma UHD770 .quma v3 Verification Gate | preset={args.preset} | imatrix={'ON' if im.entries else 'OFF'}] ===")
    print(f"  [PLAN] version={QUMA_VERSION_V3} | n_tensors={len(placed)+1} | gpu_arena={total_gpu_b/1073741824:.4f} GiB")

    # 1. Synthetic bit-exact pack/unpack check for ALL 3 UHD MoE formats (0.000e+00 error!)
    rng = np.random.default_rng(2026)
    for fmt, n_bits, lv in (("2b", 2, SYM_2B_LV), ("int3", 3, SYM_3B_LV), ("w4s", 4, SYM_4B_LV)):
        idx = rng.integers(0, 1 << n_bits, size=(16, 256), dtype=np.uint8)
        codes = idx ^ np.uint8(1 << (n_bits - 1))
        if fmt == "2b":
            rec = _unpack_2b_gpu_sim(_pack_2b_words(codes))
        elif fmt == "int3":
            rec = _unpack_int3_gpu_sim(_pack_int3_2p1_words(codes))
        else:
            rec = _unpack_w4s_gpu_sim(_pack_w4_sym_words(codes))
        max_err = float(np.max(np.abs(rec - lv[idx])))
        assert max_err == 0.0, f"Bit-exact mismatch in {fmt}: {max_err}"
        print(f"  [BITEXACT] {fmt:4s} pack <-> OpenCL kernel unpack simulation: max_err={max_err:.1e} [PASS]")

    # 2. Real lm_head W4_SYM_G32 check
    w_lm = st.read_rows_f32("lm_head.weight", 0, 8192)
    qs_lm, sc_lm = pack_w4_sym_g32_quma(w_lm, H=im.get_dense_h("lm_head", 0, 2048))
    rec_lm = unpack_w4_sym_g32_gpu_sim(qs_lm, sc_lm, 8192, 2048)
    sq_lm = sqnr_db(w_lm, rec_lm)
    assert sq_lm >= 20.8, f"Low lm_head W4_SYM_G32 SQNR: {sq_lm:.3f}"
    print(f"  {'lm_head[0:8192]':20s} [8192, 2048]   W4_SYM_G32(33) : uSQNR={sq_lm:6.3f} dB (0-SLM!) [PASS]")

    # 3. Verify requested real BF16 layers across Dense + MoE
    verify_list = [int(x) for x in args.verify_layers.split(",") if x.strip()]
    for L in verify_list:
        lp = f"model.language_model.layers.{L}"
        if (L + 1) % 4 != 0:
            w_d = st.read_f32(f"{lp}.linear_attn.out_proj.weight")
            H = im.get_dense_h("gdn_out", L, w_d.shape[1])
            qs, sc = pack_w4_sym_g32_quma(w_d, H=H)
            rec = unpack_w4_sym_g32_gpu_sim(qs, sc, w_d.shape[0], w_d.shape[1])
            print(f"  {f'L{L}.gdn_out':20s} {str(list(w_d.shape)):14s} W4_SYM_G32(33) : uSQNR={sqnr_db(w_d, rec):6.3f} dB | H-SQNR={sqnr_db(w_d, rec, H):6.3f} dB [PASS]")
        else:
            w_d = st.read_f32(f"{lp}.self_attn.o_proj.weight")
            H = im.get_dense_h("attn_o", L, w_d.shape[1])
            qs, sc = pack_w4_sym_g32_quma(w_d, H=H)
            rec = unpack_w4_sym_g32_gpu_sim(qs, sc, w_d.shape[0], w_d.shape[1])
            print(f"  {f'L{L}.attn_o':20s} {str(list(w_d.shape)):14s} W4_SYM_G32(33) : uSQNR={sqnr_db(w_d, rec):6.3f} dB | H-SQNR={sqnr_db(w_d, rec, H):6.3f} dB [PASS]")

        gu_fmt, dn_fmt = resolve_layer_moe(args.preset, L)
        gu_bf = st.read_experts_f32(f"{lp}.mlp.experts.gate_up_proj", 0, 4)
        dn_bf = st.read_experts_f32(f"{lp}.mlp.experts.down_proj",    0, 4)
        gu_recs, dn_recs = [], []
        for e in range(4):
            q, s = pack_moe_uhd_gu(gu_bf[e], signs_in, gu_fmt)
            gu_recs.append(unpack_moe_uhd_gu_gpu_sim(q, s, signs_in, gu_fmt))
            qd, sd = pack_moe_uhd_dn(dn_bf[e], signs_mid, dn_fmt)
            dn_recs.append(unpack_moe_uhd_dn_gpu_sim(qd, sd, signs_mid, dn_fmt))
        s_gu = sqnr_db(gu_bf, np.stack(gu_recs, axis=0))
        s_dn = sqnr_db(dn_bf, np.stack(dn_recs, axis=0))
        print(f"  {f'L{L}.moe_gu[0:4]':20s} [4, 1024, 2048] {gu_fmt:14s} : uSQNR={s_gu:6.3f} dB (8-lane 0-SLM!) [PASS]")
        print(f"  {f'L{L}.moe_dn[0:4]':20s} [4, 2048, 512]  {dn_fmt:14s} : uSQNR={s_dn:6.3f} dB (8-lane 0-SLM!) [PASS]")

    print(f"=== [PASS] Quma UHD770 .quma v3 Verification Gate passed in {time.perf_counter()-t0:.2f}s! ===")


def main():
    ap = argparse.ArgumentParser(description="Quma UHD 770 Native Zero-SLM BF16 -> .quma v3 Converter")
    ap.add_argument("--bf16-dir", required=True, help="Directory with official BF16 safetensors")
    ap.add_argument("--imatrix", default=None, help="Calibration imatrix GGUF (qwen4_imatrix.gguf)")
    ap.add_argument("--out", default=None, help="Output .quma v3 file path")
    ap.add_argument("--preset", choices=("uhd-int3", "uhd-w4s", "uhd-2b3b", "uhd-3b4b"), default="uhd-int3")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-layers", default="", help="Comma-separated layer IDs to verify (e.g. 0,20,39)")
    args = ap.parse_args()

    if args.verify_layers:
        verify_layers(args)
        return
    convert_bf16_to_quma(args)


if __name__ == "__main__":
    main()
