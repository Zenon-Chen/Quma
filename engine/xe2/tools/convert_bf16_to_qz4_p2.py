#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Quma-Xe2 Standalone BF16 -> .qz4 v2 (P2-Deep14-Strict11 / P2-Zero) Streaming Converter
Target: Intel Arc 140V (Xe2-LPG, STRICT <= 11.00 GiB VRAM incl. 0.40 GiB driver & N=128 prefill!)

Zero external ML dependencies: requires ONLY Python 3 stdlib + NumPy.
Reads native HF BF16 shards (model-00011..00033-of-00033.safetensors), tools/gaussian_codebooks.json,
and optional calibration imatrix GGUF (qwen4_imatrix.gguf) to emit 256B-aligned .qz4 v2 containers
matching Quma-Xe2 P2-1 byte-for-byte (#278 locked binary contract):

  - Dense (all 40L + head.hc): dtype=11 (QUMA_W4A8_G32_SOA), imatrix-weighted LS (W4imA8)
      Exact v1 layout [M/32][K/32][32][4] u32 + f16 -> loader ^0x88888888u -> native i8_i4 DPAS!
  - lm_head [248320, 2048]:    dtype=23 (QUMA_LM4_G32_SOA), LM4_i8 symmetric 16-level Lloyd-Max
      s_store = s_opt / 127.0 (w = LM4_i8[idx] * s_store), linear [M/32][K/32][32][4] u32 + f16.
  - MoE GU L0..25 (26L):       dtype=24 (QUMA_VQ4D_S8_G256_SOA), 16-lane Xe2 SoA (ZERO load transpose!)
      [32 blk16][2 gu][8 grp256][4 sub64][4 u32][16 lane16] + sc f16 = 540,672 B/exp (+0 B vs 4A!)
  - MoE GU L26..39 (14L):      dtype=25 (QUMA_VQ4D_S10_G256_SOA), 16-lane Xe2 SoA (ZERO load transpose!)
      [32 blk16][2 gu][8 grp256][4 sub64][5 u32][16 lane16] + sc f16 = 671,744 B/exp (+32 MiB/L)
  - MoE DN L0..39 (all 40L):   dtype=25 (QUMA_VQ4D_S10_G256_SOA), 16-lane Xe2 SoA (ZERO load transpose!)
      [128 blk16][2 grp256][4 sub64][5 u32][16 lane16] + sc f16 = 335,872 B/exp (+0 B vs Base-5!)

VQ4D-S10 5-word packing per sub64 (16 x 10-bit codes c[0..15], LOCKED Option A 4+1 zero-cross-word):
  - u32[0..3]: 16 low-8b bytes (c[4*w+b] & 0xFF) at bits 8*b (b=0..3, w=0..3) -> block_read4
  - u32[4]:    16 high-2b crumbs ((c[i] >> 8) & 3) at bits 2*i (i=0..15)      -> block_read

Presets:
  - --preset p2-deep14 (default): moe_mode=4, GPU=10.0532 GiB (+448 MiB) -> 10.5759 GiB exp / 10.9759 GiB tot
  - --preset p2-zero:             moe_mode=5, GPU= 9.6157 GiB (+0 MiB)   -> 10.1384 GiB exp / 10.5384 GiB tot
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
# 1. Exact .qz4 v2 Binary Contract Constants (Matches quma_xe2_types.h & #278!)
# ============================================================================
QUMA_MAGIC   = 0x003156344E455A51  # "QZEN4V1\0"
QUMA_VERSION = 2
QUMA_ALIGN   = 256

QUMA_F32                  = 0
QUMA_F16                  = 1
QUMA_W4A8_G32_SOA         = 11  # Dense W4imA8: [M/32][K/32][32][4] u32 + [M/32][K/32][32] f16
QUMA_LM4_G32_SOA          = 23  # lm_head LM4_i8: [M/32][K/32][32][4] u32 + [M/32][K/32][32] f16
QUMA_VQ4D_S8_G256_SOA     = 24  # MoE GU S8 16-lane SoA: 540,672 B/exp (scales_off=524288)
QUMA_VQ4D_S10_G256_SOA    = 25  # MoE S10 16-lane SoA: DN 335,872 B/exp (327680) / GU 671,744 B/exp (655360)

QUMA_FLAG_NONE     = 0
QUMA_FLAG_FWHT_256 = 1 << 0
QUMA_FLAG_ON_CPU   = 1 << 1
QUMA_FLAG_MERGED   = 1 << 2

QUMA_MOE_P2_DEEP14_VQ4D = 4
QUMA_MOE_P2_ZERO_VQ4D   = 5

P2_DEEP14_S10_GU_LAYERS = frozenset(range(26, 40))  # Sensitivity-ranked top-14 deep layers (+448.0 MiB)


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
# 2. Codebook Loader (tools/gaussian_codebooks.json)
# ============================================================================
class CodebooksP2:
    def __init__(self, cb_path: str):
        raw = json.loads(Path(cb_path).read_text(encoding="utf-8"))
        self.lm4_i8 = np.array(raw["LM4_i8"], dtype=np.int32)
        assert self.lm4_i8.shape == (16,), f"Bad LM4_i8 shape {self.lm4_i8.shape}"
        self.lm4_f32 = self.lm4_i8.astype(np.float32)
        self.lm4_norm = (self.lm4_f32 / np.float32(127.0)).astype(np.float32)
        self.lm4_mids = (0.5 * (self.lm4_norm[:-1] + self.lm4_norm[1:])).astype(np.float32)

        self.s8_i8 = np.array(raw["VQ4D_S8_i8"], dtype=np.int32)
        assert self.s8_i8.shape == (16, 4) and np.all((self.s8_i8 >= 0) & (self.s8_i8 <= 121))
        self.s8_norm = np.ascontiguousarray(self.s8_i8.astype(np.float32) / np.float32(121.0))
        self.s8_T = np.ascontiguousarray(self.s8_norm.T)
        self.s8_c2_half = np.ascontiguousarray(0.5 * np.sum(self.s8_norm * self.s8_norm, axis=1), dtype=np.float32)
        self.s8_rms_f = np.float32(1.0 / math.sqrt(float(np.mean(self.s8_norm * self.s8_norm))))

        self.s10_i8 = np.array(raw["VQ4D_S10_i8"], dtype=np.int32)
        assert self.s10_i8.shape == (64, 4) and np.all((self.s10_i8 >= 0) & (self.s10_i8 <= 121))
        self.s10_norm = np.ascontiguousarray(self.s10_i8.astype(np.float32) / np.float32(121.0))
        self.s10_T = np.ascontiguousarray(self.s10_norm.T)
        self.s10_c2_half = np.ascontiguousarray(0.5 * np.sum(self.s10_norm * self.s10_norm, axis=1), dtype=np.float32)
        self.s10_rms_f = np.float32(1.0 / math.sqrt(float(np.mean(self.s10_norm * self.s10_norm))))

        # Build full signed lookup tables [256, 4] and [1024, 4] for fast exact unpack/verify
        self.s8_full = self._expand_signed(self.s8_i8, 4)
        self.s10_full = self._expand_signed(self.s10_i8, 6)

    @staticmethod
    def _expand_signed(shapes_i8: np.ndarray, sh_bits: int) -> np.ndarray:
        n_sh = shapes_i8.shape[0]
        full = np.empty((16 * n_sh, 4), dtype=np.float32)
        for sm in range(16):
            sgns = np.array([-1.0 if ((sm >> j) & 1) else 1.0 for j in range(4)], dtype=np.float32)
            full[(sm << sh_bits):((sm + 1) << sh_bits)] = shapes_i8.astype(np.float32) * sgns[None, :]
        return full


# ============================================================================
# 3. Pure-NumPy Direct BF16 Safetensors Reader & IMatrix GGUF Reader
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
    """Lightweight read-only imatrix GGUF reader for Dense W4imA8 Hessian-weighted LS."""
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
                    if at in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
                        sz = {0:1,1:1,7:1,2:2,3:2,4:4,5:4,6:4,10:8,11:8,12:8}[at]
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

    def get_dense_h(self, qz_kind: str, L: int, K: int):
        """Return regularized positive diagonal Hessian H[K] float32, or None if unavailable."""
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
        base = key_map.get(qz_kind)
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
        # Regularize dead/zero calibration channels so zero channels are never dropped
        mean_h = float(np.mean(s2))
        if not math.isfinite(mean_h) or mean_h <= 0.0:
            return None
        h = np.maximum(s2, np.float32(1e-4 * mean_h))
        return (h / np.float32(mean_h)).astype(np.float32)


# ============================================================================
# 4. Exact .qz4 v2 Quantizers, Packers & Bit-Exact Unpackers
# ============================================================================
def pack_w4a8_g32_qz4(w: np.ndarray, H: np.ndarray = None, mse_refine: bool = True):
    """
    Pack [M, K] FP32 into raw .qz4 QUMA_W4A8_G32_SOA (dtype=11) with optional imatrix H[K]:
      qs: [M/32][K/32][32 lanes][4 u32] (linear unsigned 0..15 nibbles k=0..31, q_signed = nib - 8)
      sc: [M/32][K/32][32 lanes] fp16
    Loader transposes & XORs ^0x88888888u -> native Xe2 i8_i4 DPAS!
    """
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


def unpack_w4a8_g32_qz4(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int) -> np.ndarray:
    G = K // 32
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 32, G, 32, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 32, G, 32)
    nibs = np.stack([((qs >> (b * 4)) & 0xF).astype(np.float32) - 8.0 for b in range(8)], axis=-1)
    return (nibs.reshape(M // 32, G, 32, 32) * sc[..., None]).transpose(0, 2, 1, 3).reshape(M, K)


def pack_lm4_g32_qz4(w: np.ndarray, cb: CodebooksP2, H: np.ndarray = None):
    """
    Pack [M, K] FP32 into raw .qz4 QUMA_LM4_G32_SOA (dtype=23, #278 contract):
      Codebook: LM4_i8 [-127, -96, -75, -58, -44, -30, -18, -6, 6, 18, 30, 44, 58, 75, 96, 127]
      Scale:    s_store = (s_opt / 127.0) as fp16 -> exact dequant w = LM4_i8[idx] * s_store
      qs: [M/32][K/32][32 lanes][4 u32] linear 4-bit indices 0..15 (k = 8*w + nib)
      sc: [M/32][K/32][32 lanes] fp16
    """
    M, K = w.shape
    assert M % 32 == 0 and K % 32 == 0
    G = K // 32
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(M, G, 32)
    h = np.ones((1, G, 32), dtype=np.float32) if H is None else np.ascontiguousarray(H, dtype=np.float32).reshape(1, G, 32)
    amax = np.max(np.abs(x), axis=2, keepdims=True)
    lv = cb.lm4_norm
    mids = cb.lm4_mids

    best_err = np.full(amax.shape, 1e38, dtype=np.float64)
    best_idx = np.zeros(x.shape, dtype=np.uint8)
    best_s16 = np.zeros((M, G), dtype=np.float16)

    for c in (0.82, 0.90, 0.96, 1.00):
        s_init = amax[:, :, 0] * np.float32(c)
        inv = np.where(s_init > 0.0, np.float32(1.0) / np.where(s_init > 0.0, s_init, np.float32(1.0)), np.float32(0.0))[:, :, None]
        idx = np.searchsorted(mids, x * inv).astype(np.uint8)
        q = lv[idx]
        q2 = np.sum(h * q * q, axis=2)
        s_opt = np.where(q2 > 0.0, np.sum(h * x * q, axis=2) / np.where(q2 > 0.0, q2, np.float32(1.0)), np.float32(0.0))
        # Store s_store = s_opt / 127.0 in FP16 so LM4_i8[idx] * s_store == w directly!
        s_store = (s_opt * np.float32(1.0 / 127.0)).astype(np.float16)
        sf = s_store.astype(np.float32)[:, :, None] * np.float32(127.0)
        inv = np.where(sf > 0.0, np.float32(1.0) / np.where(sf > 0.0, sf, np.float32(1.0)), np.float32(0.0))
        idx = np.searchsorted(mids, x * inv).astype(np.uint8)
        rec = cb.lm4_f32[idx] * s_store.astype(np.float32)[:, :, None]
        err = np.sum(h.astype(np.float64) * ((x - rec).astype(np.float64) ** 2), axis=2, keepdims=True)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_idx = np.where(m, idx, best_idx)
        best_s16 = np.where(m[:, :, 0], s_store, best_s16)

    q8 = best_idx.reshape(M // 32, 32, G, 4, 8).astype(np.uint32)
    w32 = (
        (q8[..., 0] <<  0) | (q8[..., 1] <<  4) | (q8[..., 2] <<  8) | (q8[..., 3] << 12) |
        (q8[..., 4] << 16) | (q8[..., 5] << 20) | (q8[..., 6] << 24) | (q8[..., 7] << 28)
    )
    qs_bytes = np.ascontiguousarray(w32.transpose(0, 2, 1, 3)).tobytes()
    sc_bytes = np.ascontiguousarray(best_s16.reshape(M // 32, 32, G).transpose(0, 2, 1)).tobytes()
    return qs_bytes, sc_bytes


def unpack_lm4_g32_qz4(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, cb: CodebooksP2) -> np.ndarray:
    G = K // 32
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 32, G, 32, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 32, G, 32)
    nibs = np.stack([((qs >> (b * 4)) & 0xF).astype(np.int32) for b in range(8)], axis=-1)
    vals = cb.lm4_f32[nibs]
    return (vals.reshape(M // 32, G, 32, 32) * sc[..., None]).transpose(0, 2, 1, 3).reshape(M, K)


def _quant_vq4d_rotated(w_rot: np.ndarray, C_norm: np.ndarray, C_T: np.ndarray, C2_half: np.ndarray, rms_f: np.float32, sh_bits: int):
    """
    Vectorized sign-factored 4D VQ quantizer on rotated [M, K] weights (K % 256 == 0).
    Returns:
      codes:   [M, K//256, 64] uint32  where code = (sm << sh_bits) | sh
      s_store: [M, K//256]     float16 where s_store = s_opt / 121.0
    Exact dequantized rotated weight = signed_i8[code] * float(s_store).
    """
    M, K = w_rot.shape
    G = K // 256
    NG = M * G
    x_flat = np.ascontiguousarray(w_rot, dtype=np.float32).reshape(NG, 256)
    g4 = x_flat.reshape(NG, 64, 4)

    # Sign mask sm: bit j == 1 means negative (-val), bit j == 0 means positive (+val)
    neg = g4 < np.float32(0.0)
    sm = (
        neg[..., 0].astype(np.uint32)
        | (neg[..., 1].astype(np.uint32) << np.uint32(1))
        | (neg[..., 2].astype(np.uint32) << np.uint32(2))
        | (neg[..., 3].astype(np.uint32) << np.uint32(3))
    )
    tgt = np.abs(g4)  # [NG, 64, 4]
    s = np.sqrt(np.mean(x_flat * x_flat, axis=1) + np.float32(1e-12)) * rms_f

    # Process in L3-cache-friendly chunks of 256 groups; compute tc @ C_T only ONCE!
    sh_out = np.empty((NG, 64), dtype=np.uint32)
    sc_out = np.empty(NG, dtype=np.float16)
    chk = 256
    for g0 in range(0, NG, chk):
        g1 = min(g0 + chk, NG)
        tc = tgt[g0:g1]
        sc = s[g0:g1].copy()
        c_sz = g1 - g0
        tc_dots = (tc.reshape(-1, 4) @ C_T).reshape(c_sz, 64, -1)
        for _ in range(2):
            idx = np.argmax(tc_dots - sc[:, None, None] * C2_half[None, None, :], axis=2)
            Q = C_norm[idx]
            sc = np.sum(tc * Q, axis=(1, 2)) / (np.sum(Q * Q, axis=(1, 2)) + np.float32(1e-12))
        s16 = (sc * np.float32(1.0 / 121.0)).astype(np.float16)
        sf = s16.astype(np.float32) * np.float32(121.0)
        idx = np.argmax(tc_dots - sf[:, None, None] * C2_half[None, None, :], axis=2).astype(np.uint32)
        sh_out[g0:g1] = idx
        sc_out[g0:g1] = s16

    codes = ((sm << np.uint32(sh_bits)) | sh_out).reshape(M, G, 64)
    return codes, sc_out.reshape(M, G)


def pack_moe_gu_vq4d_s8_qz4(w_exp: np.ndarray, signs_in: np.ndarray, cb: CodebooksP2):
    """
    Pack single MoE GU expert [1024, 2048] ([0:512]=gate, [512:1024]=up) into QUMA_VQ4D_S8_G256_SOA (dtype=24):
      qs: [32 blk16][2 gu][8 grp256][4 sub64][4 u32][16 lane16] = 524,288 B (direct block_read4!)
      sc: [32 blk16][2 gu][8 grp256][16 lane16] fp16            =  16,384 B -> Total = 540,672 B
    """
    assert w_exp.shape == (1024, 2048)
    w_rot = fwht_256(w_exp * signs_in[None, :])
    codes, sc = _quant_vq4d_rotated(w_rot, cb.s8_norm, cb.s8_T, cb.s8_c2_half, cb.s8_rms_f, 4)
    # codes: [1024, 8, 64] -> [2 gu, 32 blk16, 16 lane16, 8 grp256, 4 sub64, 4 u32, 4 bytes]
    c4 = codes.reshape(2, 32, 16, 8, 4, 4, 4)
    u32 = c4[..., 0] | (c4[..., 1] << 8) | (c4[..., 2] << 16) | (c4[..., 3] << 24)
    qs_b = np.ascontiguousarray(u32.transpose(1, 0, 3, 4, 5, 2), dtype=np.uint32).tobytes()
    sc_b = np.ascontiguousarray(sc.reshape(2, 32, 16, 8).transpose(1, 0, 3, 2), dtype=np.float16).tobytes()
    assert len(qs_b) == 524288 and len(sc_b) == 16384
    return qs_b, sc_b


def unpack_moe_gu_vq4d_s8_qz4(qs_bytes: bytes, sc_bytes: bytes, signs_in: np.ndarray, cb: CodebooksP2) -> np.ndarray:
    u32 = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(32, 2, 8, 4, 4, 16)
    sc  = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(32, 2, 8, 16)
    # Transpose back to [2 gu, 32 blk16, 16 lane16, 8 grp256, 4 sub64, 4 u32]
    ut = u32.transpose(1, 0, 5, 2, 3, 4)
    c4 = np.stack([(ut >> (b * 8)) & 0xFF for b in range(4)], axis=-1).reshape(1024, 8, 64)
    v  = cb.s8_full[c4].reshape(1024, 8, 256)
    sct = sc.transpose(1, 0, 3, 2).reshape(1024, 8, 1)
    return fwht_256((v * sct).reshape(1024, 2048)) * signs_in[None, :]


def _pack_s10_sub64_4plus1(codes_sub64: np.ndarray) -> np.ndarray:
    """
    Pack [..., 16] uint32 10-bit codes into [..., 5] uint32 (LOCKED Option A 4+1 zero-cross-word):
      u32[0..3]: 4 sequential low-8b bytes (c[4*w+b] & 0xFF) << (8*b)
      u32[4]:    16 high-2b crumbs ((c[i] >> 8) & 3) << (2*i)
    """
    lo = codes_sub64 & np.uint32(0xFF)
    hi = (codes_sub64 >> np.uint32(8)) & np.uint32(0x3)
    out = np.empty((*codes_sub64.shape[:-1], 5), dtype=np.uint32)
    for w in range(4):
        out[..., w] = (
            lo[..., 4 * w + 0]
            | (lo[..., 4 * w + 1] << np.uint32(8))
            | (lo[..., 4 * w + 2] << np.uint32(16))
            | (lo[..., 4 * w + 3] << np.uint32(24))
        )
    w4 = np.zeros(codes_sub64.shape[:-1], dtype=np.uint32)
    for i in range(16):
        w4 |= hi[..., i] << np.uint32(2 * i)
    out[..., 4] = w4
    return out


def _unpack_s10_sub64_4plus1(u5: np.ndarray) -> np.ndarray:
    """Inverse of _pack_s10_sub64_4plus1: [..., 5] u32 -> [..., 16] int32 10-bit codes."""
    w4 = u5[..., 4]
    out = np.empty((*u5.shape[:-1], 16), dtype=np.int32)
    for i in range(16):
        lo = (u5[..., i >> 2] >> np.uint32((i & 3) * 8)) & np.uint32(0xFF)
        hi = (w4 >> np.uint32(2 * i)) & np.uint32(0x3)
        out[..., i] = (lo | (hi << np.uint32(8))).astype(np.int32)
    return out


def pack_moe_gu_vq4d_s10_qz4(w_exp: np.ndarray, signs_in: np.ndarray, cb: CodebooksP2):
    """
    Pack single MoE GU expert [1024, 2048] into QUMA_VQ4D_S10_G256_SOA (dtype=25):
      qs: [32 blk16][2 gu][8 grp256][4 sub64][5 u32][16 lane16] = 655,360 B
      sc: [32 blk16][2 gu][8 grp256][16 lane16] fp16            =  16,384 B -> Total = 671,744 B
    """
    assert w_exp.shape == (1024, 2048)
    w_rot = fwht_256(w_exp * signs_in[None, :])
    codes, sc = _quant_vq4d_rotated(w_rot, cb.s10_norm, cb.s10_T, cb.s10_c2_half, cb.s10_rms_f, 6)
    u5 = _pack_s10_sub64_4plus1(codes.reshape(2, 32, 16, 8, 4, 16))  # [2, 32, 16, 8, 4, 5]
    qs_b = np.ascontiguousarray(u5.transpose(1, 0, 3, 4, 5, 2), dtype=np.uint32).tobytes()
    sc_b = np.ascontiguousarray(sc.reshape(2, 32, 16, 8).transpose(1, 0, 3, 2), dtype=np.float16).tobytes()
    assert len(qs_b) == 655360 and len(sc_b) == 16384
    return qs_b, sc_b


def unpack_moe_gu_vq4d_s10_qz4(qs_bytes: bytes, sc_bytes: bytes, signs_in: np.ndarray, cb: CodebooksP2) -> np.ndarray:
    u5 = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(32, 2, 8, 4, 5, 16)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(32, 2, 8, 16)
    ut = u5.transpose(1, 0, 5, 2, 3, 4)  # [2, 32, 16, 8, 4, 5]
    c16 = _unpack_s10_sub64_4plus1(ut).reshape(1024, 8, 64)
    v = cb.s10_full[c16].reshape(1024, 8, 256)
    sct = sc.transpose(1, 0, 3, 2).reshape(1024, 8, 1)
    return fwht_256((v * sct).reshape(1024, 2048)) * signs_in[None, :]


def pack_moe_dn_vq4d_s10_qz4(w_exp: np.ndarray, signs_mid: np.ndarray, cb: CodebooksP2):
    """
    Pack single MoE DN expert [2048, 512] into QUMA_VQ4D_S10_G256_SOA (dtype=25):
      qs: [128 blk16][2 grp256][4 sub64][5 u32][16 lane16] = 327,680 B
      sc: [128 blk16][2 grp256][16 lane16] fp16            =   8,192 B -> Total = 335,872 B
    """
    assert w_exp.shape == (2048, 512)
    w_rot = fwht_256(w_exp * signs_mid[None, :])
    codes, sc = _quant_vq4d_rotated(w_rot, cb.s10_norm, cb.s10_T, cb.s10_c2_half, cb.s10_rms_f, 6)
    u5 = _pack_s10_sub64_4plus1(codes.reshape(128, 16, 2, 4, 16))  # [128, 16, 2, 4, 5]
    qs_b = np.ascontiguousarray(u5.transpose(0, 2, 3, 4, 1), dtype=np.uint32).tobytes()
    sc_b = np.ascontiguousarray(sc.reshape(128, 16, 2).transpose(0, 2, 1), dtype=np.float16).tobytes()
    assert len(qs_b) == 327680 and len(sc_b) == 8192
    return qs_b, sc_b


def unpack_moe_dn_vq4d_s10_qz4(qs_bytes: bytes, sc_bytes: bytes, signs_mid: np.ndarray, cb: CodebooksP2) -> np.ndarray:
    u5 = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(128, 2, 4, 5, 16)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(128, 2, 16)
    ut = u5.transpose(0, 4, 1, 2, 3)  # [128, 16, 2, 4, 5]
    c16 = _unpack_s10_sub64_4plus1(ut).reshape(2048, 2, 64)
    v = cb.s10_full[c16].reshape(2048, 2, 256)
    sct = sc.transpose(0, 2, 1).reshape(2048, 2, 1)
    return fwht_256((v * sct).reshape(2048, 512)) * signs_mid[None, :]


# ============================================================================
# 5. Header, Directory & Exact 851-Tensor Layout Plan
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
    assert len(hdr) <= 512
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
    if preset == "p2-deep14":
        return ("vq4d_s10" if L in P2_DEEP14_S10_GU_LAYERS else "vq4d_s8"), "vq4d_s10"
    if preset == "p2-zero":
        return "vq4d_s8", "vq4d_s10"
    raise ValueError(f"Unknown preset: {preset}")


def preset_moe_mode_enum(preset: str) -> int:
    return {
        "p2-deep14": QUMA_MOE_P2_DEEP14_VQ4D,
        "p2-zero":   QUMA_MOE_P2_ZERO_VQ4D,
    }[preset]


def build_qz4_plan(preset: str):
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
        gu_ex = 540672 if gu_kind == "vq4d_s8" else 671744
        dn_ex = 335872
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
# 6. Full Streaming Conversion (Peak Host RAM < 1.5 GiB, Multi-Threaded)
# ============================================================================
def convert_bf16_to_qz4_p2(args):
    t0 = time.perf_counter()
    cb = CodebooksP2(args.codebooks)
    st = Bf16SafetensorsReader(args.bf16_dir)
    im = IMatrixGGUF(args.imatrix)

    placed, total_gpu_b = build_qz4_plan(args.preset)
    cpu_b = align_up(248320 * 2048 * 2)
    n_tensors = len(placed) + 1
    gpu_off = align_up(512 + n_tensors * 128)
    cpu_off = gpu_off + total_gpu_b

    # Exact Arc 140V VRAM accounting (#276 verified):
    #   TargetWeights (gpu_arena + 0.0101 GiB SoA) + State(4096) 0.1398 + Scratch(N=128) 0.0850 + DF2 0.2878
    exp_vram_gib = (total_gpu_b / 1073741824.0) + 0.0101 + 0.1398 + 0.0850 + 0.2878
    tot_vram_gib = exp_vram_gib + 0.4000
    print(f"[Quma-Xe2 P2 Convert] Preset={args.preset} | Version={QUMA_VERSION} | Tensors={n_tensors} | Threads={args.threads}")
    print(f"[Quma-Xe2 P2 Convert] IMatrix={'ON (' + str(len(im.entries)) + ' entries)' if im.entries else 'OFF (uniform)'}")
    print(f"[Quma-Xe2 P2 Convert] GPU Arena = {total_gpu_b/1073741824:.4f} GiB | CPU tok_embd = {cpu_b/1073741824:.4f} GiB | Total File = {(cpu_off+cpu_b)/1073741824:.4f} GiB")
    print(f"[Quma-Xe2 P2 Convert] Arc 140V VRAM (ctx=4096, N=128 PF, W8A8 DF2): Exp={exp_vram_gib:.4f} GiB | Strict(+0.40G Drv)={tot_vram_gib:.4f} GiB (limit 11.00 GiB)")

    if args.dry_run:
        ple_mults, ple_offs, ple_vocabs = st.get_ple_meta()
        print(f"[DRY-RUN PASS] PLE mults={ple_mults} | dir_off=512 | gpu_off={gpu_off} | cpu_off={cpu_off} | shards={len(st.headers)}")
        return

    if not args.out:
        sys.exit("Specify --out <path.qz4> (or use --dry-run / --verify-layer0 / --verify-layer37)")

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
            descs.append(pack_qz4_desc(name, dtype, flags, dims, cursor, len(blob), sc_off, L, stride))
            cursor += len(blob) + pad

        def pack_dense_im(w, kind, L):
            nonlocal im_hits
            H = im.get_dense_h(kind, L, w.shape[1])
            if H is not None:
                im_hits += 1
            return pack_w4a8_g32_qz4(w, H=H, mse_refine=True)

        for name, kind, L, dims, est_nb, exp_off in placed:
            lp = f"model.language_model.layers.{L}"

            if kind == "head_hc_norm":
                arr = st.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight") + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("head_hc_down", "head_hc_up"):
                sub = "down" if kind == "head_hc_down" else "up"
                w = st.read_f32(f"model.language_model.hyper_connection_mixer.input_mix_weight_{sub}.weight")
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "lm_head":
                M, K = 248320, 2048
                H_lm = im.get_dense_h("lm_head", L, K)
                qs_parts, sc_parts = [], []
                for r0 in range(0, M, 16384):
                    r1 = min(r0 + 16384, M)
                    sub = st.read_rows_f32("lm_head.weight", r0, r1)
                    qc, sc_c = pack_lm4_g32_qz4(sub, cb, H=H_lm)
                    qs_parts.append(qc)
                    sc_parts.append(sc_c)
                blob = b"".join(qs_parts) + b"".join(sc_parts)
                emit_gpu(name, QUMA_LM4_G32_SOA, 0, dims, blob, M * K // 2, L, 0, exp_off)
                print(f"  [GLOBAL] lm_head LM4_G32 (dtype=23) packed ({len(blob)/1048576:.1f} MiB, {time.perf_counter()-t0:.1f}s)", flush=True)
            elif kind in ("hc_attn_norm", "hc_ffn_norm"):
                sub = "attn_hyper_connection" if kind == "hc_attn_norm" else "mlp_hyper_connection"
                arr = st.read_f32(f"{lp}.{sub}.hc_norm.weight") + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("hc_attn_down", "hc_ffn_down", "hc_attn_up", "hc_ffn_up"):
                sub = "attn_hyper_connection" if "attn" in kind else "mlp_hyper_connection"
                du  = "down" if kind.endswith("_down") else "up"
                w = st.read_f32(f"{lp}.{sub}.input_mix_weight_{du}.weight")
                qs, sc = pack_dense_im(w, kind, L)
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
                qs, sc = pack_dense_im(w, kind, L)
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
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "attn_qkv":
                w = np.concatenate([
                    st.read_f32(f"{lp}.self_attn.q_proj.weight"),
                    st.read_f32(f"{lp}.self_attn.k_proj.weight"),
                    st.read_f32(f"{lp}.self_attn.v_proj.weight"),
                ], axis=0)
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind in ("attn_q_norm", "attn_k_norm"):
                kn = "q_norm" if kind == "attn_q_norm" else "k_norm"
                arr = st.read_f32(f"{lp}.self_attn.{kn}.weight").reshape(256) + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind == "attn_o":
                w = st.read_f32(f"{lp}.self_attn.o_proj.weight")
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "idx_qk":
                w = st.read_f32(f"{lp}.self_attn.indexer.index_qk_proj.weight")
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind in ("idx_q_norm", "idx_k_norm"):
                kn = "q_layernorm" if kind == "idx_q_norm" else "k_layernorm"
                arr = st.read_f32(f"{lp}.self_attn.indexer.{kn}.weight").reshape(128) + np.float32(1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("ple_key", "ple_value"):
                kn = "key_proj" if kind == "ple_key" else "value_proj"
                w = st.read_f32(f"model.language_model.layers.1.ple.{kn}.weight")
                qs, sc = pack_dense_im(w, kind, 1)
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
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "shexp_dn":
                w = st.read_f32(f"{lp}.mlp.shared_expert.down_proj.weight")
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A8_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off)
            elif kind == "shexp_gate":
                arr = st.read_f32(f"{lp}.mlp.shared_expert_gate.weight")
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off)
            elif kind in ("moe_gu", "moe_dn"):
                is_dn = (kind == "moe_dn")
                gu_kind, _ = resolve_layer_moe(args.preset, L)
                if not is_dn:
                    if gu_kind == "vq4d_s8":
                        dt, sc_off, stride_ex = QUMA_VQ4D_S8_G256_SOA, 524288, 540672
                        fn = lambda arr_e: pack_moe_gu_vq4d_s8_qz4(arr_e, signs_in, cb)
                    else:
                        dt, sc_off, stride_ex = QUMA_VQ4D_S10_G256_SOA, 655360, 671744
                        fn = lambda arr_e: pack_moe_gu_vq4d_s10_qz4(arr_e, signs_in, cb)
                    st_key = f"{lp}.mlp.experts.gate_up_proj"
                else:
                    dt, sc_off, stride_ex = QUMA_VQ4D_S10_G256_SOA, 327680, 335872
                    fn = lambda arr_e: pack_moe_dn_vq4d_s10_qz4(arr_e, signs_mid, cb)
                    st_key = f"{lp}.mlp.experts.down_proj"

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
                descs.append(pack_qz4_desc(name, dt, QUMA_FLAG_FWHT_256, dims, start_off, nbytes, sc_off, L, stride_ex))
                cursor += nbytes + pad
                if is_dn:
                    tag = "S10" if gu_kind == "vq4d_s10" else "S8 "
                    print(f"  [Layer {L:2d}/39 GU={tag} DN=S10] GPU={cursor/1073741824:.3f}/{total_gpu_b/1073741824:.3f} GiB | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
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
        descs.append(pack_qz4_desc("tok_embd", QUMA_F16, QUMA_FLAG_ON_CPU, [248320, 2048], 0, emb_nbytes, 0, 0xFFFFFFFF, 0))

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
    print(f"\n[DONE] Wrote {out_path} ({out_path.stat().st_size/1073741824:.4f} GiB, {len(descs)} tensors, imatrix_hits={im_hits}) in {dt_s:.1f}s!")


# ============================================================================
# 7. Bit-Exact Roundtrip & Accuracy Verification Gate (L0/L1/L3/L37 + lm_head)
# ============================================================================
def verify_layers(args):
    t0 = time.perf_counter()
    cb = CodebooksP2(args.codebooks)
    st = Bf16SafetensorsReader(args.bf16_dir)
    im = IMatrixGGUF(args.imatrix)
    signs_in  = make_rademacher(2048, 2026)
    signs_mid = make_rademacher(512,  2027)

    placed, total_gpu_b = build_qz4_plan(args.preset)
    cpu_b = align_up(248320 * 2048 * 2)
    gpu_off = align_up(512 + (len(placed) + 1) * 128)
    ple_mults, ple_offs, ple_vocabs = st.get_ple_meta()
    hdr_b = pack_qz4_header(len(placed) + 1, preset_moe_mode_enum(args.preset), gpu_off, total_gpu_b, gpu_off + total_gpu_b, cpu_b, ple_mults, ple_offs, ple_vocabs)
    assert len(hdr_b) == 512

    print(f"=== [Quma-Xe2 P2 Accuracy & Bit-Pack Gate | preset={args.preset} | imatrix={'ON' if im.entries else 'OFF'}] ===")
    print(f"  [PLAN] version={QUMA_VERSION} | n_tensors={len(placed)+1} | gpu_arena={total_gpu_b/1073741824:.4f} GiB ({total_gpu_b} B) | cpu_arena={cpu_b/1073741824:.4f} GiB")

    # 1. Bit-exact roundtrip unit check on synthetic 4+1 S10 packing across all 1024 codes
    rng = np.random.default_rng(77)
    rand_c = rng.integers(0, 1024, size=(128, 16), dtype=np.uint32)
    u5 = _pack_s10_sub64_4plus1(rand_c)
    rec_c = _unpack_s10_sub64_4plus1(u5)
    assert np.array_equal(rand_c, rec_c), "S10 4+1 bit-pack roundtrip mismatch!"
    print("  [PACK] VQ4D-S10 4+1 zero-cross-word 10-bit pack/unpack roundtrip: 0/2048 diffs (PASS)!")

    # Optional reference .qz4 v2 verification
    ref_f = None
    ref_descs = {}
    ref_gpu_off = 0
    if args.ref_qz4 and Path(args.ref_qz4).is_file():
        ref_f = open(args.ref_qz4, "rb")
        rh = ref_f.read(512)
        assert rh == hdr_b, "512B QumaHeader mismatch vs ref .qz4 v2!"
        rv = struct.unpack("<Q33I2f3Q16I16I5Q", rh[:8 + 33 * 4 + 8 + 24 + 128 + 40])
        assert rv[0] == QUMA_MAGIC and rv[1] == QUMA_VERSION
        ref_gpu_off = rv[72]
        ref_f.seek(rv[71])
        for _ in range(rv[2]):
            d = struct.unpack("<64s3I4I3Q3I", ref_f.read(128))
            ref_descs[d[0].split(b"\0", 1)[0].decode()] = d
        print(f"  [REF ] 512B QumaHeader v2 matches {args.ref_qz4} BYTE-FOR-BYTE (0 diffs)!")

    def rd_ref(nm):
        if not ref_f or nm not in ref_descs:
            return None, None
        d = ref_descs[nm]
        ref_f.seek(ref_gpu_off + d[8])
        return ref_f.read(d[9]), d

    # 2. lm_head LM4_G32 (dtype=23) check
    w_lm = st.read_rows_f32("lm_head.weight", 0, 16384)
    qs_lm, sc_lm = pack_lm4_g32_qz4(w_lm, cb, H=None)
    rec_lm = unpack_lm4_g32_qz4(qs_lm, sc_lm, 16384, 2048, cb)
    assert np.all(np.isfinite(rec_lm)), "NaN/Inf in lm_head!"
    sq_lm = sqnr_db(w_lm, rec_lm)
    assert sq_lm >= 21.5, f"Low lm_head LM4 SQNR: {sq_lm:.3f}"
    print(f"  {'lm_head[0:16384]':20s} [16384, 2048]  LM4_G32(23)  : uSQNR={sq_lm:6.3f} dB (PASS)")

    # 3. Dense W4imA8 (dtype=11) checks on L0, L1, L3
    def check_dense(lbl, kind, L, w_bf):
        H = im.get_dense_h(kind, L, w_bf.shape[1])
        qs, sc = pack_w4a8_g32_qz4(w_bf, H=H, mse_refine=True)
        rec = unpack_w4a8_g32_qz4(qs, sc, w_bf.shape[0], w_bf.shape[1])
        assert np.all(np.isfinite(rec)), f"NaN/Inf in {lbl}"
        su = sqnr_db(w_bf, rec)
        sh = sqnr_db(w_bf, rec, H) if H is not None else su
        ref_s = ""
        raw_r, dr = rd_ref(lbl)
        if raw_r is not None:
            assert dr[1] == QUMA_W4A8_G32_SOA
            rec_r = unpack_w4a8_g32_qz4(raw_r[:dr[10]], raw_r[dr[10]:], w_bf.shape[0], w_bf.shape[1])
            md = float(np.max(np.abs(rec - rec_r)))
            assert md == 0.0, f"Ref mismatch on {lbl}: {md}"
            ref_s = " | ref=0.000e+00"
        print(f"  {lbl:20s} {str(list(w_bf.shape)):14s} W4imA8(11)   : uSQNR={su:6.3f} dB | H-SQNR={sh:6.3f} dB{ref_s}")

    if args.verify_layer0:
        check_dense("L0.hc_attn_down", "hc_attn_down", 0, st.read_f32("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"))
        check_dense("L0.hc_attn_up",   "hc_attn_up",   0, st.read_f32("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight"))
        w_qkvz = np.concatenate([
            st.read_f32("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            st.read_f32("model.language_model.layers.0.linear_attn.in_proj_z.weight"),
        ], axis=0)
        check_dense("L0.gdn_qkvz",  "gdn_qkvz",  0, w_qkvz)
        check_dense("L0.gdn_out",   "gdn_out",   0, st.read_f32("model.language_model.layers.0.linear_attn.out_proj.weight"))
        check_dense("L1.ple_value", "ple_value", 1, st.read_f32("model.language_model.layers.1.ple.value_proj.weight"))
        check_dense("L3.attn_o",    "attn_o",    3, st.read_f32("model.language_model.layers.3.self_attn.o_proj.weight"))

    # 4. MoE layer checks (L0 -> S8 GU + S10 DN; L37 -> S10 GU + S10 DN under p2-deep14!)
    check_layers = []
    if args.verify_layer0:
        check_layers.append(0)
    if args.verify_layer37:
        check_layers.append(37)
    for L in check_layers:
        lp = f"model.language_model.layers.{L}"
        gu_kind, _ = resolve_layer_moe(args.preset, L)
        gu_bf = st.read_experts_f32(f"{lp}.mlp.experts.gate_up_proj", 0, 4)
        dn_bf = st.read_experts_f32(f"{lp}.mlp.experts.down_proj",    0, 4)
        gu_recs, dn_recs = [], []
        for e in range(4):
            if gu_kind == "vq4d_s8":
                q, s = pack_moe_gu_vq4d_s8_qz4(gu_bf[e], signs_in, cb)
                rec = unpack_moe_gu_vq4d_s8_qz4(q, s, signs_in, cb)
                exp_dt, exp_st, exp_sc = QUMA_VQ4D_S8_G256_SOA, 540672, 524288
            else:
                q, s = pack_moe_gu_vq4d_s10_qz4(gu_bf[e], signs_in, cb)
                rec = unpack_moe_gu_vq4d_s10_qz4(q, s, signs_in, cb)
                exp_dt, exp_st, exp_sc = QUMA_VQ4D_S10_G256_SOA, 671744, 655360
            assert len(q) == exp_sc and len(q) + len(s) == exp_st
            assert np.all(np.isfinite(rec))
            gu_recs.append(rec)

            qd, sd = pack_moe_dn_vq4d_s10_qz4(dn_bf[e], signs_mid, cb)
            recd = unpack_moe_dn_vq4d_s10_qz4(qd, sd, signs_mid, cb)
            assert len(qd) == 327680 and len(qd) + len(sd) == 335872
            assert np.all(np.isfinite(recd))
            dn_recs.append(recd)

        s_gu = sqnr_db(gu_bf, np.stack(gu_recs, axis=0))
        s_dn = sqnr_db(dn_bf, np.stack(dn_recs, axis=0))
        min_gu = 9.85 if gu_kind == "vq4d_s8" else 12.60
        assert s_gu >= min_gu, f"Low L{L} GU SQNR: {s_gu:.3f} < {min_gu}"
        assert s_dn >= 12.60, f"Low L{L} DN SQNR: {s_dn:.3f} < 12.60"

        gu_ref_s, dn_ref_s = "", ""
        raw_gu, d_gu = rd_ref(f"L{L}.moe_gu")
        if raw_gu is not None:
            assert d_gu[1] == exp_dt and d_gu[10] == exp_sc and d_gu[12] == exp_st
            r_gu = []
            for e in range(4):
                sl = raw_gu[e * exp_st:(e + 1) * exp_st]
                if gu_kind == "vq4d_s8":
                    r_gu.append(unpack_moe_gu_vq4d_s8_qz4(sl[:exp_sc], sl[exp_sc:], signs_in, cb))
                else:
                    r_gu.append(unpack_moe_gu_vq4d_s10_qz4(sl[:exp_sc], sl[exp_sc:], signs_in, cb))
            md = float(np.max(np.abs(np.stack(gu_recs) - np.stack(r_gu))))
            assert md == 0.0, f"L{L}.moe_gu ref diff: {md}"
            gu_ref_s = " | ref=0.000e+00"
        raw_dn, d_dn = rd_ref(f"L{L}.moe_dn")
        if raw_dn is not None:
            assert d_dn[1] == QUMA_VQ4D_S10_G256_SOA and d_dn[10] == 327680 and d_dn[12] == 335872
            r_dn = [unpack_moe_dn_vq4d_s10_qz4(raw_dn[e*335872:e*335872+327680], raw_dn[e*335872+327680:(e+1)*335872], signs_mid, cb) for e in range(4)]
            md = float(np.max(np.abs(np.stack(dn_recs) - np.stack(r_dn))))
            assert md == 0.0, f"L{L}.moe_dn ref diff: {md}"
            dn_ref_s = " | ref=0.000e+00"

        print(f"  {f'L{L}.moe_gu[0:4]':20s} [4, 1024, 2048] {gu_kind:12s} : uSQNR={s_gu:6.3f} dB{gu_ref_s}")
        print(f"  {f'L{L}.moe_dn[0:4]':20s} [4, 2048, 512]  {'vq4d_s10':12s} : uSQNR={s_dn:6.3f} dB{dn_ref_s}")

    if ref_f is not None:
        ref_f.close()
    print(f"=== [PASS] P2 Accuracy & Bit-Pack Gate verified in {time.perf_counter()-t0:.2f}s! ===")


def main():
    default_cb = str(Path(__file__).resolve().parent / "gaussian_codebooks.json")
    ap = argparse.ArgumentParser(description="Quma-Xe2 Standalone BF16 -> .qz4 v2 (P2-Deep14-Strict11) Converter")
    ap.add_argument("--bf16-dir", required=True, help="Directory with model.safetensors.index.json & model-00011..00033.safetensors")
    ap.add_argument("--codebooks", default=default_cb, help="Path to gaussian_codebooks.json")
    ap.add_argument("--imatrix", default=None, help="Optional calibration imatrix GGUF (qwen4_imatrix.gguf) for Dense W4imA8")
    ap.add_argument("--out", default=None, help="Output .qz4 v2 file path")
    ap.add_argument("--preset", choices=("p2-deep14", "p2-zero"), default="p2-deep14",
                    help="P2 preset (default: p2-deep14 = L0..25 S8 GU, L26..39 S10 GU, L0..39 S10 DN)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4), help="Worker threads for expert packing")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan, offsets & VRAM budget without writing")
    ap.add_argument("--verify-layer0", action="store_true", help="Run L0/L1/L3 + lm_head accuracy & bit-pack gate")
    ap.add_argument("--verify-layer37", action="store_true", help="Run L37 Deep-14 S10 GU/DN accuracy & bit-pack gate")
    ap.add_argument("--ref-qz4", default=None, help="Optional reference .qz4 v2 file to verify 0.000e+00 byte parity")
    args = ap.parse_args()

    if args.verify_layer0 or args.verify_layer37:
        verify_layers(args)
        return
    convert_bf16_to_qz4_p2(args)


if __name__ == "__main__":
    main()
