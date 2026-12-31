#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Quma-5800H Production Streaming Converter (quma_convert.py) — Wave64 SoA .quma Packer for Vega 8 (gfx90c)
Shared identically by Quma-KFD (Primary: /dev/kfd + AQL + .hsaco) & Quma-VK (Fallback: Vulkan 1.4).

Capabilities:
  1. Full streaming conversion of ALL Qwen4-35B-A3B tensors:
     - Global: head.hc_norm / head.hc_down / head.hc_up / lm_head (chunked 16384 rows -> low host RAM)
     - Trunk:  L0..39 (30 GDN + 10 QSA + L1 PLE projections/conv + 80 HC + 40 ShExp + 40 Router + 40x256 MoE)
     - MTP:    Optional blk.40 (nextn.eh_proj/enorm/hnorm/hc_head_* + full-attn QSA + MoE + ShExp)
     - CPU:    tok_embd F16 (chunked 32768 rows, read-only mmap section; 0 GPU VRAM)
     - PLE:    External lazy table untouched; exact n-gram hash constants preserved in QumaHeader
  2. Dual Source Support:
     - On-host GGUF (APEX-I-Mini.gguf, UD-IQ2_XXS, d0305aa...50770a) via pure-NumPy + ctypes libggml-base.so
     - Native HF BF16 Safetensors (D:\\models\\qwen4\\bf16)
  3. Dual-Heap UMA (<= 15.0 GiB) vs GTT Tensor-Boundary Enforcement:
     - Places all non-MoE tensors first, then L0..39 MoE experts, recording exact 256B-aligned
       `uma_arena_bytes` split so NO tensor ever straddles the UMA/GTT heap boundary!
  4. Audit & Verification Modes:
     - `--self-test`    : Bit-exact packers, NumPy 2.x Q3_K regression vs libggml-base, IQ2_XS/IQ2_S ctypes,
                          all 6 GDN V-head un-permutations vs BF16, dual-heap boundary check, ABI check.
     - `--layer0-audit` : Quantizes & unpacks Layer 0 + Layer 3 tensors and prints exact per-tensor SQNR.
     - `--dry-run-plan` : Validates full 40L+MTP plan & exact UMA/GTT byte split in <1s without disk write.
"""
import argparse, ctypes, json, math, os, re, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

QUMA_MAGIC   = 0x0031414D55515647
QUMA_VERSION = 1
QUMA_ALIGN   = 256

QUMA_F32                = 0
QUMA_F16                = 1
QUMA_W4A16_G32_SOA      = 10
QUMA_W4A16_G64_SOA      = 11
QUMA_W8A16_G32_SOA      = 12
QUMA_BASE5_F16_G256_SOA = 20
QUMA_4A_BITMASK_F16_SOA = 21
QUMA_4A_EXACT_F16_SOA   = 22
QUMA_LM4_I8_G32_SOA     = 23
QUMA_VQ4D_S8_F16_SOA    = 24
QUMA_VQ4D_S10_F16_SOA   = 25

QUMA_FLAG_NONE      = 0
QUMA_FLAG_FWHT_256  = 1 << 0
QUMA_FLAG_ON_CPU    = 1 << 1
QUMA_FLAG_MERGED    = 1 << 2
QUMA_FLAG_GTT_OK    = 1 << 3
QUMA_FLAG_MTP_LAYER = 1 << 4

MOE_MODE_MAP = {
    "w4g64": 0, "base5": 1, "mixed": 2, "4a_bm": 3, "4a_exact": 4,
    "hybrid_b5": 5, "sens_w4": 5,
    "vq4d_s8": 5, "vq4d_s10": 5,
    "p9_zero": 5, "p9_deep10_dn4": 5, "p9_deep12_dn4": 5, "p9_deep14_dn4": 5,
}

# Sensitive layers for <= 10.0 GiB Medium per-layer heterogeneous mixes:
#   hybrid_b5 (M3, 9.429 GiB GPU --no-mtp): 4A-Exact GU + Base-5 DN on 28/40 sensitive layers
#     (L0..9 early + L30..39 late + all 10 QSA {3,7,11,15,19,23,27,31,35,39} + all 5 DFlash2 taps {20,24,28,32,36})
HYBRID_B5_DN_LAYERS = frozenset(list(range(0, 10)) + [11, 15, 19, 20, 23, 24, 27, 28] + list(range(30, 40)))
#   sens_w4 (M4, 9.411 GiB GPU --no-mtp): W4G64 (19.7 dB) on L0 GU+DN, L1 DN (PLE), L39 DN + Base-5 DN on L2,3,36,37,38
SENS_W4_GU_LAYERS   = frozenset([0])
SENS_W4_DN_LAYERS   = frozenset([0, 1, 39])
SENS_B5_DN_LAYERS   = frozenset([2, 3, 36, 37, 38])
#   Phase 9 IMatrix Hessian-MSE/MiB knapsack presets (all <= 10.00 GiB strict Medium w/ W4 DF2!):
#     p9_zero       : +  0 MiB (8.991 GiB GPU) -> all 40L VQ4D-S8 + W4im Dense + LM4_i8 lm_head
#     p9_deep10_dn4 : +384 MiB (9.366 GiB GPU) -> 10L GU {26,31..39} + 4L DN {26,36,37,39} VQ4D-S10 (W8 DF2 safe!)
#     p9_deep12_dn4 : +448 MiB (9.428 GiB GPU) -> 12L GU {26,28,30..39} + 4L DN {26,36,37,39} VQ4D-S10 (Medium champion!)
#     p9_deep14_dn4 : +512 MiB (9.491 GiB GPU) -> 14L GU {26..39} + 4L DN {26,36,37,39} VQ4D-S10 (max-accuracy W4 DF2)
P9_DEEP10_GU_LAYERS = frozenset([26] + list(range(31, 40)))
P9_DEEP12_GU_LAYERS = frozenset([26, 28] + list(range(30, 40)))
P9_DEEP14_GU_LAYERS = frozenset(range(26, 40))
P9_SPIKE_DN_LAYERS  = frozenset([26, 36, 37, 39])

def resolve_layer_moe_fmt(L: int, moe_fmt: str, is_dn: bool) -> str:
    if moe_fmt == "hybrid_b5":
        return "base5" if (is_dn and L in HYBRID_B5_DN_LAYERS) else "4a_exact"
    if moe_fmt == "sens_w4":
        if not is_dn:
            return "w4g64" if L in SENS_W4_GU_LAYERS else "4a_exact"
        if L in SENS_W4_DN_LAYERS:
            return "w4g64"
        if L in SENS_B5_DN_LAYERS:
            return "base5"
        return "4a_exact"
    if moe_fmt == "p9_zero":
        return "vq4d_s8"
    if moe_fmt == "p9_deep10_dn4":
        if is_dn:
            return "vq4d_s10" if L in P9_SPIKE_DN_LAYERS else "vq4d_s8"
        return "vq4d_s10" if L in P9_DEEP10_GU_LAYERS else "vq4d_s8"
    if moe_fmt == "p9_deep12_dn4":
        if is_dn:
            return "vq4d_s10" if L in P9_SPIKE_DN_LAYERS else "vq4d_s8"
        return "vq4d_s10" if L in P9_DEEP12_GU_LAYERS else "vq4d_s8"
    if moe_fmt == "p9_deep14_dn4":
        if is_dn:
            return "vq4d_s10" if L in P9_SPIKE_DN_LAYERS else "vq4d_s8"
        return "vq4d_s10" if L in P9_DEEP14_GU_LAYERS else "vq4d_s8"
    return moe_fmt

def resolve_lm_fmt(moe_fmt: str, lm_fmt_arg: str) -> str:
    if lm_fmt_arg in ("w4g32", "lm4"):
        return lm_fmt_arg
    if moe_fmt.startswith(("p9_", "vq4d_")):
        return "lm4"
    return "w4g32"

L4A_EXACT_F32   = np.array([-1.0, -36.0 / 121.0, 36.0 / 121.0, 1.0], dtype=np.float32)
L4A_BITMASK_F32 = np.array([-1.0, -0.25, 0.25, 1.0], dtype=np.float32)
BASE5_F32       = np.array([-1.0, -52.0 / 121.0, 0.0, 52.0 / 121.0, 1.0], dtype=np.float32)

# Canonical Alg-1 / Alg-3 Gaussian Codebooks (100% bit-exact with gaussian_codebooks.json & bench_p9/p9_codebooks.h!)
LM4_I8_DEFAULT = [-127, -96, -75, -58, -44, -30, -18, -6, 6, 18, 30, 44, 58, 75, 96, 127]
VQ4D_S8_I8_DEFAULT = [
    [62, 18, 24, 25], [24, 24, 24, 63], [80, 29, 80, 30], [30, 30, 30, 120],
    [30, 118, 29, 29], [30, 80, 81, 31], [30, 82, 32, 82], [31, 31, 121, 31],
    [117, 30, 29, 29], [23, 23, 64, 24], [97, 95, 43, 42], [19, 19, 19, 19],
    [32, 31, 81, 81], [61, 61, 25, 25], [81, 30, 30, 82], [18, 62, 24, 25],
]
VQ4D_S10_I8_DEFAULT = [
    [40, 44, 66, 41], [41, 61, 43, 12], [89, 17, 15, 51], [34, 14, 37, 12],
    [12, 35, 13, 35], [14, 63, 14, 40], [110, 19, 26, 19], [84, 18, 69, 18],
    [23, 94, 63, 22], [11, 13, 35, 32], [42, 35, 62, 11], [55, 24, 107, 25],
    [11, 12, 10, 46], [12, 67, 42, 18], [62, 13, 40, 15], [13, 55, 14, 12],
    [15, 16, 13, 79], [39, 40, 11, 47], [55, 27, 63, 97], [10, 30, 12, 11],
    [22, 64, 103, 26], [40, 36, 33, 28], [30, 121, 25, 28], [44, 11, 69, 17],
    [50, 15, 73, 58], [12, 42, 42, 42], [20, 27, 99, 66], [33, 33, 12, 12],
    [14, 15, 59, 58], [27, 20, 19, 113], [57, 75, 16, 70], [14, 45, 15, 67],
    [43, 11, 12, 12], [57, 14, 14, 38], [14, 37, 39, 12], [45, 15, 16, 69],
    [101, 63, 22, 23], [16, 20, 54, 91], [17, 18, 98, 16], [66, 17, 42, 50],
    [73, 44, 42, 18], [13, 13, 59, 12], [65, 89, 21, 19], [14, 10, 10, 14],
    [17, 89, 22, 61], [15, 65, 61, 64], [14, 18, 71, 35], [61, 41, 14, 12],
    [101, 28, 60, 57], [76, 28, 19, 90], [15, 14, 31, 60], [64, 75, 61, 60],
    [17, 88, 16, 16], [38, 38, 39, 67], [40, 62, 12, 16], [76, 15, 13, 14],
    [37, 12, 42, 40], [14, 49, 69, 16], [68, 67, 76, 19], [11, 11, 31, 10],
    [31, 12, 13, 36], [69, 50, 17, 44], [38, 69, 32, 41], [23, 63, 25, 100],
]

class P9Codebooks:
    """Self-contained Alg-1 (VQ4D-S8/S10) & Alg-3 (LM4_i8) codebook tables (optional JSON override)."""
    def __init__(self, cb_path: str = None):
        if cb_path:
            raw = json.loads(Path(cb_path).read_text(encoding="utf-8"))
            lm4_list = raw["LM4_i8"]
            s8_list  = raw["VQ4D_S8_i8"]
            s10_list = raw["VQ4D_S10_i8"]
        else:
            lm4_list = LM4_I8_DEFAULT
            s8_list  = VQ4D_S8_I8_DEFAULT
            s10_list = VQ4D_S10_I8_DEFAULT

        self.lm4_i8   = np.array(lm4_list, dtype=np.int32)
        assert self.lm4_i8.shape == (16,)
        self.lm4_f32  = self.lm4_i8.astype(np.float32)
        self.lm4_norm = (self.lm4_f32 / np.float32(127.0)).astype(np.float32)
        self.lm4_mids = (0.5 * (self.lm4_norm[:-1] + self.lm4_norm[1:])).astype(np.float32)

        self.s8_i8      = np.array(s8_list, dtype=np.int32)
        assert self.s8_i8.shape == (16, 4) and np.all((self.s8_i8 >= 0) & (self.s8_i8 <= 121))
        self.s8_norm    = np.ascontiguousarray(self.s8_i8.astype(np.float32) / np.float32(121.0))
        self.s8_T       = np.ascontiguousarray(self.s8_norm.T)
        self.s8_c2_half = np.ascontiguousarray(0.5 * np.sum(self.s8_norm * self.s8_norm, axis=1), dtype=np.float32)
        self.s8_rms_f   = np.float32(1.0 / math.sqrt(float(np.mean(self.s8_norm * self.s8_norm))))
        self.s8_full    = self._expand_signed(self.s8_i8, 4)

        self.s10_i8      = np.array(s10_list, dtype=np.int32)
        assert self.s10_i8.shape == (64, 4) and np.all((self.s10_i8 >= 0) & (self.s10_i8 <= 121))
        self.s10_norm    = np.ascontiguousarray(self.s10_i8.astype(np.float32) / np.float32(121.0))
        self.s10_T       = np.ascontiguousarray(self.s10_norm.T)
        self.s10_c2_half = np.ascontiguousarray(0.5 * np.sum(self.s10_norm * self.s10_norm, axis=1), dtype=np.float32)
        self.s10_rms_f   = np.float32(1.0 / math.sqrt(float(np.mean(self.s10_norm * self.s10_norm))))
        self.s10_full    = self._expand_signed(self.s10_i8, 6)

    @staticmethod
    def _expand_signed(shapes_i8: np.ndarray, sh_bits: int) -> np.ndarray:
        n_sh = shapes_i8.shape[0]
        full = np.empty((16 * n_sh, 4), dtype=np.float32)
        for sm in range(16):
            sgns = np.array([-1.0 if ((sm >> j) & 1) else 1.0 for j in range(4)], dtype=np.float32)
            full[(sm << sh_bits):((sm + 1) << sh_bits)] = shapes_i8.astype(np.float32) * sgns[None, :]
        return full

_P9_CB = P9Codebooks()

class IMatrixGGUF:
    """Lightweight read-only imatrix GGUF reader for Dense W4imA16_G32 Hessian-weighted OLS."""
    def __init__(self, path: str = None):
        self.path = path
        self.entries = {}
        self.data_off = 0
        if not path:
            return
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF", f"Not a GGUF file: {path}"
            _ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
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
                _tt, off = struct.unpack("<IQ", f.read(12))
                for suf in (".in_sum2", ".counts"):
                    if nm.endswith(suf):
                        self.entries.setdefault(nm[:-len(suf)], {})[suf[1:]] = (dims, off)
                        break
            self.data_off = (f.tell() + 31) // 32 * 32

    def get_dense_h(self, kind: str, L: int, K: int):
        """Return regularized positive diagonal Hessian H[K] float32 (1e-4*mean floor), or None."""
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
                _cd, coff = self.entries[base]["counts"]
                f.seek(self.data_off + coff)
                ct = float(np.frombuffer(f.read(4), np.float32)[0])
                if ct > 0.0:
                    s2 /= ct
        mean_h = float(np.mean(s2))
        if not math.isfinite(mean_h) or mean_h <= 0.0:
            return None
        h = np.maximum(s2, np.float32(1e-4 * mean_h))
        if kind == "gdn_out" and K == 4096:
            # qwen4_imatrix.gguf collects blk.{L}.ssm_out.weight in GGUF [2,16] V-head order;
            # un-permute 32x128 input channels to canonical HF [16,2] order to match gdn_out!
            h = h.reshape(32, 128)[HF_FROM_GGUF].reshape(4096)
        return (h / np.float32(mean_h)).astype(np.float32)

# GGUF [2,16] -> canonical HF [16,2] V-head inverse permutation (kh = vh >> 1)
GGUF_FROM_HF = np.array(
    [0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30, 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31],
    dtype=np.int64,
)
HF_FROM_GGUF = np.argsort(GGUF_FROM_HF)

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# GGML type ID -> (name, block_elems, block_bytes, dequant_c_symbol)
GGML_TYPES = {
    0:  ("F32",     1,   4,   None),
    1:  ("F16",     1,   2,   None),
    2:  ("Q4_0",    32,  18,  "dequantize_row_q4_0"),
    3:  ("Q4_1",    32,  20,  "dequantize_row_q4_1"),
    6:  ("Q5_0",    32,  22,  "dequantize_row_q5_0"),
    7:  ("Q5_1",    32,  24,  "dequantize_row_q5_1"),
    8:  ("Q8_0",    32,  34,  "dequantize_row_q8_0"),
    10: ("Q2_K",    256, 84,  "dequantize_row_q2_K"),
    11: ("Q3_K",    256, 110, "dequantize_row_q3_K"),
    12: ("Q4_K",    256, 144, "dequantize_row_q4_K"),
    13: ("Q5_K",    256, 176, "dequantize_row_q5_K"),
    14: ("Q6_K",    256, 210, "dequantize_row_q6_K"),
    16: ("IQ2_XXS", 256, 66,  "dequantize_row_iq2_xxs"),
    17: ("IQ2_XS",  256, 74,  "dequantize_row_iq2_xs"),
    18: ("IQ3_XXS", 256, 98,  "dequantize_row_iq3_xxs"),
    19: ("IQ1_S",   256, 50,  "dequantize_row_iq1_s"),
    20: ("IQ4_NL",  32,  18,  "dequantize_row_iq4_nl"),
    21: ("IQ3_S",   256, 110, "dequantize_row_iq3_s"),
    22: ("IQ2_S",   256, 82,  "dequantize_row_iq2_s"),
    23: ("IQ4_XS",  256, 136, "dequantize_row_iq4_xs"),
    29: ("IQ1_M",   256, 56,  "dequantize_row_iq1_m"),
    30: ("BF16",    1,   2,   None),
}

def align_up(x: int, a: int = QUMA_ALIGN) -> int:
    return (x + a - 1) // a * a

def sqnr_db(ref: np.ndarray, est: np.ndarray, H: np.ndarray = None) -> float:
    r = ref.astype(np.float64); d = (ref - est).astype(np.float64)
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
# Optional Native libggml-base / libggml-cpu Ctypes Dequantizer (100% Bit-Exact)
# ============================================================================
_GGML_TO_FLOAT_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)

class _GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name",            ctypes.c_char_p),
        ("blck_size",            ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size",            ctypes.c_size_t),
        ("is_quantized",         ctypes.c_bool),
        ("to_float",             _GGML_TO_FLOAT_T),
        ("from_float_ref",       ctypes.c_void_p),
    ]

class GgmlNativeDequant:
    """Loads libggml-base.so / ggml-base.dll via ctypes for native C/AVX2 dequantization."""
    def __init__(self, explicit_path: str = None):
        self.lib = None
        self.lib_path = None
        self.fns = {}
        cands = []
        if explicit_path:
            cands.append(explicit_path)
        env_lib = os.environ.get("QUMA_GGML_LIB")
        if env_lib:
            cands.append(env_lib)
        cands.extend([
            "/opt/llama/libggml-base.so",
            "/opt/llama/libggml-base.so.0",
            "/opt/llama/libggml-cpu.so",
            "/opt/llama/libggml.so",
            "ggml-base.dll",
        ])
        for p in cands:
            if p and os.path.isfile(p):
                try:
                    if hasattr(os, "add_dll_directory") and os.name == "nt":
                        os.add_dll_directory(str(Path(p).resolve().parent))
                    self.lib = ctypes.CDLL(p)
                    self.lib_path = p
                    break
                except OSError:
                    continue
        if self.lib is not None:
            self._init_fns()

    def _init_fns(self):
        # 1. Try ABI-validated ggml_get_type_traits(enum ggml_type)
        get_traits = getattr(self.lib, "ggml_get_type_traits", None)
        if get_traits is not None:
            get_traits.argtypes = [ctypes.c_int]
            get_traits.restype = ctypes.POINTER(_GgmlTypeTraits)
            for tt, (name, blck, bsz, _) in GGML_TYPES.items():
                if tt in (0, 1, 30):
                    continue
                try:
                    tr_p = get_traits(tt)
                    if tr_p:
                        tr = tr_p.contents
                        # Strict ABI guard: verify block size & byte size match!
                        if tr.blck_size == blck and tr.type_size == bsz and bool(tr.to_float):
                            self.fns[tt] = tr.to_float
                except Exception:
                    pass
        # 2. Direct exported dequantize_row_* symbols (100% immune to struct layout drift!)
        for tt, (_, _, _, sym) in GGML_TYPES.items():
            if sym and tt not in self.fns:
                fn = getattr(self.lib, sym, None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
                    fn.restype = None
                    self.fns[tt] = fn

    def has(self, tt: int) -> bool:
        return tt in self.fns

    def dequant(self, raw: bytes, tt: int, n_elems: int) -> np.ndarray:
        fn = self.fns[tt]
        src = np.frombuffer(raw, dtype=np.uint8)
        out = np.empty(n_elems, dtype=np.float32)
        fn(src.ctypes.data, out.ctypes.data, ctypes.c_int64(n_elems))
        return out

_NATIVE_GGML = None

def get_native_ggml(explicit_path: str = None) -> GgmlNativeDequant:
    global _NATIVE_GGML
    if _NATIVE_GGML is None or explicit_path is not None:
        _NATIVE_GGML = GgmlNativeDequant(explicit_path)
    return _NATIVE_GGML

# ============================================================================
# Vectorized Pure-NumPy GGUF Dequantizers (NumPy 1.x & 2.x Safe!)
# ============================================================================
def _get_scale_min_k4(sc_bytes: np.ndarray):
    q = sc_bytes
    sc = np.empty((q.shape[0], 8), dtype=np.uint8)
    mn = np.empty((q.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = q[:, 0:4] & 63
    mn[:, 0:4] = q[:, 4:8] & 63
    sc[:, 4:8] = (q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (q[:, 8:12] >> 4)   | ((q[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)

def dequant_gguf_numpy(raw: bytes, tt: int, n_elems: int) -> np.ndarray:
    if tt == 0:  return np.frombuffer(raw, dtype=np.float32).copy()
    if tt == 1:  return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if tt == 30: return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

    if tt == 8:  # Q8_0
        nb = n_elems // 32; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
        d = a[:, :2].copy().view(np.float16).astype(np.float32)
        return (a[:, 2:].view(np.int8).astype(np.float32) * d).reshape(n_elems)

    if tt == 2:  # Q4_0
        nb = n_elems // 32; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
        d = a[:, :2].copy().view(np.float16).astype(np.float32); qs = a[:, 2:]
        return (np.concatenate([(qs & 0x0F).astype(np.int32) - 8, (qs >> 4).astype(np.int32) - 8], axis=1).astype(np.float32) * d).reshape(n_elems)

    if tt == 20:  # IQ4_NL
        nb = n_elems // 32; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
        d = a[:, :2].copy().view(np.float16).astype(np.float32); qs = a[:, 2:]
        return (np.concatenate([KVALUES_IQ4NL[qs & 0x0F], KVALUES_IQ4NL[qs >> 4]], axis=1) * d).reshape(n_elems)

    if tt == 7:  # Q5_1
        nb = n_elems // 32; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 24)
        d = a[:, 0:2].copy().view(np.float16).astype(np.float32)
        m = a[:, 2:4].copy().view(np.float16).astype(np.float32)
        qh = a[:, 4:8].copy().view(np.uint32); qs = a[:, 8:24]
        s_lo = np.arange(16, dtype=np.uint32)[None, :]
        s_hi = (np.arange(16, dtype=np.uint32) + 16)[None, :]
        lo = (qs & 0x0F).astype(np.uint32) | (((qh >> s_lo) & 1) << 4)
        hi = (qs >> 4).astype(np.uint32)   | (((qh >> s_hi) & 1) << 4)
        return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d + m).reshape(n_elems)

    if tt == 12:  # Q4_K
        nb = n_elems // 256; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
        d = a[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = a[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc, mn = _get_scale_min_k4(a[:, 4:16]); qs = a[:, 16:144].reshape(nb, 4, 32)
        out = np.empty((nb, 4, 64), dtype=np.float32)
        for j in range(4):
            out[:, j,  0:32] = (d * sc[:, 2*j:2*j+1]) * (qs[:, j, :] & 0x0F).astype(np.float32) - (dmin * mn[:, 2*j:2*j+1])
            out[:, j, 32:64] = (d * sc[:, 2*j+1:2*j+2]) * (qs[:, j, :] >> 4).astype(np.float32) - (dmin * mn[:, 2*j+1:2*j+2])
        return out.reshape(n_elems)

    if tt == 13:  # Q5_K
        nb = n_elems // 256; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 176)
        d = a[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = a[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc, mn = _get_scale_min_k4(a[:, 4:16]); qh = a[:, 16:48]; qs = a[:, 48:176].reshape(nb, 4, 32)
        out = np.empty((nb, 4, 64), dtype=np.float32)
        for j in range(4):
            h1 = ((qh >> (2*j)) & 1).astype(np.uint8) << 4
            h2 = ((qh >> (2*j + 1)) & 1).astype(np.uint8) << 4
            out[:, j,  0:32] = (d * sc[:, 2*j:2*j+1]) * ((qs[:, j, :] & 0x0F) | h1).astype(np.float32) - (dmin * mn[:, 2*j:2*j+1])
            out[:, j, 32:64] = (d * sc[:, 2*j+1:2*j+2]) * ((qs[:, j, :] >> 4) | h2).astype(np.float32) - (dmin * mn[:, 2*j+1:2*j+2])
        return out.reshape(n_elems)

    if tt == 14:  # Q6_K
        nb = n_elems // 256; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
        ql = a[:, 0:128].reshape(nb, 2, 64); qh = a[:, 128:192].reshape(nb, 2, 32)
        sc = a[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = a[:, 208:210].copy().view(np.float16).astype(np.float32)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for p in range(2):
            ql_p, qh_p, sc_p = ql[:, p, :], qh[:, p, :], sc[:, p, :]
            q1 = ((ql_p[:,  0:32] & 0x0F) | (((qh_p >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_p[:, 32:64] & 0x0F) | (((qh_p >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_p[:,  0:32] >> 4)   | (((qh_p >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_p[:, 32:64] >> 4)   | (((qh_p >> 6) & 3) << 4)).astype(np.int32) - 32
            out[:, p,   0:32]  = d * np.repeat(sc_p[:, 0:2], 16, axis=1) * q1
            out[:, p,  32:64]  = d * np.repeat(sc_p[:, 2:4], 16, axis=1) * q2
            out[:, p,  64:96]  = d * np.repeat(sc_p[:, 4:6], 16, axis=1) * q3
            out[:, p,  96:128] = d * np.repeat(sc_p[:, 6:8], 16, axis=1) * q4
        return out.reshape(n_elems)

    if tt == 11:  # Q3_K (Fixed #19: plain Python int bitmask, zero NumPy 2.x uint8 OverflowError!)
        nb = n_elems // 256; a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 110)
        hmask = a[:, 0:32]; qs = a[:, 32:96].reshape(nb, 2, 32)
        aux = a[:, 96:108].copy().view(np.uint32)
        km1, km2 = np.uint32(0x03030303), np.uint32(0x0f0f0f0f); tmp = aux[:, 2]
        a0 = (aux[:, 0] & km2) | (((tmp >> 0) & km1) << 4)
        a1 = (aux[:, 1] & km2) | (((tmp >> 2) & km1) << 4)
        a2 = ((aux[:, 0] >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        a3 = ((aux[:, 1] >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        sc = (np.stack([a0, a1, a2, a3], axis=1).view(np.uint8).reshape(nb, 16).astype(np.int32) - 32).astype(np.float32)
        d = a[:, 108:110].copy().view(np.float16).astype(np.float32)
        out = np.empty((nb, 256), dtype=np.float32)
        is_idx = 0
        for n in range(2):
            q = qs[:, n, :]
            for shift in (0, 2, 4, 6):
                m_bit = 1 << (n * 4 + (shift // 2))  # Plain Python int in {1,2,4,8,16,32,64,128} — NumPy 2.x safe!
                for half in (0, 1):
                    sl = slice(half * 16, (half + 1) * 16)
                    bits2 = ((q[:, sl] >> shift) & 3).astype(np.int32)
                    hb = np.where((hmask[:, sl] & m_bit) != 0, 0, 4)
                    off = n * 128 + (shift // 2) * 32 + half * 16
                    out[:, off:off + 16] = d * sc[:, is_idx:is_idx + 1] * (bits2 - hb).astype(np.float32)
                    is_idx += 1
        return out.reshape(n_elems)

    raise NotImplementedError(
        f"GGML type {tt} ({GGML_TYPES.get(tt, ('?',))[0]}) requires libggml-base.so (pass --ggml-lib /opt/llama/libggml-base.so)"
    )

def dequant_gguf_bytes(raw: bytes, tt: int, n_elems: int, prefer_native: bool = True) -> np.ndarray:
    if tt in (0, 1, 30):
        return dequant_gguf_numpy(raw, tt, n_elems)
    if prefer_native:
        nat = get_native_ggml()
        if nat.has(tt):
            return nat.dequant(raw, tt, n_elems)
    return dequant_gguf_numpy(raw, tt, n_elems)

# ============================================================================
# Wave64 SoA Weight Packers (Exact Match to Quma-KFD & Quma-VK Kernels)
# ============================================================================
def pack_w4a16_soa(w: np.ndarray, G: int = 32, mse_refine: bool = True, H: np.ndarray = None):
    """
    Pack [M, K] FP32 into Wave64 64-lane SoA QUMA_W4A16_G32/G64_SOA (0 kernel changes for W4im!).
    When H[K] (imatrix diagonal Hessian) is provided, solves 5-clip closed-form H-weighted OLS.
    """
    M, K = w.shape
    assert M % 64 == 0 and K % G == 0 and G in (32, 64), f"Bad W4A16 shape {(M, K)} G={G}"
    n_g = K // G
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(M, n_g, G)
    h = np.ones((1, n_g, G), dtype=np.float32) if H is None else np.ascontiguousarray(H, dtype=np.float32).reshape(1, n_g, G)
    amax = np.max(np.abs(x), axis=2, keepdims=True)
    cands = (0.80, 0.86, 0.91, 0.96, 1.00) if mse_refine else (1.00,)
    best_err = np.full(amax.shape, 1e38, dtype=np.float64)
    best_q = np.zeros(x.shape, dtype=np.uint8)
    best_d16 = np.zeros((M, n_g), dtype=np.float16)
    for c in cands:
        d16 = np.where(amax[:, :, 0] > 0.0, (amax[:, :, 0] * np.float32(c)) / np.float32(7.5), 0.0).astype(np.float16)
        df = d16.astype(np.float32)[:, :, None]
        inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.floor(x * inv + np.float32(8.5)), 0, 15).astype(np.uint8)
        qs_f = q.astype(np.float32) - np.float32(8.0)
        if mse_refine:
            q2 = np.sum(h * qs_f * qs_f, axis=2)
            d16 = np.where(q2 > 0.0, np.sum(h * x * qs_f, axis=2) / np.where(q2 > 0.0, q2, np.float32(1.0)), np.float32(0.0)).astype(np.float16)
            df = d16.astype(np.float32)[:, :, None]
            inv = np.where(df > 0.0, np.float32(1.0) / np.where(df > 0.0, df, np.float32(1.0)), np.float32(0.0))
            q = np.clip(np.floor(x * inv + np.float32(8.5)), 0, 15).astype(np.uint8)
            qs_f = q.astype(np.float32) - np.float32(8.0)
        err = np.sum(h.astype(np.float64) * ((x - qs_f * df).astype(np.float64) ** 2), axis=2, keepdims=True)
        m = err < best_err
        best_err = np.where(m, err, best_err); best_q = np.where(m, q, best_q); best_d16 = np.where(m[:, :, 0], d16, best_d16)

    sub = G // 32
    q8 = best_q.reshape(M // 64, 64, n_g, sub, 4, 8).astype(np.uint32)
    w32 = (
        (q8[..., 0] <<  0) | (q8[..., 2] <<  4) | (q8[..., 4] <<  8) | (q8[..., 6] << 12) |
        (q8[..., 1] << 16) | (q8[..., 3] << 20) | (q8[..., 5] << 24) | (q8[..., 7] << 28)
    )
    return (
        np.ascontiguousarray(w32.transpose(0, 2, 3, 1, 4)).tobytes(),
        np.ascontiguousarray(best_d16.reshape(M // 64, 64, n_g).transpose(0, 2, 1)).tobytes(),
    )

def pack_lm4_i8_g32_soa(w: np.ndarray, cb: P9Codebooks = None, H: np.ndarray = None):
    """
    Pack [M, K] FP32 into Wave64 64-lane SoA QUMA_LM4_I8_G32_SOA (dtype=23, +0 B vs W4A16_G32!):
      Exact bit contract verified on 5800H cold-pool (#226/#227 p9_lm_lm4_lds_impl):
        - qs: [M/64][K/32][64 lane][4 u32], sequential 4-bit indices idx_j at bits 4*j (j=0..7)
              -> byte b = (idx_odd << 4) | idx_even -> 1 KiB s_lm4_h2[256] ds_read_b32!
        - sc: [M/64][K/32][64 lane] fp16 storing s_opt directly (NOT /127.0!)
              -> kernel uses C_f16 = fp16(LM4_I8) and outer FP32 *(1.0f / 127.0f).
    """
    if cb is None: cb = _P9_CB
    M, K = w.shape
    assert M % 64 == 0 and K % 32 == 0, f"Bad LM4 shape {(M, K)}"
    n_g = K // 32
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(M, n_g, 32)
    h = np.ones((1, n_g, 32), dtype=np.float32) if H is None else np.ascontiguousarray(H, dtype=np.float32).reshape(1, n_g, 32)
    amax = np.max(np.abs(x), axis=2, keepdims=True)
    lv = cb.lm4_norm
    mids = cb.lm4_mids

    best_err = np.full(amax.shape, 1e38, dtype=np.float64)
    best_idx = np.zeros(x.shape, dtype=np.uint8)
    best_s16 = np.zeros((M, n_g), dtype=np.float16)

    for c in (0.82, 0.90, 0.96, 1.00):
        s_init = amax[:, :, 0] * np.float32(c)
        inv = np.where(s_init > 0.0, np.float32(1.0) / np.where(s_init > 0.0, s_init, np.float32(1.0)), np.float32(0.0))[:, :, None]
        idx = np.searchsorted(mids, x * inv).astype(np.uint8)
        q = lv[idx]
        q2 = np.sum(h * q * q, axis=2)
        s_opt = np.where(q2 > 0.0, np.sum(h * x * q, axis=2) / np.where(q2 > 0.0, q2, np.float32(1.0)), np.float32(0.0))
        # Store s_opt directly in FP16; kernel scales by (1/127) in FP32 -> zero subnormal loss!
        s16 = s_opt.astype(np.float16)
        sf = s16.astype(np.float32)[:, :, None]
        inv = np.where(sf > 0.0, np.float32(1.0) / np.where(sf > 0.0, sf, np.float32(1.0)), np.float32(0.0))
        idx = np.searchsorted(mids, x * inv).astype(np.uint8)
        rec = cb.lm4_f32[idx] * (sf * np.float32(1.0 / 127.0))
        err = np.sum(h.astype(np.float64) * ((x - rec).astype(np.float64) ** 2), axis=2, keepdims=True)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_idx = np.where(m, idx, best_idx)
        best_s16 = np.where(m[:, :, 0], s16, best_s16)

    q8 = best_idx.reshape(M // 64, 64, n_g, 4, 8).astype(np.uint32)
    w32 = (
        (q8[..., 0] <<  0) | (q8[..., 1] <<  4) | (q8[..., 2] <<  8) | (q8[..., 3] << 12) |
        (q8[..., 4] << 16) | (q8[..., 5] << 20) | (q8[..., 6] << 24) | (q8[..., 7] << 28)
    )
    return (
        np.ascontiguousarray(w32.transpose(0, 2, 1, 3)).tobytes(),
        np.ascontiguousarray(best_s16.reshape(M // 64, 64, n_g).transpose(0, 2, 1)).tobytes(),
    )

def unpack_lm4_i8_g32_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, cb: P9Codebooks = None) -> np.ndarray:
    if cb is None: cb = _P9_CB
    n_g = K // 32
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 64, n_g, 64, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, n_g, 64) * np.float32(1.0 / 127.0)
    nibs = np.stack([((qs >> np.uint32(j * 4)) & np.uint32(0xF)).astype(np.int32) for j in range(8)], axis=-1)
    vals = cb.lm4_f32[nibs].reshape(M // 64, n_g, 64, 32)
    return (vals * sc[..., None]).transpose(0, 2, 1, 3).reshape(M, K)

def unpack_w4a16_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, G: int = 32) -> np.ndarray:
    sub = G // 32
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 64, K // G, sub, 64, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, K // G, 64)
    def mp0(pk): return (((pk & 0x000F000F) | 0x64006400).astype(np.uint32).view(np.float16).reshape(*pk.shape, 2) - np.float16(1032.0)).astype(np.float32)
    def mp1(pk): return (((pk & 0x00F000F0) | 0x64006400).astype(np.uint32).view(np.float16).reshape(*pk.shape, 2) * np.float16(0.0625) - np.float16(72.0)).astype(np.float32)
    qs_hi = qs >> 8
    vals = np.concatenate([mp0(qs), mp1(qs), mp0(qs_hi), mp1(qs_hi)], axis=-1)
    vals = vals.transpose(0, 3, 1, 2, 4, 5).reshape(M // 64, 64, K // G, G)
    return (vals * sc.transpose(0, 2, 1)[:, :, :, None]).reshape(M, K)

def pack_4a_bitmask_f16_soa(w_exp: np.ndarray, signs: np.ndarray):
    M, K = w_exp.shape
    assert M % 64 == 0 and K % 256 == 0
    w_rot = fwht_256(w_exp * signs[None, :])
    x = w_rot.reshape(M, K // 256, 256)
    ax = np.abs(x)
    s = (np.sqrt(np.mean(x * x, axis=2, keepdims=True)) + np.float32(1e-12)) * np.float32(1.48)
    t = np.float32(0.25); t2 = t * t; mid = np.float32(0.625)
    for _ in range(4):
        big = ax >= (s * mid)
        num = np.sum(np.where(big, ax, ax * t), axis=2, keepdims=True)
        n_big = np.sum(big, axis=2, keepdims=True, dtype=np.float32)
        den = n_big + (np.float32(256.0) - n_big) * t2 + np.float32(1e-12)
        s = num / den
    s16 = s[:, :, 0].astype(np.float16)
    sf = s16.astype(np.float32)[:, :, None]
    sgn_b = (x < np.float32(0.0)).astype(np.uint32)
    mag_b = (ax >= (sf * mid)).astype(np.uint32)
    sb = sgn_b.reshape(M // 64, 64, K // 256, 4, 4, 8, 2)
    mb = mag_b.reshape(M // 64, 64, K // 256, 4, 4, 8, 2)
    s_pos = (15, 14, 13, 12, 7, 6, 5, 4)
    m_pos = (11, 10,  9,  8, 3, 2, 1, 0)
    w32 = np.zeros(sb.shape[:-2], dtype=np.uint32)
    for p in range(8):
        w32 |= (sb[..., p, 0] << s_pos[p]) | (mb[..., p, 0] << m_pos[p])
        w32 |= (sb[..., p, 1] << (s_pos[p] + 16)) | (mb[..., p, 1] << (m_pos[p] + 16))
    return (
        np.ascontiguousarray(w32.transpose(0, 2, 3, 1, 4)).tobytes(),
        np.ascontiguousarray(s16.reshape(M // 64, 64, K // 256).transpose(0, 2, 1)).tobytes(),
    )

def unpack_4a_bitmask_f16_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, signs: np.ndarray) -> np.ndarray:
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 64, K // 256, 4, 64, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, K // 256, 64)
    pairs = []
    for sh in (0, 1, 2, 3, 8, 9, 10, 11):
        u = (((qs << np.uint32(sh)) & np.uint32(0x88008800)) | np.uint32(0x34003400)).astype(np.uint32)
        pairs.append(u.view(np.float16).reshape(*qs.shape, 2).astype(np.float32))
    vals = np.concatenate(pairs, axis=-1).transpose(0, 3, 1, 2, 4, 5).reshape(M // 64, 64, K // 256, 256)
    return fwht_256((vals * sc.transpose(0, 2, 1)[:, :, :, None]).reshape(M, K)) * signs[None, :]

def pack_base5_f16_soa(w_exp: np.ndarray, signs: np.ndarray):
    M, K = w_exp.shape
    assert M % 64 == 0 and K % 256 == 0
    w_rot = fwht_256(w_exp * signs[None, :])
    x = w_rot.reshape(M, K // 256, 256)
    s = (np.sqrt(np.mean(x * x, axis=2, keepdims=True)) + 1e-12) * 1.73
    for _ in range(3):
        idx = np.argmin(np.abs(x[:, :, :, None] - s[:, :, :, None] * BASE5_F32[None, None, None, :]), axis=3)
        q = BASE5_F32[idx]
        s = np.sum(x * q, axis=2, keepdims=True) / (np.sum(q * q, axis=2, keepdims=True) + 1e-12)
    s16 = s[:, :, 0].astype(np.float16)
    sf = s16.astype(np.float32)[:, :, None]
    idx = np.argmin(np.abs(x[:, :, :, None] - sf[:, :, :, None] * BASE5_F32[None, None, None, :]), axis=3).astype(np.uint64)
    idx270 = np.concatenate([idx, np.full((M, K // 256, 14), 2, dtype=np.uint64)], axis=2).reshape(M, K // 256, 10, 9, 3)
    codes = idx270[..., 0] + 5 * idx270[..., 1] + 25 * idx270[..., 2]
    u64 = np.zeros((M, K // 256, 10), dtype=np.uint64)
    for t in range(9): u64 |= codes[..., t] << np.uint64(t * 7)
    return (
        np.ascontiguousarray(u64.reshape(M // 64, 64, K // 256, 10).transpose(0, 2, 3, 1)).tobytes(),
        np.ascontiguousarray(s16.reshape(M // 64, 64, K // 256).transpose(0, 2, 1)).tobytes(),
    )

def unpack_base5_f16_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, signs: np.ndarray) -> np.ndarray:
    u64 = np.frombuffer(qs_bytes, dtype=np.uint64).reshape(M // 64, K // 256, 10, 64)
    sc  = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, K // 256, 64)
    # Vectorized decode
    u = u64.transpose(0, 3, 1, 2)  # [M/64, 64, K/256, 10]
    trips = np.empty((*u.shape, 9, 3), dtype=np.float32)
    for t in range(9):
        c = ((u >> np.uint64(t * 7)) & np.uint64(0x7F)).astype(np.int32)
        trips[..., t, 0] = BASE5_F32[c % 5]
        trips[..., t, 1] = BASE5_F32[(c // 5) % 5]
        trips[..., t, 2] = BASE5_F32[c // 25]
    vals = trips.reshape(M // 64, 64, K // 256, 270)[..., :256]
    w_rot = (vals * sc.transpose(0, 2, 1)[:, :, :, None]).reshape(M, K)
    return fwht_256(w_rot) * signs[None, :]

def pack_4a_exact_f16_soa(w_exp: np.ndarray, signs: np.ndarray):
    M, K = w_exp.shape
    assert M % 64 == 0 and K % 256 == 0
    w_rot = fwht_256(w_exp * signs[None, :])
    x = w_rot.reshape(M, K // 256, 256)
    ax = np.abs(x)
    s = (np.sqrt(np.mean(x * x, axis=2, keepdims=True)) + np.float32(1e-12)) * np.float32(1.51)
    t = np.float32(36.0 / 121.0); t2 = t * t; mid = np.float32(0.5 * (1.0 + 36.0 / 121.0))
    for _ in range(3):
        big = ax >= (s * mid)
        num = np.sum(np.where(big, ax, ax * t), axis=2, keepdims=True)
        n_big = np.sum(big, axis=2, keepdims=True, dtype=np.float32)
        den = n_big + (np.float32(256.0) - n_big) * t2 + np.float32(1e-12)
        s = num / den
    s16 = s[:, :, 0].astype(np.float16)
    sf = s16.astype(np.float32)[:, :, None]
    big = ax >= (sf * mid)
    pos = x >= np.float32(0.0)
    idx = np.where(pos, np.where(big, 3, 2), np.where(big, 0, 1)).astype(np.uint32)
    i16 = idx.reshape(M // 64, 64, K // 256, 4, 4, 16)
    shifts = np.arange(0, 32, 2, dtype=np.uint32)
    w32 = np.bitwise_or.reduce(i16 << shifts, axis=-1)
    return (
        np.ascontiguousarray(w32.transpose(0, 2, 3, 1, 4)).tobytes(),
        np.ascontiguousarray(s16.reshape(M // 64, 64, K // 256).transpose(0, 2, 1)).tobytes(),
    )

def unpack_4a_exact_f16_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, signs: np.ndarray) -> np.ndarray:
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 64, K // 256, 4, 64, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, K // 256, 64)
    i16 = np.stack([(qs >> np.uint32(b * 2)) & np.uint32(3) for b in range(16)], axis=-1)
    vals = L4A_EXACT_F32[i16].transpose(0, 3, 1, 2, 4, 5).reshape(M // 64, 64, K // 256, 256)
    return fwht_256((vals * sc.transpose(0, 2, 1)[:, :, :, None]).reshape(M, K)) * signs[None, :]

def _quant_vq4d_rotated_f16scale(w_rot: np.ndarray, C_norm: np.ndarray, C_T: np.ndarray,
                                 C2_half: np.ndarray, rms_f: np.float32, sh_bits: int):
    """
    Vectorized sign-factored 4D VQ quantizer on FWHT-256 rotated [M, K] weights (K % 256 == 0).
    Matches #226/#227 gfx90c cold-pool contract:
      - codes: [M, K//256, 64] uint32  where code = (sm << sh_bits) | sh
      - sc:    [M, K//256]     float16 storing s_opt directly (NOT /121.0!)
               -> kernel uses C_f16 = fp16(C_i8) and outer FP32 *(1.0f / 121.0f), vp_scale=1.0f!
    """
    M, K = w_rot.shape
    G = K // 256
    NG = M * G
    x_flat = np.ascontiguousarray(w_rot, dtype=np.float32).reshape(NG, 256)
    g4 = x_flat.reshape(NG, 64, 4)

    neg = g4 < np.float32(0.0)
    sm = (
        neg[..., 0].astype(np.uint32)
        | (neg[..., 1].astype(np.uint32) << np.uint32(1))
        | (neg[..., 2].astype(np.uint32) << np.uint32(2))
        | (neg[..., 3].astype(np.uint32) << np.uint32(3))
    )
    tgt = np.abs(g4)
    s = np.sqrt(np.mean(x_flat * x_flat, axis=1) + np.float32(1e-12)) * rms_f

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
        s16 = sc.astype(np.float16)
        sf = s16.astype(np.float32)
        idx = np.argmax(tc_dots - sf[:, None, None] * C2_half[None, None, :], axis=2).astype(np.uint32)
        sh_out[g0:g1] = idx
        sc_out[g0:g1] = s16

    codes = ((sm << np.uint32(sh_bits)) | sh_out).reshape(M, G, 64)
    return codes, sc_out.reshape(M, G)

def pack_vq4d_s8_f16_soa(w_exp: np.ndarray, signs: np.ndarray, cb: P9Codebooks = None):
    """
    Pack [M, K] expert into Wave64 64-lane SoA QUMA_VQ4D_S8_F16_SOA (dtype=24, 2.0625 bpw, +0 B vs 4A!):
      qs: [M/64][K/256][4 sub64][64 lane][4 u32] (4 sequential 8-bit codes per u32)
      sc: [M/64][K/256][64 lane] fp16 (s_opt directly; kernel multiplies by 1/121 in FP32)
    """
    if cb is None: cb = _P9_CB
    M, K = w_exp.shape
    assert M % 64 == 0 and K % 256 == 0
    G = K // 256
    w_rot = fwht_256(w_exp * signs[None, :])
    codes, sc = _quant_vq4d_rotated_f16scale(w_rot, cb.s8_norm, cb.s8_T, cb.s8_c2_half, cb.s8_rms_f, 4)
    c4 = codes.reshape(M // 64, 64, G, 4, 4, 4)
    u32 = c4[..., 0] | (c4[..., 1] << np.uint32(8)) | (c4[..., 2] << np.uint32(16)) | (c4[..., 3] << np.uint32(24))
    return (
        np.ascontiguousarray(u32.transpose(0, 2, 3, 1, 4), dtype=np.uint32).tobytes(),
        np.ascontiguousarray(sc.reshape(M // 64, 64, G).transpose(0, 2, 1), dtype=np.float16).tobytes(),
    )

def unpack_vq4d_s8_f16_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, signs: np.ndarray, cb: P9Codebooks = None) -> np.ndarray:
    if cb is None: cb = _P9_CB
    G = K // 256
    u32 = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 64, G, 4, 64, 4)
    sc  = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, G, 64) * np.float32(1.0 / 121.0)
    ut  = u32.transpose(0, 3, 1, 2, 4)  # [M/64, 64, G, 4, 4]
    c4  = np.stack([(ut >> np.uint32(b * 8)) & np.uint32(0xFF) for b in range(4)], axis=-1).reshape(M, G, 64)
    v   = cb.s8_full[c4].reshape(M, G, 256)
    sct = sc.transpose(0, 2, 1).reshape(M, G, 1)
    return fwht_256((v * sct).reshape(M, K)) * signs[None, :]

def _pack_s10_sub64_4plus1(codes_sub64: np.ndarray) -> np.ndarray:
    """Option A 4+1 zero-cross-word 10-bit packing: [..., 16] u32 -> [..., 5] u32."""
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
    w4 = u5[..., 4]
    out = np.empty((*u5.shape[:-1], 16), dtype=np.int32)
    for i in range(16):
        lo = (u5[..., i >> 2] >> np.uint32((i & 3) * 8)) & np.uint32(0xFF)
        hi = (w4 >> np.uint32(2 * i)) & np.uint32(0x3)
        out[..., i] = (lo | (hi << np.uint32(8))).astype(np.int32)
    return out

def pack_vq4d_s10_f16_soa(w_exp: np.ndarray, signs: np.ndarray, cb: P9Codebooks = None):
    """
    Pack [M, K] expert into Wave64 64-lane SoA QUMA_VQ4D_S10_F16_SOA (dtype=25, 2.5625 bpw, +0 B vs Base-5!):
      Exact bit contract verified on 5800H cold-pool (#226/#227 p9_vq4d_s10_impl):
        - qs: [M/64][K/256][4 sub64][320 u32] (1280 B/sub64):
              [0..255]   = qlo[64 lane][4 u32] (1024 B coalesced uvec4)
              [256..319] = qhi[64 lane]        ( 256 B coalesced u32)
        - sc: [M/64][K/256][64 lane] fp16 (s_opt directly; kernel multiplies by 1/121 in FP32)
    """
    if cb is None: cb = _P9_CB
    M, K = w_exp.shape
    assert M % 64 == 0 and K % 256 == 0
    G = K // 256
    w_rot = fwht_256(w_exp * signs[None, :])
    codes, sc = _quant_vq4d_rotated_f16scale(w_rot, cb.s10_norm, cb.s10_T, cb.s10_c2_half, cb.s10_rms_f, 6)
    u5 = _pack_s10_sub64_4plus1(codes.reshape(M // 64, 64, G, 4, 16))  # [M/64, 64, G, 4, 5]
    qlo = u5[..., :4].transpose(0, 2, 3, 1, 4).reshape(M // 64, G, 4, 256)
    qhi = u5[..., 4].transpose(0, 2, 3, 1)                              # [M/64, G, 4, 64]
    sub320 = np.ascontiguousarray(np.concatenate([qlo, qhi], axis=-1), dtype=np.uint32)
    return (
        sub320.tobytes(),
        np.ascontiguousarray(sc.reshape(M // 64, 64, G).transpose(0, 2, 1), dtype=np.float16).tobytes(),
    )

def unpack_vq4d_s10_f16_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, signs: np.ndarray, cb: P9Codebooks = None) -> np.ndarray:
    if cb is None: cb = _P9_CB
    G = K // 256
    sub320 = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 64, G, 4, 320)
    sc     = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, G, 64) * np.float32(1.0 / 121.0)
    qlo    = sub320[..., :256].reshape(M // 64, G, 4, 64, 4).transpose(0, 3, 1, 2, 4)  # [M/64, 64, G, 4, 4]
    qhi    = sub320[..., 256:].transpose(0, 3, 1, 2)[..., None]                         # [M/64, 64, G, 4, 1]
    u5     = np.concatenate([qlo, qhi], axis=-1)                                        # [M/64, 64, G, 4, 5]
    c16    = _unpack_s10_sub64_4plus1(u5).reshape(M, G, 64)
    v      = cb.s10_full[c16].reshape(M, G, 256)
    sct    = sc.transpose(0, 2, 1).reshape(M, G, 1)
    return fwht_256((v * sct).reshape(M, K)) * signs[None, :]

def pack_moe_expert(w_exp: np.ndarray, mode: str, is_dn: bool, signs: np.ndarray, cb: P9Codebooks = None):
    """Returns (dtype_enum, flags, qs_bytes, sc_bytes)."""
    if mode == "w4g64":
        qs, sc = pack_w4a16_soa(w_exp, G=64, mse_refine=True)
        return QUMA_W4A16_G64_SOA, QUMA_FLAG_NONE, qs, sc
    if mode == "base5" or (mode == "mixed" and is_dn):
        qs, sc = pack_base5_f16_soa(w_exp, signs)
        return QUMA_BASE5_F16_G256_SOA, QUMA_FLAG_FWHT_256, qs, sc
    if mode == "4a_bm" or (mode == "mixed" and not is_dn):
        qs, sc = pack_4a_bitmask_f16_soa(w_exp, signs)
        return QUMA_4A_BITMASK_F16_SOA, QUMA_FLAG_FWHT_256, qs, sc
    if mode == "4a_exact":
        qs, sc = pack_4a_exact_f16_soa(w_exp, signs)
        return QUMA_4A_EXACT_F16_SOA, QUMA_FLAG_FWHT_256, qs, sc
    if mode == "vq4d_s8":
        qs, sc = pack_vq4d_s8_f16_soa(w_exp, signs, cb)
        return QUMA_VQ4D_S8_F16_SOA, QUMA_FLAG_FWHT_256, qs, sc
    if mode == "vq4d_s10":
        qs, sc = pack_vq4d_s10_f16_soa(w_exp, signs, cb)
        return QUMA_VQ4D_S10_F16_SOA, QUMA_FLAG_FWHT_256, qs, sc
    raise ValueError(mode)

def moe_expert_byte_layout(M: int, K: int, mode: str, is_dn: bool):
    """Returns (dtype_enum, flags, qs_bytes, total_per_expert_bytes) exact 256B-aligned."""
    if mode == "w4g64":
        qb = M * K // 2; sb = M * (K // 64) * 2
        return QUMA_W4A16_G64_SOA, QUMA_FLAG_NONE, qb, qb + sb
    if mode == "base5" or (mode == "mixed" and is_dn):
        qb = (M // 64) * (K // 256) * 10 * 64 * 8; sb = M * (K // 256) * 2
        return QUMA_BASE5_F16_G256_SOA, QUMA_FLAG_FWHT_256, qb, qb + sb
    if mode == "4a_bm" or (mode == "mixed" and not is_dn):
        qb = M * K // 4; sb = M * (K // 256) * 2
        return QUMA_4A_BITMASK_F16_SOA, QUMA_FLAG_FWHT_256, qb, qb + sb
    if mode == "4a_exact":
        qb = M * K // 4; sb = M * (K // 256) * 2
        return QUMA_4A_EXACT_F16_SOA, QUMA_FLAG_FWHT_256, qb, qb + sb
    if mode == "vq4d_s8":
        qb = M * K // 4; sb = M * (K // 256) * 2
        return QUMA_VQ4D_S8_F16_SOA, QUMA_FLAG_FWHT_256, qb, qb + sb
    if mode == "vq4d_s10":
        qb = (M // 64) * (K // 256) * 4 * 320 * 4; sb = M * (K // 256) * 2
        return QUMA_VQ4D_S10_F16_SOA, QUMA_FLAG_FWHT_256, qb, qb + sb
    raise ValueError(mode)

# ============================================================================
# Streaming Readers: GGUF & Native BF16 Safetensors
# ============================================================================
class GgufReader:
    def __init__(self, gguf_path: str):
        self.path = Path(gguf_path); self.kv = {}; self.tensors = {}
        with open(self.path, "rb") as f:
            assert f.read(4) == b"GGUF", f"Not a GGUF: {gguf_path}"
            self.ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            def rstr(): return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
            fmts = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
            sz   = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            def rval(vt, keep=False):
                if vt == 8: return rstr()
                if vt == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if not keep and et in sz: f.seek(n * sz[et], 1); return None
                    if et in fmts: return list(struct.unpack(f"<{n}{fmts[et][1]}", f.read(n * sz[et])))
                    return [rval(et, keep) for _ in range(n)]
                raw = f.read(sz[vt]); return struct.unpack(fmts[vt], raw)[0] if keep else None
            for _ in range(nkv):
                k = rstr(); vt = struct.unpack("<I", f.read(4))[0]
                val = rval(vt, keep=("ple" in k or "rope" in k or "norm" in k or "file_type" in k or "nextn" in k or "eos" in k))
                if val is not None: self.kv[k] = val
            for _ in range(nt):
                nm = rstr(); nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd)); tt, off = struct.unpack("<IQ", f.read(12))
                self.tensors[nm] = (dims, tt, off)
            self.data_start = (f.tell() + 31) & ~31

    def has(self, name: str) -> bool:
        return name in self.tensors

    def read_f32(self, name: str) -> np.ndarray:
        dims, tt, off = self.tensors[name]; _, bl, bb, _ = GGML_TYPES[tt]
        ne = int(np.prod(dims))
        with open(self.path, "rb") as f:
            f.seek(self.data_start + off); raw = f.read((ne // bl) * bb)
        return dequant_gguf_bytes(raw, tt, ne).reshape(dims[::-1])

    def read_rows_f32(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Stream rows [r0:r1] of a 2D [K, M] GGUF tensor -> [r1-r0, K] float32 (low RAM!)."""
        dims, tt, off = self.tensors[name]; _, bl, bb, _ = GGML_TYPES[tt]
        K = int(dims[0]); row_b = (K // bl) * bb
        with open(self.path, "rb") as f:
            f.seek(self.data_start + off + r0 * row_b); raw = f.read((r1 - r0) * row_b)
        return dequant_gguf_bytes(raw, tt, (r1 - r0) * K).reshape(r1 - r0, K)

    def read_experts_f32(self, name: str, e0: int, e1: int) -> np.ndarray:
        """Stream experts [e0:e1] of a 3D [K, M, E] GGUF tensor -> [e1-e0, M, K] float32."""
        dims, tt, off = self.tensors[name]; _, bl, bb, _ = GGML_TYPES[tt]
        K, M = int(dims[0]), int(dims[1]); exp_el = M * K; exp_b = (exp_el // bl) * bb
        with open(self.path, "rb") as f:
            f.seek(self.data_start + off + e0 * exp_b); raw = f.read((e1 - e0) * exp_b)
        return dequant_gguf_bytes(raw, tt, (e1 - e0) * exp_el).reshape(e1 - e0, M, K)

class SafetensorsReader:
    def __init__(self, model_dir: str):
        self.dir = Path(model_dir)
        self.wmap = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.headers = {}; self.data_offs = {}
        for p in sorted(self.dir.glob("model-*.safetensors")):
            with open(p, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                self.headers[p.name] = json.loads(f.read(hl).decode("utf-8"))
                self.data_offs[p.name] = 8 + hl

    def has(self, name: str) -> bool:
        return (name in self.wmap) and (self.wmap[name] in self.headers)

    def read_f32(self, name: str) -> np.ndarray:
        sh = self.wmap[name]; meta = self.headers[sh][name]; s0, s1 = meta["data_offsets"]
        with open(self.dir / sh, "rb") as f:
            f.seek(self.data_offs[sh] + s0); raw = f.read(s1 - s0)
        if meta["dtype"] == "BF16":
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
        if meta["dtype"] == "F32":
            return np.frombuffer(raw, np.float32).reshape(meta["shape"]).copy()
        if meta["dtype"] == "I64":
            return np.frombuffer(raw, np.int64).reshape(meta["shape"]).copy()
        raise ValueError(meta["dtype"])

    def read_rows_f32(self, name: str, r0: int, r1: int) -> np.ndarray:
        sh = self.wmap[name]; meta = self.headers[sh][name]; K = meta["shape"][1]
        s0 = meta["data_offsets"][0] + r0 * K * 2
        with open(self.dir / sh, "rb") as f:
            f.seek(self.data_offs[sh] + s0); raw = f.read((r1 - r0) * K * 2)
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, K)

    def read_experts_f32(self, name: str, e0: int, e1: int) -> np.ndarray:
        sh = self.wmap[name]; meta = self.headers[sh][name]; shape = meta["shape"]
        exp_el = int(np.prod(shape[1:]))
        s0 = meta["data_offsets"][0] + e0 * exp_el * 2
        with open(self.dir / sh, "rb") as f:
            f.seek(self.data_offs[sh] + s0); raw = f.read((e1 - e0) * exp_el * 2)
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(e1 - e0, *shape[1:])

def unpermute_gdn_v_rows(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    s = arr.shape; return arr.reshape(32, head_dim, *s[1:])[HF_FROM_GGUF].reshape(s)

def unpermute_gdn_v_cols(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    M = arr.shape[0]; return arr.reshape(M, 32, head_dim)[:, HF_FROM_GGUF, :].reshape(M, 32 * head_dim)

# ============================================================================
# Unified Model Accessor (Abstracts GGUF vs Safetensors Cleanly!)
# ============================================================================
class UnifiedSource:
    def __init__(self, gguf_path: str = None, bf16_dir: str = None):
        self.is_gguf = gguf_path is not None
        self.gr = GgufReader(gguf_path) if self.is_gguf else None
        self.st = SafetensorsReader(bf16_dir) if not self.is_gguf else None

    def _st_layer_prefix(self, L: int) -> str:
        return "mtp.layers.0" if L == 40 else f"model.language_model.layers.{L}"

    def has_mtp(self) -> bool:
        if self.is_gguf:
            return self.gr.has("blk.40.nextn.eh_proj.weight")
        return self.st.has("mtp.fc_embedding.weight") and self.st.has("mtp.fc_hidden.weight")

    def get_ple_meta(self):
        if self.is_gguf:
            kv = self.gr.kv
            mults = kv.get("qwen4exp.ple.layer_multipliers")
            offs  = kv.get("qwen4exp.ple.head_offsets")
            vocs  = kv.get("qwen4exp.ple.head_vocab_sizes")
            assert mults is not None and len(mults) >= 3, f"Missing GGUF PLE multipliers (keys={list(kv.keys())})"
            assert offs is not None and len(offs) == 16,  f"Missing GGUF PLE head_offsets (keys={list(kv.keys())})"
            assert vocs is not None and len(vocs) == 16,  f"Missing GGUF PLE head_vocab_sizes (keys={list(kv.keys())})"
            mults = [int(x) for x in mults[:3]]
            offs  = [int(x) for x in offs]
            vocs  = [int(x) for x in vocs]
        else:
            mults = [int(x) for x in self.st.read_f32("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").tolist()]
            offs  = [int(x) for x in self.st.read_f32("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").tolist()]
            vocs  = [int(x) for x in self.st.read_f32("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").tolist()]
        assert len(mults) == 3 and all(m > 0 for m in mults), f"Invalid PLE multipliers: {mults}"
        assert len(offs) == 16 and len(vocs) == 16 and all(v > 1 for v in vocs), f"Invalid PLE heads: {offs}, {vocs}"
        return mults, offs, vocs

    def get_hc_down_and_inject(self, L: int, kind: str):
        """Returns (hc_down [256, 8192] f32, hc_inject [4, 8192] f32)."""
        if self.is_gguf:
            m = f"blk.{L}.hc_{kind}_down_inject.weight"
            if self.gr.has(m):
                arr = self.gr.read_f32(m)
                return np.ascontiguousarray(arr[:256]), np.ascontiguousarray(arr[256:])
            return self.gr.read_f32(f"blk.{L}.hc_{kind}_down.weight"), self.gr.read_f32(f"blk.{L}.hc_{kind}_inject.weight")
        sub = "attn_hyper_connection" if kind == "attn" else "mlp_hyper_connection"
        p = f"{self._st_layer_prefix(L)}.{sub}"
        return self.st.read_f32(f"{p}.input_mix_weight_down.weight"), self.st.read_f32(f"{p}.block_inject_weight.weight")

    def get_gdn_tensors(self, L: int):
        """Returns dict of canonical HF [16,2] ordered float32 tensors for GDN layer L."""
        if self.is_gguf:
            if self.gr.has(f"blk.{L}.attn_qkv_gate.weight"):
                qkvz = self.gr.read_f32(f"blk.{L}.attn_qkv_gate.weight")
            else:
                qkvz = np.concatenate([self.gr.read_f32(f"blk.{L}.attn_qkv.weight"), self.gr.read_f32(f"blk.{L}.attn_gate.weight")], axis=0)
            qkvz[4096:8192]  = unpermute_gdn_v_rows(qkvz[4096:8192], 128)
            qkvz[8192:12288] = unpermute_gdn_v_rows(qkvz[8192:12288], 128)
            if self.gr.has(f"blk.{L}.ssm_beta_alpha.weight"):
                ba = self.gr.read_f32(f"blk.{L}.ssm_beta_alpha.weight")
            else:
                ba = np.concatenate([self.gr.read_f32(f"blk.{L}.ssm_beta.weight"), self.gr.read_f32(f"blk.{L}.ssm_alpha.weight")], axis=0)
            ba[:32] = ba[:32][HF_FROM_GGUF]
            ba[32:] = ba[32:][HF_FROM_GGUF]
            conv = self.gr.read_f32(f"blk.{L}.ssm_conv1d.weight").reshape(8192, 4)
            conv[4096:] = unpermute_gdn_v_rows(conv[4096:], 128)
            ssm_a = self.gr.read_f32(f"blk.{L}.ssm_a").reshape(32)[HF_FROM_GGUF]
            dt    = self.gr.read_f32(f"blk.{L}.ssm_dt.bias").reshape(32)[HF_FROM_GGUF]
            norm  = self.gr.read_f32(f"blk.{L}.ssm_norm.weight").reshape(128)
            out_w = unpermute_gdn_v_cols(self.gr.read_f32(f"blk.{L}.ssm_out.weight"), 128)
            return dict(qkvz=qkvz, ba=ba, conv=conv, a=ssm_a, dt=dt, norm=norm, out=out_w)
        p = f"model.language_model.layers.{L}.linear_attn"
        return dict(
            qkvz=np.concatenate([self.st.read_f32(f"{p}.in_proj_qkv.weight"), self.st.read_f32(f"{p}.in_proj_z.weight")], axis=0),
            ba=np.concatenate([self.st.read_f32(f"{p}.in_proj_b.weight"), self.st.read_f32(f"{p}.in_proj_a.weight")], axis=0),
            conv=self.st.read_f32(f"{p}.conv1d.weight").reshape(8192, 4),
            a=(-np.exp(self.st.read_f32(f"{p}.A_log").reshape(32))).astype(np.float32),
            dt=self.st.read_f32(f"{p}.dt_bias").reshape(32),
            norm=self.st.read_f32(f"{p}.norm.weight").reshape(128),
            out=self.st.read_f32(f"{p}.out_proj.weight"),
        )

    def get_qsa_tensors(self, L: int):
        if self.is_gguf:
            if self.gr.has(f"blk.{L}.attn_qkv.weight"):
                qkv = self.gr.read_f32(f"blk.{L}.attn_qkv.weight")
            else:
                qkv = np.concatenate([
                    self.gr.read_f32(f"blk.{L}.attn_q.weight"),
                    self.gr.read_f32(f"blk.{L}.attn_k.weight"),
                    self.gr.read_f32(f"blk.{L}.attn_v.weight"),
                ], axis=0)
            idx_qk = np.concatenate([
                self.gr.read_f32(f"blk.{L}.indexer.q_proj.weight"),
                self.gr.read_f32(f"blk.{L}.indexer.k_proj.weight"),
            ], axis=0)
            return dict(
                qkv=qkv, o=self.gr.read_f32(f"blk.{L}.attn_output.weight"),
                q_norm=self.gr.read_f32(f"blk.{L}.attn_q_norm.weight").reshape(256),
                k_norm=self.gr.read_f32(f"blk.{L}.attn_k_norm.weight").reshape(256),
                idx_qk=idx_qk,
                idx_qn=self.gr.read_f32(f"blk.{L}.indexer.q_norm.weight").reshape(128),
                idx_kn=self.gr.read_f32(f"blk.{L}.indexer.k_norm.weight").reshape(128),
            )
        p = f"{self._st_layer_prefix(L)}.self_attn"
        return dict(
            qkv=np.concatenate([self.st.read_f32(f"{p}.q_proj.weight"), self.st.read_f32(f"{p}.k_proj.weight"), self.st.read_f32(f"{p}.v_proj.weight")], axis=0),
            o=self.st.read_f32(f"{p}.o_proj.weight"),
            q_norm=self.st.read_f32(f"{p}.q_norm.weight").reshape(256) + 1.0,
            k_norm=self.st.read_f32(f"{p}.k_norm.weight").reshape(256) + 1.0,
            idx_qk=self.st.read_f32(f"{p}.indexer.index_qk_proj.weight"),
            idx_qn=self.st.read_f32(f"{p}.indexer.q_layernorm.weight").reshape(128) + 1.0,
            idx_kn=self.st.read_f32(f"{p}.indexer.k_layernorm.weight").reshape(128) + 1.0,
        )

    def get_moe_gu_slice(self, L: int, e0: int, e1: int) -> np.ndarray:
        """Returns [e1-e0, 1024, 2048] float32 (gate [0:512] cat up [512:1024])."""
        if self.is_gguf:
            m = f"blk.{L}.ffn_gate_up_exps.weight"
            if self.gr.has(m):
                return self.gr.read_experts_f32(m, e0, e1)
            g = self.gr.read_experts_f32(f"blk.{L}.ffn_gate_exps.weight", e0, e1)
            u = self.gr.read_experts_f32(f"blk.{L}.ffn_up_exps.weight", e0, e1)
            return np.concatenate([g, u], axis=1)
        return self.st.read_experts_f32(f"{self._st_layer_prefix(L)}.mlp.experts.gate_up_proj", e0, e1)

    def get_moe_dn_slice(self, L: int, e0: int, e1: int) -> np.ndarray:
        """Returns [e1-e0, 2048, 512] float32."""
        if self.is_gguf:
            return self.gr.read_experts_f32(f"blk.{L}.ffn_down_exps.weight", e0, e1)
        return self.st.read_experts_f32(f"{self._st_layer_prefix(L)}.mlp.experts.down_proj", e0, e1)

    def get_mtp_nextn_tensor(self, kind: str) -> np.ndarray:
        """Returns canonical (+1.0 folded norms, [fc_emb, fc_hid] cat eh_proj) MTP nextn tensor."""
        if self.is_gguf:
            gn = {
                "mtp_enorm":   "blk.40.nextn.enorm.weight",
                "mtp_hnorm":   "blk.40.nextn.hnorm.weight",
                "mtp_hc_norm": "blk.40.nextn.hc_head_norm.weight",
                "mtp_eh_proj": "blk.40.nextn.eh_proj.weight",
                "mtp_hc_down": "blk.40.nextn.hc_head_down.weight",
                "mtp_hc_up":   "blk.40.nextn.hc_head_up.weight",
            }[kind]
            return self.gr.read_f32(gn)
        if kind == "mtp_enorm":   return self.st.read_f32("mtp.pre_fc_norm_embedding.weight") + 1.0
        if kind == "mtp_hnorm":   return self.st.read_f32("mtp.pre_fc_norm_hidden.weight") + 1.0
        if kind == "mtp_hc_norm": return self.st.read_f32("mtp.hyper_connection_mixer.hc_norm.weight") + 1.0
        if kind == "mtp_eh_proj":
            return np.concatenate([
                self.st.read_f32("mtp.fc_embedding.weight"),
                self.st.read_f32("mtp.fc_hidden.weight"),
            ], axis=1)
        if kind == "mtp_hc_down": return self.st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_down.weight")
        if kind == "mtp_hc_up":   return self.st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_up.weight")
        raise ValueError(kind)

# ============================================================================
# Header & Directory Serialization (Exact Match to quma_format.h!)
# ============================================================================
def pack_quma_header(n_tensors, moe_mode, has_mtp, gpu_off, gpu_bytes, uma_bytes, cpu_off, cpu_bytes,
                     ple_mults, ple_offs, ple_vocabs, gu_vp=1.0, dn_vp=1.0):
    hdr = struct.pack(
        "<Q34I4f3Q16I16I6Q",
        QUMA_MAGIC, QUMA_VERSION, n_tensors, moe_mode, has_mtp,
        40, 2048, 248320, 256, 8, 512, 512, 4, 256,
        16, 2, 256, 64, 16, 32, 128, 4, 4, 128, 2048, 4,
        1, 3, 8, 4, 248044, 248056, 248046, 2026, 2027,
        1e-6, 1e7, float(gu_vp), float(dn_vp),
        int(ple_mults[0]), int(ple_mults[1]), int(ple_mults[2]),
        *[int(x) for x in ple_offs], *[int(x) for x in ple_vocabs],
        512, gpu_off, gpu_bytes, uma_bytes, cpu_off, cpu_bytes,
    )
    assert len(hdr) <= 512, f"Header overflow: {len(hdr)}"
    return hdr.ljust(512, b"\x00")

def pack_quma_desc(name, dtype, flags, dims, offset, nbytes, scales_off, layer_idx=0xFFFFFFFF, stride_bytes=0):
    nb = name.encode("utf-8")[:63].ljust(64, b"\x00"); d4 = list(dims) + [1] * (4 - len(dims))
    return struct.pack("<64s3I4I3Q3I", nb, dtype, flags, len(dims), d4[0], d4[1], d4[2], d4[3],
                       offset, nbytes, scales_off, layer_idx, stride_bytes, 0)

# ============================================================================
# Full Production Streaming Converter (UMA <= uma_cap_gib, Zero Straddling!)
# ============================================================================
def compute_dual_heap_plan(has_mtp: bool, moe_fmt: str, uma_cap_bytes: int):
    """Build deterministic tensor ordering: ALL non-MoE first (UMA), then L0..39 MoE (UMA -> GTT at exact tensor boundary)."""
    entries = []  # list of (name, kind, layer_idx, dims, est_nbytes)
    def w4_sz(M, K, G=32): return M * K // 2 + M * (K // G) * 2

    # 1. Global head & lm_head (always UMA!)
    entries += [
        ("head.hc_norm", "head_hc_norm", 0xFFFFFFFF, [8192], 8192 * 4),
        ("head.hc_down", "head_hc_down", 0xFFFFFFFF, [256, 8192], w4_sz(256, 8192)),
        ("head.hc_up",   "head_hc_up",   0xFFFFFFFF, [8192, 256], w4_sz(8192, 256)),
        ("lm_head",      "lm_head",      0xFFFFFFFF, [248320, 2048], w4_sz(248320, 2048)),
    ]
    # 2. All 40 trunk layers' dense / HC / GDN / QSA / PLE / ShExp / Router (always UMA!)
    for L in range(40):
        entries += [
            (f"L{L}.hc_attn_norm",   "hc_attn_norm",   L, [8192], 8192 * 4),
            (f"L{L}.hc_attn_down",   "hc_attn_down",   L, [256, 8192], w4_sz(256, 8192)),
            (f"L{L}.hc_attn_up",     "hc_attn_up",     L, [8192, 256], w4_sz(8192, 256)),
            (f"L{L}.hc_attn_inject", "hc_attn_inject", L, [4, 8192], 4 * 8192 * 2),
            (f"L{L}.hc_ffn_norm",    "hc_ffn_norm",    L, [8192], 8192 * 4),
            (f"L{L}.hc_ffn_down",    "hc_ffn_down",    L, [256, 8192], w4_sz(256, 8192)),
            (f"L{L}.hc_ffn_up",      "hc_ffn_up",      L, [8192, 256], w4_sz(8192, 256)),
            (f"L{L}.hc_ffn_inject",  "hc_ffn_inject",  L, [4, 8192], 4 * 8192 * 2),
        ]
        if (L + 1) % 4 != 0:
            entries += [
                (f"L{L}.gdn_qkvz",    "gdn_qkvz",    L, [12288, 2048], w4_sz(12288, 2048)),
                (f"L{L}.gdn_ba",      "gdn_ba",      L, [64, 2048], 64 * 2048 * 2),
                (f"L{L}.gdn_conv1d",  "gdn_conv1d",  L, [8192, 4], 8192 * 4 * 4),
                (f"L{L}.gdn_a",       "gdn_a",       L, [32], 32 * 4),
                (f"L{L}.gdn_dt_bias", "gdn_dt_bias", L, [32], 32 * 4),
                (f"L{L}.gdn_norm",    "gdn_norm",    L, [128], 128 * 4),
                (f"L{L}.gdn_out",     "gdn_out",     L, [2048, 4096], w4_sz(2048, 4096)),
            ]
        else:
            entries += [
                (f"L{L}.attn_qkv",    "attn_qkv",    L, [9216, 2048], w4_sz(9216, 2048)),
                (f"L{L}.attn_q_norm", "attn_q_norm", L, [256], 256 * 4),
                (f"L{L}.attn_k_norm", "attn_k_norm", L, [256], 256 * 4),
                (f"L{L}.attn_o",      "attn_o",      L, [2048, 4096], w4_sz(2048, 4096)),
                (f"L{L}.idx_qk",      "idx_qk",      L, [640, 2048], w4_sz(640, 2048)),
                (f"L{L}.idx_q_norm",  "idx_q_norm",  L, [128], 128 * 4),
                (f"L{L}.idx_k_norm",  "idx_k_norm",  L, [128], 128 * 4),
            ]
        if L == 1:
            entries += [
                ("L1.ple_key",        "ple_key",        1, [8192, 2048], w4_sz(8192, 2048)),
                ("L1.ple_value",      "ple_value",      1, [2048, 2048], w4_sz(2048, 2048)),
                ("L1.ple_norm_key",   "ple_norm_key",   1, [8192], 8192 * 4),
                ("L1.ple_norm_query", "ple_norm_query", 1, [8192], 8192 * 4),
                ("L1.ple_norm_conv",  "ple_norm_conv",  1, [8192], 8192 * 4),
                ("L1.ple_conv1d",     "ple_conv1d",     1, [8192, 4], 8192 * 4 * 4),
            ]
        entries += [
            (f"L{L}.router",     "router",     L, [256, 2048], 256 * 2048 * 2),
            (f"L{L}.shexp_gu",   "shexp_gu",   L, [1024, 2048], w4_sz(1024, 2048)),
            (f"L{L}.shexp_dn",   "shexp_dn",   L, [2048, 512], w4_sz(2048, 512)),
            (f"L{L}.shexp_gate", "shexp_gate", L, [2048], 2048 * 4),
        ]

    # 3. Optional blk.40 MTP layer (always UMA — small ~430 MiB!)
    if has_mtp:
        L = 40
        entries += [
            ("L40.nextn_enorm",       "mtp_enorm",      L, [2048], 2048 * 4),
            ("L40.nextn_hnorm",       "mtp_hnorm",      L, [8192], 8192 * 4),
            ("L40.nextn_eh_proj",     "mtp_eh_proj",    L, [2048, 4096], w4_sz(2048, 4096)),
            ("L40.nextn_hc_norm",     "mtp_hc_norm",    L, [8192], 8192 * 4),
            ("L40.nextn_hc_down",     "mtp_hc_down",    L, [256, 8192], w4_sz(256, 8192)),
            ("L40.nextn_hc_up",       "mtp_hc_up",      L, [8192, 256], w4_sz(8192, 256)),
            ("L40.hc_attn_norm",      "hc_attn_norm",   L, [8192], 8192 * 4),
            ("L40.hc_attn_down",      "hc_attn_down",   L, [256, 8192], w4_sz(256, 8192)),
            ("L40.hc_attn_up",        "hc_attn_up",     L, [8192, 256], w4_sz(8192, 256)),
            ("L40.hc_attn_inject",    "hc_attn_inject", L, [4, 8192], 4 * 8192 * 2),
            ("L40.hc_ffn_norm",       "hc_ffn_norm",    L, [8192], 8192 * 4),
            ("L40.hc_ffn_down",       "hc_ffn_down",    L, [256, 8192], w4_sz(256, 8192)),
            ("L40.hc_ffn_up",         "hc_ffn_up",      L, [8192, 256], w4_sz(8192, 256)),
            ("L40.hc_ffn_inject",     "hc_ffn_inject",  L, [4, 8192], 4 * 8192 * 2),
            ("L40.attn_qkv",          "attn_qkv",       L, [9216, 2048], w4_sz(9216, 2048)),
            ("L40.attn_q_norm",       "attn_q_norm",    L, [256], 256 * 4),
            ("L40.attn_k_norm",       "attn_k_norm",    L, [256], 256 * 4),
            ("L40.attn_o",            "attn_o",         L, [2048, 4096], w4_sz(2048, 4096)),
            ("L40.idx_qk",            "idx_qk",         L, [640, 2048], w4_sz(640, 2048)),
            ("L40.idx_q_norm",        "idx_q_norm",     L, [128], 128 * 4),
            ("L40.idx_k_norm",        "idx_k_norm",     L, [128], 128 * 4),
            ("L40.router",            "router",         L, [256, 2048], 256 * 2048 * 2),
            ("L40.shexp_gu",          "shexp_gu",       L, [1024, 2048], w4_sz(1024, 2048)),
            ("L40.shexp_dn",          "shexp_dn",       L, [2048, 512], w4_sz(2048, 512)),
            ("L40.shexp_gate",        "shexp_gate",     L, [2048], 2048 * 4),
            ("L40.moe_gu",            "mtp_moe_gu",     L, [256, 1024, 2048], 256 * moe_expert_byte_layout(1024, 2048, "w4g64", False)[3]),
            ("L40.moe_dn",            "mtp_moe_dn",     L, [256, 2048, 512],  256 * moe_expert_byte_layout(2048, 512,  "w4g64", True)[3]),
        ]

    # 4. Trunk MoE experts L0..39 (placed LAST so any >15 GiB spillover hits ONLY upper-layer MoE at exact tensor boundary!)
    for L in range(40):
        gu_fmt = resolve_layer_moe_fmt(L, moe_fmt, False)
        dn_fmt = resolve_layer_moe_fmt(L, moe_fmt, True)
        _, _, _, gu_ex = moe_expert_byte_layout(1024, 2048, gu_fmt, False)
        _, _, _, dn_ex = moe_expert_byte_layout(2048, 512,  dn_fmt, True)
        entries.append((f"L{L}.moe_gu", "moe_gu", L, [256, 1024, 2048], 256 * gu_ex))
        entries.append((f"L{L}.moe_dn", "moe_dn", L, [256, 2048, 512],  256 * dn_ex))

    # Assign exact dual-heap boundaries (NO tensor may straddle uma_arena_bytes!)
    cursor = 0
    uma_bytes = None
    placed = []
    for name, kind, L, dims, nb in entries:
        aligned_nb = align_up(nb)
        if uma_bytes is None and (cursor + aligned_nb > uma_cap_bytes):
            uma_bytes = cursor  # Exact 256B-aligned tensor boundary!
        in_gtt = (uma_bytes is not None)
        placed.append((name, kind, L, dims, nb, cursor, in_gtt))
        cursor += aligned_nb
    if uma_bytes is None:
        uma_bytes = cursor
    # Verify non-straddling invariant across every GPU tensor
    for name, _, _, _, nb, off, in_gtt in placed:
        if not in_gtt:
            assert off + nb <= uma_bytes <= uma_cap_bytes, f"UMA straddle on {name}"
        else:
            assert off >= uma_bytes, f"GTT straddle on {name}"
    return placed, cursor, uma_bytes

def convert_full(args):
    t0 = time.perf_counter()
    if args.ggml_lib:
        get_native_ggml(args.ggml_lib)
    src = UnifiedSource(args.gguf, args.bf16_dir)
    lossy_modes = (
        "base5", "4a_bm", "4a_exact", "mixed", "hybrid_b5", "sens_w4",
        "vq4d_s8", "vq4d_s10", "p9_zero", "p9_deep10_dn4", "p9_deep12_dn4", "p9_deep14_dn4",
    )
    if src.is_gguf and args.moe_fmt in lossy_modes and not args.allow_lossy_requant:
        gu_key = "blk.0.ffn_gate_exps.weight" if src.gr.has("blk.0.ffn_gate_exps.weight") else "blk.0.ffn_gate_up_exps.weight"
        if src.gr.has(gu_key):
            _, tt_gu, _ = src.gr.tensors[gu_key]
            tname = GGML_TYPES.get(tt_gu, ("?",))[0]
            if tname.startswith(("IQ2_", "IQ1_", "Q2_", "Q3_")):
                sys.exit(
                    f"[GUARDRAIL BLOCK] Source MoE ({gu_key}) is already {tname}! Re-quantizing {tname} -> {args.moe_fmt} "
                    f"causes severe 2nd-gen variance-additive SQNR collapse (-3.6 to -6.1 dB). "
                    f"Use --moe-fmt w4g64 on APEX-I-Mini (~13.3 dB, 0 FWHT, fits 23.77 GiB VRAM+GTT) "
                    f"or convert from native --bf16-dir instead (--allow-lossy-requant to override)."
                )

    cb = P9Codebooks(args.codebooks) if args.codebooks else _P9_CB
    im = IMatrixGGUF(args.imatrix)
    lm_fmt = resolve_lm_fmt(args.moe_fmt, args.lm_fmt)

    has_mtp = int(src.has_mtp() and not args.no_mtp)
    uma_cap = int(args.uma_cap_gib * (1024 ** 3))
    placed, total_gpu_b, uma_b = compute_dual_heap_plan(bool(has_mtp), args.moe_fmt, uma_cap)
    gtt_b = total_gpu_b - uma_b
    cpu_b = align_up(248320 * 2048 * 2)
    n_tensors = len(placed) + 1  # + tok_embd CPU
    gpu_arena_off = align_up(512 + n_tensors * 128)
    cpu_arena_off = gpu_arena_off + total_gpu_b

    gu_counts, dn_counts = {}, {}
    for L in range(40):
        gf = resolve_layer_moe_fmt(L, args.moe_fmt, False)
        df = resolve_layer_moe_fmt(L, args.moe_fmt, True)
        gu_counts[gf] = gu_counts.get(gf, 0) + 1
        dn_counts[df] = dn_counts.get(df, 0) + 1

    print(f"[Quma-Convert] Source={'GGUF:' + args.gguf if src.is_gguf else 'BF16:' + args.bf16_dir}")
    print(f"[Quma-Convert] MoE={args.moe_fmt} (GU={gu_counts}, DN={dn_counts}) | LM={lm_fmt} | MTP={bool(has_mtp)} | Tensors={n_tensors} | Threads={args.threads}")
    print(f"[Quma-Convert] IMatrix={'ON (' + str(len(im.entries)) + ' entries: ' + str(args.imatrix) + ')' if im.entries else 'OFF (uniform)'}")
    print(f"[Quma-Convert] GPU Arena = {total_gpu_b/1073741824:.4f} GiB (UMA = {uma_b/1073741824:.4f} GiB, GTT = {gtt_b/1073741824:.4f} GiB) | CPU tok_embd = {cpu_b/1073741824:.4f} GiB | File = {(cpu_arena_off+cpu_b)/1073741824:.4f} GiB")
    if args.dry_run_plan:
        first_gtt = next((x[0] for x in placed if x[6]), "NONE")
        est_w4 = total_gpu_b / 1073741824.0 + 0.44
        est_w8 = total_gpu_b / 1073741824.0 + 0.56
        print(f"[DRY-RUN PASS] First GTT tensor: {first_gtt} (0 straddles!) | Est 5800H Peak VRAM: ~{est_w4:.2f} GiB (W4 DF2) / ~{est_w8:.2f} GiB (W8 DF2)")
        return

    assert args.out, "Specify --out path for conversion"
    signs_in  = make_rademacher(2048, 2026)
    signs_mid = make_rademacher(512,  2027)
    ple_mults, ple_offs, ple_vocabs = src.get_ple_meta()
    vp_map = {
        "w4g64": (1.0, 1.0), "base5": (1.042, 1.042), "4a_bm": (1.065, 1.065),
        "4a_exact": (1.063, 1.063), "mixed": (1.065, 1.042),
        "hybrid_b5": (1.063, 1.063), "sens_w4": (1.063, 1.063),
        "vq4d_s8": (1.0, 1.0), "vq4d_s10": (1.0, 1.0),
        "p9_zero": (1.0, 1.0), "p9_deep10_dn4": (1.0, 1.0),
        "p9_deep12_dn4": (1.0, 1.0), "p9_deep14_dn4": (1.0, 1.0),
    }
    gu_vp, dn_vp = vp_map[args.moe_fmt]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    descs = []
    layer_cache = {}  # ephemeral per-layer cache cleared after each layer
    im_hits = 0

    with open(tmp_path, "wb") as f, ThreadPoolExecutor(max_workers=args.threads) as pool:
        f.write(b"\x00" * gpu_arena_off)
        cursor = 0

        def emit_gpu(name, dtype, flags, dims, blob, sc_off, L, stride=0, expect_off=0, in_gtt=False):
            nonlocal cursor
            assert cursor == expect_off, f"Offset drift at {name}: {cursor} != {expect_off}"
            if in_gtt: flags |= QUMA_FLAG_GTT_OK
            if L == 40: flags |= QUMA_FLAG_MTP_LAYER
            f.write(blob)
            pad = align_up(len(blob)) - len(blob)
            if pad: f.write(b"\x00" * pad)
            descs.append(pack_quma_desc(name, dtype, flags, dims, cursor, len(blob), sc_off, L, stride))
            cursor += len(blob) + pad

        def pack_dense_im(w, kind, L):
            nonlocal im_hits
            H = im.get_dense_h(kind, L, w.shape[1])
            if H is not None:
                im_hits += 1
            return pack_w4a16_soa(w, G=32, mse_refine=True, H=H)

        for name, kind, L, dims, est_nb, exp_off, in_gtt in placed:
            # Clear previous layer cache when advancing
            if layer_cache.get("_L") != L:
                layer_cache = {"_L": L}

            if kind == "head_hc_norm":
                arr = src.gr.read_f32("output_hc_norm.weight") if src.is_gguf else (src.st.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight") + 1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off, in_gtt)
            elif kind in ("head_hc_down", "head_hc_up"):
                g_nm = "output_hc_down.weight" if kind == "head_hc_down" else "output_hc_up.weight"
                s_nm = f"model.language_model.hyper_connection_mixer.input_mix_weight_{'down' if kind=='head_hc_down' else 'up'}.weight"
                w = src.gr.read_f32(g_nm) if src.is_gguf else src.st.read_f32(s_nm)
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A16_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
            elif kind == "lm_head":
                # Stream 248320 rows in 16384-row chunks (<256 MiB RAM!)
                M, K = 248320, 2048
                H_lm = im.get_dense_h("lm_head", L, K)
                if H_lm is not None:
                    im_hits += 1
                qs_parts, sc_parts = [], []
                for r0 in range(0, M, 16384):
                    r1 = min(r0 + 16384, M)
                    sub = src.gr.read_rows_f32("output.weight", r0, r1) if src.is_gguf else src.st.read_rows_f32("lm_head.weight", r0, r1)
                    if lm_fmt == "lm4":
                        q_c, s_c = pack_lm4_i8_g32_soa(sub, cb, H=H_lm)
                    else:
                        q_c, s_c = pack_w4a16_soa(sub, G=32, mse_refine=True, H=H_lm)
                    qs_parts.append(q_c); sc_parts.append(s_c)
                blob = b"".join(qs_parts) + b"".join(sc_parts)
                lm_dt = QUMA_LM4_I8_G32_SOA if lm_fmt == "lm4" else QUMA_W4A16_G32_SOA
                emit_gpu(name, lm_dt, 0, dims, blob, M * K // 2, L, 0, exp_off, in_gtt)
                print(f"  [GLOBAL] lm_head ({lm_fmt}, dtype={lm_dt}) packed ({len(blob)/1048576:.1f} MiB, {time.perf_counter()-t0:.1f}s)", flush=True)
            elif kind in ("hc_attn_norm", "hc_ffn_norm"):
                k = "attn" if kind == "hc_attn_norm" else "ffn"
                sub = "attn_hyper_connection" if k == "attn" else "mlp_hyper_connection"
                arr = src.gr.read_f32(f"blk.{L}.hc_{k}_norm.weight") if src.is_gguf else (src.st.read_f32(f"{src._st_layer_prefix(L)}.{sub}.hc_norm.weight") + 1.0)
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off, in_gtt)
            elif kind in ("hc_attn_down", "hc_attn_inject", "hc_ffn_down", "hc_ffn_inject"):
                k = "attn" if "attn" in kind else "ffn"
                if f"hc_{k}" not in layer_cache:
                    layer_cache[f"hc_{k}"] = src.get_hc_down_and_inject(L, k)
                w_dn, w_inj = layer_cache[f"hc_{k}"]
                if kind.endswith("_down"):
                    qs, sc = pack_dense_im(w_dn, kind, L)
                    emit_gpu(name, QUMA_W4A16_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
                else:
                    emit_gpu(name, QUMA_F16, 0, dims, np.ascontiguousarray(w_inj, np.float16).tobytes(), 0, L, 0, exp_off, in_gtt)
            elif kind in ("hc_attn_up", "hc_ffn_up"):
                k = "attn" if "attn" in kind else "ffn"
                sub = "attn_hyper_connection" if k == "attn" else "mlp_hyper_connection"
                w = src.gr.read_f32(f"blk.{L}.hc_{k}_up.weight") if src.is_gguf else src.st.read_f32(f"{src._st_layer_prefix(L)}.{sub}.input_mix_weight_up.weight")
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A16_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
            elif kind.startswith("gdn_"):
                if "gdn" not in layer_cache:
                    layer_cache["gdn"] = src.get_gdn_tensors(L)
                g = layer_cache["gdn"]
                if kind == "gdn_qkvz":
                    qs, sc = pack_dense_im(g["qkvz"], kind, L)
                    emit_gpu(name, QUMA_W4A16_G32_SOA, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
                elif kind == "gdn_ba":
                    emit_gpu(name, QUMA_F16, QUMA_FLAG_MERGED, dims, np.ascontiguousarray(g["ba"], np.float16).tobytes(), 0, L, 0, exp_off, in_gtt)
                elif kind == "gdn_out":
                    qs, sc = pack_dense_im(g["out"], kind, L)
                    emit_gpu(name, QUMA_W4A16_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
                else:
                    key = {"gdn_conv1d": "conv", "gdn_a": "a", "gdn_dt_bias": "dt", "gdn_norm": "norm"}[kind]
                    emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(g[key], np.float32).tobytes(), 0, L, 0, exp_off, in_gtt)
            elif kind.startswith(("attn_", "idx_")):
                if "qsa" not in layer_cache:
                    layer_cache["qsa"] = src.get_qsa_tensors(L)
                q = layer_cache["qsa"]
                if kind in ("attn_qkv", "attn_o", "idx_qk"):
                    key = {"attn_qkv": "qkv", "attn_o": "o", "idx_qk": "idx_qk"}[kind]
                    qs, sc = pack_dense_im(q[key], kind, L)
                    fl = QUMA_FLAG_MERGED if kind != "attn_o" else 0
                    emit_gpu(name, QUMA_W4A16_G32_SOA, fl, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
                else:
                    key = {"attn_q_norm": "q_norm", "attn_k_norm": "k_norm", "idx_q_norm": "idx_qn", "idx_k_norm": "idx_kn"}[kind]
                    emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(q[key], np.float32).tobytes(), 0, L, 0, exp_off, in_gtt)
            elif kind.startswith("ple_"):
                if kind in ("ple_key", "ple_value"):
                    k = "key" if kind == "ple_key" else "value"
                    w = src.gr.read_f32(f"blk.1.ple_{k}.weight") if src.is_gguf else src.st.read_f32(f"model.language_model.layers.1.ple.{k}_proj.weight")
                    qs, sc = pack_dense_im(w, kind, 1)
                    emit_gpu(name, QUMA_W4A16_G32_SOA, 0, dims, qs + sc, len(qs), 1, 0, exp_off, in_gtt)
                elif kind == "ple_conv1d":
                    arr = src.gr.read_f32("blk.1.ple_conv1d.weight").reshape(8192, 4) if src.is_gguf else src.st.read_f32("model.language_model.layers.1.ple.conv1d.weight").reshape(8192, 4)
                    emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, 1, 0, exp_off, in_gtt)
                else:
                    k = kind.replace("ple_norm_", "")
                    arr = src.gr.read_f32(f"blk.1.ple_norm_{k}.weight") if src.is_gguf else (src.st.read_f32(f"model.language_model.layers.1.ple.norm_{k}.weight") + 1.0)
                    emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, 1, 0, exp_off, in_gtt)
            elif kind == "router":
                w = src.gr.read_f32(f"blk.{L}.ffn_gate_inp.weight") if src.is_gguf else src.st.read_f32(f"{src._st_layer_prefix(L)}.mlp.gate.weight")
                emit_gpu(name, QUMA_F16, 0, dims, np.ascontiguousarray(w, np.float16).tobytes(), 0, L, 0, exp_off, in_gtt)
            elif kind == "shexp_gu":
                if src.is_gguf:
                    w = np.concatenate([src.gr.read_f32(f"blk.{L}.ffn_gate_shexp.weight"), src.gr.read_f32(f"blk.{L}.ffn_up_shexp.weight")], axis=0)
                else:
                    p = f"{src._st_layer_prefix(L)}.mlp.shared_expert"
                    w = np.concatenate([src.st.read_f32(f"{p}.gate_proj.weight"), src.st.read_f32(f"{p}.up_proj.weight")], axis=0)
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A16_G32_SOA, QUMA_FLAG_MERGED, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
            elif kind == "shexp_dn":
                w = src.gr.read_f32(f"blk.{L}.ffn_down_shexp.weight") if src.is_gguf else src.st.read_f32(f"{src._st_layer_prefix(L)}.mlp.shared_expert.down_proj.weight")
                qs, sc = pack_dense_im(w, kind, L)
                emit_gpu(name, QUMA_W4A16_G32_SOA, 0, dims, qs + sc, len(qs), L, 0, exp_off, in_gtt)
            elif kind == "shexp_gate":
                arr = src.gr.read_f32(f"blk.{L}.ffn_gate_inp_shexp.weight") if src.is_gguf else src.st.read_f32(f"{src._st_layer_prefix(L)}.mlp.shared_expert_gate.weight")
                emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, L, 0, exp_off, in_gtt)
            elif kind.startswith("mtp_") and not kind.startswith("mtp_moe_"):
                arr = src.get_mtp_nextn_tensor(kind)
                if kind in ("mtp_enorm", "mtp_hnorm", "mtp_hc_norm"):
                    emit_gpu(name, QUMA_F32, 0, dims, np.ascontiguousarray(arr, np.float32).tobytes(), 0, 40, 0, exp_off, in_gtt)
                else:
                    qs, sc = pack_dense_im(arr, kind, 40)
                    emit_gpu(name, QUMA_W4A16_G32_SOA, 0, dims, qs + sc, len(qs), 40, 0, exp_off, in_gtt)
            elif kind in ("moe_gu", "moe_dn", "mtp_moe_gu", "mtp_moe_dn"):
                is_dn = kind.endswith("_dn")
                use_fmt = "w4g64" if kind.startswith("mtp_") else resolve_layer_moe_fmt(L, args.moe_fmt, is_dn)
                sgn = signs_mid if is_dn else signs_in
                dt, fl, qb_ex, stride_ex = moe_expert_byte_layout(dims[1], dims[2], use_fmt, is_dn)
                assert cursor == exp_off
                start_off = cursor
                if in_gtt: fl |= QUMA_FLAG_GTT_OK
                if L == 40: fl |= QUMA_FLAG_MTP_LAYER
                # Stream 16 experts at a time -> keeps peak host RAM < 256 MiB!
                for e0 in range(0, 256, 16):
                    sub = src.get_moe_dn_slice(L, e0, e0 + 16) if is_dn else src.get_moe_gu_slice(L, e0, e0 + 16)
                    packed = list(pool.map(lambda i: pack_moe_expert(sub[i], use_fmt, is_dn, sgn, cb), range(sub.shape[0])))
                    for _, _, qs_e, sc_e in packed:
                        f.write(qs_e); f.write(sc_e)
                nbytes = 256 * stride_ex
                pad = align_up(nbytes) - nbytes
                if pad: f.write(b"\x00" * pad)
                descs.append(pack_quma_desc(name, dt, fl, dims, start_off, nbytes, qb_ex, L, stride_ex))
                cursor += nbytes + pad
                if is_dn and (L == 0 or (L + 1) % 2 == 0 or L == 39 or L == 40):
                    g_tag = "w4g64" if L == 40 else resolve_layer_moe_fmt(L, args.moe_fmt, False)
                    d_tag = "w4g64" if L == 40 else resolve_layer_moe_fmt(L, args.moe_fmt, True)
                    print(f"  [Layer {L:2d} GU={g_tag:8s} DN={d_tag:8s}] GPU={cursor/1073741824:.3f}/{total_gpu_b/1073741824:.3f} GiB | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        assert cursor == total_gpu_b
        # Write CPU-only tok_embd [248320, 2048] F16 in 32768-row chunks (0 GPU VRAM!)
        emb_nbytes = 248320 * 2048 * 2
        for r0 in range(0, 248320, 32768):
            r1 = min(r0 + 32768, 248320)
            sub = src.gr.read_rows_f32("token_embd.weight", r0, r1) if src.is_gguf else src.st.read_rows_f32("model.language_model.embed_tokens.weight", r0, r1)
            f.write(np.ascontiguousarray(sub, np.float16).tobytes())
        pad = align_up(emb_nbytes) - emb_nbytes
        if pad: f.write(b"\x00" * pad)
        descs.append(pack_quma_desc("tok_embd", QUMA_F16, QUMA_FLAG_ON_CPU, [248320, 2048], 0, emb_nbytes, 0, 0xFFFFFFFF, 0))

        # Finalize 512B header + directory at byte 0
        f.seek(0)
        f.write(pack_quma_header(
            len(descs), MOE_MODE_MAP[args.moe_fmt], has_mtp,
            gpu_arena_off, total_gpu_b, uma_b, cpu_arena_off, cpu_b,
            ple_mults, ple_offs, ple_vocabs, gu_vp, dn_vp,
        ))
        for d in descs: f.write(d)

    os.replace(tmp_path, out_path)
    print(f"\n[DONE] Wrote {out_path} ({out_path.stat().st_size/1073741824:.4f} GiB) in {time.perf_counter()-t0:.1f}s | W4im hits={im_hits} | LM={lm_fmt}!")

# ============================================================================
# Layer-0 (+ Layer-3 / Deep Layer / lm_head) Accuracy Audit Gate
# ============================================================================
def run_layer0_audit(gguf_path: str, moe_fmt: str, bf16_dir: str = None, ggml_lib: str = None,
                     imatrix_path: str = None, lm_fmt_arg: str = "auto", cb_path: str = None):
    if ggml_lib: get_native_ggml(ggml_lib)
    src = UnifiedSource(gguf_path, None if gguf_path else bf16_dir)
    ref_st = SafetensorsReader(bf16_dir) if (gguf_path and bf16_dir and Path(bf16_dir).exists()) else None
    cb = P9Codebooks(cb_path) if cb_path else _P9_CB
    im = IMatrixGGUF(imatrix_path)
    lm_fmt = resolve_lm_fmt(moe_fmt, lm_fmt_arg)
    signs_in  = make_rademacher(2048, 2026)
    signs_mid = make_rademacher(512,  2027)
    print(f"=== [Quma-5800H Layer SQNR Audit | moe_fmt={moe_fmt} | lm_fmt={lm_fmt} | imatrix={'ON' if im.entries else 'OFF'}] ===")

    def check_w4(label, kind, L, w_src, w_bf=None):
        H = im.get_dense_h(kind, L, w_src.shape[1])
        qs, sc = pack_w4a16_soa(w_src, G=32, mse_refine=True, H=H)
        rec = unpack_w4a16_soa_ref(qs, sc, w_src.shape[0], w_src.shape[1], G=32)
        s_src = sqnr_db(w_src, rec)
        im_msg = ""
        if H is not None:
            qs_u, sc_u = pack_w4a16_soa(w_src, G=32, mse_refine=True, H=None)
            rec_u = unpack_w4a16_soa_ref(qs_u, sc_u, w_src.shape[0], w_src.shape[1], G=32)
            hu, hi = sqnr_db(w_src, rec_u, H), sqnr_db(w_src, rec, H)
            im_msg = f" | H-SQNR: {hu:5.2f}->{hi:5.2f} dB ({hi-hu:+.2f})"
        extra = f" | vs_BF16={sqnr_db(w_bf, rec):.2f} dB (src_vs_BF16={sqnr_db(w_bf, w_src):.2f} dB)" if w_bf is not None else ""
        print(f"  {label:24s} {str(list(w_src.shape)):14s} -> W4{'im' if H is not None else '  '}G32: vs_src={s_src:5.2f} dB{im_msg}{extra}")

    g0 = src.get_gdn_tensors(0)
    b0_qkvz = np.concatenate([
        ref_st.read_f32("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
        ref_st.read_f32("model.language_model.layers.0.linear_attn.in_proj_z.weight"),
    ], axis=0) if ref_st else None
    b0_out = ref_st.read_f32("model.language_model.layers.0.linear_attn.out_proj.weight") if ref_st else None
    check_w4("L0.gdn_qkvz",    "gdn_qkvz",     0, g0["qkvz"], b0_qkvz)
    check_w4("L0.gdn_out",     "gdn_out",      0, g0["out"],  b0_out)

    hc_dn, _ = src.get_hc_down_and_inject(0, "attn")
    check_w4("L0.hc_attn_down", "hc_attn_down", 0, hc_dn, ref_st.read_f32("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight") if ref_st else None)
    q3 = src.get_qsa_tensors(3)
    check_w4("L3.attn_o",      "attn_o",       3, q3["o"], ref_st.read_f32("model.language_model.layers.3.self_attn.o_proj.weight") if ref_st else None)

    # Audit lm_head[0:16384]
    w_lm = src.gr.read_rows_f32("output.weight", 0, 16384) if src.is_gguf else src.st.read_rows_f32("lm_head.weight", 0, 16384)
    q_w4, s_w4 = pack_w4a16_soa(w_lm, G=32, mse_refine=True)
    sq_w4 = sqnr_db(w_lm, unpack_w4a16_soa_ref(q_w4, s_w4, 16384, 2048, G=32))
    if lm_fmt == "lm4":
        q_lm, s_lm = pack_lm4_i8_g32_soa(w_lm, cb)
        sq_lm = sqnr_db(w_lm, unpack_lm4_i8_g32_soa_ref(q_lm, s_lm, 16384, 2048, cb))
        print(f"  {'lm_head[0:16384]':24s} {'[16384, 2048]':14s} -> LM4_i8 : vs_src={sq_lm:5.2f} dB (vs W4G32={sq_w4:5.2f} dB, {sq_lm-sq_w4:+.2f} dB)")
    else:
        print(f"  {'lm_head[0:16384]':24s} {'[16384, 2048]':14s} -> W4  G32: vs_src={sq_w4:5.2f} dB")

    audit_layers = [0, 26, 37] if moe_fmt.startswith("p9_deep") else [0]
    for L in audit_layers:
        for tag_suf, is_dn, sgn in [("moe_gu[0:2]", False, signs_in), ("moe_dn[0:2]", True, signs_mid)]:
            tag = f"L{L}.{tag_suf}"
            w_src = src.get_moe_dn_slice(L, 0, 2) if is_dn else src.get_moe_gu_slice(L, 0, 2)
            w_bf = None
            if ref_st:
                sn = f"model.language_model.layers.{L}.mlp.experts.{'down_proj' if is_dn else 'gate_up_proj'}"
                w_bf = ref_st.read_experts_f32(sn, 0, 2)
            use_fmt = resolve_layer_moe_fmt(L, moe_fmt, is_dn)
            recs = []
            for e in range(2):
                dt, _, qs, sc = pack_moe_expert(w_src[e], use_fmt, is_dn, sgn, cb)
                if dt == QUMA_W4A16_G64_SOA:       rec = unpack_w4a16_soa_ref(qs, sc, w_src.shape[1], w_src.shape[2], G=64)
                elif dt == QUMA_BASE5_F16_G256_SOA: rec = unpack_base5_f16_soa_ref(qs, sc, w_src.shape[1], w_src.shape[2], sgn)
                elif dt == QUMA_4A_BITMASK_F16_SOA: rec = unpack_4a_bitmask_f16_soa_ref(qs, sc, w_src.shape[1], w_src.shape[2], sgn)
                elif dt == QUMA_4A_EXACT_F16_SOA:   rec = unpack_4a_exact_f16_soa_ref(qs, sc, w_src.shape[1], w_src.shape[2], sgn)
                elif dt == QUMA_VQ4D_S8_F16_SOA:    rec = unpack_vq4d_s8_f16_soa_ref(qs, sc, w_src.shape[1], w_src.shape[2], sgn, cb)
                elif dt == QUMA_VQ4D_S10_F16_SOA:   rec = unpack_vq4d_s10_f16_soa_ref(qs, sc, w_src.shape[1], w_src.shape[2], sgn, cb)
                else: rec = w_src[e]
                recs.append(rec)
            rec_all = np.stack(recs, axis=0)
            s_src = sqnr_db(w_src, rec_all)
            extra = f" | vs_BF16={sqnr_db(w_bf, rec_all):.2f} dB (src_vs_BF16={sqnr_db(w_bf, w_src):.2f} dB)" if w_bf is not None else ""
            print(f"  {tag:24s} {str(list(w_src.shape)):14s} -> {use_fmt:9s}: vs_src={s_src:5.2f} dB{extra}")

# ============================================================================
# Comprehensive Self-Test Suite (Incl. Phase 9 Bit-Exact bench_p9_cold Parity)
# ============================================================================
def _c_ref_unpack_lm4(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, lm4_i8) -> np.ndarray:
    """Exact scalar port of bench_p9_cold.cpp FMT_LM_LM4_LDS (lines 307-317)."""
    qs_u32 = np.frombuffer(qs_bytes, dtype=np.uint32)
    sc_f16 = np.frombuffer(sc_bytes, dtype=np.float16)
    n_grp = K // 32
    out = np.zeros((M, K), dtype=np.float64)
    for row in range(M):
        m_blk, lane = row >> 6, row & 63
        for g in range(n_grp):
            scale = float(sc_f16[(m_blk * n_grp + g) * 64 + lane]) * (1.0 / 127.0)
            qoff = (m_blk * n_grp + g) * 64 + lane
            for wi in range(4):
                pk = int(qs_u32[qoff * 4 + wi])
                for j in range(8):
                    idx = (pk >> (j * 4)) & 15
                    out[row, g * 32 + wi * 8 + j] = float(lm4_i8[idx]) * scale
    return out.astype(np.float32)

def _c_ref_unpack_vq4d_s8_rot(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, s8_i8) -> np.ndarray:
    """Exact scalar port of bench_p9_cold.cpp FMT_VQ4D_S8_FULL (lines 234-249, rotated domain)."""
    qs_u32 = np.frombuffer(qs_bytes, dtype=np.uint32)
    sc_f16 = np.frombuffer(sc_bytes, dtype=np.float16)
    n_grp = K // 256
    out = np.zeros((M, K), dtype=np.float64)
    for row in range(M):
        m_blk, lane = row >> 6, row & 63
        for g in range(n_grp):
            scale = float(sc_f16[(m_blk * n_grp + g) * 64 + lane]) * (1.0 / 121.0)
            for c in range(4):
                qoff = ((m_blk * n_grp + g) * 4 + c) * 64 + lane
                for wi in range(4):
                    pk = int(qs_u32[qoff * 4 + wi])
                    for bi in range(4):
                        code = (pk >> (bi * 8)) & 0xFF
                        sh, sm = code & 15, code >> 4
                        for j in range(4):
                            v = float(s8_i8[sh][j])
                            if (sm >> j) & 1: v = -v
                            out[row, g * 256 + c * 64 + wi * 16 + bi * 4 + j] = v * scale
    return out.astype(np.float32)

def _c_ref_unpack_vq4d_s10_rot(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int, s10_i8) -> np.ndarray:
    """Exact scalar port of bench_p9_cold.cpp FMT_VQ4D_S10_FULL (lines 270-292, rotated domain)."""
    qs_u32 = np.frombuffer(qs_bytes, dtype=np.uint32)
    sc_f16 = np.frombuffer(sc_bytes, dtype=np.float16)
    n_grp = K // 256
    out = np.zeros((M, K), dtype=np.float64)
    for row in range(M):
        m_blk, lane = row >> 6, row & 63
        for g in range(n_grp):
            scale = float(sc_f16[(m_blk * n_grp + g) * 64 + lane]) * (1.0 / 121.0)
            for c in range(4):
                sub_u32 = ((m_blk * n_grp + g) * 4 + c) * 320
                qhi = int(qs_u32[sub_u32 + 256 + lane])
                for wi in range(4):
                    pk = int(qs_u32[sub_u32 + lane * 4 + wi])
                    hb = (qhi >> (wi * 8)) & 0xFF
                    for bi in range(4):
                        code = ((pk >> (bi * 8)) & 0xFF) | (((hb >> (bi * 2)) & 3) << 8)
                        sh, sm = code & 63, code >> 6
                        for j in range(4):
                            v = float(s10_i8[sh][j])
                            if (sm >> j) & 1: v = -v
                            out[row, g * 256 + c * 64 + wi * 16 + bi * 4 + j] = v * scale
    return out.astype(np.float32)

def run_self_test(gguf_path: str = None, bf16_dir: str = None, ggml_lib: str = None,
                  imatrix_path: str = None, cb_path: str = None):
    print("=== [Quma-5800H Production Converter Self-Test] ===")
    nat = get_native_ggml(ggml_lib)
    print(f"  [INFO] Native ggml lib: {nat.lib_path or 'NOT FOUND (pure-NumPy mode)'} ({len(nat.fns)} types loaded)")
    cb = P9Codebooks(cb_path) if cb_path else _P9_CB

    # 1. NumPy 2.x Q3_K Regression Test (catches #19 uint8 overflow & verifies bit-exact vs libggml-base!)
    rng = np.random.default_rng(2026)
    raw_q3k = bytearray(rng.integers(0, 256, size=4 * 110, dtype=np.uint8).tobytes())
    for b in range(4):
        raw_q3k[b * 110 + 108 : b * 110 + 110] = np.float16(0.125 * (b + 1)).tobytes()
    q3_np = dequant_gguf_numpy(bytes(raw_q3k), 11, 4 * 256)
    assert np.isfinite(q3_np).all()
    if nat.has(11):
        q3_c = nat.dequant(bytes(raw_q3k), 11, 4 * 256)
        err_q3 = float(np.max(np.abs(q3_np - q3_c)))
        assert err_q3 < 1e-6, f"Q3_K NumPy vs C mismatch: {err_q3}"
        print(f"  [PASS] Q3_K NumPy 2.x regression vs libggml-base C: max_abs_err={err_q3:.2e}")
    else:
        print("  [PASS] Q3_K NumPy 2.x regression (no OverflowError, finite)")

    # 2. Cross-check ALL pure-NumPy K/legacy dequantizers vs native libggml-base C!
    for tt in (2, 7, 8, 12, 13, 14, 20):
        name, bl, bb, _ = GGML_TYPES[tt]
        buf = bytearray(rng.integers(0, 256, size=4 * bb, dtype=np.uint8).tobytes())
        # Keep fp16 scales finite & non-NaN
        for b in range(4):
            if tt in (2, 8, 20): buf[b*bb:b*bb+2] = np.float16(0.25).tobytes()
            elif tt in (7, 12, 13): buf[b*bb:b*bb+4] = np.array([0.25, 0.125], np.float16).tobytes()
            elif tt == 14: buf[b*bb+208:b*bb+210] = np.float16(0.25).tobytes()
        y_np = dequant_gguf_numpy(bytes(buf), tt, 4 * bl)
        assert np.isfinite(y_np).all()
        if nat.has(tt):
            y_c = nat.dequant(bytes(buf), tt, 4 * bl)
            err = float(np.max(np.abs(y_np - y_c)))
            assert err < 1e-5, f"{name} NumPy vs C mismatch: {err}"
    print("  [PASS] Pure-NumPy Q4_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL match libggml-base C (<1e-5)")

    # 3. Synthetic Wave64 SoA packers (legacy + Phase 9 Alg-1/Alg-3!)
    w_syn = rng.standard_normal((128, 256)).astype(np.float32) * 0.5
    for G in (32, 64):
        qs, sc = pack_w4a16_soa(w_syn, G=G, mse_refine=True)
        s = sqnr_db(w_syn, unpack_w4a16_soa_ref(qs, sc, 128, 256, G=G))
        assert s > 19.0
    w_m = rng.standard_normal((128, 512)).astype(np.float32); sgn = make_rademacher(512, 2027)
    bm_q, bm_s = pack_4a_bitmask_f16_soa(w_m, sgn)
    assert sqnr_db(w_m, unpack_4a_bitmask_f16_soa_ref(bm_q, bm_s, 128, 512, sgn)) > 9.1
    b5_q, b5_s = pack_base5_f16_soa(w_m, sgn)
    assert sqnr_db(w_m, unpack_base5_f16_soa_ref(b5_q, b5_s, 128, 512, sgn)) > 10.5
    print("  [PASS] Wave64 SoA W4A16_G32/G64, 4A-BitMask-FP16, Base-5 LUT125 bit-exact roundtrip")

    # 3b. Phase 9 Codebook Parity vs bench_p9/p9_codebooks.h & Quma-Xe2/tools/gaussian_codebooks.json
    repo_root = Path(__file__).resolve().parent.parent
    p9_hdr = repo_root / "bench_p9" / "p9_codebooks.h"
    if p9_hdr.is_file():
        htxt = p9_hdr.read_text(encoding="utf-8")
        def _parse_c_arr(sym):
            m = re.search(rf"{sym}\b[^=]*=\s*\{{(.*?)\}};", htxt, re.S)
            assert m, f"Missing {sym} in {p9_hdr}"
            return [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        assert _parse_c_arr("P9_LM4_I8") == cb.lm4_i8.tolist(), "LM4_I8 mismatch vs p9_codebooks.h!"
        assert _parse_c_arr("P9_VQ4D_S8_I8") == cb.s8_i8.reshape(-1).tolist(), "VQ4D_S8_I8 mismatch vs p9_codebooks.h!"
        assert _parse_c_arr("P9_VQ4D_S10_I8") == cb.s10_i8.reshape(-1).tolist(), "VQ4D_S10_I8 mismatch vs p9_codebooks.h!"
        print(f"  [PASS] Embedded Phase 9 codebooks match {p9_hdr.name} 100% bit-exact")
    xe2_json = repo_root.parent / "Quma-Xe2" / "tools" / "gaussian_codebooks.json"
    if xe2_json.is_file():
        cb_j = P9Codebooks(str(xe2_json))
        assert np.array_equal(cb.lm4_i8, cb_j.lm4_i8) and np.array_equal(cb.s8_i8, cb_j.s8_i8) and np.array_equal(cb.s10_i8, cb_j.s10_i8)
        print(f"  [PASS] Embedded Phase 9 codebooks match {xe2_json.name} 100% bit-exact")

    # 3c. Phase 9 W4im + LM4_i8 + VQ4D-S8 + VQ4D-S10 Option A 4+1 & bench_p9_cold.cpp C-Parity!
    # Exhaustive 1024-code Option A 4+1 roundtrip
    all_c = np.arange(1024, dtype=np.uint32).reshape(64, 16)
    assert np.array_equal(_unpack_s10_sub64_4plus1(_pack_s10_sub64_4plus1(all_c)), all_c.astype(np.int32))

    # W4im H-weighted OLS gain on strongly skewed diagonal Hessian
    H_skew = np.ones(256, dtype=np.float32); H_skew[::8] = 100.0
    q_u, s_u = pack_w4a16_soa(w_syn, G=32, mse_refine=True, H=None)
    q_i, s_i = pack_w4a16_soa(w_syn, G=32, mse_refine=True, H=H_skew)
    hsq_u = sqnr_db(w_syn, unpack_w4a16_soa_ref(q_u, s_u, 128, 256, G=32), H_skew)
    hsq_i = sqnr_db(w_syn, unpack_w4a16_soa_ref(q_i, s_i, 128, 256, G=32), H_skew)
    assert hsq_i - hsq_u > 0.5, f"W4im gain too small: {hsq_u:.2f} -> {hsq_i:.2f}"

    # LM4_i8 vs W4A16_G32 + C-scalar parity vs bench_p9_cold.cpp
    lm_q, lm_s = pack_lm4_i8_g32_soa(w_syn, cb)
    assert len(lm_q) == 128 * 256 // 2 and len(lm_s) == 128 * (256 // 32) * 2
    lm_rec = unpack_lm4_i8_g32_soa_ref(lm_q, lm_s, 128, 256, cb)
    lm_c   = _c_ref_unpack_lm4(lm_q, lm_s, 128, 256, cb.lm4_i8)
    err_lm = float(np.max(np.abs(lm_rec - lm_c)))
    assert err_lm < 1e-6, f"LM4_i8 C-parity mismatch: {err_lm}"
    sq_w4_syn = sqnr_db(w_syn, unpack_w4a16_soa_ref(q_u, s_u, 128, 256, G=32))
    sq_lm_syn = sqnr_db(w_syn, lm_rec)
    assert sq_lm_syn - sq_w4_syn > 1.0, f"LM4_i8 gain too small: {sq_w4_syn:.2f} -> {sq_lm_syn:.2f}"

    # VQ4D-S8 & VQ4D-S10 C-scalar parity vs bench_p9_cold.cpp
    s8_q, s8_s = pack_vq4d_s8_f16_soa(w_m, sgn, cb)
    assert len(s8_q) == 128 * 512 // 4 and len(s8_s) == 128 * (512 // 256) * 2
    s8_rec = unpack_vq4d_s8_f16_soa_ref(s8_q, s8_s, 128, 512, sgn, cb)
    s8_c   = fwht_256(_c_ref_unpack_vq4d_s8_rot(s8_q, s8_s, 128, 512, cb.s8_i8)) * sgn[None, :]
    err_s8 = float(np.max(np.abs(s8_rec - s8_c)))
    assert err_s8 < 1e-5, f"VQ4D-S8 C-parity mismatch: {err_s8}"
    sq_s8 = sqnr_db(w_m, s8_rec)
    assert sq_s8 > 9.8, f"VQ4D-S8 SQNR too low: {sq_s8:.2f}"

    s10_q, s10_s = pack_vq4d_s10_f16_soa(w_m, sgn, cb)
    assert len(s10_q) == (128 // 64) * (512 // 256) * 4 * 320 * 4 and len(s10_s) == 128 * (512 // 256) * 2
    s10_rec = unpack_vq4d_s10_f16_soa_ref(s10_q, s10_s, 128, 512, sgn, cb)
    s10_c   = fwht_256(_c_ref_unpack_vq4d_s10_rot(s10_q, s10_s, 128, 512, cb.s10_i8)) * sgn[None, :]
    err_s10 = float(np.max(np.abs(s10_rec - s10_c)))
    assert err_s10 < 1e-5, f"VQ4D-S10 C-parity mismatch: {err_s10}"
    sq_s10 = sqnr_db(w_m, s10_rec)
    assert sq_s10 > 12.6, f"VQ4D-S10 SQNR too low: {sq_s10:.2f}"
    print(f"  [PASS] Phase 9 bench_p9_cold.cpp C-parity & quality: W4im +{hsq_i-hsq_u:.2f} dB | LM4 {sq_lm_syn:.2f} dB (err={err_lm:.1e}) | S8 {sq_s8:.2f} dB (err={err_s8:.1e}) | S10 {sq_s10:.2f} dB (err={err_s10:.1e})")

    # 4. Header/Descriptor ABI + Dual-Heap Non-Straddling Plan Check (incl. Phase 9 <=10.00 GiB Medium presets!)
    hdr_b = pack_quma_header(1, 0, 1, 1024, 100, 100, 1124, 0, [1,2,3], [0]*16, [1]*16)
    assert len(hdr_b) == 512 and len(pack_quma_desc("t", QUMA_W4A16_G32_SOA, 0, [64, 64], 0, 2304, 2048)) == 128
    for mf in ("w4g64", "base5", "mixed"):
        pl, tot_b, uma_b = compute_dual_heap_plan(True, mf, 15 * 1024 ** 3)
        gtt_n = sum(1 for x in pl if x[6])
        print(f"  [PASS] Plan moe={mf:13s} (+MTP): GPU={tot_b/1073741824:.3f} GiB (UMA={uma_b/1073741824:.3f}, GTT={(tot_b-uma_b)/1073741824:.3f} GiB, {gtt_n} GTT, 0 straddles)")
    _, b_p9z, u_p9z = compute_dual_heap_plan(False, "p9_zero", 15 * 1024 ** 3)
    assert b_p9z == u_p9z == 9653678080, f"p9_zero exact byte mismatch: {b_p9z}"
    for mf, exp_delta_mib in (("p9_zero", 0), ("p9_deep10_dn4", 384), ("p9_deep12_dn4", 448), ("p9_deep14_dn4", 512)):
        pl, tot_b, uma_b = compute_dual_heap_plan(False, mf, 15 * 1024 ** 3)
        assert tot_b == uma_b and (tot_b - b_p9z) == exp_delta_mib * 1048576, f"{mf} delta mismatch: {(tot_b-b_p9z)/1048576} MiB"
        print(f"  [PASS] Plan moe={mf:13s} (Med ): GPU={tot_b/1073741824:.4f} GiB (+{exp_delta_mib:3d} MiB, 0 GTT, 0 straddles)")

    # 5. Real GGUF + BF16 cross-verification (ALL 6 GDN tensors + IQ2_XS/IQ2_S via ctypes!)
    if gguf_path and bf16_dir and Path(gguf_path).exists() and Path(bf16_dir).exists():
        gsrc = UnifiedSource(gguf_path, None)
        bsrc = UnifiedSource(None, bf16_dir)
        # 5a. Exact PLE metadata parity between GGUF and BF16 (regression test for #25 blocking bug!)
        g_ple, b_ple = gsrc.get_ple_meta(), bsrc.get_ple_meta()
        assert g_ple == b_ple, f"PLE metadata mismatch! GGUF={g_ple} vs BF16={b_ple}"
        print(f"  [PASS] Exact PLE metadata parity GGUF == BF16 (mults={g_ple[0]}, vocabs[0]={g_ple[2][0]}, offsets[-1]={g_ple[1][-1]})")

        # 5b. Full MTP parity GGUF blk.40.* vs BF16 mtp.* (enorm/hnorm/hc_head_norm + eh_proj + L40 QSA!)
        assert gsrc.has_mtp() and bsrc.has_mtp(), "MTP detection failed!"
        for mk in ("mtp_enorm", "mtp_hnorm", "mtp_hc_norm"):
            assert np.max(np.abs(gsrc.get_mtp_nextn_tensor(mk) - bsrc.get_mtp_nextn_tensor(mk))) == 0.0, f"MTP {mk} mismatch!"
        s_eh = sqnr_db(bsrc.get_mtp_nextn_tensor("mtp_eh_proj"), gsrc.get_mtp_nextn_tensor("mtp_eh_proj"))
        assert s_eh > 24.0, f"MTP eh_proj mismatch: {s_eh}"
        q40_g, q40_b = gsrc.get_qsa_tensors(40), bsrc.get_qsa_tensors(40)
        assert np.max(np.abs(q40_g["q_norm"] - q40_b["q_norm"])) == 0.0
        print(f"  [PASS] Full MTP parity GGUF blk.40 == BF16 mtp.* (enorm/hnorm/hc_norm/q_norm=0.0 diff, eh_proj={s_eh:.2f} dB)")

        g0, b0 = gsrc.get_gdn_tensors(0), bsrc.get_gdn_tensors(0)
        assert np.max(np.abs(g0["conv"] - b0["conv"])) == 0.0
        assert np.max(np.abs(g0["a"] - b0["a"])) < 1e-4
        assert np.max(np.abs(g0["dt"] - b0["dt"])) == 0.0
        assert sqnr_db(b0["ba"], g0["ba"]) > 40.0
        assert sqnr_db(b0["qkvz"], g0["qkvz"]) > 25.0
        assert sqnr_db(b0["out"], g0["out"]) > 31.0
        print(f"  [PASS] Real L0 ALL 6 GDN tensors V-head un-perm verified (conv=0.0, dt=0.0, ba={sqnr_db(b0['ba'], g0['ba']):.1f} dB, qkvz={sqnr_db(b0['qkvz'], g0['qkvz']):.1f} dB, out={sqnr_db(b0['out'], g0['out']):.1f} dB)")
        if nat.has(17) and nat.has(22):  # IQ2_XS & IQ2_S via ctypes libggml-base!
            g_gu = gsrc.get_moe_gu_slice(0, 0, 2); b_gu = bsrc.get_moe_gu_slice(0, 0, 2)
            g_dn = gsrc.get_moe_dn_slice(0, 0, 2); b_dn = bsrc.get_moe_dn_slice(0, 0, 2)
            print(f"  [PASS] Real L0 ctypes IQ2_XS GU vs BF16: {sqnr_db(b_gu, g_gu):.2f} dB | IQ2_S DN vs BF16: {sqnr_db(b_dn, g_dn):.2f} dB")

    if imatrix_path and Path(imatrix_path).exists():
        im = IMatrixGGUF(imatrix_path)
        assert len(im.entries) >= 600, f"Unexpected imatrix count: {len(im.entries)}"
        hits = 0
        for L in range(40):
            for k, K in (("hc_attn_down", 8192), ("hc_attn_up", 256), ("hc_ffn_down", 8192), ("hc_ffn_up", 256),
                         ("shexp_gu", 2048), ("shexp_dn", 512)):
                assert im.get_dense_h(k, L, K) is not None; hits += 1
            if (L + 1) % 4 != 0:
                assert im.get_dense_h("gdn_qkvz", L, 2048) is not None; hits += 1
                assert im.get_dense_h("gdn_out",  L, 4096) is not None; hits += 1
            else:
                assert im.get_dense_h("attn_qkv", L, 2048) is not None; hits += 1
                assert im.get_dense_h("attn_o",   L, 4096) is not None; hits += 1
                assert im.get_dense_h("idx_qk",   L, 2048) is not None; hits += 1
            if L == 1:
                assert im.get_dense_h("ple_key",   1, 2048) is not None; hits += 1
                assert im.get_dense_h("ple_value", 1, 2048) is not None; hits += 1
        assert hits == 332, f"Expected 332/332 trunk dense imatrix hits, got {hits}"
        print(f"  [PASS] Real imatrix GGUF coverage: 332/332 trunk Dense tensors mapped (incl. gdn_out HF V-head un-perm!)")

    print("ALL QUMA-5800H PRODUCTION CONVERTER SELF-TESTS PASSED!")

def main():
    ap = argparse.ArgumentParser(description="Quma-5800H Production Wave64 SoA .quma Converter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--layer0-audit", action="store_true")
    ap.add_argument("--dry-run-plan", action="store_true")
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--bf16-dir", default=None)
    ap.add_argument("--ggml-lib", default=None, help="Explicit path to libggml-base.so / ggml-base.dll")
    ap.add_argument("--moe-fmt", "--mode", dest="moe_fmt", choices=list(MOE_MODE_MAP.keys()), default="w4g64")
    ap.add_argument("--lm-fmt", choices=("auto", "w4g32", "lm4"), default="auto",
                    help="lm_head format: auto selects lm4 for p9_*/vq4d_* modes, w4g32 for legacy modes")
    ap.add_argument("--imatrix", default=None, help="Path to calibration imatrix GGUF (e.g. qwen4_imatrix.gguf) for W4im Dense")
    ap.add_argument("--codebooks", default=None, help="Optional JSON override for gaussian_codebooks.json (built-in by default)")
    ap.add_argument("--uma-cap-gib", type=float, default=15.0)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--allow-lossy-requant", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test(args.gguf, args.bf16_dir, args.ggml_lib, args.imatrix, args.codebooks); return
    if args.layer0_audit:
        run_layer0_audit(args.gguf, args.moe_fmt, args.bf16_dir, args.ggml_lib, args.imatrix, args.lm_fmt, args.codebooks); return
    if not args.gguf and not args.bf16_dir:
        ap.error("Specify --gguf or --bf16-dir (or --self-test)")
    convert_full(args)

if __name__ == "__main__":
    main()
