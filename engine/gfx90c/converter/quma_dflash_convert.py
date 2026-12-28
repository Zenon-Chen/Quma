#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Quma-5800H — Zero-Bloat DFlash2 Wave64 SoA Converter (.safetensors / HF dir / GGUF -> .qdf)

Targets incoai/Qwen4-35B-A3B-DFlash2 on AMD Cezanne Radeon Vega 8 (gfx90c, Wave64):
  - --fmt f16:             Native FP16 (~511 MiB GPU, ~62.5 dB 5L SQNR, 0 weight/act quant!)
  - --fmt f16_attn_w8_mlp: Mixed F16 attn/fc + W8G32 MLP (~343 MiB GPU, ~40.0 dB 5L SQNR!)
  - --fmt w8g32 (default): W8A16_G32_SOA (~282 MiB GPU, ~28.5 dB 5L SQNR, v_perm_b32 + v_pk_add_f16)
  - --fmt f16_attn_w4_mlp: Mixed F16 attn/fc + W4G32 MLP (~253 MiB GPU, ~16.3 dB 5L SQNR!)
  - --fmt w4g32:           W4A16_G32_SOA (~159 MiB GPU, ~5.1 dB 5L SQNR, v_and_or_b32 + v_pk_fma_f16)
  - Fuses attn_q+k+v -> [2560, 2048] (zero-copy [512, 2048] K+V slice at row_off=2048 for inject!)
  - Fuses ffn_gate+up -> [12288, 2048] (1 launch per layer!)
  - Stores 11 tiny control projections (10x conv_proj [512,2048] + sel_hidden [256,2048] = 21 MiB)
    in exact F16 for 10w/SIMD k_quma_matvec_f16_sk1_nt{1..8} (0 extra quant launches!).
  - Stores selector_predecessor / selector_successor [248320, 256] in zero-VRAM CPU-mmap F16 (242.5 MiB).
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np

QUMA_DFLASH_MAGIC   = 0x003146444D555156  # "VQMDF1\0"
QUMA_DFLASH_VERSION = 1
QUMA_ALIGN          = 256

QUMA_F32           = 0
QUMA_F16           = 1
QUMA_W4A16_G32_SOA = 10
QUMA_W8A16_G32_SOA = 12
QUMA_DFLASH_MIXED  = 99

QUMA_FLAG_NONE   = 0
QUMA_FLAG_ON_CPU = 1 << 1
QUMA_FLAG_MERGED = 1 << 2


def align_up(v: int, a: int = QUMA_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref32 = ref.astype(np.float64)
    err = ref32 - approx.astype(np.float64)
    p_sig = float(np.sum(ref32 * ref32))
    p_err = float(np.sum(err * err))
    if p_err <= 1e-30:
        return 120.0
    return 10.0 * np.log10(p_sig / p_err)


# ============================================================================
# Wave64 SoA Packers & Exact Hardware-ISA Reference Unpackers
# ============================================================================
def pack_w8a16_g32_soa(w: np.ndarray):
    """
    Contract (#93/#94):
      u = uint8(clip(round(w / sc), -128, 127) + 128), sequential k = g*32 + 0..31.
      w_qs: [M/64, K/32, 2, 64, 16] uint8 == [M/64, K/32, 2, 64] uvec4 (M*K bytes)
      w_sc: [M/64, K/32, 64] float16 (M*(K/32)*2 bytes)
    """
    M, K = w.shape
    assert M % 64 == 0 and K % 32 == 0, f"Bad W8A16_G32 shape {(M, K)}"
    x = w.reshape(M, K // 32, 32).astype(np.float32)
    amax = np.max(np.abs(x), axis=2)
    sc16 = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    sf = sc16.astype(np.float32)[:, :, None]
    inv = np.where(sf > 0.0, 1.0 / np.where(sf > 0.0, sf, 1.0), 0.0)
    q = np.clip(np.rint(x * inv), -128, 127).astype(np.int32)
    u8 = (q + 128).astype(np.uint8)
    qs = np.ascontiguousarray(
        u8.reshape(M // 64, 64, K // 32, 2, 16).transpose(0, 2, 3, 1, 4)
    ).tobytes()
    sc = np.ascontiguousarray(
        sc16.reshape(M // 64, 64, K // 32).transpose(0, 2, 1)
    ).tobytes()
    return qs, sc


def unpack_w8a16_g32_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int) -> np.ndarray:
    """Bit-exact emulation of GCN5 v_perm_b32(0x64006400, pk, 0x05010500) + (-1152.0hf)."""
    u8 = np.frombuffer(qs_bytes, dtype=np.uint8).reshape(M // 64, K // 32, 2, 64, 16)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, K // 32, 64)
    # Emulate exact FP16 magic-bias: (0x6400 | u8).view(float16) - float16(1152.0)
    u16 = (np.uint16(0x6400) | u8.astype(np.uint16)).view(np.float16)
    q_f16 = (u16 - np.float16(1152.0)).astype(np.float32)
    # [M//64, 64, K//32, 2, 16] -> [M, K]
    vals = q_f16.transpose(0, 3, 1, 2, 4).reshape(M // 64, 64, K // 32, 32)
    return (vals * sc.transpose(0, 2, 1)[:, :, :, None]).reshape(M, K)


def pack_w4a16_g32_soa(w: np.ndarray, mse_refine: bool = True):
    """Exact same QUMA_W4A16_G32_SOA layout as converter/quma_convert.py."""
    M, K = w.shape
    assert M % 64 == 0 and K % 32 == 0, f"Bad W4A16_G32 shape {(M, K)}"
    x = w.reshape(M, K // 32, 32).astype(np.float32)
    amax = np.max(np.abs(x), axis=2, keepdims=True)
    cands = (0.88, 0.94, 0.98, 1.00) if mse_refine else (1.00,)
    best_err = np.full(amax.shape, 1e30, dtype=np.float32)
    best_q = np.zeros(x.shape, dtype=np.uint8)
    best_d16 = np.zeros(amax.shape[:2], dtype=np.float16)
    for c in cands:
        d16 = np.where(amax[:, :, 0] > 0, (amax[:, :, 0] * c) / 7.5, 0.0).astype(np.float16)
        df = d16.astype(np.float32)[:, :, None]
        inv = np.where(df > 0, 1.0 / np.where(df > 0, df, 1.0), 0.0)
        q = np.clip(np.floor(x * inv + 8.5), 0, 15).astype(np.uint8)
        err = np.sum((x - (q.astype(np.float32) - 8.0) * df) ** 2, axis=2, keepdims=True)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_q = np.where(m, q, best_q)
        best_d16 = np.where(m[:, :, 0], d16, best_d16)

    q8 = best_q.reshape(M // 64, 64, K // 32, 1, 4, 8).astype(np.uint32)
    w32 = (
        (q8[..., 0] <<  0) | (q8[..., 2] <<  4) | (q8[..., 4] <<  8) | (q8[..., 6] << 12) |
        (q8[..., 1] << 16) | (q8[..., 3] << 20) | (q8[..., 5] << 24) | (q8[..., 7] << 28)
    )
    qs = np.ascontiguousarray(w32.transpose(0, 2, 3, 1, 4)).tobytes()
    sc = np.ascontiguousarray(best_d16.reshape(M // 64, 64, K // 32).transpose(0, 2, 1)).tobytes()
    return qs, sc


def unpack_w4a16_g32_soa_ref(qs_bytes: bytes, sc_bytes: bytes, M: int, K: int) -> np.ndarray:
    qs = np.frombuffer(qs_bytes, dtype=np.uint32).reshape(M // 64, K // 32, 1, 64, 4)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(M // 64, K // 32, 64)
    def mp0(pk):
        return (((pk & 0x000F000F) | 0x64006400).astype(np.uint32).view(np.float16).reshape(*pk.shape, 2) - np.float16(1032.0)).astype(np.float32)
    def mp1(pk):
        return (((pk & 0x00F000F0) | 0x64006400).astype(np.uint32).view(np.float16).reshape(*pk.shape, 2) * np.float16(0.0625) - np.float16(72.0)).astype(np.float32)
    qs_hi = qs >> 8
    vals = np.concatenate([mp0(qs), mp1(qs), mp0(qs_hi), mp1(qs_hi)], axis=-1)
    vals = vals.transpose(0, 3, 1, 2, 4, 5).reshape(M // 64, 64, K // 32, 32)
    return (vals * sc.transpose(0, 2, 1)[:, :, :, None]).reshape(M, K)


# ============================================================================
# Source Readers: HuggingFace Safetensors (BF16/F16/F32) & GGUF (Q8_0/Q4_0/F32/F16/BF16)
# ============================================================================
class SafetensorsDflashReader:
    def __init__(self, st_path: Path, cfg_path: Path | None):
        self.path = st_path
        with open(st_path, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(hl).decode("utf-8"))
            self.data_base = 8 + hl
        self.cfg = {}
        if cfg_path and cfg_path.exists():
            self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    def _resolve_key(self, name: str) -> str:
        if name in self.hdr:
            return name
        if ("model." + name) in self.hdr:
            return "model." + name
        if name.startswith("model.") and name[6:] in self.hdr:
            return name[6:]
        raise KeyError(f"Missing safetensors key: {name}")

    def read_f32(self, name: str) -> np.ndarray:
        info = self.hdr[self._resolve_key(name)]
        o0, o1 = info["data_offsets"]
        shape = tuple(info["shape"])
        dt = info["dtype"]
        with open(self.path, "rb") as f:
            f.seek(self.data_base + o0)
            raw = f.read(o1 - o0)
        if dt == "BF16":
            u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u32.view(np.float32).reshape(shape)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dt} for {name}")

    def meta(self) -> dict:
        c = self.cfg
        dc = c.get("dflash_config", {})
        # CRITICAL (verified vs llama.cpp/conversion/qwen.py:1013 & Qzen4.cpp):
        # HF config.json target_layer_ids = [19,23,27,31,35] (output of layer i = attn_input of layer i+1!).
        # .qdf always stores attn_input tap layer indices: [20, 24, 28, 32, 36]!
        raw_tl = dc.get("target_layer_ids") or c.get("target_layer_ids")
        tl = [int(x) + 1 for x in raw_tl] if raw_tl else [20, 24, 28, 32, 36]
        rp = c.get("rope_parameters") or {}
        is_causal = c.get("is_causal", dc.get("causal", c.get("causal", True)))
        return {
            "n_layers":         int(c.get("num_hidden_layers", 5)),
            "d_model":          int(c.get("hidden_size", 2048)),
            "ffn_dim":          int(c.get("intermediate_size", 6144)),
            "n_q_heads":        int(c.get("num_attention_heads", 16)),
            "n_kv_heads":       int(c.get("num_key_value_heads", 2)),
            "head_dim":         int(c.get("head_dim", 128)),
            "rope_dims":        int(c.get("head_dim", 128)),
            "vocab_size":       int(self.hdr[self._resolve_key("candidate_selector.predecessor_codebook")]["shape"][0]),
            "block_size":       int(dc.get("block_size", c.get("block_size", 8))),
            "conv_kernel_size": int(dc.get("conv_kernel_size", c.get("conv_kernel_size", 2))),
            "conv_group_size":  int(dc.get("conv_group_size", c.get("conv_group_size", 16))),
            "selector_rank":    int(self.hdr[self._resolve_key("candidate_selector.predecessor_codebook")]["shape"][1]),
            "selector_top_k":   int(dc.get("selector_top_k", c.get("selector_top_k", 16))),
            "sliding_window":   int(c.get("sliding_window", 2048) or 2048),
            "causal":           1 if is_causal else 0,
            "mask_token_id":    int(dc.get("mask_token_id", c.get("mask_token_id", 248077))),
            "target_layers":    tl,
            "rms_eps":          float(c.get("rms_norm_eps", 1e-6)),
            "rope_theta":       float(rp.get("rope_theta", c.get("rope_theta", 1e7))),
            "logit_scale":      float(dc.get("output_multiplier", c.get("logit_scale", 1.0)) or 1.0),
            "rope_neox":        bool(dc.get("rope_is_neox_style", c.get("rope_is_neox_style", True))),
        }


class GgufDflashReader:
    def __init__(self, gguf_path: Path):
        self.path = gguf_path
        self.kv = {}
        self.tensors = {}
        with open(gguf_path, "rb") as f:
            assert f.read(4) == b"GGUF", f"Not a GGUF file: {gguf_path}"
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            fmts = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
            def rstr(): return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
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
                keep = ("dflash" in k or "mask" in k or "rope" in k or "head" in k or "block" in k)
                v = rval(vt, keep=keep)
                if v is not None: self.kv[k] = v
            for _ in range(nt):
                nm = rstr(); nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd)); tt, off = struct.unpack("<IQ", f.read(12))
                self.tensors[nm] = (dims, tt, off)
            self.data_start = (f.tell() + 31) & ~31

    def read_f32(self, name: str) -> np.ndarray:
        dims, tt, off = self.tensors[name]
        ne = int(np.prod(dims))
        shape = tuple(dims[::-1])
        with open(self.path, "rb") as f:
            f.seek(self.data_start + off)
            if tt == 0:  # F32
                return np.frombuffer(f.read(ne * 4), dtype=np.float32).copy().reshape(shape)
            if tt == 1:  # F16
                return np.frombuffer(f.read(ne * 2), dtype=np.float16).astype(np.float32).reshape(shape)
            if tt == 30:  # BF16
                u32 = np.frombuffer(f.read(ne * 2), dtype=np.uint16).astype(np.uint32) << 16
                return u32.view(np.float32).reshape(shape)
            if tt == 8:  # Q8_0
                nb = ne // 32
                a = np.frombuffer(f.read(nb * 34), dtype=np.uint8).reshape(nb, 34)
                d = a[:, :2].copy().view(np.float16).astype(np.float32)
                return (a[:, 2:].view(np.int8).astype(np.float32) * d).reshape(shape)
            if tt == 2:  # Q4_0
                nb = ne // 32
                a = np.frombuffer(f.read(nb * 18), dtype=np.uint8).reshape(nb, 18)
                d = a[:, :2].copy().view(np.float16).astype(np.float32)
                qs = a[:, 2:]
                lo = (qs & 0x0F).astype(np.int32) - 8
                hi = (qs >> 4).astype(np.int32) - 8
                return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d).reshape(shape)
        raise ValueError(f"Unsupported GGUF tensor type {tt} for {name}")

    def meta(self) -> dict:
        kv = self.kv
        sd = self.tensors["selector_predecessor.weight"][0]
        tl = kv.get("dflash.target_layers", [20, 24, 28, 32, 36])
        return {
            "n_layers":         int(kv.get("dflash.block_count", 5)),
            "d_model":          int(kv.get("dflash.embedding_length", 2048)),
            "ffn_dim":          int(kv.get("dflash.feed_forward_length", 6144)),
            "n_q_heads":        int(kv.get("dflash.attention.head_count", 16)),
            "n_kv_heads":       int(kv.get("dflash.attention.head_count_kv", 2)),
            "head_dim":         int(kv.get("dflash.attention.key_length", 128)),
            "rope_dims":        int(kv.get("dflash.rope.dimension_count", 128)),
            "vocab_size":       int(sd[1]),
            "block_size":       int(kv.get("dflash.block_size", 8)),
            "conv_kernel_size": int(kv.get("dflash.conv_kernel_size", 2)),
            "conv_group_size":  int(kv.get("dflash.conv_group_size", 16)),
            "selector_rank":    int(sd[0]),
            "selector_top_k":   int(kv.get("dflash.selector_top_k", 16)),
            "sliding_window":   int(kv.get("dflash.attention.sliding_window", 2048)),
            "causal":           1 if kv.get("dflash.attention.causal", True) else 0,
            "mask_token_id":    int(kv.get("tokenizer.ggml.mask_token_id", 248077)),
            "target_layers":    [int(x) for x in tl],
            "rms_eps":          float(kv.get("dflash.attention.layer_norm_rms_epsilon", 1e-6)),
            "rope_theta":       float(kv.get("dflash.rope.freq_base", 1e7)),
            "logit_scale":      float(kv.get("dflash.logit_scale", 1.0)),
        }


def pack_tensor_desc(name: str, dtype: int, flags: int, dims: tuple, offset: int, nbytes: int,
                     scales_off: int = 0, layer_idx: int = 0xFFFFFFFF, stride_bytes: int = 0) -> bytes:
    nb = name.encode("ascii")[:63]
    nb = nb + b"\x00" * (64 - len(nb))
    d4 = list(dims) + [1] * (4 - len(dims))
    rec = struct.pack(
        "<64sIII4IQQQIII",
        nb, dtype, flags, len(dims),
        d4[0], d4[1], d4[2], d4[3],
        offset, nbytes, scales_off, layer_idx, stride_bytes, 0,
    )
    assert len(rec) == 128, f"QumaTensorDesc size mismatch: {len(rec)}"
    return rec


def convert(src_path: Path, out_path: Path, fmt: str, verify_sqnr: bool = True):
    t0 = time.perf_counter()
    is_st = False
    if src_path.is_dir():
        st_file = src_path / "model.safetensors"
        cfg_file = src_path / "config.json"
        if not st_file.exists():
            raise FileNotFoundError(f"Missing {st_file}")
        reader = SafetensorsDflashReader(st_file, cfg_file)
        is_st = True
    elif src_path.suffix == ".safetensors":
        cfg_file = src_path.parent / "config.json"
        reader = SafetensorsDflashReader(src_path, cfg_file if cfg_file.exists() else None)
        is_st = True
    else:
        reader = GgufDflashReader(src_path)
        is_st = False

    meta = reader.meta()
    assert meta["n_layers"] == 5 and meta["d_model"] == 2048 and meta["ffn_dim"] == 6144, f"Unexpected arch: {meta}"
    assert meta["n_q_heads"] == 16 and meta["n_kv_heads"] == 2 and meta["head_dim"] == 128, f"Unexpected heads: {meta}"
    assert len(meta["target_layers"]) == 5, f"Expected 5 target layers: {meta['target_layers']}"

    fmt_map = {
        "f16":             (QUMA_F16,           "f16",   "f16"),
        "f16_attn_w8_mlp": (QUMA_DFLASH_MIXED,  "f16",   "w8g32"),
        "w8g32":           (QUMA_W8A16_G32_SOA, "w8g32", "w8g32"),
        "f16_attn_w4_mlp": (QUMA_DFLASH_MIXED,  "f16",   "w4g32"),
        "w4g32":           (QUMA_W4A16_G32_SOA, "w4g32", "w4g32"),
    }
    w_dtype, attn_mode, mlp_mode = fmt_map[fmt]

    gpu_chunks = []
    cpu_chunks = []
    descs = []
    gpu_off = 0
    cpu_off = 0

    def add_gpu_raw(name: str, dtype: int, dims: tuple, payload: bytes,
                    scales_off: int = 0, flags: int = QUMA_FLAG_NONE, layer: int = 0xFFFFFFFF):
        nonlocal gpu_off
        off = gpu_off
        gpu_chunks.append(payload)
        pad = align_up(len(payload)) - len(payload)
        if pad:
            gpu_chunks.append(b"\x00" * pad)
        gpu_off += len(payload) + pad
        descs.append(pack_tensor_desc(name, dtype, flags, dims, off, len(payload), scales_off, layer))

    def add_gpu_f32(name: str, arr: np.ndarray, layer: int = 0xFFFFFFFF):
        a = np.ascontiguousarray(arr.astype(np.float32))
        add_gpu_raw(name, QUMA_F32, a.shape, a.tobytes(), 0, QUMA_FLAG_NONE, layer)

    def add_gpu_f16(name: str, arr: np.ndarray, layer: int = 0xFFFFFFFF):
        a = np.ascontiguousarray(arr.astype(np.float16))
        add_gpu_raw(name, QUMA_F16, a.shape, a.tobytes(), 0, QUMA_FLAG_NONE, layer)

    def add_gpu_wmat(name: str, arr: np.ndarray, mat_mode: str, layer: int = 0xFFFFFFFF,
                     merged: bool = False, audit: bool = False):
        flags = QUMA_FLAG_MERGED if merged else QUMA_FLAG_NONE
        if mat_mode == "f16":
            a16 = np.ascontiguousarray(arr.astype(np.float16))
            if audit and verify_sqnr:
                print(f"  [SQNR] {name:24s} {str(arr.shape):16s} f16  : {sqnr_db(arr, a16.astype(np.float32)):.2f} dB")
            add_gpu_raw(name, QUMA_F16, a16.shape, a16.tobytes(), 0, flags, layer)
            return
        if mat_mode == "w8g32":
            qs, sc = pack_w8a16_g32_soa(arr)
            if audit and verify_sqnr:
                rec = unpack_w8a16_g32_soa_ref(qs, sc, arr.shape[0], arr.shape[1])
                print(f"  [SQNR] {name:24s} {str(arr.shape):16s} w8g32: {sqnr_db(arr, rec):.2f} dB")
            add_gpu_raw(name, QUMA_W8A16_G32_SOA, arr.shape, qs + sc, len(qs), flags, layer)
            return
        qs, sc = pack_w4a16_g32_soa(arr)
        if audit and verify_sqnr:
            rec = unpack_w4a16_g32_soa_ref(qs, sc, arr.shape[0], arr.shape[1])
            print(f"  [SQNR] {name:24s} {str(arr.shape):16s} w4g32: {sqnr_db(arr, rec):.2f} dB")
        add_gpu_raw(name, QUMA_W4A16_G32_SOA, arr.shape, qs + sc, len(qs), flags, layer)

    def add_cpu_f16(name: str, arr: np.ndarray):
        nonlocal cpu_off
        a = np.ascontiguousarray(arr.astype(np.float16))
        payload = a.tobytes()
        off = cpu_off
        cpu_chunks.append(payload)
        pad = align_up(len(payload)) - len(payload)
        if pad:
            cpu_chunks.append(b"\x00" * pad)
        cpu_off += len(payload) + pad
        descs.append(pack_tensor_desc(name, QUMA_F16, QUMA_FLAG_ON_CPU, a.shape, off, len(payload)))

    print(f"[Quma-DFlash2] Converting {src_path} -> {out_path} (fmt={fmt}, layers={meta['n_layers']}, "
          f"target_layers={meta['target_layers']}, mask_id={meta['mask_token_id']}, causal={meta['causal']})")

    # Global tensors
    if is_st:
        add_gpu_f32("enc.output_norm", reader.read_f32("hidden_norm.weight"))
        add_gpu_wmat("fc", reader.read_f32("fc.weight"), attn_mode, audit=True)
        add_gpu_f32("output_norm", reader.read_f32("norm.weight"))
        add_gpu_f16("sel_hidden", reader.read_f32("candidate_selector.hidden_projection.weight"))
    else:
        add_gpu_f32("enc.output_norm", reader.read_f32("enc.output_norm.weight"))
        add_gpu_wmat("fc", reader.read_f32("fc.weight"), attn_mode, audit=True)
        add_gpu_f32("output_norm", reader.read_f32("output_norm.weight"))
        add_gpu_f16("sel_hidden", reader.read_f32("selector_hidden.weight"))

    # 5 Transformer + Dynamic-Conv Layers
    for L in range(meta["n_layers"]):
        dp = f"L{L}."
        if is_st:
            sp = f"layers.{L}."
            add_gpu_f32(dp + "attn_norm",      reader.read_f32(sp + "input_layernorm.weight"), L)
            add_gpu_f32(dp + "attn_conv_base", reader.read_f32(sp + "attention_conv.base_kernel"), L)
            add_gpu_f16(dp + "attn_conv_proj", reader.read_f32(sp + "attention_conv.kernel_projection.weight"), L)
            add_gpu_f32(dp + "attn_q_norm",    reader.read_f32(sp + "self_attn.q_norm.weight"), L)
            add_gpu_f32(dp + "attn_k_norm",    reader.read_f32(sp + "self_attn.k_norm.weight"), L)
            q_w = reader.read_f32(sp + "self_attn.q_proj.weight")
            k_w = reader.read_f32(sp + "self_attn.k_proj.weight")
            v_w = reader.read_f32(sp + "self_attn.v_proj.weight")
            if not meta.get("rope_neox", True):
                hd = meta["head_dim"]
                q_w = q_w.reshape(-1, hd // 2, 2, q_w.shape[1]).transpose(0, 2, 1, 3).reshape(q_w.shape)
                k_w = k_w.reshape(-1, hd // 2, 2, k_w.shape[1]).transpose(0, 2, 1, 3).reshape(k_w.shape)
            qkv = np.concatenate([q_w, k_w, v_w], axis=0)
            add_gpu_wmat(dp + "attn_qkv", qkv, attn_mode, L, merged=True, audit=(L == 0))
            add_gpu_wmat(dp + "attn_o", reader.read_f32(sp + "self_attn.o_proj.weight"), attn_mode, L, audit=(L == 0))
            add_gpu_f32(dp + "ffn_norm",      reader.read_f32(sp + "post_attention_layernorm.weight"), L)
            add_gpu_f32(dp + "ffn_conv_base", reader.read_f32(sp + "mlp_conv.base_kernel"), L)
            add_gpu_f16(dp + "ffn_conv_proj", reader.read_f32(sp + "mlp_conv.kernel_projection.weight"), L)
            gu = np.concatenate([
                reader.read_f32(sp + "mlp.gate_proj.weight"),
                reader.read_f32(sp + "mlp.up_proj.weight"),
            ], axis=0)
            add_gpu_wmat(dp + "ffn_gu", gu, mlp_mode, L, merged=True, audit=(L == 0))
            add_gpu_wmat(dp + "ffn_down", reader.read_f32(sp + "mlp.down_proj.weight"), mlp_mode, L, audit=(L == 0))
        else:
            gp = f"blk.{L}."
            add_gpu_f32(dp + "attn_norm",      reader.read_f32(gp + "attn_norm.weight"), L)
            add_gpu_f32(dp + "attn_conv_base", reader.read_f32(gp + "attn_conv_base"), L)
            add_gpu_f16(dp + "attn_conv_proj", reader.read_f32(gp + "attn_conv_proj.weight"), L)
            add_gpu_f32(dp + "attn_q_norm",    reader.read_f32(gp + "attn_q_norm.weight"), L)
            add_gpu_f32(dp + "attn_k_norm",    reader.read_f32(gp + "attn_k_norm.weight"), L)
            qkv = np.concatenate([
                reader.read_f32(gp + "attn_q.weight"),
                reader.read_f32(gp + "attn_k.weight"),
                reader.read_f32(gp + "attn_v.weight"),
            ], axis=0)
            add_gpu_wmat(dp + "attn_qkv", qkv, attn_mode, L, merged=True, audit=(L == 0))
            add_gpu_wmat(dp + "attn_o", reader.read_f32(gp + "attn_output.weight"), attn_mode, L, audit=(L == 0))
            add_gpu_f32(dp + "ffn_norm",      reader.read_f32(gp + "ffn_norm.weight"), L)
            add_gpu_f32(dp + "ffn_conv_base", reader.read_f32(gp + "ffn_conv_base"), L)
            add_gpu_f16(dp + "ffn_conv_proj", reader.read_f32(gp + "ffn_conv_proj.weight"), L)
            gu = np.concatenate([
                reader.read_f32(gp + "ffn_gate.weight"),
                reader.read_f32(gp + "ffn_up.weight"),
            ], axis=0)
            add_gpu_wmat(dp + "ffn_gu", gu, mlp_mode, L, merged=True, audit=(L == 0))
            add_gpu_wmat(dp + "ffn_down", reader.read_f32(gp + "ffn_down.weight"), mlp_mode, L, audit=(L == 0))

    # Zero-VRAM CPU mmap selector codebooks (F16)
    if is_st:
        add_cpu_f16("sel_prev", reader.read_f32("candidate_selector.predecessor_codebook"))
        add_cpu_f16("sel_next", reader.read_f32("candidate_selector.successor_codebook"))
    else:
        add_cpu_f16("sel_prev", reader.read_f32("selector_predecessor.weight"))
        add_cpu_f16("sel_next", reader.read_f32("selector_successor.weight"))

    dir_off = 512
    gpu_arena_off = align_up(dir_off + len(descs) * 128)
    cpu_arena_off = align_up(gpu_arena_off + gpu_off)

    tl8 = list(meta["target_layers"][:8]) + [-1] * (8 - min(8, len(meta["target_layers"])))
    hdr_body = struct.pack(
        "<Q19IiI8ifffI5Q",
        QUMA_DFLASH_MAGIC, QUMA_DFLASH_VERSION, len(descs),
        w_dtype, QUMA_F16,
        meta["n_layers"], meta["d_model"], meta["ffn_dim"],
        meta["n_q_heads"], meta["n_kv_heads"], meta["head_dim"], meta["rope_dims"],
        meta["vocab_size"], meta["block_size"], meta["conv_kernel_size"], meta["conv_group_size"],
        meta["selector_rank"], meta["selector_top_k"], meta["sliding_window"], meta["causal"],
        meta["mask_token_id"], len(meta["target_layers"]),
        tl8[0], tl8[1], tl8[2], tl8[3], tl8[4], tl8[5], tl8[6], tl8[7],
        meta["rms_eps"], meta["rope_theta"], meta["logit_scale"], 0,
        dir_off, gpu_arena_off, gpu_off, cpu_arena_off, cpu_off,
    )
    assert len(hdr_body) <= 512, f"Header body overflow: {len(hdr_body)}"
    hdr_bytes = hdr_body + b"\x00" * (512 - len(hdr_body))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr_bytes)
        for d in descs:
            f.write(d)
        pad1 = gpu_arena_off - f.tell()
        if pad1:
            f.write(b"\x00" * pad1)
        for ch in gpu_chunks:
            f.write(ch)
        pad2 = cpu_arena_off - f.tell()
        if pad2:
            f.write(b"\x00" * pad2)
        for ch in cpu_chunks:
            f.write(ch)

    dt = time.perf_counter() - t0
    print(f"[DONE] Wrote {out_path} ({out_path.stat().st_size / 1048576.0:.1f} MiB total: "
          f"GPU={gpu_off / 1048576.0:.1f} MiB, CPU_mmap={cpu_off / 1048576.0:.1f} MiB, "
          f"{len(descs)} tensors) in {dt:.2f}s")


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B-DFlash2 to Wave64 SoA .qdf")
    ap.add_argument("src", type=Path, help="HF/ModelScope dir, model.safetensors, or dflash GGUF")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output .qdf path")
    ap.add_argument("--fmt", choices=["w8g32", "w4g32", "f16", "f16_attn_w8_mlp", "f16_attn_w4_mlp"],
                    default="w8g32", help="Weight packing format")
    ap.add_argument("--no-verify", action="store_true", help="Skip Layer-0 SQNR self-check")
    args = ap.parse_args()
    convert(args.src, args.out, args.fmt, verify_sqnr=not args.no_verify)


if __name__ == "__main__":
    main()
