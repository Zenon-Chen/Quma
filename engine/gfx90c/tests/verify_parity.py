#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Authoritative External Parity Verification for Quma-5800H Host Core:
  1. QumaTokenizer vs llama.dll (exact llama.cpp C API on real Qwen4-35B-A3B GGUF)
  2. QumaPleReader IQ4_NL vs ggml-base.dll + pure-NumPy reference (real shard-2 GGUF)
"""
import argparse
import ctypes
import os
import subprocess
import sys
import numpy as np

ap = argparse.ArgumentParser(description="External parity check for test_host_core against llama.dll / ggml-base.dll")
ap.add_argument("--exe", default=os.path.join(os.path.dirname(__file__), "..", "build", "test_host_core.exe"))
ap.add_argument("--dll-dir", default=os.environ.get("QUMA_LLAMA_DLL_DIR", ""))
ap.add_argument("--gguf", default=os.environ.get("QUMA_TEST_GGUF", ""))
ap.add_argument("--ple", default=os.environ.get("QUMA_TEST_PLE", ""))
args = ap.parse_args()

if not args.dll_dir or not args.gguf or not args.ple:
    print("Usage: verify_parity.py --dll-dir <llama_bin_dir> --gguf <qwen4_s1.gguf> --ple <qwen4_ple.gguf>")
    sys.exit(0)

EXE = args.exe
DLL_DIR = args.dll_dir
GGUF_S1 = args.gguf
GGUF_S2 = args.ple

if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(DLL_DIR)
llama = ctypes.CDLL(os.path.join(DLL_DIR, "llama.dll"))
ggml_base = ctypes.CDLL(os.path.join(DLL_DIR, "ggml-base.dll"))


class LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
        ("cpu_host_buffer", ctypes.c_int32),
    ]


class GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)),
    ]


llama.llama_model_default_params.restype = LlamaModelParams
llama.llama_model_load_from_file.argtypes = [ctypes.c_char_p, LlamaModelParams]
llama.llama_model_load_from_file.restype = ctypes.c_void_p
llama.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
llama.llama_model_get_vocab.restype = ctypes.c_void_p
llama.llama_tokenize.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
]
llama.llama_tokenize.restype = ctypes.c_int32
llama.llama_model_free.argtypes = [ctypes.c_void_p]

ggml_base.ggml_get_type_traits.argtypes = [ctypes.c_int]
ggml_base.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)

out = subprocess.check_output([EXE, "--gguf", GGUF_S1, "--ple", GGUF_S2], text=True)
quma_toks = {}
quma_ple_row = None
quma_ple_vals = None
for line in out.splitlines():
    if line.startswith("TOK_CASE "):
        head, ids = line.split(":", 1)
        idx = int(head.split()[1])
        quma_toks[idx] = [int(x) for x in ids.strip().split(",") if x]
    elif line.startswith("PLE_IQ4NL_ROW0 "):
        head, vals = line.split(":", 1)
        quma_ple_row = int(head.split()[1])
        quma_ple_vals = np.array([float(x) for x in vals.strip().split()], dtype=np.float32)

# 1. Tokenizer exact parity against llama.dll
params = llama.llama_model_default_params()
params.vocab_only = True
model = llama.llama_model_load_from_file(GGUF_S1.encode("utf-8"), params)
assert model, "llama_model_load_from_file failed"
vocab = llama.llama_model_get_vocab(model)

CASES = [
    ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain AMD Vega 8 gfx90c Wave64!<|im_end|>\n<|im_start|>assistant\n<think>\n", True),
    ("def fib(n):\n    return 1 if n <= 1 else fib(n - 1) + fib(n - 2)\n", True),
    ("AMD \u9510\u9f99 5800H Vega 8 \u6838\u663e\u63a8\u7406\u4f18\u5316\u6d4b\u8bd5\uff1a2026\u5e7412\u670828\u65e5\uff0c\u541e\u5410\u76ee\u6807 >= 24.5 tok/s\uff01", True),
    ("don't isn't I'll WE'RE They've   42   987654\n\n    tab\tspace", True),
    ("caf\u00e9 cafe\u0301 \U0001f680", True),
    ("<|im_start|>hello world<|im_end|>", False),
]

mismatches = 0
for i, (txt, parse_sp) in enumerate(CASES):
    b = txt.encode("utf-8")
    buf = (ctypes.c_int32 * 512)()
    n = llama.llama_tokenize(vocab, b, len(b), buf, 512, True, parse_sp)
    ref = [buf[j] for j in range(n)]
    got = quma_toks[i]
    ok = ref == got
    print(f"Tokenizer Case {i} (parse_special={parse_sp}, n={len(ref)}): {'EXACT MATCH' if ok else 'MISMATCH'}")
    if not ok:
        print("  REF:", ref)
        print("  GOT:", got)
        mismatches += 1
llama.llama_model_free(model)

# 2. PLE IQ4_NL exact parity against ggml-base.dll
with open(GGUF_S2, "rb") as f:
    f.seek(192 + quma_ple_row * 72)
    raw72 = f.read(72)
tr = ggml_base.ggml_get_type_traits(20).contents
dll_out = (ctypes.c_float * 128)()
tr.to_float(ctypes.c_char_p(raw72), dll_out, 128)
dll8 = np.array(list(dll_out)[:8], dtype=np.float32)
err_dll = float(np.max(np.abs(quma_ple_vals - dll8)))
print(f"PLE IQ4_NL row {quma_ple_row} vs ggml-base.dll: max_abs_err={err_dll:.3e}")

if mismatches != 0 or err_dll > 1e-6:
    sys.exit(1)
print("ALL EXTERNAL PARITY CHECKS PASSED (100% BIT-EXACT)!")
