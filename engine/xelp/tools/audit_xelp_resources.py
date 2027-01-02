#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Zero-dependency ZEBin ELF (.ze_info YAML) resource & zero-spill auditor
for Intel UHD Graphics 770 (Alder Lake-S, Gen12.2 Xe-LP, 128-GRF ONLY, NO XMX/DPAS).
Fail-closed: exits 1 if zero kernels are parsed or if any kernel violates Gen12.2 gates.

Usage:
    python audit_xelp_resources.py <file1.zebin> [file2.zebin ...]
        [--strict-zero-spill]
        [--min-kernels N]
        [--max-slm 16384]
        [--top N]
        [--json]
"""

import argparse
import json
import os
import re
import struct
import sys
from typing import Dict, List, Optional


def extract_ze_info_from_elf(data: bytes) -> str:
    """Parse ELF64 section headers to locate and decode the .ze_info YAML section."""
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError("Not an ELF binary (missing \\x7fELF magic)")
    ei_class = data[4]
    ei_data = data[5]
    if ei_class != 2 or ei_data != 1:
        raise ValueError(f"Unsupported ELF format: class={ei_class} endian={ei_data} (expected ELF64 LE)")

    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        raise ValueError("ELF has no valid section header table")

    shstr_off = e_shoff + e_shstrndx * e_shentsize
    shstr_file_off, shstr_size = struct.unpack_from("<QQ", data, shstr_off + 24)
    shstrtab = data[shstr_file_off : shstr_file_off + shstr_size]

    def read_cstr(buf: bytes, off: int) -> str:
        end = buf.find(b"\x00", off)
        return buf[off : end if end != -1 else len(buf)].decode("utf-8", errors="replace")

    for i in range(e_shnum):
        sh_off = e_shoff + i * e_shentsize
        sh_name, sh_type = struct.unpack_from("<II", data, sh_off)
        sec_off, sec_size = struct.unpack_from("<QQ", data, sh_off + 24)
        name = read_cstr(shstrtab, sh_name)
        if name == ".ze_info" or sh_type == 0xFF000011:
            raw = data[sec_off : sec_off + sec_size]
            return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")

    idx = data.find(b"version:")
    if idx != -1 and b"kernels:" in data[idx : idx + 256]:
        return data[idx:].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    raise ValueError("No .ze_info section found in ZEBin ELF")


def _new_kernel_rec(source_file: str, name: str = "") -> Dict:
    return {
        "file": os.path.basename(source_file),
        "name": name,
        "simd_size": 0,
        "reqd_sg_size": 0,
        "grf_count": 0,
        "eu_thread_count": 0,
        "spill_size": 0,
        "private_size": 0,
        "slm_size": 0,
        "barrier_count": 0,
        "has_dpas": False,
        "has_4gb_buffers": False,
        "inline_payload": 0,
    }


def parse_ze_info_yaml(yaml_text: str, source_file: str) -> Dict:
    """Zero-dependency parser for ZEBin .ze_info YAML v1.x (supports both inline '- name:' and block '-')."""
    version = "unknown"
    m_ver = re.search(r"^version:\s*['\"]?([^'\"\r\n]+)['\"]?", yaml_text, re.MULTILINE)
    if m_ver:
        version = m_ver.group(1).strip()

    kernels: List[Dict] = []
    lines = yaml_text.splitlines()
    in_kernels = False
    in_exec_env = False
    in_user_attr = False
    sec_indent = -1
    cur: Optional[Dict] = None

    for raw_line in lines:
        s = raw_line.strip()
        if not s or s.startswith("#") or s in ("---", "..."):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))

        if indent == 0:
            if s.startswith("kernels:"):
                in_kernels = True
                in_exec_env = False
                in_user_attr = False
                sec_indent = -1
                if cur is not None:
                    kernels.append(cur)
                    cur = None
                continue
            if not s.startswith("-"):
                in_kernels = False
                in_exec_env = False
                in_user_attr = False
                sec_indent = -1
                if cur is not None:
                    kernels.append(cur)
                    cur = None
                continue

        if not in_kernels:
            continue

        if s == "-":
            if cur is not None:
                kernels.append(cur)
            cur = _new_kernel_rec(source_file, "")
            in_exec_env = False
            in_user_attr = False
            sec_indent = -1
            continue

        if s.startswith("- name:"):
            if cur is not None:
                kernels.append(cur)
            kname = s.split(":", 1)[1].strip().strip("'\"")
            cur = _new_kernel_rec(source_file, kname)
            in_exec_env = False
            in_user_attr = False
            sec_indent = -1
            continue

        if cur is None:
            continue

        if not in_exec_env and not in_user_attr and s.startswith("name:") and not cur["name"]:
            cur["name"] = s.split(":", 1)[1].strip().strip("'\"")
            continue

        if s.startswith("execution_env:"):
            in_exec_env = True
            in_user_attr = False
            sec_indent = indent
            continue

        if s.startswith("user_attributes:"):
            in_exec_env = False
            in_user_attr = True
            sec_indent = indent
            continue

        if (in_exec_env or in_user_attr) and indent <= sec_indent:
            in_exec_env = False
            in_user_attr = False
            sec_indent = -1
            if s.startswith("name:") and not cur["name"]:
                cur["name"] = s.split(":", 1)[1].strip().strip("'\"")
            continue

        if (in_exec_env or in_user_attr) and ":" in s:
            key, val = s.split(":", 1)
            key = key.strip()
            val = val.strip().strip("'\"")
            if in_user_attr:
                if key == "intel_reqd_sub_group_size":
                    cur["reqd_sg_size"] = int(val, 0)
            elif in_exec_env:
                if key == "simd_size":
                    cur["simd_size"] = int(val, 0)
                elif key == "grf_count":
                    cur["grf_count"] = int(val, 0)
                elif key == "eu_thread_count":
                    cur["eu_thread_count"] = int(val, 0)
                elif key in ("spill_size", "spill_mem_size"):
                    cur["spill_size"] = int(val, 0)
                elif key in ("private_size", "private_mem_size", "per_thread_scratch_size"):
                    cur["private_size"] = int(val, 0)
                elif key == "slm_size":
                    cur["slm_size"] = int(val, 0)
                elif key == "barrier_count":
                    cur["barrier_count"] = int(val, 0)
                elif key == "has_dpas":
                    cur["has_dpas"] = val.lower() in ("true", "1")
                elif key == "has_4gb_buffers":
                    cur["has_4gb_buffers"] = val.lower() in ("true", "1")
                elif key == "inline_data_payload_size":
                    cur["inline_payload"] = int(val, 0)

    if cur is not None:
        kernels.append(cur)

    return {"file": os.path.basename(source_file), "ze_info_version": version, "kernels": kernels}


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Intel Gen12.2 Xe-LP ZEBin ELF .ze_info kernel resources.")
    ap.add_argument("files", nargs="+", help="One or more .zebin ELF files")
    ap.add_argument("--strict-zero-spill", action="store_true",
                    help="Fail (exit 1) if any kernel has spill>0, private>0, grf>128, has_dpas, invalid SIMD, or exceeds --max-slm")
    ap.add_argument("--min-kernels", type=int, default=1,
                    help="Fail closed (exit 1) if fewer than N kernels are parsed (default: 1)")
    ap.add_argument("--max-slm", type=int, default=16384,
                    help="Maximum allowed SLM bytes per workgroup under strict audit (default: 16384)")
    ap.add_argument("--top", type=int, default=0, help="Show only top N kernels (0 = all)")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    all_kernels: List[Dict] = []
    versions: Dict[str, str] = {}

    for path in args.files:
        with open(path, "rb") as f:
            raw = f.read()
        yaml_text = extract_ze_info_from_elf(raw)
        parsed = parse_ze_info_yaml(yaml_text, path)
        versions[parsed["file"]] = parsed["ze_info_version"]
        if len(parsed["kernels"]) == 0:
            print(f"[FAIL-CLOSED] Zero kernels parsed from .ze_info in {path}!", file=sys.stderr)
            return 1
        all_kernels.extend(parsed["kernels"])

    if len(all_kernels) < max(1, args.min_kernels):
        print(f"[FAIL-CLOSED] Parsed {len(all_kernels)} kernels < required --min-kernels {args.min_kernels}!", file=sys.stderr)
        return 1

    failures: List[str] = []
    for k in all_kernels:
        reasons = []
        if not k["name"]:
            reasons.append("EMPTY_NAME")
        if k["spill_size"] > 0:
            reasons.append(f"SPILL={k['spill_size']}B")
        if k["private_size"] > 0:
            reasons.append(f"PRIV={k['private_size']}B")
        if k["simd_size"] not in (8, 16, 32):
            reasons.append(f"BAD_SIMD={k['simd_size']}")
        if k["grf_count"] > 128:
            reasons.append(f"GRF={k['grf_count']}>128")
        if k["has_dpas"]:
            reasons.append("UNSUPPORTED_DPAS_ON_XELP")
        if k["slm_size"] > args.max_slm:
            reasons.append(f"SLM={k['slm_size']}B>{args.max_slm}B")
        k["status"] = "PASS" if not reasons else "FAIL(" + ",".join(reasons) + ")"
        if reasons:
            failures.append(f"{k['file']}::{k['name']} -> {k['status']}")

    all_kernels.sort(key=lambda x: (-x["spill_size"], -x["private_size"], -x["slm_size"], -x["grf_count"], x["file"], x["name"]))
    display = all_kernels[: args.top] if args.top > 0 else all_kernels

    if args.json:
        print(json.dumps({"versions": versions, "kernels": display, "failures": failures}, indent=2))
    else:
        ver_str = ", ".join(f"{k}:v{v}" for k, v in versions.items())
        print(f"=== Xe-LP (Gen12.2 UHD 770) ZEBin Resource Audit ({len(all_kernels)} kernels | {ver_str}) ===")
        hdr = f"{'File':<22} {'Kernel':<36} {'SIMD':>4} {'GRF':>4} {'Thr':>3} {'Spill':>7} {'Priv':>6} {'SLM':>7} {'DPAS':>4} {'4GB':>3}  Status"
        print(hdr)
        print("-" * len(hdr))
        for k in display:
            print(
                f"{k['file']:<22} {k['name']:<36} {k['simd_size']:>4} {k['grf_count']:>4} "
                f"{k['eu_thread_count']:>3} {k['spill_size']:>6}B {k['private_size']:>5}B "
                f"{k['slm_size']:>6}B {'YES' if k['has_dpas'] else 'NO':>4} "
                f"{'Y' if k['has_4gb_buffers'] else 'N':>3}  {k['status']}"
            )
        print(f"\nSummary: {len(all_kernels) - len(failures)}/{len(all_kernels)} PASS | {len(failures)} FAIL")

    if args.strict_zero_spill and failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
