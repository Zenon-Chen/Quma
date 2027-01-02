#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Audit AMDGPU HIP kernel resource usage from Clang remarks.

Usage:
  1) Compile with device resource-usage remarks (do NOT pass -fsyntax-only):
       clang++ -x hip -O3 --offload-arch=gfx1103 ... \
         -Xarch_device -Rpass-analysis=kernel-resource-usage \
         -o engine.exe engine.cu 2> remarks.txt
  2) Audit and enforce zero-spill / occupancy targets:
       python engine/tests/audit_hip_resources.py remarks.txt --strict-zero-spill --min-occ 10 --top 40
"""
import argparse
import json
import re
import sys
from pathlib import Path


def parse_remarks(text: str):
    blocks = re.split(r"(?=Function Name: )", text)
    rows = []
    for blk in blocks:
        m = re.search(r"Function Name: (\S+)", blk)
        if not m:
            continue
        fn = m.group(1)

        def grab(label: str) -> int:
            mm = re.search(label + r":\s*(\d+)", blk)
            return int(mm.group(1)) if mm else -1

        rows.append({
            "name": fn,
            "occ": grab(r"Occupancy \[waves/SIMD\]"),
            "vgpr": grab(r"VGPRs"),
            "sgpr": grab(r"TotalSGPRs"),
            "sgpr_spill": grab(r"SGPRs Spill"),
            "vgpr_spill": grab(r"VGPRs Spill"),
            "scratch": grab(r"ScratchSize \[bytes/lane\]"),
            "lds": grab(r"LDS Size \[bytes/block\]"),
        })
    rows.sort(key=lambda r: (r["occ"], -r["vgpr"], -(r["sgpr_spill"] + r["vgpr_spill"] + r["scratch"])))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Parse and audit AMDGPU Clang kernel-resource-usage remarks.")
    ap.add_argument("log_path", help="Path to Clang stderr log containing kernel-resource-usage remarks.")
    ap.add_argument("--top", type=int, default=40, help="Number of worst kernels to display (default: 40).")
    ap.add_argument("--strict-zero-spill", action="store_true", help="Exit 1 if any kernel has SGPR/VGPR spill or Scratch > 0.")
    ap.add_argument("--min-occ", type=int, default=0, help="Flag/fail kernels with occupancy below this threshold (waves/SIMD).")
    ap.add_argument("--filter", default="", help="Only inspect kernels whose mangled name contains this substring.")
    ap.add_argument("--output", default="", help="Optional JSON file path to save the full parsed audit table.")
    args = ap.parse_args()

    p = Path(args.log_path)
    if not p.is_file():
        print(f"ERROR: remarks file not found: {p}", file=sys.stderr)
        return 1

    text = p.read_text(encoding="utf-8", errors="replace")
    rows = parse_remarks(text)
    if args.filter:
        rows = [r for r in rows if args.filter in r["name"]]

    if not rows:
        print("ERROR: No 'Function Name:' kernel-resource-usage remarks found. "
              "Make sure you compiled with '-Xarch_device -Rpass-analysis=kernel-resource-usage' "
              "and WITHOUT '-fsyntax-only'.", file=sys.stderr)
        return 1

    spillers = [r for r in rows if r["sgpr_spill"] > 0 or r["vgpr_spill"] > 0 or r["scratch"] > 0]
    low_occ = [r for r in rows if args.min_occ > 0 and r["occ"] < args.min_occ]
    full_occ = sum(1 for r in rows if r["occ"] >= 16)

    if args.output:
        Path(args.output).write_text(json.dumps({
            "total_kernels": len(rows),
            "full_16w_kernels": full_occ,
            "spill_or_scratch_kernels": len(spillers),
            "low_occ_kernels": len(low_occ),
            "kernels": rows,
        }, indent=2), encoding="utf-8")
        print(f"Audit JSON written to: {args.output}")

    print(f"Total kernels: {len(rows)} | Full 16w/SIMD: {full_occ} | Any spill/scratch: {len(spillers)}")
    print(f"{'Occ':>3} {'VGPR':>4} {'SGPR':>4} {'SSp':>3} {'VSp':>3} {'Scr':>3} {'LDS':>5}  Name")
    for r in rows[: args.top]:
        flag = ""
        if r["sgpr_spill"] > 0 or r["vgpr_spill"] > 0 or r["scratch"] > 0:
            flag = " [SPILL!]"
        elif args.min_occ > 0 and r["occ"] < args.min_occ:
            flag = " [LOW_OCC]"
        print(f"{r['occ']:3d} {r['vgpr']:4d} {r['sgpr']:4d} {r['sgpr_spill']:3d} "
              f"{r['vgpr_spill']:3d} {r['scratch']:3d} {r['lds']:5d}  {r['name'][:84]}{flag}")

    failed = False
    if args.strict_zero_spill and spillers:
        print(f"\nFAIL: {len(spillers)} kernel(s) have SGPR/VGPR spills or Scratch allocation.", file=sys.stderr)
        failed = True
    if args.min_occ > 0 and low_occ:
        print(f"\nFAIL: {len(low_occ)} kernel(s) have Occupancy < {args.min_occ} waves/SIMD.", file=sys.stderr)
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
