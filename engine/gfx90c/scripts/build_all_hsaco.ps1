# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Quma-5800H — Unified 107-Kernel gfx90c (.hsaco) Build, Audit & C++20 Embedder
#   1. Compiles kernels/quma_core_ops.hip (43 symbols) & kernels/quma_gemv_moe.hip (64 symbols)
#      into relocatable AMDGPU ELF objects (gfx90c Wave64, AMDHSA Code Object v5).
#   2. Enforces strict zero-spill resource audit via audit_hip_resources.py (--strict-zero-spill).
#   3. Links BOTH .o files via ld.lld -shared -> build/quma_gfx90c_all107.hsaco.
#   4. Audits unified .hsaco via llvm-readelf & llvm-objdump (107/107 .kd, hidden_args=0, scratch=0).
#   5. Generates include/quma_kernels_hsaco.h (standalone zero-dep embedded byte array).
param(
    [string]$RocmPath = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } elseif ($env:ROCM_ROOT) { $env:ROCM_ROOT } else { "" }),
    [string]$AuditScript = $env:QUMA_HIP_AUDIT_SCRIPT
)
$ErrorActionPreference = "Stop"

if (-not $RocmPath -or -not (Test-Path (Join-Path $RocmPath "lib\llvm\bin\clang++.exe"))) {
    throw "ROCm clang++ not found. Set `$env:ROCM_PATH or pass -RocmPath <path-to-rocm>."
}

$Root    = Split-Path -Parent $PSScriptRoot
$Build   = Join-Path $Root "build"
$Inc     = Join-Path $Root "include"
$Kernels = Join-Path $Root "kernels"
$Clang   = Join-Path $RocmPath "lib\llvm\bin\clang++.exe"
$Lld     = Join-Path $RocmPath "lib\llvm\bin\ld.lld.exe"
$ReadElf = Join-Path $RocmPath "lib\llvm\bin\llvm-readelf.exe"
$ObjDump = Join-Path $RocmPath "lib\llvm\bin\llvm-objdump.exe"
$Bitcode = Join-Path $RocmPath "lib\llvm\amdgcn\bitcode"
$Audit   = $AuditScript

if (-not (Test-Path $Build)) { New-Item -ItemType Directory -Path $Build | Out-Null }

function Build-RelocatableObj {
    param(
        [string]$Name,
        [string]$SrcPath,
        [int]$MinOcc
    )
    $Bc      = Join-Path $Build "$Name.bc"
    $Obj     = Join-Path $Build "$Name.o"
    $Remarks = Join-Path $Build "${Name}_rdc_remarks.txt"

    Write-Host "[BUILD] $Name.hip -> $Name.bc (-fgpu-rdc, gfx90c)..."
    & $Clang -x hip -O3 -std=c++17 -Wall -Wextra --cuda-device-only --no-gpu-bundle-output `
        --offload-arch=gfx90c -fgpu-rdc `
        --rocm-path=$RocmPath --rocm-device-lib-path=$Bitcode `
        -I $Inc -I "$RocmPath\include" -c $SrcPath -o $Bc
    if ($LASTEXITCODE -ne 0) { throw "RDC bitcode compile failed for $Name" }

    Write-Host "[CODEGEN] $Name.bc -> $Name.o (AMDGPU REL ELF + resource remarks)..."
    cmd /c "`"$Clang`" -target amdgcn-amd-amdhsa -mcpu=gfx90c -O3 -mllvm -amdgpu-internalize-symbols -Xclang -mlink-builtin-bitcode -Xclang `"$Bitcode\ocml.bc`" -Xclang -mlink-builtin-bitcode -Xclang `"$Bitcode\ockl.bc`" -Xclang -mlink-builtin-bitcode -Xclang `"$Bitcode\oclc_unsafe_math_off.bc`" -Xclang -mlink-builtin-bitcode -Xclang `"$Bitcode\oclc_finite_only_off.bc`" -Xclang -mlink-builtin-bitcode -Xclang `"$Bitcode\oclc_wavefrontsize64_on.bc`" -Xclang -mlink-builtin-bitcode -Xclang `"$Bitcode\oclc_isa_version_90c.bc`" -Xclang -mlink-builtin-bitcode -Xclang `"$Bitcode\oclc_abi_version_600.bc`" -Rpass-analysis=kernel-resource-usage -c `"$Bc`" -o `"$Obj`" 2> `"$Remarks`""
    if ($LASTEXITCODE -ne 0) { throw "Relocatable codegen failed for $Name" }
    Remove-Item -Force $Bc -ErrorAction SilentlyContinue

    Write-Host "[AUDIT] $Name.o (--strict-zero-spill, min_occ=$MinOcc)..."
    if ($Audit -and (Test-Path $Audit)) {
        if ($MinOcc -gt 0) {
            python $Audit $Remarks --strict-zero-spill --min-occ $MinOcc --top 70 | Out-Host
        } else {
            python $Audit $Remarks --strict-zero-spill --top 50 | Out-Host
        }
        if ($LASTEXITCODE -ne 0) { throw "Strict zero-spill resource audit FAILED for $Name!" }
    } else {
        Write-Host "[SKIP] audit_hip_resources.py not configured (set -AuditScript or `$env:QUMA_HIP_AUDIT_SCRIPT to enable)"
    }
}

Build-RelocatableObj -Name "quma_core_ops" -SrcPath (Join-Path $Kernels "quma_core_ops.hip") -MinOcc 0
Build-RelocatableObj -Name "quma_gemv_moe" -SrcPath (Join-Path $Kernels "quma_gemv_moe.hip") -MinOcc 6
$CoreObj = Join-Path $Build "quma_core_ops.o"
$GemvObj = Join-Path $Build "quma_gemv_moe.o"

$AllHsaco = Join-Path $Build "quma_gfx90c_all107.hsaco"
Write-Host "[LINK] ld.lld -shared quma_core_ops.o quma_gemv_moe.o -> build/quma_gfx90c_all107.hsaco..."
& $Lld -shared $CoreObj $GemvObj -o $AllHsaco
if ($LASTEXITCODE -ne 0) { throw "ld.lld -shared failed!" }

$EmbedHdr = Join-Path $Inc "quma_kernels_hsaco.h"
Write-Host "[VERIFY & EMBED] Auditing 107/107 .kd symbols, hidden_args=0, scratch=0, and writing include/quma_kernels_hsaco.h..."
$PyVerifyAndEmbed = @"
import hashlib, os, re, subprocess, sys

hsaco = r'$AllHsaco'
hdr   = r'$EmbedHdr'
readelf = r'$ReadElf'
objdump = r'$ObjDump'

# 1. Verify ELF header
ehdr = subprocess.check_output([readelf, '-h', hsaco], text=True)
assert 'EM_AMDGPU' in ehdr, 'Not EM_AMDGPU!'
assert 'DYN (Shared object file)' in ehdr, 'Not DYN shared object!'
assert 'gfx90c' in ehdr, 'Missing gfx90c flag!'

# 2. Verify all 107 .kd symbols in .dynsym/.symtab
syms = subprocess.check_output([readelf, '--syms', hsaco], text=True)
kd_syms = sorted(set(m.group(1) for m in re.finditer(r'\b(k_quma_\w+\.kd)\b', syms)))
assert len(kd_syms) == 107, f'Expected 107 unique .kd symbols, found {len(kd_syms)}'

# 3. Verify AMDHSA .notes metadata: 107 kernels, hidden_args=0, wf=64, priv=0, kernarg<=128
notes = subprocess.check_output([readelf, '--notes', hsaco], text=True)
blocks = re.split(r'(?=  - \.args:)', notes)[1:]
assert len(blocks) == 107, f'Expected 107 AMDHSA kernel notes, found {len(blocks)}'
hidden_cnt = 0
max_ka = 0
max_lds = 0
for b in blocks:
    nm = re.search(r'\.name:\s+(\S+)', b).group(1)
    ks = int(re.search(r'\.kernarg_segment_size:\s+(\d+)', b).group(1))
    lds = int(re.search(r'\.group_segment_fixed_size:\s+(\d+)', b).group(1))
    prv = int(re.search(r'\.private_segment_fixed_size:\s+(\d+)', b).group(1))
    wf  = int(re.search(r'\.wavefront_size:\s+(\d+)', b).group(1))
    if 'hidden_' in b:
        hidden_cnt += 1
    assert prv == 0, f'{nm}: private_segment_fixed_size={prv} != 0'
    assert wf == 64, f'{nm}: wavefront_size={wf} != 64'
    assert ks <= 128 and ks % 8 == 0, f'{nm}: bad kernarg_size={ks}'
    max_ka = max(max_ka, ks)
    max_lds = max(max_lds, lds)
assert hidden_cnt == 0, f'Found {hidden_cnt} kernels with hidden args!'

# 4. Verify 0 scratch_* instructions across entire combined disassembly
dis = subprocess.check_output([objdump, '-d', '--triple=amdgcn-amd-amdhsa', '--mcpu=gfx90c', hsaco], text=True)
scr = len(re.findall(r'\bscratch_', dis))
ato = len(re.findall(r'\b(?:global|buffer|flat|ds)_atomic_', dis))
vpk = len(re.findall(r'\bv_pk_fma_f16\b', dis))
vao = len(re.findall(r'\bv_and_or_b32\b', dis))
vpm = len(re.findall(r'\bv_perm_b32\b', dis))
slc = len(re.findall(r'\bglobal_load_\w+.*\bslc\b', dis))
assert scr == 0, f'Found {scr} scratch instructions!'
assert ato == 0, f'Found {ato} atomic instructions!'

# 5. Emit include/quma_kernels_hsaco.h
blob = open(hsaco, 'rb').read()
sha256 = hashlib.sha256(blob).hexdigest()
lines = [
    '#pragma once',
    '// SPDX-License-Identifier: LicenseRef-MITNC-1.0',
    '// AUTO-GENERATED by scripts/build_all_hsaco.ps1 — DO NOT EDIT MANUALLY.',
    f'// Unified 107-kernel AMD gfx90c (GCN5 Wave64, COV5) .hsaco ELF ({len(blob)} bytes)',
    f'// SHA-256: {sha256}',
    '#include <stddef.h>',
    '',
    '#ifdef __cplusplus',
    'alignas(64) inline const unsigned char kQumaGfx90cHsaco[] = {',
    '#else',
    'static const unsigned char kQumaGfx90cHsaco[] = {',
    '#endif',
]
for i in range(0, len(blob), 16):
    chunk = blob[i:i+16]
    lines.append('    ' + ', '.join(f'0x{x:02x}' for x in chunk) + ',')
lines += [
    '};',
    '#ifdef __cplusplus',
    'inline constexpr size_t kQumaGfx90cHsacoSize = sizeof(kQumaGfx90cHsaco);',
    '#else',
    'static const size_t kQumaGfx90cHsacoSize = sizeof(kQumaGfx90cHsaco);',
    '#endif',
    '',
]
open(hdr, 'w', encoding='utf-8', newline='\n').write('\n'.join(lines))
print(f'[PASS] Unified HSACO verified: {len(blob)} B | SHA256={sha256[:16]}... | 107/107 .kd | hidden_args=0 | priv=0 | wf=64 | max_ka={max_ka}B | max_lds={max_lds}B')
print(f'[PASS] Combined ISA: scratch=0 | atomic=0 | v_pk_fma_f16={vpk} | v_and_or_b32={vao} | v_perm_b32={vpm} | global_load_slc={slc}')
print(f'[PASS] Embedded header generated: {hdr} ({os.path.getsize(hdr)} B)')
"@
python -c $PyVerifyAndEmbed
if ($LASTEXITCODE -ne 0) { throw "Unified HSACO verification/embedding FAILED!" }
