# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Quma-5800H — Unified 138-Kernel gfx90c (.hsaco) Build, Deep ISA Audit & C++20 Embedder
#   1. Compiles kernels/quma_core_ops.hip (46 symbols) & kernels/quma_gemv_moe.hip (92 symbols)
#      into relocatable AMDGPU ELF objects (gfx90c Wave64, AMDHSA Code Object v5).
#   2. Enforces strict zero-spill resource audit via audit_hip_resources.py (--strict-zero-spill).
#   3. Links BOTH .o files via ld.lld -shared -> build/quma_gfx90c_all138.hsaco.
#   4. Deep audits unified .hsaco via llvm-readelf & llvm-objdump:
#        - Exact 138/138 .kd symbols matching include/quma_kernel_abi.h (0 missing, 0 extra)
#        - Exact byte-for-byte kernarg_segment_size match on all 138 kernels
#        - hidden_args=0, private_segment=0, wavefront=64, 0 SGPR/VGPR spills
#        - 0 scratch_*, 0 *_atomic_*, 0 buffer_{load,store}_*, 0 v_writelane_b32, 0 v_readlane_b32
#        - Positive ISA verification for Alg-1 (VQ4D-S8/S10), Alg-3 (LM4_i8), Alg-4 (0-barrier GDN), Alg-5 (0-SLC Prefill)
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

    Write-Host "[BUILD] $Name.hip -> $Name.bc (-fgpu-rdc, -Wall -Wextra, gfx90c)..."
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
            python $Audit $Remarks --strict-zero-spill --min-occ $MinOcc --top 100 | Out-Host
        } else {
            python $Audit $Remarks --strict-zero-spill --top 60 | Out-Host
        }
        if ($LASTEXITCODE -ne 0) { throw "Strict zero-spill resource audit FAILED for $Name!" }
    } else {
        Write-Host "[SKIP] audit_hip_resources.py not configured (set -AuditScript or `$env:QUMA_HIP_AUDIT_SCRIPT to enable)"
    }
}

Build-RelocatableObj -Name "quma_core_ops" -SrcPath (Join-Path $Kernels "quma_core_ops.hip") -MinOcc 0
Build-RelocatableObj -Name "quma_gemv_moe" -SrcPath (Join-Path $Kernels "quma_gemv_moe.hip") -MinOcc 4
$CoreObj = Join-Path $Build "quma_core_ops.o"
$GemvObj = Join-Path $Build "quma_gemv_moe.o"

$AllHsaco = Join-Path $Build "quma_gfx90c_all138.hsaco"
Write-Host "[LINK] ld.lld -shared quma_core_ops.o quma_gemv_moe.o -> build/quma_gfx90c_all138.hsaco..."
& $Lld -shared $CoreObj $GemvObj -o $AllHsaco
if ($LASTEXITCODE -ne 0) { throw "ld.lld -shared failed!" }

$EmbedHdr = Join-Path $Inc "quma_kernels_hsaco.h"
Write-Host "[VERIFY & EMBED] Deep auditing 138/138 .kd symbols, exact ABI sizes, ISA gates & writing include/quma_kernels_hsaco.h..."
$PyVerifyAndEmbed = @"
import hashlib, os, re, subprocess, sys

hsaco   = r'$AllHsaco'
hdr     = r'$EmbedHdr'
readelf = r'$ReadElf'
objdump = r'$ObjDump'

# Expected 138 symbols & exact kernarg byte sizes locked in include/quma_kernel_abi.h
EXPECTED = {
    'k_quma_quant_f16_g32': 40,
    'k_quma_quant_f16_g64': 40,
    'k_quma_hc_init': 24,
    'k_quma_hc_norm_quant': 64,
    'k_quma_hc_lo_reduce_sk16': 48,
    'k_quma_hc_up_pre_prefill': 56,
    'k_quma_hc_post': 32,
    'k_quma_ple_gate_norm': 72,
    'k_quma_ple_conv': 56,
    'k_quma_gdn_ba_fused': 48,
    'k_quma_gdn_conv_silu': 64,
    'k_quma_gdn_rec_seq': 80,
    'k_quma_gdn_rec_tree_s1': 80,
    'k_quma_gdn_rec_tree_s2': 80,
    'k_quma_gdn_norm_gated': 40,
    'k_quma_gdn_conv_commit_all30': 48,
    'k_quma_gdn_rec_commit_all30': 48,
    'k_quma_qsa_prep_rope_kv': 80,
    'k_quma_qsa_gqa_gated': 64,
    'k_quma_qsa_fa2_prefill': 64,
    'k_quma_qsa_kv_compact': 32,
    'k_quma_router_topk_dedup': 72,
    'k_quma_router_topk_dedup_prefill': 72,
    'k_quma_fwht256_quant_f16': 48,
    'k_quma_moe_reduce_det': 32,
    'k_quma_shexp_reduce_sk4': 32,
    'k_quma_shexp_gate_hc_post': 56,
    'k_quma_argmax_vocab': 32,
    'k_quma_mtp_prologue': 56,
    'k_quma_df2_tap_copy': 32,
    'k_quma_df2_gather_tap_rows': 32,
    'k_quma_df2_rmsnorm_quant_g32': 48,
    'k_quma_df2_conv_in_quant_g32': 56,
    'k_quma_df2_conv_out_res_add': 48,
    'k_quma_df2_qk_norm_rope_kv': 112,
    'k_quma_df2_gqa_attn': 80,
    'k_quma_df2_swiglu_quant_g32': 40,
    'k_quma_df2_topk16_stage1': 32,
    'k_quma_df2_topk16_merge': 32,
    'k_quma_dense_w4_g32_prefill': 56,
    'k_quma_dense_w8_g32_prefill': 56,
    'k_quma_matvec_f16_prefill': 40,
}
for nt in range(1, 9):
    EXPECTED[f'k_quma_dense_w4_g32_nt{nt}'] = 56
    EXPECTED[f'k_quma_dense_w8_g32_nt{nt}'] = 56
    EXPECTED[f'k_quma_lm4_g32_nt{nt}']      = 56
    EXPECTED[f'k_quma_dense_w4_sk4_nt{nt}'] = 56
    EXPECTED[f'k_quma_dense_w4_sk16_nt{nt}'] = 56
    EXPECTED[f'k_quma_matvec_f16_sk1_nt{nt}'] = 40
    EXPECTED[f'k_quma_matvec_f16_sk4_nt{nt}'] = 40
    EXPECTED[f'k_quma_matvec_f16_sk8_nt{nt}'] = 40
    EXPECTED[f'k_quma_hc_up_pre_nt{nt}'] = 56
for fmt in ('w4g64', '4abm', '4a_exact', 'base5', 'vq4d_s8', 'vq4d_s10'):
    for role in ('gu', 'dn'):
        EXPECTED[f'k_quma_moe_{role}_{fmt}_dedup']   = 96
        EXPECTED[f'k_quma_moe_{role}_{fmt}_prefill'] = 96

assert len(EXPECTED) == 138, f'Internal EXPECTED count={len(EXPECTED)}'

# 1. Verify ELF header
ehdr = subprocess.check_output([readelf, '-h', hsaco], text=True)
assert 'EM_AMDGPU' in ehdr, 'Not EM_AMDGPU!'
assert 'DYN (Shared object file)' in ehdr, 'Not DYN shared object!'
assert 'gfx90c' in ehdr, 'Missing gfx90c flag!'

# 2. Verify all 138 .kd symbols in .dynsym/.symtab
syms = subprocess.check_output([readelf, '--syms', hsaco], text=True)
kd_syms = sorted(set(m.group(1)[:-3] for m in re.finditer(r'\b(k_quma_\w+\.kd)\b', syms)))
missing = sorted(set(EXPECTED) - set(kd_syms))
extra   = sorted(set(kd_syms) - set(EXPECTED))
assert not missing and not extra, f'Symbol mismatch! missing={missing} extra={extra}'

# 3. Verify AMDHSA .notes metadata: 138 kernels, exact kernarg sizes, hidden_args=0, wf=64, priv=0, spills=0
notes = subprocess.check_output([readelf, '--notes', hsaco], text=True)
blocks = re.split(r'(?=  - \.args:)', notes)[1:]
assert len(blocks) == 138, f'Expected 138 AMDHSA kernel notes, found {len(blocks)}'
meta = {}
hidden_cnt = 0
max_ka = 0
max_lds = 0
for b in blocks:
    nm  = re.search(r'\.name:\s+(\S+)', b).group(1)
    ks  = int(re.search(r'\.kernarg_segment_size:\s+(\d+)', b).group(1))
    lds = int(re.search(r'\.group_segment_fixed_size:\s+(\d+)', b).group(1))
    prv = int(re.search(r'\.private_segment_fixed_size:\s+(\d+)', b).group(1))
    wf  = int(re.search(r'\.wavefront_size:\s+(\d+)', b).group(1))
    ssp = int(re.search(r'\.sgpr_spill_count:\s+(\d+)', b).group(1))
    vsp = int(re.search(r'\.vgpr_spill_count:\s+(\d+)', b).group(1))
    vg  = int(re.search(r'\.vgpr_count:\s+(\d+)', b).group(1))
    sg  = int(re.search(r'\.sgpr_count:\s+(\d+)', b).group(1))
    if 'hidden_' in b:
        hidden_cnt += 1
    assert prv == 0, f'{nm}: private_segment_fixed_size={prv} != 0'
    assert ssp == 0 and vsp == 0, f'{nm}: spill ssp={ssp} vsp={vsp}'
    assert wf == 64, f'{nm}: wavefront_size={wf} != 64'
    assert nm in EXPECTED, f'Unexpected kernel {nm}'
    assert ks == EXPECTED[nm], f'{nm}: kernarg_size={ks} != expected {EXPECTED[nm]}'
    max_ka = max(max_ka, ks)
    max_lds = max(max_lds, lds)
    meta[nm] = (vg, sg, lds, ks)
assert hidden_cnt == 0, f'Found {hidden_cnt} kernels with hidden args!'

# 4. Full Disassembly ISA Gate (forbidden ops + positive Alg-1/3/4/5 proof)
dis = subprocess.check_output([objdump, '-d', '--triple=amdgcn-amd-amdhsa', '--mcpu=gfx90c', hsaco], text=True)
scr = len(re.findall(r'\bscratch_', dis))
ato = len(re.findall(r'\b(?:global|buffer|flat|ds)_atomic_', dis))
buf = len(re.findall(r'\bbuffer_(?:load|store)_', dis))
wln = len(re.findall(r'\bv_writelane_b32\b', dis))
rln = len(re.findall(r'\bv_readlane_b32\b', dis))
vpk = len(re.findall(r'\bv_pk_fma_f16\b', dis))
vao = len(re.findall(r'\bv_and_or_b32\b', dis))
vpm = len(re.findall(r'\bv_perm_b32\b', dis))
vlo = len(re.findall(r'\bv_lshl_or_b32\b', dis))
slc = len(re.findall(r'\bglobal_load_\w+.*\bslc\b', dis))
assert scr == 0, f'Found {scr} scratch instructions!'
assert ato == 0, f'Found {ato} atomic instructions!'
assert buf == 0, f'Found {buf} buffer_load/store instructions!'
assert wln == 0, f'Found {wln} v_writelane_b32 instructions!'
assert rln == 0, f'Found {rln} v_readlane_b32 instructions!'

# Split disassembly per kernel for targeted proofs
fn_dis = {}
parts = re.split(r'(?=^[0-9a-f]+ <k_quma_\w+>:)', dis, flags=re.M)
for p in parts:
    m = re.match(r'^[0-9a-f]+ <(k_quma_\w+)>:', p)
    if m:
        fn_dis[m.group(1)] = p

# Alg-4 0-Barrier / 0-LDS GDN Proof
for nm in ('k_quma_gdn_rec_seq', 'k_quma_gdn_rec_commit_all30'):
    assert meta[nm][2] == 0, f'{nm}: LDS={meta[nm][2]} != 0'
    assert len(re.findall(r'\bs_barrier\b', fn_dis[nm])) == 0, f'{nm}: non-zero s_barrier!'
    assert len(re.findall(r'\bv_(?:exp|log|rsq)_f32\b', fn_dis[nm])) == 0, f'{nm}: unexpected SFU op!'
for nm, exp_lds in (('k_quma_gdn_rec_tree_s1', 4096), ('k_quma_gdn_rec_tree_s2', 8192)):
    assert meta[nm][2] == exp_lds, f'{nm}: LDS={meta[nm][2]} != {exp_lds}'
    assert len(re.findall(r'\bs_barrier\b', fn_dis[nm])) == 0, f'{nm}: non-zero s_barrier!'
    assert len(re.findall(r'\bv_(?:exp|log|rsq)_f32\b', fn_dis[nm])) == 0, f'{nm}: unexpected SFU op!'

# Alg-1 VQ4D-S8 / S10 Proof
for nm in ('k_quma_moe_gu_vq4d_s8_dedup', 'k_quma_moe_dn_vq4d_s8_dedup'):
    assert len(re.findall(r'\bds_read_b64\b', fn_dis[nm])) > 0, f'{nm}: missing ds_read_b64'
    assert len(re.findall(r'\bv_lshl_or_b32\b', fn_dis[nm])) > 0, f'{nm}: missing v_lshl_or_b32'
    assert len(re.findall(r'\bglobal_load_dwordx4\b.*\bslc\b', fn_dis[nm])) > 0, f'{nm}: missing slc'
    assert len(re.findall(r'\bv_pk_fma_f16\b', fn_dis[nm])) > 0, f'{nm}: missing v_pk_fma_f16'
for nm in ('k_quma_moe_gu_vq4d_s10_dedup', 'k_quma_moe_dn_vq4d_s10_dedup'):
    assert len(re.findall(r'\bds_read_b64\b', fn_dis[nm])) > 0, f'{nm}: missing ds_read_b64'
    assert len(re.findall(r'\bglobal_load_dwordx4\b.*\bslc\b', fn_dis[nm])) > 0, f'{nm}: missing qlo slc'
    assert len(re.findall(r'\bglobal_load_dword\b.*\bslc\b', fn_dis[nm])) > 0, f'{nm}: missing qhi slc'
    assert len(re.findall(r'\bv_pk_fma_f16\b', fn_dis[nm])) > 0, f'{nm}: missing v_pk_fma_f16'

# Alg-3 LM4_i8 Proof
for nt in (1, 4, 6, 8):
    nm = f'k_quma_lm4_g32_nt{nt}'
    assert meta[nm][2] == 1024, f'{nm}: LDS={meta[nm][2]} != 1024'
    assert len(re.findall(r'\bds_read_b32\b', fn_dis[nm])) > 0, f'{nm}: missing ds_read_b32'
    assert len(re.findall(r'\bglobal_load_dwordx4\b.*\bslc\b', fn_dis[nm])) > 0, f'{nm}: missing slc'
    assert len(re.findall(r'\bv_pk_fma_f16\b', fn_dis[nm])) > 0, f'{nm}: missing v_pk_fma_f16'

# Alg-5 Prefill ZERO-SLC (L2-cached weight reuse) Proof!
prefill_syms = [k for k in EXPECTED if k.endswith('_prefill') and 'router' not in k and 'qsa' not in k]
for nm in prefill_syms:
    n_slc = len(re.findall(r'\bglobal_load_\w+.*\bslc\b', fn_dis[nm]))
    assert n_slc == 0, f'{nm}: found {n_slc} slc loads in L2-cached prefill kernel!'

# 5. Emit include/quma_kernels_hsaco.h
blob = open(hsaco, 'rb').read()
sha256 = hashlib.sha256(blob).hexdigest()
lines = [
    '#pragma once',
    '// SPDX-License-Identifier: LicenseRef-MITNC-1.0',
    '// AUTO-GENERATED by scripts/build_all_hsaco.ps1 — DO NOT EDIT MANUALLY.',
    f'// Unified 138-kernel AMD gfx90c (GCN5 Wave64, COV5) .hsaco ELF ({len(blob)} bytes)',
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
print(f'[PASS] Unified 138-Kernel HSACO verified: {len(blob)} B | SHA256={sha256[:16]}... | 138/138 .kd | exact ABI=138/138 | hidden_args=0 | priv=0 | wf=64 | max_ka={max_ka}B | max_lds={max_lds}B')
print(f'[PASS] Combined ISA: scratch=0 | atomic=0 | buffer=0 | writelane=0 | readlane=0 | v_pk_fma_f16={vpk} | v_and_or_b32={vao} | v_perm_b32={vpm} | v_lshl_or_b32={vlo} | global_load_slc={slc}')
print(f'[PASS] Alg-4 0-Barrier GDN verified: rec_seq/commit30 (0B LDS, 0 bar, 0 SFU), tree_s1/s2 (4K/8K LDS, 0 bar, 0 SFU)')
print(f'[PASS] Alg-5 L2-Cached Prefill verified: 0 slc across all {len(prefill_syms)} weight-reading prefill kernels!')
print(f'[PASS] Embedded header generated: {hdr} ({os.path.getsize(hdr)} B)')
"@
python -c $PyVerifyAndEmbed
if ($LASTEXITCODE -ne 0) { throw "Unified 138-kernel HSACO verification/embedding FAILED!" }
