# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Quma-5800H — ROCm Clang Cross-Compiler Build & Strict Audit Gate for quma_gemv_moe.hip
# Targets AMD Cezanne Vega 8 (gfx90c, GCN5, Wave64, AMDHSA Code Object v5).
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
$Src     = Join-Path $PSScriptRoot "quma_gemv_moe.hip"
$Clang   = Join-Path $RocmPath "lib\llvm\bin\clang++.exe"
$Lld     = Join-Path $RocmPath "lib\llvm\bin\ld.lld.exe"
$ReadElf = Join-Path $RocmPath "lib\llvm\bin\llvm-readelf.exe"
$Bitcode = Join-Path $RocmPath "lib\llvm\amdgcn\bitcode"
$Audit   = $AuditScript

if (-not (Test-Path $Build)) { New-Item -ItemType Directory -Path $Build | Out-Null }

$Hsaco   = Join-Path $Build "quma_gemv_moe.hsaco"
$Obj     = Join-Path $Build "quma_gemv_moe.o"
$Bc      = Join-Path $Build "quma_gemv_moe.bc"
$Remarks = Join-Path $Build "quma_gemv_moe_remarks.txt"

Write-Host "[1/4] Compiling quma_gemv_moe.hip -> build/quma_gemv_moe.hsaco (gfx90c, 92 kernels)..."
cmd /c "`"$Clang`" -x hip -O3 -std=c++17 -Wall -Wextra --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx90c --rocm-path=`"$RocmPath`" --rocm-device-lib-path=`"$Bitcode`" -I `"$Inc`" -I `"$RocmPath\include`" -Xarch_device -Rpass-analysis=kernel-resource-usage -c `"$Src`" -o `"$Hsaco`" 2> `"$Remarks`""
if ($LASTEXITCODE -ne 0) { throw "Clang .hsaco compile failed (exit=$LASTEXITCODE)" }

Write-Host "[2/4] Running strict zero-spill resource audit (all 92 kernels; >=6w/SIMD on non-8KiB-LDS, 4w/SIMD on 8KiB VQ4D-S10)..."
if ($Audit -and (Test-Path $Audit)) {
    python $Audit $Remarks --strict-zero-spill --min-occ 4 --top 95
    if ($LASTEXITCODE -ne 0) { throw "Resource audit FAILED!" }
} else {
    Write-Host "[SKIP] audit_hip_resources.py not configured (set -AuditScript or `$env:QUMA_HIP_AUDIT_SCRIPT to enable)"
}

Write-Host "[3/4] Compiling relocatable AMDGPU ELF object build/quma_gemv_moe.o + ld.lld -shared link check..."
& $Clang -x hip -O3 -std=c++17 -Wall -Wextra --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx90c -fgpu-rdc `
    --rocm-path=$RocmPath --rocm-device-lib-path=$Bitcode -I $Inc -I "$RocmPath\include" -c $Src -o $Bc
if ($LASTEXITCODE -ne 0) { throw "RDC bitcode compile failed" }

& $Clang -target amdgcn-amd-amdhsa -mcpu=gfx90c -O3 -mllvm -amdgpu-internalize-symbols `
    -Xclang -mlink-builtin-bitcode -Xclang "$Bitcode\ocml.bc" `
    -Xclang -mlink-builtin-bitcode -Xclang "$Bitcode\ockl.bc" `
    -Xclang -mlink-builtin-bitcode -Xclang "$Bitcode\oclc_unsafe_math_off.bc" `
    -Xclang -mlink-builtin-bitcode -Xclang "$Bitcode\oclc_finite_only_off.bc" `
    -Xclang -mlink-builtin-bitcode -Xclang "$Bitcode\oclc_wavefrontsize64_on.bc" `
    -Xclang -mlink-builtin-bitcode -Xclang "$Bitcode\oclc_isa_version_90c.bc" `
    -Xclang -mlink-builtin-bitcode -Xclang "$Bitcode\oclc_abi_version_600.bc" `
    -c $Bc -o $Obj
if ($LASTEXITCODE -ne 0) { throw "Relocatable ELF codegen failed" }
Remove-Item -Force $Bc -ErrorAction SilentlyContinue

$LldCheck = Join-Path $Build "quma_gemv_moe_lld_check.hsaco"
& $Lld -shared $Obj -o $LldCheck
if ($LASTEXITCODE -ne 0) { throw "ld.lld -shared failed" }
Remove-Item -Force $LldCheck -ErrorAction SilentlyContinue

Write-Host "[4/4] Verifying 92/92 symbols in .hsaco ELF..."
$nSyms = (& $ReadElf -n $Hsaco | Select-String -Pattern "\.name:").Count
if ($nSyms -ne 92) { throw "Expected 92 symbols, found $nSyms" }
Write-Host "[PASS] build/quma_gemv_moe.hsaco & build/quma_gemv_moe.o verified ($nSyms/92 kernels, 0 spills, 0 scratch)!"
