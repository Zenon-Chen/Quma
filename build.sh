#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
rocm_path="${ROCM_PATH:-/opt/rocm}"
output_dir="${1:-$root/engine/build-linux}"
read -r -a architectures <<< "${QUMA_GPU_ARCHS:-gfx1036 gfx1103 gfx1150 gfx1151 gfx1152}"

if [[ -n "${HIPCXX:-}" ]]; then
    compiler="$HIPCXX"
elif [[ -x "$rocm_path/lib/llvm/bin/clang++" ]]; then
    compiler="$rocm_path/lib/llvm/bin/clang++"
else
    compiler="$rocm_path/llvm/bin/clang++"
fi
if ! command -v "$compiler" >/dev/null; then
    echo "找不到 ROCm 的 clang++，请设置 ROCM_PATH 或 HIPCXX。" >&2
    exit 1
fi

flags=(-x hip -O3 -std=c++17 -pthread --rocm-path="$rocm_path")
if [[ -n "${HIP_DEVICE_LIB_PATH:-}" ]]; then
    flags+=(--rocm-device-lib-path="$HIP_DEVICE_LIB_PATH")
fi
for arch in "${architectures[@]}"; do
    flags+=(--offload-arch="$arch")
done
flags+=(-L"$rocm_path/lib" -Wl,-rpath,"$rocm_path/lib")

mkdir -p -- "$output_dir"
"$compiler" "${flags[@]}" "$root/engine/quma_engine.cu" -lamdhip64 -o "$output_dir/quma-cli"
"$compiler" "${flags[@]}" -shared -fPIC -fvisibility=hidden "$root/engine/quma_engine_dll.cu" \
    -lamdhip64 -o "$output_dir/libquma_engine.so"
