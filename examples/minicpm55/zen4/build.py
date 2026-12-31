"""Build the optional MiniCPM-o 5.5 backend without touching either input tree."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
REV = "4a1463166047b40dcb533ef91d66d15a485e9f75"  # llama.cpp b13844
DLL = "ggml-cpu-zen4.dll"


def inject(source):
    """Insert dispatches only at known points in b13844's ggml-cpu.c."""
    for header in ("minicpm.h", "q3.h", "moe.h", "prefill.h", "gdn.h"):
        shutil.copyfile(HERE / header, source.parent / header)
    code = source.read_text(encoding="utf8")
    hooks = [
        ("static void ggml_compute_forward_mul_mat_id(\n", '#include "minicpm.h"\n\n'),
        ("    // row groups\n", """    if (mini_enabled && !params->use_ref && mini_mmid(params, dst)) {
        return;
    }

"""),
        ("        const char * src0_cur = (const char *) src0->data + cur_a * nb02;", """        if (mini_enabled && ids->ne[1] <= 32 &&
                mini_prompt(params, dst, cur_a, (int) cne1, &MMID_MATRIX_ROW(cur_a, 0))) {
            continue;
        }

"""),
        ("    if (node->op == GGML_OP_RMS_NORM) {", """    if (mini_enabled) {
        if (node->op == GGML_OP_MUL_MAT_ID)     return mini_experts(cgraph, node_n, params);
        if (node->op == GGML_OP_GATED_DELTA_NET) return mini_fast_gdn(cgraph, node_n, params);
    }

"""),
        ("        is_first_call = false;", "        mini_init();\n"),
    ]
    for anchor, hook in hooks:
        if code.count(anchor) != 1:
            raise ValueError(f"Unexpected b13844 source at {anchor.strip()}")
        code = code.replace(anchor, hook + anchor)
    source.write_text(code, encoding="utf8")


def exports(dll):
    dump = subprocess.check_output(["llvm-objdump", "-p", dll], text=True)
    names = set(re.findall(r"(?m)^\s*\d+\s+0x[0-9a-f]+\s+(\S+)$", dump))
    if not {"ggml_backend_init", "ggml_backend_score"} <= names:
        raise RuntimeError(f"Cannot verify ggml exports in {dll}")
    return names


def check_release(runtime):
    proc = subprocess.run([runtime / "llama-server.exe", "--version"], cwd=runtime,
                          capture_output=True, text=True, check=True)
    if not re.search(r"\bbuild 13844, commit 4a14631", proc.stderr + proc.stdout):
        raise ValueError("Expected the Windows x64 llama-server b13844 release")


def build(args, tmp):
    source, build_dir, stage = tmp / "src", tmp / "build", tmp / "runtime"
    archive = tmp / "source.zip"
    subprocess.run(["git", "-C", args.repo, "archive", "--format=zip", "-o", archive, REV],
                   check=True)
    with zipfile.ZipFile(archive) as contents:
        contents.extractall(source)
    inject(source / "ggml/src/ggml-cpu/ggml-cpu.c")
    subprocess.run([
        "cmake", "-S", source, "-B", build_dir, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
        "-DBUILD_SHARED_LIBS=ON", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON",
        "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=ON", "-DGGML_CCACHE=OFF",
        "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_BUILD_COMMON=OFF",
    ], check=True)
    subprocess.run(["cmake", "--build", build_dir, "--target", "ggml-cpu-zen4",
                    "--parallel", str(args.jobs)], check=True)
    plugin = build_dir / "bin" / DLL
    original = exports(args.runtime / DLL)
    missing = original - exports(plugin)
    if missing:
        raise RuntimeError(f"Missing exports: {sorted(missing)}")
    print(f"Verified all {len(original)} public exports.")
    stage.mkdir()
    for file in args.runtime.iterdir():
        if file.name != DLL and (file.suffix.lower() == ".dll" or file.name == "llama-server.exe"
                                 or file.name.startswith("LICENSE")):
            shutil.copy2(file, stage / file.name)
    for name in ("libc++.dll", "libunwind.dll", "libwinpthread-1.dll"):
        shutil.copy2(Path(shutil.which("clang")).parent / name, stage / name)
    shutil.copy2(plugin, stage / DLL)
    check_release(stage)
    stage.rename(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="llama.cpp Git repository containing b13844")
    parser.add_argument("runtime", type=Path, help="unpacked Windows x64 b13844 release")
    parser.add_argument("out", type=Path, help="new directory for the standalone server")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if os.name != "nt" or args.out.exists() or args.jobs < 1:
        parser.error("Use Windows, a new output directory and a positive job count")
    for tool in ("git", "clang", "clang++", "cmake", "ninja", "llvm-objdump"):
        if not shutil.which(tool):
            parser.error(f"Missing {tool} on PATH")
    args.runtime = args.runtime.resolve()
    args.out = args.out.resolve()
    if args.runtime in args.out.parents or args.repo.resolve() in args.out.parents:
        parser.error("Place the output outside the runtime and source trees")
    check_release(args.runtime)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        build(args, Path(tmp))
    print(args.out / "llama-server.exe")


if __name__ == "__main__":
    main()
