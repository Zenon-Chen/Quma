# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Run a dedicated local llama.cpp b13844 server and Quma's MiniCPM-o text API."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.request import build_opener, ProxyHandler

MODEL = "minicpm-o-5.5"
LOOPBACK = "127.0.0.1"
HTTP = build_opener(ProxyHandler({}))
DEFAULT_SERVER = Path(__file__).resolve().parents[2] / "shell/target/release/quma-server.exe"


@contextmanager
def child(command, env=None):
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, env=env)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def ready(process, url):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited with code {process.returncode}")
        try:
            with HTTP.open(url + "/health", timeout=3) as response:
                info = json.load(response)
                if info.get("status") == "ok":
                    return info
        except OSError:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Timed out waiting for {url}/health")


@contextmanager
def serve(args):
    # Check the public port before loading weights and reserve a distinct
    # ephemeral port for the backend. Only loopback listeners are allowed.
    with socket.socket() as front, socket.socket() as back:
        front.bind((LOOPBACK, args.port))
        back.bind((LOOPBACK, 0))
        port = back.getsockname()[1]
    url = f"http://{LOOPBACK}:{args.port}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("MINICPM_")}
    if args.zen4:
        env["MINICPM_KERNEL"] = "1"
    if args.local_q8:
        env["MINICPM_LOCAL_Q8"] = "1"
    if args.verify:
        env["MINICPM_VERIFY"] = "1"
    with tempfile.TemporaryDirectory(prefix="quma-slots-") as slots:
        backend = [
            args.llama_server, "-m", args.model, "--host", LOOPBACK, "--port", str(port),
            "--alias", MODEL, "--offline", "--no-webui", "--parallel", "1", "--slots",
            "--slot-save-path", slots, "--cache-ram", "0", "--ctx-checkpoints", "0",
            "--ctx-size", "4096", "-t", "8", "--load-mode", "mmap", "-b", "256",
            "-ub", "128", "--no-repack", "--no-warmup", "--fit", "off", "--reasoning", "off",
            "--override-kv", "qwen35moe.rope.section_order=str:zyxt", "--no-mmproj",
            "-ngl", "0", "--device", "none", "--no-op-offload",
        ]
        bridge = [
            args.quma_server, "--host", LOOPBACK, "--port", str(args.port),
            "--minicpm-port", str(port), "--ctx", "4096",
        ]
        with child(backend, env) as llama:
            ready(llama, f"http://{LOOPBACK}:{port}")
            with child(bridge) as quma:
                info = ready(quma, url)
                if info.get("model_id") != MODEL or info.get("max_ctx") != 4096:
                    raise RuntimeError(f"Unexpected Quma backend: {info}")
                yield url, llama, quma


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="OpenBMB mix_q3gud_im GGUF")
    parser.add_argument("--llama-server", required=True, type=Path)
    parser.add_argument("--quma-server", default=DEFAULT_SERVER, type=Path)
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--zen4", action="store_true", help="Use the optional patched Zen 4 backend")
    parser.add_argument("--local-q8", action="store_true", help="Quantize expert inputs per worker")
    parser.add_argument("--verify", action="store_true", help="Check kernels against ggml during inference")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid listen port")
    if (args.local_q8 or args.verify) and not args.zen4:
        parser.error("--local-q8 and --verify require --zen4")
    for key in ("model", "llama_server", "quma_server"):
        path = getattr(args, key).resolve()
        if not path.is_file():
            parser.error(f"Missing {path}")
        setattr(args, key, path)
    return args


if __name__ == "__main__":
    try:
        with serve(options()) as (base, engine, server):
            print(f"Ready at {base}/v1. Press Ctrl+C to stop both servers.", flush=True)
            while engine.poll() is None and server.poll() is None:
                time.sleep(0.5)
            raise RuntimeError("A server exited unexpectedly")
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
