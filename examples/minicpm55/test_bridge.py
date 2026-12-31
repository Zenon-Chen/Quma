# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Offline HTTP tests. Run python examples/minicpm55/test_bridge.py <quma-server>."""

import json
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import error, request


EXE = Path(__file__).resolve().parents[2] / "shell/target/release/quma-server.exe"
HTTP = request.build_opener(request.ProxyHandler({}))
HOST = "127.0.0.1"
MODEL = "minicpm-o-5.5"
CHAT = "/v1/chat/completions"
RESET = "/v1/quma/reset"
TIMINGS = {
    "cache_n": 12,
    "prompt_n": 5,
    "prompt_ms": 56,
    "predicted_n": 11,
    "predicted_ms": 1250,
}
USAGE = {
    "prompt_tokens": 17,
    "completion_tokens": 11,
    "total_tokens": 28,
    "prompt_tokens_details": {"cached_tokens": 12},
}


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/props":
            self.respond(
                {
                    "model_path": "MiniCPM-o-5_5-mix_q3gud_im.gguf",
                    "default_generation_settings": {"n_ctx": self.server.ctx},
                    "total_slots": self.server.slots,
                }
            )
        elif self.path == "/v1/models":
            self.respond({"data": [{"id": "MiniCPM-o-5_5", "meta": {"n_vocab": 22}}]})
        else:
            self.respond({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/slots/0?action=erase":
            self.server.erases += 1
            self.respond({"id_slot": 0, "n_erased": 100})
            return
        if self.path != CHAT:
            self.respond({}, 404)
            return
        self.server.seen = body
        if self.server.mode == "reject":
            self.respond({"error": {"message": "invalid seed"}}, 422)
        elif body["stream"]:
            self.stream_reply(body["stream_options"]["include_usage"])
        else:
            self.respond(
                {
                    "choices": [{"message": {"content": "北京"}}],
                    "usage": USAGE,
                    "timings": TIMINGS,
                }
            )

    def stream_reply(self, include_usage):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        # Split the first UTF-8 character between writes. Use CRLF for SSE.
        first = {"choices": [{"delta": {"content": "北京🌏"}}]}
        data = f"data: {json.dumps(first, ensure_ascii=False)}\r\n\r\n".encode()
        split = data.index("北".encode()) + 1
        self.wfile.write(data[:split])
        self.wfile.write(data[split:])
        if self.server.mode == "truncated":
            return
        if self.server.mode == "malformed":
            self.wfile.write(b"data: {\n\n")
            return
        if self.server.mode == "pause":
            self.server.resume.wait(10)
        chunks = [{"choices": [{"delta": {}, "finish_reason": "stop"}]}]
        if include_usage:
            chunks.append({"choices": [], "usage": USAGE})
        chunks[-1]["timings"] = TIMINGS
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\r\n\r\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = cls.backend = ThreadingHTTPServer((HOST, 0), Backend)
        server.ctx, server.slots = 4096, 1
        cls.addClassCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.shutdown)
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
        cls.url = f"http://{HOST}:{port}"
        process = subprocess.Popen(
            [
                str(EXE),
                "--host",
                HOST,
                "--port",
                str(port),
                "--minicpm-port",
                str(server.server_port),
                "--ctx",
                "4096",
            ]
        )
        cls.addClassCleanup(process.wait)
        cls.addClassCleanup(process.terminate)
        for _ in range(50):
            if process.poll() is not None:
                raise RuntimeError(f"quma-server exited with code {process.returncode}")
            try:
                with HTTP.open(cls.url + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        return
            except error.HTTPError:
                raise
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("quma-server did not become ready")

    def setUp(self):
        self.backend.mode = "normal"
        self.backend.seen = None
        self.backend.erases = 0
        self.backend.resume = threading.Event()

    def call(self, path, data=None, status=200, on_first=None):
        body = json.dumps(data).encode() if data is not None else None
        req = request.Request(self.url + path, body, {"Content-Type": "application/json"})
        try:
            response = HTTP.open(req, timeout=5)
        except error.HTTPError as exc:
            response = exc
        with response:
            self.assertEqual(response.status, status)
            if response.headers.get_content_type() == "text/event-stream":
                events = []
                for line in response:
                    if line.startswith(b"data:"):
                        data = line[5:].strip()
                        events.append("[DONE]" if data == b"[DONE]" else json.loads(data))
                        if len(events) == 1 and on_first:
                            on_first()
                return events
            return json.load(response)

    def chat(self, content="你好", status=200, on_first=None, **options):
        messages = [{"role": "user", "content": content}]
        return self.call(CHAT, {"messages": messages, **options}, status, on_first)

    def test_metadata(self):
        self.assertEqual(self.call("/health")["max_ctx"], 4096)
        model = self.call("/v1/models")["data"][0]
        self.assertEqual(model["id"], MODEL)
        self.assertEqual(model, self.call("/v1/models/" + MODEL))
        self.assertEqual(model["modalities"], {"vision": False, "audio": False})
        self.call("/v1/models/unknown", status=404)

    def test_backend_mismatch(self):
        try:
            for ctx, slots in [(2048, 1), (4096, 2)]:
                self.backend.ctx, self.backend.slots = ctx, slots
                self.assertEqual(self.call("/health", status=503)["status"], "degraded")
                self.chat(status=503)
                self.call(RESET, {}, status=503)
            self.assertIsNone(self.backend.seen)
            self.assertEqual(self.backend.erases, 0)
        finally:
            self.backend.ctx, self.backend.slots = 4096, 1

    def test_text(self):
        content = [{"type": "text", "text": "你好"}]
        reply = self.chat(content, max_completion_tokens=512, enable_thinking=True)
        sent = self.backend.seen
        self.assertEqual(sent["messages"][0]["content"], content)
        self.assertEqual(sent["model"], "MiniCPM-o-5_5")
        self.assertEqual(sent["max_tokens"], 512)
        self.assertTrue(sent["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(reply["model"], MODEL)
        self.assertEqual(reply["choices"][0]["message"]["content"], "北京")
        self.assertEqual(reply["usage"], USAGE)
        self.assertEqual(reply["timings"], TIMINGS)
        self.assertEqual(reply["quma_timings"]["tok_per_s"], 8)
        self.assertEqual(reply["quma_timings"]["n_prefix_reused"], 12)

    def test_stream(self):
        for usage in (False, True):
            events = self.chat(stream=True, stream_options={"include_usage": usage})
            self.assertEqual(events[0]["choices"][0]["delta"]["content"], "北京🌏")
            self.assertEqual(events[1]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(events[1]["quma_timings"]["n_prompt_eval"], 5)
            self.assertEqual(events[-1], "[DONE]")
            self.assertEqual(len(events), 4 if usage else 3)
            if usage:
                self.assertEqual(events[2]["usage"], USAGE)
                self.assertEqual(events[2]["choices"], [])

    def test_backend_errors(self):
        self.backend.mode = "reject"
        self.assertEqual(self.chat(status=422)["error"]["message"], "invalid seed")
        for mode, code in [("truncated", "backend_stream_ended"), ("malformed", "invalid_stream")]:
            self.backend.mode = mode
            self.assertEqual(self.chat(stream=True)[-1]["error"]["code"], code)

    def test_invalid_requests(self):
        self.chat(model="qwen4", status=404)
        self.chat(n=2, status=400)
        self.chat(enable_thinking=False, reasoning_effort="high", status=400)
        self.chat(
            [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}], status=400
        )
        self.chat(
            [{"type": "input_audio", "input_audio": {"data": "Qw==", "format": "wav"}}], status=400
        )
        self.assertIsNone(self.backend.seen)

    def test_reset(self):
        self.assertEqual(self.call(RESET, {})["committed_len"], 0)
        self.chat(force_reset=True)
        self.assertEqual(self.backend.erases, 2)

    def test_busy_during_stream(self):
        def check_busy():
            try:
                self.assertTrue(self.call("/health")["busy"])
                self.call(RESET, {}, status=409)
                self.chat(status=409)
            finally:
                self.backend.resume.set()

        self.backend.mode = "pause"
        self.assertEqual(self.chat(stream=True, on_first=check_busy)[-1], "[DONE]")
        self.assertTrue(self.backend.resume.is_set())
        self.assertFalse(self.call("/health")["busy"])
        self.assertEqual(self.backend.erases, 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        EXE = Path(sys.argv.pop(1)).resolve()
    unittest.main(verbosity=2)
