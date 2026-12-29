"""Repeatable GFX11 service benchmark. Run against a local quma-server, one GPU job at a time."""
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
import argparse
import hashlib
import http.client
import json
import time


PROMPTS = {
    "code": "Write a Python function that implements merge sort and binary search. Include type hints, docstrings, and a small example.",
    "zh": "请从硬件角度详细解释 AMD RDNA 3.5 架构的核显在运行大语言模型时受到哪些限制，以及如何优化。",
    "en": "Explain how a B+ tree is organized, how it splits nodes, and how this affects the cost of a range query.",
    "cpp": "Implement a thread-safe LRU cache in C++17 using std::list and std::unordered_map. Include examples.",
}


def generate(conn, prompt, limit, draft):
    body = json.dumps(dict(
        messages=[dict(role="user", content=prompt)], stream=True,
        stream_options=dict(include_usage=True), temperature=0, enable_thinking=False,
        force_reset=True, no_draft=not draft, max_tokens=limit,
    ))
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(response.read())
    chunks, first, usage, timing = [], None, None, None
    done = False
    for line in response:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            continue
        event = json.loads(payload)
        if "error" in event:
            raise RuntimeError(event["error"])
        if "quma_timings" in event:
            timing = event["quma_timings"]
        if "usage" in event:
            usage = event["usage"]
        for choice in event["choices"]:
            content = choice["delta"].get("content")
            if content:
                if first is None:
                    first = time.perf_counter()
                chunks.append(content)
    elapsed = time.perf_counter() - start
    if not (done and first and usage and timing) or timing["n_prefix_reused"]:
        raise RuntimeError("incomplete response or unexpected prefix reuse")
    count = usage["completion_tokens"]
    if count < 2 or timing["decode_ms"] <= 0 or bool(timing["n_spec_rounds"]) != draft:
        raise RuntimeError("unexpected token count or speculation mode")
    return dict(
        tokens=count, prompt_tokens=usage["prompt_tokens"], ttft_ms=(first-start)*1000,
        e2e_tps=count/elapsed, decode_tps=(count-1)*1000/timing["decode_ms"],
        sha256=hashlib.sha256("".join(chunks).encode()).hexdigest(), **timing,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--pure-b1", action="store_true",
                        help="Benchmark only a server started with --no-draft")
    args = parser.parse_args()
    if args.repeat < 1 or args.tokens < 2:
        parser.error("need positive repetitions and at least two tokens")
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
    conn.request("GET", "/health")
    info = json.loads(conn.getresponse().read())
    if info["busy"] or info["queue_depth"]:
        raise RuntimeError("need an idle server")
    if args.pure_b1 and info["has_draft"]:
        raise RuntimeError("pure B=1 requires starting quma-server with --no-draft")
    if not args.pure_b1 and not info["has_draft"]:
        raise RuntimeError("use --pure-b1 for a server without a DFlash2 model")
    print(json.dumps(dict(health=info)), flush=True)
    reference = {}
    modes = (False,) if args.pure_b1 else (False, True)
    for draft in modes:
        generate(conn, PROMPTS["code"], 16, draft)
    for rep in range(args.repeat):
        for name, prompt in PROMPTS.items():
            for draft in (modes[::-1] if rep % 2 else modes):
                row = generate(conn, prompt, args.tokens, draft)
                key = row["tokens"], row["sha256"]
                if reference.setdefault(name, key) != key:
                    raise RuntimeError(f"greedy text mismatch for {name}, repeat {rep}")
                print(json.dumps(dict(case=name, draft=draft, rep=rep, **row)), flush=True)
    conn.close()


if __name__ == "__main__":
    main()
