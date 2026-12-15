"""Measure single-request decode and DFlash acceptance on an idle vLLM server."""

import argparse
import json
import random
import time
from hashlib import sha256
from pathlib import Path

from bench_serve import metrics, post, tokenize

PROMPTS = {
    "python": "Implement a streaming sorted merge for Python. Include duplicate keys, stable ties, resource cleanup and tests. Return code only.\n\nfrom contextlib import ExitStack\nfrom heapq import heappop, heappush\n\ndef merge_sorted(iterables, key=None):\n",
    "debug": "Review this error report for a Python 3 service: Task was destroyed but it is pending! The service uses asyncio.Queue and a pool of workers. Give a robust fix, tests and a reasoned explanation with a complete code example.\n",
    "prose": "Write a practical guide for engineers migrating a PostgreSQL database to new hardware. Explain consistency, cutover, rollback and monitoring. Include examples and failure recovery.\n",
    "records": "Continue the dataset with 30 JSON records. Use the same keys, number formats and patterns. Output JSONL only.\n"
    + "".join(
        f'{{"event_id":{i},"component":"storage","state":"ok","duration_ms":{i + 16},"retries":0}}\n'
        for i in range(1, 5)
    ),
    "spanish": "Escribe un ensayo detallado en español sobre el mantenimiento de los trenes de cercanías de Madrid. Explica las ventajas de la electrificación y las consecuencias de la congestión.\n",
    "sample": "Explain the relationship between the size of a cache and query latency. Work through three numerical examples and describe the assumptions in each example.\n",
    "long": "Read the events above. Write a Python program to group events by source, then produce a brief explanation of the algorithm.\n",
}
SAMPLED = {"debug", "sample", "spanish", "long"}


def prompts(url, model):
    inputs = {name: tokenize(url, model, text) for name, text in PROMPTS.items()}
    events = "".join(
        f"Event {i} from source {i % 13} completed in {10 + i % 43} seconds after {i % 4} retries.\n"
        for i in range(600)
    )
    instruction = inputs["long"]
    inputs["long"] = (
        tokenize(url, model, events)[: 8192 - len(instruction)] + instruction
    )
    if len(inputs["long"]) != 8192:
        raise ValueError("This tokenizer did not produce enough event tokens")
    return inputs


def idle_metrics(url):
    counters = metrics(url)
    if counters["num_requests_running"] or counters["num_requests_waiting"]:
        raise RuntimeError("Other requests would contaminate the acceptance counters")
    return counters


def request(url, model, prompt, name, seed, n):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": n,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
        "temperature": 1.0 if name in SAMPLED else 0,
        "top_k": 20,
        "top_p": 0.95,
    }
    ids = []
    before = idle_metrics(url)
    start = time.monotonic()
    with post(url, "v1/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[5:])
            if data.get("error"):
                raise RuntimeError(data["error"])
            for choice in data["choices"]:
                if chunk := choice.get("token_ids"):
                    last = time.monotonic()
                    if not ids:
                        first = last
                    ids.extend(chunk)
    after = idle_metrics(url)

    def delta(k):
        return int(after[k] - before[k])

    if len(ids) != n or delta("generation_tokens_total") != n:
        raise RuntimeError(
            f"Expected {n} tokens from one request, got {len(ids)} on the stream "
            f"and {delta('generation_tokens_total')} on the server"
        )
    drafts = delta("spec_decode_num_drafts_total")
    accepted = delta("spec_decode_num_accepted_tokens_total")
    elapsed = last - first
    if drafts <= 0 or elapsed <= 0:
        raise RuntimeError("Need speculation and at least two streamed token chunks")
    return {
        "name": name,
        "seed": seed,
        "tokens": n,
        "prompt": len(prompt),
        "ttft": first - start,
        "decode_s": elapsed,
        "tps": (n - 1) / elapsed,
        "drafts": drafts,
        "accepted": accepted,
        "step_ms": elapsed * 1000 / drafts,
        "accepted_avg": accepted / drafts,
        "digest": sha256(json.dumps(ids).encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="After timing, capture two CUDA traces on a profiler-enabled server",
    )
    args = parser.parse_args()
    if args.tokens < 16 or args.runs < 1:
        parser.error("Use at least 16 tokens and one run")
    url = args.url.rstrip("/")
    inputs = prompts(url, args.model)
    rng = random.Random(926)
    results = []
    for name in ("sample", "python", "long"):
        request(url, args.model, inputs[name], name, 469, 48)
    print("workload      tok/s    ms/step    accepted/step")
    for run in range(args.runs):
        order = list(inputs)
        rng.shuffle(order)
        for name in order:
            row = request(url, args.model, inputs[name], name, 911 + run, args.tokens)
            print(
                f"{name:10} {row['tps']:8.1f} {row['step_ms']:10.2f} {row['accepted_avg']:16.2f}",
                flush=True,
            )
            results.append(row)
            args.out.write_text(json.dumps(results, indent=2) + "\n")
    if args.profile:
        for name in ("long", "records"):
            post(url, "start_profile", {"profile_prefix": name}).close()
            try:
                request(url, args.model, inputs[name], name, 195, 48)
            finally:
                post(url, "stop_profile", {}).close()


if __name__ == "__main__":
    main()
