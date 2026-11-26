#!/usr/bin/env python3
"""Sequential streaming A/B benchmark for the Inkling vLLM profile."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

PROMPTS = (
    ("code", "Implement a typed Python LRU cache without dependencies. Include eviction, updates, "
     "edge cases, assert-based tests, and a detailed explanation of complexity."),
    ("prose", "Explain how unified memory affects LLM inference on Jetson Thor. Discuss weights, "
     "KV cache, context occupancy, speculative decoding, and concurrency in detail."),
    ("math", "Prove that there are infinitely many primes, then explain two alternative proofs "
     "and work through concrete numerical examples of each argument."),
)


def request(base, model, prompt, max_tokens, temperature):
    payload = dict(model=model, messages=[dict(role="user", content=prompt)],
                   temperature=temperature, seed=110, max_tokens=max_tokens,
                   ignore_eos=True, stream=True, stream_options=dict(include_usage=True))
    req = Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    content, reasoning = [], []
    usage = None
    with urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if text or thought:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    content.append(text)
                    reasoning.append(thought)
    elapsed = time.perf_counter() - start
    if not usage or first is None or last is None:
        raise RuntimeError("The server returned no generated text or token usage")
    tokens = usage["completion_tokens"]
    if tokens != max_tokens:
        raise RuntimeError(f"Expected {max_tokens} generated tokens, received {tokens}; check ignore_eos support")
    output = dict(content="".join(content), reasoning="".join(reasoning))
    return dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=tokens,
                ttft_s=first - start, elapsed_s=elapsed, e2e_tps=tokens / elapsed,
                # SSE may group speculative tokens; this is an estimate.
                decode_tps_estimate=(tokens - 1) / (last - first) if last > first else None,
                output_sha256=hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.max_tokens < 2 or args.temperature < 0:
        parser.error("runs >= 1, max-tokens >= 2 and temperature >= 0 are required")
    if args.compare and args.temperature != 0:
        parser.error("Output-hash comparison requires greedy sampling (--temperature 0)")
    base = args.base_url.rstrip("/")
    with urlopen(base + "/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    settings = dict(model=model, runs=args.runs, max_tokens=args.max_tokens,
                    temperature=args.temperature, prompts=PROMPTS, seed=110)
    baseline = None
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        if baseline["settings"] != json.loads(json.dumps(settings)):
            parser.error("Baseline model, prompts, seed and generation settings must match")
    print(f"Warming up {model}...", flush=True)
    request(base, model, "Explain a linked list.", 32, args.temperature)
    records = []
    for name, prompt in PROMPTS:
        for run in range(args.runs):
            record = dict(name=name, run=run + 1,
                          **request(base, model, prompt, args.max_tokens, args.temperature))
            records.append(record)
            decode = (f"{record['decode_tps_estimate']:.2f}"
                      if record['decode_tps_estimate'] is not None else "n/a")
            print(f"{name} #{run + 1}: {record['e2e_tps']:.2f} e2e tok/s, "
                  f"{decode} estimated decode tok/s, "
                  f"{record['ttft_s'] * 1000:.0f} ms TTFT", flush=True)
    decode_rates = [r["decode_tps_estimate"] for r in records if r["decode_tps_estimate"] is not None]
    result = dict(settings=settings, records=records,
                  median_e2e_tps=statistics.median(r["e2e_tps"] for r in records),
                  median_decode_tps_estimate=statistics.median(decode_rates) if decode_rates else None)
    if baseline:
        if len(records) != len(baseline["records"]):
            raise RuntimeError("Baseline record count differs")
        matches = sum(a["output_sha256"] == b["output_sha256"]
                      for a, b in zip(records, baseline["records"]))
        result["outputs_matching_baseline"] = matches
        result["e2e_speedup"] = result["median_e2e_tps"] / baseline["median_e2e_tps"]
        print(f"E2E speedup: {result['e2e_speedup']:.3f}x; "
              f"greedy outputs equal: {matches}/{len(records)}", flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {args.output}")
    if baseline and result["outputs_matching_baseline"] != len(records):
        raise SystemExit("Greedy output mismatch; results saved for investigation")


if __name__ == "__main__":
    main()
