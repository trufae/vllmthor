"""Measure cold prefill, cached decode and retrieval on long Qwen4 prompts."""

import argparse
import json
from pathlib import Path
import random
import secrets

from bench_draft import idle_metrics, request
from bench_serve import post, tokenize

TASK = """
Review the incident archive above. Write executable Python to parse these logs,
group failed jobs by service, and compute the p95 retry latency for each service.
Handle malformed events, include tests and explain the time complexity.

```python
"""

CODE_TASK = """
Review the Python source above. Write a pytest suite for the request
scheduling logic. Include edge cases for empty and mixed batches, slot
reuse and long context. Use the actual functions in the source.

```python
"""


def archive(length):
    """Produce mixed event data without sending the user's files to the server."""
    rng = random.Random(42)
    for i in range(length // 20 + 1):
        svc = rng.choice(("worker", "reader", "payments", "notify", "scheduler"))
        state = rng.choice(("ok", "retry", "failed", "timeout", "ok"))
        yield f"{i:06d} {svc} job={rng.getrandbits(32):08x} state={state} attempts={rng.randrange(1, 7)} latency_ms={rng.randrange(1, 4000)}\n"


def run(args, inputs, seed, tokens):
    before = idle_metrics(args.url)
    sample = request(args.url, args.model, inputs, "long", seed, tokens)
    after = idle_metrics(args.url)
    hits = int(after["prefix_cache_hits_total"] - before["prefix_cache_hits_total"])
    sample["cached_tokens"] = hits
    sample["uncached_tokens_per_ttft_second"] = (len(inputs) - hits) / sample["ttft"]
    return sample


def experiment(args, records, length, tag):
    def encode(text):
        return tokenize(args.url, args.model, text)

    key = f"ARCHIVE-{length % 997:03d}-{(length // 7) % 991:03d}"
    marker = encode(f"\n# The sole archival verification code is {key}.\n")
    title = "Python source" if args.source else "Incident archive"
    prefix = encode(f"# {tag}-{length} {title}\n")
    suffix = encode(CODE_TASK if args.source else TASK)
    count = length - len(prefix) - len(marker) - len(suffix)
    if count > len(records) or count < 0:
        raise ValueError(f"Insufficient prompt data for {length} tokens")
    middle = count // 2
    body = records[:middle] + marker + records[middle:count]
    prompt = prefix + body + suffix
    assert len(prompt) == length
    rows = []
    for i in range(1 + args.warm_runs):
        sample = run(args, prompt, 851 + i, args.tokens)
        rows.append(sample)
        print(
            f"{length:7} {i}  {sample['cached_tokens']:7} cached  "
            f"{sample['ttft']:7.3f}s TTFT  {sample['tps']:6.1f} tok/s  "
            f"{sample['step_ms']:5.1f} ms/step  {sample['accepted_avg']:.2f} accepted",
            flush=True,
        )
    question = encode(
        "\nWhat is the sole archival verification code? Reply with only the exact code.\nAnswer: "
    )
    with post(
        args.url,
        "v1/completions",
        dict(
            model=args.model,
            prompt=prefix + body + question,
            temperature=0,
            max_tokens=48,
        ),
    ) as response:
        answer = json.load(response)["choices"][0]["text"]
    print(f"Midpoint code retrieved at {length} tokens: {key in answer}", flush=True)
    if args.profile:
        # Change the first token so the trace includes cold prefill, then decode.
        # Keep profiling overhead out of all the rates above.
        fresh = prompt.copy()
        fresh[0] = encode("Z")[0]
        name = f"code{length}" if args.source else f"ctx{length}"
        post(args.url, "start_profile", {"profile_prefix": name}).close()
        try:
            trace = run(args, fresh, 911, 48)
        finally:
            post(args.url, "stop_profile", {}).close()
        print(f"{name} profile cache hits {trace['cached_tokens']}", flush=True)
    return dict(
        workload=title,
        prompt=length,
        samples=rows,
        retrieved=key in answer,
        profile_cached_tokens=trace["cached_tokens"] if args.profile else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--out", type=Path, help="Also save per-request timings as JSON")
    parser.add_argument(
        "--source",
        type=Path,
        help="Send this Python corpus to the chosen server in place of generated logs",
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 102400])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--warm-runs", type=int, default=2)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Requires a server with Torch profiling enabled",
    )
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if args.tokens < 16 or args.warm_runs < 0 or min(args.lengths) < 1024:
        parser.error(
            "Use at least 16 output tokens, nonnegative warm runs and prompts of at least 1024 tokens"
        )
    idle_metrics(args.url)
    text = (
        args.source.read_text() if args.source else "".join(archive(max(args.lengths)))
    )
    records = tokenize(args.url, args.model, text)
    tag = secrets.token_hex(8)
    run(args, records[:512], 469, 48)
    results = []
    for length in args.lengths:
        results.append(experiment(args, records, length, tag))
        if args.out:
            args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
