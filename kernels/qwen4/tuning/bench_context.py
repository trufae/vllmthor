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


def chat_retrieval(args, records, length, marker, key):
    """Run separate chat requests with a complete tagged archive in the user turn."""
    middle = length // 2
    tokens = records[:middle] + marker + records[middle : length - len(marker)]
    with post(
        args.url, "detokenize", dict(model=args.model, tokens=tokens)
    ) as response:
        archive_text = json.load(response)["prompt"]
    if archive_text.count(key) != 1:
        raise ValueError("The verification code must appear exactly once")
    prompt = (
        "Read the following incident archive.\n"
        + archive_text
        + "\nWhat is the sole archival verification code? Reply with only the exact code."
    )
    results = {}
    modes = ["low", "default"]
    if args.edit:
        modes.append("edited")
    for mode in modes:
        # A changed value must invalidate its block and every later block.
        expected = key if mode != "edited" else "ARCHIVE-999-999"
        before = idle_metrics(args.url)
        params = dict(
            model=args.model,
            messages=[dict(role="user", content=prompt.replace(key, expected))],
            max_tokens=512,
            temperature=0,
        )
        if mode == "low":
            params["chat_template_kwargs"] = {"reasoning_effort": "low"}
        with post(args.url, "v1/chat/completions", params) as response:
            data = json.load(response)
        text = data["choices"][0]["message"]["content"] or ""
        exact = text.strip() == expected
        after = idle_metrics(args.url)
        hits = int(after["prefix_cache_hits_total"] - before["prefix_cache_hits_total"])
        results[mode] = {
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "exact": exact,
            "cached_tokens": hits,
        }
        print(
            f"Chat retrieval at {length} tokens, {mode}, {hits:,} reused, exact={exact}",
            flush=True,
        )
    return results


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
    print(
        f"Raw completion at {length} tokens, midpoint code found={key in answer}",
        flush=True,
    )
    edited = None
    if args.edit:
        # A late edit invalidates all later blocks, even when the tail is identical.
        offset = length * 4 // 5
        changed = prompt.copy()
        replacement = encode(" Updated log record with a different service and status.\n")[:8]
        if replacement[0] == prompt[offset]:
            replacement[0] = encode("X")[0]
        changed[offset : offset + len(replacement)] = replacement
        edited = run(args, changed, 917, min(64, args.tokens))
        edited["unchanged_prefix"] = offset
        print(
            f"Edit after {offset:,} tokens, {edited['cached_tokens']:,} reused, "
            f"{edited['ttft']:.3f}s TTFT",
            flush=True,
        )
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
        edited=edited,
        retrieved=key in answer,
        chat=chat_retrieval(args, records, length, marker, key)
        if args.chat_check
        else None,
        profile_cached_tokens=trace["cached_tokens"] if args.profile else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument(
        "--out", type=Path, help="Also save per-request timings as JSON"
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Send this Python corpus to the chosen server in place of generated logs",
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 102400])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--warm-runs", type=int, default=2)
    parser.add_argument(
        "--edit", action="store_true",
        help="Change the prompt 80%% of the way through and measure reuse",
    )
    parser.add_argument(
        "--chat-check",
        action="store_true",
        help="Also test low and default reasoning on the incident archive in chat",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Requires a server with Torch profiling enabled",
    )
    args = parser.parse_args()
    if args.chat_check and args.source:
        parser.error("--chat-check uses the generated incident archive")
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
