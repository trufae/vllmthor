"""Measure greedy code generation on a private, idle Qwen4 endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
from bench_draft import idle_metrics
from bench_serve import post, tokenize

TASKS = (
    "Implement stable streaming merge of two sorted iterators with a key function and tests for duplicates.\n\nfrom typing import Iterator\n",
    "Implement a TTL cache using monotonic time and an injectable clock. Include expiry and refresh tests.\n\nfrom collections import OrderedDict\n",
    "Implement an incremental CSV reader that handles quoted newlines and escaped quotes. Include tests.\n\nimport csv\n",
    "Implement topological sort on a dictionary of dependencies and return a concrete cycle if one exists. Include tests.\n\ndef toposort(",
    "Implement a bounded worker pool with cancellation, preserving result order. Include error handling and an example.\n\nimport asyncio\n",
    "Implement a rolling median with two heaps. Include duplicate values and tests.\n\nimport heapq\n",
    "Implement a trie for prefix lookup with insert, erase and tests for shared prefixes.\n\nclass Trie:\n",
    "Implement an iterator over a sorted merge of timestamped events from multiple files. Include malformed input tests.\n\nfrom dataclasses import dataclass\n",
)


def complete(args, prompt):
    start = time.monotonic()
    first = last = None
    ids, text = [], []
    body = dict(
        model=args.model,
        prompt=prompt,
        max_tokens=args.tokens,
        temperature=0,
        stream=True,
        ignore_eos=True,
        return_token_ids=True,
    )
    with post(args.url, "v1/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[5:])
            for choice in data["choices"]:
                text.append(choice.get("text") or "")
                if chunk := choice.get("token_ids"):
                    last = time.monotonic()
                    if first is None:
                        first = last
                    ids.extend(chunk)
    if len(ids) != args.tokens or first is None or last is None or last <= first:
        raise RuntimeError(f"Expected {args.tokens} streamed token IDs, got {len(ids)}")
    output = "".join(text).encode()
    return dict(
        prompt_tokens=len(prompt),
        ttft=first - start,
        decode_s=last - first,
        tps=(len(ids) - 1) / (last - first),
        output_bytes=len(output),
        sha256=sha256(output).hexdigest(),
    )


def measure(args, pool, batch):
    before = idle_metrics(args.url)
    start = time.monotonic()
    samples = list(pool.map(lambda p: complete(args, p), batch))
    elapsed = time.monotonic() - start
    after = idle_metrics(args.url)

    def delta(k):
        return after[k + "_total"] - before[k + "_total"]

    n = len(batch) * args.tokens
    if delta("generation_tokens") != n or delta("num_preemptions"):
        raise RuntimeError("Other traffic or preemption detected. Discarding sample.")
    return dict(
        clients=len(batch),
        elapsed=elapsed,
        wall_tps=n / elapsed,
        samples=samples,
        drafts=delta("spec_decode_num_drafts"),
        accepted=delta("spec_decode_num_accepted_tokens"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.tokens < 2 or args.repeats < 1:
        parser.error("need at least two tokens and one repeat")
    prompts = [
        tokenize(args.url, args.model, "Write Python code. " + task) for task in TASKS
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c in (1, 4):
            measure(args, pool, prompts[:c])
        for r in range(args.repeats):
            for c in (1, 4) if r % 2 == 0 else (4, 1):
                for offset in range(0, len(prompts), c):
                    rows.append(measure(args, pool, prompts[offset : offset + c]))
                    if args.out:
                        args.out.write_text(
                            json.dumps(dict(tokens=args.tokens, rows=rows), indent=2)
                            + "\n"
                        )
                group = [row for row in rows if row["clients"] == c]
                samples = [s for row in group for s in row["samples"]]
                decode = median(s["tps"] for s in samples)
                aggregate = (
                    args.tokens * len(samples) / sum(row["elapsed"] for row in group)
                )
                clients = "client" if c == 1 else "clients"
                print(
                    f"{c} {clients}, {len(samples)} completions: median decode {decode:.1f} tok/s per client,"
                    f" total {aggregate:.1f} tok/s including prefill",
                    flush=True,
                )


if __name__ == "__main__":
    main()
