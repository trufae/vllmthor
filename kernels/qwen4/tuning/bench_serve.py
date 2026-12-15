#!/usr/bin/env python3
"""Measure streaming decode, cold and cached prefill, and mixed serving."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import threading
import time
from urllib.request import Request, urlopen


SPEC_COUNTERS = (
    "spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
)
COUNTERS = {
    *SPEC_COUNTERS,
    "prefix_cache_hits_total", "prefix_cache_queries_total", "generation_tokens_total",
    "num_preemptions_total", "kv_cache_usage_perc", "num_requests_running",
    "num_requests_waiting",
}


def metrics(base_url):
    with urlopen(f"{base_url}/metrics", timeout=5) as response:
        contents = response.read().decode()
    result = {}
    for line in contents.splitlines():
        match = re.match(r"^vllm:(\w+)\{[^}]*\}\s+(\S+)", line)
        if match and match[1] in COUNTERS:
            result[match[1]] = float(match[2])
    return result


def post(base_url, path, body, timeout=300):
    return urlopen(Request(f"{base_url}/{path}", json.dumps(body).encode(),
                           {"Content-Type": "application/json"}), timeout=timeout)


def percentile(samples, fraction):
    if samples:
        return sorted(samples)[math.ceil(len(samples) * fraction) - 1]
    return None


def stream(base_url, model, prompt, tokens, first_token=None, *, timeout=300):
    start = time.monotonic()
    arrivals = []
    pieces = []
    usage = None
    with post(base_url, "v1/completions", {
        "model": model, "prompt": prompt, "max_tokens": tokens, "ignore_eos": True,
        "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
    }, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[5:])
            if data.get("error"):
                raise RuntimeError(data["error"])
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices", []):
                if choice["text"]:
                    arrivals.append(time.monotonic())
                    pieces.append(choice["text"])
                    if first_token:
                        first_token.set()
    finish = time.monotonic()
    if usage is None or usage["completion_tokens"] != tokens or len(arrivals) < 2:
        raise RuntimeError(f"Incomplete streaming request: {usage}")
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    return {
        **usage, "ttft_s": arrivals[0] - start, "elapsed_s": finish - start,
        "output_tok_s": usage["completion_tokens"] / (finish - start),
        "decode_tok_s": (usage["completion_tokens"] - 1) / (arrivals[-1] - arrivals[0]),
        "p95_stream_gap_ms": percentile(gaps, 0.95) * 1000,
        "output_sha256": hashlib.sha256("".join(pieces).encode()).hexdigest(),
    }


def tokenize(base_url, model, text):
    with post(base_url, "tokenize", {
        "model": model, "prompt": text, "add_special_tokens": False,
    }) as response:
        return json.load(response)["tokens"]


def sample_board(stop, readings):
    clock = Path("/sys/class/devfreq/gpu-gpc-0/cur_freq")
    thermal = next((p / "temp" for p in Path("/sys/class/thermal").glob("thermal_zone*")
                    if (p / "type").read_text().strip() == "gpu-thermal"), None)
    while not stop.is_set():
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            field, value = line.split(":", 1)
            if field in {"MemAvailable", "SwapTotal", "SwapFree"}:
                mem[field] = int(value.split()[0])
        readings.append({
            "epoch_s": time.time(),
            "temp_c": int(thermal.read_text()) / 1000 if thermal else None,
            "gpu_mhz": int(clock.read_text()) / 1e6 if clock.exists() else None,
            "mem_available_mib": mem["MemAvailable"] / 1024,
            "swap_used_mib": (mem["SwapTotal"] - mem["SwapFree"]) / 1024,
        })
        stop.wait(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--long-tokens", type=int, default=64000)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--decode-prompt", action="append", type=Path, default=[],
                        help="Use a UTF-8 prompt file for short decode. Repeat for more workloads.")
    parser.add_argument("--mixed-repeats", type=int, default=1)
    parser.add_argument("--prompt-tag", help="Tag long prefixes to avoid existing prefix-cache hits")
    parser.add_argument("--request-timeout", type=float, default=300,
                        help="HTTP read timeout in seconds for each completion stream")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--short-only", action="store_true")
    modes.add_argument("--mixed-only", action="store_true")
    args = parser.parse_args()
    if len({path.stem for path in args.decode_prompt}) != len(args.decode_prompt):
        parser.error("--decode-prompt files must have distinct names")
    scenarios = {}
    speculative = {}
    readings = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_board, args=(stop, readings), daemon=True)
    sampler.start()
    before = metrics(args.url)

    def run(name, prompt, tokens, first=None):
        result = stream(args.url, args.model, prompt, tokens, first,
                        timeout=args.request_timeout)
        print(f"{name}: TTFT {result['ttft_s']:.3f}s, "
              f"decode {result['decode_tok_s']:.1f} tok/s", flush=True)
        return result

    def record(name, result):
        scenarios.setdefault(name, []).append(result)

    short_text = ("Explain how to build a maintainable Linux backup system. "
                  "Discuss versioning, testing restores, incremental backups, "
                  "retention, and monitoring in five detailed paragraphs.")
    short = tokenize(args.url, args.model, short_text)
    try:
        run("warmup", short, 48)
        # Use the same token prefix for every configuration while making each
        # cold request start with a different token sequence.
        if not args.short_only:
            tag = (
                tokenize(args.url, args.model, f"Benchmark {args.prompt_tag}.\n")
                if args.prompt_tag else []
            )
            passage = " ".join(
                f"Incident {i}: Backup validation checks file hashes, retained versions, "
                f"and permissions. The verification took {17 + i % 53} seconds. "
                "The next scheduled test writes a temporary record, verifies it, "
                "then restores the earlier snapshot and checks the audit log."
                for i in range(128)
            )
            long_body = tokenize(args.url, args.model, passage)
            long_body = (long_body * math.ceil(args.long_tokens / len(long_body)))[:args.long_tokens]
            suffix = tokenize(args.url, args.model, "\n\nBased on the records above, " + short_text)

        if not args.mixed_only:
            prompts = [("decode", short)]
            if args.decode_prompt:
                prompts = [
                    (f"decode/{path.stem}", tokenize(
                        args.url, args.model, path.read_text(encoding="utf-8")
                    ))
                    for path in args.decode_prompt
                ]
            for name, prompt in prompts:
                before_prompt = metrics(args.url)
                for _ in range(args.repeats + 1):
                    record(name, run(name, prompt, 256))
                after_prompt = metrics(args.url)
                if all(key in before_prompt and key in after_prompt for key in SPEC_COUNTERS):
                    drafts, proposed, accepted = (
                        after_prompt[key] - before_prompt[key] for key in SPEC_COUNTERS
                    )
                    if drafts > 0 and proposed > 0:
                        speculative[name] = {
                            "accepted_per_draft": accepted / drafts,
                            "acceptance_rate": accepted / proposed,
                        }
        if not args.short_only and not args.mixed_only:
            for index in range(args.repeats):
                header = tag + tokenize(args.url, args.model, f"Independent logbook {index + 2000}.\n")
                prompt = header + long_body + suffix
                record("prefill_cold", run("prefill_cold", prompt, 96))
                record("prefill_warm", run("prefill_warm", prompt, 96))

        if not args.short_only:
            header = tag + tokenize(args.url, args.model, "Cold concurrent logbook 9012.\n")
            alternate_headers = (
                tokenize(args.url, args.model, " A B C D E F G H")
                if args.mixed_repeats > 1 else []
            )
            for index in range(args.mixed_repeats):
                first = threading.Event()
                prompt_header = header
                if index > 0:
                    first_id = alternate_headers[index % len(alternate_headers)]
                    prompt_header = [first_id, *header[1:]]
                with ThreadPoolExecutor(max_workers=2) as pool:
                    decode = pool.submit(run, "mixed_decode", short, 384, first)
                    if not first.wait(25):
                        raise TimeoutError("The mixed decode request did not start")
                    prefill = pool.submit(run, "mixed_prefill", prompt_header + long_body + suffix, 96)
                    record("mixed_decode", decode.result())
                    record("mixed_prefill", prefill.result())
    finally:
        stop.set()
        sampler.join()
        after = metrics(args.url)
        summary = {
            name: {key: median(r[key] for r in results)
                   for key in ("ttft_s", "decode_tok_s", "output_tok_s", "p95_stream_gap_ms")}
            for name, results in scenarios.items()
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "scenarios": scenarios, "summary": summary, "metrics_before": before,
            "metrics_after": after, "board_samples": readings,
            "speculative": speculative,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
