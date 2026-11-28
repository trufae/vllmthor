"""Time the same independent Pocket Mai cases under different client arrival rates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


CASES = ("depth_flags", "r2-sort", "reuse_pin", "sdb-negative")


def run_case(name, args, occurrence):
    is_patch = name in ("depth_flags", "reuse_pin")
    with tempfile.TemporaryDirectory(prefix="light-batch-grade-") as work:
        output = Path(work) / "result.json"
        if is_patch:
            script = "pmai_edit_benchmark.py"
            flags = ["--edit", "patch", "--repo", str(args.repo_root / "acr"), "--timeout", "300"]
        else:
            script = "pmai_claim_benchmark.py"
            flags = ["--behavior", "--repo-root", str(args.repo_root), "--timeout", "180"]
        if args.workspace_root:
            flags += ["--workspace-root", str(args.workspace_root / f"repetition-{occurrence}")]
        command = [sys.executable, str(Path(__file__).with_name(script)), str(output), "--tasks", name,
                   "--url", args.url + "/v1", *flags]
        started = time.perf_counter()
        run = subprocess.run(command, capture_output=True, text=True)
        finished = time.perf_counter()
        result = json.loads(output.read_text()) if output.exists() else {}
        record = next(iter(result.get("runs", [])), None)
        attempts = (record["attempts"] if is_patch else [record]) if record else []
        passed = [(a["passed"] if is_patch else a["grade"]["passed"]) for a in attempts]
        completed = bool(attempts and run.returncode == 0 and
                         all(a["returncode"] == 0 and a["usage"]["callCount"] > 0 for a in attempts))
        return dict(case=name, checkout=record.get("parent", record.get("revision")) if record else None,
                    wall_s=finished-started, cli_s=sum(r["cli_s"] for r in attempts),
                    completed=completed, timed_out=any(a["returncode"] == 124 for a in attempts),
                    first_pass=bool(passed and passed[0]), passed=any(passed),
                    output_tokens=sum(r["usage"]["outputTokens"] for r in attempts),
                    model_calls=sum(r["usage"]["callCount"] for r in attempts), record=record,
                    error=run.stderr[-1000:] if run.returncode else "")


def health(url):
    with urlopen(url + "/health", timeout=60) as response:
        return json.load(response)


def timings(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), p50=statistics.median(values), p95=sorted(values)[math.ceil(.95*len(values))-1])


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    p.add_argument("--workspace-root", type=Path, help="Use the same per-case paths across arrival rates")
    p.add_argument("--clients", type=int, choices=(1, 2, 4), required=True)
    p.add_argument("--tasks", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--rounds", type=int, default=1)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("rounds must be positive")
    before = health(args.url)
    output = dict(clients=args.clients, rounds=args.rounds, tasks=args.tasks, health_before=before, runs=[])
    started = time.perf_counter()
    low_memory = available_memory()
    with ThreadPoolExecutor(max_workers=args.clients) as pool:
        occurrences = Counter()
        jobs = []
        for name in list(args.tasks) * args.rounds:
            occurrences[name] += 1
            jobs.append(pool.submit(run_case, name, args, occurrences[name]))
        while jobs:
            for job in list(jobs):
                if job.done():
                    output["runs"].append(job.result())
                    jobs.remove(job)
            low_memory = min(low_memory, available_memory())
            if jobs:
                time.sleep(.1)
    elapsed = time.perf_counter() - started
    after = health(args.url)
    runs = output["runs"]
    passed = sum(r["passed"] for r in runs)
    n = sum(r["output_tokens"] for r in runs)
    output.update(health_after=after, elapsed_s=elapsed, host_min_mem_available_bytes=low_memory,
                  completed=sum(r["completed"] for r in runs), first_pass=sum(r["first_pass"] for r in runs),
                  timed_out=sum(r["timed_out"] for r in runs),
                  passed=passed, solved_per_hour=passed*3600/elapsed, output_tokens=n, aggregate_tok_per_s=n/elapsed,
                  case_seconds=timings([r["wall_s"] for r in runs]), cli_seconds=timings([r["cli_s"] for r in runs]))
    if "batch" in before:
        previous, current = before["batch"], after["batch"]
        widths = Counter(current["outputs_per_step"])
        widths.subtract(previous["outputs_per_step"])
        output["steps_by_number_of_output_sessions"] = {w:c for w,c in widths.items() if c}
        arrivals = [s for idx,s in current["first_output"] if idx > previous["first_output_count"]]
        output["backend_first_output_seconds"] = timings(arrivals)
        output["backend_latency_samples_dropped"] = current["first_output_count"] - previous["first_output_count"] - len(arrivals)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print({k: output[k] for k in ("clients", "completed", "first_pass", "passed", "elapsed_s", "aggregate_tok_per_s")})


if __name__ == "__main__":
    main()
