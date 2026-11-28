"""Measure one already-running deployment on the same real Pocket Mai tasks."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from pmai_benchmark import benchmark_health


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="Prefix for metadata and task reports")
    parser.add_argument("--url", required=True, help="OpenAI-compatible /v1 endpoint")
    parser.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    parser.add_argument("--workspace-root", type=Path, help="Use the same fresh case paths across deployments")
    parser.add_argument("--model", default="inkling-light")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    common = ["--url", base, "--model", args.model]
    if args.workspace_root:
        common.extend(["--workspace-root", str(args.workspace_root.resolve())])
    health = benchmark_health(base, args.model, 30)
    warmup = {"model": args.model, "messages": [{"role": "user", "content": "Reply with the word ready."}],
              "temperature": 0, "max_tokens": 32, "stream": False}
    request = Request(base + "/chat/completions", data=json.dumps(warmup).encode(),
                      headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urlopen(request, timeout=120) as response:
        reply = json.load(response)
    metadata = dict(health=health, warmup_request=warmup, warmup_reply=reply, warmup_s=time.monotonic()-start,
                    pmai=subprocess.check_output(["pmai", "--version"], text=True).strip())
    Path(f"{args.prefix}-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    suite = [
        ("sdb", "pmai_repo_benchmark.py", ["--repo", args.repo_root / "sdb", "--diagnose-first",
                                           "--tasks", "recursive_output", "terminal_flags", "generated_escapes"]),
        ("acr", "pmai_edit_benchmark.py", ["--repo", args.repo_root / "acr", "--edit", "patch"]),
        ("facts", "pmai_claim_benchmark.py", ["--repo-root", args.repo_root, "--balanced", "--behavior"]),
        ("status", "pmai_status_benchmark.py", []),
    ]
    failed = []
    for name, script, flags in suite:
        result = subprocess.run([sys.executable, Path(__file__).with_name(script),
                                 f"{args.prefix}-{name}.json", *common, *flags])
        if result.returncode:
            failed.append((name, result.returncode))
    if failed:
        raise SystemExit(f"Benchmark process failures: {failed}")


if __name__ == "__main__":
    main()
