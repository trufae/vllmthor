"""Compare original Inkling repair tokens with and without SSE heartbeat comments."""

import argparse
from itertools import count
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transformers import AutoTokenizer

from check_tool_soft_limit import simulate


def check(snapshot, results):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    rows = []
    for name, soft, hard in (("4096-budget4096-shared", 2048, 4096), ("1024-shared", 2000, 4096)):
        report = json.loads((results / f"repair-history-{name}.json").read_bytes())
        expected = simulate(tokenizer, report["trace"], soft, hard, True, False)
        for interval in (250, 1000):
            clock = count()
            with patch("chat.time", SimpleNamespace(monotonic=lambda: next(clock) / 100)):
                actual = simulate(tokenizer, report["trace"], soft, hard, True, False, heartbeat=interval)
            comments = actual.pop("heartbeats")
            if not comments or actual != expected:
                raise ValueError("SSE comments changed a visible completion, tool call, or token grade")
            rows.append(dict(trace=name, interval_ms=interval, simulated_ms_per_clock_read=10,
                             comments=comments, tokens=actual["tokens"], finish=actual["finish"],
                             output_sha256=actual["digest"], tools=[t["name"] for t in actual["tools"]]))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--snapshot", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(check(args.snapshot, args.results), indent=2) + "\n")
