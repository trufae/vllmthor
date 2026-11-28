"""Measure which parts of actual Pocket Mai replies used four or seven DSpark guesses."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls


def add_counts(totals, phases):
    for phase, widths in phases.items():
        for width, values in widths.items():
            totals.setdefault(phase, {}).setdefault(width, Counter()).update(values)


def grade(log, reports):
    totals, suites = {}, {}
    for path in reports:
        report = json.loads(path.read_text())
        if not report["health"].get("adaptive_depth_window"):
            raise ValueError(f"Expected an adaptive engine in {path}")
        rows = []
        for case in report["runs"]:
            for a in case.get("attempts", [case]):
                calls = requests_for_attempt(log, a)
                observed = []
                other = {}
                for c in calls or ():
                    if c["method"] not in ("native_tool", "native_text"):
                        count = other.setdefault(c["method"], Counter())
                        count.update(calls=1, tokens=int(c["completion_tokens"]))
                        continue
                    counters = json.loads(c["depth_channels"])
                    if not counters["aligned"] or counters["matched_tokens"] != int(c["completion_tokens"]):
                        raise ValueError(f"Depth choices and emitted tokens disagree in {path}")
                    add_counts(totals, counters["phases"])
                    observed.append(dict(prompt=c["prompt_sha256"], output=c["output_sha256"],
                                         cached_tokens=int(c["cached_tokens"]), **counters))
                rows.append(dict(case=case.get("task") or case["case"], stage=a.get("stage", "answer"),
                                 ledger_complete=calls is not None, native_calls=observed, other_methods=other))
        suites[path.name] = rows
    summary = {}
    for phase, widths in totals.items():
        seven = widths.get("7", {})
        tokens = seven.get("tokens", 0)
        truncated = tokens - seven.get("beyond_five", 0)
        summary[phase] = dict(widths=widths, seven_over_truncated_progress=tokens/truncated if truncated else None)
    return dict(phases=summary, suites=suites)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--server-log", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(grade(server_calls(args.server_log), args.reports), indent=2) + "\n")
