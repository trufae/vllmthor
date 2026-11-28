"""Audit how Pocket Mai uses the last available tool call in real repository edit attempts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from check_pmai_repeat_reads import READS
from compare_native_trials import after_source_review, terminal_returns_review
from grade_tool_budgets import read


def reviewed(case, attempts, filenames, terminal):
    passed = int(any(t["passed"] for t in attempts))
    if "task" in case:
        return after_source_review([dict(case, attempts=attempts)], filenames, passed, terminal)
    return passed


def audit(paths, folder):
    counts, cases, records = Counter(), {}, []
    filenames = read(folder / "recursive-filename-capacity-review.json")
    terminal = terminal_returns_review(folder)
    for path in paths:
        doc = read(path)
        cap = doc.get("max_tool_calls", doc.get("tool_calls"))
        for case in doc["runs"]:
            name = case.get("task") or case["case"]
            for i, a in enumerate(case["attempts"]):
                tools = a.get("tool_records")
                if cap is None:
                    counts["attempts_without_recorded_cap"] += 1
                    continue
                if tools is None or any(t.get("error") is None for t in tools):
                    counts["attempts_without_complete_tool_results"] += 1
                    continue
                names = [t["name"] for t in tools]
                if names != a["calls"] or len(names) > cap:
                    raise ValueError(f"Tool calls or recorded allowance disagree in {path}")
                counts["attempts"] += 1
                if not names or len(names) != cap or not all(n in READS for n in names[:-1]):
                    continue
                final = tools[-1]
                group = "all_reads" if final["name"] in READS else "patch_last" if final["name"] == "files_patch" else None
                if group is None:
                    continue
                counts[group] += 1
                cases.setdefault(name, Counter())[group] += 1
                rest = case["attempts"][i+1:]
                same = [idx for idx, t in enumerate(tools[:-1], 1) if t["name"] == final["name"]
                        and final.get("read_arguments") is not None and t.get("read_arguments") == final["read_arguments"]
                        and final.get("result_sha256") and t.get("result_sha256") == final["result_sha256"]]
                records.append(dict(source=path.name, case=name, stage=a["stage"], group=group, cap=cap, calls=names,
                                    earlier_identical_calls=same, last_tool_error=final["error"], changed=bool(a["diff"]),
                                    passed=a["passed"], reviewed_pass=reviewed(case, [a], filenames, terminal), cli_s=a["cli_s"],
                                    retry_ran=bool(rest), later_passed=any(t["passed"] for t in rest),
                                    later_reviewed_pass=reviewed(case, rest, filenames, terminal),
                                    later_cli_s=sum(t["cli_s"] for t in rest)))
    return dict(counts=dict(counts), by_case=cases, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cohort", type=Path, default=Path(__file__).parent / "results/pmai-proxy-dispatch.json")
    p.add_argument("--reports", nargs="+", type=Path)
    args = p.parse_args()
    folder = args.cohort.parent
    paths = args.reports or [folder / f"native-{label}-{suite}.json"
                             for label in read(args.cohort)["historical"]["labels"] for suite in ("patch", "acr")]
    args.output.write_text(json.dumps(audit(paths, folder), indent=2) + "\n")
