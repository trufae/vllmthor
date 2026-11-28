"""Measure work after repeated output limits in real foreground Pocket Mai edit attempts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls


def audit(reports, logs):
    counts, budgets, rows = Counter(), Counter(), []
    for path in reports:
        doc = json.loads(path.read_text())
        label = path.stem.removeprefix("native-").rsplit("-", 1)[0]
        log = server_calls(logs / (label + "-server.log"))
        for case in doc["runs"]:
            for a in case["attempts"]:
                if not a["usage"]["callCount"]:
                    counts["no_model_call"] += 1
                    continue
                calls = requests_for_attempt(log, a) if a.get("last_completion_id") else None
                if not calls:
                    counts["unmatched_attempts"] += 1
                    continue
                counts["matched_attempts"] += 1
                caps = sorted({int(r["max_tokens"]) for r in calls})
                budgets[",".join(map(str, caps))] += 1
                stop = next((i + 1 for i in range(1, len(calls))
                             if calls[i-1]["finish_reason"] == calls[i]["finish_reason"] == "length"), None)
                if stop is None:
                    continue
                for r in calls[stop-2:stop]:
                    if int(r["completion_tokens"]) != int(r["max_tokens"]):
                        raise ValueError(f"Length stop below the generation limit in {path}")
                rest = calls[stop:]
                counts["triggered"] += 1
                counts["triggered_passing_project_checks"] += int(a["passed"])
                counts["subsequent_calls"] += len(rest)
                counts["subsequent_tokens"] += sum(int(r["completion_tokens"]) for r in rest)
                seconds = sum(float(r["handler_s"]) for r in rest)
                counts["subsequent_handler_s"] += seconds
                tools = a.get("tool_records", [])
                observed = [r for r in calls if r["finish_reason"] == "tool_calls"]
                aligned = len(observed) == len(tools) and all(t.get("error") is not None for t in tools)
                before = sum(r["finish_reason"] == "tool_calls" for r in calls[:stop])
                rows.append(dict(source=path.name, case=case.get("case") or case["task"], stage=a["stage"],
                                 parent=case["parent"], triggered_after_call=stop,
                                 triggering_caps=[int(r["max_tokens"]) for r in calls[stop-2:stop]],
                                 subsequent=[dict(finish=r["finish_reason"], tokens=int(r["completion_tokens"]),
                                                  method=r["method"], handler_s=float(r["handler_s"])) for r in rest],
                                 tool_calls_after=[dict(name=t["name"], error=t["error"]) for t in tools[before:]] if aligned else None,
                                 passed_project_checks=a["passed"], final_diff_bytes=len(a["diff"].encode()),
                                 empty_answer=not a["answer"].strip(), cli_s=a["cli_s"]))
    counts["subsequent_handler_s"] = round(counts["subsequent_handler_s"], 4)
    return dict(reports=[p.name for p in reports], counts=dict(counts), matched_attempts_by_caps=dict(budgets),
                triggered=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = p.parse_args()
    labels = json.loads((args.results / "pmai-proxy-dispatch.json").read_text())["historical"]["labels"]
    historical = [args.results / f"native-{label}-{suite}.json" for label in labels for suite in ("patch", "acr")]
    transfer = [path for path in sorted(args.results.glob("native-*-edits.json"))
                if (args.logs / (path.stem.removeprefix("native-").rsplit("-", 1)[0] + "-server.log")).is_file()
                and {c["case"] for c in json.loads(path.read_text())["runs"]} == {"initializer", "markdown_fence"}]
    result = dict(historical=audit(historical, args.logs), independent_edits=audit(transfer, args.logs))
    args.output.write_text(json.dumps(result, indent=2)+"\n")
