"""Count requests that returned identical file evidence on the same Pocket Mai edit attempt."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls

READS = {"files_read", "files_read_range", "files_grep", "files_get_function"}


def audit(paths):
    counts, groups, repeats = Counter(), {}, []
    for path in paths:
        for case in json.loads(path.read_text())["runs"]:
            name = case.get("case") or case["task"]
            group = groups.setdefault(name, Counter())
            for attempt in case["attempts"]:
                records = attempt.get("tool_records")
                if records is None or any(r.get("error") is None for r in records):
                    counts["attempts_without_complete_records"] += 1
                    continue
                if [r["name"] for r in records] != attempt["calls"]:
                    raise ValueError(f"Tool log differs from the recorded calls in {path}")
                counts["attempts"] += 1
                counts["all_calls"] += len(records)
                seen = {}
                before = len(repeats)
                for index, record in enumerate(records, 1):
                    tool = record["name"]
                    if tool not in READS:
                        seen.clear()
                        continue
                    if record["error"]:
                        continue
                    counts["successful_reads"] += 1
                    if "read_arguments" not in record or not record.get("result_sha256"):
                        counts["reads_without_full_evidence"] += 1
                        continue
                    group["eligible"] += 1
                    key = (tool, json.dumps(record["read_arguments"], sort_keys=True))
                    digest = record["result_sha256"]
                    previous = seen.get(key)
                    if previous and previous[1] == digest:
                        group["same_result_repeats"] += 1
                        repeats.append(dict(source=path.name, case=name, stage=attempt["stage"], tool=tool,
                                            call=index, earlier_call=previous[0], result_sha256=digest,
                                            arguments=record["read_arguments"], passed_project_checks=attempt["passed"]))
                    elif previous:
                        group["same_arguments_changed_result"] += 1
                    seen[key] = index, digest
                if before != len(repeats):
                    group["attempts_with_repeats"] += 1
                    group["passing_attempts_with_repeats"] += int(attempt["passed"])
    return dict(counts=counts, by_task=groups, repeats=repeats)


def charge_model_calls(result, folder, logs):
    by_report = {}
    for repeat in result["repeats"]:
        by_report.setdefault(repeat["source"], []).append(repeat)
    for source, matches in by_report.items():
        label = source.removeprefix("native-").rsplit("-", 1)[0]
        log = server_calls(logs / (label + "-server.log"))
        cases = json.loads((folder / source).read_text())["runs"]
        attempts = {(c.get("case") or c["task"], a["stage"]): a for c in cases for a in c["attempts"]}
        for repeat in matches:
            attempt = attempts[(repeat["case"], repeat["stage"])]
            group = requests_for_attempt(log, attempt)
            calls = [r for r in group or [] if r["finish_reason"] == "tool_calls"]
            if len(calls) != len(attempt["tool_records"]):
                raise ValueError(f"The serial request history does not identify the repeated tool call in {source}")
            req = calls[repeat["call"] - 1]
            repeat.update(output_tokens=int(req["completion_tokens"]), handler_s=float(req["handler_s"]))
    result["counts"]["repeat_selection_output_tokens"] = sum(r["output_tokens"] for r in result["repeats"])
    result["counts"]["repeat_selection_handler_s"] = round(sum(r["handler_s"] for r in result["repeats"]), 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cohort", type=Path, default=Path(__file__).parent / "results/pmai-proxy-dispatch.json")
    parser.add_argument("--logs", type=Path, help="Serial server logs for measuring the calls that selected repeated reads")
    args = parser.parse_args()
    labels = json.loads(args.cohort.read_text())["historical"]["labels"]
    paths = [args.cohort.parent / f"native-{label}-{suite}.json" for label in labels for suite in ("patch", "acr")]
    result = audit(paths)
    if args.logs:
        charge_model_calls(result, args.cohort.parent, args.logs)
    args.output.write_text(json.dumps(dict(cohort=args.cohort.name, **result), indent=2) + "\n")
