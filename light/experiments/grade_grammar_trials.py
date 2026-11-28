"""Compare structured-output treatments on the same real Pocket Mai questions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import compare, prefix_summary, requests_for_attempt, server_calls
from compare_native_trials import graded_times
from grade_tool_budgets import grade_case
from grade_tool_source_spans import score_checkout
from pmai_claim_benchmark import grade, standalone_object


def paired_scores(base, candidate, log):
    rows = [compare((a, a), (b, b), (log, log), request_details=True)
            for a, b in zip(base, candidate, strict=True)]
    if any(a["case"] != b["case"] for a, b in zip(base, candidate, strict=True)):
        raise ValueError("Compared different repository questions")
    positions = {}
    for a, b, row in zip(base, candidate, rows, strict=True):
        count = (row.get("matched_prefix_cost") or {}).get("calls", 0)
        if not count:
            continue
        left, right = requests_for_attempt(log, a), requests_for_attempt(log, b)
        for i in range(count):
            key = left[i]["method"] + ("_first" if i == 0 else "_later")
            bucket = positions.setdefault(key, dict(calls=0, tokens=0, handler_s=[0.0, 0.0]))
            bucket["calls"] += 1
            bucket["tokens"] += int(left[i]["completion_tokens"])
            for side, req in enumerate((left[i], right[i])):
                bucket["handler_s"][side] += float(req["handler_s"])
    for bucket in positions.values():
        bucket["handler_s"] = [round(s, 4) for s in bucket["handler_s"]]
    return dict(same_prompt_ids=sum(r.get("same_prompt_ids") is True for r in rows),
                same_output_ids=sum(r.get("same_output_ids") is True for r in rows),
                same_cache_counts=sum(r.get("same_cached_counts") is True for r in rows),
                same_answers=sum(r["same_answer"] for r in rows), matched_prefix=prefix_summary(rows),
                matched_by_position=positions)


def score(reports, log):
    control = json.loads(reports[0].read_text())
    if control["grammar"] != "none":
        raise ValueError("Supply the unconstrained opening control first")
    reference = {r["case"]: r for r in control["runs"]}
    if len(reference) != len(control["runs"]):
        raise ValueError("Duplicate question in the opening control")
    arms = {}
    previous = None
    closing = json.loads(reports[-1].read_text())["runs"]
    for path in reports:
        doc = json.loads(path.read_text())
        for key in ("pmai", "max_tokens", "evidence", "effort", "focus_tokens", "function_tool"):
            if doc[key] != control[key]:
                raise ValueError(f"Different {key} in {path}")
        if doc["health"]["revision"] != control["health"]["revision"]:
            raise ValueError(f"Different model revision in {path}")
        if [r["case"] for r in doc["runs"]] != list(reference):
            raise ValueError(f"The runs in {path} do not cover the opening workload in order")
        cases, counters = {}, Counter()
        total_s = correct_s = handler_s = 0.0
        for r in doc["runs"]:
            name = r["case"]
            base = reference[name]
            g = grade(r["answer"], r["expected"])
            if g != r["grade"] or r["prompt"] != base["prompt"] or r["paths"] != base["paths"]:
                raise ValueError(f"Different prompt, fixture or factual score for {name} in {path}")
            paired = compare((base, base), (r, r), (log, log))
            calls = requests_for_attempt(log, r)
            tools = r["tool_records"]
            if not calls and r["returncode"] == 0:
                raise ValueError(f"Successful client run without a model ledger for {name} in {path}")
            if [x["name"] for x in tools] != r["calls"] or (r["returncode"] == 0 and any(x["error"] is None for x in tools)):
                raise ValueError(f"Incomplete recorded model or tool calls for {name} in {path}")
            counters["incomplete_model_ledgers"] += int(not calls)
            calls = calls or []
            prefix = paired.get("matched_prefix_cost") or {}
            constrained = sum(c.get("grammar") == "native_tags" or c["method"] == "schema_text" for c in calls)
            ordered = sum(c.get("answer_required_order", False) for c in calls)
            timing = [{"number": i, "method": c["method"], "answer_s": float(c["answer_s"]), **c["stream_timing"]}
                      for i, c in enumerate(calls, 1) if "stream_timing" in c]
            if doc.get("trace_grammar_timing") and len(timing) != sum(
                    c["method"] in ("native_tool", "native_text", "schema_text") for c in calls):
                raise ValueError(f"Missing native streaming timings for {name} in {path}")
            errors = [t for t in tools if t["error"]]
            usage = r["usage"]
            passed = g["passed"] and r["returncode"] == 0
            obj = standalone_object(r["answer"])
            keys = list(obj) if isinstance(obj, dict) else None
            counters.update(tasks=1, passed=int(passed), correct=len(g["correct"]), wrong=len(g["wrong"]),
                            omitted=len(g["omitted"]), extra=len(g["extra"]), format_failures=int(not g["format_ok"]),
                            requested_key_order=int(keys == list(r["expected"])),
                            calls=len(calls), constrained_calls=constrained, required_order_calls=ordered,
                            tool_calls=len(tools), tool_errors=len(errors),
                            tokens=usage["outputTokens"], identical_prefix_calls=prefix.get("calls", 0),
                            identical_prefix_tokens=prefix.get("tokens", 0))
            total_s += r["cli_s"]
            correct_s += r["cli_s"] if passed else 0
            handler_s += sum(float(c["handler_s"]) for c in calls)
            cases[name] = dict(answer=r["answer"], grade=g, returned_keys=keys, returncode=r["returncode"], tool_errors=errors, cli_s=r["cli_s"],
                               time_to_correct_s=r["cli_s"] if passed else None, constrained_calls=constrained,
                               output_tokens=usage["outputTokens"], paired_with_open=paired)
            if timing:
                cases[name]["stream_timing"] = timing
        if (doc["grammar"] == "none") != (counters["constrained_calls"] == 0):
            raise ValueError(f"Requested grammar treatment disagrees with the served calls in {path}")
        if doc.get("answer_required_order", False) and counters["required_order_calls"] != counters["constrained_calls"]:
            raise ValueError(f"Required field ordering did not reach every constrained request in {path}")
        arms[path.name] = dict(grammar=doc["grammar"], counts=dict(counters), cli_s=round(total_s, 4),
                               correct_task_cli_s=round(correct_s, 4), handler_s=round(handler_s, 4),
                               output_tok_per_cli_s=round(counters["tokens"] / total_s, 3), cases=cases)
        arms[path.name]["vs_last"] = paired_scores(doc["runs"], closing, log)
        if previous is not None:
            arms[path.name]["vs_previous"] = paired_scores(previous, doc["runs"], log)
        previous = doc["runs"]
    return arms


def score_edits(reports, log, checkout_path):
    checks = json.loads(checkout_path.read_text())
    reviews = json.loads((reports[0].parent / "edit-completion-reviews.json").read_text())["reviews"]
    opening = json.loads(reports[0].read_text())
    reference = {c["case"]: c for c in opening["runs"]}
    if set(reference) != {"depth_flags", "reuse_pin"} or opening["constrain_tools"]:
        raise ValueError("Expected both original acr tasks as the opening control")
    result = {}
    for path in reports:
        doc = json.loads(path.read_text())
        for key in ("tokens", "max_turns", "max_tool_calls", "fixture_git_date", "pmai", "tool_proxy", "effort", "feedback"):
            if doc[key] != opening[key]:
                raise ValueError(f"Different edit settings in {path}: {key}")
        cases = {}
        for case in doc["runs"]:
            name = case["case"]
            base = reference[name]
            row = grade_case(case, log, doc["tokens"], None, reviews)
            row["source"] = path.name
            if name == "reuse_pin":
                score_checkout(row, case, checks)
            row["graded_s"], _ = graded_times(case, doc["feedback"])
            if row["reviewed_pass"]:
                diagnostic_s = case["controls"]["parent"]["public"]["seconds"] if doc["feedback"] else 0
                row["time_to_correct_s"] = round(row["time_to_correct_s"] + diagnostic_s, 4)
            for attempt, measured in zip(case["attempts"], row["attempts"], strict=True):
                calls = requests_for_attempt(log, attempt) or []
                measured["constrained_calls"] = sum(c.get("grammar") == "native_tags" for c in calls)
                measured["tool_errors"] = [t for t in attempt["tool_records"] if t["error"]]
                before = next((a for a in base["attempts"] if a["stage"] == attempt["stage"]), None)
                if before:
                    measured["vs_open"] = compare((base, before), (case, attempt), (log, log))
            cases[name] = row
        if set(cases) != set(reference):
            raise ValueError(f"Incomplete acr suite in {path}")
        attempts = [a for row in cases.values() for a in row["attempts"]]
        cli_s = sum(c["cli_s"] for c in cases.values())
        tokens = sum(c["output_tokens"] for c in cases.values())
        constrained = sum(a["constrained_calls"] for a in attempts)
        if bool(constrained) != doc["constrain_tools"]:
            raise ValueError(f"The served grammar differs from the acr treatment in {path}")
        result[path.name] = dict(cases=cases, reviewed_fixes=sum(c["reviewed_pass"] for c in cases.values()),
                                 cli_s=round(cli_s, 3), tokens=tokens, output_tok_per_cli_s=round(tokens/cli_s, 3),
                                 constrained_calls=constrained, calls=sum(len(a["calls"]) for a in attempts),
                                 tool_errors=sum(len(a["tool_errors"]) for a in attempts),
                                 completion_reports=dict(Counter(a["completion_report"] for a in attempts)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--server-log", type=Path, required=True)
    p.add_argument("--checkouts", type=Path, help="Grade acr edits with independent checkout variants")
    args = p.parse_args()
    log = server_calls(args.server_log)
    result = score_edits(args.reports, log, args.checkouts) if args.checkouts else score(args.reports, log)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
