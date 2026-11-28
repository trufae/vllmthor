"""Grade the matched fixed and conditional Pocket Mai budget runs from their saved requests."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls
from grade_edit_claims import completion_verdict, evidence_key
from pmai_shortlist_repair_benchmark import first_difference


def read(path):
    return json.loads(path.read_text())


def grade_case(case, log, hard, soft, reviews):
    attempts = []
    elapsed = 0
    correct_s = None
    for attempt in case["attempts"]:
        group = requests_for_attempt(log, attempt)
        if group is None and attempt["returncode"] != 124:
            raise ValueError("A completed Pocket Mai attempt has no authoritative request ledger")
        observed = []
        for request in group or []:
            native = request["method"] in ("native_tool", "native_text")
            req_cap = int(request["max_tokens"])
            limit = request.get("tool_soft_limit")
            if (req_cap != (hard if native or soft is None else soft)
                    or (int(limit) if limit is not None else None) != soft):
                raise ValueError(f"Provider budget differs from the requested treatment: {request}")
            tokens = int(request["completion_tokens"])
            reasoning = request["reasoning_tokens"]
            observed.append(dict(method=request["method"], cap=req_cap, soft=soft, tokens=tokens,
                                 reasoning_tokens=int(reasoning) if reasoning != "None" else None,
                                 beyond_2048=max(0, tokens-2048), finish=request["finish_reason"],
                                 prompt_sha256=request["prompt_sha256"], output_sha256=request["output_sha256"],
                                 cached_tokens=int(request["cached_tokens"]), handler_s=float(request["handler_s"])))
            if "answer_s" in request:
                observed[-1]["answer_s"] = float(request["answer_s"])
            if "source_counters" in request:
                observed[-1]["source_counters"] = request["source_counters"]
        tool_calls = [r for r in observed if r["finish"] == "tool_calls"]
        results_aligned = group is not None and len(tool_calls) == len(attempt["tool_records"])
        if results_aligned:
            for request, result in zip(tool_calls, attempt["tool_records"], strict=True):
                request.update(tool_name=result["name"], tool_error=result["error"])
        elapsed += attempt["graded_wall_s"]
        if attempt["passed"] and correct_s is None:
            correct_s = round(elapsed, 3)
        review_key = evidence_key(case, attempt)
        attempts.append(dict(stage=attempt["stage"], grade=attempt["passed"], cli_s=attempt["cli_s"],
                             evidence_key=review_key, completion_report=completion_verdict(attempt, review_key, reviews),
                             graded_wall_s=attempt["graded_wall_s"], timed_out=attempt["returncode"] == 124,
                             tokens=attempt["usage"]["outputTokens"], ledger_complete=group is not None,
                             tool_results_aligned=results_aligned, calls=observed))
    return dict(first_pass=attempts[0]["grade"], functional_pass=any(a["grade"] for a in attempts),
                reviewed_pass=any(a["grade"] for a in attempts), time_to_correct_s=correct_s,
                attempts=attempts, cli_s=round(sum(a["cli_s"] for a in attempts), 3),
                graded_s=round(elapsed, 3), output_tokens=sum(a["tokens"] for a in attempts))


def heldout_cases(results, prefix, log, hard, soft, layouts, reviews):
    cases = {}
    for suite in ("edits", "acr"):
        source = results / f"native-{prefix}-{suite}.json"
        report = read(source)
        if report["health"].get("draft_code_rows") != 4096 or report["health"]["draft_depth"] != 7:
            raise ValueError("Budget comparison changed the inference configuration")
        for case in report["runs"]:
            if case["case"] in cases:
                raise ValueError("Repeated held-out edit")
            row = grade_case(case, log, hard, soft, reviews)
            if case["case"] == "initializer":
                review = layouts["reports"][source.name]
                if review["frozen_pass"] != row["functional_pass"]:
                    raise ValueError("Held-out test verdict differs from source review")
                row["reviewed_pass"] = row["functional_pass"] and layouts["variants"][review["variant"]]["heldout"]
                if not row["reviewed_pass"]:
                    row["time_to_correct_s"] = None
            cases[case["case"]] = dict(source=source.name, **row)
    if set(cases) != {"initializer", "markdown_fence", "reuse_pin"}:
        raise ValueError("Expected three distinct held-out edits")
    return cases


def grade(results, logs):
    layouts = read(results / "tool-budget-heldout-layouts.json")
    reviews = {**read(results / "shortlist-heldout-claims.json")["reviews"],
               **read(results / "edit-completion-reviews.json")["reviews"]}
    variants = {}
    reference = None
    for name in ("open", "hard", "conditional", "close"):
        prefix = "tool-budget-" + name
        hard = 4096 if name in ("hard", "conditional") else 2048
        soft = 2048 if name == "conditional" else None
        log = server_calls(logs / (prefix + "-server.log"))
        cases = heldout_cases(results, prefix, log, hard, soft, layouts, reviews)
        sdb = read(results / (prefix + "-sdb.json"))
        live = sdb["history"]["live_calls"]
        trace = sdb["trace"]
        if (not sdb["condition_met"] or trace["cached_tokens"] != 7680 or trace["provider_call"] != 4
                or live[0]["max_tokens"] != hard or sdb["history"].get("first_live_tool_soft_limit") != soft):
            raise ValueError("The sdb comparison did not reach its intended request and budget")
        if reference is None:
            reference = trace
        if trace["prompt_sha256"] != reference["prompt_sha256"]:
            raise ValueError("The sdb repair did not receive the same input tokens")
        repair = sdb["raw"]["attempts"][-1]
        observed = [req for c in cases.values() for a in c["attempts"] for req in a["calls"]]
        tokens = sum(c["output_tokens"] for c in cases.values())
        seconds = sum(c["cli_s"] for c in cases.values())
        variants[name] = dict(hard=hard, soft=soft, cases=cases,
                              reviewed_fixes=sum(c["reviewed_pass"] for c in cases.values()),
                              cli_s=round(seconds, 3), output_tokens=tokens, tokens_per_cli_s=round(tokens/seconds, 3),
                              calls_over_2048=sum(req["beyond_2048"] > 0 for req in observed),
                              tokens_beyond_2048=sum(req["beyond_2048"] for req in observed),
                              completed_tools_over_2048=sum(req["beyond_2048"] > 0 and req["finish"] == "tool_calls"
                                                            for req in observed),
                              tool_errors_over_2048=sum(req["beyond_2048"] > 0 and req.get("tool_error") is True
                                                        for req in observed),
                              completion_reports=dict(Counter(a["completion_report"] for c in cases.values()
                                                              for a in c["attempts"])),
                              missing_ledgers=sum(not a["ledger_complete"] for c in cases.values() for a in c["attempts"]),
                              sdb_tuning=dict(source=prefix+"-sdb.json", cached_tokens=trace["cached_tokens"],
                                              first_live_tokens=len(trace["output"]), first_finish=live[0]["finish_reason"],
                                              first_output_difference=first_difference(reference, trace),
                                              live_calls=len(live), live_tokens=sum(c["output_tokens"] for c in live),
                                              cli_s=repair["cli_s"], graded_s=repair["graded_wall_s"], passed=repair["passed"]))
    boundary_path = results / "tool-budget-conditional-before-marker-sdb.json"
    boundary = read(boundary_path)
    trace = boundary["trace"]
    if (not boundary["condition_met"] or trace["prompt_sha256"] != reference["prompt_sha256"]
            or trace["cached_tokens"] != 7680 or boundary["history"]["first_live_tool_soft_limit"] != 2007):
        raise ValueError("The before-marker control did not reach the intended repair")
    live = boundary["history"]["live_calls"]
    repair = boundary["raw"]["attempts"][-1]
    return dict(variants=variants, before_marker=dict(source=boundary_path.name, first_live_tokens=len(trace["output"]),
                first_finish=live[0]["finish_reason"], first_output_difference=first_difference(reference, trace),
                live_calls=len(live), live_tokens=sum(c["output_tokens"] for c in live),
                cli_s=repair["cli_s"], graded_s=repair["graded_wall_s"], passed=repair["passed"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--logs", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(grade(args.results, args.logs), indent=2) + "\n")
