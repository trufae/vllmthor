"""Measure first-attempt stop decisions on recorded and live Pocket Mai repairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import compare as compare_attempt, server_calls
from compare_native_trials import after_source_review, filename_capacity, graded_times, terminal_returns_review
from grade_edit_claims import completion_verdict, evidence_key
from patch_benchmark import stop_blank_repair, unchanged_first_attempt


def compare(paths, review):
    rows = []
    for path in paths:
        trial = json.loads(path.read_text())
        terminal_review = terminal_returns_review(path.parent)
        for task in trial["runs"]:
            attempts = task["attempts"]
            if len(attempts) != 2:
                continue
            first, repair = attempts
            if [first["stage"], repair["stage"]] != ["first", "repair"]:
                raise ValueError(f"Unexpected retry order in {path}")
            if not unchanged_first_attempt(first) or not repair["usage"].get("callCount", 0):
                continue
            capacity = filename_capacity([task], review) if task.get("task") == "recursive_output" else None
            if "diagnostic" in repair:
                public_passed = repair["diagnostic"]["passed"]
            else:
                public_passed = repair["tests"]["public"]["code"] == 0
            tokens = first["usage"]["outputTokens"]
            reviewed = int(repair["passed"])
            if "task" in task:
                reviewed = after_source_review([task], review, reviewed, terminal_review)
            rows.append(dict(report=path.name, task=task.get("task", task.get("case")), parent=task["parent"],
                             first_tokens=tokens, blank=stop_blank_repair(first), filename_capacity=capacity,
                             repair_s=repair["cli_s"], repair_tokens=repair["usage"]["outputTokens"],
                             repair_changed=bool(repair["diff"]), repair_public_passed=public_passed,
                             repair_passed=repair["passed"], after_source_review=reviewed))
    gates = {}
    for name, selected in (("no_edit", rows),
                           ("no_edit_2048", [r for r in rows if r["first_tokens"] >= 2048]),
                           ("no_edit_blank", [r for r in rows if r["blank"]])):
        gates[name] = dict(repairs=len(selected), passing_repairs=sum(r["repair_passed"] for r in selected),
                           reviewed_passing_repairs=sum(r["after_source_review"] == 1 for r in selected),
                           awaiting_review=sum(r["after_source_review"] is None for r in selected),
                           partial_public_passes=sum(r["repair_public_passed"] and not r["repair_passed"] for r in selected),
                           filename_short=sum(r["filename_capacity"] == "short_by_one" for r in selected),
                           filename_pending=sum(r["filename_capacity"] == "pending" for r in selected),
                           measured_cli_s=round(sum(r["repair_s"] for r in selected), 4),
                           provider_output_tokens=sum(r["repair_tokens"] for r in selected))
    return dict(reports=[path.name for path in paths], gates=gates, cases=rows)


def live_comparison(prefixes, log_path, review):
    folder = prefixes[0].parent
    claims = json.loads((folder / "edit-completion-reviews.json").read_text())["reviews"]
    terminal = terminal_returns_review(folder)
    log = server_calls(log_path)
    arms = {}
    shared = {}
    controls = {}
    for label, prefix in zip(("open", "stop", "close"), prefixes, strict=True):
        cases = {}
        counts = Counter()
        for suite, names in (("patch", ("terminal_flags", "generated_escapes")), ("acr", ("reuse_pin",))):
            report = json.loads(prefix.with_name(f"{prefix.name}-{suite}.json").read_text())
            if report["stop_blank_repair"] != (label == "stop"):
                raise ValueError(f"Unexpected retry policy for {prefix}")
            settings = {k: v for k, v in report.items() if k not in
                        ("health", "runs", "target_graph_ms", "stop_blank_repair")}
            health = report["health"]
            settings["engine"] = {k: health.get(k) for k in
                                  ("model", "revision", "draft_depth", "draft_vocab", "draft_sampling",
                                   "adaptive_depth_window", "draft_vocab_refresh", "generation_defaults")}
            if settings != controls.setdefault(suite, settings):
                raise ValueError(f"Engine or Pocket Mai settings changed for {suite} in {prefix}")
            for case in report["runs"]:
                name = case.get("task") or case["case"]
                if name not in names:
                    continue
                attempts = case["attempts"]
                if name in cases or not attempts or attempts[0]["stage"] != "first":
                    raise ValueError(f"Invalid case or attempt order for {name} in {prefix}")
                first = attempts[0]
                eligible = stop_blank_repair(first)
                skipped = bool(case.get("repair_skipped"))
                if skipped and (label != "stop" or not eligible or len(attempts) != 1):
                    raise ValueError(f"Invalid recorded skip on {name}")
                shared.setdefault(name, {})[label] = (case, first)
                verdicts = [completion_verdict(a, evidence_key(case, a), claims) for a in attempts]
                counts.update(verdicts)
                functional = int(any(a["passed"] for a in attempts))
                reviewed = after_source_review([case], review, functional, terminal) if suite == "patch" else functional
                elapsed, first_pass = graded_times(case, report.get("feedback"))
                cases[name] = dict(first_pass=first["passed"], functional=bool(functional), reviewed=reviewed,
                                   eligible=eligible, skipped=skipped, attempts=len(attempts), completion_reports=verdicts,
                                   timeouts=sum(a["returncode"] == 124 for a in attempts),
                                   cli_s=round(sum(a["cli_s"] for a in attempts), 4), graded_s=elapsed,
                                   seconds_to_reviewed_fix=first_pass if reviewed else None,
                                   output_tokens=sum(a["usage"]["outputTokens"] for a in attempts))
            if not set(names).issubset(cases):
                raise ValueError(f"Incomplete {suite} for {prefix}")
        elapsed = sum(c["cli_s"] for c in cases.values())
        tokens = sum(c["output_tokens"] for c in cases.values())
        fixes = [c["reviewed"] for c in cases.values()]
        arms[label] = dict(cases=cases, reviewed_fixes=sum(fixes) if None not in fixes else None,
                           skips=sum(c["skipped"] for c in cases.values()), cli_s=round(elapsed, 4),
                           timeouts=sum(c["timeouts"] for c in cases.values()),
                           graded_s=round(sum(c["graded_s"] for c in cases.values()), 4),
                           output_tokens=tokens, tokens_per_cli_s=round(tokens / elapsed, 3),
                           completion_reports=dict(counts))
    comparisons = {}
    for name, trials in shared.items():
        comparisons[name] = {}
        for left, right in (("open", "stop"), ("stop", "close"), ("open", "close")):
            row = compare_attempt(trials[left], trials[right], (log, log))
            if not row["same_user_prompt"] or "traced_requests" not in row:
                raise ValueError(f"Missing matched user prompt or request trace on {name}")
            fields = ("same_prompt_ids", "same_output_ids", "same_cached_counts", "same_answer", "same_diff",
                      "first_token_difference", "matched_prefix_cost")
            pair = {key: row[key] for key in fields}
            pair["opening_calls"] = [trace[0] for trace in row["traced_requests"]]
            comparisons[name][f"{left}-{right}"] = pair
    return dict(prefixes=[p.name for p in prefixes], settings=controls, arms=arms,
                first_attempt_comparisons=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="*")
    p.add_argument("--live-prefixes", nargs=3, type=Path, metavar=("OPEN", "STOP", "CLOSE"))
    p.add_argument("--server-log", type=Path, help="Single traced server used for all three live arms")
    p.add_argument("--review", type=Path, default=Path(__file__).parent / "results/recursive-filename-capacity-review.json")
    args = p.parse_args()
    if bool(args.reports) == bool(args.live_prefixes) or bool(args.server_log) != bool(args.live_prefixes):
        p.error("Supply recorded reports or three live prefixes with their shared server log")
    if len(set(path.name for path in args.reports)) != len(args.reports):
        p.error("Each recorded trial must appear once")
    review = json.loads(args.review.read_text())
    result = (live_comparison(args.live_prefixes, args.server_log, review) if args.live_prefixes
              else compare(sorted(args.reports), review))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
