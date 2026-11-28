"""Grade Pocket Mai's reasoning and output-budget sweep against the actual server calls and edits."""

import argparse
from collections import Counter
import json
from pathlib import Path

from check_escape_branches import checked_variant
from compare_agent_replays import compare, requests_for_attempt, server_calls
from compare_native_trials import after_source_review, terminal_returns_review
from grade_tool_budgets import grade_case, read
from grade_tool_source_spans import score_checkout
from patch_benchmark import PATCH_REVIEW


def calls_at_cap(log, cap):
    calls, ends = log
    selected, positions = [], {}
    for identifier, stop in ends.items():
        call = calls[stop-1]
        if int(call["max_tokens"]) == cap:
            selected.append(call)
            positions[identifier] = len(selected)
    return selected, positions


def grade_reports(paths, log, folder, escapes, checkouts, *, compare_tool_limits=False, compare_reminders=False):
    reviews = read(folder / "edit-completion-reviews.json")["reviews"]
    filenames = read(folder / "recursive-filename-capacity-review.json")
    terminal = terminal_returns_review(folder)
    baseline, setups, arms, filtered = {}, {}, {}, {}
    ordinal = {id(call): i for i, call in enumerate(log[0])}
    for path in paths:
        report = read(path)
        health = report["health"]
        if health["draft_depth"] != 7 or health["generation_defaults"]["chat"]["sampler"] != "native":
            raise ValueError(f"Unexpected inference engine for {path}")
        sdb = "diagnose_first" in report
        if sdb:
            if compare_tool_limits:
                raise ValueError("The tool-limit comparison expects the two acr tasks")
            cap = report["max_tokens"]
            settings = [report[k] for k in ("diagnose_first", "timeout", "turns", "tool_calls", "stop_blank_repair")]
            expected = {"generated_escapes"} if compare_reminders else {"recursive_output", "terminal_flags", "generated_escapes"}
        else:
            cap = report["tokens"]
            settings = [report[k] for k in ("feedback", "fixture_git_date", "edit")]
            settings.extend((report.get("stop_blank_repair", False),
                             report.get("timeout"), report.get("tool_proxy", "off")))
            if compare_tool_limits:
                settings.extend((report["effort"], cap))
            else:
                settings.extend((report["max_turns"], report["max_tool_calls"]))
            expected = {"depth_flags", "reuse_pin"}
        policy = report.get("patch_review", "none")
        tool_limit = report["tool_calls" if sdb else "max_tool_calls"]
        if compare_reminders:
            if policy not in ("none", "call-limit", "reserve-call") or (sdb and not escapes):
                raise ValueError(f"Unexpected reminder or missing independent escape checks for {path}")
            settings.extend((report["effort"], cap, health["revision"]))
        else:
            settings.append(policy)
        if not settings[0] or settings != setups.setdefault(sdb, settings):
            raise ValueError(f"Changed task settings for {path}")
        if cap not in filtered:
            filtered[cap] = calls_at_cap(log, cap)
        cap_log = filtered[cap]
        cases, counts, claims, causes = {}, Counter(), Counter(), Counter()
        for case in report["runs"]:
            name = case.get("task") or case["case"]
            row = grade_case(case, cap_log, cap, None, reviews)
            row["source"] = path.name
            initial = case["upfront_diagnostic_s"] if sdb else case["controls"]["parent"]["public"]["seconds"]
            elapsed = initial
            row["graded_s"] = initial + sum(a["graded_wall_s"] for a in case["attempts"])
            original, control_log = baseline.setdefault(name, (case, cap_log))
            reminder = PATCH_REVIEW[policy].format(tool_calls=tool_limit) if compare_reminders else ""
            if original["attempts"][0]["prompt"] + reminder != case["attempts"][0]["prompt"]:
                raise ValueError(f"Initial task input changed for {name} in {path}")
            if name == "reuse_pin":
                if not checkouts:
                    raise ValueError("Provide independent checkout regression results for the acr runs")
                score_checkout(row, case, checkouts)
            for raw, attempt in zip(case["attempts"], row["attempts"], strict=True):
                if compare_reminders:
                    if not raw["prompt"].endswith(reminder):
                        raise ValueError("The actual attempt prompt omitted the selected reminder")
                    records = raw["tool_records"]
                    attempt["patch_calls"] = [dict(slot=i, error=t["error"]) for i, t in enumerate(records, 1)
                                              if t["name"] == "files_patch"]
                    attempt["tool_calls_used"] = len(records)
                    attempt["changed_tree"] = bool(raw["diff"])
                elapsed += raw["graded_wall_s"]
                control = next((a for a in original["attempts"] if a["stage"] == raw["stage"]), None)
                if control is not None:
                    attempt["vs_open"] = compare((original, control), (case, raw), (control_log, cap_log))
                measured = requests_for_attempt(cap_log, raw)
                if measured:
                    span = log[0][ordinal[id(measured[0])]:ordinal[id(measured[-1])]+1]
                    others = [c for c in span if int(c["max_tokens"]) != cap]
                    attempt["interleaved_other_caps"] = [dict(max_tokens=int(c["max_tokens"]), handler_s=float(c["handler_s"]))
                                                        for c in others]
                    counts["interleaved_other_calls"] += len(others)
                if name == "reuse_pin":
                    reviewed = raw["passed"] and not attempt.get("failed_checkouts", [])
                elif sdb:
                    reviewed = after_source_review([dict(case, attempts=[raw])], filenames, int(raw["passed"]), terminal)
                    if name == "generated_escapes" and raw is case["attempts"][-1] and escapes:
                        _, passed, total = checked_variant(path.name, raw["diff"], escapes)
                        attempt["escape_checks"] = dict(passed=passed, total=total)
                        reviewed = reviewed and sum(passed.values()) == total
                else:
                    reviewed = raw["passed"]
                attempt["reviewed_pass"] = None if reviewed is None else bool(reviewed)
                attempt["through_grade_s"] = round(elapsed, 4)
                note = reviews.get(attempt["evidence_key"], {})
                if note.get("note"):
                    attempt["review_note"] = note["note"]
                if reviewed:
                    attempt["original_cause"] = note.get("original_cause", "unreviewed")
                    causes[attempt["original_cause"]] += 1
                claims[attempt["completion_report"]] += 1
                counts["tool_errors"] += sum(t.get("error") is True for t in raw["tool_records"])
                counts["model_calls"] += len(attempt["calls"])
                counts["length_stops"] += sum(c["finish"] == "length" for c in attempt["calls"])
                counts["timeouts"] += attempt["timed_out"]
                counts["unmatched_ledgers"] += not attempt["ledger_complete"]
            grades = [a["reviewed_pass"] for a in row["attempts"]]
            row["reviewed_pass"] = True if any(grades) else None if None in grades else False
            row["time_to_correct_s"] = next((a["through_grade_s"] for a in row["attempts"] if a["reviewed_pass"]), None)
            cases[name] = row
        if set(cases) != expected or len(report["runs"]) != len(expected):
            raise ValueError(f"Incomplete edit suite in {path}")
        total = sum(c["cli_s"] for c in cases.values())
        tokens = sum(c["output_tokens"] for c in cases.values())
        arms[path.name] = dict(cases=cases, effort=report["effort"], max_tokens=cap, counts=dict(counts),
                               first_fixes=sum(c["attempts"][0]["reviewed_pass"] is True for c in cases.values()),
                               eventual_fixes=sum(c["reviewed_pass"] is True for c in cases.values()),
                               pending_fix_grades=sum(c["reviewed_pass"] is None for c in cases.values()),
                               cli_s=round(total, 4), output_tokens=tokens, output_tok_per_cli_s=round(tokens/total, 3),
                               through_grade_s=round(sum(c["graded_s"] for c in cases.values()), 4),
                               completion_reports=dict(claims), original_cause_on_reviewed_fixes=dict(causes))
        if compare_reminders:
            arms[path.name]["reminder"] = policy
        if compare_tool_limits:
            arms[path.name].update(max_turns=report["max_turns"], max_tool_calls=report["max_tool_calls"])
    return arms


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--server-log", type=Path, required=True)
    p.add_argument("--escapes", type=Path)
    p.add_argument("--checkouts", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compare-reminders", action="store_true", help="Vary only last-call guidance on sdb escaping or the two acr edits, starting with an unmodified control")
    mode.add_argument("--compare-tool-limits", action="store_true", help="Vary the acr turn and tool limits at fixed effort and token cap")
    args = p.parse_args()
    arms = grade_reports(args.reports, server_calls(args.server_log), args.results,
                         read(args.escapes) if args.escapes else None, read(args.checkouts) if args.checkouts else None,
                         compare_tool_limits=args.compare_tool_limits, compare_reminders=args.compare_reminders)
    args.output.write_text(json.dumps(arms, indent=2) + "\n")
