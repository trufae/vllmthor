"""Grade real edits while varying the absolute path Pocket Mai sends in its prompt."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import compare, requests_for_attempt, server_calls
from compare_native_trials import after_source_review
from grade_tool_budgets import grade_case, read


ORDERS = {"path-fixed": "aba", "path-rolling": "bab", "path-fixed-close": "a"}
SUITES = {"sdb": "recursive_output", "acr": "depth_flags"}


def grade(results, logs, labels):
    reviews = read(results / "edit-completion-reviews.json")["reviews"]
    filename_review = read(results / "recursive-filename-capacity-review.json")
    rows, pairs, previous = {}, [], {}
    for label in labels:
        log = server_calls(logs / (label+"-server.log"))
        for number, lane in enumerate(ORDERS[label], 1):
            group = f"{label}-{number}-{lane}"
            cases = {}
            for suite, name in SUITES.items():
                path = results / f"{group}-{suite}.json"
                doc = read(path)
                case, = doc["runs"]
                health = doc["health"]
                if (case.get("task", case.get("case")) != name or health["draft_depth"] != 7
                        or health["generation_defaults"]["chat"]["sampler"] != "native" or not health["trace_chat_ids"]):
                    raise ValueError(f"Unexpected real task or serving settings in {path}")
                cwd = Path(case["working_directory"])
                if cwd.parents[1].name != "workspace-"+lane:
                    raise ValueError(f"Checkout path differs from its reported condition in {path}")
                cap = doc.get("max_tokens", doc.get("tokens"))
                row = grade_case(case, log, cap, None, reviews)
                start = case["upfront_diagnostic_s"] if suite == "sdb" else case["controls"]["parent"]["public"]["seconds"]
                elapsed = start
                for current, measured in zip(case["attempts"], row["attempts"], strict=True):
                    if not measured["ledger_complete"] or not measured["tool_results_aligned"]:
                        raise ValueError(f"Missing model or tool records for {path} {current['stage']}")
                    elapsed += current["graded_wall_s"]
                    passed = current["passed"]
                    if suite == "sdb":
                        passed = after_source_review([dict(case, attempts=[current])], filename_review, int(passed))
                    if passed is None or measured["completion_report"] == "unreviewed":
                        raise ValueError(f"Review the submitted change and its answer for {path} {current['stage']}")
                    measured.update(reviewed_pass=bool(passed), through_grade_s=round(elapsed, 4))
                first = requests_for_attempt(log, case["attempts"][0])[0]
                row.update(cwd=str(cwd), input_sha256=first["prompt_sha256"], first_cached=int(first["cached_tokens"]),
                           first_tokens=int(first["prompt_tokens"]), first_output_sha256=first["output_sha256"],
                           first_reviewed_pass=row["attempts"][0]["reviewed_pass"],
                           reviewed_pass=any(a["reviewed_pass"] for a in row["attempts"]),
                           time_to_correct_s=next((a["through_grade_s"] for a in row["attempts"] if a["reviewed_pass"]), None))
                if not row["input_sha256"] or not row["first_output_sha256"]:
                    raise ValueError("Opening token ID traces are required")
                for earlier, old_case, old_log in previous.get(name, []):
                    if old_case["parent"] != case["parent"] or old_case["fix"] != case["fix"]:
                        raise ValueError("Repository revisions differ across the comparison")
                    a, b = old_case["attempts"][0], case["attempts"][0]
                    if a["prompt"] != b["prompt"]:
                        raise ValueError("The initial user instructions changed")
                    comparison = compare((old_case, a), (case, b), (old_log, log), compare_paths=True)
                    pairs.append(dict(task=name, runs=[earlier,group], same_path=old_case["working_directory"]==str(cwd),
                                      first_attempt=comparison))
                previous.setdefault(name, []).append((group, case, log))
                cases[name] = row
            elapsed = sum(r["cli_s"] for r in cases.values())
            tokens = sum(r["output_tokens"] for r in cases.values())
            claims = Counter(a["completion_report"] for r in cases.values() for a in r["attempts"])
            rows[group] = dict(cases=cases, first_reviewed=sum(r["first_reviewed_pass"] for r in cases.values()),
                               reviewed=sum(r["reviewed_pass"] for r in cases.values()),
                               cli_s=round(elapsed, 3), output_tokens=tokens, output_tok_per_cli_s=round(tokens/elapsed, 3),
                               claims=dict(claims))
    return dict(runs=rows, opening_attempt_pairs=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--launches", nargs="+", choices=ORDERS, default=list(ORDERS))
    args = p.parse_args()
    result = grade(args.results, args.logs, args.launches)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
