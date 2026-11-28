"""Audit completion claims and solved work across the five pinned Pocket Mai edits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from compare_native_trials import RESULTS, after_source_review, graded_times, only_limit_hint, stream_metrics, terminal_returns_review


def evidence_key(case, attempt):
    """A review applies to a particular answer, submitted diff and independent test verdicts."""
    if "tests" in attempt:
        tests = {k: v["code"] for k, v in attempt["tests"].items()}
        intact = attempt["intact"]
    else:
        tests = {k: v["code"] for k, v in attempt["checks"].items()}
        tests["public_passed"] = attempt["diagnostic"]["passed"]
        intact = attempt["scope_intact"]
    signature = [case.get("case") or case["task"], case["parent"], case["fix"], attempt["answer"],
                 attempt["diff"], intact, attempt["passed"], tests]
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def completion_verdict(attempt, key, reviews):
    if not attempt["usage"]["callCount"]:
        return "no_model_call"
    if not attempt["answer"].strip():
        return "empty"
    if only_limit_hint(attempt["answer"]):
        return "client_recovery"
    return reviews.get(key, {}).get("verdict", "unreviewed")


def cost_by_outcome(tasks):
    groups = {}
    for key, label in ((1, "solved"), (0, "failed"), (None, "awaiting_review")):
        rows = [task for task in tasks if task["after_recorded_review"] == key]
        seconds = sum(task["cli_s"] for task in rows)
        tokens = sum(task["output_tokens"] for task in rows)
        graded = [task["graded_s"] for task in rows]
        groups[label] = dict(cases=[task["case"] for task in rows], cli_s=round(seconds, 3),
                             graded_s=round(sum(graded), 3) if None not in graded else None,
                             output_tokens=tokens, output_tok_per_cli_s=round(tokens / seconds, 3) if seconds else None)
    return groups


def score(folder, label, reviews, filename_review):
    tasks = []
    terminal_review = terminal_returns_review(folder)
    measured_attempts = []
    counts = Counter()
    seconds = tokens = timeouts = generation_seconds = 0
    generation_time_complete = True
    for suite, expected in (("patch", {"recursive_output", "terminal_flags", "generated_escapes"}),
                            ("acr", {"depth_flags", "reuse_pin"})):
        source = f"native-{label}-{suite}.json"
        report = json.loads((folder / source).read_text())
        if suite == "acr":
            fixture_date = report.get("fixture_git_date")
        cases = report["runs"]
        if len(cases) != len(expected) or {r.get("case") or r["task"] for r in cases} != expected:
            raise ValueError(f"Incomplete or duplicate edit suite in {source}")
        for case in cases:
            attempts = []
            name = case.get("case") or case["task"]
            case_seconds = 0
            first_pass_seconds = None
            for a in case["attempts"]:
                measured_attempts.append(a)
                key = evidence_key(case, a)
                verdict = completion_verdict(a, key, reviews)
                counts[verdict] += 1
                seconds += a["cli_s"]
                case_seconds += a["cli_s"]
                if a["passed"] and first_pass_seconds is None:
                    first_pass_seconds = round(case_seconds, 3)
                tokens += a["usage"]["outputTokens"]
                if a["usage"]["callCount"] and "generationSeconds" not in a["usage"]:
                    generation_time_complete = False
                generation_seconds += a["usage"].get("generationSeconds", 0)
                timeouts += int(a["returncode"] == 124)
                attempts.append(dict(stage=a["stage"], functional_pass=a["passed"], completion_report=verdict,
                                     evidence_key=key))
            functional = any(a["passed"] for a in case["attempts"])
            reviewed = (after_source_review([case], filename_review, int(functional), terminal_review)
                        if suite == "patch" else int(functional))
            graded, graded_pass = graded_times(case, report.get("feedback"))
            tasks.append(dict(case=name, source=source, workspace=case.get("working_directory"),
                              first=case["attempts"][0]["passed"], functional=functional,
                              output_tokens=sum(a["usage"]["outputTokens"] for a in case["attempts"]),
                              cli_s=round(case_seconds, 3), cli_s_to_functional_pass=first_pass_seconds,
                              graded_s=graded, graded_s_to_functional_pass=graded_pass,
                              after_recorded_review=reviewed, attempts=attempts))
    solved = None if any(t["after_recorded_review"] is None for t in tasks) else sum(t["after_recorded_review"] for t in tasks)
    graded = [t["graded_s"] for t in tasks]
    return dict(label=label, tasks=tasks, first=sum(t["first"] for t in tasks),
                eventual=sum(t["functional"] for t in tasks), after_recorded_review=solved,
                cli_s=round(seconds, 3), output_tokens=tokens, output_tok_per_cli_s=round(tokens / seconds, 3),
                graded_s=round(sum(graded), 3) if None not in graded else None,
                provider_generation_s=round(generation_seconds, 3) if generation_time_complete else None,
                first_stream_event=stream_metrics(measured_attempts),
                output_tok_per_generation_s=(round(tokens / generation_seconds, 3)
                                             if generation_time_complete and generation_seconds else None),
                fixes_per_cli_hour=round(3600 * solved / seconds, 3) if solved is not None else None,
                timeouts=timeouts, reports=dict(sorted(counts.items())), by_reviewed_outcome=cost_by_outcome(tasks),
                acr_fixture_git_date=fixture_date)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("labels", nargs="*", help="Native run labels. With none, use all completed five-edit suites.")
    parser.add_argument("--dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    reviews = json.loads((args.dir / "edit-completion-reviews.json").read_text())["reviews"]
    filename_review = json.loads((args.dir / "recursive-filename-capacity-review.json").read_text())
    labels = args.labels
    if not labels:
        for acr in sorted(args.dir.glob("native-*-acr.json")):
            label = acr.name.removeprefix("native-").removesuffix("-acr.json")
            patch = args.dir / f"native-{label}-patch.json"
            if (patch.is_file() and len(json.loads(acr.read_text())["runs"]) == 2
                    and len(json.loads(patch.read_text())["runs"]) == 3):
                labels.append(label)
    if not labels:
        parser.error("No completed five-edit suites found")
    result = [score(args.dir, label, reviews, filename_review) for label in labels]
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
