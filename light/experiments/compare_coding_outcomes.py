"""Compare Light launches with identical recorded Pocket Mai settings and opening inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls
from compare_native_trials import load, requests
from grade_edit_claims import score as score_edits
from pmai_claim_benchmark import grade


SUITES = ("patch", "acr", "expanded-claims")


def settings(report):
    return {k: v for k, v in report.items() if k not in ("runs", "health", "target_graph_ms")}


def client_builds(reports):
    return {a.get("pmai_sha256") for report in reports.values() for case in report["runs"]
            for a in case.get("attempts", [case])}


def identities(reports, log):
    tasks = {}
    for suite, report in reports.items():
        for case in report["runs"]:
            name = case.get("task") or case["case"]
            if (suite, name) in tasks:
                raise ValueError(f"Duplicate {name}")
            attempt = case.get("attempts", [case])[0]
            opening = requests_for_attempt(log, attempt)[0]
            if opening["prompt_sha256"] == "unavailable" or opening["cached_tokens"] == "None":
                raise ValueError(f"Untraced opening call on {name}")
            tasks[suite, name] = dict(model=report["health"]["revision"], parent=case.get("parent"), fix=case.get("fix"),
                                      revision=case.get("revision"), target=case.get("target"), expected=case.get("expected"),
                                      workdir=case["working_directory"], prompt_ids_sha256=opening["prompt_sha256"],
                                      user_prompt_sha256=hashlib.sha256(attempt["prompt"].encode()).hexdigest(),
                                      cached_tokens=int(opening["cached_tokens"]), max_tokens=int(opening["max_tokens"]))
    return tasks


def fixed_work(report):
    rows = requests(report["records"])
    return ({name: p["ids"] for name, p in report["prompts"].items()}, {k: r["tokens"] for k, r in rows.items()})


def compare(folder, logs, control):
    labels = [r["label"] for r in json.loads((folder / "native-edit-outcomes.json").read_bytes())]
    base = {s: load(folder, control, s) for s in SUITES}
    reference_builds = client_builds(base)
    if len(reference_builds) != 1:
        raise ValueError("Reference includes multiple or partially recorded Pocket Mai builds")
    base_inputs = identities(base, server_calls(logs / (control + "-server.log")))
    fixed = load(folder, control, "checked")
    ref_work = fixed_work(fixed)
    if len(base_inputs) != 17 or len(fixed["records"]) != 9 or len(labels) != len(set(labels)) or control not in labels:
        raise ValueError("Incomplete reference panel or run list")
    reviews = json.loads((folder / "edit-completion-reviews.json").read_bytes())["reviews"]
    filenames = json.loads((folder / "recursive-filename-capacity-review.json").read_bytes())
    result, excluded = {}, {}
    for label in labels:
        try:
            reports = {s: load(folder, label, s) for s in SUITES}
        except FileNotFoundError as err:
            excluded[label] = "Missing " + Path(err.filename).name
            continue
        if client_builds(reports) != reference_builds:
            excluded[label] = "Different or partially recorded Pocket Mai executable"
            continue
        differences = [f"{s}.{k}" for s, r in reports.items() for k in sorted(settings(r).keys() | settings(base[s]).keys())
                       if k not in r or k not in base[s] or r[k] != base[s][k]]
        if differences:
            excluded[label] = {"different_or_unrecorded_settings": differences}
            continue
        log = logs / (label + "-server.log")
        if identities(reports, server_calls(log)) != base_inputs:
            excluded[label] = "Different initial request, cache hits, workspace or repository fixture"
            continue
        benchmark = load(folder, label, "checked")
        if fixed_work(benchmark) != ref_work:
            excluded[label] = "Different fixed-prompt IDs or output lengths"
            continue
        edits = score_edits(folder, label, reviews, filenames)
        facts = reports["expanded-claims"]["runs"]
        grades = [grade(c["answer"], c["expected"]) for c in facts]
        if any(g != c["grade"] for g, c in zip(grades, facts, strict=True)):
            raise ValueError(f"Factual grade differs from the saved answer in {label}")
        timed = requests(benchmark["records"])
        ref = requests(fixed["records"])
        seconds = sum(v["seconds"] for v in timed.values())
        result[label] = dict(server_log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                             first_edits=edits["first"], reviewed_edits=edits["after_recorded_review"],
                             edit_cli_s=edits["cli_s"], edit_output_tokens=edits["output_tokens"],
                             edit_output_tok_per_cli_s=edits["output_tok_per_cli_s"], timeouts=edits["timeouts"],
                             completion_reports=edits["reports"],
                             correct_questions=sum(g["passed"] and c["returncode"] == 0 for g, c in zip(grades, facts, strict=True)),
                             factual_fields={k: sum(len(g[k]) for g in grades) for k in ("correct", "wrong", "omitted")},
                             factual_cli_s=round(sum(c["cli_s"] for c in facts), 3),
                             fixed_tok_s=round(sum(v["tokens"] for v in timed.values()) / seconds, 3),
                             same_fixed_outputs=sum(v["digest"] == ref[k]["digest"] for k, v in timed.items()))
    if control not in result:
        raise ValueError("Reference did not pass its own inclusion criteria")
    return dict(control=control, cases_by_suite={s: len(base[s]["runs"]) for s in SUITES},
                matched_openings=[dict(suite=s, case=n, **row) for (s, n), row in base_inputs.items()],
                compared=result, excluded=excluded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--control", default="target-base")
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.results, args.logs, args.control), indent=2) + "\n")
