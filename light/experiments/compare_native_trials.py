"""Summarize complete native trials against a shared control from the saved Thor measurements."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median

from pmai_claim_benchmark import grade as grade_claim

RESULTS = Path(__file__).resolve().parent / "results"
LIMIT_HINT = ("The previous response reached its output token limit before producing a tool call or an answer. "
              "No tools from that response were executed. Keep reasoning brief and call the next needed tool "
              "with the available inputs, or answer directly if no tool is needed.")


def only_limit_hint(answer):
    text = " ".join(answer.split())
    return bool(text) and not text.replace(LIMIT_HINT, "").strip()


def load(folder, label, kind):
    return json.loads((folder / f"native-{label}-{kind}.json").read_text())


def time_by_task(records, field="wall_s"):
    return {r["task"]: r["upfront_diagnostic_s"] + sum(a[field] for a in r["attempts"]) for r in records}


def graded_times(case, feedback):
    """Seconds through independent tests, including the initial diagnostic supplied to the agent."""
    if any("graded_wall_s" not in a for a in case["attempts"]):
        return None, None
    if "upfront_diagnostic_s" in case:
        elapsed = case["upfront_diagnostic_s"]
    else:
        elapsed = case["controls"]["parent"]["public"]["seconds"] if feedback else 0
    first_pass = None
    for attempt in case["attempts"]:
        elapsed += attempt["graded_wall_s"]
        if attempt["passed"] and first_pass is None:
            first_pass = elapsed
    return round(elapsed, 4), round(first_pass, 4) if first_pass is not None else None


def passed(records):
    return {r["task"] for r in records if any(a["passed"] for a in r["attempts"])}


def filename_reviews(records, review):
    """Match manual findings only to the same parent and submitted diff."""
    outcomes = []
    for row in records:
        if row["task"] != "recursive_output":
            continue
        for attempt in row["attempts"]:
            if attempt["passed"]:
                digest = hashlib.sha256(attempt["diff"].encode()).hexdigest()
                entry = review.get("reviews", {}).get(digest, {}) if row["parent"] == review.get("parent") else {}
                outcomes.append(entry)
    return outcomes


def filename_capacity(records, review):
    outcomes = [entry.get("capacity", "pending") for entry in filename_reviews(records, review)]
    if not outcomes:
        return "no_test_pass"
    if "sufficient" in outcomes:
        return "sufficient"
    if "pending" in outcomes:
        return "pending"
    if all(result == "short_by_one" for result in outcomes):
        return "short_by_one"
    raise ValueError("Unrecognized filename capacity review outcome")


def terminal_returns_review(folder):
    path = folder / "sdb-terminal-library-returns.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def after_source_review(records, review, test_passes, terminal_review=None):
    entries = filename_reviews(records, review)
    if entries and not any(e.get("capacity") == "sufficient" and not e.get("other_defects") for e in entries):
        if any(not e for e in entries):
            return None
        test_passes -= 1
    terminal = [(row, a) for row in records if row["task"] == "terminal_flags" for a in row["attempts"] if a["passed"]]
    if terminal:
        if terminal_review is None:
            terminal_review = terminal_returns_review(RESULTS)
        returns = []
        for row, attempt in terminal:
            digest = hashlib.sha256(attempt["diff"].encode()).hexdigest()
            entry = terminal_review.get("variants", {}).get(digest, {})
            matched = row["parent"] == terminal_review.get("parent") and row["fix"] == terminal_review.get("upstream")
            returns.append(entry.get("lost_returns") if matched else None)
        if [] not in returns:
            if None in returns:
                return None
            test_passes -= 1
    return test_passes


def percentiles(values):
    ordered = sorted(values)

    def at(q):
        index = q * (len(ordered) - 1)
        lower = int(index)
        return ordered[lower] + (index - lower) * (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower])

    return dict(n=len(values), p50=round(median(ordered), 3), p95=round(at(.95), 3))


def requests(records):
    rows = {(r["prompt"], r["repeat"]): r for r in records}
    if len(rows) != len(records):
        raise ValueError("Duplicate prompt/repetition in a checked replay")
    return rows


def matching_prefix_tokens(baseline, candidate):
    # Older reports saved IDs only for the first repeat. Other repeats may share its digest.
    sequences = {}
    for rows in (baseline, candidate):
        for row in rows.values():
            ids = row.get("token_ids")
            if ids is not None:
                digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                if digest != row["digest"] or len(ids) != row["tokens"]:
                    raise ValueError("Checked replay token IDs disagree with their digest or token count")
                sequences[digest] = ids
    result = {}
    for key, before in sorted(baseline.items()):
        after = candidate[key]
        first, second = before["digest"], after["digest"]
        prefix = None
        if first == second:
            prefix = before["tokens"]
        elif first in sequences and second in sequences:
            prefix = next((i for i, pair in enumerate(zip(sequences[first], sequences[second]))
                           if pair[0] != pair[1]), min(len(sequences[first]), len(sequences[second])))
        result.setdefault(key[0], []).append(prefix)
    return result


def stream_metrics(attempts):
    ledgers = [r["usage"] for r in attempts]
    samples = sum(u.get("firstTokenSampleCount", 0) for u in ledgers)
    if not samples:
        return None
    measured = [u for u in ledgers if "firstTokenSampleCount" in u]
    wait = sum(u.get("firstTokenSecondsTotal", 0) for u in measured)
    return dict(model_calls=sum(u["callCount"] for u in ledgers), first_event_samples=samples,
                mean_first_event_s=round(wait / samples, 3),
                cached_input_tokens=sum(u.get("cachedTokens", 0) for u in measured),
                ledger_calls_with_stream_counters=sum(u["callCount"] for u in measured))


def heldout_results(folder, label):
    reports = {}
    for kind, expected in (("expanded-claims", 12), ("status", 4), ("acr", 2)):
        path = folder / f"native-{label}-{kind}.json"
        if not path.exists():
            continue
        trial = json.loads(path.read_text())
        rows = trial["runs"]
        if len({r["case"] for r in rows}) != len(rows) or len(rows) > expected:
            raise ValueError(f"Unexpected or duplicate {kind} cases in {path}")
        attempts = [a for r in rows for a in r["attempts"]] if kind == "acr" else rows
        total_s = sum(a["cli_s"] for a in attempts)
        tokens = sum(a["usage"]["outputTokens"] for a in attempts)
        grade = dict(cases=len(rows), expected_cases=expected, complete=len(rows) == expected,
                     cli_s=round(total_s, 2), provider_output_tokens=tokens,
                     provider_tok_per_cli_s=round(tokens / total_s, 2) if total_s else None,
                     timeouts=sum(a["returncode"] == 124 for a in attempts), stream=stream_metrics(attempts))
        if kind == "acr":
            tests_s = sum(test["seconds"] for a in attempts for test in a["tests"].values())
            times = [graded_times(r, trial.get("feedback"))[0] for r in rows]
            if trial.get("feedback"):
                tests_s += sum(r["controls"]["parent"]["public"]["seconds"] for r in rows)
            grade.update(first=sum(r["attempts"][0]["passed"] for r in rows),
                         eventual=sum(any(a["passed"] for a in r["attempts"]) for r in rows),
                         cli_plus_test_s=round(total_s + tests_s, 2),
                         graded_s=round(sum(times), 2) if times and None not in times else None)
        else:
            fields = [grade_claim(r["answer"], r["expected"]) for r in rows]
            grade["passed"] = sum(r["grade"]["passed"] for r in rows)
            grade["format_failures"] = sum(not g["format_ok"] for g in fields)
            for field in ("correct", "wrong", "omitted"):
                grade[field] = sum(len(g[field]) for g in fields)
        reports[kind] = grade
    return reports


def summarize(folder, label, base_native, base_patches, base_facts, review=None, terminal_review=None):
    native = load(folder, label, "checked")
    base_requests = requests(base_native["records"])
    rows = requests(native["records"])
    patches = load(folder, label, "patch")["runs"]
    facts = load(folder, label, "claims")["runs"]
    if (len(rows) != 9 or rows.keys() != base_requests.keys() or len(patches) != 3 or len(facts) != 4 or
            len({x["case"] for x in facts}) != 4 or {x["task"] for x in patches} != {x["task"] for x in base_patches}):
        raise ValueError(f"{label} has an incomplete or differently paired suite")
    if {k: p["ids"] for k, p in native["prompts"].items()} != {k: p["ids"] for k, p in base_native["prompts"].items()}:
        raise ValueError(f"{label} has different rendered prompt IDs")
    def patch_inputs(r):
        return r["task"], r["parent"], r["fix"], r["attempts"][0]["prompt"]
    if set(map(patch_inputs, patches)) != set(map(patch_inputs, base_patches)):
        raise ValueError(f"{label} uses different patch revisions or first user messages")
    def factual_inputs(rows):
        return {r["case"]: (r["revision"], r["expected"], r["prompt"]) for r in rows}
    if factual_inputs(facts) != factual_inputs(base_facts):
        raise ValueError(f"{label} uses different factual cases, answers or first user messages")
    per_prompt = {}
    checked_by_prompt = {}
    for name, prompt in native["prompts"].items():
        before = [b for key, b in base_requests.items() if key[0] == name]
        after = [b for key, b in rows.items() if key[0] == name]
        if [b["tokens"] for b in before] != [a["tokens"] for a in after]:
            raise ValueError(f"Unmatched token budget for {name} in {label}")
        per_prompt[name] = (sum(b["seconds"] for b in before), sum(a["seconds"] for a in after))
        elapsed = per_prompt[name][1]
        tokens = sum(a["tokens"] for a in after)
        work = dict(output_tokens=tokens, wall_s=round(elapsed, 4), checked_tok_s=round(tokens / elapsed, 3))
        start, end = prompt.get("draft_counters_before"), prompt.get("draft_counters_after")
        if start is not None and end is not None:
            blocks = end["blocks"] - start["blocks"]
            work.update(verifier_blocks=blocks, wall_ms_per_block=round(1000 * elapsed / blocks, 3) if blocks else None,
                        accepted_by_position=[b-a for a, b in zip(start["accepted_by_position"],
                                                                  end["accepted_by_position"], strict=True)])
            if "depth_blocks" in start:
                work["four_seven_blocks"] = [b-a for a, b in zip(start["depth_blocks"], end["depth_blocks"], strict=True)]
                for counter in ("depth_switches", "initial_four_probes", "periodic_seven_probes"):
                    if counter in start:
                        work[counter] = end[counter] - start[counter]
            if "depth_request_path" in start and native["light"]["generation_defaults"]["generate"]["sampler"] == "native":
                paths = [r["depth_request_path"] for r in after]
                if sum(p["steps"] for p in paths) != sum(work["four_seven_blocks"]):
                    raise ValueError(f"Request depth traces disagree with aggregate counters for {label}/{name}")
                if "adaptive_depth_cost_ratio" in native["light"] and work["initial_four_probes"]:
                    raise ValueError(f"Fixed cost ratio still used a calibration probe in {label}/{name}")
                work["distinct_observed_paths"] = len({p["sha256"] for p in paths})
        checked_by_prompt[name] = work
    # Resample prompt families as units, retaining all repetitions within a selected family.
    # With three fixed families this is a descriptive sensitivity check, not a population estimate.
    speedups = [100 * (sum(b for b, a in trio) / sum(a for b, a in trio) - 1)
                for trio in product(per_prompt.values(), repeat=len(per_prompt))]
    attempts = [a for r in patches for a in r["attempts"]]
    patch_s = time_by_task(patches)
    control_s = time_by_task(base_patches)
    claims = [grade_claim(r["answer"], r["expected"]) for r in facts]
    test_passes = len(passed(patches))
    capacity = filename_capacity(patches, review or {})
    reviewed_passes = None if capacity == "pending" else test_passes - int(capacity == "short_by_one")
    noise_settings = native.get("light", {}).get("draft_noise")
    sampler_evidence = {}
    if noise_settings:
        observation = folder / f"native-{label}-sampler.json"
        sampler_evidence["draft_noise"] = dict(configured=noise_settings,
                                               observed=json.loads(observation.read_text()) if observation.is_file() else None)
    return dict(label=label, checked_tps=round(sum(r["tokens"] for r in rows.values()) / sum(r["seconds"] for r in rows.values()), 3),
                checked_by_prompt=checked_by_prompt,
                equal_output_ids=sum(r["digest"] == base_requests[k]["digest"] for k, r in rows.items()),
                matching_prefix_tokens=matching_prefix_tokens(base_requests, rows),
                fixed_request_s=percentiles([r["seconds"] for r in rows.values()]),
                per_prompt_speedup_pct={name: round(100*(b/a-1), 2) for name, (b,a) in per_prompt.items()},
                resampled_three_prompt_speedup_pct=[round(min(speedups),2),round(max(speedups),2)],
                patch_first=sum(r["attempts"][0]["passed"] for r in patches), patch_eventual=test_passes,
                recursive_filename_capacity=capacity, patch_eventual_after_filename_review=reviewed_passes,
                patch_eventual_after_source_review=after_source_review(patches, review or {}, test_passes, terminal_review),
                patch_s=round(sum(patch_s.values()),2), patch_task_s=percentiles(list(patch_s.values())),
                patch_including_private_tests_s=(round(sum(time_by_task(patches, "graded_wall_s").values()), 2)
                                                 if all("graded_wall_s" in a for a in attempts) else None),
                patch_cli_s=round(sum(a["cli_s"] for a in attempts), 4),
                patch_output_tokens=sum(a["usage"]["outputTokens"] for a in attempts),
                patch_solved_per_hour=round(3600 * test_passes / sum(patch_s.values()), 2),
                common_passing_task_s={k: [round(control_s[k],2),round(patch_s[k],2)] for k in sorted(passed(base_patches) & passed(patches))},
                empty_patch_answers=sum(not a["answer"].strip() for a in attempts),
                patch_answers_only_repeating_limit_hint=sum(only_limit_hint(a["answer"]) for a in attempts),
                output_tokens_on_failing_attempts=sum(a["usage"]["outputTokens"] for a in attempts if not a["passed"]),
                patch_timeouts=sum(a["returncode"] == 124 for a in attempts),
                patch_attempts_without_model_calls=sum(a["usage"]["callCount"] == 0 for a in attempts),
                patch_provider_tok_per_cli_s=round(sum(a["usage"]["outputTokens"] for a in attempts)/sum(a["cli_s"] for a in attempts),2),
                patch_stream=stream_metrics(attempts),
                factual_fields=dict(correct=sum(len(g["correct"]) for g in claims), wrong=sum(len(g["wrong"]) for g in claims),
                                    omitted=sum(len(g["omitted"]) for g in claims)),
                factual_s=round(sum(r["cli_s"] for r in facts),2), factual_passes=sum(r["grade"]["passed"] for r in facts),
                heldout=heldout_results(folder, label), **sampler_evidence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", nargs="+")
    p.add_argument("--control", default="fixed32")
    p.add_argument("--dir", type=Path, default=RESULTS)
    p.add_argument("--output", type=Path)
    p.add_argument("--table", action="store_true", help="Print the matched-engine table for light/doc")
    args = p.parse_args()
    control = load(args.dir, args.control, "checked")
    patches = load(args.dir, args.control, "patch")["runs"]
    facts = load(args.dir, args.control, "claims")["runs"]
    review_file = args.dir / "recursive-filename-capacity-review.json"
    review = json.loads(review_file.read_text()) if review_file.is_file() else {}
    terminal_review = terminal_returns_review(args.dir)
    report = dict(control=args.control, trials=[summarize(args.dir, k, control, patches, facts, review, terminal_review)
                                                for k in args.labels])
    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized)
    if args.table:
        print("| Engine arm | Checked tok/s | Matching outputs / 9 | sdb first / eventual test passes | Eventual after source review | Total sdb s | Test passes/h | Expanded fields correct / wrong / missing |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in report["trials"]:
            label = r["label"]
            facts = r["heldout"].get("expanded-claims")
            fields = f"{facts['correct']} / {facts['wrong']} / {facts['omitted']}" if facts and facts["complete"] else "—"
            reviewed = r["patch_eventual_after_source_review"]
            title = label
            if "draft_noise" in r and not r["draft_noise"]["observed"]:
                title += " (draft temperature unverified)"
            print(f"| [{title}](../results/native-{label}-patch.json) | {r['checked_tps']:.2f} | "
                  f"{r['equal_output_ids']} | {r['patch_first']} / {r['patch_eventual']} | "
                  f"{reviewed if reviewed is not None else 'pending'} | {r['patch_s']:.2f} | {r['patch_solved_per_hour']:.2f} | {fields} |")
    elif not args.output:
        print(serialized, end="")


if __name__ == "__main__":
    main()
