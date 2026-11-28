"""Grade adaptive draft depth on the same warm and cold Pocket Mai repair requests."""

import argparse
import hashlib
import json
from pathlib import Path

from check_escape_branches import checked_variant
from check_tool_source_spans import phases
from compare_agent_replays import first_token_difference, matched_prefix_cost, server_calls
from grade_edit_claims import completion_verdict, evidence_key
from grade_tool_budgets import read
from pmai_shortlist_repair_benchmark import digest, first_difference, live_repair_cost


ARMS = ("open", "timed", "ratio119", "close")


def verify_engine(h, arm):
    adaptive = arm in ("timed", "ratio119")
    if (h["draft_depth"] != 7 or h["draft_vocab"] != 32768 or h["draft_sampling"] != "greedy"
            or h.get("draft_code_rows") or h.get("draft_vocab_refresh")
            or h.get("adaptive_depth_window", 0) != (8 if adaptive else 0)
            or h.get("adaptive_depth_cost_ratio") != (1.19 if arm == "ratio119" else None)
            or h["generation_defaults"]["chat"]["sampler"] != "native"):
        raise ValueError(f"Unexpected native engine settings in {arm}")


def grade_run(doc, path, arm, condition, branches, reviews, explanations, expected, log):
    verify_engine(doc["health"], arm)
    history = doc["history"]
    if doc["plan"]["shared"] != (condition == "shared") or history["first_live_max_tokens"] != 4096:
        raise ValueError(f"Unexpected repair settings in {path}")
    a = doc["raw"]["attempts"][-1]
    variant, counts, total = checked_variant(path.name, a["diff"], branches)
    key = evidence_key(doc["raw"], a)
    answer = a["answer"]
    explanation = explanations.get(hashlib.sha256(answer.encode()).hexdigest())
    if explanation and explanation["answer"] != answer:
        raise ValueError("Explanation review belongs to a different answer")
    reviewed_fix = a["passed"] and a["scope_intact"] and sum(counts.values()) == total
    row = dict(source=path.name, condition_met=doc["condition_met"], cli_s=a["cli_s"], graded_s=a["graded_wall_s"],
               project_pass=a["passed"], scope_intact=a["scope_intact"], helper_passes=counts,
               helper_total=total, reviewed_fix=reviewed_fix,
               time_to_correct_s=a["graded_wall_s"] if reviewed_fix else None,
               diff_sha256=variant if a["diff"] else None, evidence_key=key,
               completion_report=completion_verdict(a, key, reviews), answer=answer,
               explanation=explanation["verdict"] if explanation else ("empty" if not answer.strip() else "unreviewed"))
    if not row["condition_met"]:
        return row, []
    t = doc["trace"]
    first = history["live_calls"][0]
    if (t["provider_call"] != 4 or t["prompt_sha256"] != expected or first["prompt_sha256"] != expected
            or first["prompt_tokens"] != 10084 or first["max_tokens"] != 4096
            or t["cached_tokens"] != (7680 if condition == "shared" else 0) or first["cached_tokens"] != t["cached_tokens"]
            or t["output_sha256"] != digest(t["output"]) or first["output_sha256"] != t["output_sha256"]):
        raise ValueError(f"Matched repair did not reach the recorded request in {path}")
    first_blocks = len(t["block_ends"])
    costs = live_repair_cost(doc, log)
    if arm in ("timed", "ratio119"):
        channels = t["depth_channels"]
        if not channels["aligned"] or channels["matched_tokens"] != len(t["output"]):
            raise ValueError("Controller width counters differ from returned tokens")
        by_phase = channels["phases"]
    else:
        by_phase = {k: {"7": {metric: group[metric] for metric in ("blocks", "tokens", "saturated", "beyond_five")}}
                    for k, group in phases(t).items()}
    row.update(**costs, first_tokens=len(t["output"]), first_blocks=first_blocks, cache_hits=t["cached_tokens"],
               first_tokens_per_block=round(len(t["output"]) / first_blocks, 3), first_phases=by_phase)
    return row, [log[0][log[1][c["id"]] - 1] for c in history["live_calls"]]


def compare_runs(reference, doc, calls):
    base, base_calls = reference
    return dict(first_output_difference=first_difference(base["trace"], doc["trace"]),
                first_differing_request=first_token_difference(base_calls, calls),
                identical_prefix_cost=matched_prefix_cost(base_calls, calls))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--conditions", choices=("cold", "shared"), nargs="+", default=("cold", "shared"))
    args = p.parse_args()
    if "open" not in args.arms:
        p.error("Include the opening fixed-seven control")
    folder = args.results
    branches = read(folder / "depth-repair-branches.json")
    reviews = read(folder / "edit-completion-reviews.json")["reviews"]
    explanations = read(folder / "depth-controller-escape-explanations.json")["unique_answers"]
    expected = read(folder / "sdb-repair-prompt-ids.json")["prompt_sha256"]
    logs = {arm: server_calls(args.logs / f"heldout-depth-{arm}-server.log") for arm in args.arms}
    results = {}
    for cond in args.conditions:
        trials = results[cond] = {}
        reference = {}
        for arm in ARMS:
            if arm not in logs:
                continue
            path = folder / f"depth-repair-{arm}-{cond}.json"
            doc = read(path)
            row, calls = grade_run(doc, path, arm, cond, branches, reviews, explanations, expected, logs[arm])
            trials[arm] = row
            if calls:
                if "open" in reference:
                    row.update(compare_runs(reference["open"], doc, calls))
                if arm == "ratio119" and "timed" in reference:
                    row["compared_with_timed"] = compare_runs(reference["timed"], doc, calls)
                reference[arm] = doc, calls
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
