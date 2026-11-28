"""Compare Pocket Mai's pre-turn budget estimates with the real rendered Inkling requests."""

import argparse
import json
from pathlib import Path


def compare(folder):
    windows = json.loads((folder / "session-window-native-comparison.json").read_text())
    results = {}
    for name, run in windows["runs"].items():
        if run["window"] not in (16384, 32768):
            continue
        source = json.loads((folder / name).read_text())
        decisions = [e["value"] for e in source["reductions"] if e["kind"] == "context.decision"]
        calls = run["model_calls"]
        if run["reductions"] or run["summary_requests"] or not run["complete"]:
            raise ValueError("Token estimates require the unchanged, uncompressed acting requests")
        rows = []
        prior_error = None
        for estimate, call in zip(decisions, calls, strict=True):
            if estimate["reason"] != "below-threshold" or call["summary"] or estimate["window"] != run["window"]:
                raise ValueError("The acting model did not receive the estimated full request")
            projected = estimate["estimatedInputTokens"]
            actual = call["prompt_tokens"]
            row = dict(prompt=call["prompt"], estimated=projected, actual=actual, underestimate=actual-projected,
                       max_output=call["max_tokens"], actual_with_reserve=actual+call["max_tokens"],
                       client_input_budget=estimate["inputBudget"])
            if prior_error is not None:
                row["with_previous_error"] = projected+prior_error
                row["residual_after_previous_error"] = actual-row["with_previous_error"]
            prior_error = actual-projected
            rows.append(row)
        results[name] = rows
    unique = {}
    for rows in results.values():
        for row in rows:
            key = row["prompt"]
            verdict = {k:row[k] for k in ("estimated","actual","max_output")}
            if unique.setdefault(key, verdict) != verdict:
                raise ValueError("Inconsistent estimates for the same rendered input")
    return dict(reports=results, unique_prompts=len(unique))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = p.parse_args()
    args.output.write_text(json.dumps(compare(args.results), indent=2)+"\n")
