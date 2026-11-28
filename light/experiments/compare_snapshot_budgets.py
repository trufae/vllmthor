"""Compare the four per-request output budgets on the same two sdb revisions."""

import argparse
import json
from pathlib import Path


def compare(paths):
    arms = {}
    reference = None
    selected = None
    for name, cap, path in zip(("opening", "768", "1536", "closing"), (384, 768, 1536, 384), paths, strict=True):
        report = json.loads(path.read_bytes())
        if (report["output_tokens_per_request"] != cap or report["layout"] != "rebuild"
                or report["attention_kv"] != "bf16" or report["target_adapter"] is not None
                or set(report["cases"]) != {"7168"}):
            raise ValueError(f"Unexpected snapshot treatment in {path}")
        stages = report["cases"]["7168"]
        if set(stages) != {"cold", "warm", "edited", "edited-warm"} or not all(
                r["matches_captured_ids"] for r in stages.values()):
            raise ValueError(f"Snapshot inputs or stages differ in {path}")
        engine = report["engine"]
        if (engine["draft_depth"], engine["draft_vocab"], engine["draft_sampling"]) != (7, 32768, "greedy"):
            raise ValueError(f"Expected the fixed seven-proposal engine in {path}")
        identity = (report["client"], report["model"], engine, {k: r["first_prompt_sha256"] for k, r in stages.items()})
        if reference is None:
            reference = identity
        elif reference != identity:
            raise ValueError(f"Client, engine or opening token IDs changed in {path}")
        rows = stages.values()
        seconds = sum(r["cli_s"] for r in rows)
        tokens = sum(r["output_tokens"] for r in rows)
        first = stages["cold"]["grade"]["passed"] and stages["edited"]["grade"]["passed"]
        if first and selected is None and name in ("768", "1536"):
            selected = cap
        arms[name] = dict(source=path.name, budget=cap,
                          stages_passed=[k for k, r in stages.items() if r["grade"]["passed"]],
                          correct_fields=sum(len(r["grade"]["correct"]) for r in rows),
                          wrong_fields=sum(len(r["grade"]["wrong"]) for r in rows),
                          omitted_fields=sum(len(r["grade"]["omitted"]) for r in rows),
                          stale_fields=sum(len(r["stale"]) for r in rows),
                          format_errors=sum(not r["grade"]["format_ok"] for r in rows),
                          provider_calls=sum(r["provider_calls"] for r in rows),
                          length_stops=sum(q["finish_reason"] == "length" for r in rows for q in r["requests"]),
                          tool_calls=sum(len(r["tool_calls"]) for r in rows),
                          tool_errors=sum(r["tool_errors"] for r in rows), cli_s=round(seconds, 3),
                          output_tokens=tokens, output_tok_per_cli_s=round(tokens / seconds, 2))
    if any({"cold", "edited"}.issubset(arms[k]["stages_passed"]) for k in ("opening", "closing")):
        selected = 384
    return dict(arms=arms, smallest_budget_passing_both_first_revision_queries=selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs=4, help="Opening 384, 768, 1536, closing 384")
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.reports), indent=2) + "\n")
