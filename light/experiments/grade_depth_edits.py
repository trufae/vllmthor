"""Score Pocket Mai transfer edits on the depth and target-adapter experiments."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import server_calls
from grade_depth_channels import grade as grade_channels
from grade_depth_repairs import ARMS, verify_engine
from grade_tool_budgets import grade_case, read


def grade_arm(folder, logs, arm, layouts, reviews, *, series="heldout-depth"):
    label = f"{series}-{arm}"
    path = folder / f"native-{label}-edits.json"
    doc = read(path)
    verify_engine(doc["health"], "ratio119" if arm == "combined" else arm)
    if series == "target-transfer":
        adapter = doc["health"].get("target_adapter")
        if arm in ("initial", "shrunk", "combined"):
            weights = "initial" if arm == "combined" else arm
            rank, cap = (4, 1.5) if weights == "initial" else (8, 0.75)
            if (not adapter or (adapter["weights"], adapter["rank"], adapter["cap"], adapter["rows"]) !=
                    (f"target-{weights}.safetensors", rank, cap, 245) or
                    adapter["revision"] != doc["health"]["revision"] or adapter["probe"]["maximum_logit_change"] <= 0):
                raise ValueError(f"Unexpected target head in {path}")
        elif adapter:
            raise ValueError(f"Stock transfer arm has an active adapter in {path}")
    if (doc["max_tokens"], doc["turns"], doc["tool_calls"], doc["effort"]) != (2048, 7, 6, "low"):
        raise ValueError(f"Unexpected Pocket Mai budget for {path}")
    log = server_calls(logs / f"{label}-server.log")
    cases = {}
    for case in doc["runs"]:
        row = grade_case(case, log, 2048, None, reviews)
        if case["case"] == "initializer":
            layout = layouts["reports"][path.name]
            if layout["frozen_pass"] != row["functional_pass"]:
                raise ValueError(f"Formatter review is for a different submission in {path}")
            row["reviewed_pass"] = row["functional_pass"] and layouts["variants"][layout["variant"]]["heldout"]
            if not row["reviewed_pass"]:
                row["time_to_correct_s"] = None
        cases[case["case"]] = row
    if set(cases) != {"initializer", "markdown_fence"}:
        raise ValueError("Both independent edits must finish before grading")
    seconds = sum(r["cli_s"] for r in cases.values())
    tokens = sum(r["output_tokens"] for r in cases.values())
    verdicts = Counter(a["completion_report"] for r in cases.values() for a in r["attempts"])
    result = dict(source=path.name, cases=cases, reviewed=sum(r["reviewed_pass"] for r in cases.values()),
                  cli_s=round(seconds, 3), graded_s=round(sum(r["graded_s"] for r in cases.values()), 3),
                  output_tokens=tokens, tok_per_cli_s=round(tokens/seconds, 3), completion_reports=verdicts)
    if series == "target-transfer":
        result.update(first_project_passes=sum(r["first_pass"] for r in cases.values()),
                      first_reviewed_fixes=sum(r["first_pass"] and r["reviewed_pass"] for r in cases.values()),
                      timed_out_attempts=sum(a["timed_out"] for r in cases.values() for a in r["attempts"]))
    if arm in ("timed", "ratio119"):
        counts = grade_channels(log, [path])["phases"]
        result["native_depth_phases"] = counts
        tool = counts.get("tool", {}).get("widths", {})
        wide, short = tool.get("7", {}), tool.get("4", {})
        ceiling = 3 * short.get("saturated", 0)
        result["tool_widths"] = dict(short_blocks=short.get("blocks", 0), wide_blocks=wide.get("blocks", 0),
                                     saturated_short_blocks=short.get("saturated", 0),
                                     extra_tokens_at_same_starts_upper_bound=ceiling,
                                     upper_bound_per_output_token=round(ceiling/tokens, 4) if tokens else None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--series", choices=("heldout-depth", "target-transfer"), default="heldout-depth")
    p.add_argument("--arms", nargs="+")
    args = p.parse_args()
    default = ARMS if args.series == "heldout-depth" else ("open", "initial", "shrunk", "close")
    valid = default if args.series == "heldout-depth" else (*default, "combined")
    arms = args.arms or default
    if set(arms) - set(valid):
        p.error(f"choose arms from {', '.join(valid)}")
    layouts_name = "heldout-depth-layouts.json" if args.series == "heldout-depth" else "target-adapter-transfer-layouts.json"
    layouts = read(args.results / layouts_name)
    reviews = {**read(args.results / "shortlist-heldout-claims.json")["reviews"],
               **read(args.results / "edit-completion-reviews.json")["reviews"]}
    scores = {arm: grade_arm(args.results, args.logs, arm, layouts, reviews, series=args.series) for arm in arms}
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
