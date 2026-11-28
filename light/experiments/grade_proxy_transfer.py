"""Grade tool dispatch, final claims and working-tree fixes across the four live proxy arms."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from compare_agent_replays import compare, server_calls
from grade_tool_budgets import grade_case, read
from grade_tool_source_spans import score_checkout


def score(args):
    folder = args.results
    log = server_calls(args.server_log)
    layouts, checkouts = read(args.layouts), read(args.checkouts)
    reviews = {**read(folder / "edit-completion-reviews.json")["reviews"],
               **read(folder / "shortlist-heldout-claims.json")["reviews"]}
    probes = read(folder / "pmai-proxy-dispatch.json")["runs"][0]["probes"]
    rejected = {probes[k]["error_detail"] for k in ("list", "wrapped_read")}
    result, opening, settings = {}, {}, {}
    for arm in args.arms:
        mode = "off" if arm in ("open", "close") else arm
        acr = "grammar-acr-close.json" if arm == "open" else f"proxy-acr-{arm}.json"
        cases, totals, verdicts = {}, Counter(), Counter()
        for suite, name in (("acr", acr), ("heldout", f"proxy-heldout-{arm}.json")):
            report = read(folder / name)
            if (report["tool_proxy"] != mode or report.get("constrain_tools", False)
                    or report["health"]["draft_depth"] != 7 or report["health"]["generation_defaults"]["chat"]["sampler"] != "native"):
                raise ValueError(f"Unexpected tool mode or inference settings in {name}")
            config_keys = ("tokens", "max_turns", "max_tool_calls", "fixture_git_date", "feedback", "effort") if suite == "acr" else (
                "max_tokens", "turns", "tool_calls", "effort")
            cfg = {k: report[k] for k in config_keys}
            if cfg != settings.setdefault(suite, cfg):
                raise ValueError(f"Task budgets changed for {name}")
            for raw in report["runs"]:
                key = raw["case"]
                base = opening.setdefault(key, raw)
                row = grade_case(raw, log, report.get("tokens", report.get("max_tokens")), None, reviews)
                row["source"] = name
                if key == "reuse_pin":
                    score_checkout(row, raw, checkouts)
                elif key == "initializer":
                    last = raw["attempts"][-1]
                    variant = sha256(last["diff"].encode()).hexdigest() if last["diff"] else "parent"
                    proof = layouts["reports"][name]
                    if (proof["variant"] != variant or proof["frozen_pass"] != last["passed"]
                            or proof["scope_intact"] != last["scope_intact"]):
                        raise ValueError(f"Independent layouts disagree with the submitted formatter in {name}")
                    layout = layouts["variants"][variant]
                    row["failed_layouts"] = [k for k in layouts["layouts"] if layout["checks"][k]["code"]]
                    row["failed_formatter_checks"] = [k for k, v in layout["checks"].items() if v["code"]]
                    row["public_reproduction_passed"] = layout["diagnostic"]["passed"]
                    row["reviewed_pass"] = last["passed"] and last["scope_intact"] and layout["heldout"]
                    if not row["reviewed_pass"]:
                        row["time_to_correct_s"] = None
                if row["time_to_correct_s"] is not None and suite == "acr" and report["feedback"]:
                    row["time_to_correct_s"] += raw["controls"]["parent"]["public"]["seconds"]
                for actual, attempt in zip(raw["attempts"], row["attempts"], strict=True):
                    errors = [t for t in actual["tool_records"] if t.get("error")]
                    attempt["tool_errors"] = errors
                    totals["tool_calls"] += len(actual["tool_records"])
                    totals["tool_errors"] += len(errors)
                    totals["disabled_wrapper_errors"] += sum(t.get("detail") in rejected for t in errors)
                    totals["successful_proxy_calls"] += sum(t["name"] in ("list-tools", "call-tool") and t["error"] is False
                                                           for t in actual["tool_records"])
                    totals["incomplete_tool_results"] += sum(t["error"] is None for t in actual["tool_records"])
                    before = next((t for t in base["attempts"] if t["stage"] == actual["stage"]), None)
                    if before:
                        if actual["stage"] == "first" and actual["prompt"] != before["prompt"]:
                            raise ValueError(f"Initial user request changed for {key} in {name}")
                        attempt["vs_open"] = compare((base, before), (raw, actual), (log, log))
                    verdicts[attempt["completion_report"]] += 1
                cases[key] = row
        if set(cases) != {"depth_flags", "reuse_pin", "initializer", "markdown_fence"}:
            raise ValueError(f"Incomplete transfer workload for {arm}")
        elapsed = sum(r["cli_s"] for r in cases.values())
        tokens = sum(r["output_tokens"] for r in cases.values())
        result[arm] = dict(mode=mode, cases=cases, reviewed_fixes=sum(r["reviewed_pass"] for r in cases.values()),
                           cli_s=round(elapsed, 3), output_tokens=tokens, output_tok_per_cli_s=round(tokens / elapsed, 3),
                           tools=dict(totals), completion_reports=dict(verdicts))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--server-log", type=Path, required=True)
    p.add_argument("--layouts", type=Path, required=True)
    p.add_argument("--checkouts", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--arms", nargs="+", default=["open", "catalog", "exposed", "close"])
    args = p.parse_args()
    if args.arms[0] != "open":
        p.error("Use the actual off opening as the first control")
    args.output.write_text(json.dumps(score(args), indent=2) + "\n")
