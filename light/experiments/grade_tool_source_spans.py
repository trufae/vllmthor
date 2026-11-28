"""Grade the paired in-request source verifiers on actual serial Pocket Mai edits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from check_escape_branches import checked_variant
from compare_agent_replays import first_token_difference, matched_prefix_cost, requests_for_attempt, server_calls
from grade_edit_claims import completion_verdict, evidence_key
from grade_tool_budgets import heldout_cases, read
from pmai_shortlist_repair_benchmark import benchmark_payloads, first_difference, live_repair_cost, recorded_trace


ARMS = (("32-open", 32, None), ("32-copy", 32, "mixed"), ("64-copy", 64, "mixed"),
        ("64-full", 64, "full"), ("64-copy-close", 64, "mixed"), ("64-control", 64, None),
        ("32-close", 32, None))
READ_ARMS = (("reads-open", 64, "mixed"), ("reads", 64, "reads"), ("reads-files", 64, "files"),
             ("reads-close", 64, "mixed"))
METRICS = ("source_offers", "source_tool_offers", "source_tool_proposed", "source_tool_matched",
           "source_tool_offers_16", "source_tool_matched_16", "source_write_s", "source_index_s",
           "source_read_ranges", "source_read_tokens", "source_read_prepare_s", "source_read_offers",
           "source_read_proposed", "source_read_matched")


def verify(health, width, policy):
    if (health.get("source_verify_width") != width or bool(health.get("source_tool_spans")) != bool(policy)
            or bool(health.get("source_tool_reads")) != (policy in ("reads", "files"))
            or bool(health.get("source_tool_files")) != (policy == "files")
            or (policy and health.get("source_tool_min_width", 16) != (width if policy == "full" else 16))
            or health.get("draft_code_rows") != 4096 or health.get("draft_depth") != 7
            or health["generation_defaults"]["chat"]["sampler"] != "in_request"):
        raise ValueError("Expected a matched in-request engine and tool-argument policy")


def score_checkout(row, raw, checks):
    by_stage = {r["stage"]: r for r in checks["attempts"] if r["report"] == row["source"]}
    elapsed = 0.0
    correct = None
    for attempt, measured in zip(raw["attempts"], row["attempts"], strict=True):
        elapsed += measured["graded_wall_s"]
        if measured["stage"] != attempt["stage"]:
            raise ValueError("Checkout stages differ from their Pocket Mai records")
        if not attempt["usage"]["callCount"]:
            continue
        key = hashlib.sha256(attempt["diff"].encode()).hexdigest() if attempt["diff"] else "parent"
        check = by_stage[attempt["stage"]]
        if check["variant"] != key or check["intact"] != attempt["intact"]:
            raise ValueError("Independent checkout tests belong to a different edit")
        variant = checks["variants"][key]
        failed = [k for k, v in variant["checks"].items() if not v["passed"]]
        measured.update(checkout_passes=variant["passed"], failed_checkouts=failed)
        if measured["grade"] and not failed and correct is None:
            correct = round(elapsed, 3)
    row.update(reviewed_pass=correct is not None, time_to_correct_s=correct)


def first_patch_traces(report, log_path, log):
    selected = {}
    for case in report["runs"]:
        attempt = case["attempts"][0]
        records = attempt["tool_records"]
        calls = requests_for_attempt(log, attempt)
        if (len(calls or []) < 2 or len(records) < 2 or records[0]["name"] != "files_read" or records[0]["error"]
                or records[1]["name"] != "files_patch" or any(c["finish_reason"] != "tool_calls" for c in calls[:2])
                or calls[1]["prompt_sha256"] not in report["health"]["trace_extra_prompt_ids"]):
            continue
        stop = log[1][attempt["last_completion_id"]]
        rid = list(log[1])[stop-len(calls)+1]
        selected[rid] = case["case"], calls[1]
    payloads = benchmark_payloads(log_path, selected)
    return {name: recorded_trace(payloads[rid], call, 2) for rid, (name, call) in selected.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--layouts", type=Path, help="Independent aHolyC layout checks for these launches")
    p.add_argument("--branches", type=Path, help="Independent sdb helper checks including partial edits")
    p.add_argument("--checkouts", type=Path, help="Isolated acr checkout tests for all measured variants")
    p.add_argument("--arms", nargs="+", choices=[name for name, _, _ in (*ARMS, *READ_ARMS)],
                   help="Grade completed launches while the other fixtures are still running")
    args = p.parse_args()
    folder = args.results
    layouts = read(args.layouts or folder / "tool-spans-heldout-layouts.json")
    branches = read(args.branches) if args.branches else None
    checkouts = read(args.checkouts) if args.checkouts else None
    reviews = {**read(folder / "shortlist-heldout-claims.json")["reviews"],
               **read(folder / "edit-completion-reviews.json")["reviews"]}
    variants, traces, live_calls = {}, {}, {}
    patch_traces = {}
    arms = ARMS if args.arms is None else [entry for entry in (*ARMS, *READ_ARMS) if entry[0] in args.arms]
    for arm, width, policy in arms:
        prefix = "tool-spans-" + arm
        for suite in ("edits", "acr"):
            verify(read(folder / f"native-{prefix}-{suite}.json")["health"], width, policy)
        log = server_calls(args.logs / (prefix + "-server.log"))
        cases = heldout_cases(folder, prefix, log, 4096, None, layouts, reviews)
        if checkouts:
            raw, = [r for r in read(folder / cases["reuse_pin"]["source"])["runs"] if r["case"] == "reuse_pin"]
            score_checkout(cases["reuse_pin"], raw, checkouts)
        attempts = [a for c in cases.values() for a in c["attempts"]]
        calls = [r for a in attempts for r in a["calls"]]
        stats = [r["source_counters"] for r in calls if "source_counters" in r]
        if not stats or any("source_counters" not in r for r in calls if r["method"] in ("native_tool", "native_text")):
            raise ValueError(f"Missing observed verifier statistics for {arm}")
        sums = {key: sum(s.get(key, 0) for s in stats) for key in METRICS}
        if not policy and sums["source_tool_offers"]:
            raise ValueError("A control attempted to copy within a tool")
        if policy == "full" and sums["source_tool_proposed"] != width * sums["source_tool_offers"]:
            raise ValueError("A full-width tool trial issued a shorter offer")
        if policy in ("reads", "files") and any("source_read_ranges" not in s for s in stats):
            raise ValueError("Missing read-index measurements for the read-range verifier")
        tokens = sum(c["output_tokens"] for c in cases.values())
        elapsed = sum(c["cli_s"] for c in cases.values())
        variants[arm] = dict(cases=cases, reviewed_fixes=sum(c["reviewed_pass"] for c in cases.values()),
                             completion_reports=dict(Counter(a["completion_report"] for a in attempts)),
                             cli_s=round(elapsed, 3), output_tokens=tokens, tokens_per_cli_s=round(tokens/elapsed, 3),
                             measured_calls=len(calls), calls_with_source_metrics=len(stats), counters=sums, repair={})
        health = read(folder / f"{prefix}-after.json")
        verify(health, width, policy)
        if arm.startswith("reads") and health.get("trace_extra_prompt_ids"):
            raw = read(folder / f"native-{prefix}-edits.json")
            patch_traces[arm] = first_patch_traces(raw, args.logs / (prefix + "-server.log"), log)
        if policy and health.get("trace_extra_prompt_ids"):
            path = folder / f"{prefix}-heldout-native-probes.json"
            heldout = read(path)
            checked = {}
            for name in ("initializer", "markdown_fence"):
                calls = [c for a in cases[name]["attempts"] for c in a["calls"]]
                for call, sample in zip(calls, heldout[name], strict=True):
                    if any(call[k] != sample[k] for k in ("prompt_sha256", "output_sha256")):
                        raise ValueError("Independent native probes belong to a different model request")
                    if call["prompt_sha256"] in health["trace_extra_prompt_ids"]:
                        probe = sample["native"]
                        if probe["cached_tokens"] != call["cached_tokens"] or probe["output_sha256"] != call["output_sha256"]:
                            raise ValueError("Independent probe source does not match the observed edit")
                        checked.setdefault(name, []).append(dict(provider_call=sample["provider_call"],
                            positions=len(probe["probes"]), matches=sum(p["match"] for p in probe["probes"])))
            variants[arm]["heldout_native_probes"] = dict(source=path.name, cases=checked)
        replay_ms = health["target_graph_ms"]
        if not replay_ms or any(rows not in (8, 17, width + 1) for rows, _ in replay_ms):
            raise ValueError("Expected timings for the configured target graphs")
        costs = {}
        for rows in (8, 17, width + 1):
            samples = [ms for n, ms in replay_ms if n == rows]
            costs[rows] = dict(samples=len(samples), median_ms=median(samples) if samples else None)
        variants[arm]["target_graphs"] = costs
        for condition in ("cold", "shared"):
            path = folder / f"{prefix}-{condition}-sdb.json"
            report = read(path)
            verify(report["health"], width, policy)
            a = report["raw"]["attempts"][-1]
            key = evidence_key(report["raw"], a)
            row = dict(condition_met=report["condition_met"], passed=a["passed"], cli_s=a["cli_s"],
                       graded_wall_s=a["graded_wall_s"], ledger_output_tokens=a["usage"]["outputTokens"],
                       completion_report=completion_verdict(a, key, reviews), evidence_key=key)
            variants[arm]["repair"][condition] = row
            if branches:
                _, passes, total = checked_variant(path.name, a["diff"], branches)
                solved = a["passed"] and a["scope_intact"] and sum(passes.values()) == total
                row.update(helper_passes=passes, helper_total=total, reviewed_fix=solved,
                           time_to_correct_s=a["graded_wall_s"] if solved else None)
            if row["condition_met"]:
                t = report["trace"]
                if t["cached_tokens"] != (7680 if condition == "shared" else 0):
                    raise ValueError("Controlled repair cache misses its requested condition")
                traces[arm, condition] = t
                live_calls[arm, condition] = [log[0][log[1][r["id"]]-1] for r in report["history"]["live_calls"]]
                row.update(first_live_tokens=len(t["output"]), first_handler_s=t["handler_s"],
                           first_counters=t["source_counters"], cached_tokens=t["cached_tokens"],
                           **live_repair_cost(report, log))
                if policy == "full":
                    stats = t["source_counters"]
                    if stats["source_tool_proposed"] != width * stats["source_tool_offers"]:
                        raise ValueError("The controlled full-width repair issued a shorter offer")
                if policy:
                    path = folder / f"{prefix}-{condition}-native-probes.json"
                    probe = read(path)
                    if (not probe["condition_met"] or probe["cached_tokens"] != t["cached_tokens"]
                            or probe["output_sha256"] != t["output_sha256"]):
                        raise ValueError("Native boundary probes belong to a different continuation")
                    row["native_probes"] = dict(source=path.name, positions=len(probe["probes"]),
                                                matches=sum(p["match"] for p in probe["probes"]))
                    for source, observed in zip(report["history"].get("traced_followups", []),
                                                probe.get("followups", []), strict=True):
                        fields = ("provider_call", "prompt_sha256", "output_sha256", "cached_tokens")
                        if any(source[k] != observed[k] for k in fields):
                            raise ValueError("Follow-up probes belong to another model request")
                        row["native_probes"].setdefault("followups", []).append(dict(
                            provider_call=source["provider_call"], positions=len(observed["probes"]),
                            matches=sum(p["match"] for p in observed["probes"])))
    for arm, width, _ in arms:
        base = "64-copy" if arm in ("64-full", "64-copy-close") else ("32-open" if width == 32 else "64-control")
        if arm.startswith("reads"):
            base = "reads-open"
            if arm != base and base in patch_traces:
                patches = variants[arm]["patch_call_vs_open"] = {}
                for case, b in patch_traces.get(arm, {}).items():
                    a = patch_traces[base].get(case)
                    if a and (a["prompt_sha256"], a["cached_tokens"]) == (b["prompt_sha256"], b["cached_tokens"]):
                        patches[case] = dict(prompt=a["prompt_sha256"], cached=a["cached_tokens"],
                            output_tokens=[len(a["output"]), len(b["output"])],
                            handler_s=[a["handler_s"], b["handler_s"]], first_output_difference=first_difference(a, b))
        for condition, row in variants[arm]["repair"].items():
            a, b = traces.get((base, condition)), traces.get((arm, condition))
            if a and b:
                if a["prompt_sha256"] != b["prompt_sha256"]:
                    raise ValueError("The two repairs did not receive identical input tokens")
                row["first_output_difference"] = first_difference(a, b)
                if arm != base:
                    left, right = live_calls[base, condition], live_calls[arm, condition]
                    row.update(first_differing_request=first_token_difference(left, right),
                               identical_prefix_cost=matched_prefix_cost(left, right))
    args.output.write_text(json.dumps(variants, indent=2) + "\n")


if __name__ == "__main__":
    main()
