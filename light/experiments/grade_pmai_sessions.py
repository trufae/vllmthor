"""Compare factual grades, stale answers and summary cost on matched resumed Pocket Mai chats."""

import argparse
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls
from pmai_session_context_benchmark import account_turn, grade_answer


def summary_operations(events, calls):
    summaries = iter(c for c in calls if c["summary"])
    operations = {}
    for event in events:
        if event.get("purpose") != "working-context":
            continue
        op = event.get("operationID")
        if event["kind"] == "model.response":
            call = next(summaries, None)
            if not op or not call or call["finish"] != event["value"]["stopReason"]:
                raise ValueError("Client and server disagree on a compaction response")
            operations.setdefault(op, {"calls": []})["calls"].append(call)
        elif event["kind"] == "context.reduction" and op in operations:
            operations[op]["outcome"] = event["value"]["outcome"]
    if next(summaries, None) is not None:
        raise ValueError("A server summary call has no client response")
    result = []
    for op, item in operations.items():
        steps = item["calls"]
        stops = [step["finish"] for step in steps]
        cutoff = next((i + 1 for i in range(1, len(stops)) if stops[i - 1:i + 1] == ["length", "length"]), None)
        rest = steps[cutoff:] if cutoff is not None else []
        result.append(dict(operation_id=op, outcome=item["outcome"], stops=stops,
                           two_consecutive_cutoffs_after_call=cutoff, subsequent_calls=len(rest),
                           subsequent_output_tokens=sum(c["output_tokens"] for c in rest),
                           subsequent_handler_s=round(sum(c["handler_s"] for c in rest), 4)))
    return result


def cutoff_audit(rows):
    """Evaluate the proposed two-cutoff rule against the client's eventual outcome."""
    by_repo = {}
    for name, row in rows.items():
        audit = by_repo.setdefault(row["repo"], {})
        for op in row.get("summary_operations", []):
            outcome = op.get("outcome") or "unreported"
            trigger = op["two_consecutive_cutoffs_after_call"] is not None
            group = audit.setdefault("two_cutoffs" if trigger else "no_two_cutoffs", {})
            matches = group.setdefault(outcome, [])
            matches.append(dict(run=name, operation=op["operation_id"], subsequent_calls=op["subsequent_calls"],
                                subsequent_tokens=op["subsequent_output_tokens"],
                                subsequent_handler_s=op["subsequent_handler_s"]))
    return by_repo


def compare_fallbacks(rows):
    results = {}
    for name, row in rows.items():
        if not row["reductions"] or any(r["outcome"] != "failed" for r in row["reductions"]):
            continue
        acting = [c for c in row.get("model_calls", []) if not c["summary"]]
        if not acting:
            continue
        controls = {}
        for control, other in rows.items():
            if other["repo"] != row["repo"] or other["strategy"] != "cache" or other["reductions"]:
                continue
            calls = other.get("model_calls", [])
            if calls:
                controls[control] = {
                    field: [c[field] for c in acting] == [c[field] for c in calls]
                    for field in ("prompt", "output", "cached_tokens")
                }
        if controls:
            results[name] = dict(acting_calls=len(acting), control_matches=controls,
                                 largest_prompt_with_output_reserve=max(c["prompt_tokens"] + c["max_tokens"] for c in acting),
                                 server_window=row["server_window"])
    return results


def compare(paths, log, *, compare_windows=False):
    cohorts, rows = {}, {}
    for path in paths:
        doc = json.loads(path.read_text())
        if doc.get("provider") != "live Inkling":
            raise ValueError(f"Expected a live resumed conversation in {path}")
        health = doc["health"]
        setup = {k: doc[k] for k in ("repo", "old", "new", "pmai", "earlier_reads", "history_messages",
                                      "expected", "old_values", "window")}
        if compare_windows:
            if (doc["strategy"] != "adaptive" or doc["pin_instruction"] or doc.get("short_brief")
                    or doc.get("session_menu", "full") != "full"):
                raise ValueError(f"Expected stock adaptive context for the window comparison in {path}")
            setup["pmai_sha256"] = doc["pmai_sha256"]
            del setup["window"]
        setup.update(task=doc["run"]["prompt"], sampler=health["generation_defaults"]["chat"]["sampler"],
                     draft_depth=health["draft_depth"], source_verify_width=health.get("source_verify_width"),
                     source_tool_spans=health.get("source_tool_spans"), draft_code_rows=health.get("draft_code_rows"))
        if setup != cohorts.setdefault(doc["repo"], setup):
            raise ValueError(f"Repository, prompt, earlier reads, engine or budgets changed in {path}")
        cost = account_turn(doc)
        run = doc["run"]
        if cost != doc["accounting"]:
            raise ValueError(f"Client call ledger disagrees with the provider requests in {path}")
        successful_reads = [r for r in run["tool_records"] if not r["error"] and
                            (r.get("requested_name") if r["name"] == "call-tool" else r["name"]) == "files_read_range"]
        catalogs = [r for r in run["tool_records"] if not r["error"] and
                    (r["name"] == "list-tools" or
                     (r["name"] == "call-tool" and r.get("requested_name") in ("list_tools", "list-tools")))]
        row = dict(repo=doc["repo"], window=doc["window"], server_window=health["context"],
                   strategy=doc["strategy"], pin=doc["pin_instruction"],
                   pmai_sha256=doc.get("pmai_sha256"), session_menu=doc.get("session_menu", "full"),
                   constrain_session_tools=doc.get("constrain_session_tools", False),
                   discoveries=len(catalogs), tool_calls=len(run["tool_records"]),
                   short_brief=doc.get("short_brief", False), literal_brief=doc.get("literal_brief", False),
                   cli_s=run["cli_s"], returncode=run["returncode"],
                   reads=len(successful_reads), wrapped_reads=sum(r["name"] == "call-tool" for r in successful_reads),
                   tool_errors=sum(bool(r["error"]) for r in run["tool_records"]),
                   final_answer=run["answer"], input_tokens=run["usage"]["inputTokens"],
                   cached_tokens=run["usage"]["cachedTokens"], output_tokens=run["usage"]["outputTokens"], **cost)
        decisions = [r["value"] for r in doc["reductions"] if r["kind"] == "context.reduction"]
        row["reductions"] = [{k: d[k] for k in ("outcome", "beforeTokens", "afterTokens")} for d in decisions]
        row["summary_stops"] = [r["value"].get("stopReason") for r in doc["reductions"]
                                if r["kind"] == "model.response" and r.get("purpose") == "working-context"]
        if cost["complete"]:
            observed = requests_for_attempt(log, run)
            if observed is None or len(observed) != cost["provider_calls"]:
                raise ValueError(f"The server has no complete matching request ledger for {path}")
            calls = []
            for capture, req in zip(doc["provider_requests"], observed, strict=True):
                if int(req["max_tokens"]) != 768:
                    raise ValueError(f"Output allowance changed in {path}")
                calls.append(dict(summary=capture["summary_prompt"], prompt=req["prompt_sha256"],
                                  prompt_tokens=int(req["prompt_tokens"]), max_tokens=int(req["max_tokens"]),
                                  output=req["output_sha256"], cached_tokens=int(req["cached_tokens"]),
                                  output_tokens=int(req["completion_tokens"]), finish=req["finish_reason"],
                                  handler_s=float(req["handler_s"]), answer_s=float(req["answer_s"])))
            if sum(c["output_tokens"] for c in calls if c["summary"]) != cost["summary_output_tokens"]:
                raise ValueError(f"Summary output accounting differs from the served calls in {path}")
            row["model_calls"] = calls
            if doc.get("constrain_session_tools"):
                offered = [(req, cap) for req, cap in zip(observed, doc["provider_requests"], strict=True)
                           if cap["tools"] and not cap["summary_prompt"]]
                if not offered or any(req.get("grammar") != "native_tags" for req, _ in offered):
                    raise ValueError(f"The requested tool grammar was missing on a model request in {path}")
                row["constrained_calls"] = len(offered)
            row["summary_operations"] = summary_operations(doc["reductions"], calls)
        else:
            row.update(error=run["error"], partial_ledger=True)
        scored = grade_answer(doc)
        if any(k in doc and doc[k] != value for k, value in scored.items()):
            raise ValueError(f"Recorded grade or cost differs from the resumed session in {path}")
        row.update(**scored["grade"], stale=scored["stale_fields"], time_to_correct_s=scored["time_to_correct_s"],
                   output_tok_per_cli_s=scored["output_tok_per_cli_s"])
        rows[path.name] = row
    return dict(cohorts=cohorts, runs=rows, automatic_cutoff_audit=cutoff_audit(rows),
                failed_reduction_vs_exact_history=compare_fallbacks(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--server-log", required=True, type=Path, help="Serial Light launch shared by the listed runs")
    parser.add_argument("--compare-windows", action="store_true", help="Compare different client windows with stock adaptive context")
    args = parser.parse_args()
    result = compare(args.runs, server_calls(args.server_log), compare_windows=args.compare_windows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
