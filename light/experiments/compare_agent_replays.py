"""Compare visible Pocket Mai work and request-level usage across two serial Light launches."""

import argparse
import ast
import json
from pathlib import Path
import re


TOKENS = {"prompt_tokens": "inputTokens", "completion_tokens": "outputTokens",
          "cached_tokens": "cachedTokens", "reasoning_tokens": "reasoningTokens"}
REQUEST_FIELDS = ("method", "finish_reason", "max_tokens", "tool_soft_limit", "prompt_tokens", "completion_tokens", "reasoning_tokens")


def server_calls(path):
    calls, end = [], {}
    digests = {}
    for line in path.read_text().splitlines():
        match = re.search(r"\bLight (chatcmpl-\w+) (method=.+)", line)
        if match:
            identifier, fields = match.groups()
            if identifier in end:
                raise ValueError(f"Repeated completion ID in {path}: {identifier}")
            request = dict(item.split("=", 1) for item in fields.split())
            request.setdefault("tool_soft_limit", None)
            calls.append(request)
            end[identifier] = len(calls)
        elif "Light sampler chatcmpl-" in line and any(key in line for key in (
                "'source_offers':", "'grammar':", "'answer_required_order':", "'stream_add_s':", "'fitted_span':")):
            identifier, raw = line.split("Light sampler ", 1)[1].split(" ", 1)
            stats = ast.literal_eval(raw)
            call = calls[end[identifier] - 1]
            if "fitted_span" in stats:
                call["fitted"] = stats
            if "source_offers" in stats:
                call["source_counters"] = {k: v for k, v in stats.items() if k.startswith("source_")}
            if "grammar" in stats:
                call["grammar"] = stats["grammar"]
            if stats.get("answer_required_order"):
                call["answer_required_order"] = True
            if "stream_add_s" in stats:
                call["stream_timing"] = {k: v for k, v in stats.items() if k.startswith("stream_")}
        elif "Light token_ids " in line:
            identifier, *fields = line.split("Light token_ids ", 1)[1].split()
            if identifier in digests:
                raise ValueError(f"Repeated token trace in {path}: {identifier}")
            digests[identifier] = dict(item.split("=", 1) for item in fields)
    for identifier, values in digests.items():
        calls[end[identifier] - 1].update(values)
    return calls, end


def requests_for_attempt(log, attempt):
    ledger = attempt["usage"]
    count = ledger["callCount"]
    if not count or ledger.get("estimatedCallCount"):
        return None
    calls, end = log
    stop = end[attempt["last_completion_id"]]
    if stop < count:
        raise ValueError("Incomplete serial request history")
    group = calls[stop-count:stop]
    for field, key in TOKENS.items():
        if key in ledger and sum(int(r[field]) for r in group if r[field] != "None") != ledger[key]:
            raise ValueError(f"Server calls disagree with the Pocket Mai ledger for {key}")
    return group


def load_attempts(prefix, suite):
    path = prefix.with_name(prefix.name + "-" + suite + ".json")
    attempts = {}
    for case in json.loads(path.read_text())["runs"]:
        name = case.get("task") or case["case"]
        for a in case.get("attempts", [case]):
            key = (name, a.get("stage", "answer"))
            if key in attempts:
                raise ValueError(f"Duplicate {key} in {path}")
            attempts[key] = case, a
    return attempts


def tool_evidence(attempt):
    return [{k: v for k, v in r.items() if k != "call_id"} for r in attempt["tool_records"]]


def first_token_difference(first, second):
    """Find the first diverging request in two ordered, fully traced attempts."""
    for number, (left, right) in enumerate(zip(first, second), 1):
        for kind in ("prompt", "output"):
            key = kind + "_sha256"
            if any(r.get(key) in (None, "unavailable") for r in (left, right)):
                return dict(call=number, kind="untraced_" + kind)
            if left[key] != right[key]:
                return dict(call=number, kind=kind, cached_tokens=[left["cached_tokens"], right["cached_tokens"]])
    if len(first) != len(second):
        return dict(call=min(len(first), len(second)) + 1, kind="extra_request")
    return None


def matched_prefix_cost(first, second):
    """Time the common request prefix with identical IDs, cache counts and request settings."""
    elapsed = [0.0, 0.0]
    calls = tokens = 0
    covered_calls = covered_tokens = 0
    outside = [0, 0]
    fields = (*REQUEST_FIELDS, "prompt_sha256", "output_sha256", "cached_tokens")
    for left, right in zip(first, second):
        if any(r.get(k) in (None, "None", "unavailable") for r in (left, right)
               for k in ("prompt_sha256", "output_sha256", "cached_tokens")):
            if not calls:
                return None
            break
        if any(left[k] != right[k] for k in fields):
            break
        calls += 1
        tokens += int(left["completion_tokens"])
        elapsed[0] += float(left["handler_s"])
        elapsed[1] += float(right["handler_s"])
        if "outside_fixed_vocab" in left and "outside_fixed_vocab" in right:
            covered_calls += 1
            covered_tokens += int(left["completion_tokens"])
            for i, request in enumerate((left, right)):
                outside[i] += int(request["outside_fixed_vocab"])
    result = dict(calls=calls, tokens=tokens, handler_s=[round(v, 4) for v in elapsed])
    if covered_calls:
        result["coverage"] = dict(calls=covered_calls, tokens=covered_tokens, outside=outside)
    return result


def prefix_summary(rows):
    costs = [r["matched_prefix_cost"] for r in rows if r.get("matched_prefix_cost") is not None]
    tokens = sum(c["tokens"] for c in costs)
    times = [round(sum(c["handler_s"][i] for c in costs), 4) for i in (0, 1)]
    result = dict(attempts=len(rows), measured_attempts=len(costs),
                  contributing_attempts=sum(c["calls"] > 0 for c in costs), calls=sum(c["calls"] for c in costs),
                  tokens=tokens, handler_s=times, tok_per_handler_s=[round(tokens / t, 3) if t else None for t in times])
    coverage = [c["coverage"] for c in costs if "coverage" in c]
    if coverage:
        result["coverage"] = dict(calls=sum(c["calls"] for c in coverage), tokens=sum(c["tokens"] for c in coverage),
                                  outside=[sum(c["outside"][i] for c in coverage) for i in (0, 1)])
    return result


def compare(left, right, logs, request_details=False, *, compare_paths=False):
    (base, before), (trial, after) = left, right
    keys = ("parent", "fix", "revision", "expected")
    if not compare_paths:
        keys = ("working_directory", *keys)
    for key in keys:
        if base.get(key) != trial.get(key):
            raise ValueError(f"Comparison has different {key} values")
    groups = [requests_for_attempt(log, a) for log, a in zip(logs, (before, after), strict=True)]
    row = dict(same_user_prompt=before["prompt"] == after["prompt"],
               same_answer=before["answer"] == after["answer"],
               same_tool_evidence=tool_evidence(before) == tool_evidence(after),
               same_diff=before["diff"] == after["diff"] if "diff" in before else None,
               cli_s=[before["cli_s"], after["cli_s"]],
               last_completion_ids=[before["last_completion_id"], after["last_completion_id"]],
               model_calls=[a["usage"]["callCount"] for a in (before, after)],
               output_tokens=[a["usage"]["outputTokens"] for a in (before, after)])
    if any(g is None for g in groups):
        return dict(row, same_request_counts_and_methods=None, first_different_call=None, same_cached_counts=None)
    first, second = groups
    row["matched_prefix_cost"] = matched_prefix_cost(first, second)
    if request_details:
        row["server_calls"] = groups
    if any("outside_fixed_vocab" in r for group in groups for r in group):
        coverage = []
        for group in groups:
            measured = [r for r in group if "outside_fixed_vocab" in r]
            coverage.append(dict(calls=len(measured), output_tokens=sum(int(r["completion_tokens"]) for r in measured),
                                 outside=sum(int(r["outside_fixed_vocab"]) for r in measured)))
        row["fixed_vocab_coverage"] = coverage
    if any("prompt_sha256" in r for g in groups for r in g):
        row["first_token_difference"] = first_token_difference(first, second)
        row["traced_requests"] = [
            [dict(prompt=r.get("prompt_sha256"), output=r.get("output_sha256"), cached=int(r["cached_tokens"])
                  if r["cached_tokens"] != "None" else None) for r in g] for g in groups]
        for calls, traces in zip(groups, row["traced_requests"], strict=True):
            for call, trace in zip(calls, traces, strict=True):
                if "depth_path_sha256" in call:
                    trace["depth_path_sha256"] = call["depth_path_sha256"]
                    trace["depth_steps"] = int(call["depth_steps"])
                if "depth_channels" in call:
                    trace["depth_channels"] = json.loads(call["depth_channels"])
        for key in ("prompt", "output"):
            seqs = [[r[key] for r in g] for g in row["traced_requests"]]
            row["same_" + key + "_ids"] = (seqs[0] == seqs[1]
                                           if all(v not in (None, "unavailable") for seq in seqs for v in seq) else None)
    shared = min(len(first), len(second))
    mismatch = next((i for i in range(shared) if any(first[i][k] != second[i][k] for k in REQUEST_FIELDS)), shared)
    equal = mismatch == len(first) == len(second)
    difference = None if equal else [{k: g[mismatch][k] for k in REQUEST_FIELDS} if mismatch < len(g) else None
                                     for g in groups]
    return dict(row, same_request_counts_and_methods=equal, first_different_call=None if equal else mismatch+1,
                first_difference=difference, handler_s=[round(sum(float(r["handler_s"]) for r in g), 4) for g in groups],
                same_cached_counts=[r["cached_tokens"] for r in first] == [r["cached_tokens"] for r in second])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--prefixes", type=Path, nargs=2, required=True, metavar=("BASE", "TRIAL"))
    p.add_argument("--server-logs", type=Path, nargs=2, required=True, metavar=("BASE", "TRIAL"))
    suites = p.add_mutually_exclusive_group()
    suites.add_argument("--suites", nargs="+", default=["patch", "acr", "claims", "status", "expanded-claims"])
    suites.add_argument("--suite-pair", nargs=2, metavar=("BASE", "TRIAL"),
                        help="Compare overlapping cases from different suites, e.g. claims and expanded-claims")
    p.add_argument("--request-details", action="store_true", help="Keep per-call counts, timings and available digests")
    args = p.parse_args()
    logs = [server_calls(path) for path in args.server_logs]
    report = dict(prefixes=[p.name for p in args.prefixes], request_fields=REQUEST_FIELDS, suites={})
    pairs = [args.suite_pair] if args.suite_pair else [(name, name) for name in args.suites]
    for first, second in pairs:
        base = load_attempts(args.prefixes[0], first)
        trial = load_attempts(args.prefixes[1], second)
        rows = [dict(case=key[0], stage=key[1], **compare(base[key], trial[key], logs, args.request_details))
                for key in base if key in trial]
        label = first if first == second else f"{first}/{second}"
        report["suites"][label] = dict(attempts=rows, matched_prefix=prefix_summary(rows),
                                       base_only=sorted(base.keys() - trial.keys()),
                                       trial_only=sorted(trial.keys() - base.keys()))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
