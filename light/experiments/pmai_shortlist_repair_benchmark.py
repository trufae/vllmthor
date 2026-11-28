"""Condition the specific Pocket Mai repair request that diverged across draft shortlists."""

import _light_path

import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from experiments.runtime.cache_probe import PLAN, RECEIPT
from compare_agent_replays import requests_for_attempt, server_calls
from pmai_benchmark import benchmark_health
from pmai_edit_benchmark import docker_command


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def first_difference(left, right):
    a, b = left["output"], right["output"]
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if i == len(a) == len(b):
        return None
    states = []
    for trace in (left, right):
        ends = trace["block_ends"]
        index = bisect_right(ends, i)
        start = ends[index - 1] if index else 0
        states.append(dict(token=trace["output"][i], block=index + 1, offset=i - start,
                           length=ends[index] - start) if i < len(trace["output"]) else None)
    return dict(common_tokens=i, next=states)


def live_repair_cost(report, log):
    """Count only real provider calls after Pocket Mai replays the recorded reads."""
    live = report["history"]["live_calls"]
    calls, end = log
    requests = [calls[end[c["id"]] - 1] for c in live]
    for entry, request in zip(live, requests, strict=True):
        if (entry["output_sha256"] != request["output_sha256"] or
                entry["output_tokens"] != int(request["completion_tokens"])):
            raise ValueError("Repair continuation and server token records differ")
    first = requests[0]
    tokens = sum(c["output_tokens"] for c in live)
    cli_s = report["raw"]["attempts"][-1]["cli_s"]
    answer_s = sum(float(r["answer_s"]) for r in requests)
    cost = dict(live_calls=len(live), live_tokens=tokens, live_tok_per_cli_s=round(tokens / cli_s, 3),
                live_handler_s=round(sum(c["handler_s"] for c in live), 4), live_answer_s=round(answer_s, 4),
                first_answer_s=float(first["answer_s"]), first_tok_per_answer_s=round(
                    int(first["completion_tokens"]) / float(first["answer_s"]), 3),
                cache_setup_s=round(report["receipt"]["setup_s"], 4) if report.get("receipt") else None)
    if report["health"].get("source_verify_width"):
        cost["tool_copy_by_call"] = []
        for request in requests:
            stats = request["source_counters"]
            row = dict(prompt=request["prompt_sha256"], output=request["output_sha256"],
                cached=int(request["cached_tokens"]), tokens=int(request["completion_tokens"]),
                answer_s=float(request["answer_s"]), offers=stats.get("source_tool_offers", 0),
                proposed=stats.get("source_tool_proposed", 0), matched=stats.get("source_tool_matched", 0))
            row.update({k: v for k, v in stats.items() if k.startswith("source_read_")})
            cost["tool_copy_by_call"].append(row)
    return cost


def recorded_trace(payload, call, number):
    ends = payload["block_ends"]
    if (digest(payload["prompt"]) != call["prompt_sha256"] or digest(payload["output"]) != call["output_sha256"]
            or len(payload["prompt"]) != int(call["prompt_tokens"]) or len(payload["output"]) != int(call["completion_tokens"])
            or not ends or ends[-1] != len(payload["output"]) or any(x >= y for x, y in zip([0, *ends], ends))):
        raise ValueError("Token IDs or native block boundaries disagree with the provider request")
    record = dict(provider_call=number, prompt_sha256=call["prompt_sha256"], output_sha256=call["output_sha256"],
                  cached_tokens=int(call["cached_tokens"]), handler_s=float(call["handler_s"]),
                  output=payload["output"], block_ends=ends)
    if "source_counters" in call:
        record["source_counters"] = call["source_counters"]
    if "depth_channels" in call:
        channels = json.loads(call["depth_channels"])
        if not channels["aligned"] or channels["matched_tokens"] != len(payload["output"]):
            raise ValueError("Adaptive verification trace disagrees with the delivered repair tokens")
        record["depth_channels"] = channels
    return record


def benchmark_payloads(path, selected):
    payloads = {}
    for line in path.read_text().splitlines():
        if "Light benchmark_ids " in line:
            rid, body = line.split("Light benchmark_ids ", 1)[1].split(" ", 1)
            if rid in selected:
                if rid in payloads:
                    raise ValueError("Duplicate raw token trace for a measured request")
                payloads[rid] = json.loads(body)
    if payloads.keys() != set(selected):
        raise ValueError("Missing raw token trace for a measured request")
    return payloads


def matched_trace(path, receipt, row, expected, history=None, extra_prompts=()):
    log = server_calls(path)
    identifier = receipt["completion_id"]
    call = log[0][log[1][identifier] - 1]
    repair = next(a for a in row["attempts"] if a["stage"] == "repair")
    if history is None:
        group = requests_for_attempt(log, repair)
        turn_offset = 0
    else:
        ids = [entry["id"] for entry in history["live_calls"]]
        if not ids or ids[-1] != repair["last_completion_id"] or len(set(ids)) != len(ids):
            raise ValueError("Live continuation and Pocket Mai ledger disagree")
        group = [log[0][log[1][rid] - 1] for rid in ids]
        budgets = [int(c["max_tokens"]) for c in group]
        if budgets != [history.get("first_live_max_tokens", 2048)] + [2048] * (len(group) - 1):
            raise ValueError("Live response budgets differ from the replay settings")
        soft = [int(c["tool_soft_limit"]) if c.get("tool_soft_limit") is not None else None for c in group]
        if soft != [history.get("first_live_tool_soft_limit")] + [None] * (len(group) - 1):
            raise ValueError("Live tool-call limits differ from the replay settings")
        turn_offset = 3  # Three recorded tool reads at the start of the repair.
        for entry, provider in zip(history["live_calls"], group, strict=True):
            entry.update(prompt_sha256=provider["prompt_sha256"], output_sha256=provider["output_sha256"],
                         max_tokens=int(provider["max_tokens"]),
                         prompt_tokens=int(provider["prompt_tokens"]), output_tokens=int(provider["completion_tokens"]),
                         cached_tokens=int(provider["cached_tokens"]), handler_s=float(provider["handler_s"]),
                         finish_reason=provider["finish_reason"])
        # Each scripted reply advertises a single dummy input and output token.
        usage = repair["usage"]
        if (len(group) + turn_offset != usage["callCount"] or
                sum(e["output_tokens"] for e in history["live_calls"]) + turn_offset != usage["outputTokens"] or
                sum(e["prompt_tokens"] for e in history["live_calls"]) + turn_offset != usage["inputTokens"]):
            raise ValueError("Continuation token counts differ from Pocket Mai usage")
    if not group or call not in group or call["prompt_sha256"] != expected:
        raise ValueError("Conditioned request does not belong to the recorded repair")
    selected = {identifier: (call, turn_offset + group.index(call) + 1)}
    if history is not None:
        for i, (entry, provider) in enumerate(zip(history["live_calls"], group, strict=True)):
            if provider["prompt_sha256"] in extra_prompts:
                selected[entry["id"]] = (provider, turn_offset + i + 1)
    payloads = benchmark_payloads(path, selected)
    if history is not None and extra_prompts:
        history["traced_followups"] = [
            dict(prompt=payloads[rid]["prompt"], **recorded_trace(payloads[rid], provider, number))
            for rid, (provider, number) in selected.items() if rid != identifier]
    return recorded_trace(payloads[identifier], *selected[identifier])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workspace-root", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/sdb")
    p.add_argument("--container", default="inkling-light")
    p.add_argument("--url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--cold", action="store_true")
    p.add_argument("--compare-to", type=Path)
    p.add_argument("--replay-prefix", action="store_true", help="Replay nine historical reads through Pocket Mai before live generation")
    p.add_argument("--first-live-max-tokens", type=int, help="Override only the first live response budget after history replay")
    p.add_argument("--first-live-tool-soft-limit", type=int, help="Allow only an open tool past this point on the first live request")
    args = p.parse_args()
    if args.first_live_max_tokens is not None and (not args.replay_prefix or args.first_live_max_tokens < 1):
        p.error("--first-live-max-tokens requires --replay-prefix and a positive token count")
    if args.first_live_tool_soft_limit is not None and not 1 <= args.first_live_tool_soft_limit <= (args.first_live_max_tokens or 0):
        p.error("A positive --first-live-tool-soft-limit needs an explicit hard maximum at least that large")
    expected = '09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6'
    health = benchmark_health(args.url, "inkling-light", 30)
    if not health.get("cache_probe") or health.get("trace_prompt_ids") != expected:
        p.error(f"Start with --probe-prefix-cache --trace-prompt-ids {expected}")
    docker = docker_command()
    plan = dict(shared=not args.cold, length=7680, prompt_sha256=expected)
    report = dict(health=health, plan=plan, condition_met=False)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'edit.json'
        log = Path(temp) / 'server.log'
        subprocess.run(docker(['exec', args.container, 'rm', '-f', str(RECEIPT)]), check=True)
        load_plan = 'import sys;from pathlib import Path;p=Path(sys.argv[1]);t=p.with_suffix(".tmp");t.write_bytes(sys.stdin.buffer.read());t.replace(p)'
        subprocess.run(docker(['exec', '-i', args.container, 'python3', '-c', load_plan, str(PLAN)]),
                       input=json.dumps(plan), text=True, check=True)
        try:
            history = None
            if args.replay_prefix:
                from repair_history import run_history
                args.pmai, args.model, args.timeout = "pmai", "inkling-light", 180
                args.diagnose_first, args.patch_review, args.stop_blank_repair = True, "none", False
                row, history = run_history(args, upstream=args.url, first_live_max_tokens=args.first_live_max_tokens,
                                           first_live_tool_soft_limit=args.first_live_tool_soft_limit)
                report["history"] = history
                client = subprocess.check_output([args.pmai, "--version"], text=True).strip()
            else:
                subprocess.run([sys.executable, Path(__file__).with_name('pmai_repo_benchmark.py'), path,
                                '--repo', args.repo, '--url', args.url, '--workspace-root', args.workspace_root,
                                '--diagnose-first', '--tasks', 'generated_escapes'], check=True)
                raw = json.loads(path.read_text())
                row, = raw['runs']
                client = raw['client']
            report.update(pmai=client, raw=row)
            present = subprocess.run(docker(['exec', args.container, 'test', '-f', str(RECEIPT)]))
            if present.returncode not in (0, 1):
                raise RuntimeError('Could not read the cache probe status')
            if not present.returncode:
                receipt = json.loads(subprocess.check_output(docker(['exec', args.container, 'cat', str(RECEIPT)])))
                if any(receipt[k] != value for k, value in plan.items()):
                    raise ValueError('Primer settings differ from the requested condition')
                with log.open('w') as handle:
                    subprocess.run(docker(['logs', args.container]), stdout=handle, stderr=subprocess.STDOUT, check=True)
                trace = matched_trace(log, receipt, row, expected, history, health.get("trace_extra_prompt_ids", ()))
                report.update(receipt=receipt, trace=trace, condition_met=(
                    receipt['cached_tokens'] == trace['cached_tokens'] == (0 if args.cold else plan['length'])))
            else:
                subprocess.run(docker(['exec', args.container, 'test', '-f', str(PLAN)]), check=True)
                report['observation'] = 'The agent did not reach the recorded repair prompt.'
        finally:
            subprocess.run(docker(['exec', args.container, 'rm', '-f', str(PLAN), str(RECEIPT)]), check=True)
    if args.compare_to:
        if args.compare_to.is_file():
            other = json.loads(args.compare_to.read_text())
            if other['condition_met'] and report['condition_met'] and other['plan'] == plan:
                report.update(compared_to=args.compare_to.name,
                              first_difference=first_difference(other['trace'], report['trace']))
        else:
            report['comparison_unavailable'] = args.compare_to.name
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
