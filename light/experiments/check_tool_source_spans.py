"""Replay verified copies inside serial tool arguments on saved Pocket Mai repair calls."""

import _light_path

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

from pmai_shortlist_repair_benchmark import benchmark_payloads, digest, recorded_trace
from experiments.runtime.request_source import RequestSource
from experiments.runtime.source_suffix import SuffixDraft


# In the pinned Inkling tokenizer, these start visible text, thinking and native JSON arguments.
TEXT, THINKING, TOOL = 200004, 200008, 200049
CASES = ("4096-budget4096-shared", "4096-repeat-cold", "1024-shared", "1024-cold")


def controller(prompt, width, enabled):
    source = RequestSource(width, enabled)
    source.marker = TEXT
    source.tool_marker = TOOL if enabled else None
    source.reset(prompt)
    return source


def boundaries():
    sequence = list(range(100, 164))
    source = controller(sequence, 32, True)
    source.observe([THINKING, *sequence, TOOL, *sequence[:16]])
    assert not source.offer(128)  # Neither prompt nor hidden output seeds the tool index.
    source.observe(sequence[16:] + sequence[:16])
    assert not source.offer(16)
    assert source.offer(18) == sequence[16:32]
    source.observe([sequence[16], 999])
    assert source.trace[-1]["matched"] == 1 and source.trace[-1]["channel"] == "tool"
    source.observe([200010, TOOL, *sequence[:16]])
    assert not source.offer(128)  # A second invocation starts with an empty tool index.
    source.observe([200010, TEXT, *sequence[:16]])
    assert source.offer(128) == sequence[16:48]
    source.observe([999])
    source.reset([])
    source.observe([TOOL, *sequence[:16]])
    assert not source.offer(128)
    full = controller(sequence, 32, "full")
    full.observe([TOOL, *sequence, *sequence[:16]])
    assert not full.offer(32) and full.offer(33) == sequence[16:48]
    full.observe(sequence[16:49])
    full.observe([200010, TEXT, *sequence[:16]])
    assert full.offer(18) == sequence[16:32]
    return {k: v for k, v in source.metrics.items() if not k.endswith("_s")}


def phases(trace):
    output, ends = trace["output"], trace["block_ends"]
    if not ends or ends[-1] != len(output) or any(b <= a or b-a > 8 for a, b in zip([0]+ends, ends)):
        raise ValueError("Expected the original fixed-seven delivered block boundaries")
    channel = "framing"
    blocks = defaultdict(list)
    for i, (start, stop) in enumerate(zip([0]+ends, ends)):
        mixed = False
        for token in output[start:stop]:
            if token >= 199998:
                channel = {TEXT: "text", THINKING: "reasoning", TOOL: "tool"}.get(token, "framing")
                mixed = True
        if not mixed and 0 < i < len(ends)-1:
            blocks[channel].append(stop-start)
    return {name: dict(blocks=len(sizes), tokens=sum(sizes), saturated=sizes.count(8),
                       beyond_five=sum(max(0, n-5) for n in sizes),
                       seven_to_truncated_progress=sum(sizes)/sum(min(5, n) for n in sizes))
            for name, sizes in blocks.items()}


def replay(prompt, trace, maximum, width, enabled, prompt_only=False, read_seed=None):
    output, ends = trace["output"], trace["block_ends"]
    source = controller(prompt, width, enabled)
    source.read_seed = read_seed
    prompt_index = SuffixDraft(prompt, 16, None) if prompt_only else None
    pos = offers = proposed = accepted = covered = short_offers = short_matched = 0
    for i, end in enumerate(ends):
        start = ends[i-1] if i else 0
        if end <= pos:
            continue
        if start == pos and source.tool_start is not None and maximum-pos > 16:
            if prompt_only:
                candidate = prompt_index.offer(output[:pos], min(width, maximum-pos-1))
                size = width if len(candidate) >= width else 16
                offer = candidate[:size] if len(candidate) >= size else []
            else:
                offer = source.offer(maximum-pos)
            if offer:
                matched = next((n for n, (a, b) in enumerate(zip(offer, output[pos:])) if a != b),
                               min(len(offer), len(output)-pos))
                stop = min(len(output), pos + matched + 1)
                source.observe(output[pos:stop])
                offers += 1
                proposed += len(offer)
                accepted += matched
                if len(offer) == 16:
                    short_offers += 1
                    short_matched += matched
                covered += bisect_right(ends, stop) - bisect_right(ends, pos)
                pos = stop
        if end > pos:
            source.observe(output[pos:end])
            pos = end
    assert source.output == output
    if enabled and not prompt_only:
        assert (offers, proposed, accepted) == tuple(source.metrics[k] for k in
                ("source_tool_offers", "source_tool_proposed", "source_tool_matched"))
        assert (short_offers, short_matched) == (source.metrics["source_tool_offers_16"],
                                                source.metrics["source_tool_matched_16"])
    result = dict(offers=offers, proposed=proposed, matched=accepted,
                  offers_16=short_offers, matched_16=short_matched,
                  recorded_blocks_fully_covered=covered, covered_minus_offers=covered-offers)
    if enabled == "reads":
        result.update({k: v for k, v in source.metrics.items() if k.startswith("source_read") and not k.endswith("_s")})
    return result


def check_probe_health(url, expected):
    import urllib.request

    with urllib.request.urlopen(url + "/health", timeout=20) as response:
        health = json.load(response)
    if any(health.get(k) != expected.get(k) for k in
           ("source_verify_width", "source_tool_spans", "source_tool_min_width", "source_tool_reads", "source_tool_files",
            "revision", "draft_code_rows", "draft_sampling")):
        raise ValueError("Native boundary probes must use the same engine settings")


def native_probes(url, prompt, report):
    check_probe_health(url, report["health"])
    if not report["condition_met"]:
        return dict(condition_met=False, probes=[])
    result = probe_trace(url, prompt, report["trace"])
    if "traced_followups" in report.get("history", {}):
        result["followups"] = [probe_trace(url, trace["prompt"], trace) for trace in report["history"]["traced_followups"]]
    return result


def heldout_probes(url, report, log_path):
    from compare_agent_replays import requests_for_attempt, server_calls

    check_probe_health(url, report["health"])
    log = server_calls(log_path)
    identifiers = list(log[1])
    selected = {}
    cases = {}
    for case in report["runs"]:
        rows = cases[case["case"]] = []
        for attempt in case["attempts"]:
            calls = requests_for_attempt(log, attempt)
            if not calls:
                raise ValueError("Independent edit needs a complete serial request ledger")
            start = log[1][attempt["last_completion_id"]] - len(calls)
            for number, call in enumerate(calls, 1):
                row = dict(stage=attempt["stage"], provider_call=number, prompt_sha256=call["prompt_sha256"],
                           output_sha256=call["output_sha256"], offers=call["source_counters"].get("source_tool_offers", 0))
                rows.append(row)
                if call["prompt_sha256"] in report["health"].get("trace_extra_prompt_ids", []):
                    selected[identifiers[start+number-1]] = (row, call)
    payloads = benchmark_payloads(log_path, selected)
    for rid, (row, call) in selected.items():
        payload = payloads[rid]
        trace = recorded_trace(payload, call, row["provider_call"])
        row["native"] = probe_trace(url, payload["prompt"], trace)
    return cases


def probe_trace(url, prompt, trace):
    from benchmark import post

    if digest(prompt) != trace["prompt_sha256"] or digest(trace["output"]) != trace["output_sha256"]:
        raise ValueError("Prompt or output differs from the recorded Pocket Mai repair")
    spans = [s for s in trace["source_counters"]["source_trace"] if s.get("channel") == "tool"]
    positions = set()
    selected = []
    # Take one full span and one rejection where available. Include the token
    # after the correction to exercise the verifier's KV and convolution rollback.
    sources = dict.fromkeys(s.get("source") for s in spans)
    for source in sources:
        for full in (True, False):
            span = next((s for s in spans if s.get("source") == source and (s["matched"] == s["proposed"]) == full), None)
            if span:
                i, n = span["start"], span["matched"]
                selected.append(span)
                positions.update((i, i + max(0, n-1), i+n, i+n+1))
    probes = []
    for i in sorted(pos for pos in positions if pos < len(trace["output"])):
        exact = post(url + "/generate", dict(prompt=prompt+trace["output"][:i], sampler="native",
                                             max_tokens=1, unchecked=0, ignore_eos=True))
        wanted = trace["output"][i]
        probes.append(dict(position=i, emitted=wanted, native=exact["token_ids"],
                           cached_tokens=exact["cached_prompt_tokens"], match=exact["token_ids"] == [wanted]))
    return dict(condition_met=True, provider_call=trace["provider_call"], prompt_sha256=trace["prompt_sha256"],
                cached_tokens=trace["cached_tokens"], output_sha256=trace["output_sha256"],
                recorded_tool_spans=len(spans), sampled_tool_spans=selected, probes=probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--probe-input", type=Path, help="Compare actual tool-span boundaries with fresh native continuations")
    inputs.add_argument("--heldout-input", type=Path, help="Probe traced real tool calls from independently graded edits")
    parser.add_argument("--server-log", type=Path, help="Measured server log for the independent edits")
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    if args.heldout_input:
        if not args.server_log:
            parser.error("--heldout-input needs --server-log")
        result = heldout_probes(args.url, json.loads(args.heldout_input.read_text()), args.server_log)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        return
    prompt = json.loads((args.results / "sdb-repair-prompt-ids.json").read_text())
    prompt_hash = digest(prompt["prompt"])
    assert prompt_hash == prompt["prompt_sha256"]
    if args.probe_input:
        report = native_probes(args.url, prompt["prompt"], json.loads(args.probe_input.read_text()))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return
    report = dict(prompt_sha256=prompt_hash, boundary_checks=boundaries(), cases={})
    for case in CASES:
        name = f"repair-history-{case}.json"
        run = json.loads((args.results / name).read_text())
        trace = run["trace"]
        assert run["condition_met"] and trace["prompt_sha256"] == prompt_hash
        assert digest(trace["output"]) == trace["output_sha256"]
        maximum = run["history"]["live_calls"][0]["max_tokens"]
        trials = {}
        for width in (32, 64):
            for policy in ("disabled", "prompt_only", "current_tool"):
                trials[f"{policy}_{width}"] = replay(prompt["prompt"], trace, maximum, width,
                                                      policy != "disabled", policy == "prompt_only")
            trials[f"full_tool_{width}"] = replay(prompt["prompt"], trace, maximum, width, "full")
        report["cases"][name] = dict(cached_tokens=trace["cached_tokens"], output_sha256=trace["output_sha256"],
                                     blocks=len(trace["block_ends"]), phases=phases(trace), replays=trials)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
