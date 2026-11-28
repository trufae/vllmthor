"""Calibrate deterministic DSpark depth decisions from saved Thor measurements."""

import _light_path

import argparse
import json
from pathlib import Path
from statistics import mean, median

from experiments.runtime.adaptive_depth import DepthController


def stationary_cost(case, trace):
    by_width = {w: [r for r in trace if r[0] == r[1] == w] for w in (4, 7)}
    if not all(by_width.values()):
        raise ValueError(f"Missing stationary four/seven samples for {case}")
    costs = [mean(r[3] for r in by_width[w]) for w in (4, 7)]
    progress = [r[2] for r in by_width[7]]
    return dict(case=case, observed=len(trace), stationary_counts=[len(by_width[w]) for w in (4, 7)],
                mean_block_ms=costs, cost_ratio=costs[1] / costs[0],
                seven_to_truncated_progress=sum(progress) / sum(min(5, n) for n in progress))


def fixed_seven_progress(row):
    start, end = (row["draft_counters_" + side] for side in ("before", "after"))
    blocks = end["blocks"] - start["blocks"]
    accepted = [b-a for a, b in zip(start["accepted_by_position"], end["accepted_by_position"], strict=True)]
    if len(accepted) != 7 or not blocks or sorted(accepted, reverse=True) != accepted:
        raise ValueError("Expected seven ordered acceptance counters and measured verifier blocks")
    progress4 = blocks + sum(accepted[:4])
    extra = sum(accepted[4:])
    return dict(blocks=blocks, accepted_last_three=extra, seven_to_truncated_progress=(progress4 + extra) / progress4)


def simulate(ratio, progress, clock):
    controller = DepthController(8, ratio, trace_requests=True)
    path = []
    issued = 7
    for i, n in enumerate(progress):
        drafted = controller.depth
        path.append(issued)
        controller.observe(issued, drafted, min(n, issued + 1), clock(i, drafted))
        issued = drafted
    counters = controller.counters()
    controller.reset()
    assert controller.depth == 7 and controller.stable == 0 and not controller.tail and not controller.prefix
    assert controller.counters()["depth_request_path"]["steps"] == 0
    assert controller.counters()["depth_blocks"] == counters["depth_blocks"]
    return path, {k: v for k, v in counters.items() if k != "depth_trace"}


def channel_replays(results):
    from check_tool_source_spans import CASES, TEXT, THINKING, TOOL, phases

    summary = {}
    controller = DepthController(8, 1.19, trace_requests=True)
    for name in CASES:
        trace = json.loads((results / f"repair-history-{name}.json").read_text())["trace"]
        output, ends = trace["output"], trace["block_ends"]
        markers = {t: "framing" for t in output if t >= 199998}
        markers.update({TEXT: "text", THINKING: "reasoning", TOOL: "tool"})
        controller.reset()
        for i, (start, stop) in enumerate(zip([0] + ends, ends)):
            width = 7 if 0 < i < len(ends) - 1 else 0
            controller.request_chunks.append((width, tuple(output[start:stop])))
        result = controller.channel_counts(output, markers)
        assert result["aligned"] and result["matched_tokens"] == len(output)
        for phase, source in phases(trace).items():
            stats = result["phases"][phase][7]
            assert all(source[k] == stats[k] for k in ("tokens", "blocks", "saturated"))
            assert source["seven_to_truncated_progress"] == stats["tokens"] / (stats["tokens"]-stats["beyond_five"])
        summary[name] = result
    controller.reset()
    assert not controller.request_chunks
    controller.request_chunks = [(0, (TOOL,)), (4, (5, 6, 7, 8, 9)), (7, (22, 23, 200010, 77))]
    trimmed = [TOOL, 5, 6, 7, 8, 9, 22, 23, 200010]
    counts = controller.channel_counts(trimmed, {TOOL: "tool", 200010: "framing"})
    assert counts["aligned"] and counts["phases"]["tool"][4] == dict(blocks=1, tokens=5, saturated=1, beyond_five=0)
    assert not controller.channel_counts(trimmed[:-1]+[981], {TOOL: "tool"})["aligned"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    fixed = json.loads((args.results / "native-adaptive8-checked.json").read_text())
    edits = json.loads((args.results / "native-adaptive8-patch.json").read_text())
    calibration = {}
    for group, cases in (("fixed", fixed["prompts"].items()), ("sdb", [(r["task"], r) for r in edits["runs"]])):
        calibration[group] = [stationary_cost(k, row["draft_counters_after"]["depth_trace"]) for k, row in cases]
    ratios = [round(median(r["cost_ratio"] for r in rows), 2) for rows in calibration.values()]
    if ratios != [1.16, 1.19]:
        raise ValueError(f"Calibration data changed, review candidate ratios {ratios}")

    fixed = {}
    for label in ("fixed32", "tiles-stock-open", "code-prior-stock"):
        workloads = {}
        for suite in ("checked", "patch"):
            report = json.loads((args.results / f"native-{label}-{suite}.json").read_text())
            config = report["light"] if suite == "checked" else report["health"]
            assert config["draft_depth"] == 7 and config["draft_vocab"] == 32768 and config["draft_sampling"] == "greedy"
            assert not config.get("adaptive_depth_window") and not config.get("draft_code_rows") and not config.get("draft_vocab_refresh")
            rows = report["prompts"].items() if suite == "checked" else [(r["task"], r) for r in report["runs"]]
            workloads.update((name, fixed_seven_progress(row)) for name, row in rows)
        fixed[label] = workloads

    clocks = [lambda i, w: 0.04 if w == 4 else 0.05,
              lambda i, w: (0.080 if w == 4 else 0.020) + (i % 3) * 0.001]
    checks = {}
    for ratio in ratios:
        for name, progress in (("low", [1] * 150), ("high", [8] * 150),
                               ("changing", [1] * 160 + [8] * 160 + [1] * 160)):
            path, counters = simulate(ratio, progress, clocks[0])
            assert (path, counters) == simulate(ratio, progress, clocks[1])
            assert not counters["initial_four_probes"]
            if name == "low":
                assert path.count(4) > path.count(7) and counters["periodic_seven_probes"] > 0
            elif name == "high":
                assert set(path) == {7}
            else:
                assert set(path[240:320]) == {7} and 4 in path[400:]
            checks[f"{ratio}_{name}"] = counters
    for ratio, chosen in ((1.19, 7), (1.21, 4)):
        path, _ = simulate(ratio, [6] * 12, clocks[0])
        assert path[-1] == chosen
    timed_path, timed = simulate(None, [8] * 150, clocks[0])
    assert 4 in timed_path and timed["initial_four_probes"] == 1
    checks["timed_high"] = timed
    args.output.write_text(json.dumps(dict(calibration=calibration, candidate_ratios=ratios,
                                          fixed_seven_observations=fixed, synthetic=checks,
                                          channels=channel_replays(args.results)),
                                      indent=2) + "\n")


if __name__ == "__main__":
    main()
