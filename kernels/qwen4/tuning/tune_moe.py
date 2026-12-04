#!/usr/bin/env python3
"""Tune the Qwen4 FP8 expert kernels in the pinned vLLM image."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
from statistics import median

import torch
import triton
from vllm.model_executor.layers.fused_moe import override_config
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_experts,
    get_config_file_name,
    get_default_config,
)


EXPERTS = 256
HIDDEN = 2048
INTERMEDIATE = 512
TOP_K = 8
BLOCK_SHAPE = [128, 128]
DTYPE = "fp8_w8a8"


def configurations(default, count):
    seen = set()
    shapes = product((16, 32) if count <= 32 else (16, 32, 64),
                     (64, 128), (2, 3, 4), (4,))
    for tile_m, tile_n, stages, warps in shapes:
        candidate = default | {
            "BLOCK_SIZE_M": tile_m, "BLOCK_SIZE_N": tile_n,
            "num_stages": stages, "num_warps": warps,
        }
        seen.add(tuple(candidate.items()))
        yield candidate
    for change in (
        {"BLOCK_SIZE_K": 64},
        {"BLOCK_SIZE_K": 64, "num_stages": 4},
        {"BLOCK_SIZE_N": 32, "num_warps": 2},
        {"BLOCK_SIZE_N": 64, "num_warps": 2},
        {"GROUP_SIZE_M": 1},
        {"GROUP_SIZE_M": 8},
        {"GROUP_SIZE_M": 16},
    ):
        candidate = default | change
        if tuple(candidate.items()) not in seen:
            yield candidate


def weight(shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)


def capture(config, inputs, experts, quant, reference=None):
    def run(case):
        x, weights, ids = case
        return fused_experts(x, *experts, weights, ids, quant_config=quant)

    with override_config(config):
        actual = run(inputs[0])
        if reference is not None:
            torch.testing.assert_close(actual, reference, rtol=0.02, atol=0.01)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [run(case) for case in inputs]
    return (graph, outputs), actual


def measure(captures, rounds, iterations, order):
    timings = [[] for _ in captures]
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        order.shuffle(captures)
        for index, (graph, outputs) in captures:
            graph.replay()
            start.record()
            for _ in range(iterations):
                graph.replay()
            stop.record()
            stop.synchronize()
            timings[index].append(start.elapsed_time(stop) * 1000 / (iterations * len(outputs)))
    return list(map(median, timings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(1234)
    order = random.Random(1234)
    args.out.mkdir(parents=True, exist_ok=True)
    experts = (
        weight((EXPERTS, 2 * INTERMEDIATE, HIDDEN)),
        weight((EXPERTS, HIDDEN, INTERMEDIATE)),
    )
    quant = fp8_w8a8_moe_quant_config(
        torch.full((EXPERTS, 2 * INTERMEDIATE // 128, HIDDEN // 128), 0.02, device="cuda"),
        torch.full((EXPERTS, HIDDEN // 128, INTERMEDIATE // 128), 0.02, device="cuda"),
        block_shape=BLOCK_SHAPE,
    )
    results = {}
    winners = {"triton_version": triton.__version__}
    # vLLM chooses the nearest listed count. Keep the existing heuristics for
    # unswept small batches and for the prefill tile boundaries.
    for count in (*range(1, 65), 65, 96, 128, 256, 512, 1024, 2048, 4096, 8192):
        winners[str(count)] = get_default_config(count, EXPERTS, INTERMEDIATE, HIDDEN,
                                                 TOP_K, DTYPE, BLOCK_SHAPE)
    for count in args.tokens:
        cases = []
        for _ in range(4):
            x = torch.randn(count, HIDDEN, dtype=torch.bfloat16, device="cuda")
            scores = torch.randn(count, EXPERTS, device="cuda")
            weights, ids = scores.topk(TOP_K)
            cases.append((x, weights.softmax(-1), ids.int()))
        stock = get_default_config(count, EXPERTS, INTERMEDIATE, HIDDEN, TOP_K, DTYPE, BLOCK_SHAPE)
        baseline, reference = capture(stock, cases, experts, quant)
        compiled = [(0, baseline)]
        configs = [stock]
        rejected = []
        candidates = [config for config in configurations(stock, count) if config != stock]
        for candidate in candidates[:2] if args.smoke else candidates:
            try:
                graph, _ = capture(candidate, cases, experts, quant, reference)
            except (AssertionError, RuntimeError, triton.OutOfResources) as error:
                rejected.append({"config": candidate, "error": str(error)})
                continue
            compiled.append((len(configs), graph))
            configs.append(candidate)
        times = measure(compiled, 2 if args.smoke else 5, 6 if args.smoke else 16, order)
        best = min(range(len(times)), key=times.__getitem__)
        # A small microbenchmark advantage is unlikely to survive server noise.
        chosen = best if times[best] < times[0] * 0.98 else 0
        results[count] = {
            "stock_us": times[0], "selected_us": times[chosen],
            "selected": configs[chosen], "tested": len(times), "rejected": rejected,
        }
        winners[str(count)] = configs[chosen]
        print(f"M={count}: stock {times[0]:.1f} µs, selected {times[chosen]:.1f} µs "
              f"({len(times)} validated configurations)", flush=True)
        (args.out / "moe-results.json").write_text(json.dumps(results, indent=2) + "\n")
    name = get_config_file_name(EXPERTS, INTERMEDIATE, DTYPE, BLOCK_SHAPE)
    (args.out / name).write_text(json.dumps(winners, indent=2) + "\n")


if __name__ == "__main__":
    main()
