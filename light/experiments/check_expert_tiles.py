"""Time Humming tiles against stock on a checkpoint layer and two routing distributions."""

import _light_path

import argparse
import json
import math
from pathlib import Path
import statistics
import time

from safetensors import safe_open
import torch

from experiments.runtime.kernels.expert_tiles import TILES, schedule
from kernels.routes import align
from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--revision", help="Checkpoint revision available in the local cache")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warm-seconds", type=float, default=0, help="Replay all tiles before each measured shape")
    parser.add_argument("--rotate-offset", type=int, default=0, help="Start the rotated batches at this tile offset")
    parser.add_argument("--tokens", type=int, default=8, help="Input token count, each routed to eight experts")
    parser.add_argument("--projection", choices=("w13", "w2"), help="Time only the selected projection")
    args = parser.parse_args()
    if not math.isfinite(args.warm_seconds) or args.warm_seconds < 0:
        parser.error("--warm-seconds must be finite and nonnegative")
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    root = Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini")
    revision = args.revision or (root / "refs/main").read_text().strip()
    snap = root / "snapshots" / revision
    keys = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    stem = f"model.llm.layers.{args.layer}.mlp.experts."
    nvfp4 = stem + "w13_weight_amax" in keys
    weights = {}
    for name in ("w13", "w2"):
        param = stem + name + "_weight"
        with safe_open(snap / keys[param], framework="pt", device="cuda:0") as f:
            scale = f.get_tensor(param + "_amax") / f.get_tensor(param + "_outer_scale_denominator") if nvfp4 else None
            weights[name] = (f.get_tensor(param), f.get_tensor(param + "_scale"), scale)
    torch.manual_seed(args.seed)
    experts = HummingExperts(weights, ((2304, 2304), (2304, 1152)), nvfp4)
    del weights
    report = dict(revision=revision, layer=args.layer, weight_format="nvfp4" if nvfp4 else "mxfp8",
                  device=torch.cuda.get_device_name(), seed=args.seed, warm_seconds=args.warm_seconds,
                  rotate_offset=args.rotate_offset,
                  timing="median of nine rotated batches of twelve CUDA graph replays, microseconds per projection",
                  synthetic_routes=True, results=[])
    rows = args.tokens * 8
    report.update(input_tokens=args.tokens, routed_rows=rows)
    for name, inputs, topk in (("w13", args.tokens, 8), ("w2", rows, 1)):
        if args.projection and name != args.projection:
            continue
        shape_k = experts.configs[name].shape_k
        x = torch.randn(inputs, shape_k, device="cuda", dtype=torch.bfloat16)
        stock = experts.tunings[name]
        for spread in (16, 128):
            # Eight distinct routes per token, using a narrow or broad expert set.
            ids = torch.rand(args.tokens, spread, device="cuda").argsort(1)[:, :8].contiguous().int()
            alignment = align(ids, experts._block_m(name, rows), experts.num_experts, ignore_invalid_experts=True)
            configs = {}
            graphs = {}
            times = {}
            reference = None
            for tile in ("stock", *TILES):
                tuning = schedule(stock, tile, row_interval=(rows-1, rows))
                applied = next(c for lo, hi, c in tuning if lo < rows <= hi)
                configs[tile] = dict(block=applied["block_shape"], warp=applied["warp_shape"])
                experts.tuning_strs[name] = json.dumps(tuning)
                try:
                    for _ in range(2):
                        result = experts._gemm(name, x, rows, alignment, topk, rows)
                    torch.cuda.synchronize()
                    if reference is None:
                        reference = result.clone()
                    finite = torch.isfinite(result).all().item()
                    diff = (result.float() - reference.float()).abs()
                    configs[tile].update(finite=finite, unequal=(result != reference).sum().item(),
                                         elements=result.numel(), max_abs=diff.max().item())
                    if not finite:
                        continue
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = experts._gemm(name, x, rows, alignment, topk, rows)
                    graphs[tile] = graph, output
                    times[tile] = []
                except (RuntimeError, AssertionError, ValueError) as err:
                    configs[tile]["error"] = str(err)[-1024:]
            tiles = list(graphs)
            if not tiles:
                raise RuntimeError("No finite, runnable Humming tile")
            deadline = time.monotonic() + args.warm_seconds
            while time.monotonic() < deadline:
                for graph, _ in graphs.values():
                    for _ in range(12):
                        graph.replay()
                torch.cuda.synchronize()
            for repeat in range(9):
                start = (repeat + args.rotate_offset) % len(tiles)
                for tile in tiles[start:] + tiles[:start]:
                    graph, _ = graphs[tile]
                    first = torch.cuda.Event(enable_timing=True)
                    last = torch.cuda.Event(enable_timing=True)
                    first.record()
                    for _ in range(12):
                        graph.replay()
                    last.record()
                    last.synchronize()
                    times[tile].append(round(first.elapsed_time(last) * 1000 / 12, 3))
            for tile, samples in times.items():
                configs[tile].update(samples_us=samples, median_us=statistics.median(samples))
                if "stock" in times:
                    configs[tile]["paired_ratio_to_stock"] = statistics.median(
                        value / base for value, base in zip(samples, times["stock"], strict=True))
            report["results"].append(dict(projection=name, expert_pool=spread, unique_experts=ids.unique().numel(),
                                          rows=rows, variants=configs))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(name, spread, {key: val.get("median_us", val.get("error")) for key, val in configs.items()}, flush=True)


if __name__ == "__main__":
    main()
