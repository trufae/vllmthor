"""Check routing order, padding and reuse on distinct inputs captured by one CUDA graph."""

import _light_path

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch
from check_selection import time_graphs
from kernels.routes import align
from vllm.models.inkling2.nvidia.ops.thor_alignment import moe_align_block_size


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="Time another routes.py against this checkout on the same inputs")
    args = parser.parse_args()
    torch.manual_seed(41)
    cases = 0
    for count, block, experts in [(1, 64, 128), (8, 64, 128), (8, 8, 128), (64, 8, 128), (64, 16, 128), (64, 64, 128), (63, 64, 13), (63, 7, 13),
                                  (8, 2, 1), (64, 1, 7), (65, 32, 256),
                                  (72, 64, 128), (80, 64, 128), (81, 64, 128)]:
        limit = 80 if count >= 72 else 64
        ids = torch.zeros(count, dtype=torch.int32, device="cuda")
        align(ids, block, experts, True, max_routes=limit)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = align(ids, block, experts, True, max_routes=limit)
        for pattern in range(5):
            if pattern < 3:
                ids.random_(-2, experts + 3)
            else:
                ids.fill_(-1 if pattern == 3 else 0)
            graph.replay()
            reference = moe_align_block_size(ids, block, experts, True)
            for actual, want in zip(result, reference):
                torch.testing.assert_close(actual, want, atol=0, rtol=0)
            cases += 1
    report = {"graph_replays_matched": cases}
    if args.compare:
        spec = importlib.util.spec_from_file_location("reference_routes", args.compare)
        reference = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = reference
        spec.loader.exec_module(reference)
        report["device"] = torch.cuda.get_device_name()
        report["route_times"] = {}
        for count, block in ((8, 8), (64, 8), (8, 64), (64, 64), (64, 16)):
            for pattern in ("same_expert", "distinct_experts"):
                ids = torch.arange(count, dtype=torch.int32, device="cuda")
                if pattern == "same_expert":
                    ids.zero_()
                ops = {"before": lambda: reference.align(ids, block, 128, True),
                       "after": lambda: align(ids, block, 128, True)}
                report["route_times"][f"{count}/{block}/{pattern}"] = time_graphs(ops, copies=64, samples=15)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
