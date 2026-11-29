#!/usr/bin/env python3
"""Check and time shared MoE alignment with one stable sort per chunk."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton

from check_q8_single_row import ROOT, graph_times, load_module

BASELINE = "630237076045867053915694abbf87b88dd2a390"
SOURCE = "inkling_kernels/alignment.py"
SHAPES = ((512, 8, 128), (2048, 8, 64), (2048, 8, 128), (2049, 7, 130),
          (2048, 128, 256), (4096, 8, 128), (4096, 64, 128), (32768, 8, 128),
          (65536, 8, 128), (65537, 8, 128), (131073, 7, 130))


def stages(module, ids, block, experts, sorted_chunks):
    n = ids.numel()
    chunk_size = 128 if sorted_chunks else 256
    chunks = triton.cdiv(n, chunk_size)
    capacity = min(n * block, n + experts * (block - 1))
    rows = ids.new_empty(capacity, dtype=torch.int32)
    out_experts = rows.new_empty(triton.cdiv(capacity, block))
    ranks = rows.new_empty(n)
    counts = rows.new_empty((chunks, experts))
    offsets = torch.empty_like(counts)
    total = rows.new_empty(1)
    args = (ids, ranks, counts, rows, out_experts, n, experts, block, capacity, chunk_size)
    if sorted_chunks:
        init = triton.next_power_of_2(triton.cdiv(capacity, chunks))
        count = partial(module._count_sorted_chunks[(chunks,)], *args,
                        triton.next_power_of_2(experts), init, num_warps=1)
    else:
        init = triton.next_power_of_2(triton.cdiv(capacity, experts * chunks))
        count = partial(module._count_routes[(experts, chunks)], *args, chunks, init)
    count()
    return count, partial(module._prefix_route_offsets, counts, offsets, total, block)


def compare(old, candidate, reference, samples):
    rng = torch.Generator().manual_seed(110)
    rows = []
    for n, block, experts in SHAPES:
        mixed = torch.randint(-2, experts + 2, (n,), dtype=torch.int64, generator=rng)
        mixed[:4] = torch.tensor((1 << 32, -(1 << 32), -(1 << 63), (1 << 63) - 1))
        patterns = {
            "same": torch.zeros(n, dtype=torch.int32),
            "spread": torch.arange(n, dtype=torch.int32) % experts,
            "invalid": torch.full((n,), -1, dtype=torch.int32),
            "mixed_int64": mixed,
        }
        for label, cpu_ids in patterns.items():
            ids = cpu_ids.cuda()
            args = ids, block, experts, True
            baseline = partial(old.moe_align_block_size, *args)
            trial = partial(candidate.moe_align_block_size, *args)
            expected = reference(cpu_ids, block, experts, True)
            for op in (baseline, trial):
                for actual, want in zip(op(), expected, strict=True):
                    torch.testing.assert_close(actual.cpu(), want, atol=0, rtol=0)
            row = {"routes": n, "block_size": block, "experts": experts, "pattern": label,
                   "sort_chunks_selected": n >= 2048,
                   "graph": graph_times({"baseline": baseline, "sorted_chunks": trial,
                                         "duplicate_baseline": baseline}, copies=32, samples=samples)}
            if n in (4096, 65536) and block == 8 and label in ("same", "spread"):
                old_count, old_prefix = stages(old, ids, block, experts, sorted_chunks=False)
                new_count, new_prefix = stages(candidate, ids, block, experts, sorted_chunks=True)
                row["stages"] = graph_times({"baseline_count": old_count, "sorted_count": new_count,
                                             "baseline_prefix": old_prefix, "sorted_prefix": new_prefix},
                                            copies=32, samples=samples)
            rows.append(row)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1:
        parser.error("samples and repeats must be positive")
    torch.set_num_threads(1)
    reference = runpy.run_path(str(ROOT / "inkling-thor.py"))["thor_moe_align_block_size"]
    with TemporaryDirectory(prefix="sorted-route-baseline-") as directory:
        path = Path(directory) / "alignment_before.py"
        path.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE}:{SOURCE}"], cwd=ROOT))
        old = load_module("route_chunks_baseline", path)
        with patch.dict(os.environ, {"INKLING_MOE_ALIGNMENT_SORT_CHUNKS": "1"}):
            candidate = load_module("route_chunks_candidate", ROOT / SOURCE)
        assert candidate._SORT_CHUNKS
        runs = [compare(old, candidate, reference, args.samples) for _ in range(args.repeats)]
    report = {"baseline_revision": BASELINE, "gpu": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "triton": triton.__version__,
              "samples": args.samples, "graph_copies": 32, "runs": runs}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
