#!/usr/bin/env python3
"""Compare the repeated-sort and single-sort alignment paths on Thor."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton

from check_q8_single_row import ROOT, graph_times, load_module

BASELINE = "e5d18dc46b4626ddf3e0b577b0ec056e568b3f07"
SOURCE = "light/kernels/routes.py"
SHARED = "vllm.models.inkling2.nvidia.ops.thor_alignment"
SHAPES = ((8, 8, 128), (8, 64, 128), (64, 8, 128), (64, 16, 128), (64, 64, 128),
          (63, 7, 13), (80, 64, 128), (64, 128, 128))


def compare(old, fixed, reference, samples):
    rng = torch.Generator().manual_seed(1041)
    rows = []
    for n, block, experts in SHAPES:
        patterns = {
            "same": torch.zeros(n, dtype=torch.int32),
            "spread": torch.arange(n, dtype=torch.int32) % experts,
            "invalid": torch.full((n,), -1, dtype=torch.int32),
            "mixed": torch.randint(-2, experts + 2, (n,), dtype=torch.int32, generator=rng),
        }
        capacity = min(n * block, n + experts * (block - 1))
        for label, ids in patterns.items():
            device_ids = ids.cuda()
            kwargs = {"max_routes": 80 if n == 80 else 64}
            baseline = partial(old.align, device_ids, block, experts, True, **kwargs)
            ops = {"baseline": baseline, "duplicate_baseline": baseline,
                   "sort_once": partial(fixed.align, device_ids, block, experts, True, **kwargs)}
            expected = reference(ids, block, experts, True)
            for op in (ops["baseline"], ops["sort_once"]):
                for actual, want in zip(op(), expected, strict=True):
                    torch.testing.assert_close(actual.cpu(), want, atol=0, rtol=0)
            rows.append({"routes": n, "block_size": block, "experts": experts,
                         "capacity": capacity, "pattern": label,
                         "sort_once_selected": capacity <= 5120,
                         "graph": graph_times(ops, copies=64, samples=samples)})
    return rows


def disassembly(module, n, once):
    dtype = (torch.int32,) * 4
    if once:
        fn = module._small_routes_sort_once
        args = (n, 128, 8, n, n * 8, n * 8, n)
        grid, warps = (1,), 1
    else:
        fn = module._small_routes
        args = (n, 128, 8, n, 8, n * 8)
        grid, warps = (n,), 4
    result = fn.warmup(*dtype, *args, grid=grid, num_warps=warps)
    cubin = result.metadata_group[fn.__name__ + ".cubin"]
    listing = subprocess.check_output(["nvdisasm", "-c", cubin], text=True)
    instructions = [m.group(1).strip() for m in re.finditer(r"/\*[0-9a-f]+\*/\s*(.+)", listing)]
    return {"grid": grid, "warps": warps, "shared_bytes": result.metadata.shared,
            "instruction_sha256": hashlib.sha256("\n".join(instructions).encode()).hexdigest(),
            "store_and_barrier_sites": [op for op in instructions if "STG." in op or "BAR." in op]}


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
    existing = sys.modules.get(SHARED)
    sys.modules[SHARED] = load_module("route_sort_shared", ROOT / "inkling_kernels/alignment.py")
    try:
        with TemporaryDirectory(prefix="route-sort-baseline-") as directory:
            before = Path(directory) / "routes_before.py"
            before.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE}:{SOURCE}"], cwd=ROOT))
            old = load_module("route_sort_old", before)
            with patch.dict(os.environ, {"LIGHT_SMALL_ROUTE_SORT_ONCE": "1"}):
                fixed = load_module("route_sort_fixed", ROOT / SOURCE)
            asm = {n: {"baseline": disassembly(old, n, False), "stock_after": disassembly(fixed, n, False),
                       "sort_once": disassembly(fixed, n, True)} for n in (8, 64)}
            runs = [compare(old, fixed, reference, args.samples) for _ in range(args.repeats)]
    finally:
        if existing is None:
            del sys.modules[SHARED]
        else:
            sys.modules[SHARED] = existing
    report = {"baseline_revision": BASELINE, "gpu": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "triton": triton.__version__,
              "samples": args.samples, "graph_copies": 64, "runs": runs, "sass": asm}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
