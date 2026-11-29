#!/usr/bin/env python3
"""Time the ROUTE1 fix on equivalent packed and stride-two route inputs."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
import triton

from check_q8_single_row import ROOT, graph_times, load_module

BASELINE = "3cb8c3d731bdb00139f37692ba73dcf22a91a963"
SMALL = "light/kernels/routes.py"
SHARED = "inkling_kernels/alignment.py"
INSTALLED = "vllm.models.inkling2.nvidia.ops.thor_alignment"


def align(routes, shared, ids):
    original = sys.modules.get(INSTALLED)
    sys.modules[INSTALLED] = shared
    try:
        return routes.align(ids, 8, 128, True)
    finally:
        if original is None:
            del sys.modules[INSTALLED]
        else:
            sys.modules[INSTALLED] = original


def compare(old, new, samples):
    rows = []
    for n in (8, 64, 128, 512):
        for pattern in ("same", "mixed"):
            backing = torch.ones((n, 2), dtype=torch.int32, device="cuda")
            strided = backing[:, 0].view(-1, 8)
            if pattern == "same":
                strided.zero_()
            else:
                strided.copy_((torch.arange(n, dtype=torch.int32, device="cuda") % 9 - 1).view_as(strided))
            packed = strided.contiguous()
            assert packed.reshape(-1).contiguous().data_ptr() == packed.data_ptr()
            assert strided.reshape(-1).stride(0) == 2
            ops = {
                "baseline_packed": partial(align, *old, packed),
                "duplicate_baseline_packed": partial(align, *old, packed),
                "fixed_packed": partial(align, *new, packed),
                "fixed_strided": partial(align, *new, strided),
            }
            expected = ops["baseline_packed"]()
            for name in ("fixed_packed", "fixed_strided"):
                actual = ops[name]()
                assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True)), (n, pattern, name)
            rows.append({
                "routes": n,
                "pattern": pattern,
                "dispatch": "small" if n <= 64 else "shared_decode" if n <= 256 else "shared_prefill",
                "graph": graph_times(ops, copies=64, samples=samples),
            })
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1:
        parser.error("samples and repeats must be positive")
    with TemporaryDirectory(prefix="route-layout-baseline-") as folder:
        old, new = [], []
        for name, source in (("routes", SMALL), ("alignment", SHARED)):
            path = Path(folder) / (name + "_before.py")
            path.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE}:{source}"], cwd=ROOT))
            old.append(load_module(name + "_before", path))
            new.append(load_module(name + "_after", ROOT / source))
        runs = [compare(old, new, args.samples) for _ in range(args.repeats)]
    report = {"baseline_revision": BASELINE, "gpu": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "triton": triton.__version__,
              "experts": 128, "rows_per_block": 8, "graph_copies": 64,
              "samples": args.samples, "runs": runs}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
