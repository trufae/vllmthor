#!/usr/bin/env python3
"""Compare bounded gather and packed-key decoding in the default Light aligner."""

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

BASELINE = "8acd143b4aa163d6a11335e116f906d71db8ca51"
SOURCE = "light/kernels/routes.py"
SHARED = "vllm.models.inkling2.nvidia.ops.thor_alignment"
TUNING_SHAPES = ((8, 8, 128), (8, 64, 128), (64, 8, 128),
                 (63, 7, 13), (64, 64, 128), (80, 64, 128))
HELD_OUT_SHAPES = ((1, 1, 1), (9, 7, 13), (33, 16, 2048),
                   (64, 16, 128), (64, 128, 128))


def make_variants(source):
    signed = "keys = _sorted_route_keys(Ids, slot, N, E, WIDTH)"
    reduce_expert = "selected = tl.min(tl.where(slot == start, groups, E))"
    gather = ("at = tl.full((1,), 0, tl.int32) + tl.minimum(start, WIDTH - 1)\n"
              "    selected = tl.where(start < WIDTH, tl.gather(groups, at, axis=0).sum(0), E)")
    start = "start = tl.min(tl.where(boundary & (group_block == block), slot, WIDTH))"
    packed = ("packed = tl.min(tl.where(boundary & (group_block == block),\n"
              "                             (slot.to(tl.uint32) << 11) | groups, WIDTH << 11))\n"
              "    start = (packed >> 11).to(tl.int32)")
    expert_first = ("packed = tl.min(tl.where(boundary & (group_block == block),\n"
                    "                             groups * WIDTH + slot.to(tl.uint32), E * WIDTH))\n"
                    "    selected = packed // WIDTH\n"
                    "    start = tl.where(selected < E, (packed % WIDTH).to(tl.int32), WIDTH)")
    unsigned_source = source.replace(signed, signed + ".to(tl.uint32)", 1).replace(
        "tl.where(start < WIDTH, selected, -1)", "tl.where(start < WIDTH, selected.to(tl.int32), -1)", 1)
    return {"unsigned": unsigned_source,
            "gather": source.replace(reduce_expert, gather, 1),
            "unsigned_gather": unsigned_source.replace(reduce_expert, gather, 1),
            "packed": unsigned_source.replace(start, packed, 1).replace(
                reduce_expert, "selected = packed & 2047", 1),
            "packed_expert_first": unsigned_source.replace(start, expert_first, 1).replace(
                "    " + reduce_expert + "\n", "", 1)}


def shape_args(n, block, experts):
    cap = min(n * block, n + experts * (block - 1))
    return (n, experts, block, triton.next_power_of_2(n),
            triton.next_power_of_2(block), cap), (triton.cdiv(cap, block),)


def sass(module, n, block, experts):
    args, grid = shape_args(n, block, experts)
    kernel = module._small_routes
    ids = torch.zeros(n, device="cuda", dtype=torch.int32)
    options = {"PACKED_BOUNDARY": True} if getattr(module, "_PACKED_BOUNDARY", False) else {}
    compiled = kernel[grid](ids, ids.new_empty(args[-1]), ids.new_empty(grid[0]), ids.new_empty(1),
                            *args, num_warps=4, **options)
    listing = subprocess.check_output(
        ["nvdisasm", "-c", compiled.metadata_group[kernel.__name__ + ".cubin"]], text=True)
    ops = [m.group(1).strip() for m in re.finditer(r"/\*[0-9a-f]+\*/\s*(.+)", listing)]
    last_exit = max(i for i, op in enumerate(ops) if op.startswith("EXIT"))
    ops = ops[:last_exit + 1]
    return {"instruction_sites": len(ops), "barrier_sites": sum("BAR." in op for op in ops),
            "shuffle_sites": sum("SHFL." in op for op in ops), "registers": compiled.n_regs,
            "shared_bytes": compiled.metadata.shared,
            "instruction_sha256": hashlib.sha256("\n".join(ops).encode()).hexdigest()}


def compare(modules, reference, shapes, samples):
    rng = torch.Generator().manual_seed(110)
    rows = []
    for n, block, experts in shapes:
        mixed = torch.randint(-2, experts + 2, (n,), dtype=torch.int64, generator=rng)
        mixed[0] = 1 << 32
        patterns = {
            "same": torch.zeros(n, dtype=torch.int32),
            "spread": torch.arange(n, dtype=torch.int32) % experts,
            "invalid": torch.full((n,), -1, dtype=torch.int32),
            "mixed_int64": mixed,
        }
        for label, cpu_ids in patterns.items():
            ids = cpu_ids.cuda()
            ops = {name: partial(module.align, ids, block, experts, True, max_routes=80)
                   for name, module in modules.items()}
            expected = reference(cpu_ids, block, experts, True)
            for op in ops.values():
                for actual, want in zip(op(), expected, strict=True):
                    torch.testing.assert_close(actual.cpu(), want, atol=0, rtol=0)
            ops["duplicate_baseline"] = ops["baseline"]
            rows.append({"routes": n, "rows_per_block": block, "experts": experts, "pattern": label,
                         "graph": graph_times(ops, copies=64, samples=samples)})
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sweep", choices=("initial", "tuned"))
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1:
        parser.error("samples and repeats must be positive")
    torch.set_num_threads(1)
    reference = runpy.run_path(str(ROOT / "inkling-thor.py"))["thor_moe_align_block_size"]
    baseline = subprocess.check_output(["git", "show", f"{BASELINE}:{SOURCE}"], cwd=ROOT, text=True)
    shared = load_module("small_route_decode_shared", ROOT / "inkling_kernels/alignment.py")
    with TemporaryDirectory(prefix="small-route-decode-") as directory, patch.dict(sys.modules, {SHARED: shared}):
        sources = {"baseline": baseline}
        if args.sweep:
            variants = make_variants(baseline)
            if args.sweep == "initial":
                del variants["packed_expert_first"]
            sources.update(variants)
        else:
            sources["candidate"] = (ROOT / SOURCE).read_text()
        modules = {}
        for name, source in sources.items():
            path = Path(directory) / f"{name}.py"
            path.write_text(source)
            env = {"LIGHT_SMALL_ROUTE_SORT_ONCE": "0",
                   "LIGHT_SMALL_ROUTE_PACKED_BOUNDARY": "1" if name == "candidate" else "0"}
            with patch.dict(os.environ, env):
                modules[name] = load_module(f"small_route_decode_{name}", path)
        shapes = TUNING_SHAPES if args.sweep else TUNING_SHAPES + HELD_OUT_SHAPES
        asm = [{"routes": n, "rows_per_block": b, "experts": e,
                "variants": {name: sass(module, n, b, e) for name, module in modules.items()}}
               for n, b, e in shapes]
        if not args.sweep:
            candidate = modules["candidate"]
            with patch.object(candidate, "_PACKED_BOUNDARY", False):
                for row, (n, b, e) in zip(asm, shapes, strict=True):
                    row["variants"]["candidate_disabled"] = sass(candidate, n, b, e)
        runs = [compare(modules, reference, shapes, args.samples) for _ in range(args.repeats)]
    report = {"baseline_revision": BASELINE, "gpu": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "triton": triton.__version__,
              "samples": args.samples, "graph_copies": 64, "sass": asm, "runs": runs}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
