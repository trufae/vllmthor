#!/usr/bin/env python3
"""Compare indexed Q8 fold stages and warp layouts on Thor."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

from check_batch_winner import (
    BF16, CASES, DEVICE, FULL, MODULE, RANK, SHORTLIST, VLLM_MARKOV,
    check_replays, fixture, make_spec, normal, q8, set_slots,
)
from check_q8_single_row import ARGMAX_SOURCE, DSPARK_SOURCE, ROOT, graph_times, load_functions, load_module

BASELINE_REVISION = "d49d619440b4e0aca8933efdca647ea0737c09be"
LAYOUTS = {"baseline": (64, 4, 3), "stages2": (64, 4, 2), "warps2": (64, 2, 3)}
SWEEP = ((64, 4, 3), (64, 4, 2), (64, 4, 1), (32, 2, 2), (32, 4, 2), (32, 4, 3),
         (64, 2, 2), (64, 2, 3), (128, 4, 2), (128, 4, 3), (128, 4, 1), (128, 8, 3),
         (64, 8, 3), (16, 2, 3))


def stage_projection(baseline, layout, hidden, weights, ids, slots, bias=None):
    requests, steps, width = hidden.shape
    weight, scale = weights
    if (steps != 1 or width != RANK or bias is None or weight.dtype != torch.int8
            or scale.dtype != torch.float32 or hidden.dtype != BF16 or bias.dtype != BF16):
        return baseline.indexed_q8(hidden, weights, ids, slots, bias)
    bn, warps, stages = layout
    size = ids.shape[1]
    out = hidden.new_empty((requests, 1, size))
    baseline._indexed_q8[(triton.cdiv(size, bn), requests)](
        hidden.contiguous(), weight, scale, bias, ids, slots, out, size, RANK, 1, bn, RANK, True,
        num_warps=warps, num_stages=stages,
    )
    return out


def disassembly(baseline, layout):
    bn, warps, stages = layout
    compiled = baseline._indexed_q8.warmup(
        BF16, torch.int8, torch.float32, BF16, torch.int64, torch.int64, BF16,
        SHORTLIST, RANK, 1, bn, RANK, True, grid=(triton.cdiv(SHORTLIST, bn), 4),
        num_warps=warps, num_stages=stages,
    )
    cubin = compiled.metadata_group["_indexed_q8.cubin"]
    asm = subprocess.check_output(["nvdisasm", "-c", cubin], text=True)
    instructions = [m.group(1).strip() for m in re.finditer(r"/\*[0-9a-f]+\*/\s*(.+)", asm)]
    resources = subprocess.check_output(["cuobjdump", "--dump-resource-usage", cubin], text=True)
    return {
        "layout": layout,
        "dynamic_shared_bytes": compiled.metadata.shared,
        "instructions": len(instructions),
        "instruction_sha256": hashlib.sha256("\n".join(instructions).encode()).hexdigest(),
        "hmma_sites": sum("HMMA" in op for op in instructions),
        "async_copy_sites": sum("LDGSTS" in op for op in instructions),
        "cta_barrier_sites": sum("BAR.SYNC" in op for op in instructions),
        "cubin_resources": resources.strip(),
    }


def compare(outputs):
    expected = outputs["baseline"].view(torch.int16)
    return {"values": expected.numel(), "different_bf16_values": {
        name: int((output.view(torch.int16) != expected).sum().item())
        for name, output in outputs.items() if name != "baseline"
    }}


def run_sweep(baseline, samples):
    torch.manual_seed(31049)
    table = torch.stack([torch.randperm(FULL, device=DEVICE)[:SHORTLIST].sort().values for _ in range(4)])
    weights, bias = q8(RANK), normal(FULL) * 0.03
    ops = {"baseline": baseline.indexed_q8}
    ops.update({"/".join(map(str, cfg)): partial(stage_projection, baseline, cfg) for cfg in SWEEP})
    batches = {}
    for requests, orders in CASES.items():
        hidden = normal(requests, 1, RANK) * 0.25
        slots = torch.tensor(orders[0], device=DEVICE)
        calls = {name: partial(op, hidden, weights, table, slots, bias) for name, op in ops.items()}
        batches[requests] = {"checks": compare({name: op() for name, op in calls.items()}),
                             "fold": graph_times(calls, copies=16, samples=samples)}
    return {"seed": 31049, "batches": batches,
            "sass": {name: disassembly(baseline, cfg) for name, cfg in LAYOUTS.items()}}


def compare_replays(ops, hidden, weights, table, bias, orders):
    slots = torch.tensor(orders[0], device=DEVICE).clamp_min(0)
    ids = table.clone()
    graphs, outputs = {}, {}
    for name, op in ops.items():
        op(hidden, weights, ids, slots, bias)
        torch.cuda.synchronize()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            outputs[name] = op(hidden, weights, ids, slots, bias)
    checks = []
    for i, order in enumerate(orders):
        slots.copy_(torch.tensor(order, device=DEVICE).clamp_min(0))
        ids.copy_(table.roll(i, dims=0))
        for graph in graphs.values():
            graph.replay()
        checks.append({"slots": order, "table_rotation": i, **compare(outputs)})
    return checks


def cancellation_inputs(requests):
    x = torch.full((requests, 1, RANK), 2.**-20, device=DEVICE, dtype=BF16)
    x[..., ::3] = 1
    x[..., 1::3] = -1
    q = torch.zeros((FULL, RANK), device=DEVICE, dtype=torch.int8)
    rng = torch.Generator(device=DEVICE).manual_seed(17)
    first, second, third = (torch.randint(0, 85, (3, FULL), device=DEVICE, generator=rng) * 3).unbind()
    row = torch.arange(FULL, device=DEVICE)
    q[row, first] = 127
    q[row, second + 1] = 127
    q[row, third + 2] = 1
    return x, (q, torch.ones(FULL, device=DEVICE)), torch.zeros(FULL, device=DEVICE, dtype=BF16)


def run_matched(args, baseline, stage_module, tuned):
    markov = load_functions(args.vllm_source / DSPARK_SOURCE,
                            {"_round_bf16", "_markov_gate_kernel", "markov_gate",
                             "_add_softcap_kernel", "add_softcap"})
    greedy = load_functions(args.vllm_source / ARGMAX_SOURCE,
                            {"_argmax_partial", "_argmax_finish", "greedy_argmax"})["greedy_argmax"]
    packed = load_module("indexed_fold_packed", ROOT / "inkling_kernels/gemv_q8.py").gemv_q8
    torch.manual_seed(31050)
    model, table = fixture(packed, markov, greedy)
    weights = model.model.markov_head.fold_q8
    bias = model.model.markov_head.fold_bias
    modules = {"baseline": baseline, "stages2": stage_module, "warps2": tuned}
    ops = {name: module.indexed_q8 for name, module in modules.items()}
    batches = {}
    with patch.dict(sys.modules, {VLLM_MARKOV: SimpleNamespace(markov_gate=markov["markov_gate"])}):
        for requests, orders in CASES.items():
            x = normal(requests, 1, RANK) * 0.25
            checks = compare_replays(ops, x, weights, table, bias, orders)
            slots = torch.tensor(orders[0], device=DEVICE)
            fold = graph_times({name: partial(op, x, weights, table, slots, bias) for name, op in ops.items()},
                               copies=16, samples=args.samples)
            spec, hidden = make_spec(model, table, requests)
            set_slots(spec, orders[0])
            chain_ops = {name: partial(module.sample_scoped, spec, "rows", requests, hidden)
                         for name, module in modules.items()}
            ids = check_replays(chain_ops, spec, table, orders)
            chain = graph_times(chain_ops, copies=4, samples=args.samples)
            batches[requests] = {"bf16_replays": checks, "draft_replays": ids, "fold": fold, "chain": chain}
            print(requests, {"fold": {n: v["median_us"] for n, v in fold.items()},
                             "chain": {n: v["median_us"] for n, v in chain.items()}}, flush=True)
            if requests == 4:
                fused_ops = {name: partial(module.sample_scoped, spec, "rows", requests, hidden, winner_lookup="fused")
                             for name, module in modules.items()}
                fused_checks = check_replays(fused_ops, spec, table, orders)
    x, weights, bias = cancellation_inputs(4)
    cancellation = compare({name: op(x, weights, table, slots, bias) for name, op in ops.items()})
    tail = compare({name: op(x, weights, table[:, :4097].contiguous(), slots, bias) for name, op in ops.items()})
    for check in [cancellation, tail, *(check for b in batches.values() for check in b["bf16_replays"])]:
        assert not any(check["different_bf16_values"].values()), check
    return {"seed": 31050, "batches": batches, "cancellation": cancellation,
            "partial_tile": tail, "fused_winner_replays": fused_checks}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vllm-source", type=Path, help="Light-patched vllm package directory for the full draft check")
    parser.add_argument("--sweep", action="store_true", help="Run the tuning-input layout sweep only")
    parser.add_argument("--samples", type=int, default=21)
    args = parser.parse_args()
    if args.samples < 1 or (not args.sweep and args.vllm_source is None):
        parser.error("use a positive --samples and supply --vllm-source for the full draft check")
    with TemporaryDirectory(prefix="indexed-fold-baseline-") as directory:
        source = Path(directory) / MODULE.name
        source.write_bytes(subprocess.check_output(
            ["git", "show", f"{BASELINE_REVISION}:{MODULE}"], cwd=ROOT,
        ))
        baseline = load_module("indexed_fold_baseline", source)
        if args.sweep:
            report = run_sweep(baseline, args.samples)
        else:
            stage_module = load_module("indexed_fold_stages2", source)
            stage_module.indexed_q8 = partial(stage_projection, baseline, LAYOUTS["stages2"])
            with patch.dict(os.environ, {"LIGHT_INDEXED_FOLD_WARPS": "2"}):
                tuned = load_module("indexed_fold_warps2", ROOT / MODULE)
            report = run_matched(args, baseline, stage_module, tuned)
            report["source_sha256"] = {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (ROOT / MODULE, args.vllm_source / DSPARK_SOURCE, args.vllm_source / ARGMAX_SOURCE)
            }
            report["sass"] = {name: disassembly(baseline, cfg) for name, cfg in LAYOUTS.items()}
        report.update(baseline_revision=BASELINE_REVISION, gpu=torch.cuda.get_device_name(),
                      torch=str(torch.__version__), triton=triton.__version__, samples=args.samples)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
