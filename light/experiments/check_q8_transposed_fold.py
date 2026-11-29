#!/usr/bin/env python3
"""Compare the eight-wide packed INT8 fold with the two-stage fold on Thor."""

import argparse
from functools import partial
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from check_q8_single_row import (
    ARGMAX_SOURCE, BF16, DEVICE, DSPARK_SOURCE, K, ROOT, binding_checks, cancellation_case,
    compare, dependent_picks, graph_times, held_out, load_module, weights_and_input,
)

REVISION = "164ef73c09437f61715ccc115ac66b4679158bcd"
SOURCE = "inkling_kernels/gemv_q8.py"
TUNED = (64, 128, 8, True, 2, 2)


@triton.jit
def _transpose_layout(X, W, S, B, Y, N, K, SW,
                      BN: tl.constexpr, BK: tl.constexpr, POSITIONS: tl.constexpr,
                      FIXED_K: tl.constexpr, CARRY: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    pos = tl.arange(0, POSITIONS)
    acc = tl.zeros((BN, POSITIONS), tl.float32)
    limit = 256 if FIXED_K else K
    for start in range(0, limit, BK):
        ks = start + tl.arange(0, BK)
        w = tl.load(W + cols[:, None].to(tl.int64) * SW + ks[None, :],
                    (cols[:, None] < N) & (ks[None, :] < limit), other=0)
        x = tl.load(X + ks[:, None] + pos[None, :] * limit,
                    (ks[:, None] < limit) & (pos[None, :] == 0), other=0)
        if CARRY:
            acc = tl.dot(w.to(tl.bfloat16), x, acc)
        else:
            acc += tl.dot(w.to(tl.bfloat16), x)
    scale = tl.load(S + cols, cols < N, other=0)
    bias = tl.load(B + cols, cols < N, other=0).to(tl.float32)
    acc = acc * scale[:, None] + bias[:, None]
    tl.store(Y + cols[:, None] + pos[None, :] * N, acc,
             (cols[:, None] < N) & (pos[None, :] == 0))


def transpose(x, q, scale, bias, *, layout, carry=False, out_dtype=None, inspect=False):
    bn, bk, pos, fixed_k, warps, stages = layout
    n, k = q.shape
    out = x.new_empty((1, n), dtype=out_dtype or x.dtype)
    compiled = _transpose_layout[(triton.cdiv(n, bn),)](
        x.contiguous(), q, scale, bias, out, n, k, q.stride(0),
        bn, bk, pos, fixed_k, carry, num_warps=warps, num_stages=stages,
    )
    return compiled if inspect else out


def sass(compiled):
    cubin = compiled.metadata_group[compiled.metadata.name + ".cubin"]
    listing = subprocess.check_output(["nvdisasm", "-c", cubin], text=True)
    return {"shared_bytes": compiled.metadata.shared, "registers": compiled.n_regs,
            "spills": compiled.n_spills,
            "mma_sites": len(re.findall(r"\bHMMA\.", listing)),
            "barrier_sites": len(re.findall(r"\bBAR\.", listing)),
            "async_load_sites": len(re.findall(r"\bLDGSTS\.", listing))}


def cross_tile_cancellation(n=4097):
    x = torch.zeros((1, K), device=DEVICE, dtype=BF16)
    x[0, 0] = 2**30
    x[0, 128] = -(2**30)
    x[0, 160] = 1
    q = torch.zeros((n, K), device=DEVICE, dtype=torch.int8)
    q[1, (0, 128, 160)] = 1
    scale = torch.ones(n, device=DEVICE, dtype=torch.float32)
    bias = torch.full((n,), -1, device=DEVICE, dtype=BF16)
    bias[0], bias[1] = 0.5, 0
    return x, q, scale, bias


def wide_exponents():
    rng = torch.Generator(device=DEVICE).manual_seed(41321)
    n = 32768
    x = torch.ldexp(torch.rand((1, K), generator=rng, device=DEVICE) - 0.5,
                    torch.randint(-30, 40, (1, K), generator=rng, device=DEVICE)).to(BF16)
    q = torch.randint(-127, 128, (n, K), generator=rng, device=DEVICE, dtype=torch.int8)
    scale = torch.rand(n, generator=rng, device=DEVICE, dtype=torch.float32) + 0.25
    bias = torch.randn(n, generator=rng, device=DEVICE, dtype=BF16)
    return x, q, scale, bias


def check_layouts(baseline, inputs, samples):
    layouts = [(bn, 256, 8, fixed, warps, stages)
               for bn in (16, 32, 64, 128) for warps in (1, 2, 4)
               for fixed, stages in ((False, 2), (False, 3), (True, 2))]
    layouts += [(bn, bk, pos, fixed, warps, 2)
                for bn, warps in ((32, 2), (64, 2), (64, 4), (128, 4))
                for bk, pos, fixed in ((256, 16, False), (128, 8, False), (128, 8, True))]
    cancel = cancellation_case()
    calls = {"baseline": partial(baseline, *inputs), "duplicate_baseline": partial(baseline, *inputs)}
    cases = {}
    for layout in layouts:
        name = "/".join(map(str, layout))
        op = partial(transpose, layout=layout)
        pair = {"baseline": baseline, name: op}
        row = {"layout": layout}
        try:
            row["tuning"] = compare(pair, inputs)[name]
            row["cancellation"] = compare(pair, cancel)[name]
            row["sass"] = sass(op(*inputs, inspect=True))
            if all(row[key]["different_values"] == 0 for key in ("tuning", "cancellation")):
                calls[name] = partial(op, *inputs)
        except triton.CompilationError as exc:
            row["compile_error"] = str(exc)
        cases[name] = row
    return {"cases": cases, "graph_copies": 16, "projection": graph_times(calls, 16, samples)}


def check_tile_split(baseline, inputs, samples):
    ops = {"baseline": baseline, "duplicate_baseline": baseline,
           "split": partial(transpose, layout=TUNED),
           "carry": partial(transpose, layout=TUNED, carry=True),
           "full": partial(transpose, layout=(64, 256, 8, True, 4, 2), carry=True)}
    fp32 = {name: partial(op, out_dtype=torch.float32) for name, op in ops.items()}
    directed = {name: {"bf16": compare(ops, case), "fp32": compare(fp32, case)}
                for name, case in (("cross_tile_cancellation", cross_tile_cancellation()),
                                   ("wide_exponents", wide_exponents()))}
    sizes = {}
    x, q, scale, bias = inputs
    for n in (1024, 4097, 8192, 32768, 49152):
        reps = triton.cdiv(n, q.shape[0])
        case = x, q.repeat(reps, 1)[:n], scale.repeat(reps)[:n], bias.repeat(reps)[:n]
        checks = compare(ops, case)
        calls = {name: partial(op, *case) for name, op in ops.items()
                 if name == "baseline" or checks[name]["different_values"] == 0}
        sizes[n] = {"comparison": checks, "projection": graph_times(calls, 32, samples)}
    return {"directed": directed, "sizes": sizes, "graph_copies": 32}


def check_replay(baseline, candidate, inputs):
    x, q, scale, bias = inputs
    n = 8193
    x_backing = x.new_zeros((1, K * 2))
    x_view = x_backing[:, ::2]
    x_view.copy_(x)
    q_backing = q.new_empty((n, K + 16))
    q_view = q_backing[:, :K]
    q_view.copy_(q[:n])
    scale, bias = scale[:n].clone(), bias[:n].clone()
    args = x_view, q_view, scale, bias
    initial = compare({"baseline": baseline, "candidate": candidate}, args)["candidate"]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = candidate(*args)
    replays = []
    for _ in range(2):
        x_view.neg_()
        q_view[::7, ::5].zero_()
        scale.mul_(0.5)
        bias.neg_()
        graph.replay()
        expected = baseline(*args)
        replays.append({"output_values": actual.numel(),
                        "different_values": (actual.view(torch.int16) != expected.view(torch.int16)).sum().item(),
                        "winner": actual.argmax().item(), "baseline_winner": expected.argmax().item()})
    return {"initial": initial, "replays": replays}


def compare_wrappers(stock, candidate, inputs, samples, vllm):
    baseline = stock.gemv_q8
    ops = {"baseline": baseline, "candidate": candidate.gemv_q8}
    held = held_out(stock, ops)
    binding = binding_checks(baseline, candidate.gemv_q8, inputs)
    replay = check_replay(baseline, candidate.gemv_q8, inputs)
    directed = {
        "wide_exponents": compare(ops, wide_exponents())["candidate"],
        "cross_tile_cancellation": compare(ops, cross_tile_cancellation(8192))["candidate"],
    }
    tuning = compare(ops, inputs)["candidate"]
    checks = [tuning, *binding.values(), *directed.values(), replay["initial"], *replay["replays"],
              held["cancellation"]["candidate"]]
    checks.extend(row["candidate"] for seed, cases in held.items() if seed != "cancellation" for row in cases)
    result = {"tuning": tuning, "held_out": held, "binding": binding, "replay": replay, "directed": directed}
    if not all(check["different_values"] == 0 and check["winner"] == check["baseline_winner"] for check in checks):
        return result

    ops["duplicate_baseline"] = baseline
    picks = dependent_picks(ops, inputs, samples, vllm, require_identical=True)
    result["seven_picks"] = picks
    if picks["graphs"]:
        result["projection"] = graph_times({name: partial(op, *inputs) for name, op in ops.items()}, 16, samples)
        x, q, scale, bias = inputs
        out = x.new_empty((1, q.shape[0]))
        grid = (triton.cdiv(q.shape[0], 64),)
        original = stock._gemv_q8_kernel[(*grid, 1)](
            x, q, scale, bias, out, 1, q.shape[0], K, x.stride(0), q.stride(0), out.stride(0),
            HAS_BIAS=True, BN=64, BK=256, MP=16, num_warps=4, num_stages=2,
        )
        optimized = candidate._gemv_q8_transposed_fold[grid](
            x, q, scale, bias, out, q.shape[0], q.stride(0), BN=64, num_warps=2, num_stages=2,
        )
        result["sass"] = {"baseline": sass(original), "candidate": sass(optimized)}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vllm-source", type=Path, help="Path to the Light-patched vLLM package")
    parser.add_argument("--sweep", choices=("layouts", "tile-split"))
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1:
        parser.error("samples and repeats must be positive")

    vllm = args.vllm_source
    if not args.sweep and vllm is None:
        vllm = ROOT / "light/allkernels/py/vllm"
        if not vllm.is_dir():
            spec = find_spec("vllm")
            if spec and spec.origin:
                vllm = Path(spec.origin).parent
    if not args.sweep and not all((vllm / path).is_file() for path in (DSPARK_SOURCE, ARGMAX_SOURCE)):
        parser.error("pass --vllm-source with the Light-patched vLLM package directory")

    with TemporaryDirectory(prefix="q8-transposed-baseline-") as directory:
        path = Path(directory) / "gemv_q8.py"
        path.write_bytes(subprocess.check_output(["git", "show", f"{REVISION}:{SOURCE}"], cwd=ROOT))
        with patch.dict(os.environ, {"INKLING2_DRAFT_FOLD_KERNEL": "stages2"}):
            stock = load_module("q8_transpose_baseline", path)
        inputs = weights_and_input(stock, 20261129)
        report = {"baseline_revision": REVISION, "gpu": torch.cuda.get_device_name(),
                  "torch": str(torch.__version__), "triton": triton.__version__, "samples": args.samples}
        if args.sweep == "layouts":
            report.update(check_layouts(stock.gemv_q8, inputs, args.samples))
        elif args.sweep == "tile-split":
            report.update(check_tile_split(stock.gemv_q8, inputs, args.samples))
        else:
            with patch.dict(os.environ, {"INKLING2_DRAFT_FOLD_KERNEL": "transpose8"}):
                candidate = load_module("q8_transpose_candidate", ROOT / SOURCE)
            report["vllm_sources"] = {str(path): hashlib.sha256((vllm / path).read_bytes()).hexdigest()
                                      for path in (DSPARK_SOURCE, ARGMAX_SOURCE)}
            report["graph_copies"] = {"projection": 16, "seven_picks": 8}
            report["runs"] = [compare_wrappers(stock, candidate, inputs, args.samples, vllm)
                              for _ in range(args.repeats)]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not args.sweep and any("projection" not in run for run in report["runs"]):
        raise SystemExit(f"Numerical or token check failed. See {args.output}")


if __name__ == "__main__":
    main()
