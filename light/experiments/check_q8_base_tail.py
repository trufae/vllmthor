#!/usr/bin/env python3
"""Compare a separate 256-coefficient tail with the packed INT8 base kernel."""

import argparse
from collections import Counter
from functools import partial
import hashlib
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

from check_q8_packed_base import (
    BF16, DEVICE, K, M, N, SOURCE, STOCK, cancellation_inputs, difference, disassemble,
    fixture, paired_picks,
)
from check_q8_single_row import ARGMAX_SOURCE, DSPARK_SOURCE, ROOT, graph_times, load_module

REVISION = "ad08f9f29bc0020995ea8f903c33b9e853b76c53"
LAYOUTS = (
    ("padded_three_stage", (32, 512, 4, 3, False, False)),
    ("tail_three_stage", (32, 512, 4, 3, True, False)),
    ("padded_four_stage", (32, 512, 4, 4, False, False)),
    ("tail_four_stage", (32, 512, 4, 4, True, False)),
    ("transposed_tail_four_stage", (32, 512, 4, 4, True, True)),
    ("transposed_padded_two_warp", (32, 512, 2, 4, False, True)),
    ("transposed_tail_two_warp", (32, 512, 2, 4, True, True)),
)


@triton.jit
def _dot_tile(X, W, rows, cols, start, acc, m, n, sx, sw,
              BK: tl.constexpr, TRANSPOSE: tl.constexpr, MASK_K: tl.constexpr):
    ks = start + tl.arange(0, BK)
    if TRANSPOSE:
        x_mask = rows[None, :] < m
        w_mask = cols[:, None] < n
        if MASK_K:
            x_mask &= ks[:, None] < 2304
            w_mask &= ks[None, :] < 2304
        x = tl.load(X + rows[None, :] * sx + ks[:, None], x_mask, other=0)
        q = tl.load(W + cols[:, None].to(tl.int64) * sw + ks[None, :], w_mask, other=0)
        return tl.dot(q.to(tl.bfloat16), x, acc)
    else:
        x_mask = rows[:, None] < m
        w_mask = cols[None, :] < n
        if MASK_K:
            x_mask &= ks[None, :] < 2304
            w_mask &= ks[:, None] < 2304
        x = tl.load(X + rows[:, None] * sx + ks[None, :], x_mask, other=0)
        q = tl.load(W + cols[None, :].to(tl.int64) * sw + ks[:, None], w_mask, other=0)
        return tl.dot(x, q.to(tl.bfloat16), acc)


@triton.jit
def _base_projection(X, W, S, Y, m, n, sx, sw, sy, BN: tl.constexpr, BK: tl.constexpr,
                     TAIL: tl.constexpr, TRANSPOSE: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    if TRANSPOSE:
        rows = tl.arange(0, 8)
        acc = tl.zeros((BN, 8), tl.float32)
    else:
        rows = tl.arange(0, 16)
        acc = tl.zeros((16, BN), tl.float32)
    if TAIL:
        for start in range(0, 2048, BK):
            acc = _dot_tile(X, W, rows, cols, start, acc, m, n, sx, sw, BK, TRANSPOSE, False)
        acc = _dot_tile(X, W, rows, cols, 2048, acc, m, n, sx, sw, 256, TRANSPOSE, False)
    else:
        for start in range(0, 2304, BK):
            acc = _dot_tile(X, W, rows, cols, start, acc, m, n, sx, sw, BK, TRANSPOSE, BK > 256)
    scales = tl.load(S + cols, cols < n, other=0)
    if TRANSPOSE:
        tl.store(Y + rows[None, :] * sy + cols[:, None], acc * scales[:, None],
                 (rows[None, :] < m) & (cols[:, None] < n))
    else:
        tl.store(Y + rows[:, None] * sy + cols[None, :], acc * scales[None, :],
                 (rows[:, None] < m) & (cols[None, :] < n))


def project(x, q, scales, *, layout, inspect=False, out_dtype=None):
    bn, bk, warps, stages, tail, transpose = layout
    if x.stride(1) != 1:
        x = x.contiguous()
    m, n = x.shape[0], q.shape[0]
    y = x.new_empty((m, n), dtype=out_dtype or x.dtype)
    kernel = _base_projection[(triton.cdiv(n, bn),)](
        x, q, scales, y, m, n, x.stride(0), q.stride(0), y.stride(0),
        bn, bk, tail, transpose, num_warps=warps, num_stages=stages,
    )
    return kernel if inspect else y


def sass(kernel):
    path = kernel.metadata_group[kernel.metadata.name + ".cubin"]
    listing = subprocess.check_output(["nvdisasm", "-c", path], text=True)
    ops = Counter(m[1].split(".")[0] for m in re.finditer(
        r"/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]+)", listing))
    ir = [line.strip() for line in kernel.asm["ttgir"].splitlines()
          if "tt.dot" in line or "scf.for" in line]
    return {"shared_bytes": kernel.metadata.shared, "registers": kernel.n_regs,
            "spills": kernel.n_spills, "sites": dict(sorted(ops.items())), "dot_ir": ir}


def sweep(stock, samples):
    inputs, cancel = fixture(48121), cancellation_inputs()
    old = stock.gemv_q8
    expected, expected_cancel = old(*inputs), old(*cancel)
    calls = {"baseline": partial(old, *inputs), "duplicate_baseline": partial(old, *inputs)}
    layouts = [(bn, 512, warps, stages, tail, transposed)
               for transposed in (False, True) for bn, warps in ((32, 2), (32, 4), (64, 4))
               for stages in (2, 3, 4) for tail in (False, True)]
    layouts += [(32, 256, 4, stages, False, transposed)
                for transposed in (False, True) for stages in (2, 3, 4)]
    results = {}
    for layout in layouts:
        name = "/".join(map(str, layout))
        op = partial(project, layout=layout)
        row = {"layout": layout}
        try:
            row.update(tuning=difference(expected, op(*inputs)),
                       cancellation=difference(expected_cancel, op(*cancel)),
                       sass=sass(op(*inputs, inspect=True)))
            if not any(row[key]["different_bf16"] for key in ("tuning", "cancellation")):
                calls[name] = partial(op, *inputs)
        except (triton.CompilationError, triton.OutOfResources) as error:
            row["error"] = str(error)
        results[name] = row
    return {"seed": 48121, "cases": results, "projection": graph_times(calls, 8, samples),
            "graph_copies": 8}


def boundary_cancellation():
    n = 16385
    x = torch.zeros((M, K), device=DEVICE, dtype=BF16)
    x[:, 1024] = 2**30
    x[:, 2048] = -(2**30)
    x[:, 2112] = 1
    q = torch.zeros((n, K), device=DEVICE, dtype=torch.int8)
    q[0, 2112] = 1
    q[1, (1024, 2048, 2112)] = 1
    scales = torch.ones(n, device=DEVICE)
    scales[0] = 0.5
    return x, q, scales


def compare(stock, vllm, samples):
    baseline = stock.gemv_q8
    ops = {"baseline": baseline, "duplicate_baseline": baseline}
    ops.update({name: partial(project, layout=layout) for name, layout in LAYOUTS})
    inputs = fixture(48122)
    x, q, scales = fixture(48123, 16385)
    xa = x.new_empty((M, K * 2))
    qa = q.new_empty((q.shape[0], K + 16))
    xa[:, ::2].copy_(x)
    qa[:, :K].copy_(q)
    cases = {"48122": inputs, "48123": fixture(48123), "48124": fixture(48124),
             "cancellation": cancellation_inputs(), "strided_tail": (xa[:, ::2], qa[:, :K], scales),
             "coefficient_tail": boundary_cancellation()}
    checks = {}
    for label, case in cases.items():
        ref = baseline(*case)
        checks[label] = {name: difference(ref, op(*case)) for name, op in ops.items()
                         if name != "baseline"}
    case = cases["coefficient_tail"]
    ref = baseline(*case, out_dtype=torch.float32)
    fp32 = {name: int((op(*case, out_dtype=torch.float32).view(torch.int32) !=
                       ref.view(torch.int32)).sum().item())
            for name, op in ops.items() if name != "baseline"}
    result = {"seed": 48122, "checks": checks, "tail_cancellation_fp32_mismatches": fp32,
              "tail_cancellation_winners": ref.argmax(1).tolist()}
    ops = {name: op for name, op in ops.items() if name == "baseline" or (
        fp32[name] == 0 and all(not (cases[name]["different_bf16"] or cases[name]["different_argmax"])
                               for cases in checks.values()))}
    if not any(name in ops for name, _ in LAYOUTS):
        return result

    result["seven_picks"] = paired_picks(stock, ops, inputs, vllm, samples, require_identical=True)
    if result["seven_picks"]["graph"]:
        result["projection"] = graph_times({name: partial(op, *inputs) for name, op in ops.items()}, 16, samples)
        result["sass"] = {"baseline": disassemble(stock, STOCK)}
        result["sass"].update({name: sass(ops[name](*inputs, inspect=True))
                               for name, _ in LAYOUTS if name in ops})
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vllm-source", type=Path)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1:
        parser.error("samples and repeats must be positive")
    if not args.sweep and (args.vllm_source is None or
                           not all((args.vllm_source / path).is_file() for path in (DSPARK_SOURCE, ARGMAX_SOURCE))):
        parser.error("supply --vllm-source with the Light-patched vLLM package")
    with TemporaryDirectory(prefix="q8-base-tail-") as directory:
        path = Path(directory) / "gemv_q8.py"
        path.write_bytes(subprocess.check_output(["git", "show", f"{REVISION}:{SOURCE}"], cwd=ROOT))
        with patch.dict(os.environ, {"INKLING2_DRAFT_FOLD_KERNEL": "transpose8"}):
            stock = load_module("q8_tail_stock", path)
        report = {"baseline_revision": REVISION, "shape_mnk": [M, N, K], "fold": stock._FOLD_KERNEL,
                  "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                  "triton": triton.__version__, "samples": args.samples}
        if args.sweep:
            report.update(sweep(stock, args.samples))
        else:
            report["vllm_sources"] = {str(path): hashlib.sha256((args.vllm_source / path).read_bytes()).hexdigest()
                                      for path in (DSPARK_SOURCE, ARGMAX_SOURCE)}
            report["graph_copies"] = {"projection": 16, "seven_picks": 8}
            report["runs"] = [compare(stock, args.vllm_source, args.samples) for _ in range(args.repeats)]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not args.sweep and any("projection" not in run for run in report["runs"]):
        raise SystemExit(f"Numerical or token check failed. See {args.output}")


if __name__ == "__main__":
    main()
