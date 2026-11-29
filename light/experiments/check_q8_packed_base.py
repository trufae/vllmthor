#!/usr/bin/env python3
"""Sweep and validate packed Q8 base-projection layouts on Thor."""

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

from check_q8_single_row import ARGMAX_SOURCE, DSPARK_SOURCE, ROOT, graph_times, load_functions, load_module

BASELINE_REVISION = "52d0e286df74cb4ae56062ea91b3e25861341e24"
SOURCE = "inkling_kernels/gemv_q8.py"
M, N, K, RANK = 7, 32768, 2304, 256
DEVICE, BF16 = "cuda", torch.bfloat16
STOCK = (32, 512, 4, 3, 16, "normal")
STAGE4 = (32, 512, 4, 4, 16, "normal")


@triton.jit
def _transposed(X, W, S, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                BN: tl.constexpr, BK: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.arange(0, 8)
    acc = tl.zeros((BN, 8), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        w = tl.load(W + cols[:, None].to(tl.int64) * K + k[None, :],
                    (cols[:, None] < N) & (k[None, :] < K), other=0)
        x = tl.load(X + rows[None, :] * K + k[:, None],
                    (rows[None, :] < M) & (k[:, None] < K), other=0)
        acc += tl.dot(w.to(tl.bfloat16), x)
    acc *= tl.load(S + cols, cols < N, other=0)[:, None]
    tl.store(Y + rows[None, :] * N + cols[:, None], acc,
             (cols[:, None] < N) & (rows[None, :] < M))


def variants(sweep):
    if sweep == "stages":
        return [(32, 512, warps, stages, 16, "normal")
                for warps in (2, 4, 8) for stages in (1, 2, 3, 4, 5)]
    pairs = ((2, 2), (4, 2), (4, 3), (4, 4))
    if sweep == "tiles":
        return [STOCK, STAGE4] + [
            (bn, bk, warps, stages, 16, "normal")
            for bn, bk in ((16, 512), (32, 256), (64, 256), (64, 512), (128, 256)) for warps, stages in pairs
        ]
    return [STOCK, STAGE4] + [
        (bn, bk, warps, stages, 8, "normal")
        for bn, bk in ((32, 512), (32, 256), (64, 512)) for warps, stages in pairs
    ] + [
        (bn, bk, warps, stages, 8, "transposed")
        for bn, bk in ((32, 512), (64, 256), (64, 512), (128, 256)) for warps, stages in ((2, 2), (4, 3))
    ]


def projected(stock, layout, x, q, scales):
    bn, bk, warps, stages, mp, orientation = layout
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = q.shape[0]
    y = x.new_empty((m, n))
    if orientation == "transposed":
        _transposed[(triton.cdiv(n, bn),)](x, q, scales, y, m, n, k, bn, bk,
                                           num_warps=warps, num_stages=stages)
    else:
        stock._gemv_q8_kernel[(triton.cdiv(n, bn), triton.cdiv(m, mp))](
            x, q, scales, None, y, m, n, k, x.stride(0), q.stride(0), y.stride(0),
            HAS_BIAS=False, BN=bn, BK=bk, MP=mp, num_warps=warps, num_stages=stages,
        )
    return y


def disassemble(stock, layout):
    bn, bk, warps, stages, mp, orientation = layout
    if orientation == "transposed":
        compiled = _transposed.warmup(BF16, torch.int8, torch.float32, BF16, M, N, K, bn, bk,
                                       grid=(N // bn,), num_warps=warps, num_stages=stages)
    else:
        compiled = stock._gemv_q8_kernel.warmup(
            BF16, torch.int8, torch.float32, None, BF16, M, N, K, K, K, N,
            HAS_BIAS=False, BN=bn, BK=bk, MP=mp, grid=(N // bn, 1), num_warps=warps, num_stages=stages,
        )
    path = compiled.metadata_group[compiled.metadata.name + ".cubin"]
    asm = subprocess.check_output(["nvdisasm", "-c", path], text=True)
    instructions = [m.group(1).strip() for m in re.finditer(r"/\*[0-9a-f]+\*/\s*(.+)", asm)]
    opcodes = (re.match(r"(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]+)", line) for line in instructions)
    sites = Counter(op.group(1).split(".")[0] for op in opcodes if op)
    return {"shared_bytes": compiled.metadata.shared, "sites": dict(sorted(sites.items())),
            "instruction_sha256": hashlib.sha256("\n".join(instructions).encode()).hexdigest(),
            "resources": subprocess.check_output(["cuobjdump", "--dump-resource-usage", path], text=True).strip()}


def fixture(seed, n=N):
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn((M, K), device=DEVICE, dtype=BF16, generator=rng) * 0.125
    q = torch.randint(-127, 128, (n, K), device=DEVICE, dtype=torch.int8, generator=rng)
    scales = torch.rand(n, device=DEVICE, generator=rng) * 0.0002
    return x, q, scales


def difference(ref, actual):
    return {"values": ref.numel(),
            "different_bf16": int((actual.view(torch.int16) != ref.view(torch.int16)).sum().item()),
            "different_argmax": int((actual.argmax(1) != ref.argmax(1)).sum().item())}


def run_sweep(stock, sweep, samples):
    inputs = fixture(48121)
    expected = stock.gemv_q8(*inputs)
    calls = {"baseline": partial(stock.gemv_q8, *inputs)}
    results = []
    for layout in variants(sweep):
        name = "/".join(map(str, layout))
        call = partial(projected, stock, layout, *inputs)
        status = {"name": name, "layout": layout}
        try:
            status.update(difference(expected, call()), sass=disassemble(stock, layout))
            calls[name] = call
        except (triton.CompilationError, triton.OutOfResources) as error:
            status["error"] = str(error)
        results.append(status)
    return {"sweep": sweep, "seed": 48121, "variants": results,
            "graph": graph_times(calls, copies=8, samples=samples)}


def cancellation_inputs():
    x = torch.full((M, K), 2.**-20, device=DEVICE, dtype=BF16)
    x[:, ::3] = 1
    x[:, 1::3] = -1
    q = torch.zeros((N, K), device=DEVICE, dtype=torch.int8)
    rng = torch.Generator(device=DEVICE).manual_seed(17)
    first, second, third = (torch.randint(K // 3, (3, N), device=DEVICE, generator=rng) * 3).unbind()
    rows = torch.arange(N, device=DEVICE)
    q[rows, first] = 127
    q[rows, second + 1] = 127
    q[rows, third + 2] = 1
    return x, q, torch.ones(N, device=DEVICE)


def paired_picks(stock, ops, inputs, vllm_source, samples, *, require_identical=False):
    dspark = load_functions(vllm_source / DSPARK_SOURCE,
                            {"_round_bf16", "_markov_gate_kernel", "markov_gate",
                             "_add_softcap_kernel", "add_softcap"})
    greedy = load_functions(vllm_source / ARGMAX_SOURCE,
                            {"_argmax_partial", "_argmax_finish", "greedy_argmax"})["greedy_argmax"]
    rng = torch.Generator(device=DEVICE).manual_seed(48125)
    embedding = torch.randn((N, RANK), device=DEVICE, dtype=BF16, generator=rng) * 0.25
    rnn = torch.randn((3 * RANK, 2 * RANK), device=DEVICE, dtype=BF16, generator=rng) * 0.02
    context = (torch.randn((M, 3 * RANK), device=DEVICE, generator=rng) * 0.2).split(1)
    weight = torch.randint(-127, 128, (N, RANK), device=DEVICE, dtype=torch.int8, generator=rng)
    scale = torch.rand(N, device=DEVICE, generator=rng) * 0.0002
    bias = torch.randn(N, device=DEVICE, dtype=BF16, generator=rng) * 0.04
    ids = torch.randperm(N, device=DEVICE, generator=rng)
    state0 = torch.zeros((1, RANK), device=DEVICE, dtype=BF16)
    prev0 = torch.zeros(1, device=DEVICE, dtype=torch.long)

    def seven(project, record=False):
        state, prev = state0, prev0
        tokens = []
        base = project(*inputs)
        for step_context, logits in zip(context, base.split(1), strict=True):
            features = torch.cat((state, embedding.index_select(0, prev)), dim=-1)
            raw = torch.addmm(step_context, features, rnn.T, out_dtype=torch.float32)
            state, latent = dspark["markov_gate"](raw, state)
            fold = stock.gemv_q8(latent, weight, scale, bias)
            prev = ids.index_select(0, greedy(dspark["add_softcap"](logits, fold, 30.0)))
            if record:
                tokens.append(prev.item())
        return tokens

    token_ids = {name: seven(op, record=True) for name, op in ops.items()}
    if require_identical and any(sequence != token_ids["baseline"] for sequence in token_ids.values()):
        return {"ids": token_ids, "graph": {}}
    return {"ids": token_ids,
            "graph": graph_times({name: partial(seven, op) for name, op in ops.items()}, 8, samples)}


def run_paired(stock, vllm_source, samples):
    # Keep a duplicate capture of the exact same baseline to estimate timing noise.
    ops = {"baseline": stock.gemv_q8, "repeat_control": stock.gemv_q8,
           "stage4": partial(projected, stock, STAGE4)}
    inputs = fixture(48122)
    checks = {}
    for seed in (48122, 48123, 48124):
        case = fixture(seed)
        ref = ops["baseline"](*case)
        checks[str(seed)] = difference(ref, ops["stage4"](*case))
    x, q, scales = fixture(48123, 16385)
    xa = x.new_empty((M, K * 2))
    qa = q.new_empty((q.shape[0], K + 16))
    xa[:, ::2].copy_(x)
    qa[:, :K].copy_(q)
    tail = (xa[:, ::2], qa[:, :K], scales)
    for name, case in (("partial_tile_strided", tail), ("cancellation", cancellation_inputs())):
        ref = ops["baseline"](*case)
        checks[name] = difference(ref, ops["stage4"](*case))
    picks = paired_picks(stock, ops, inputs, vllm_source, samples)
    return {
        "seed": 48122, "checks": checks,
        "sass": {"baseline": disassemble(stock, STOCK), "stage4": disassemble(stock, STAGE4)},
        "projection": graph_times({name: partial(op, *inputs) for name, op in ops.items()}, 16, samples),
        "seven_picks": picks,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vllm-source", type=Path, help="Light-patched vllm package directory for the full draft check")
    parser.add_argument("--sweep", choices=("stages", "tiles", "rows"))
    parser.add_argument("--samples", type=int, default=21)
    args = parser.parse_args()
    if args.samples < 1 or (args.sweep is None and args.vllm_source is None):
        parser.error("use a positive --samples and supply --vllm-source for the paired check")
    with TemporaryDirectory(prefix="packed-base-baseline-") as folder:
        path = Path(folder) / "gemv_q8.py"
        path.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE_REVISION}:{SOURCE}"], cwd=ROOT))
        with patch.dict(os.environ, {"INKLING2_DRAFT_FOLD_KERNEL": ""}):
            stock = load_module("packed_base_baseline", path)
        report = (run_sweep(stock, args.sweep, args.samples) if args.sweep
                  else run_paired(stock, args.vllm_source, args.samples))
        report.update(revision=BASELINE_REVISION, shape=[M, N, K], samples=args.samples,
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        if args.sweep is None:
            ids = report["seven_picks"]["ids"]
            if any(case["different_bf16"] for case in report["checks"].values()) or ids["stage4"] != ids["baseline"]:
                raise SystemExit("Stage four changed the BF16 logits or draft token IDs")


if __name__ == "__main__":
    main()
