#!/usr/bin/env python3
"""Compare the packed single-row Q8 fold with the archived tensor-core path."""

import argparse
import ast
import hashlib
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

ROOT = Path(__file__).resolve().parents[2]
BASELINE_REVISION = "400a1ddeda38f7b579034adc4f25e804ca12f67b"
DSPARK_SOURCE = Path("models/inkling2/nvidia/ops/dspark.py")
ARGMAX_SOURCE = Path("v1/worker/gpu/sample/greedy_argmax.py")
N, K = 32768, 256
BF16 = torch.bfloat16
DEVICE = "cuda"


@triton.jit
def _single_row(X, W, S, B, Y, N, SW, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 256)
    x = tl.load(X + k).to(tl.float32)
    weights = tl.load(W + rows[:, None].to(tl.int64) * SW + k[None, :],
                      rows[:, None] < N, other=0).to(tl.float32)
    acc = tl.sum(weights * x[None, :], axis=1)
    scale = tl.load(S + rows, rows < N, other=0)
    bias = tl.load(B + rows, rows < N, other=0).to(tl.float32)
    tl.store(Y + rows, acc * scale + bias, rows < N)


def row_projection(x, q, scale, bias, rows, warps):
    out = x.new_empty((1, q.shape[0]))
    _single_row[(triton.cdiv(q.shape[0], rows),)](
        x, q, scale, bias, out, q.shape[0], q.stride(0), rows, num_warps=warps,
    )
    return out


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_functions(path, names):
    module = ast.parse(path.read_text(), filename=str(path))
    module.body = [node for node in module.body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    missing = names - {node.name for node in module.body}
    if missing:
        raise ValueError(f"{path} is missing {', '.join(sorted(missing))}. Use the Light-patched vLLM sources.")
    env = {"__file__": str(path), "__name__": path.stem, "torch": torch,
           "triton": triton, "tl": tl, "tldevice": libdevice}
    exec(compile(module, str(path), "exec"), env)
    return env


def weights_and_input(stock, seed):
    torch.manual_seed(seed)
    weights = torch.randn((N, K), device=DEVICE, dtype=BF16) * 0.02
    q, scale = stock.quantize_rows(weights, "int8")
    x = torch.randn((1, K), device=DEVICE, dtype=BF16) * 0.25
    bias = torch.randn(N, device=DEVICE, dtype=BF16) * 0.04
    return x, q, scale, bias


def compare(ops, inputs):
    ref = ops["baseline"](*inputs)
    bit_dtype = torch.int32 if ref.dtype == torch.float32 else torch.int16
    ref_bits = ref.view(bit_dtype)
    winner = ref.argmax().item()
    comparisons = {}
    for name, op in ops.items():
        if name == "baseline":
            continue
        out = op(*inputs)
        changed = out.view(bit_dtype) != ref_bits
        mismatches = changed.nonzero()
        row = {
            "output_values": out.numel(),
            "different_values": len(mismatches),
            "winner": out.argmax().item(),
            "baseline_winner": winner,
        }
        if len(mismatches):
            index = tuple(mismatches[0].tolist())
            row["example"] = {"index": list(index), "baseline": float(ref[index]),
                              "candidate": float(out[index])}
        comparisons[name] = row
    return comparisons


def graph_times(ops, copies, samples):
    graphs = {}
    for name, op in ops.items():
        op()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(copies):
                op()
        for _ in range(10):
            graph.replay()
        graphs[name] = graph
    torch.cuda.synchronize()
    seconds = {name: [] for name in graphs}
    rng = random.Random(17)
    for _ in range(samples):
        for name in rng.sample(list(graphs), len(graphs)):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[name].replay()
            stop.record()
            stop.synchronize()
            seconds[name].append(round(start.elapsed_time(stop) * 1000 / copies, 3))
    return {name: {"median_us": statistics.median(values), "samples_us": values}
            for name, values in seconds.items()}


def cancellation_case():
    x = torch.full((1, K), 2.**-20, device=DEVICE, dtype=BF16)
    x[:, ::3] = 1
    x[:, 1::3] = -1
    q = torch.zeros((N, K), device=DEVICE, dtype=torch.int8)
    rng = torch.Generator(device=DEVICE).manual_seed(17)
    columns = torch.randint(0, 85, (N, 3), device=DEVICE, generator=rng) * 3
    rows = torch.arange(N, device=DEVICE)
    q[rows, columns[:, 0]] = 127
    q[rows, columns[:, 1] + 1] = 127
    q[rows, columns[:, 2] + 2] = 1
    return x, q, torch.ones(N, device=DEVICE), torch.zeros(N, device=DEVICE, dtype=BF16)


def held_out(stock, ops):
    result = {}
    for seed in (671, 904, 515):
        torch.manual_seed(seed)
        q, scale = stock.quantize_rows(torch.randn((N, K), device=DEVICE, dtype=BF16) * 0.02, "int8")
        bias = torch.randn(N, device=DEVICE, dtype=BF16) * 0.04
        x = torch.randn((32, K), device=DEVICE, dtype=BF16) * 0.25
        result[str(seed)] = [compare(ops, (row, q, scale, bias)) for row in x.split(1)]
    result["cancellation"] = compare(ops, cancellation_case())
    return result


def binding_checks(baseline, candidate, inputs):
    x, q, scale, bias = inputs
    n = 4097
    backing_q = q[:n].new_empty((n, K + 16))
    backing_q[:, :K].copy_(q[:n])
    backing_x = torch.empty((1, K * 2), device=DEVICE, dtype=BF16)
    backing_x[:, ::2].copy_(x)
    fp8 = q[:n].to(torch.float8_e4m3fn)
    cases = {
        "strided_activation_padded_weights_tail": (backing_x[:, ::2], backing_q[:, :K], scale[:n], bias[:n]),
        "multiple_positions": (x.repeat(7, 1), q[:n], scale[:n], bias[:n]),
        "fp8": (x, fp8, scale[:n], bias[:n]),
        "no_bias": (x, q[:n], scale[:n], None),
        "fp32_output": (x, q[:n], scale[:n], bias[:n], torch.float32),
    }
    return {name: compare({"baseline": baseline, "stages2": candidate}, case)["stages2"]
            for name, case in cases.items()}


def dependent_picks(ops, inputs, samples, vllm_source, *, require_identical=False):
    dspark = load_functions(vllm_source / DSPARK_SOURCE,
                            {"_round_bf16", "_markov_gate_kernel", "markov_gate",
                             "_add_softcap_kernel", "add_softcap"})
    greedy = load_functions(vllm_source / ARGMAX_SOURCE,
                            {"_argmax_partial", "_argmax_finish", "greedy_argmax"})["greedy_argmax"]

    torch.manual_seed(8629)
    _, q, scale, bias = inputs
    embedding = torch.randn((N, K), device=DEVICE, dtype=BF16) * 0.25
    rnn = torch.randn((3 * K, 2 * K), device=DEVICE, dtype=BF16) * 0.02
    context = (torch.randn((7, 3 * K), device=DEVICE) * 0.2).split(1)
    base = (torch.randn((7, N), device=DEVICE, dtype=BF16) * 0.2).split(1)
    ids = torch.randperm(N, device=DEVICE)
    state0 = torch.zeros((1, K), device=DEVICE, dtype=BF16)
    prev0 = torch.zeros(1, device=DEVICE, dtype=torch.long)

    def seven(op, record=False):
        state, prev = state0, prev0
        tokens = []
        for step_context, logits in zip(context, base, strict=True):
            features = torch.cat((state, embedding.index_select(0, prev)), dim=-1)
            raw = torch.addmm(step_context, features, rnn.T, out_dtype=torch.float32)
            state, latent = dspark["markov_gate"](raw, state)
            projection = op(latent, q, scale, bias)
            prev = ids.index_select(0, greedy(dspark["add_softcap"](logits, projection, 30.0)))
            if record:
                tokens.append(prev.item())
        return tokens

    tokens = {name: seven(op, record=True) for name, op in ops.items()}
    if require_identical and any(sequence != tokens["baseline"] for sequence in tokens.values()):
        return {"tokens": tokens, "graphs": {}}
    timing = graph_times({name: lambda op=op: seven(op) for name, op in ops.items()}, 8, samples)
    return {"tokens": tokens, "graphs": timing}


def run(args, baseline_path, vllm_source):
    stock = load_module("q8_baseline", baseline_path)
    ops = {"baseline": stock.gemv_q8}
    if not args.baseline_only:
        trial = load_module("q8_candidate", ROOT / "inkling_kernels/gemv_q8.py")
        ops["stages2"] = trial.gemv_q8
        ops["row_8x1"] = lambda *inputs: row_projection(*inputs, 8, 1)
        ops["row_16x4"] = lambda *inputs: row_projection(*inputs, 16, 4)
    if args.mma_tile:
        bn, warps, stages = args.mma_tile

        def mma_tile(x, q, scale, bias):
            out = x.new_empty((1, q.shape[0]))
            stock._gemv_q8_kernel[(triton.cdiv(q.shape[0], bn), 1)](
                x, q, scale, bias, out, 1, q.shape[0], K, x.stride(0), q.stride(0), out.stride(0),
                HAS_BIAS=True, BN=bn, BK=K, MP=16, num_warps=warps, num_stages=stages,
            )
            return out

        ops["mma_tile"] = mma_tile
    with torch.inference_mode():
        inputs = weights_and_input(stock, 20261129)
        expected = stock.gemv_q8(*inputs)
        digest = hashlib.sha256(bytes(expected.view(torch.int16).cpu().untyped_storage())).hexdigest()
        result = {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
            "shape_mnk": [1, N, K],
            "baseline_revision": BASELINE_REVISION,
            "baseline_source_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            "vllm_sources": {str(path): hashlib.sha256((vllm_source / path).read_bytes()).hexdigest()
                             for path in (DSPARK_SOURCE, ARGMAX_SOURCE)},
            "samples": args.samples,
            "mma_tile_bn_warps_stages": args.mma_tile,
            "tuning_case": {"seed": 20261129, "baseline_argmax": expected.argmax().item(),
                            "baseline_bf16_sha256": digest, "comparisons": compare(ops, inputs)},
            "projection_graph": graph_times({name: lambda op=op: op(*inputs)
                                             for name, op in ops.items()}, 16, args.samples),
            "dependent_seven_picks": dependent_picks(ops, inputs, args.samples, vllm_source),
        }
        if not args.baseline_only:
            result["held_out"] = held_out(stock, ops)
            result["binding_checks"] = binding_checks(stock.gemv_q8, trial.gemv_q8, inputs)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vllm-source", type=Path, help="Directory containing the Light-patched vllm package")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--mma-tile", nargs=3, type=int, metavar=("BN", "WARPS", "STAGES"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not args.baseline_only and os.environ.get("INKLING2_DRAFT_FOLD_KERNEL") != "stages2":
        parser.error("set INKLING2_DRAFT_FOLD_KERNEL=stages2 to exercise the candidate through gemv_q8")
    vllm_source = args.vllm_source
    if vllm_source is None:
        vllm_source = ROOT / "light/allkernels/py/vllm"
        if not vllm_source.is_dir():
            spec = find_spec("vllm")
            if spec and spec.origin:
                vllm_source = Path(spec.origin).parent
    if not all((vllm_source / source).is_file() for source in (DSPARK_SOURCE, ARGMAX_SOURCE)):
        parser.error("pass --vllm-source with the Light-patched vllm package directory")
    with TemporaryDirectory(prefix="light-q8-baseline-") as directory:
        baseline = Path(directory) / "gemv_q8.py"
        baseline.write_bytes(subprocess.check_output(
            ["git", "show", f"{BASELINE_REVISION}:inkling_kernels/gemv_q8.py"], cwd=ROOT,
        ))
        run(args, baseline, vllm_source)


if __name__ == "__main__":
    main()
