#!/usr/bin/env python3
"""Read back findings from the archived Triton kernels and Thor SASS."""

import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from statistics import median
import sys

import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
ASM = ROOT / "asm"
RUNTIME = "light/experiments/runtime/kernels/"
BF16 = torch.bfloat16
I32 = torch.int32


def load(relative):
    path = ROOT / "py" / relative
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compare(actual, expected):
    return {"actual": actual, "reference": expected, "matches": actual == expected}


def small_routes(ids):
    kernel = load("light/kernels/routes.py")._small_routes
    n = ids.numel()
    rows = torch.empty(n * 8, dtype=I32, device="cuda")
    experts = torch.empty(n, dtype=I32, device="cuda")
    total = torch.empty(1, dtype=I32, device="cuda")
    kernel[(n,)](ids.reshape(-1), rows, experts, total, n, 128, 8, n, 8, n * 8)
    return rows, experts, total


def route_stride():
    align = load("inkling_kernels/alignment.py").moe_align_block_size
    result = {}
    for n in (8, 64, 128, 512):
        ids = (torch.arange(2 * n, device="cuda", dtype=I32) % 2)[::2]
        rows, experts, total = small_routes(ids) if n <= 64 else align(ids, 8, 128, True)
        result[n] = compare(
            [total.item(), rows[:8].tolist(), experts[1 if n == 8 else n // 16].item()],
            [n, list(range(8)), -1 if n == 8 else 0],
        )
    return result


def route_int64():
    ids = torch.full((8,), -1, device="cuda", dtype=torch.int64)
    ids[0] = 2**32
    return compare(small_routes(ids)[2].item(), 0)


def route_resources():
    align = load("inkling_kernels/alignment.py").moe_align_block_size
    result = {}
    for n in (32769, 65536, 65537, 131072):
        ids = torch.zeros(n, dtype=I32, device="cuda")
        try:
            result[n] = compare(align(ids, 8, 128, True)[2].item(), (n + 7) // 8 * 8)
        except triton.OutOfResources as error:
            result[n] = {"error": str(error)}
    return result


def projection_inputs():
    x = torch.zeros((1, 256), device="cuda", dtype=BF16)
    x[0, 0] = 1
    q = torch.zeros((32768, 256), device="cuda", dtype=torch.int8)
    q[:, 0] = 1
    scale = torch.ones(32768, device="cuda")
    bias = torch.zeros(32768, device="cuda", dtype=BF16)
    ids = torch.arange(32768, device="cuda")
    return x, q, scale, bias, ids


def gemv_stride():
    gemv = load("inkling_kernels/gemv_q8.py").gemv_q8
    x, q, scale, bias, _ = projection_inputs()
    scale.fill_(2)
    stride_scale = torch.stack((scale, torch.full_like(scale, 9)), dim=1)[:, 0]
    bias.fill_(3)
    stride_bias = torch.stack((bias, torch.full_like(bias, 19)), dim=1)[:, 0]
    result = {}
    for weights in (q, q.to(torch.float8_e4m3fn)):
        result[str(weights.dtype)] = {
            "scale": compare(gemv(x, weights, stride_scale)[0, :4].tolist(), [2] * 4),
            "bias": compare(gemv(x, weights, scale, stride_bias)[0, :4].tolist(), [5] * 4),
        }
    return result


def projection_precision(overflow):
    gemv = load("inkling_kernels/gemv_q8.py").gemv_q8
    indexed = load(RUNTIME + "batch_vocab.py").indexed_q8
    x, q, scale, bias, ids = projection_inputs()
    if overflow:
        x[0, 0] = 2.0**124
        q[:, 0] = 127
        scale.fill_(2.0**-8)
        expected = (x[0, 0].double() * q[0, 0].double() * scale[0].double()).bfloat16()
    else:
        q[:, 0] = 5
        scale.fill_(0.7)
        bias.fill_(-3.5)
        expected = (q[0, 0].float() * scale[0] + bias[0].float()).bfloat16()
    slots = ids[:1]
    packed = gemv(x, q, scale, bias)[0, 0].item()
    gathered = indexed(x[None], (q, scale), ids[None], slots, bias)[0, 0, 0].item()
    # Strings retain infinities in standard JSON.
    return compare([str(packed), str(gathered)], [str(expected.item())] * 2)


def indexed_stride():
    indexed = load(RUNTIME + "batch_vocab.py").indexed_q8
    x, q, scale, bias, ids = projection_inputs()
    q[:, 0] = (1 + ids % 5).to(q.dtype)
    slots = ids[:1]
    table = torch.stack((ids, ids.flip(0)), dim=1).reshape(1, -1)[:, ::2]
    table_out = indexed(x[None], (q, scale), table, slots, bias)
    moved = torch.stack([ids, (ids + 1) % len(ids), (ids + 2) % len(ids)])
    strided_slots = torch.tensor([0, 1, 2, 1], device="cuda")[::2]
    batch_out = indexed(x[None].expand(2, -1, -1), (q, scale), moved, strided_slots, bias)
    strided_scale = (torch.arange(2 * len(ids), device="cuda") % 7).float()[::2]
    strided_bias = (torch.arange(2 * len(ids), device="cuda") % 11).to(BF16)[::2]
    scale_out = indexed(x[None], (q, strided_scale), ids[None], slots, strided_bias)
    expected = q[:, 0].float() * strided_scale + strided_bias.float()
    return {
        "ids": compare(table_out[0, 0, :6].tolist(), q[:6, 0].tolist()),
        "slots": compare(batch_out[:, 0, 0].tolist(), [1, 3]),
        "scale_and_bias": compare(scale_out[0, 0, :5].tolist(), expected[:5].tolist()),
    }


def row_copy_stride():
    copier = load(RUNTIME + "vocab_rows.py").ShortlistRowCopy
    widths = (2304, 1, 256, 1, 1, 256)
    dtypes = (torch.int8, torch.float32, torch.int8, torch.float32, BF16, BF16)
    full = [
        torch.arange(8, device="cuda").to(dtype)[:, None].repeat(1, width)
        for width, dtype in zip(widths, dtypes, strict=True)
    ]
    local = [torch.zeros_like(array[:4]) for array in full]
    ids = torch.zeros(4, dtype=torch.int64, device="cuda")
    positions = torch.arange(4, device="cuda")[::2]
    tokens = torch.tensor([4, 5], device="cuda")
    copier(full, local)(positions, tokens, ids)
    return compare([ids.tolist(), *[array[:, 0].tolist() for array in local]], [[4, 0, 5, 0]] * 7)


def score_case(cancellation):
    shortlist = load("light/kernels/shortlist.py")
    n = 12288
    fold = torch.zeros((n, 256), device="cuda", dtype=BF16)
    latent = torch.ones(256, device="cuda", dtype=BF16)
    base = torch.full((n,), -8, device="cuda", dtype=BF16)
    bias = torch.zeros_like(base)
    counts = torch.zeros(n, device="cuda")
    if cancellation:
        fold[1, 139] = 2.0**32
        fold[1, 105] = -(2.0**32)
        fold[1, 14] = 1
        base[:2] = torch.tensor([0.5, 0], device="cuda")
    else:
        base[:2] = torch.tensor([0, 3.5], device="cuda")
        counts[1] = 5
    scores = (fold.float() * latent.float()).sum(1) + base.float() + bias.float() - 0.7 * counts
    winner = scores.argmax().item()
    expected_counts = counts[:2].tolist()
    expected_counts[winner] = min(expected_counts[winner] + 1, 8)
    token = shortlist.choose(fold, latent, base, bias, counts, torch.arange(n, device="cuda"), 0.7)
    return compare([token.item(), counts[:2].tolist()], [winner, expected_counts])


def score_rank():
    choose = load("light/kernels/shortlist.py").choose
    result = {}
    for rank in (0, 3, 4):
        fold = torch.zeros((2, rank), device="cuda", dtype=BF16)
        latent = torch.zeros(rank, device="cuda", dtype=BF16)
        base = torch.zeros(2, device="cuda", dtype=BF16)
        counts = torch.zeros(2, device="cuda")
        vocab = torch.arange(2, device="cuda")
        try:
            result[rank] = compare(choose(fold, latent, base, base, counts, vocab, 0.7).item(), 0)
        except triton.CompilationError as error:
            result[rank] = {"error": str(error).splitlines()[-1]}
    return result


def zero_cap():
    select = load(RUNTIME + "selection.py").select_target
    base = torch.tensor([[0, 10, 100]], dtype=BF16, device="cuda")
    bias = torch.zeros_like(base)
    ids = torch.tensor([100, 101, 102], device="cuda")
    return {
        "cap_0": select(base, bias, ids, 0.0).tolist(),
        "cap_30": select(base, bias, ids, 30.0).tolist(),
    }


def collision():
    consensus = load(RUNTIME + "consensus.py")
    table = consensus.SourceConsensus()
    table.host = torch.full((table.slots, 8), -1, dtype=I32)
    table.table = table.host.cuda()
    table.stats = torch.zeros(2, dtype=I32, device="cuda")
    table.previous = None
    first = [1, 2, 3, 4, 5, 6, 7, 8]
    second = [65537, 2, 3, 4, 9, 10, 11, 12]
    inputs = torch.tensor([1, 65537], device="cuda", dtype=I32)
    anchors = torch.arange(2, device="cuda")
    result = {}
    for name, prompt in (("two_keys", first + [199998] + second), ("one_key", first)):
        table.prepare(prompt)
        draft = torch.tensor([[2, 3, 4, 14, 15, 16, 17]] * 2, device="cuda")
        consensus._complete[(2,)](draft, inputs, anchors, table.table, table.stats, 65535, 7, num_warps=1)
        result[name] = {"tails": draft[:, 3:].tolist(), "counters": table.stats.tolist()}
    return result


def static_counts():
    counts = {}
    module_source = re.compile(r'//## File "[^"]*[/\\]([^/\\"]+)", line (\d+)')
    instruction = re.compile(r'/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]+)')
    wanted = {"ATOMG", "BAR", "FFMA", "HMMA", "LDG", "LDL", "LDS", "MEMBAR", "MUFU", "SHFL", "STG", "STL"}
    for file in sorted(ASM.rglob("*.ptx.asm")):
        ops = Counter()
        history_loads = 0
        where = None
        for line in file.read_text().splitlines():
            mark = module_source.search(line)
            if mark:
                where = mark.groups()
            match = instruction.search(line)
            if match:
                mnemonic = match.group(1).split(".")[0]
                if mnemonic in wanted:
                    ops[mnemonic] += 1
                if mnemonic == "LDG" and where == ("draft_extension.py", "29"):
                    history_loads += 1
        if history_loads:
            ops["history_suffix_loads"] = history_loads
        counts[str(file.relative_to(ASM))] = dict(sorted(ops.items()))
    return counts


def route_timings():
    kernel = load("light/kernels/routes.py")._small_routes
    align = load("inkling_kernels/alignment.py").moe_align_block_size
    timings = {}
    for n in (8, 64, 512):
        for pattern in ("same", "uniform", "ignored"):
            ids = torch.arange(n, device="cuda", dtype=I32) % 128
            if pattern != "uniform":
                ids.fill_(0 if pattern == "same" else -1)
            if n <= 64:
                rows, experts, total = small_routes(ids)

                def operation():
                    kernel[(n,)](ids, rows, experts, total, n, 128, 8, n, 8, n * 8)
            else:
                def operation():
                    return align(ids, 8, 128, True)

            operation()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(64):
                    operation()
            graph.replay()
            torch.cuda.synchronize()
            samples = []
            for _ in range(9):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / 64)
            timings[f"{n}/{pattern}"] = {"median_us": round(median(samples), 3)}
    return timings


CASES = {
    "ROUTE1": route_stride,
    "ROUTE2": route_int64,
    "ROUTE5": route_resources,
    "GEMV1": gemv_stride,
    "GEMV2": lambda: projection_precision(overflow=True),
    "GEMV3": lambda: projection_precision(overflow=False),
    "INDEX1": indexed_stride,
    "ROWS1": row_copy_stride,
    "SCORE1": lambda: score_case(cancellation=False),
    "SCORE2": lambda: score_case(cancellation=True),
    "SCORE3": score_rank,
    "PICK1": zero_cap,
    "CONS1": collision,
    "STATIC": static_counts,
    "TIMING": route_timings,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", metavar="ID", help="Finding IDs, STATIC, or TIMING")
    parser.add_argument("--list", action="store_true", help="List available cases")
    args = parser.parse_args()
    if args.list:
        print(" ".join(CASES))
        return
    ids = args.ids or [case for case in CASES if case != "TIMING"]
    unknown = set(ids) - CASES.keys()
    if unknown:
        parser.error("unknown IDs " + ", ".join(sorted(unknown)))
    report = {"torch": str(torch.__version__), "triton": triton.__version__}
    if any(case != "STATIC" for case in ids):
        report["gpu"] = torch.cuda.get_device_name()
    with torch.inference_mode():
        report["results"] = {case: CASES[case]() for case in ids}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
