"""Check routing in the CPU interpreter, compile for SM110, or test on CUDA."""

import argparse
import os
from pathlib import Path
import random
import runpy
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def interpret():
    import torch
    import triton
    from inkling_kernels.alignment import (
        _count_routes, _finish_decode, _prefix_chunks, _scatter_routes,
    )

    reference = runpy.run_path(str(ROOT / "inkling-thor.py"))["thor_moe_align_block_size"]
    rng = random.Random(110)
    cases = [(n, e, b, None) for n in (1, 8, 64, 255, 256, 257, 1024, 16384)
             for e, b in ((1, 1), (17, 16), (128, 64))]
    cases += [(257, 128, 64, fill) for fill in (-2, -1, 0, 127, 128)]
    for n, e, b, fill in cases:
        ids = torch.tensor([rng.randrange(-2, e + 2) for _ in range(n)], dtype=torch.int32)
        if fill is not None:
            ids.fill_(fill)
        capacity = n + e * (b - 1)
        if n < e:
            capacity = min(n * b, capacity)
        rows = torch.empty(capacity, dtype=torch.int32)
        experts = torch.empty(triton.cdiv(capacity, b), dtype=torch.int32)
        total = torch.empty(1, dtype=torch.int32)
        ranks = torch.empty(n, dtype=torch.int32)
        chunks = triton.cdiv(n, 256)
        counts = torch.empty((chunks, e), dtype=torch.int32)
        _count_routes[(e, chunks)](
            ids, ranks, counts, rows, experts, n, e, b, capacity, 256, chunks,
            triton.next_power_of_2(triton.cdiv(capacity, e * chunks)),
        )
        if chunks == 1:
            _finish_decode[(1,)](ids, ranks, counts, rows, experts, total,
                                 n, e, b, triton.next_power_of_2(e), triton.next_power_of_2(n))
        else:
            offsets = torch.empty_like(counts)
            _prefix_chunks[(1,)](counts, offsets, total, e, chunks,
                                 triton.next_power_of_2(e), triton.next_power_of_2(chunks), b)
            _scatter_routes[(chunks,)](ids, ranks, offsets, rows, experts, n, e, b, 256)
        for got, want in zip((rows, experts, total), reference(ids, b, e, True)):
            torch.testing.assert_close(got, want, atol=0, rtol=0)
        print(f"PASS routing n={n} experts={e} block={b} fill={fill}", flush=True)
    print(f"{len(cases)} routing cases passed in Triton's CPU interpreter.")


def compile_sm110():
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from inkling_kernels.alignment import (
        _count_routes, _finish_decode, _prefix_chunks, _scatter_routes,
    )
    from inkling_kernels.gemv_q8 import _gemv_q8_kernel

    target = GPUTarget("cuda", 110, 32)

    def compile_one(kernel, pointers, constants, warps=4):
        result = triton.compile(ASTSource(kernel, pointers, constants), target=target,
                                options={"num_warps": warps})
        assert result.asm.get("ptx") and result.asm.get("cubin")
        print(f"PASS SM110 compilation: {kernel.__name__} {constants}", flush=True)

    for n, e, b in ((8, 1, 1), (64, 128, 64), (256, 17, 16), (16384, 128, 64)):
        capacity = n + e * (b - 1)
        if n < e:
            capacity = min(n * b, capacity)
        chunks = triton.cdiv(n, 256)
        compile_one(_count_routes, dict.fromkeys(("Ids", "Ranks", "Counts", "Rows", "Experts"), "*i32"),
                    dict(N=n, E=e, BLOCK=b, CAPACITY=capacity, CHUNK=256, CHUNKS=chunks,
                         INIT=triton.next_power_of_2(triton.cdiv(capacity, e * chunks))))
        if chunks == 1:
            compile_one(_finish_decode,
                        dict.fromkeys(("Ids", "Ranks", "Counts", "Rows", "Experts", "Total"), "*i32"),
                        dict(N=n, E=e, BLOCK=b, EP=triton.next_power_of_2(e), RP=triton.next_power_of_2(n)))
        else:
            compile_one(_prefix_chunks, dict.fromkeys(("Counts", "Offsets", "Total"), "*i32"),
                        dict(E=e, CHUNKS=chunks, EP=triton.next_power_of_2(e),
                             CP=triton.next_power_of_2(chunks), BLOCK=b), 8)
            compile_one(_scatter_routes,
                        dict.fromkeys(("Ids", "Ranks", "Offsets", "Rows", "Experts"), "*i32"),
                        dict(N=n, E=e, BLOCK=b, CHUNK=256))
    for mp, bn, bk in ((16, 64, 256), (16, 32, 512), (32, 32, 256), (64, 32, 256)):
        compile_one(_gemv_q8_kernel,
                    {"X": "*bf16", "W": "*i8", "S": "*fp32", "B": "*bf16", "Y": "*bf16",
                     **dict.fromkeys(("M", "N", "K", "SX", "SW", "SY"), "i32")},
                    dict(HAS_BIAS=True, BN=bn, BK=bk, MP=mp))


def check_route_id_ranges_cuda(align, shared, check):
    import torch

    wide = 1 << 32
    patterns = (
        (wide, -1, -1, -1, -1, -1, -1, -1),
        (-wide, -1, -1, -1, -1, -1, -1, -1),
        (0, 127, 128, -1, wide + 127, -wide + 127, -(1 << 63), (1 << 63) - 1),
        (127, 0, 127, 0, 128, -1, wide, -wide),
    )
    for n in (8, 64):
        cases = [torch.tensor(pattern * (n // 8), dtype=torch.int64) for pattern in patterns]
        ids = cases[0].cuda()
        check(align(ids, 8, 128, True), cases[0], 8, 128)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = align(ids, 8, 128, True)
        for logical in cases:
            ids.copy_(logical)
            graph.replay()
            check(actual, logical, 8, 128)
            for got, expected in zip(actual, shared(ids, 8, 128, True), strict=True):
                torch.testing.assert_close(got, expected, atol=0, rtol=0)

        for dtype in (torch.int8, torch.int16, torch.int32):
            limits = torch.iinfo(dtype)
            boundary = (limits.min, -1, 0, 127, min(128, limits.max), limits.max, 127, 0)
            logical = torch.tensor(boundary * (n // 8), dtype=dtype)
            check(align(logical.cuda(), 8, 128, True), logical, 8, 128)
        print(f"PASS CUDA Light int64 routing and four graph replays n={n}", flush=True)


def check_sort_once_cuda(routes, check):
    import torch

    cases = ((8, 8, 128), (8, 64, 128), (9, 7, 13), (63, 1, 13), (63, 7, 13),
             (64, 8, 128), (64, 16, 128), (64, 64, 128), (64, 128, 128), (80, 64, 128))
    with patch.object(routes, "_SORT_ONCE", True):
        for n, block, experts in cases:
            logical = (torch.arange(n, dtype=torch.int64) % (experts + 2)) - 1
            logical[0] = 1 << 32
            backing = torch.ones((n, 2), device="cuda", dtype=logical.dtype)
            ids = backing[:, 0]
            ids.copy_(logical)
            check(routes.align(ids, block, experts, True, max_routes=80), logical, block, experts)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = routes.align(ids, block, experts, True, max_routes=80)
            for current in (logical, torch.zeros_like(logical), torch.full_like(logical, -1)):
                ids.copy_(current)
                graph.replay()
                check(actual, current, block, experts)
            print(f"PASS CUDA sort-once graph replays n={n} block={block} experts={experts}", flush=True)


def check_light_routes_cuda(check):
    import torch
    from inkling_kernels import alignment
    from light.kernels import routes

    installed = "vllm.models.inkling2.nvidia.ops.thor_alignment"
    align = routes.align
    wrappers = (("Light", align), ("shared", alignment.moe_align_block_size))
    # Bind Light's fallback to the local source the Thor installer copies.
    original = sys.modules.get(installed)
    sys.modules[installed] = alignment
    try:
        check_sort_once_cuda(routes, check)
        check_route_id_ranges_cuda(align, alignment.moe_align_block_size, check)
        for n in (8, 64, 128, 512):
            for name, wrapper in wrappers:
                backing = torch.ones((n, 2), dtype=torch.int32)
                logical = backing[:, 0].view(-1, 8)
                logical.zero_()
                gpu_backing = backing.cuda()
                ids = gpu_backing[:, 0].view_as(logical)
                assert ids.reshape(-1).stride(0) == 2

                check(wrapper(ids, 8, 128, True), logical, 8, 128)
                check(wrapper(ids.contiguous(), 8, 128, True), logical, 8, 128)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = wrapper(ids, 8, 128, True)

                mixed = ((torch.arange(n, dtype=torch.int32) % 7) - 1).view_as(logical)
                mixed[:, -1] = 128
                for routes in (logical.clone(), mixed, torch.full_like(logical, -1)):
                    logical.copy_(routes)
                    gpu_backing.copy_(backing)
                    graph.replay()
                    check(actual, logical, 8, 128)
                print(f"PASS CUDA {name} strided routing and three graph replays n={n}", flush=True)
    finally:
        if original is None:
            del sys.modules[installed]
        else:
            sys.modules[installed] = original


def check_sorted_chunks_cuda(alignment, check):
    import torch

    cases = ((2047, 128, 8), (2048, 64, 1), (2049, 130, 7),
             (2049, 256, 128), (65536, 128, 8), (65537, 128, 8))
    with patch.object(alignment, "_SORT_CHUNKS", True):
        for n, experts, block in cases:
            logical = (torch.arange(n, dtype=torch.int64) % (experts + 2)) - 1
            logical[:4] = torch.tensor((1 << 32, -(1 << 32), -(1 << 63), (1 << 63) - 1))
            backing = torch.ones((n, 2), device="cuda", dtype=logical.dtype)
            ids = backing[:, 0]
            ids.copy_(logical)
            align = alignment.moe_align_block_size
            check(align(ids, block, experts, True), logical, block, experts)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = align(ids, block, experts, True)
            for current in (logical, torch.full_like(logical, experts - 1),
                            torch.full_like(logical, -1)):
                ids.copy_(current)
                graph.replay()
                check(actual, current, block, experts)
            print(f"PASS CUDA sorted-chunk graph replays n={n} experts={experts} block={block}", flush=True)


def check_alignment_cuda():
    import torch
    from inkling_kernels import alignment

    reference = runpy.run_path(str(ROOT / "inkling-thor.py"))["thor_moe_align_block_size"]
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(110)

    def check(actual, ids, block, experts):
        for got, want in zip(actual, reference(ids, block, experts, True), strict=True):
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)

    check_light_routes_cuda(check)
    check_sorted_chunks_cuda(alignment, check)

    # Exercise the exact boundary, multiple groups, a partial expert tile,
    # and the device-wide fallback for a very wide group table.
    cases = ((65536, 128, 8), (65537, 128, 8), (131073, 128, 8),
             (32769, 130, 7), (257, 32769, 8))
    for n, experts, block in cases:
        ids = torch.randint(-2, experts + 2, (n,), dtype=torch.int32, generator=rng)
        device_ids = ids.cuda()
        actual = alignment.moe_align_block_size(device_ids, block, experts, True)
        check(actual, ids, block, experts)
        print(f"PASS CUDA routing n={n} experts={experts} block={block}", flush=True)
        if (n, experts) == (65537, 128):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = alignment.moe_align_block_size(device_ids, block, experts, True)
            for fill in (None, -1, 0, experts - 1):
                if fill is not None:
                    ids.fill_(fill)
                    device_ids.copy_(ids)
                graph.replay()
                check(actual, ids, block, experts)
                print(f"PASS CUDA graph replay n={n} fill={fill}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interpret", action="store_true")
    mode.add_argument("--compile", action="store_true")
    mode.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.interpret:
        os.environ["TRITON_INTERPRET"] = "1"
        interpret()
    elif args.cuda:
        check_alignment_cuda()
    else:
        compile_sm110()
