"""Numerical and CUDA graph checks for the Thor prefill path. Run in Mjolnir."""

import itertools
import statistics

import torch
from thor_prefill import combine_quant, gate_remat
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm, hc_gate_mix


def replay_us(fn):
    graph = torch.cuda.CUDAGraph()
    fn()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(10):
        graph.replay()
    times = [torch.cuda.Event(enable_timing=True) for _ in range(14)]
    times[0].record()
    for end in times[1:]:
        graph.replay()
        end.record()
    times[-1].synchronize()
    return round(
        1000
        * statistics.median(a.elapsed_time(b) for a, b in itertools.pairwise(times)),
        1,
    )


def check(rows, width, inject):
    def data(cols):
        return torch.randn((rows, cols), device="cuda", dtype=torch.bfloat16)

    state, block, gate = data(8192), data(2048), data(8192)
    if rows == 513:
        state[0].zero_()
        block[0].zero_()
    injection = data(272)[:, 256:260] if inject else None
    weight = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    inputs = state, block, injection, weight, 1e-6

    def stock():
        out, norm = hc_combine_norm(*inputs, 4)
        q, scales = per_token_group_quant_fp8(
            norm, 128, column_major_scales=True, use_ue8m0=False
        )
        return out, q, scales, hc_gate_mix(norm, gate, 4)

    def fused():
        out, inv, q, scales = combine_quant(*inputs)
        return out, q, scales, gate_remat(out, inv, weight, gate)

    for name, old, new in zip(("residual", "FP8", "scales", "gate"), stock(), fused()):
        assert old.stride() == new.stride(), name
        assert torch.equal(
            old.contiguous().view(torch.uint8), new.contiguous().view(torch.uint8)
        ), (rows, width, inject, name, (old.float() != new.float()).sum().item())
    if rows == 7296 and inject and width == 8192:
        for i in range(3):
            print(
                f"Pass {i + 1}, stock {replay_us(stock)} us, fused {replay_us(fused)} us"
            )


if __name__ == "__main__":
    torch.manual_seed(270)
    for count in (512, 513, 1216, 7296, 8192):
        for size in (2048, 8192):
            for has_injection in (True, False):
                check(count, size, has_injection)
    print("All residuals, activation bytes, scales and gate outputs match.")
