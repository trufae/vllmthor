# SPDX-License-Identifier: Apache-2.0
"""Qwen4 4 x 2048 prefill, adapted from vLLM's NVIDIA ops/hc.py.

Keep the residual and one inverse RMS per stream. Feed FP8 directly to the
down projection, then reconstruct the BF16 normalized values in the gate
kernel. Neither consumer needs a separate BF16 normalization buffer.
"""

import torch
from mjolnir.qwen4exp.skinny_gemm import SkinnyFp8BlockScaledMMKernel
from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger("vllm." + __name__)


@triton.jit
def _hc_combine_quant_kernel(
    residual,
    block,
    injection,
    weight,
    out,
    inv,
    q,
    scales,
    stride_res,
    stride_block,
    stride_inj,
    rows,
    SHARED: tl.constexpr,
    EPS: tl.constexpr,
    PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // 4).to(tl.int64)
    stream = pid % 4
    inner = tl.arange(0, 4)[:, None] * 512 + tl.arange(0, 512)[None, :]
    offsets = stream * 2048 + inner
    if PDL:
        tl.extra.cuda.gdc_wait()
    res = tl.load(residual + row * stride_res + offsets)
    streams = tl.arange(0, 4)
    if injection is not None:
        inj = tl.load(injection + row * stride_inj + streams)
    x = tl.load(block + row * stride_block + inner).to(tl.float32)
    if injection is not None:
        gains = 2.0 * tl.sigmoid(inj.to(tl.float32) / 4)
        x *= tl.sum(tl.where(streams == stream, gains, 0.0))

    # Preserve the combine and affine BF16 rounding points. The 4 x 512
    # reduction with eight warps matches the original kernel's sum order.
    combined = (res.to(tl.float32) + x).to(tl.bfloat16)
    tl.store(out + row * 8192 + offsets, combined)
    z = combined.to(tl.float32)
    sum_sq = tl.sum(tl.sum(z * z, axis=1), axis=0)
    r = tl.rsqrt(sum_sq / 2048 + EPS)
    tl.store(inv + pid, r)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    w = tl.load(weight + (inner if SHARED else offsets))
    y = z * r
    y += y * w.to(tl.float32)
    values = tl.reshape(y.to(tl.bfloat16).to(tl.float32), (16, 128))
    peak = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-10)
    scale = tl.math.div_rn(peak, 448.0)
    quant = tl.clamp(values * tl.math.div_rn(1.0, scale)[:, None], -448.0, 448.0)
    tl.store(q + row * 8192 + offsets, tl.reshape(quant.to(tl.float8e4nv), (4, 512)))
    # CUTLASS expects column-major activation scales.
    tl.store(scales + row + (stream * 16 + tl.arange(0, 16)) * rows, scale)


@triton.jit
def _hc_gate_remat_kernel(
    residual,
    inv,
    weight,
    gate,
    out,
    stride_gate,
    SHARED: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    inner = tl.program_id(1) * 512 + tl.arange(0, 512)
    if PDL:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros([512], dtype=tl.float32)
    for stream in tl.static_range(4):
        offsets = stream * 2048 + inner
        g = tl.load(gate + row * stride_gate + offsets)
        x = tl.load(residual + row * 8192 + offsets)
        w = tl.load(weight + (inner if SHARED else offsets))
        r = tl.load(inv + row * 4 + stream)
        y = x.to(tl.float32) * r
        y += y * w.to(tl.float32)
        acc += tl.sigmoid(g.to(tl.float32)) * y.to(tl.bfloat16).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out + row * 2048 + inner, acc / 4)


def combine_quant(residual, block, injection, weight, eps):
    rows = residual.shape[0]
    out = residual.new_empty((rows, 8192))
    inv = residual.new_empty((rows, 4), dtype=torch.float32)
    q = residual.new_empty((rows, 8192), dtype=torch.float8_e4m3fn)
    scales = residual.new_empty((64, rows), dtype=torch.float32)
    _hc_combine_quant_kernel[(rows * 4,)](
        residual,
        block,
        injection,
        weight,
        out,
        inv,
        q,
        scales,
        residual.stride(0),
        block.stride(0),
        injection.stride(0) if injection is not None else 0,
        rows,
        weight.numel() == 2048,
        eps,
        current_platform.is_arch_support_pdl(),
        num_warps=8,
    )
    return out, inv, q, scales.T


def gate_remat(residual, inv, weight, gate):
    rows = residual.shape[0]
    out = residual.new_empty((rows, 2048))
    _hc_gate_remat_kernel[(rows, 4)](
        residual,
        inv,
        weight,
        gate,
        out,
        gate.stride(0),
        weight.numel() == 2048,
        current_platform.is_arch_support_pdl(),
    )
    return out


def try_prefill(hc, residual, block, injection):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu

    rows = residual.shape[0]
    weight = hc.hc_norm.weight
    if (
        rows < 512
        or not hc.use_combine
        or hc.hc_count != 4
        or hc.hc_lowrank != 256
        or residual.shape != (rows, 8192)
        or block.shape != (rows, 2048)
        or residual.dtype != torch.bfloat16
        or block.dtype != torch.bfloat16
        or residual.stride(1) != 1
        or block.stride(1) != 1
        or weight.numel() not in (2048, 8192)
        or not weight.is_contiguous()
        or (
            injection is not None
            and (injection.shape != (rows, 4) or injection.stride(1) != 1)
        )
        or envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_device_capability(110)
    ):
        return None
    down = hc.input_mix_weight_down_block_inject
    kernel = getattr(down.quant_method, "fp8_linear", None)
    if (
        type(down) is not MergedColumnParallelLinear
        or down.bias is not None
        or type(kernel) is not SkinnyFp8BlockScaledMMKernel
        or kernel.config.out_dtype != torch.bfloat16
        or down.weight.shape != (272, 8192)
        or down.weight.dtype != torch.float8_e4m3fn
        or down.weight_block_size != [128, 128]
    ):
        return None
    params = kernel._get_layer_params(down)
    state, inv, q, scales = combine_quant(
        residual, block, injection, weight, hc.config.rms_norm_eps
    )
    projected = kernel.apply_block_scaled_mm(
        q, params.weight, scales, params.block_scale
    )
    lowrank = hc_silu(projected[:, :256], 4)
    gate = hc.input_mix_weight_up(lowrank)
    mixed = gate_remat(state, inv, weight, gate)
    logger.info_once("Thor fused HC prefill active, FP8 down and BF16 gate")
    return state, mixed, projected[:, 256:260]
