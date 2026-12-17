"""Small-row FP8 projections with a shared input quantization on Thor."""

import os

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.triton_utils import tl, triton

logger = init_logger("vllm." + __name__)
_STREAM_TILES = os.environ.get("QWEN4_EXUO_STREAM_TILES") == "1"


def wide_tiles(rows, n, stream):
    # The streaming sweep rotates eight matrices. Only change the four
    # measured shapes and leave all other graph buckets on the original path.
    if stream and n in (9216, 12288):
        if rows == 8:
            return (32 if n == 9216 else 64), 4
        if rows == 16:
            return 32, 2
    return (32 if n == 12288 else 64), 4


@triton.jit
def _thor_wide_fp8_kernel(
    x,
    scales,
    weight,
    weight_scale,
    out,
    rows,
    stride_wn,
    stride_wk,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One CTA per output tile. These two shapes have no N or K tail.
    pid = tl.program_id(0)
    m = tl.arange(0, 16)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, 128)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for i in range(16):
        w = tl.load(weight + n[:, None] * 2048 + i * 128 + k[None, :])
        ws = tl.load(weight_scale + (pid * BLOCK_N // 128) * stride_wn + i * stride_wk)
        a = tl.load(
            x + m[:, None] * 2048 + i * 128 + k[None, :],
            mask=m[:, None] < rows,
            other=0.0,
        )
        s = tl.load(scales + m * 16 + i, mask=m < rows, other=0.0)
        acc += tl.dot(a, tl.trans(w)) * s[:, None] * ws
    tl.store(out + m[:, None] * N + n[None, :], acc, mask=m[:, None] < rows)


def wide_fp8(x, weight, weight_scale):
    # Quantize each activation once instead of repeating it in every N tile.
    q, scales = per_token_group_quant_fp8(x, 128, use_ue8m0=False)
    n = weight.shape[0]
    tile, warps = wide_tiles(x.shape[0], n, _STREAM_TILES)
    out = x.new_empty((x.shape[0], n))
    _thor_wide_fp8_kernel[(n // tile,)](
        q,
        scales,
        weight,
        weight_scale,
        out,
        x.shape[0],
        *weight_scale.stride(),
        n,
        tile,
        num_stages=5,
        num_warps=warps,
    )
    logger.info_once(
        "Thor FP8 wide projections active (stream tiles %s)", _STREAM_TILES
    )
    return out
