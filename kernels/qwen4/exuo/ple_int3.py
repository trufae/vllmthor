"""On-device PLE experiment for the pinned FP8 checkpoint, TP=1 only."""

import torch
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _e4m3_inline,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _pack(src, dest):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 128)
    raw = tl.load(src + row * 128 + col).to(tl.int32)
    # Keep one E4M3 absmax per block. Use all 8 codes for signed values
    # at 0.1, 0.3, 0.6 and 1.0 times the peak. Ties go to the lower level.
    # Integer multipliers make the midpoint tests exact on E4M3 inputs.
    mag = tl.reshape(raw & 127, (8, 16))
    peak = tl.max(mag, 1)
    scale = _e4m3_inline(peak.to(tl.uint8))
    values = _e4m3_inline(mag.to(tl.uint8))
    v = 20 * values
    q = (
        (v > 4 * scale[:, None]).to(tl.int32)
        + (v > 9 * scale[:, None]).to(tl.int32)
        + (v > 16 * scale[:, None]).to(tl.int32)
    )
    code = tl.reshape(q, (128,)) | ((raw >> 7) << 2)
    words = tl.sum(tl.reshape(code << (3 * (col % 8)), (16, 8)), 1)
    ptr = dest + row * 56
    for byte in tl.static_range(3):
        tl.store(ptr + tl.arange(0, 16) * 3 + byte, (words >> (8 * byte)) & 255)
    tl.store(ptr + 48 + tl.arange(0, 8), peak)


def pack_shard(source, device):
    if (
        source.ndim != 2
        or source.shape[1] != 128
        or source.dtype != torch.float8_e4m3fn
    ):
        raise ValueError("INT3 PLE requires FP8 checkpoint rows of width 128")
    raw = source.contiguous().view(torch.uint8).to(device)
    packed = torch.empty((len(raw), 56), dtype=torch.uint8, device=device)
    _pack[(len(raw),)](raw, packed, num_warps=1)
    return packed


@triton.jit
def _lookup(weight, global_scale, ids, output, rows):
    row = tl.program_id(0)
    idx = tl.load(ids + row).to(tl.int64)
    valid = (idx >= 0) & (idx < rows)
    # The table exceeds 4 GiB, so preserve 64-bit addressing.
    ptr = weight + tl.where(valid, idx, 0) * 56
    col = tl.arange(0, 128)
    word = tl.full((128,), 0, tl.int32)
    for byte in tl.static_range(3):
        chunk = tl.load(ptr + (col // 8) * 3 + byte).to(tl.int32)
        word = word | (chunk << (8 * byte))
    code = (word >> (3 * (col % 8))) & 7
    scale = _e4m3_inline(tl.load(ptr + 48 + col // 16))
    level = (code & 3) + 1
    mag = (level * (level + 1)) // 2
    signed = tl.where(code < 4, mag, -mag)
    result = signed * scale * (tl.load(global_scale) * 0.1)
    tl.store(output + row * 128 + col, tl.where(valid, result, 0.0))


def lookup(layer, ids):
    output = torch.empty((*ids.shape, 128), dtype=layer.params_dtype, device=ids.device)
    if ids.numel():
        _lookup[(ids.numel(),)](
            layer.weight,
            layer.weight_scale,
            ids.reshape(-1),
            output,
            layer.weight.shape[0],
            num_warps=1,
        )
    return output
