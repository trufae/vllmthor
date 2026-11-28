"""Greedy selection from Inkling's prompt-local DSpark vocabulary."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _local_winners(BASE, BIAS, VALUES, INDICES, base_stride, bias_stride, softcap,
                   N: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr,
                   BASE_COL: tl.constexpr, BIAS_COL: tl.constexpr):
    part, row = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(BASE + row * base_stride + col * BASE_COL, col < N, 0).to(tl.float32)
    b = tl.load(BIAS + row * bias_stride + col * BIAS_COL, col < N, 0).to(tl.float32)
    # Match Inkling's add_softcap rounding before looking for the first tie.
    x = (a + b).to(tl.bfloat16)
    x = (libdevice.tanh(x / softcap) * softcap).to(tl.bfloat16).to(tl.float32)
    x = tl.where((col < N) & (x == x), x, -float("inf"))
    best = tl.max(x, 0)
    index = tl.min(tl.where(x == best, col, N), 0)
    tl.store(VALUES + row * PARTS + part, best)
    tl.store(INDICES + row * PARTS + part, index)


@triton.jit
def _target_winner(VALUES, INDICES, IDS, OUT, PARTS: tl.constexpr, BLOCK: tl.constexpr, ID_STRIDE: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    value = tl.load(VALUES + row * PARTS + part, part < PARTS, -float("inf"))
    winner = tl.argmax(value, 0, tie_break_left=True)
    local = tl.load(INDICES + row * PARTS + winner)
    tl.store(OUT + row, tl.load(IDS + local * ID_STRIDE))


def select_target(base, bias, ids, softcap, block=512):
    rows, vocab = base.shape
    parts = triton.cdiv(vocab, block)
    out = ids.new_empty(rows)
    if rows:
        values = base.new_empty((rows, parts), dtype=torch.float32)
        indices = base.new_empty((rows, parts), dtype=torch.int32)
        _local_winners[(parts, rows)](base, bias, values, indices, base.stride(0), bias.stride(0),
                                      softcap, vocab, parts, block, base.stride(1), bias.stride(1), num_warps=4)
        _target_winner[(rows,)](values, indices, ids, out, parts, triton.next_power_of_2(parts), ids.stride(0), num_warps=1)
    return out
