"""Single-launch stable expert alignment for small Inkling verification batches."""

import torch
import triton
import triton.language as tl


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def _small_routes(Ids, Rows, Experts, Total, N: tl.constexpr, E: tl.constexpr,
                  B: tl.constexpr, WIDTH: tl.constexpr, LANES: tl.constexpr, CAPACITY: tl.constexpr):
    block = tl.program_id(0)
    slot = tl.arange(0, WIDTH)
    token = tl.load(Ids + slot, slot < N, other=-1)
    if token.dtype != tl.int64 and token.dtype != tl.uint64:
        token = token.to(tl.int32)
    # Keep the full 64-bit range for validation before packing the sort key.
    expert = tl.where((token >= 0) & (token < E), token, E).to(tl.int32)
    # Include the source offset in the key so equal experts retain their row order.
    keys = tl.sort(expert * WIDTH + slot, descending=False)
    groups = keys // WIDTH
    previous = tl.gather(groups, tl.maximum(slot - 1, 0), axis=0)
    first = (slot == 0) | (groups != previous)
    if N <= B:
        # Even if every route selects the same expert, it fits in one block.
        boundary = (groups < E) & first
    else:
        offset = slot - tl.associative_scan(tl.where(first, slot, 0), 0, _maximum)
        boundary = (groups < E) & (offset % B == 0)
    group_block = tl.cumsum(boundary.to(tl.int32)) - 1
    start = tl.min(tl.where(boundary & (group_block == block), slot, WIDTH))
    if block == 0:
        tl.store(Total, tl.sum(boundary.to(tl.int32)) * B)
    selected = tl.min(tl.where(slot == start, groups, E))
    tl.store(Experts + block, tl.where(start < WIDTH, selected, -1))
    lane = tl.arange(0, LANES)
    index = start + lane
    key = tl.gather(keys, tl.minimum(index, WIDTH - 1), axis=0)
    value = tl.where((index < WIDTH) & (selected < E) & (key // WIDTH == selected), key % WIDTH, N)
    dest = block * B + lane
    tl.store(Rows + dest, value, (lane < B) & (dest < CAPACITY))


def align(topk_ids, block_size, num_experts, ignore_invalid_experts=False, *, max_routes=64):
    from vllm.models.inkling2.nvidia.ops.thor_alignment import moe_align_block_size
    n = topk_ids.numel()
    if not (ignore_invalid_experts and 0 < n <= max_routes and 0 < block_size <= 128 and 0 < num_experts <= 2048):
        return moe_align_block_size(topk_ids, block_size, num_experts, ignore_invalid_experts)
    capacity = min(n * block_size, n + num_experts * (block_size - 1))
    blocks = triton.cdiv(capacity, block_size)
    rows = torch.empty(capacity, device=topk_ids.device, dtype=torch.int32)
    experts = rows.new_empty(blocks)
    total = rows.new_empty(1)
    flat = topk_ids.reshape(-1).contiguous()
    _small_routes[(blocks,)](flat, rows, experts, total, n, num_experts, block_size,
                             triton.next_power_of_2(n), triton.next_power_of_2(block_size), capacity, num_warps=4)
    return rows, experts, total
