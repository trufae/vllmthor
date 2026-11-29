"""Single-launch stable expert alignment for small Inkling verification batches."""

import os

import torch
import triton
import triton.language as tl

_SORT_ONCE = os.environ.get("LIGHT_SMALL_ROUTE_SORT_ONCE") == "1"
_PACKED_BOUNDARY = os.environ.get("LIGHT_SMALL_ROUTE_PACKED_BOUNDARY") == "1"


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def _sorted_route_keys(Ids, slot, N: tl.constexpr, E: tl.constexpr, WIDTH: tl.constexpr):
    token = tl.load(Ids + slot, slot < N, other=-1)
    if token.dtype != tl.int64 and token.dtype != tl.uint64:
        token = token.to(tl.int32)
    # Keep the full 64-bit range for validation before packing the sort key.
    expert = tl.where((token >= 0) & (token < E), token, E).to(tl.int32)
    # Include the source offset in the key so equal experts retain their row order.
    return tl.sort(expert * WIDTH + slot, descending=False)


@triton.jit
def _small_routes(Ids, Rows, Experts, Total, N: tl.constexpr, E: tl.constexpr,
                  B: tl.constexpr, WIDTH: tl.constexpr, LANES: tl.constexpr, CAPACITY: tl.constexpr,
                  PACKED_BOUNDARY: tl.constexpr = False):
    block = tl.program_id(0)
    slot = tl.arange(0, WIDTH)
    keys = _sorted_route_keys(Ids, slot, N, E, WIDTH)
    if PACKED_BOUNDARY:
        keys = keys.to(tl.uint32)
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
    selected_boundary = boundary & (group_block == block)
    if PACKED_BOUNDARY:
        # Each output block has at most one boundary. Replace the source slot
        # in its sort key with the sorted position to recover both fields.
        packed = tl.min(tl.where(selected_boundary, groups * WIDTH + slot.to(tl.uint32), E * WIDTH))
        selected = packed // WIDTH
        start = tl.where(selected < E, (packed % WIDTH).to(tl.int32), WIDTH)
    else:
        start = tl.min(tl.where(selected_boundary, slot, WIDTH))
    if block == 0:
        tl.store(Total, tl.sum(boundary.to(tl.int32)) * B)
    if not PACKED_BOUNDARY:
        selected = tl.min(tl.where(slot == start, groups, E))
    tl.store(Experts + block, tl.where(start < WIDTH, selected.to(tl.int32), -1))
    lane = tl.arange(0, LANES)
    index = start + lane
    key = tl.gather(keys, tl.minimum(index, WIDTH - 1), axis=0)
    value = tl.where((index < WIDTH) & (selected < E) & (key // WIDTH == selected), key % WIDTH, N)
    dest = block * B + lane
    tl.store(Rows + dest, value, (lane < B) & (dest < CAPACITY))


@triton.jit
def _small_routes_sort_once(Ids, Rows, Experts, Total, N: tl.constexpr, E: tl.constexpr,
                            B: tl.constexpr, WIDTH: tl.constexpr, CAPACITY: tl.constexpr,
                            ROW_WIDTH: tl.constexpr, EXPERT_WIDTH: tl.constexpr):
    slot = tl.arange(0, WIDTH)
    keys = _sorted_route_keys(Ids, slot, N, E, WIDTH).to(tl.uint32)
    group = keys // WIDTH
    valid = group < E
    previous = tl.gather(group, tl.maximum(slot - 1, 0), axis=0)
    first = (slot == 0) | (group != previous)
    start = tl.associative_scan(tl.where(first, slot, 0), 0, _maximum)
    rank = (slot - start).to(tl.uint32)

    if N <= B:
        boundary = (first & valid).to(tl.int32)
        dest = (tl.cumsum(boundary) - 1) * B + rank.to(tl.int32)
        total = tl.sum(boundary) * B
    else:
        following = tl.gather(group, tl.minimum(slot + 1, WIDTH - 1), axis=0)
        last = ((slot == WIDTH - 1) | (group != following)) & valid
        padding = tl.where(last, B - 1 - rank % B, 0).to(tl.int32)
        # Insert padding only after the group's final real row.
        dest = slot + tl.cumsum(padding) - padding
        total = tl.sum(valid.to(tl.int32) + padding)

    row = tl.arange(0, ROW_WIDTH)
    block = tl.arange(0, EXPERT_WIDTH)
    tl.store(Rows + row, N, row < CAPACITY)
    tl.store(Experts + block, -1, block < tl.cdiv(CAPACITY, B))
    # Finish sentinel stores before any thread overwrites a real row or expert.
    tl.debug_barrier()
    tl.store(Rows + dest, keys % WIDTH, valid)
    tl.store(Experts + dest // B, group, valid & (rank % B == 0))
    tl.store(Total, total)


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
    width = triton.next_power_of_2(n)
    if (_SORT_ONCE and blocks > 1 and n <= 80 and capacity <= 5120
            and flat.dtype in (torch.int32, torch.int64)):
        _small_routes_sort_once[(1,)](
            flat, rows, experts, total, n, num_experts, block_size, width, capacity,
            triton.next_power_of_2(capacity), triton.next_power_of_2(blocks), num_warps=1,
        )
    else:
        _small_routes[(blocks,)](flat, rows, experts, total, n, num_experts, block_size,
                                 width, triton.next_power_of_2(block_size), capacity,
                                 PACKED_BOUNDARY=_PACKED_BOUNDARY and n <= 80, num_warps=4)
    return rows, experts, total
