# SPDX-License-Identifier: Apache-2.0
"""Stable Humming route alignment without native CUDA extensions or CPU reads."""

import os

import torch
import triton
import triton.language as tl

_SORT_CHUNKS = os.environ.get("INKLING_MOE_ALIGNMENT_SORT_CHUNKS") == "1"

# Bound the single-CTA scan by the padded chunk × expert tile, not the input count.
_PREFIX_TILE_ELEMENTS = 32768
_PREFIX_GROUP_CHUNKS = 128


@triton.jit
def _count_routes(Ids, Ranks, Counts, Rows, Experts,
                  N: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr,
                  CAPACITY: tl.constexpr, CHUNK: tl.constexpr,
                  CHUNKS: tl.constexpr, INIT: tl.constexpr):
    expert = tl.program_id(0)
    chunk = tl.program_id(1)
    row = chunk * CHUNK + tl.arange(0, CHUNK)
    ids = tl.load(Ids + row, row < N, other=-1)
    matches = (row < N) & (ids == expert)
    ranks = tl.cumsum(matches.to(tl.int32)) - 1
    tl.store(Ranks + row, ranks, matches)
    tl.store(Counts + chunk * E + expert, tl.sum(matches.to(tl.int32)))
    # Disjoint initialization; the next launch scatters real routes over it.
    init = (chunk * E + expert) * INIT + tl.arange(0, INIT)
    tl.store(Rows + init, N, init < CAPACITY)
    tl.store(Experts + init, -1, init < tl.cdiv(CAPACITY, BLOCK))


@triton.jit
def _latest_start(a, b):
    return tl.maximum(a, b)


@triton.jit
def _count_sorted_chunks(Ids, Ranks, Counts, Rows, Experts,
                         N: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr,
                         CAPACITY: tl.constexpr, CHUNK: tl.constexpr,
                         EP: tl.constexpr, INIT: tl.constexpr):
    chunk = tl.program_id(0)
    slot = tl.arange(0, CHUNK)
    row = chunk * CHUNK + slot
    ids = tl.load(Ids + row, row < N, other=-1)
    expert = tl.where((row < N) & (ids >= 0) & (ids < E), ids, E).to(tl.uint32)
    # The original slot makes each expert's run stable.
    keys = tl.sort(expert * CHUNK + slot.to(tl.uint32), descending=False)
    group = keys // CHUNK
    previous = tl.gather(group, tl.maximum(slot - 1, 0), axis=0)
    first = (slot == 0) | (group != previous)
    start = tl.associative_scan(tl.where(first, slot, 0), 0, _latest_start)
    rank = slot - start
    valid = group < E
    tl.store(Ranks + chunk * CHUNK + keys % CHUNK, rank, valid)

    expert_slot = tl.arange(0, EP)
    tl.store(Counts + chunk * E + expert_slot, 0, expert_slot < E)
    init = chunk * INIT + tl.arange(0, INIT)
    tl.store(Rows + init, N, init < CAPACITY)
    tl.store(Experts + init, -1, init < tl.cdiv(CAPACITY, BLOCK))

    # Each run's final row overwrites its expert's initialized count.
    tl.debug_barrier()
    following = tl.gather(group, tl.minimum(slot + 1, CHUNK - 1), axis=0)
    last = (slot == CHUNK - 1) | (group != following)
    tl.store(Counts + chunk * E + group, rank + 1, valid & last)


@triton.jit
def _finish_decode(Ids, Ranks, Counts, Rows, Experts, Total,
                   N: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr,
                   EP: tl.constexpr, RP: tl.constexpr):
    expert = tl.arange(0, EP)
    counts = tl.load(Counts + expert, expert < E, other=0)
    padded = tl.cdiv(counts, BLOCK) * BLOCK
    starts = tl.cumsum(padded) - padded
    tl.store(Total, tl.sum(padded))
    row = tl.arange(0, RP)
    ids = tl.load(Ids + row, row < N, other=-1)
    valid = (row < N) & (ids >= 0) & (ids < E)
    rank = tl.load(Ranks + row, valid, other=0)
    start = tl.gather(starts, tl.minimum(tl.maximum(ids, 0), E - 1).to(tl.int32), axis=0)
    dest = start + rank
    tl.store(Rows + dest, row, valid)
    tl.store(Experts + dest // BLOCK, ids, valid & (rank % BLOCK == 0))


@triton.jit
def _prefix_chunks(Counts, Offsets, Total,
                   E: tl.constexpr, CHUNKS: tl.constexpr,
                   EP: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.arange(0, EP)
    chunk = tl.arange(0, CP)
    counts = tl.load(Counts + chunk[:, None] * E + expert[None, :],
                     (chunk[:, None] < CHUNKS) & (expert[None, :] < E), other=0)
    cumulative = tl.cumsum(counts, axis=0)
    totals = tl.sum(counts, axis=0)
    padded = tl.cdiv(totals, BLOCK) * BLOCK
    starts = tl.cumsum(padded) - padded
    offsets = starts[None, :] + cumulative - counts
    tl.store(Offsets + chunk[:, None] * E + expert[None, :], offsets,
             (chunk[:, None] < CHUNKS) & (expert[None, :] < E))
    tl.store(Total, tl.sum(padded))


@triton.jit
def _prefix_chunk_groups(Counts, Offsets, GroupCounts, E: tl.constexpr,
                         CHUNKS: tl.constexpr, GROUP_CHUNKS: tl.constexpr,
                         EXPERT_TILE: tl.constexpr):
    expert = tl.program_id(0) * EXPERT_TILE + tl.arange(0, EXPERT_TILE)
    group = tl.program_id(1)
    chunk = group * GROUP_CHUNKS + tl.arange(0, GROUP_CHUNKS)
    index = chunk[:, None] * E + expert[None, :]
    valid = (chunk[:, None] < CHUNKS) & (expert[None, :] < E)
    counts = tl.load(Counts + index, valid, other=0)
    tl.store(Offsets + index, tl.cumsum(counts, axis=0) - counts, valid)
    tl.store(GroupCounts + group * E + expert, tl.sum(counts, axis=0), expert < E)


@triton.jit
def _scatter_chunk(Ids, Ranks, Offsets, Rows, Experts, GroupOffsets,
                   N: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr,
                   CHUNK: tl.constexpr, GROUP_CHUNKS: tl.constexpr):
    chunk = tl.program_id(0)
    row = chunk * CHUNK + tl.arange(0, CHUNK)
    ids = tl.load(Ids + row, row < N, other=-1)
    valid = (row < N) & (ids >= 0) & (ids < E)
    rank = tl.load(Ranks + row, valid, other=0)
    start = tl.load(Offsets + chunk * E + ids, valid, other=0)
    if GROUP_CHUNKS:
        start += tl.load(GroupOffsets + (chunk // GROUP_CHUNKS) * E + ids, valid, other=0)
    dest = start + rank
    tl.store(Rows + dest, row, valid)
    # Chunk offsets include previous chunks, so a block may start mid-chunk.
    tl.store(Experts + dest // BLOCK, ids, valid & (dest % BLOCK == 0))


@triton.jit
def _scatter_routes(Ids, Ranks, Offsets, Rows, Experts,
                    N: tl.constexpr, E: tl.constexpr,
                    BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    _scatter_chunk(Ids, Ranks, Offsets, Rows, Experts, Offsets, N, E, BLOCK, CHUNK, 0)


@triton.jit
def _scatter_grouped_routes(Ids, Ranks, Offsets, Rows, Experts, GroupOffsets,
                            N: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr,
                            CHUNK: tl.constexpr, GROUP_CHUNKS: tl.constexpr):
    _scatter_chunk(Ids, Ranks, Offsets, Rows, Experts, GroupOffsets,
                   N, E, BLOCK, CHUNK, GROUP_CHUNKS)


def _prefix_route_offsets(counts, offsets, total, block_size):
    chunks, experts = counts.shape
    ep = triton.next_power_of_2(experts)
    cp = triton.next_power_of_2(chunks)
    group_offsets = None
    if ep * cp > _PREFIX_TILE_ELEMENTS:
        groups = triton.cdiv(chunks, _PREFIX_GROUP_CHUNKS)
        group_counts = counts.new_empty((groups, experts))
        group_offsets = torch.empty_like(group_counts)
        expert_tile = 16
        _prefix_chunk_groups[(triton.cdiv(experts, expert_tile), groups)](
            counts, offsets, group_counts, experts, chunks, _PREFIX_GROUP_CHUNKS, expert_tile,
        )
        counts, offsets = group_counts, group_offsets
        chunks, cp = groups, triton.next_power_of_2(groups)

    if ep * cp <= _PREFIX_TILE_ELEMENTS:
        _prefix_chunks[(1,)](counts, offsets, total, experts, chunks, ep, cp,
                             block_size, num_warps=8)
    else:
        # The group table can itself be too large for one CTA.
        torch.cumsum(counts, dim=0, out=offsets)
        padded = ((offsets[-1] + block_size - 1) // block_size) * block_size
        ends = torch.cumsum(padded, dim=0, dtype=torch.int32)
        offsets.sub_(counts).add_(ends - padded)
        total.copy_(ends[-1:])
    return group_offsets


def moe_align_block_size(topk_ids, block_size, num_experts,
                         ignore_invalid_experts=False):
    """Match the portable Thor implementation, including padding and row order."""
    if not ignore_invalid_experts or block_size <= 0 or num_experts <= 0:
        raise ValueError("Thor alignment requires positive sizes and ignore_invalid_experts=True")
    if not topk_ids.is_cuda:
        raise ValueError("Triton alignment requires CUDA route indices")
    flat = topk_ids.reshape(-1).contiguous()
    count = flat.numel()
    capacity = count + num_experts * (block_size - 1)
    if count < num_experts:
        capacity = min(count * block_size, capacity)
    rows = torch.empty(capacity, dtype=torch.int32, device=flat.device)
    experts = torch.empty(triton.cdiv(capacity, block_size), dtype=torch.int32, device=flat.device)
    if not count:
        return rows, experts, torch.zeros(1, dtype=torch.int32, device=flat.device)
    total = torch.empty(1, dtype=torch.int32, device=flat.device)
    sort_chunks = (_SORT_CHUNKS and count >= 2048 and 64 <= num_experts <= 256
                   and block_size <= 128 and flat.dtype in (torch.int32, torch.int64))
    chunk_size = 128 if sort_chunks else 256
    chunks = triton.cdiv(count, chunk_size)
    ranks = torch.empty(count, dtype=torch.int32, device=flat.device)
    counts = torch.empty((chunks, num_experts), dtype=torch.int32, device=flat.device)
    with torch.cuda.device(flat.device):
        if sort_chunks:
            _count_sorted_chunks[(chunks,)](
                flat, ranks, counts, rows, experts, count, num_experts, block_size,
                capacity, chunk_size, triton.next_power_of_2(num_experts),
                triton.next_power_of_2(triton.cdiv(capacity, chunks)), num_warps=1,
            )
        else:
            _count_routes[(num_experts, chunks)](
                flat, ranks, counts, rows, experts, count, num_experts, block_size,
                capacity, chunk_size, chunks,
                triton.next_power_of_2(triton.cdiv(capacity, num_experts * chunks)),
            )
        if chunks == 1:
            _finish_decode[(1,)](
                flat, ranks, counts, rows, experts, total,
                count, num_experts, block_size,
                triton.next_power_of_2(num_experts), triton.next_power_of_2(count),
            )
        else:
            offsets = torch.empty_like(counts)
            group_offsets = _prefix_route_offsets(counts, offsets, total, block_size)
            if group_offsets is None:
                _scatter_routes[(chunks,)](
                    flat, ranks, offsets, rows, experts, count, num_experts, block_size, chunk_size,
                )
            else:
                _scatter_grouped_routes[(chunks,)](
                    flat, ranks, offsets, rows, experts, group_offsets,
                    count, num_experts, block_size, chunk_size, _PREFIX_GROUP_CHUNKS,
                )
    return rows, experts, total
