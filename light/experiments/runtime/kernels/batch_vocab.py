"""Greedy DSpark with a distinct prompt-local vocabulary in every request-state slot."""

from contextlib import contextmanager
from functools import partial
import os

import torch
import triton
import triton.language as tl

_TWO_WARP_INDEXED_FOLD = os.environ.get("LIGHT_INDEXED_FOLD_WARPS") == "2"


@triton.jit
def _indexed_q8(X, W, SCALE, BIAS, IDS, SLOTS, OUT, N: tl.constexpr, K: tl.constexpr,
                M: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_BIAS: tl.constexpr):
    request = tl.program_id(1)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    slot = tl.load(SLOTS + request)
    token = tl.load(IDS + slot * N + col, col < N, 0).to(tl.int64)
    row = tl.arange(0, 16)
    acc = tl.zeros((16, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + (request * M + row[:, None]) * K + k[None, :],
                    (row[:, None] < M) & (k[None, :] < K), 0)
        w = tl.load(W + token[None, :] * K + k[:, None], k[:, None] < K, 0)
        acc += tl.dot(x, w.to(tl.bfloat16))
    acc *= tl.load(SCALE + token)[None, :]
    if HAS_BIAS:
        acc += tl.load(BIAS + token).to(tl.float32)[None, :]
    tl.store(OUT + (request * M + row[:, None]) * N + col[None, :], acc,
             (row[:, None] < M) & (col[None, :] < N))


def indexed_q8(hidden, weights, ids, slots, bias=None):
    requests, steps, width = hidden.shape
    q, scale = weights
    size = ids.shape[1]
    if steps > 16 or not q.is_contiguous() or q.shape[1] != width:
        raise ValueError("Expected contiguous quantized DSpark rows and at most 16 positions")
    out = hidden.new_empty((requests, steps, size))
    bn, bk = (64, 256) if width <= 256 else (32, 512)
    warps = 4
    if (_TWO_WARP_INDEXED_FOLD and steps == 1 and width == 256 and bias is not None
            and q.dtype == torch.int8 and scale.dtype == torch.float32
            and hidden.dtype == bias.dtype == torch.bfloat16):
        warps = 2
    _indexed_q8[(triton.cdiv(size, bn), requests)](hidden.contiguous(), q, scale, bias, ids, slots, out,
                                                    size, width, steps, bn, bk, bias is not None,
                                                    num_warps=warps, num_stages=3)
    return out


@triton.jit
def _save_winners(Ids, Slots, Winners, Draft, Prev, N: tl.constexpr,
                  ID_ROW: tl.constexpr, ID_COL: tl.constexpr,
                  DRAFT_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.arange(0, BLOCK)
    slot = tl.load(Slots + request, request < N, other=0).to(tl.int64)
    winner = tl.load(Winners + request, request < N, other=0).to(tl.int64)
    token = tl.load(Ids + slot * ID_ROW + winner * ID_COL, request < N, other=0)
    tl.store(Draft + request * DRAFT_STRIDE, token, request < N)
    tl.store(Prev + request, token, request < N)


def sample_scoped(spec, mode, num_reqs, head_hidden, *, winner_lookup="copy"):
    from vllm.models.inkling2.nvidia.dspark import markov_gate
    model = spec.model
    head = model.model.markov_head
    depth = spec.num_speculative_steps
    n = num_reqs * depth
    hidden = head_hidden[spec.sample_indices[:n]]
    # vLLM writes the persistent state slot into each sampled position, even
    # when a request moves within a physical batch. -1 marks graph padding.
    slots = spec.sample_idx_mapping[:n].view(num_reqs, depth)[:, 0].clamp_min(0).contiguous()
    if mode != "rows":
        winner_lookup = "copy"
    ids = spec.light_ids.index_select(0, slots) if winner_lookup == "copy" else None
    if mode == "rows":
        base = indexed_q8(hidden.view(num_reqs, depth, -1), model.lm_head_q8, spec.light_ids, slots)
    else:
        full = model.compute_base_logits(hidden).view(num_reqs, depth, -1)
        base = full.gather(2, ids[:, None, :].expand(-1, depth, -1))
    context = head.context(hidden, spec.f_rnn[:num_reqs])
    rank = head.markov_rank
    state = hidden.new_zeros(num_reqs, rank)
    prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
    for i in range(depth):
        if mode == "rows":
            inputs = torch.cat([state, head.markov_w1(prev)], dim=-1)
            weight = head.rnn_proj.weight[:, :2 * rank]
            raw = torch.addmm(context[i], inputs, weight.T, out_dtype=torch.float32)
            state, latent = markov_gate(raw, state)
            bias = indexed_q8(latent[:, None, :], head.fold_q8, spec.light_ids, slots, head.fold_bias)[:, 0]
        else:
            state, full_bias = model.markov_step(state, prev, context[i])
            bias = full_bias.gather(1, ids)
        winner = model.markov_argmax(base[:, i], bias).long()
        if winner_lookup == "fused":
            draft = spec.draft_tokens[:num_reqs, i]
            prev = winner.new_empty((num_reqs,))
            _save_winners[(1,)](
                spec.light_ids, slots, winner, draft, prev, num_reqs, *spec.light_ids.stride(),
                draft.stride(0), triton.next_power_of_2(num_reqs), num_warps=1,
            )
        else:
            if winner_lookup == "direct":
                prev = spec.light_ids[slots, winner]
            else:
                prev = ids.gather(1, winner[:, None]).squeeze(1)
            spec.draft_tokens[:num_reqs, i] = prev


@contextmanager
def scoped_vocab(size, mode):
    from verified_vocab import DraftVocabulary
    from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
    original = Inkling2DSparkSpeculator.__init__
    chooser = DraftVocabulary(size)
    winner_lookup = os.environ.get("LIGHT_BATCH_WINNER_LOOKUP") or "copy"
    if winner_lookup not in ("copy", "direct", "fused"):
        raise ValueError("LIGHT_BATCH_WINNER_LOOKUP expects copy, direct, or fused")

    def initialize(spec, *args, **kwargs):
        original(spec, *args, **kwargs)
        initial = torch.tensor(sorted(chooser.base_tokens([])), dtype=torch.long, device=spec.device)
        spec.light_ids = initial.repeat(spec.max_num_reqs, 1)
        spec._sample_sequential = partial(sample_scoped, spec, mode, winner_lookup=winner_lookup)
        add = spec.add_request

        def add_request(index, request):
            add(index, request)
            prompt = request.prompt_token_ids
            if prompt is None:
                raise ValueError("Per-request DSpark vocabularies require tokenized text")
            ids = sorted(chooser.base_tokens(prompt))
            spec.light_ids[index].copy_(torch.tensor(ids, dtype=torch.long))

        spec.add_request = add_request

    Inkling2DSparkSpeculator.__init__ = initialize
    try:
        yield
    finally:
        Inkling2DSparkSpeculator.__init__ = original
