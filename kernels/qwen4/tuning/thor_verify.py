"""One warp per request for DFlash2's seven-position verification policy."""

import logging
import os

from vllm.triton_utils import tl, triton

_log = logging.getLogger("vllm.mjolnir")
_reported = False
_COST = int(os.environ.get("QWEN4_EXUO_VERIFY_COST", "0"))


@triton.jit
def _expert_budget(weights, indices, min_percent: tl.constexpr):
    # Keep the [rows, 8] CUDA graph shape. FlashInfer ignores -1 assignments,
    # the same sentinel used by this image for speculative padding.
    col = tl.arange(0, 8)
    ptr = tl.program_id(0) * 8 + col
    expert = tl.load(indices + ptr)
    w = tl.where(expert >= 0, tl.load(weights + ptr), 0.0)
    # Use rank rather than column order. Resolve equal scores by position.
    higher = (w[:, None] > w[None, :]) | (
        (w[:, None] == w[None, :]) & (col[:, None] < col[None, :])
    )
    rank = tl.sum(higher.to(tl.int32), 0)
    total = tl.sum(w, 0)
    four = tl.sum(tl.where(rank < 4, w, 0.0), 0)
    six = tl.sum(tl.where(rank < 6, w, 0.0), 0)
    threshold = total * min_percent * 0.01
    k = tl.where(four >= threshold, 4, tl.where(six >= threshold, 6, 8))
    mass = tl.where(k == 4, four, tl.where(k == 6, six, total))
    factor = total / tl.where(mass > 0, mass, 1.0)
    keep = (rank < k) & (expert >= 0)
    tl.store(weights + ptr, tl.where(keep, w * factor, 0.0))
    tl.store(indices + ptr, tl.where(keep, expert, -1))


def budget_experts(weights, indices, min_percent):
    """Reduce small decode batches on the GPU with no host synchronization."""
    rows, k = weights.shape
    if (
        0 < rows <= 32
        and k == 8
        and weights.is_contiguous()
        and indices.is_contiguous()
    ):
        _expert_budget[(rows,)](weights, indices, min_percent, num_warps=1)


@triton.jit
def _thor_policy_kernel(
    scores,
    ids,
    tokens,
    slots,
    temperatures,
    widths,
    greedy: tl.constexpr,
    sampled: tl.constexpr,
    cost: tl.constexpr = 0,
):
    # Scores are in batch order. Cached candidates, temperatures and output
    # widths use request slots, which may have changed since the previous step.
    batch = tl.program_id(0)
    slot = tl.load(slots + batch)
    temp = tl.load(temperatures + slot)
    step = tl.arange(0, 8)
    col = tl.arange(0, 16)
    pos = step[:, None] * 16 + col[None, :]
    valid = step < 7
    score = tl.load(scores + batch * 112 + pos, mask=valid[:, None], other=0.0)
    score = score / tl.where(temp > 0, temp, 1.0)
    exp = tl.exp(score - tl.max(score, 1)[:, None])
    prob = exp / tl.sum(exp, 1)[:, None]
    q = tl.max(prob, 1)
    if ids is not None:
        candidates = tl.load(ids + slot * 112 + pos, mask=valid[:, None], other=-1)
        token = tl.load(tokens + batch * 7 + step, mask=valid, other=-1)
        hit = candidates == token[:, None]
        mass = tl.sum(tl.where(hit, prob, 0.0), 1)
        q = tl.where(tl.sum(hit.to(tl.int32), 1) > 0, mass, q)
    survival = tl.cumprod(q, 0)
    if cost:
        # Evaluate all eight prefixes. Slot 7 represents the target alone.
        # E[committed tokens] = 1 + sum of prefix survival probabilities.
        # Cost is the assumed marginal cost of a live row as % of a step
        # with just the first row live. Break ties in favor of less work.
        extra = tl.where(valid, step + 1, 0)
        expected = 1.0 + tl.where(valid, tl.cumsum(survival, 0), 0.0)
        rate = expected / (100.0 + extra * cost)
        keep = tl.min(tl.where(rate == tl.max(rate, 0), extra, 8), 0)
    else:
        threshold = tl.where(temp > 0, sampled, greedy)
        keep = tl.min(tl.where(valid & (survival >= threshold), 7, step), 0)
    tl.store(widths + slot, keep + 1)


def try_policy(runner, input_batch, tokens, widths, greedy, sampled):
    """Leave other shapes and distributed draft caches to the original policy."""
    global _reported
    spec = runner.speculator
    cs = spec.candidate_sampler
    cache = spec.draft_logits
    n = input_batch.num_reqs
    if cache is not None and cache.row_mapping is not None:
        return False
    ids = cs.cached_candidate_ids if cache is not None else None
    slots = input_batch.idx_mapping
    temps = runner.sampler.sampling_states.temperature.gpu
    if (
        cs.scores.shape[1:] != (7, 16)
        or tokens.ndim != 2
        or tokens.shape[1] != 7
        or tokens.shape[0] < n
        or cs.scores.shape[0] < n
        or (
            ids is not None
            and (ids.shape != cs.scores.shape or not ids.is_contiguous())
        )
        or not all(t.is_contiguous() for t in (cs.scores, tokens, slots, temps, widths))
    ):
        return False
    _thor_policy_kernel[(n,)](
        cs.scores,
        ids,
        tokens,
        slots,
        temps,
        widths,
        greedy,
        sampled,
        _COST,
        num_warps=1,
    )
    if not _reported:
        _log.info(
            "Thor DFlash2 fused verification policy active (extra row cost %d%%)", _COST
        )
        _reported = True
    return True
