"""One warp per request for DFlash2's seven-position verification policy."""

import logging

from vllm.triton_utils import tl, triton

_log = logging.getLogger("vllm.mjolnir")
_reported = False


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
    threshold = tl.where(temp > 0, sampled, greedy)
    # Include the target's first position, then verify the leading survivors.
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
        cs.scores, ids, tokens, slots, temps, widths, greedy, sampled, num_warps=1
    )
    if not _reported:
        _log.info("Thor DFlash2 fused verification policy active")
        _reported = True
    return True
