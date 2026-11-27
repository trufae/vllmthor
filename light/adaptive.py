"""Try longer local drafts after agreement and hand difficult spans back to native DSpark."""

from contextlib import closing
from time import perf_counter

import torch


class SourceDraft:
    """Index token anchors in the current input without retaining other conversations."""
    def __init__(self, ids, anchor):
        self.ids = ids
        self.anchor = anchor
        self.ends = {}
        for i in range(max(self.anchor, len(ids) - 32768), len(ids) - self.anchor + 1):
            self.ends[tuple(ids[i - self.anchor:i])] = i

    def offer(self, suffix, size):
        i = self.ends.get(tuple(suffix[-self.anchor:]))
        if i is None:
            return []
        proposal = self.ids[i:i + size]
        end = next((i for i, t in enumerate(proposal) if t >= 199998), len(proposal))
        return proposal[:end]


def verify_source(target, prefix, proposal, framed):
    best, _ = target.score_tokens(prefix, proposal)
    matched = next((i for i, tok in enumerate(proposal) if tok != best[i]), len(proposal))
    keep = best[:matched + 1]
    if framed and keep[-1] >= 199998:
        keep.pop()
    return keep, matched


def native_timed(target, prefix, room, end, ignore_eos, stats):
    stats["target_passes"] += 1
    with closing(target.stream(prefix, room, end, ignore_eos)) as native:
        while True:
            tick = perf_counter()
            block = next(native, None)
            stats["target_s"] += perf_counter() - tick
            if block is None:
                return
            yield block


@torch.inference_mode()
def copy_blocks(target, ids, limit, end, ignore_eos, stats, text_marker=None, anchor=16, max_span=128):
    """Alternate native DSpark and longer source spans scored in parallel by the teacher."""
    sources = None
    output = []
    stop = {target.tokenizer.eos_token_id, end} if not ignore_eos else set()
    span, cooldown, misses = 48, anchor, 0
    in_text = text_marker is None
    text_length = 0
    stats.update(copy_attempts=0, copy_proposed=0, copy_matched=0, native_tokens=0,
                 target_passes=0, target_s=0.0, check_s=0.0)
    while len(output) < limit:
        native = native_timed(target, ids + output, limit - len(output), end, ignore_eos, stats)
        try:
            for block in native:
                if not output:
                    stats["cached"] = target.cached_tokens
                output.extend(block)
                stats["native_tokens"] += len(block)
                yield block
                if any(t in stop for t in block) or len(output) == limit:
                    return
                if text_marker is not None:
                    for token in block:
                        if token >= 199998:
                            in_text = token == text_marker
                            text_length = 0
                        elif in_text:
                            text_length += 1
                else:
                    text_length += len(block)
                cooldown -= len(block)
                if in_text and text_length >= anchor and cooldown <= 0 and misses < 2:
                    if sources is None:
                        sources = SourceDraft(ids, anchor)
                    # vLLM's scoring request needs one free completion position.
                    proposal = sources.offer(output, min(span, limit - len(output) - 1))
                    if len(proposal) >= anchor:
                        break
            else:
                return
        finally:
            native.close()
        while len(proposal) >= sources.anchor:
            tick = perf_counter()
            keep, matched = verify_source(target, ids + output, proposal, text_marker is not None)
            stats["check_s"] += perf_counter() - tick
            stats["target_passes"] += 1
            stats["copy_attempts"] += 1
            stats["copy_proposed"] += len(proposal)
            stop_at = next((i for i, tok in enumerate(keep) if tok in stop), None)
            if stop_at is not None:
                keep = keep[:stop_at + 1]
            stats["copy_matched"] += min(matched, len(keep))
            output.extend(keep)
            if stop_at is not None or len(output) == limit:
                target.finish_reason = "stop" if stop_at is not None else "length"
                yield keep
                return
            if keep:
                yield keep
            if matched != len(proposal):
                misses += matched < sources.anchor
                cooldown = 96
                span = max(24, span // 2)
                break
            # Keep the validated copy going without restarting the native decoder.
            span = min(max_span, span * 2)
            cooldown = sources.anchor
            proposal = sources.offer(output, min(span, limit - len(output) - 1))


@torch.inference_mode()
def blocks(engine, ids, limit, end, ignore_eos, stats, max_span):
    target, draft = engine.target, engine.draft
    stop = {target.tokenizer.eos_token_id, end} if not ignore_eos else set()
    output = []
    observed = set(ids)
    span, misses = 7, 0
    stats.update(attempts=0, proposed=0, agreed=0, near_ties=0, unchecked=0, native_tail=0,
                 target_passes=0, target_s=0.0, check_s=0.0, prepare_s=0.0, draft_s=0.0)
    while len(output) < limit:
        prefix = ids + output
        room = limit - len(output)
        if room < 8 or misses >= 2:
            tail = {}
            for block in copy_blocks(target, prefix, room, end, ignore_eos, tail, max_span=max_span):
                stats["native_tail"] += len(block)
                yield block
            stats["tail_stats"] = tail
            for key in ("target_passes", "target_s", "check_s"):
                stats[key] += tail[key]
            return
        tick = perf_counter()
        anchor, taps = target.run(prefix, rows=draft.window, end=end, ignore_eos=ignore_eos)
        stats["target_s"] += perf_counter() - tick
        stats["target_passes"] += 1
        if not output:
            stats["cached"] = target.cached_tokens
        yield anchor
        output.extend(anchor)
        observed.update(anchor)
        if anchor[-1] in stop:
            return
        tick = perf_counter()
        draft.prepare(prefix, taps, anchor[-1])
        torch.cuda.synchronize()
        stats["prepare_s"] += perf_counter() - tick
        tick = perf_counter()
        proposed = []
        while len(proposed) < min(span, room - 1):
            proposed.extend(draft.step())
        proposed = proposed[:min(span, room - 1)]
        stats["draft_s"] += perf_counter() - tick
        check = min(3 if span <= 7 else 5, len(proposed))
        tick = perf_counter()
        best, gaps = target.score_tokens(prefix + anchor, proposed[:check])
        stats["check_s"] += perf_counter() - tick
        stats["target_passes"] += 1
        accepted = []
        agreed = 0
        for candidate, leader, gap in zip(proposed, best, gaps):
            if candidate == leader:
                agreed += 1
            elif (agreed >= 2 and gap <= 0.35 and candidate < 199998 and leader < 199998
                  and all(target.tokenizer.decode([token]).strip().isalpha() for token in (candidate, leader))):
                stats["near_ties"] += 1
            else:
                accepted.append(leader)
                break
            accepted.append(candidate)
            if candidate in stop:
                break
        stats["attempts"] += 1
        stats["proposed"] += len(proposed)
        stats["agreed"] += agreed
        observed.update(accepted)
        if accepted == proposed[:check] and not any(t in stop for t in accepted):
            misses = 0
            extra = proposed[check:]
            # The draft cannot independently terminate or introduce a control block.
            extra = extra[:next((i for i, t in enumerate(extra) if t >= 199998 or t in stop or t not in observed), len(extra))]
            stats["unchecked"] += len(extra)
            accepted.extend(extra)
            span = min(56, span * 2)
        else:
            span = 7
            misses += 1
        output.extend(accepted)
        yield accepted
        if accepted[-1] in stop:
            return
