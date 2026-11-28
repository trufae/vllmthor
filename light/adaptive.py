"""Try longer local drafts after agreement and hand difficult spans back to native DSpark."""

from contextlib import closing, nullcontext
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
def checked_fitted_blocks(engine, ids, limit, end, ignore_eos, stats):
    target, draft = engine.target, engine.draft
    span = getattr(target, "fitted_span", None)
    if not span or draft is None:
        raise ValueError("The fitted sampler needs the serial --fitted-span experiment")
    out = []
    stops = set() if ignore_eos else {target.tokenizer.eos_token_id, end}
    reuse = getattr(target, "fitted_reuse_features", False)
    next_taps = None
    stats.update(fitted_span=span, target_passes=0, target_s=0.0, prepare_s=0.0, draft_s=0.0,
                 check_s=0.0, proposed=0, matched=0, accepted_by_position=[0]*span,
                 proposal_width_counts=[0]*span)
    if reuse:
        stats.update(reused_anchors=0, missing_feature_tails=0)
    while len(out) < limit:
        if next_taps is None:
            prefix = ids + out
            tick = perf_counter()
            anchor, taps = target.run(prefix, capture=len(out)+1 < limit, rows=draft.window, end=end, ignore_eos=ignore_eos)
            stats["target_s"] += perf_counter() - tick
            stats["target_passes"] += 1
            if not out:
                stats["cached"] = target.cached_tokens
            out.extend(anchor)
            yield anchor
            if anchor[-1] in stops or len(out) == limit:
                break
        else:
            prefix, anchor = ids + out[:-1], out[-1:]
            taps, next_taps = next_taps, None
            stats["reused_anchors"] += 1
        # The scoring API needs space for its own one-token completion.
        count = min(span, limit-len(out), engine.limit-len(prefix)-len(anchor)-1)
        if count <= 0:
            continue
        tick = perf_counter()
        draft.prepare(prefix, taps, anchor[-1])
        torch.cuda.synchronize()
        stats["prepare_s"] += perf_counter() - tick
        tick = perf_counter()
        proposal = []
        while len(proposal) < count:
            proposal.extend(draft.step())
        proposal = proposal[:count]
        stats["draft_s"] += perf_counter() - tick
        tick = perf_counter()
        score_prefix = prefix + anchor
        with target.capture_score_rows(draft.window + count + 2) if reuse else nullcontext():
            kept, matched = verify_source(target, score_prefix, proposal, False)
            stop = next((i for i,tok in enumerate(kept) if tok in stops), None)
            if stop is not None:
                kept = kept[:stop+1]
            if reuse and stop is None and len(out) + len(kept) < limit:
                # The last verified output is the next anchor. No rejected candidate belongs in its input.
                causal = score_prefix + kept[:-1]
                next_taps = target.tail(causal, len(causal), draft.window)
                if next_taps is None:
                    stats["missing_feature_tails"] += 1
                else:
                    target.remember_tail(causal, next_taps)
        stats["check_s"] += perf_counter() - tick
        stats["target_passes"] += 1
        matched = min(matched, len(kept))
        stats["proposed"] += count
        stats["proposal_width_counts"][count-1] += 1
        stats["matched"] += matched
        for i in range(matched):
            stats["accepted_by_position"][i] += 1
        out.extend(kept)
        yield kept
        if stop is not None:
            break
    target.finish_reason = "stop" if out[-1] in stops else "length"


@torch.inference_mode()
def copy_blocks(target, ids, limit, end, ignore_eos, stats, text_marker=None, anchor=16, max_span=128, policy="last"):
    """Alternate native DSpark and longer source spans scored in parallel by the teacher."""
    sources = None
    output = []
    stop = {target.tokenizer.eos_token_id, end} if not ignore_eos else set()
    span, cooldown, misses = 48, anchor, 0
    in_text = text_marker is None
    text_length = 0
    stats.update(copy_attempts=0, copy_proposed=0, copy_matched=0, native_tokens=0,
                 target_passes=0, target_s=0.0, check_s=0.0)
    if policy != "last":
        from experiments.runtime.source_suffix import SuffixDraft, pays_to_check
        stats.update(copy_policy=policy, lookup_s=0.0, lookups=0, steady_native_s=0.0,
                     steady_native_tokens=0, declined_checks=0)
    last_check = 0
    while len(output) < limit:
        native = native_timed(target, ids + output, limit - len(output), end, ignore_eos, stats)
        previous_time = stats["target_s"]
        first_block = True
        try:
            for block in native:
                if policy != "last":
                    interval = stats["target_s"] - previous_time
                    if first_block:
                        if output:
                            stats["last_restart_s"] = interval
                        first_block = False
                    else:
                        stats["steady_native_s"] += interval
                        stats["steady_native_tokens"] += len(block)
                    previous_time = stats["target_s"]
                    if sources is not None:
                        sources.observe(block)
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
                if in_text and text_length >= anchor and cooldown <= 0 and (misses < 2 or policy != "last"):
                    tick = perf_counter() if policy != "last" else 0
                    if sources is None:
                        if policy == "last":
                            sources = SourceDraft(ids, anchor)
                        else:
                            sources = SuffixDraft(ids, anchor, text_marker)
                            sources.observe(output)
                    # vLLM's scoring request needs one free completion position.
                    proposal = sources.offer(output, min(span, limit - len(output) - 1))
                    if policy != "last":
                        stats["lookup_s"] += perf_counter() - tick
                        stats["lookups"] += 1
                    if (policy == "cost" and len(proposal) >= anchor and len(output) - last_check < 256
                            and not pays_to_check(stats, len(proposal))):
                        stats["declined_checks"] += 1
                        cooldown = anchor
                        continue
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
            if policy != "last":
                sources.observe(keep)
                last_check = len(output)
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
            tick = perf_counter() if policy != "last" else 0
            proposal = sources.offer(output, min(span, limit - len(output) - 1))
            if policy != "last":
                stats["lookup_s"] += perf_counter() - tick
                stats["lookups"] += 1


@torch.inference_mode()
def blocks(engine, ids, limit, end, ignore_eos, stats, max_span, policy="last"):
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
            for block in copy_blocks(target, prefix, room, end, ignore_eos, tail, max_span=max_span, policy=policy):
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
