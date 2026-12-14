"""Complete a native seven-token proposal from an unambiguous span of this request."""

from contextlib import contextmanager
from types import MethodType

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _complete(Draft, Input, Anchor, Spans, Stats, MASK: tl.constexpr, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    p = Draft + row * STRIDE
    a = tl.load(Input + tl.load(Anchor + row)).to(tl.uint32)
    b = tl.load(p).to(tl.uint32)
    c = tl.load(p + 1).to(tl.uint32)
    d = tl.load(p + 2).to(tl.uint32)
    bucket = ((a * 2654435761) ^ (b * 2246822519) ^ (c * 3266489917) ^ (d * 668265263)) & MASK
    entry = Spans + bucket * 8
    match = ((tl.load(entry) == a) & (tl.load(entry + 1) == b) &
             (tl.load(entry + 2) == c) & (tl.load(entry + 3) == d))
    i = tl.arange(0, 4)
    original = tl.load(p + 3 + i)
    source = tl.load(entry + 4 + i)
    changed = match & (original != source)
    tl.store(p + 3 + i, source, changed)
    tl.atomic_add(Stats, match.to(tl.int32))
    tl.atomic_add(Stats + 1, tl.sum(changed.to(tl.int32)))


class SourceConsensus:
    slots = 65536

    @contextmanager
    def initialize(self):
        from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
        sample = Inkling2DSparkSpeculator._sample_sequential
        self.host = torch.full((self.slots, 8), -1, dtype=torch.int32, pin_memory=True)
        self.table = self.host.to("cuda")
        self.stats = torch.zeros(2, device="cuda", dtype=torch.int32)
        self.previous = None

        def propose(spec, n, hidden):
            if "_sample_sequential" not in vars(spec):
                spec._sample_sequential = MethodType(propose, spec)
            sample(spec, n, hidden)
            _complete[(n,)](spec.draft_tokens, spec.input_buffers.input_ids, spec._anchor_idx,
                            self.table, self.stats, self.slots - 1, spec.draft_tokens.stride(0), num_warps=1)

        Inkling2DSparkSpeculator._sample_sequential = propose
        try:
            yield
        finally:
            # Keep the replacement on this engine's draft across eager single steps.
            # The compiled CUDA graphs have already captured its kernel.
            Inkling2DSparkSpeculator._sample_sequential = sample

    @torch.inference_mode()
    def prepare(self, ids):
        self.stats.zero_()
        recent = tuple(ids[-32768:])
        if recent == self.previous:
            return
        self.previous = recent
        table = self.host.numpy()
        table.fill(-1)
        if len(recent) >= 8:
            spans = np.lib.stride_tricks.sliding_window_view(np.asarray(recent, dtype=np.int32), 8)
            spans = spans[np.all(spans < 199998, axis=1)]
            a, b, c, d = spans[:, :4].astype(np.uint32).T
            buckets = ((a * 2654435761) ^ (b * 2246822519) ^ (c * 3266489917) ^ (d * 668265263)) & (self.slots - 1)
            order = np.argsort(buckets, kind="stable")
            buckets, spans = buckets[order], spans[order]
            table[buckets] = spans
            conflicts = (buckets[1:] == buckets[:-1]) & np.any(spans[1:] != spans[:-1], axis=1)
            table[buckets[1:][conflicts]] = -1
        self.table.copy_(self.host)
