# SPDX-License-Identifier: Apache-2.0
"""Extend Inkling's seven learned guesses using only this request's committed history."""

from contextlib import contextmanager
from copy import copy
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig


@triton.jit
def extend_draft(Draft, History, Length, Slots, Counts, ROW: tl.constexpr, DEPTH: tl.constexpr,
                 WINDOW: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    end = tl.load(Length + slot)
    hist = History + slot.to(tl.int64) * ROW
    draft = Draft + row * DEPTH
    # Candidate positions end a match and have a complete, observed continuation.
    positions = end - (DEPTH - 7) - WINDOW + tl.arange(0, WINDOW)
    valid = positions >= 0
    last = tl.load(draft + 6)
    length = tl.full((WINDOW,), 0, tl.int32)
    for i in tl.static_range(4):
        source = tl.load(hist + positions - i, valid & (positions >= i), other=-1)
        token = tl.load(draft + 6 - i)
        valid = valid & (source == token)
        length += valid.to(tl.int32)
    # Prefer the longest suffix, then its most recent occurrence. On a miss,
    # repeat the last learned ID so a fixed-width verifier always has valid IDs.
    rank = length * WINDOW + tl.arange(0, WINDOW)
    best = tl.max(rank, axis=0)
    if Counts is not None:
        tl.atomic_add(Counts + best // WINDOW, 1)
    found = best >= WINDOW
    match = end - (DEPTH - 7) - WINDOW + best % WINDOW
    for i in tl.static_range(DEPTH - 7):
        token = tl.load(hist + match + i + 1, found, other=0)
        tl.store(draft + 7 + i, tl.where(found, token, last))


class WideTargetDSpark(Inkling2DSparkSpeculator):
    """Capture a seven-position learned draft with a wider target verification buffer."""

    def __init__(self, vllm_config, device, req_states):
        self.verify_depth = vllm_config.speculative_config.num_speculative_tokens
        # The worker owns the wide target buffers. Only the learned drafter sees
        # the checkpoint's native width, including during model and graph setup.
        native = copy(vllm_config)
        native.speculative_config = copy(vllm_config.speculative_config)
        native.speculative_config.num_speculative_tokens = 7
        # vLLM revalidates the draft config while loading weights. Recompute
        # its derived graph sizes from the request sizes and native depth.
        native.compilation_config = copy(vllm_config.compilation_config)
        native.compilation_config.cudagraph_capture_sizes = None
        native.compilation_config.max_cudagraph_capture_size = None
        super().__init__(native, device)
        self.draft_tokens = self.draft_tokens.new_zeros((self.max_num_reqs, self.verify_depth))

    def _num_graph_context_tokens(self, num_reqs):
        # The draft KV precompute must consume all rows from the wider teacher.
        return min(num_reqs * (self.verify_depth + 1), self.max_num_tokens)


class ExtendedDSpark(WideTargetDSpark):
    measure_matches = False

    def __init__(self, vllm_config, device, req_states):
        super().__init__(vllm_config, device, req_states)
        if self.verify_depth not in (8, 9):
            raise ValueError("Extended DSpark requires eight or nine verification slots")
        self.history = req_states
        self.match_counts = torch.zeros(5, device=device, dtype=torch.int64) if self.measure_matches else None

    def propose(self, input_batch, *args, **kwargs):
        draft = super().propose(input_batch, *args, **kwargs)
        if not kwargs.get("dummy_run") and kwargs.get("num_speculative_tokens") != 0:
            history = self.history.all_token_ids.gpu
            extend_draft[(input_batch.num_reqs,)](
                draft, history, self.history.total_len.gpu, input_batch.idx_mapping, self.match_counts,
                history.stride(0), self.verify_depth, 1024)
        return draft


@contextmanager
def extended_head(metrics):
    with (
        patch.object(Inkling2DSparkSpeculatorConfig, "speculator_class", __name__ + ".ExtendedDSpark"),
        patch.object(Inkling2DSparkSpeculatorConfig, "prefer_dense_token_history", True),
        patch.object(ExtendedDSpark, "measure_matches", metrics),
    ):
        yield


def suffix_counts(worker):
    return worker.model_runner.speculator.match_counts.tolist()
