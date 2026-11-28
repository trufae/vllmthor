# SPDX-License-Identifier: Apache-2.0
"""Run a shorter Markov head on Inkling's full draft backbone and measure target graph replays."""

from contextlib import contextmanager
from functools import partial

import torch


def sample_prefix(spec, depth, num_reqs, head_hidden):
    # Greedy path of vLLM's Inkling2DSparkSpeculator._sample_sequential.
    # The backbone's sample-index buffer always has seven entries per request.
    indices = spec.sample_indices.view(-1, spec.num_speculative_steps)[:num_reqs, :depth]
    hidden = head_hidden[indices.reshape(-1)]
    model = spec.model
    base = model.compute_base_logits(hidden).view(num_reqs, depth, -1)
    context = model.model.markov_head.context(hidden, spec.f_rnn[:num_reqs])
    state = hidden.new_zeros(num_reqs, model.config.markov_rank)
    prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
    for i in range(depth):
        state, bias = model.markov_step(state, prev, context[i])
        prev = model.markov_argmax(base[:, i], bias)
        spec.draft_tokens[:num_reqs, i] = prev


@contextmanager
def prefix_head(depth):
    from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
    initialize = Inkling2DSparkSpeculator.__init__

    def initialize_prefix(spec, *args, **kwargs):
        initialize(spec, *args, **kwargs)
        schedule = getattr(spec.speculative_config, "num_speculative_tokens_per_batch_size", None)
        if spec.num_speculative_steps != 7 or not schedule or list(map(tuple, schedule)) != [(1, 1, depth)]:
            raise RuntimeError("The Light prefix head requires the matching vLLM verification schedule")
        spec._sample_sequential = partial(sample_prefix, spec, depth)

    Inkling2DSparkSpeculator.__init__ = initialize_prefix
    try:
        yield
    finally:
        Inkling2DSparkSpeculator.__init__ = initialize


def start_target_profile(worker, shapes=()):
    """Time the first 64 graph replays, or up to 64 per requested verification shape."""
    manager = getattr(worker.model_runner, "cudagraph_manager", None)
    if manager is None or not hasattr(manager, "run_fullgraph"):
        return
    replay = manager.run_fullgraph
    events = worker.light_target_events = []
    remaining = dict.fromkeys(shapes, 64)

    def timed(desc):
        rows = desc.num_tokens
        if shapes and rows not in remaining:
            return replay(desc)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = replay(desc)
        end.record()
        events.append((rows, start, end))
        if shapes:
            remaining[rows] -= 1
            if remaining[rows] == 0:
                del remaining[rows]
        if (not shapes and len(events) == 64) or (shapes and not remaining):
            manager.run_fullgraph = replay
        return output

    manager.run_fullgraph = timed


def target_profile(worker):
    events = getattr(worker, "light_target_events", None)
    if events is None:
        return None
    return [(rows, round(start.elapsed_time(end), 4)) for rows, start, end in events if end.query()]
