"""Choose four or seven native DSpark proposals from committed progress on a single request."""

from collections import deque
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from time import perf_counter


class DepthController:
    def __init__(self, window, cost_ratio=None, trace_requests=False):
        self.window = window
        self.cost_ratio = cost_ratio
        self.blocks = {4: 0, 7: 0}
        self.committed = {4: 0, 7: 0}
        self.switches = 0
        self.initial_four_probes = 0
        self.periodic_seven_probes = 0
        self.trace = deque(maxlen=128)
        self.request_steps = bytearray() if trace_requests else None
        self.reset()

    def reset(self):
        if self.request_steps is not None:
            self.request_steps.clear()
            self.request_chunks = []
        self.depth = 7
        self.prefix = deque(maxlen=self.window)
        self.tail = deque(maxlen=self.window)
        self.cost = {depth: deque(maxlen=self.window) for depth in (4, 7)}
        self.stable = 0

    def observe(self, verified, drafted, committed, elapsed):
        if verified not in (4, 7) or not 1 <= committed <= verified + 1:
            return
        self.blocks[verified] += 1
        self.committed[verified] += committed
        if self.request_steps is not None:
            self.request_steps.extend((verified, drafted or 0, committed))
        self.trace.append((verified, drafted, committed, round(elapsed * 1000, 3)))
        self.prefix.append(min(5, committed))
        if verified == 7:
            self.tail.append(committed)
        # A transition verifies the previous shape and drafts a different one.
        # Only stationary steps estimate the total cost of running at one width.
        if verified != drafted or verified != self.depth:
            return
        if self.cost_ratio is None:
            if elapsed <= 0:
                return
            self.cost[verified].append(elapsed)
        self.stable += 1
        if self.stable % self.window:
            return
        if self.cost_ratio is None and not self.cost[4]:
            next_depth = 4
            self.initial_four_probes += 1
        elif self.depth == 4 and self.stable >= 4 * self.window:
            next_depth = 7
            self.periodic_seven_probes += 1
        else:
            # Four can observe saturation at five committed tokens. Estimate
            # the remaining tail conditional on saturation from the seven probes.
            saturated = sum(n >= 5 for n in self.tail)
            tail_per_hit = sum(max(0, n - 5) for n in self.tail) / max(1, saturated)
            progress4 = sum(self.prefix)
            progress7 = progress4 + self.prefix.count(5) * tail_per_hit
            if self.cost_ratio is None:
                time4, time7 = (sum(self.cost[d]) / len(self.cost[d]) for d in (4, 7))
                next_depth = 4 if progress4 / time4 > progress7 / time7 else 7
            else:
                next_depth = 4 if progress4 * self.cost_ratio > progress7 else 7
        if next_depth != self.depth:
            self.depth = next_depth
            self.stable = 0
            self.switches += 1

    def attach(self, llm):
        scheduler = llm.llm_engine.engine_core.engine_core.scheduler
        if scheduler.dynamic_sd_lookup != [0, 7]:
            raise ValueError("Adaptive depth requires the batch-one seven-proposal schedule")
        add = scheduler.add_request
        update = scheduler.update_from_output
        previous = None

        def add_request(request):
            nonlocal previous
            self.reset()
            scheduler.dynamic_sd_lookup[1] = self.depth
            previous = None
            return add(request)

        def update_from_output(scheduled, model):
            nonlocal previous
            result = update(scheduled, model)
            now = perf_counter()
            for batch in result.values():
                for output in batch.outputs:
                    issued = scheduled.scheduled_spec_decode_tokens.get(output.request_id, ())
                    measured = previous is not None and output.finish_reason is None
                    if self.request_steps is not None and output.new_token_ids:
                        self.request_chunks.append((len(issued) if measured else 0, tuple(output.new_token_ids)))
                    if measured:
                        self.observe(len(issued), scheduled.num_spec_tokens_to_schedule,
                                     len(output.new_token_ids), now - previous)
                    previous = now
            scheduler.dynamic_sd_lookup[1] = self.depth
            return result

        scheduler.add_request = add_request
        scheduler.update_from_output = update_from_output

    def request_path(self):
        if self.request_steps is not None:
            return dict(steps=len(self.request_steps) // 3, sha256=sha256(self.request_steps).hexdigest())

    def channel_counts(self, emitted, markers):
        """Join scheduler widths to the tokens actually returned by a native chat call."""
        if self.request_steps is None:
            return None
        pos = boundaries = edges = 0
        phase = "framing"
        counts = {}
        for width, ids in self.request_chunks:
            if pos == len(emitted):
                break
            chunk = emitted[pos:pos + len(ids)]
            if tuple(chunk) != ids[:len(chunk)]:
                return dict(aligned=False, matched_tokens=pos)
            pos += len(chunk)
            controls = [markers[t] for t in chunk if t in markers]
            if controls:
                phase = controls[-1]
                boundaries += 1
            elif width in (4, 7) and len(chunk) == len(ids) and len(ids) <= width + 1:
                by_width = counts.setdefault(phase, {})
                row = by_width.setdefault(width, dict(blocks=0, tokens=0, saturated=0, beyond_five=0))
                row["blocks"] += 1
                row["tokens"] += len(chunk)
                row["saturated"] += len(chunk) == width + 1
                row["beyond_five"] += max(0, len(chunk) - 5)
            else:
                edges += 1
        return dict(aligned=pos == len(emitted), matched_tokens=pos, boundaries=boundaries, edges=edges, phases=counts)

    def counters(self):
        values = dict(depth_blocks=[self.blocks[4], self.blocks[7]],
                    depth_committed=[self.committed[4], self.committed[7]],
                    depth_switches=self.switches, initial_four_probes=self.initial_four_probes,
                    periodic_seven_probes=self.periodic_seven_probes, depth_trace=list(self.trace))
        if self.request_steps is not None:
            values["depth_request_path"] = self.request_path()
        return values


@contextmanager
def adaptive_heads():
    from experiments.runtime.draft_depth import sample_prefix
    from vllm.config import VllmConfig
    from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

    query_lens = VllmConfig.get_decode_cudagraph_query_lens
    initialize = Inkling2DSparkSpeculator.__init__

    def target_shapes(config, query_len):
        shapes = query_lens(config, query_len)
        if query_len == 8 and shapes == {8: 1}:
            return {5: 1, 8: 1}
        return shapes

    def initialize_adaptive(spec, *args, **kwargs):
        initialize(spec, *args, **kwargs)
        if spec.num_speculative_steps != 7 or spec.max_num_reqs != 1:
            raise ValueError("Adaptive heads require Inkling's seven learned positions and one request")
        init_graphs = spec.init_cudagraph_manager
        capture = spec.capture
        propose = spec.propose
        heads = {4: partial(sample_prefix, spec, 4), 7: spec._sample_sequential}
        managers = {}

        def init_both(mode):
            for depth in (4, 7):
                init_graphs(mode)
                managers[depth] = spec.query_cudagraph_manager

        def select(depth):
            spec._sample_sequential = heads[depth]
            spec.query_cudagraph_manager = managers[depth]

        def capture_both():
            for depth in (4, 7):
                select(depth)
                capture()

        def propose_depth(*args, **kwargs):
            # Dummy profiling can run before the graph managers exist.
            if managers:
                select(4 if kwargs.get("num_speculative_tokens") == 4 else 7)
            return propose(*args, **kwargs)

        spec.init_cudagraph_manager = init_both
        spec.capture = capture_both
        spec.propose = propose_depth

    VllmConfig.get_decode_cudagraph_query_lens = target_shapes
    Inkling2DSparkSpeculator.__init__ = initialize_adaptive
    try:
        yield
    finally:
        Inkling2DSparkSpeculator.__init__ = initialize
        VllmConfig.get_decode_cudagraph_query_lens = query_lens
