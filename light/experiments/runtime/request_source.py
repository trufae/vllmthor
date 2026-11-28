"""Feed source spans to vLLM's native verifier on the same request as a seven-row draft."""

from contextlib import closing, contextmanager
from time import perf_counter
from unittest.mock import patch

from experiments.runtime.source_suffix import SuffixDraft


@contextmanager
def wide_verification(width):
    from experiments.runtime.kernels.draft_extension import WideTargetDSpark
    from vllm.config import VllmConfig
    from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig

    original_shapes = VllmConfig.get_decode_cudagraph_query_lens

    def graph_shapes(config, query_len):
        shapes = original_shapes(config, query_len)
        if config.speculative_config and config.speculative_config.num_speculative_tokens == width:
            return {8: 1, 17: 1, width + 1: 1}
        return shapes

    with (patch.object(Inkling2DSparkSpeculatorConfig, "speculator_class",
                       WideTargetDSpark.__module__ + ".WideTargetDSpark"),
          patch.object(Inkling2DSparkSpeculatorConfig, "prefer_dense_token_history", True),
          patch.object(VllmConfig, "get_decode_cudagraph_query_lens", graph_shapes)):
        yield


class RequestSource:
    def __init__(self, width, tool_spans=False):
        self.width = width
        self.active = False
        self.marker = None
        self.tool_spans = bool(tool_spans)
        self.tool_min_width = width if tool_spans == "full" else 16
        self.tool_files = tool_spans == "files"
        self.tool_reads = self.tool_files or tool_spans == "reads"
        self.read_seed = None
        self.tool_marker = None
        self.metrics = dict(source_offers=0, source_proposed=0, source_matched=0, source_fallbacks=0,
                            source_partial=0, source_index_s=0.0, source_write_s=0.0)
        if tool_spans:
            self.metrics.update(source_tool_offers=0, source_tool_proposed=0, source_tool_matched=0,
                                source_tool_offers_16=0, source_tool_matched_16=0)
        if self.tool_reads:
            self.metrics.update(source_read_ranges=0, source_read_tokens=0, source_read_prepare_s=0.0,
                                source_read_offers=0, source_read_proposed=0, source_read_matched=0)
        self.reset([])

    def reset(self, prompt):
        self.prompt = prompt
        self.output = []
        self.index = None
        self.tool_index = None
        self.tool_start = None
        self.pending = []
        self.pending_read = False
        self.trace = []
        self.visible = self.marker is None
        self.text_length = 0

    def observe(self, tokens):
        if self.pending:
            matched = next((i for i, (a, b) in enumerate(zip(self.pending, tokens)) if a != b),
                           min(len(self.pending), len(tokens)))
            # The verifier may return the accepted prefix plus one corrected ID.
            if matched < min(len(self.pending), len(tokens)) - 1:
                raise RuntimeError("Target emitted tokens beyond its first source mismatch")
            if len(self.trace) < 32:
                span = dict(start=len(self.output), proposed=len(self.pending), matched=matched, emitted=len(tokens))
                if self.tool_start is not None:
                    span["channel"] = "tool"
                    if self.tool_reads:
                        span["source"] = "read_range" if self.pending_read else "current_tool"
                self.trace.append(span)
            self.metrics["source_matched"] += matched
            if self.tool_start is not None:
                self.metrics["source_tool_matched"] += matched
                if self.pending_read:
                    self.metrics["source_read_matched"] += matched
                if len(self.pending) == 16:
                    self.metrics["source_tool_matched_16"] += matched
            self.metrics["source_partial"] += matched < len(self.pending)
            self.pending = []
            self.pending_read = False
        start = len(self.output)
        self.output.extend(tokens)
        if self.index is not None:
            self.index.observe(tokens)
        if self.tool_index is not None:
            self.tool_index.observe(tokens)
        for i, token in enumerate(tokens):
            if token >= 199998:
                self.tool_start = start + i + 1 if token == self.tool_marker else None
                self.tool_index = None
                self.visible = self.marker is None or token == self.marker or self.tool_start is not None
                self.text_length = 0
            elif self.visible:
                self.text_length += 1

    def offer(self, remaining):
        minimum = self.tool_min_width if self.tool_start is not None else 16
        if not self.visible or self.text_length < 16 or remaining <= minimum:
            return []
        tick = perf_counter()
        if self.tool_start is not None:
            if self.tool_index is None:
                seed = []
                if self.read_seed is not None:
                    seed, count = self.read_seed()
                    self.metrics["source_read_ranges"] += count
                    self.metrics["source_read_tokens"] += len(seed) - count
                    self.metrics["source_read_prepare_s"] += perf_counter() - tick
                self.tool_index = SuffixDraft(seed, 16, None)
                self.tool_index.observe(self.output[self.tool_start:])
            index = self.tool_index
        else:
            if self.index is None:
                self.index = SuffixDraft(self.prompt, 16, self.marker)
                self.index.observe(self.output)
            index = self.index
        offered = index.offer(self.output, min(self.width, remaining - 1))
        self.metrics["source_index_s"] += perf_counter() - tick
        size = self.width if len(offered) >= self.width else minimum
        if len(offered) < size:
            return []
        self.pending = offered[:size]
        self.metrics["source_offers"] += 1
        self.metrics["source_proposed"] += size
        if self.tool_start is not None:
            self.metrics["source_tool_offers"] += 1
            self.metrics["source_tool_proposed"] += size
            self.metrics["source_tool_offers_16"] += int(size == 16)
            self.pending_read = self.tool_reads and index.last_source == 0
            if self.pending_read:
                self.metrics["source_read_offers"] += 1
                self.metrics["source_read_proposed"] += size
        return self.pending

    def attach(self, llm):
        import torch

        core = llm.llm_engine.engine_core.engine_core
        scheduler = core.scheduler
        if core.async_scheduling or not core.check_for_draft_tokens:
            raise ValueError("In-request source verification requires synchronous draft scheduling")
        state, = llm.collective_rpc(lambda worker: worker.model_runner.req_states)
        if state.draft_tokens.shape[1] != self.width:
            raise ValueError("The worker must reserve the full source verification width")
        add = scheduler.add_request
        update = scheduler.update_from_output
        update_drafts = scheduler.update_draft_token_ids

        def add_request(request):
            self.reset(request.prompt_token_ids or [])
            return add(request)

        def observe_output(schedule, model_output):
            result = update(schedule, model_output)
            for batch in result.values():
                for output in batch.outputs:
                    if self.active and output.new_token_ids:
                        self.observe(output.new_token_ids)
            return result

        def choose_drafts(drafts):
            for n, request_id in enumerate(drafts.req_ids):
                request = scheduler.requests.get(request_id)
                if request is None or request.is_finished() or request.is_prefill_chunk:
                    continue
                proposal = []
                if self.active and not request.use_structured_output:
                    proposal = self.offer(request.max_tokens - request.num_output_tokens)
                if proposal:
                    # The scheduler needs the width; the GPU sampler reads the actual slot.
                    tick = perf_counter()
                    slot = state.req_id_to_index[request_id]
                    row = state.draft_tokens[slot, :len(proposal)]
                    # The previous draft scatter may still be in flight on the worker stream.
                    torch.cuda.synchronize(row.device)
                    row.copy_(torch.tensor(proposal, dtype=row.dtype))
                    self.metrics["source_write_s"] += perf_counter() - tick
                    drafts.draft_token_ids[n] = proposal
                else:
                    drafts.draft_token_ids[n] = drafts.draft_token_ids[n][:7]
                    self.metrics["source_fallbacks"] += int(self.active)
            return update_drafts(drafts)

        scheduler.add_request = add_request
        scheduler.update_from_output = observe_output
        scheduler.update_draft_token_ids = choose_drafts

def verified_stream(target, ids, limit, end, ignore_eos, stats, marker=None, tool_marker=None, read_seed=None):
    source = target.request_source
    if source is None:
        raise ValueError("The in_request sampler requires a server with --source-verify-width")
    before = source.metrics.copy()
    source.active, source.marker = True, marker
    source.tool_marker = tool_marker if source.tool_spans else None
    source.read_seed = read_seed
    stats.update(target_passes=1, target_s=0.0, check_s=0.0)
    try:
        with closing(target.stream(ids, limit, end, ignore_eos)) as stream:
            while True:
                tick = perf_counter()
                block = next(stream, None)
                stats["target_s"] += perf_counter() - tick
                if block is None:
                    break
                yield block
    finally:
        source.active, source.marker, source.tool_marker = False, None, None
        source.read_seed = None
        stats.update({key: value - before[key] for key, value in source.metrics.items()})
        stats["source_trace"] = source.trace.copy()
        stats["copy_proposed"] = stats["source_proposed"]
        stats["cached"] = target.cached_tokens
