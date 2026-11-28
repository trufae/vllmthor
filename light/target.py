"""Full Inkling prefill with bounded collection of the features used by DSpark."""

from collections import deque
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind


def native_params(count, end, ignore_eos, structured=None):
    return SamplingParams(temperature=0, max_tokens=count, ignore_eos=ignore_eos,
                          stop_token_ids=[end] if end is not None else None,
                          detokenize=False, output_kind=RequestOutputKind.DELTA, structured_outputs=structured)


class Target:
    def __init__(self, revision, limit, kv_gib, teacher="eager", draft_sampling="probabilistic", draft_vocab=0,
                 decode_alignment="stock", draft_consensus=False, draft_selection="stock", draft_metrics=False,
                 draft_depth=7, draft_vocab_refresh=0, adaptive_depth_window=0, expert_tile_pair="stock/stock",
                 checkpoint="Inkling-2-Mini", loop_passes=None, attention_kv="bf16", source_verify_width=0,
                 refresh_kernel="torch", batch_sessions=0, batch_shortlist="full", proposal_head=None,
                 proposal_strength=1.0, target_adapter=None, draft_temperature=None, refresh_upload="sync",
                 mxfp8_expert_tiles="stock/stock", draft_code_rows=0, adaptive_depth_cost_ratio=None,
                 source_tool_spans=False, source_gate_tile="stock", proposal_table=False):
        if draft_depth != 7 and (draft_depth not in (4, 6, 8, 9) or teacher != "dspark"
                                or draft_sampling != "greedy" or draft_consensus):
            raise ValueError("Experimental depths require greedy DSpark and disabled draft consensus")
        hub = Path("/root/.cache/huggingface/hub") / ("models--thinkingmachines--" + checkpoint)
        revision = revision or (hub / "refs/main").read_text().strip()
        self.snapshot = hub / "snapshots" / revision
        config = json.loads((self.snapshot / "config.json").read_text())
        self.source_verify_width = source_verify_width
        self.request_source = None
        self.attention_kv = attention_kv
        self.checkpoint = checkpoint
        self.batch_sessions = batch_sessions
        self.batch_shortlist = batch_shortlist
        self.proposal_head = None
        self.proposal_head_name = proposal_head
        loop = config["text_config"]["loop_config"]
        self.loop_passes = loop["num_passes"] if loop_passes is None else loop_passes
        if loop_passes is not None and (not loop.get("is_varloop") or loop_passes < 1 or teacher != "target"):
            raise ValueError("A custom pass count requires a variable-loop checkpoint and target-only decoding")
        self.prefix_cache = limit > 8192
        self.teacher = teacher
        self.draft_sampling = draft_sampling if teacher == "dspark" else None
        self.draft_vocab = draft_vocab
        self.draft_selection = draft_selection
        self.draft_depth = draft_depth if teacher == "dspark" else None
        self.draft_metrics = draft_metrics
        self.expert_tile_pair = expert_tile_pair
        self.mxfp8_expert_tiles = mxfp8_expert_tiles
        self.source_gate_tile = source_gate_tile
        self.depth_controller = None
        self.adaptive_depth_window = adaptive_depth_window
        self.decode_alignment = decode_alignment
        if decode_alignment in ("small", "wide"):
            from functools import partial
            from kernels.routes import align
            from vllm.models.inkling2.nvidia.ops import moe_sm90
            moe_sm90.moe_align_block_size = partial(align, max_routes=80) if decode_alignment == "wide" else align
        self.draft_vocab_refresh = draft_vocab_refresh
        self.draft_code_rows = draft_code_rows
        self.vocab = None
        self.consensus = None
        if draft_consensus:
            from experiments.runtime.kernels.consensus import SourceConsensus
            self.consensus = SourceConsensus()
        if draft_vocab and not batch_sessions:
            from verified_vocab import DraftVocabulary, RollingDraftVocabulary
            if draft_vocab_refresh:
                self.vocab = RollingDraftVocabulary(draft_vocab, draft_selection, draft_vocab_refresh, refresh_kernel,
                                                    refresh_upload)
            else:
                self.vocab = DraftVocabulary(draft_vocab, draft_selection)
            if draft_code_rows:
                self.vocab.add_code_rows(draft_code_rows, revision)
        spec = teacher == "dspark"
        optimized = {}
        if teacher == "target":
            optimized["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
        if loop_passes is not None:
            optimized["hf_overrides"] = {"text_config": {"loop_num_passes": loop_passes}}
        if spec:
            # Eager prefill keeps the feature hook available to Light's localized draft.
            optimized = dict(speculative_config={"method": "dspark", "num_speculative_tokens": max(7, draft_depth),
                                                 "draft_sample_method": draft_sampling},
                             compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
        with ExitStack() as setup:
            if draft_temperature is not None:
                from experiments.runtime.draft_noise import draft_noise
                setup.enter_context(draft_noise(draft_temperature))
            if target_adapter:
                from experiments.runtime.target_adapter import install_target_adapter
                setup.enter_context(install_target_adapter(target_adapter, revision))
            if proposal_head:
                from experiments.runtime.proposal_head import ProposalHead, loaded_proposal_head
                self.proposal_head = ProposalHead(self.vocab, None if proposal_head == "collect" else proposal_head,
                                                  proposal_strength, revision, precompute=proposal_table)
                if self.proposal_head.collector:
                    optimized["async_scheduling"] = False
                setup.enter_context(self.proposal_head.initialize())
            if batch_shortlist != "full":
                from experiments.runtime.kernels.batch_vocab import scoped_vocab
                setup.enter_context(scoped_vocab(draft_vocab, batch_shortlist))
            if source_verify_width:
                from experiments.runtime.request_source import RequestSource, wide_verification
                if (not spec or draft_sampling != "greedy" or draft_depth != 7 or adaptive_depth_window
                        or draft_consensus or source_verify_width not in (32, 64)):
                    raise ValueError("In-request source verification needs greedy seven-proposal DSpark")
                self.request_source = RequestSource(source_verify_width, source_tool_spans)
                optimized["async_scheduling"] = False
                optimized["speculative_config"]["num_speculative_tokens"] = source_verify_width
                setup.enter_context(wide_verification(source_verify_width))
            if attention_kv != "bf16":
                from experiments.runtime.kernels.attention_cache import attention_cache
                setup.enter_context(attention_cache(attention_kv))
            if (expert_tile_pair, mxfp8_expert_tiles, source_gate_tile) != ("stock/stock", "stock/stock", "stock"):
                from experiments.runtime.kernels.expert_tiles import expert_tiles
                setup.enter_context(expert_tiles(expert_tile_pair, mxfp8_expert_tiles, source_gate_tile))
            if adaptive_depth_window:
                from experiments.runtime.adaptive_depth import DepthController, adaptive_heads
                if draft_depth != 7 or not spec or draft_sampling != "greedy" or draft_consensus:
                    raise ValueError("Adaptive depth requires greedy seven-proposal DSpark without consensus")
                self.depth_controller = DepthController(adaptive_depth_window, adaptive_depth_cost_ratio, draft_metrics)
                optimized["speculative_config"]["num_speculative_tokens_per_batch_size"] = [(1, 1, 7)]
                setup.enter_context(adaptive_heads())
            if spec and draft_depth < 7:
                from experiments.runtime.draft_depth import prefix_head
                # Preserve the checkpoint's width. The verifier schedules the
                # valid prefix plus one target row and captures that graph size.
                optimized["speculative_config"]["num_speculative_tokens_per_batch_size"] = [(1, 1, draft_depth)]
                setup.enter_context(prefix_head(draft_depth))
            if draft_depth > 7:
                from experiments.runtime.kernels.draft_extension import extended_head
                setup.enter_context(extended_head(draft_metrics))
            if self.vocab:
                setup.enter_context(self.vocab.initialize())
            if self.consensus:
                setup.enter_context(self.consensus.initialize())
            self.llm = LLM(
                model=str(self.snapshot), enforce_eager=teacher == "eager", language_model_only=True,
                enable_prefix_caching=self.prefix_cache, max_model_len=limit, max_num_seqs=batch_sessions or 1,
                disable_log_stats=not draft_metrics,
                prefix_cache_retention_interval=32768 if self.prefix_cache else 0,
                max_num_batched_tokens=min(limit, 512 if teacher == "eager" else 2048), gpu_memory_utilization=0.22,
                kv_cache_memory_bytes=int(kv_gib * 1024**3), distributed_executor_backend="uni",
                trust_remote_code=True, dtype="bfloat16", kv_cache_dtype="bfloat16", **optimized,
            )
        if self.request_source:
            self.request_source.attach(self.llm)
        if self.proposal_head:
            self.proposal_readback = self.llm.collective_rpc(loaded_proposal_head)[0]
            if self.proposal_head.collector:
                self.proposal_head.attach_collector(self.llm)
        if draft_vocab_refresh:
            self.vocab.watch(self.llm)
        if self.depth_controller:
            self.depth_controller.attach(self.llm)
        if draft_selection == "audit":
            self.vocab.audit_counts.zero_()  # exclude engine warmup and capture
        if draft_metrics:
            from experiments.runtime.draft_depth import start_target_profile
            shapes = (8, 17, source_verify_width + 1) if source_verify_width else ()
            self.llm.collective_rpc(start_target_profile, args=(shapes,))
        self.model = self.llm.apply_model(lambda model: model)[0]
        self.draft_noise = None
        if draft_temperature is not None:
            from experiments.runtime.draft_noise import applied_noise
            self.draft_noise, = self.llm.collective_rpc(applied_noise)
        self.adapter_info = self.model.light_target_adapter if target_adapter else None
        if attention_kv != "bf16":
            from experiments.runtime.kernels.attention_cache import cache_inventory
            self.attention_cache_inventory = cache_inventory(self.model, attention_kv)
        if loop_passes is not None:
            actual = self.model.text_config
            if actual.num_loop_passes != loop_passes:
                raise RuntimeError(f"Requested {loop_passes} core passes but model loaded {actual.num_loop_passes}")
            self.layer_visits = actual.num_layer_visits
        self.tokenizer = self.llm.get_tokenizer()
        self.layer_ids = tuple(config["mtp_config"]["target_layer_ids"])
        self.native_aux = tuple(self.model.model.aux_hidden_state_layers)
        self.blocks = deque()
        self.keep = self.held = self.cached_tokens = 0
        self.finish_reason = None
        self.memo_ids = []
        self.memo_start = 0
        self.memo = None
        self.landmark_ids = []
        self.landmark_prefix = []
        self.landmark_features = None
        self.collect_positions = None
        self.model.model.register_forward_hook(self._features)
        if target_adapter:
            from experiments.runtime.target_adapter import check_target_adapter
            self.adapter_info["probe"] = check_target_adapter(self, target_adapter)

    def draft_counters(self):
        # One engine on this Thor. get_metrics returns one vector in position order.
        counters = {}
        for metric in self.llm.get_metrics():
            if metric.name == "vllm:spec_decode_num_drafts":
                counters["blocks"] = metric.value
            elif metric.name == "vllm:spec_decode_num_draft_tokens":
                counters["drafted"] = metric.value
            elif metric.name == "vllm:spec_decode_num_verified_tokens":
                counters["verified"] = metric.value
            elif metric.name == "vllm:spec_decode_num_verified_tokens_per_pos":
                positions = counters.setdefault("verified_by_position", [0] * max(7, self.draft_depth, self.source_verify_width))
                positions[int(metric.labels["position"])] = metric.value
            elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
                counters["accepted_by_position"] = metric.values
        if self.request_source:
            counters.update(self.request_source.metrics)
        if self.draft_depth > 7:
            from experiments.runtime.kernels.draft_extension import suffix_counts
            counters["suffix_match_lengths"] = self.llm.collective_rpc(suffix_counts)[0]
        if self.draft_vocab_refresh:
            counters.update(shortlist_refreshes=self.vocab.refreshes, shortlist_rows=self.vocab.changed_rows,
                            shortlist_refresh_wall_s=self.vocab.refresh_wall_s,
                            shortlist_index_upload_wall_s=self.vocab.index_upload_s,
                            shortlist_row_dispatch_wall_s=self.vocab.row_dispatch_s)
        if self.depth_controller:
            counters.update(self.depth_controller.counters())
        return counters

    def _features(self, module, args, result):
        if self.keep:
            hidden, taps = result
            positions = args[0]
            if self.collect_positions is not None:
                wanted = self.collect_positions
                idx = (wanted - positions[0]).clamp(0, len(positions) - 1)
                valid = positions[idx] == wanted
                found = torch.stack([tap[idx] for tap in taps], dim=1)
                self.landmark_features.copy_(torch.where(valid[:, None, None], found, self.landmark_features))
                self.landmark_seen.logical_or_(valid)
            pos = positions[-self.keep:].clone()
            self.blocks.append((pos, torch.stack([x[-len(pos):] for x in taps], dim=1)))
            self.held += len(pos)
            while self.held - len(self.blocks[0][0]) >= self.keep:
                self.held -= len(self.blocks.popleft()[0])
            if not self.native_aux:
                return hidden

    def tail(self, ids, size, rows):
        if not self.blocks:
            return None
        start = max(0, size - rows)
        positions, tensors = zip(*self.blocks)
        positions = torch.cat(positions)
        first = max(int(positions[0]), start)
        parts = []
        if first > start:
            # A cache hit can omit positions. Reuse features only under an identical causal prefix.
            if (self.memo is None or self.memo_start > start or len(self.memo_ids) < first
                    or ids[:first] != self.memo_ids[:first]):
                return None
            parts.append(self.memo[start - self.memo_start:first - self.memo_start])
        wanted = (positions >= first) & (positions < size)
        if not torch.equal(positions[wanted], torch.arange(first, size, device=positions.device)):
            return None
        parts.append(torch.cat(tensors)[wanted])
        return torch.cat(parts)

    def stream(self, ids, count, end, ignore_eos, structured=None, timing=None):
        """Publish native, verified token deltas as the serial engine accepts them."""
        if self.vocab:
            self.vocab.prepare(ids)
        if self.consensus:
            self.consensus.prepare(ids)
        engine = self.llm.llm_engine
        request_id = uuid4().hex
        params = native_params(count, end, ignore_eos, structured)
        started = perf_counter() if timing is not None else None
        engine.add_request(request_id, {"prompt_token_ids": ids}, params)
        if timing is not None:
            timing["stream_add_s"] = perf_counter() - started
        finished = False
        self.cached_tokens = 0
        self.finish_reason = None
        try:
            while not finished:
                for result in engine.step():
                    if result.request_id != request_id:
                        raise RuntimeError("Unexpected request in Light's serial inference engine")
                    finished = result.finished
                    if finished:
                        self.finish_reason = result.outputs[0].finish_reason
                    if result.num_cached_tokens is not None:
                        self.cached_tokens = result.num_cached_tokens
                    block = result.outputs[0].token_ids
                    if block:
                        if timing is not None:
                            timing["stream_first_ids_s"] = perf_counter() - started
                            timing["stream_first_ids_count"] = len(block)
                            timing = None
                        yield list(block)
        finally:
            if not finished:
                engine.abort_request([request_id])

    def generate_one(self, prompt, params):
        return self.llm.generate(prompt, params, use_tqdm=False)[0]

    def score_tokens(self, prefix, proposal, *, cache_salt=None, stats=None):
        """Score only proposed causal rows while retaining the KV cache before them."""
        params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1,
                                prompt_logprob_start=len(prefix) - 1, skip_reading_prefix_cache=False,
                                detokenize=False)
        prompt = {"prompt_token_ids": prefix + proposal}
        if cache_salt is not None:
            prompt["cache_salt"] = cache_salt
        response = self.generate_one(prompt, params)
        if stats is not None:
            stats["cached_tokens"] = response.num_cached_tokens
        best, gaps = [], []
        for row, candidate in zip(response.prompt_logprobs[-len(proposal):], proposal, strict=True):
            leader = max(row, key=lambda token: (row[token].logprob, -token))
            best.append(leader)
            gaps.append(row[leader].logprob - row[candidate].logprob)
        return best, gaps

    @contextmanager
    def capture_score_rows(self, rows):
        self.keep = rows
        self.blocks.clear()
        self.held = 0
        self.model.set_aux_hidden_state_layers(self.layer_ids)
        try:
            yield
        finally:
            self.keep = self.held = 0
            self.blocks.clear()
            self.model.set_aux_hidden_state_layers(self.native_aux)

    def remember_tail(self, ids, features):
        if self.prefix_cache:
            self.memo_ids = ids
            self.memo_start = len(ids) - len(features)
            self.memo = features

    def run(self, ids, count=1, capture=True, ignore_eos=False, end=None, rows=128, landmarks=None):
        if self.vocab:
            self.vocab.prepare(ids)
        if self.consensus:
            self.consensus.prepare(ids)
        if self.native_aux and capture and count > 1:
            # Rejected speculative positions do not belong in the conversation adapter.
            seed, _ = self.run(ids, count, capture=False, ignore_eos=ignore_eos, end=end)
            _, features = self.run(ids + seed[:-1], rows=rows, landmarks=landmarks)
            return seed, features
        self.collect_positions = None
        if capture and landmarks:
            prefix = ids[:landmarks[-1] + 1]
            if self.landmark_ids != landmarks or self.landmark_prefix != prefix:
                self.landmark_ids = []
                self.landmark_prefix = []
                self.collect_positions = torch.tensor(landmarks, device="cuda", dtype=torch.long)
                self.landmark_features = torch.zeros(len(landmarks), len(self.layer_ids), 2304,
                                                     device="cuda", dtype=torch.bfloat16)
                self.landmark_seen = torch.zeros(len(landmarks), device="cuda", dtype=torch.bool)
        self.keep = rows + 2 if capture else 0
        self.model.set_aux_hidden_state_layers(self.layer_ids if capture else self.native_aux)
        try:
            # An unrelated request may have filled the KV cache without recording features.
            # Retry cold only if the requested feature interval really is missing.
            for force in (False, True):
                self.blocks.clear()
                self.held = 0
                params = SamplingParams(temperature=0, max_tokens=count, ignore_eos=ignore_eos,
                                        stop_token_ids=[end] if end is not None else None,
                                        skip_reading_prefix_cache=force or self.collect_positions is not None, detokenize=False)
                result = self.llm.generate({"prompt_token_ids": ids}, params, use_tqdm=False)[0]
                self.cached_tokens = result.num_cached_tokens or 0
                self.finish_reason = result.outputs[0].finish_reason
                seed = list(result.outputs[0].token_ids)
                if not capture:
                    return seed, None
                processed = ids + seed[:-1]
                features = self.tail(processed, len(processed), rows)
                if features is not None:
                    if self.collect_positions is not None:
                        if not self.landmark_seen.all().item():
                            raise RuntimeError("Target did not visit the requested long-context landmarks")
                        self.landmark_ids = landmarks
                        self.landmark_prefix = prefix
                    self.remember_tail(processed, features)
                    return seed, features
            raise RuntimeError("Target prefill did not capture the requested consecutive positions")
        finally:
            self.collect_positions = None
            self.keep = self.held = 0
            self.blocks.clear()
            self.model.set_aux_hidden_state_layers(self.native_aux)
