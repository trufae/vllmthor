"""Serve checked requests concurrently and reserve serial inference for fitted decoding."""

import asyncio
from contextlib import aclosing, closing
from copy import copy
import time

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import Field

from vllm.renderers.inkling import _HfBackedTmlTokenizer, render_inkling2_messages

import chat
from draft import Draft
from generation import GenerationOptions, with_defaults
from locality import ConversationCache, fingerprint, landmark_positions
from repair import check_completion, repair


class Request(GenerationOptions):
    prompt: str | list[int]
    ignore_eos: bool = False
    retain_landmarks: bool = True
    chat: bool = True
    trace_candidates: bool = False
    conversation: str | None = Field(default=None, min_length=1, max_length=128)


class Generator:
    def __init__(self, target, limit, batch_wait_ms=0):
        self.target = target
        self.limit = limit
        self.cache = ConversationCache()
        self.lock = asyncio.Lock()
        self.renderer = _HfBackedTmlTokenizer(target.tokenizer, split_special_tokens=True)
        self.batch = None
        if target.batch_sessions:
            from experiments.runtime.batch import BatchScheduler
            self.batch = BatchScheduler(target.llm.llm_engine, batch_wait_ms)
            self.draft = None
            return
        if target.teacher == "target":
            self.draft = None
            return
        self.draft = Draft(target, limit)
        ids = self.encode(Request(prompt="What is a prime number?"))
        anchor, taps = target.run(ids)
        self.draft.warmup(ids, taps, anchor[0])

    def session(self, req):
        if self.batch is None:
            return self
        if req.unchecked or req.conversation or req.repair_passes or req.sampler not in ("native", "auto"):
            raise ValueError("Batched inference supports verified native or source-copy requests without fitted adapters")
        from experiments.runtime.batch import RequestTarget
        session = copy(self)
        session.target = RequestTarget(self.target, self.batch)
        return session

    async def events(self, iterator):
        if self.batch is not None:
            from experiments.runtime.batch import request_events
            async with aclosing(request_events(self, iterator)) as stream:
                async for item in stream:
                    yield item
        else:
            async with self.lock:
                with closing(iterator):
                    for item in iterator:
                        yield item

    def encode(self, req):
        if isinstance(req.prompt, list):
            ids = req.prompt
        elif req.chat:
            ids = render_inkling2_messages(
                [{"role": "user", "content": req.prompt}], self.renderer,
            )
        else:
            ids = self.target.tokenizer.encode(req.prompt, add_special_tokens=False)
        if not ids or any(i < 0 or i >= 200058 for i in ids):
            raise ValueError("Expected a nonempty prompt with valid Inkling token IDs")
        return list(ids)

    def generate(self, req, end=None):
        return next(self.generate_events(req, end))

    def raw_events(self, req):
        if req.trace_candidates:
            head = getattr(self.target, "proposal_head", None)
            if not head or not head.collector or req.sampler != "native" or req.unchecked or req.conversation or req.repair_passes:
                raise ValueError("Candidate traces need the serial collect head and checked native generation")
            with head.record():
                result = self.generate(req)
                if result["token_ids"] != head.committed:
                    raise RuntimeError("Candidate trace and returned sequence disagree")
                yield dict(result, proposal_trace=head.rows, trace_unaligned=head.unaligned, prompt_ids=self.encode(req))
        else:
            yield from self.generate_events(req)

    @torch.inference_mode()
    def generate_events(self, req, end=None, stream=False):
        """Yield irrevocable token blocks when requested, then the final result."""
        start = time.perf_counter()
        prompt = self.encode(req)
        if len(prompt) + req.max_tokens > self.limit:
            raise ValueError(f"Prompt and output exceed the {self.limit}-token context")
        if self.draft is None and req.unchecked:
            raise ValueError("Target-only decoding requires unchecked=0")
        adaptive = req.sampler == "adaptive" and req.check_tokens in (None, 0)
        source_copy = req.sampler == "auto" and len(prompt) >= 96 and (req.check_tokens is None or req.unchecked == 0)
        in_request = req.sampler == "in_request"
        fitted = req.sampler == "fitted"
        if fitted and (req.repair_passes or req.conversation or not getattr(self.target, "fitted_span", None)):
            raise ValueError("The fitted sampler requires an independent checked request on --fitted-span")
        if in_request and (req.repair_passes or req.conversation or self.target.request_source is None):
            raise ValueError("In-request verification requires --source-verify-width and an independent checked request")
        if (adaptive or source_copy or in_request or fitted) and not req.repair_passes and req.conversation is None:
            from adaptive import blocks, copy_blocks
            stats, output = {}, []
            if fitted:
                from adaptive import checked_fitted_blocks
                events = checked_fitted_blocks(self, prompt, req.max_tokens, end, req.ignore_eos, stats)
            elif in_request:
                from experiments.runtime.request_source import verified_stream
                events = verified_stream(self.target, prompt, req.max_tokens, end, req.ignore_eos, stats)
            elif req.check_tokens == 0 and req.unchecked:
                events = blocks(self, prompt, req.max_tokens, end, req.ignore_eos, stats, req.copy_max_tokens, req.copy_policy)
            else:
                events = copy_blocks(self.target, prompt, req.max_tokens, end, req.ignore_eos, stats,
                                     anchor=32 if source_copy else 16, max_span=req.copy_max_tokens, policy=req.copy_policy)
            for block in events:
                output.extend(block)
                if stream:
                    yield block
            stop = not req.ignore_eos and output[-1] in (end, self.target.tokenizer.eos_token_id)
            drafted = stats.get("unchecked", 0) + stats.get("near_ties", 0)
            yield dict(text=self.target.tokenizer.decode(output, skip_special_tokens=False), token_ids=output,
                       prompt_tokens=len(prompt), completion_tokens=len(output), finish_reason="stop" if stop else "length",
                       cached_prompt_tokens=stats.get("cached", self.target.cached_tokens),
                       target_tokens=len(output) - drafted, draft_tokens=drafted, target_passes=stats["target_passes"],
                       target_s=stats["target_s"], prepare_s=stats.get("prepare_s", 0.0), draft_s=stats.get("draft_s", 0.0),
                       check_s=stats["check_s"], checked_prefix=None, proposed_tokens=stats.get("proposed", stats.get("copy_proposed", 0)),
                       repair_s=0.0, repair_changes=[], landmark_positions=[], history_rows=0, adapter_cache_hits=0,
                       elapsed_s=time.perf_counter() - start, adaptive=stats)
            return
        # A full check returns the teacher's greedy sequence. Generate it directly
        # when a caller does not need draft fitting or repair diagnostics.
        unchecked = req.unchecked
        if req.check_tokens is None and req.conversation is None and req.repair_passes == 0:
            unchecked = 0
        pins = landmark_positions(prompt) if req.retain_landmarks and unchecked else []
        output = []
        passes = exact = drafted = 0
        target_time = setup_time = draft_time = 0.0
        stops = {self.target.tokenizer.eos_token_id, end}
        history_rows = cache_hits = cached_prompt = 0
        stopped = False
        live_blocks = stream and req.check_tokens == 0 and req.repair_passes == 0
        while len(output) < req.max_tokens and not stopped:
            prefix = prompt + output
            room = req.max_tokens - len(output)
            count = min(req.seed_tokens if not output else 1, room) if unchecked else room
            tick = time.perf_counter()
            if stream and not unchecked:
                seed = []
                for block in self.target.stream(prefix, count, end, req.ignore_eos):
                    seed.extend(block)
                    yield block
            else:
                seed, taps = self.target.run(prefix, count, capture=unchecked > 0 and count < room,
                                             ignore_eos=req.ignore_eos, end=end, landmarks=pins)
            if not passes:
                cached_prompt = self.target.cached_tokens
            passes += 1
            exact += len(seed)
            output.extend(seed)
            target_time += time.perf_counter() - tick
            if live_blocks and unchecked:
                yield seed
            stopped = not req.ignore_eos and any(t in stops for t in seed)
            budget = min(unchecked, req.max_tokens - len(output))
            if stopped or not budget:
                continue
            tick = time.perf_counter()
            context_ids = prefix + seed[:-1]
            prior = self.cache.get(req.conversation)
            history_rows = len(prior.ids) if prior else 0
            signature = fingerprint(context_ids + pins, seed[-1]) if req.conversation else None
            reuse = prior is not None and prior.fingerprint == signature
            landmarks = (torch.tensor(pins, device="cuda"), self.target.landmark_features) if pins else None
            self.draft.prepare(context_ids, taps, seed[-1], prior, reuse, landmarks)
            if reuse:
                cache_hits += 1
            else:
                self.cache.update(req.conversation, context_ids, taps, self.draft, signature)
            torch.cuda.synchronize()
            setup_time += time.perf_counter() - tick
            tick = time.perf_counter()
            while budget and not stopped:
                block = self.draft.step()[:budget]
                if not req.ignore_eos and any(t in stops for t in block):
                    block = block[:next(i + 1 for i, t in enumerate(block) if t in stops)]
                    stopped = True
                output.extend(block)
                drafted += len(block)
                budget -= len(block)
                if live_blocks:
                    yield block
            draft_time += time.perf_counter() - tick
        repair_time = 0.0
        replacements = []
        proposed = len(output)
        if drafted and req.repair_passes:
            tick = time.perf_counter()
            output, replacements = repair(self.target, self.draft, prompt, output, req.repair_passes, req.repair_gap,
                                          set() if req.ignore_eos else stops)
            stopped = not req.ignore_eos and output[-1] in stops
            repair_time = time.perf_counter() - tick
        check_time = 0.0
        checked_prefix = None
        if drafted and (req.check_tokens is None or len(output) <= req.check_tokens):
            tick = time.perf_counter()
            output, checked_prefix = check_completion(self.target, prompt, output, req.max_tokens, end, req.ignore_eos)
            stopped = not req.ignore_eos and output[-1] in stops
            check_time = time.perf_counter() - tick
        text = self.target.tokenizer.decode(output, skip_special_tokens=False)
        result = dict(text=text, token_ids=output, landmark_positions=pins, history_rows=history_rows, adapter_cache_hits=cache_hits,
                    prompt_tokens=len(prompt), completion_tokens=len(output),
                    finish_reason="stop" if stopped else "length", target_tokens=exact, draft_tokens=drafted,
                    cached_prompt_tokens=cached_prompt, checked_prefix=checked_prefix, check_s=check_time, proposed_tokens=proposed, repair_changes=replacements, repair_s=repair_time,
                    target_passes=passes, target_s=target_time, prepare_s=setup_time, draft_s=draft_time,
                    elapsed_s=time.perf_counter() - start)
        controller = getattr(self.target, "depth_controller", None)
        if controller and req.sampler == "native" and not unchecked and passes == 1:
            path = controller.request_path()
            if path:
                result["depth_request_path"] = path
        yield result


def create_app(engine, defaults, parallel_tool_calls):
    app = FastAPI()
    raw_type = with_defaults(Request, defaults)
    chat_defaults = {"sampler": "auto", **defaults, "parallel_tool_calls": parallel_tool_calls}
    chat_type = with_defaults(chat.ChatRequest, chat_defaults)
    chat.install(app, engine, raw_type, chat_type)

    @app.get("/health")
    async def health():
        target = engine.target
        status = {"model": "inkling-light", "revision": target.snapshot.name, "context": engine.limit,
                  "teacher": target.teacher, "draft_sampling": target.draft_sampling,
                  "draft_vocab": target.draft_vocab, "draft_selection": target.draft_selection,
                  "draft_depth": target.draft_depth,
                  "decode_alignment": target.decode_alignment, "draft_consensus": target.consensus is not None,
                  "parallel_tool_calls": parallel_tool_calls,
                  "generation_defaults": {
                      route: {key: schema.model_fields[key].default for key in GenerationOptions.model_fields}
                      for route, schema in (("chat", chat_type), ("generate", raw_type))}}
        if getattr(target, "draft_code_rows", 0):
            status["draft_code_rows"] = target.draft_code_rows
        if getattr(target, "draft_vocab_refresh", 0):
            status["draft_vocab_refresh"] = target.draft_vocab_refresh
            status["refresh_kernel"] = target.vocab.refresh_kernel
            status["refresh_upload"] = target.vocab.refresh_upload
        if engine.batch is not None:
            status["batch_shortlist"] = target.batch_shortlist
            status["batch"] = dict(capacity=target.batch_sessions, wait_ms=engine.batch.wait_s * 1000,
                                   peak_admitted=engine.batch.peak_admitted, aborted=engine.batch.aborted,
                                   outputs_per_step=dict(engine.batch.step_widths),
                                   first_output=list(engine.batch.first_output),
                                   first_output_count=engine.batch.first_output_count,
                                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                                   error=str(engine.batch.error) if engine.batch.error else None)
        if target.proposal_head:
            status.update(proposal_head=target.proposal_head_name, proposal_strength=target.proposal_head.strength,
                          proposal_head_readback=target.proposal_readback)
        if getattr(target, "draft_noise", None):
            status["draft_noise"] = target.draft_noise
        if getattr(target, "adapter_info", None):
            status["target_adapter"] = target.adapter_info
        if hasattr(target, "adapter_fit"):
            status["target_adapter_fit"] = target.adapter_fit
        if getattr(target, "fitted_span", None):
            status["fitted_span"] = target.fitted_span
            status["fitted_reuse_features"] = target.fitted_reuse_features
        if getattr(target, "source_verify_width", 0):
            status["source_verify_width"] = target.source_verify_width
            if target.request_source.tool_spans:
                status["source_tool_spans"] = True
                status["source_tool_min_width"] = target.request_source.tool_min_width
                if target.request_source.tool_reads:
                    status["source_tool_reads"] = True
                if target.request_source.tool_files:
                    status["source_tool_files"] = True
        if getattr(target, "attention_kv", "bf16") != "bf16":
            status.update(attention_kv=target.attention_kv, attention_cache_inventory=target.attention_cache_inventory)
        if getattr(target, "expert_tile_pair", "stock/stock") != "stock/stock":
            status["expert_tiles"] = target.expert_tile_pair
        if getattr(target, "mxfp8_expert_tiles", "stock/stock") != "stock/stock":
            status["mxfp8_expert_tiles"] = target.mxfp8_expert_tiles
        if getattr(target, "source_gate_tile", "stock") != "stock":
            status["source_gate_tile"] = target.source_gate_tile
        if getattr(target, "checkpoint", "Inkling-2-Mini") != "Inkling-2-Mini":
            status.update(checkpoint=target.checkpoint, loop_passes=target.loop_passes)
            if hasattr(target, "layer_visits"):
                status["layer_visits"] = target.layer_visits
        if getattr(target, "adaptive_depth_window", 0):
            status["adaptive_depth_window"] = target.adaptive_depth_window
            if target.depth_controller.cost_ratio is not None:
                status["adaptive_depth_cost_ratio"] = target.depth_controller.cost_ratio
        if getattr(target, "trace_chat_ids", False):
            status["trace_chat_ids"] = True
        if getattr(target, "trace_vocab_coverage", False):
            status["trace_vocab_coverage"] = True
        if getattr(target, "trace_prompt_digests", ()):
            status["trace_prompt_ids"] = target.trace_prompt_digests[0]
            if len(target.trace_prompt_digests) > 1:
                status["trace_extra_prompt_ids"] = target.trace_prompt_digests[1:]
        if getattr(target, "cache_probe", False):
            status["cache_probe"] = True
        if target.draft_metrics:
            from experiments.runtime.draft_depth import target_profile
            status["draft_counters"] = target.draft_counters()
            status["target_graph_ms"] = target.llm.collective_rpc(target_profile)[0]
        if target.draft_selection == "audit":
            compared, mismatched = target.vocab.audit_counts.tolist()
            status["draft_audit"] = {"compared": compared, "mismatched": mismatched}
        return status

    @app.delete("/conversations/{key}")
    async def forget(key: str):
        async with engine.lock:
            return {"removed": engine.cache.discard(key)}

    @app.post("/generate")
    async def generate(request: raw_type):
        try:
            session = engine.session(request)
            async with aclosing(session.events(session.raw_events(request))) as events:
                return await anext(events)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    return app


@torch.inference_mode()
def serve(target, limit, defaults, parallel_tool_calls, batch_wait_ms=0):
    app = create_app(Generator(target, limit, batch_wait_ms), defaults, parallel_tool_calls)
    uvicorn.run(app, host="0.0.0.0", port=8001, access_log=False)
