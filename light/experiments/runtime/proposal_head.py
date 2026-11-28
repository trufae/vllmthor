"""Collect causal DSpark mistakes and rerank eight proposals with a frozen code head."""

from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import time

import torch


def correction_table(params):
    """Materialize the trained correction for every depth and pair of token buckets."""
    buckets = len(params["bias"])
    table = params["bias"].new_empty(7, buckets, buckets)
    for depth in range(7):
        context = params["context"] + params["depth"][depth]
        table[depth] = (params["token"] * context[:, None]).sum(-1) + params["bias"]
    return table


class ProposalHead:
    def __init__(self, vocabulary, weights=None, strength=1.0, revision=None, precompute=False):
        self.vocabulary = vocabulary
        self.collector = weights is None
        self.strength = strength
        self.recording = False
        self.rows = []
        if weights is None:
            self.trace_ids = torch.zeros(7, 10, dtype=torch.long, device="cuda")
            self.trace_scores = torch.zeros(7, 8, dtype=torch.float32, device="cuda")
        else:
            started = time.perf_counter()
            payload = Path(weights).read_bytes()
            state = json.loads(payload)
            if state["format"] != "inkling-code-reranker-v1":
                raise ValueError("Unknown code proposal weights")
            if revision is not None and state.get("revision", revision) != revision:
                raise ValueError("Code proposal weights belong to a different model revision")
            self.params = {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k,v in state["weights"].items()}
            self.buckets = len(self.params["bias"])
            if (self.buckets < 1 or self.params["context"].shape != self.params["token"].shape
                    or self.params["context"].shape[0] != self.buckets or self.params["depth"].shape != (7, self.params["token"].shape[1])):
                raise ValueError("Code proposal parameter shapes differ")
            self.weight_digest = sha256(payload).hexdigest()
            self.table = correction_table(self.params) if precompute else None
            self.probe = self.check_rows(state["probe"]) if state.get("probe") else None
            self.load_and_probe_s = round(time.perf_counter() - started, 4)

    def rerank(self, candidates, values, native, previous, depth):
        index = candidates % self.buckets
        previous_bucket = previous.long() % self.buckets
        if self.table is None:
            feature = self.params["context"][previous_bucket] + self.params["depth"][depth]
            correction = (self.params["token"][index] * feature[:, None]).sum(dim=-1) + self.params["bias"][index]
        else:
            row = depth * self.buckets + previous_bucket
            correction = self.table.view(-1, self.buckets)[row[:, None], index]
        scores = values.float() + self.strength * correction
        winner = candidates.gather(1, scores.argmax(dim=1, keepdim=True))[:, 0]
        native_score = torch.where(candidates == native[:, None], scores, -torch.inf).amax(dim=1)
        return torch.where(native_score == scores.amax(dim=1), native, winner), correction

    def check_rows(self, rows):
        inputs = {k: torch.tensor([r[k] for r in rows]) for k in rows[0]}
        expected = inputs["scores"].float() + self.strength * inputs["correction"]
        wanted = []
        for row, scores in zip(rows, expected.tolist(), strict=True):
            best = max(scores)
            ids = row["candidates"]
            wanted.append(row["stock"] if scores[ids.index(row["stock"])] == best else ids[scores.index(best)])
        device = self.params["bias"].device
        actual, delta = self.rerank(*(inputs[k].to(device) for k in ("candidates", "scores", "stock", "previous", "depth")))
        observed = delta.cpu()
        if not torch.allclose(observed, inputs["correction"], atol=1e-5, rtol=1e-5) or actual.tolist() != wanted:
            raise ValueError("Loaded proposal head disagrees with its tuning-row reference")
        return dict(rows=len(rows), changed=sum(a != r["stock"] for a, r in zip(wanted, rows, strict=True)),
                    maximum_correction_error=(observed - inputs["correction"]).abs().max().item())

    def sample(self, spec, num_reqs, head_hidden):
        model = spec.model
        hidden = head_hidden[spec.sample_indices[:7]]
        base = model.compute_base_logits(hidden).view(1, 7, -1)
        context = model.model.markov_head.context(hidden, spec.f_rnn[:1])
        state = hidden.new_zeros(1, model.config.markov_rank)
        prev = spec.input_buffers.input_ids[spec._anchor_idx[:1]]
        for depth in range(7):
            state, bias = model.markov_step(state, prev, context[depth])
            logits = model.markov_logits(base[:, depth], bias)
            logits = torch.where(logits.isnan(), -torch.inf, logits)
            stock = logits.argmax(dim=1, keepdim=True)
            values, local = logits.topk(8)
            # Include the native first-index winner even when topk truncates a tie.
            missing = (local != stock).all(dim=1)
            local[:, -1] = torch.where(missing, stock[:, 0], local[:, -1])
            values[:, -1] = torch.where(missing, logits.gather(1, stock)[:, 0], values[:, -1])
            candidates = self.vocabulary.ids[local]
            native = self.vocabulary.ids[stock[:, 0]]
            if self.collector:
                self.trace_ids[depth, :1].copy_(prev)
                self.trace_ids[depth, 1:2].copy_(native)
                self.trace_ids[depth, 2:].copy_(candidates[0])
                self.trace_scores[depth].copy_(values[0])
                prev = native
            else:
                prev, _ = self.rerank(candidates, values, native, prev, depth)
            spec.draft_tokens[:1, depth] = prev

    @contextmanager
    def initialize(self):
        from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
        original = Inkling2DSparkSpeculator.__init__
        def initialize(spec, *args, **kwargs):
            original(spec, *args, **kwargs)
            if spec.max_num_reqs != 1 or spec.num_speculative_steps != 7:
                raise ValueError("Code proposal heads expect a single native seven-proposal sequence")
            spec._sample_sequential = partial(self.sample, spec)
        Inkling2DSparkSpeculator.__init__ = initialize
        try:
            yield
        finally:
            Inkling2DSparkSpeculator.__init__ = original

    @contextmanager
    def record(self):
        self.rows, self.committed, self.pending = [], [], {}
        self.unaligned = 0
        self.readback_blocks = self.width_only_blocks = 0
        self.first_readback = self.first_mismatch = None
        self.recording = True
        try:
            yield
        finally:
            self.recording = False
            self.pending.clear()

    def attach_collector(self, llm):
        core = llm.llm_engine.engine_core.engine_core
        if core.async_scheduling or not core.check_for_draft_tokens:
            raise ValueError("Proposal collection requires synchronous scheduling")
        scheduler = core.scheduler
        states, = llm.collective_rpc(lambda worker: worker.model_runner.req_states)
        observe, offer = scheduler.update_from_output, scheduler.update_draft_token_ids

        def mismatch(stage, **detail):
            self.unaligned += 1
            if self.first_mismatch is None:
                self.first_mismatch = dict(stage=stage, **detail)

        def capture_offers(drafts):
            if self.recording:
                for request_id, chosen in zip(drafts.req_ids, drafts.draft_token_ids, strict=True):
                    request = scheduler.requests.get(request_id)
                    if not chosen or request is None or request.is_finished() or request.is_prefill_chunk:
                        continue
                    # vLLM can send only the width to the scheduler. The target verifier reads this GPU row.
                    slot = states.req_id_to_index[request_id]
                    gpu_row = states.draft_tokens[slot, :len(chosen)]
                    torch.cuda.synchronize(gpu_row.device)
                    actual = gpu_row.tolist()
                    records = self.trace_ids[:len(chosen)].tolist()
                    winners = [r[1] for r in records]
                    self.readback_blocks += 1
                    self.width_only_blocks += all(token == -1 for token in chosen)
                    if self.first_readback is None:
                        self.first_readback = dict(scheduled=list(chosen), worker=actual, ranking_winners=winners)
                    if actual != winners or any(t not in (-1, a) for t, a in zip(chosen, actual, strict=True)):
                        mismatch("offer", scheduled=list(chosen), worker=actual, ranking_winners=winners)
                        continue
                    self.pending[request_id] = (records, self.trace_scores[:len(chosen)].tolist())
            return offer(drafts)

        def capture_verification(schedule, model_output):
            result = observe(schedule, model_output)
            if self.recording:
                for batch in result.values():
                    for out in batch.outputs:
                        emitted = list(out.new_token_ids)
                        proposed = schedule.scheduled_spec_decode_tokens.get(out.request_id, ())
                        pending = self.pending.pop(out.request_id, None)
                        start = len(self.committed)
                        if proposed and pending and self.committed:
                            records, scores = pending
                            if len(proposed) > len(records):
                                mismatch("width", scheduled=len(proposed), recorded=len(records))
                            for i, gold in enumerate(emitted[:min(len(proposed), len(records))]):
                                prev, guess, *ids = records[i]
                                predecessor = emitted[i - 1] if i else self.committed[-1]
                                if prev != predecessor or proposed[i] not in (-1, guess):
                                    mismatch("verification", depth=i, predecessor=predecessor,
                                             recorded_previous=prev, scheduled=proposed[i], winner=guess)
                                    break
                                self.rows.append(dict(position=start+i, depth=i, previous=prev, stock=guess,
                                                      candidates=ids, scores=scores[i], gold=gold))
                                if gold != guess:
                                    break
                        elif proposed and emitted:
                            mismatch("unpaired", scheduled=len(proposed), emitted=len(emitted),
                                     had_offer=pending is not None, committed=start)
                        self.committed.extend(emitted)
            return result

        scheduler.update_from_output = capture_verification
        scheduler.update_draft_token_ids = capture_offers


def loaded_proposal_head(worker):
    sample = worker.model_runner.speculator._sample_sequential
    if not isinstance(sample, partial) or getattr(sample.func, "__func__", None) is not ProposalHead.sample:
        raise RuntimeError("DSpark is not using the requested proposal head")
    head = sample.func.__self__
    if head.collector:
        return dict(collector=True)
    return dict(collector=False, sha256=head.weight_digest, buckets=head.buckets,
                rank=head.params["token"].shape[1], strength=head.strength, probe=head.probe,
                load_and_probe_s=head.load_and_probe_s, table_bytes=0 if head.table is None else head.table.nbytes)
