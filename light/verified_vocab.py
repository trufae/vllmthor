"""Restrict Inkling's speculative head to common and prompt-local tokens."""

from collections import Counter, deque
from contextlib import contextmanager
import json
from pathlib import Path
import time

import torch


class DraftVocabulary:
    def __init__(self, size, selection="stock"):
        self.size = size
        self.selection = selection
        # Inkling's BPE has separate frequency-ranked unspaced and spaced ranges.
        unspaced = size // 3
        self.common = [*range(unspaced), *range(149852, 149852 + size)]
        self.previous = ()

    def add_code_rows(self, count, revision):
        path = Path(__file__).resolve().parent / "experiments/results/code-vocab-prior.json"
        prior = json.loads(path.read_text())
        if revision != prior["revision"] or not 1 <= count <= len(prior["ids"]):
            raise ValueError("Code shortlist rows require the matching tokenizer revision and a fitted row count")
        self.common = prior["ids"][:count] + self.common

    @contextmanager
    def initialize(self):
        # Install on the one draft instance before vLLM captures its CUDA graphs.
        from vllm.models.inkling2.nvidia.dspark import Inkling2DSparkModel, gemv_q8
        attach = Inkling2DSparkModel.attach_target

        def attach_local(model, target):
            attach(model, target)
            head = model.model.markov_head
            if model.lm_head_q8 is None or head.fold_q8 is None:
                raise ValueError("The verified vocabulary requires INKLING2_DRAFT_QUANT=int8")
            self.full = (*model.lm_head_q8, *head.fold_q8, head.fold_bias, head.fold_weight)
            self.ids = torch.empty(self.size, dtype=torch.long, device=self.full[0].device)
            self.local = [t.new_empty((self.size, *t.shape[1:])) for t in self.full]
            weight, scale, fold, fold_scale, head.fold_bias, head.fold_weight = self.local
            head.fold_q8 = (fold, fold_scale)
            model.compute_base_logits = lambda hidden: gemv_q8(hidden, weight, scale)
            argmax = model.markov_argmax

            def stock(base, bias):
                return self.ids[argmax(base, bias).long()]

            model.markov_argmax = stock
            if self.selection != "stock":
                from experiments.runtime.kernels.selection import select_target
                cap = model.config.final_logit_softcapping
                self.audit_counts = self.ids.new_zeros(2) if self.selection == "audit" else None

                def select(base, bias):
                    candidate = select_target(base, bias, self.ids, cap)
                    if self.audit_counts is None:
                        return candidate
                    reference = stock(base, bias)
                    self.audit_counts[0].add_(reference.numel())
                    self.audit_counts[1].add_((reference != candidate).sum())
                    return reference

                model.markov_argmax = select
            self.prepare([])

        Inkling2DSparkModel.attach_target = attach_local
        try:
            yield
        finally:
            Inkling2DSparkModel.attach_target = attach

    def base_tokens(self, prompt):
        # Reserve at least half the shortlist for general text even on large code inputs.
        frequent = (token for token, _ in Counter(prompt).most_common(self.size // 2))
        selected = dict.fromkeys([*range(199998, 200058), *frequent, *self.common])
        return list(selected)[:self.size]

    @torch.inference_mode()
    def prepare(self, prompt):
        self.pack(tuple(sorted(self.base_tokens(prompt))))

    def pack(self, vocab):
        if vocab == self.previous:
            return
        self.ids.copy_(torch.tensor(vocab, dtype=torch.long))
        for full, local in zip(self.full, self.local):
            torch.index_select(full, 0, self.ids, out=local)
        self.previous = vocab


class RollingDraftVocabulary(DraftVocabulary):
    """Refresh only displaced rows at verified output boundaries of the serial engine."""

    def __init__(self, size, selection, interval, refresh_kernel="torch", refresh_upload="sync"):
        super().__init__(size, selection)
        self.interval = interval
        self.refresh_kernel = refresh_kernel
        self.refresh_upload = refresh_upload
        self.row_copy = None
        self.recent = deque(maxlen=256)
        self.emitted = 0
        self.replacements = {}
        self.refreshes = self.changed_rows = 0
        self.refresh_wall_s = 0.0
        self.index_upload_s = self.row_dispatch_s = 0.0

    @torch.inference_mode()
    def prepare(self, prompt):
        priority = self.base_tokens(prompt)
        base = tuple(sorted(priority))
        if base != self.previous:
            self.pack(base)
            self.replacements.clear()
            self.slot = {token: i for i, token in enumerate(base)}
        else:
            self.replace({})
        self.priority = priority
        self.recent.clear()
        self.emitted = 0

    def replace(self, desired, *, measure=False):
        slots = sorted(i for i in self.replacements.keys() | desired.keys()
                       if self.replacements.get(i) != desired.get(i))
        if slots:
            if measure:
                started = time.perf_counter()
            values = [desired.get(i, self.previous[i]) for i in slots]
            if self.refresh_upload == "pinned":
                # PyTorch keeps the pinned allocation alive until the stream completes the upload.
                host = torch.tensor([slots, values], dtype=torch.long, device="cpu", pin_memory=True)
                positions, tokens = host.to(self.ids.device, non_blocking=True).unbind()
            else:
                positions = torch.tensor(slots, device=self.ids.device)
                tokens = torch.tensor(values, device=self.ids.device)
            if measure:
                uploaded = time.perf_counter()
                self.index_upload_s += uploaded - started
            if self.refresh_kernel in ("fused128", "fused256"):
                if self.row_copy is None:
                    from experiments.runtime.kernels.vocab_rows import ShortlistRowCopy
                    self.row_copy = ShortlistRowCopy(self.full, self.local, 128 if self.refresh_kernel == "fused128" else 256)
                self.row_copy(positions, tokens, self.ids)
            else:
                for full, local in zip(self.full, self.local, strict=True):
                    local.index_copy_(0, positions, full.index_select(0, tokens))
                self.ids.index_copy_(0, positions, tokens)
            if measure:
                self.row_dispatch_s += time.perf_counter() - uploaded
        self.replacements = desired
        return len(slots)

    @torch.inference_mode()
    def observe(self, tokens):
        self.recent.extend(tokens)
        start = self.emitted
        self.emitted += len(tokens)
        if start // self.interval == self.emitted // self.interval:
            return
        tick = time.perf_counter()
        recent = dict.fromkeys(reversed(self.recent))
        missing = [token for token in recent if token not in self.slot]
        expendable = (self.slot[token] for token in reversed(self.priority) if token not in recent
                      and not 199998 <= token < 200058)
        desired = {pos: token for token, pos in zip(missing, expendable)}
        self.changed_rows += self.replace(desired, measure=True)
        self.refreshes += 1
        self.refresh_wall_s += time.perf_counter() - tick

    def watch(self, llm):
        processor = llm.llm_engine.output_processor
        process = processor.process_outputs

        def observe_verified(outputs, *args, **kwargs):
            result = process(outputs, *args, **kwargs)
            for output in outputs:
                if output.finish_reason is None and output.new_token_ids:
                    self.observe(output.new_token_ids)
            return result

        processor.process_outputs = observe_verified
