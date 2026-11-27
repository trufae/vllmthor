"""Restrict Inkling's speculative head to common and prompt-local tokens."""

from collections import Counter
from contextlib import contextmanager

import torch


class DraftVocabulary:
    def __init__(self, size, selection="stock"):
        self.size = size
        self.selection = selection
        # Inkling's BPE has separate frequency-ranked unspaced and spaced ranges.
        unspaced = size // 3
        self.common = [*range(unspaced), *range(149852, 149852 + size)]
        self.previous = ()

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
                from kernels.selection import select_target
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

    @torch.inference_mode()
    def prepare(self, prompt):
        # Reserve at least half the shortlist for general text even on large code inputs.
        frequent = (token for token, _ in Counter(prompt).most_common(self.size // 2))
        selected = dict.fromkeys([*range(199998, 200058), *frequent, *self.common])
        vocab = tuple(sorted(list(selected)[:self.size]))
        if vocab == self.previous:
            return
        self.ids.copy_(torch.tensor(vocab, dtype=torch.long))
        for full, local in zip(self.full, self.local):
            torch.index_select(full, 0, self.ids, out=local)
        self.previous = vocab
