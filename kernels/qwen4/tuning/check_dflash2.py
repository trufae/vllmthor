#!/usr/bin/env python3
"""Test target screen decisions and compare QSA scores on CPU in the Thor image."""

import os
from pathlib import Path
import runpy
import sys
import sysconfig
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"

import numpy as np
import torch
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock

from bench_dflash2 import strided_indexer
from thor_dflash2 import SCREEN, transform


def check_screen(folder):
    """Run the patched request hook with synthetic sampler state, including reused slots."""
    src = Path(sysconfig.get_path("purelib")) / SCREEN
    test = folder / "screened_head.py"
    test.write_text(transform(src.read_bytes(), SCREEN))
    module = runpy.run_path(str(test))

    class Sampler:
        def get_logprobs_dims(self, idx):
            return self.logprobs

    class LogitBiasState:
        def add_request(self, i, p):
            return bool(p.min_tokens or p.allowed_token_ids or p.logit_bias)

    with patch.dict(sys.modules, {
        "vllm.v1.worker.gpu.model_runner": SimpleNamespace(GPUModelRunner=SimpleNamespace(sample=None)),
        "vllm.v1.worker.gpu.sample.sampler": SimpleNamespace(Sampler=Sampler),
    }):
        module["_install_hooks"]()
    sampler = Sampler()
    inactive = SimpleNamespace(add_request=lambda *args: False)
    bias = LogitBiasState()
    sampler.needs_logits_processing = np.zeros(2, dtype=bool)
    sampler.may_mask_logits = np.zeros(2, dtype=bool)
    sampler.logits_processors = [bias]
    sampler.thinking_budget_state = sampler.logprob_token_ids_state = inactive
    sampler.trace_replay_state = sampler.logprobs = None
    sampler.sampling_states = SimpleNamespace(
        temperature=SimpleNamespace(np=np.array([1., 0.])),
        top_k=SimpleNamespace(np=np.array([20, 1])),
        min_p=SimpleNamespace(np=np.zeros(2)),
        vocab_size=248320, add_request=inactive.add_request, masks_logits=lambda i: False,
    )

    def add(i, **kwargs):
        params = dict(min_tokens=8, all_stop_token_ids={1, 2}, logit_bias=None,
                      allowed_token_ids=None, structured_outputs=None)
        sampler.add_request(i, SimpleNamespace(**(params | kwargs)))

    def required(*idx):
        head = SimpleNamespace(max_num_tokens=32, max_top_k=32, min_top_k=1)
        return module["ScreenedLMHead"].screen_decision(head, sampler, np.array(idx), len(idx))[0]

    add(0)
    add(1)
    assert sampler.needs_logits_processing.all() and sampler.may_mask_logits.all()
    assert required(0) == 22 and required(1) == 3 and required(0, 1) == 22
    add(1, all_stop_token_ids={1, 2, 3})
    assert required(1) == 4 and required(0, 1) is None
    add(1)
    for opts in (dict(allowed_token_ids=[8]), dict(logit_bias={1: -5}), dict(structured_outputs={})):
        add(0, **opts)
        assert required(0, 1) is None
    add(0, min_tokens=0)
    assert required(0) == 20
    sampler.logprobs = 1
    assert required(0) is None
    sampler.logprobs = None
    sampler.sampling_states.min_p.np[0] = 0.1
    assert required(0) is None
    sampler.sampling_states.min_p.np[0] = 0
    penalty = SimpleNamespace(add_request=lambda *args: True)
    for processors in ([bias, penalty], [penalty, bias]):
        sampler.logits_processors = processors
        add(0)
        assert required(0, 1) is None
    print("Target screen eligibility and fallback checks passed", flush=True)


def scores(module, q, k, table, visible, width):
    # The CUDA top-k operator is unchanged. Check every score that it consumes.
    def collect(logits, lengths, *args, **kwargs):
        nonlocal values
        values = logits[torch.arange(logits.shape[1]) < lengths[:, None]].clone()

    values = None
    ids = torch.empty((len(q), 512), dtype=torch.int32)
    with patch.object(module, "_topk", collect):
        module.qsa_select_paged_decode(q, k, table, visible, 2048, 4, width, ids)
    assert values is not None and values.isfinite().all()
    return values


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        check_screen(Path(tmp))
        candidate = strided_indexer(stock, Path(tmp))
        for lengths, width, budget in (
            ([2052], 8, 2),
            ([512, 2048, 2052, 8192], 8, 12),
            ([32768], 5, 64),
            ([262144], 8, 512),
            ([512, 8192, 32768, 524288], 8, 256),
        ):
            pages = (max(lengths) + 1215) // 1216
            count = len(lengths) * pages
            q = torch.randn((len(lengths) * width, 4, 128), dtype=torch.bfloat16)
            k = torch.randn((count, 304, 1, 128), dtype=q.dtype)
            table = torch.randperm(count, dtype=torch.int32).view(len(lengths), pages)
            groups = [(n - width + t + 1) // 4 for n in lengths for t in range(width)]
            visible = torch.tensor(groups, dtype=torch.int32)
            candidate.budget = budget
            expected = scores(stock, q, k, table, visible, width)
            actual = scores(candidate, q, k, table, visible, width)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            print(f"{lengths} width={width} budget={budget} matched {len(expected):,} scores", flush=True)


if __name__ == "__main__":
    main()
