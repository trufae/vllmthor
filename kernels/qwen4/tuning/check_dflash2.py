#!/usr/bin/env python3
"""Compare every visible QSA score with the CPU Triton interpreter in the Thor image."""

import os
from pathlib import Path
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"

import torch
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock

from bench_dflash2 import strided_indexer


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
