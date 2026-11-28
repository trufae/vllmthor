#!/usr/bin/env python3
"""GPU numerical, graph-replay and timing checks for the live shortlist path."""

import _light_path

import json
import statistics

import torch

from kernels.shortlist import choose


def sample_ms(operation, repeats=12):
    for _ in range(3):
        operation()
    intervals = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        intervals.append(start.elapsed_time(end))
    return statistics.median(intervals)


@torch.inference_mode()
def main():
    torch.manual_seed(71)
    cases = 0
    for size in (1, 19, 1001, 12288):
        fold = torch.randn(size, 256, dtype=torch.bfloat16, device="cuda")
        x = torch.randn(1, 256, dtype=fold.dtype, device="cuda")
        base = torch.randn(size, dtype=fold.dtype, device="cuda")
        bias = torch.randn_like(base)
        counts = torch.rand(size, device="cuda")
        vocab = torch.randperm(size, device="cuda")
        choose(fold, x, base, bias, counts, vocab, 0.7)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = choose(fold, x, base, bias, counts, vocab, 0.7)
        for trial in range(4):
            x.normal_()
            if trial == 3:
                # Ties across tiles must choose the first shortlist index.
                x.zero_()
                base.zero_()
                bias.zero_()
                counts.zero_()
            before = counts.clone()
            scores = (fold.float() * x.float()).sum(dim=1) + base.float() + bias.float() - 0.7 * before
            row = int(scores.argmax())
            graph.replay()
            assert result.item() == vocab[row].item()
            before[row] = (before[row] + 1).clamp(max=8)
            torch.testing.assert_close(counts, before, atol=0, rtol=0)
            cases += 1
    timing = {}
    for label, n, k, m in [("full_bf16_head", 201024, 2304, 7), ("local_bf16_head", 12288, 2304, 7),
                            ("full_gate_up", 18432, 2304, 8), ("local_gate_up", 4096, 2304, 8)]:
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        act = torch.randn(m, k, device="cuda", dtype=w.dtype)
        timing[label] = {"weight_bytes": w.nbytes, "median_ms": sample_ms(lambda: torch.nn.functional.linear(act, w))}
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          cuda=torch.version.cuda, passed=cases, projections=timing), indent=2))


if __name__ == "__main__":
    main()
