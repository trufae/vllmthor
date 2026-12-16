"""Measure compact and 256-wide router projections with the pinned vLLM CUDA op."""

import json
from statistics import median

import torch
from torch.nn import functional as F
import vllm._custom_ops as ops


def bench(fn):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(40):
            fn()
    samples = []
    for _ in range(12):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / 40)
    return round(median(samples[2:]), 3)


def trial(m, e, k):
    x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(e, 2048, device="cuda", dtype=x.dtype) / 32
    full = F.pad(weight, (0, 0, 0, 256 - e))
    bias = weight.new_zeros(256)
    bias[e:] = -torch.inf
    idx = x.new_empty((m, k), dtype=torch.int32)
    pos = torch.empty_like(idx)
    probs = torch.empty_like(idx, dtype=torch.float32)
    padding = torch.arange(m, device="cuda") == (m - 1)

    def route(logits):
        ops.topk_softmax(probs, idx, pos, logits, True, is_padding=padding)

    def compact():
        route(F.linear(x, weight))

    def padded():
        route(F.pad(F.linear(x, weight), (0, 256 - e), value=-torch.inf))

    def aligned():
        route(F.linear(x, full, bias))

    compact()
    reference = probs.clone()
    original = idx.clone()
    output = dict(rows=m, width=e, k=k)
    for fn in (compact, padded, aligned):
        fn()
        assert (idx[-1] == -1).all()
        assert (idx[:-1] >= 0).all() and (idx[:-1] < e).all()
        output[fn.__name__ + "_changed"] = int((idx[:-1] != original[:-1]).sum())
        output[fn.__name__ + "_error"] = float(
            (probs[:-1] - reference[:-1]).abs().max()
        )
        output[fn.__name__ + "_us"] = bench(fn)
    return output


if __name__ == "__main__":
    torch.manual_seed(717)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for m in (8, 32):
            for e in (237, 244, 249, 252, 255):
                for k in (8, 6):
                    print(json.dumps(trial(m, e, k)), flush=True)
