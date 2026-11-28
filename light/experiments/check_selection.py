"""Check DSpark's local token IDs and time CUDA graphs on the deployment GPU."""

import _light_path

import argparse
import json
import random
import statistics
from pathlib import Path

import torch
import triton
from vllm.models.inkling2.nvidia.ops.dspark import add_softcap
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from experiments.runtime.kernels.selection import select_target


CAP = 30.0
TILES = (128, 256, 512, 1024, 2048)


def stock(base, bias, ids):
    return ids[greedy_argmax(add_softcap(base, bias, CAP)).long()]


def check_ids():
    checked = 0
    for n in (1024, 4097, 32768, 49151, 49152):
        # The real base is a view into [request, 7, vocab].
        base = torch.randn(8, 7, n, dtype=torch.bfloat16, device="cuda")[:, 3]
        bias = torch.zeros_like(base)
        ids = torch.randperm(n, device="cuda") + 100
        base[1].fill_(float("nan"))
        base[2].fill_(-float("inf"))
        base[3, 127] = base[3, -1] = 19.0
        base[4, 2], base[4, -1] = 500.0, 1000.0  # tie only after softcapping
        base[5, -1] = float("inf")
        base[6, 0], base[6, 1] = 25.0, 25.0
        bias[6, 1] = 0.03125  # sum rounds back to 25 in BF16
        base[7, 0] = float("nan")
        for tile in TILES:
            graph = torch.cuda.CUDAGraph()
            select_target(base, bias, ids, CAP, tile)
            with torch.cuda.graph(graph):
                output = select_target(base, bias, ids, CAP, tile)
            for _ in range(2):
                graph.replay()
                torch.testing.assert_close(output, stock(base, bias, ids), rtol=0, atol=0)
                checked += len(output)
                ids.add_(1)
                base[0].normal_()
                bias[7].normal_()
    # Each input can be a view. Compare the selected global IDs to the packed oracle.
    n = 513
    base = torch.zeros(2, 2 * n, device="cuda", dtype=torch.bfloat16)[:, ::2]
    bias = torch.zeros(2, 3 * n, device="cuda", dtype=base.dtype)[:, ::3]
    base[0, 13] = 3
    bias[1, n - 1] = 3
    ids = torch.arange(2 * n, device="cuda")[::2]
    expected = stock(base.contiguous(), bias.contiguous(), ids.contiguous())
    torch.testing.assert_close(select_target(base, bias, ids, CAP), expected, atol=0, rtol=0)
    return checked + len(base)


def time_graphs(operations, copies, samples):
    # Capture several copies in one stream so small GPU kernels never wait for
    # Python to submit the next launch. Each reported interval is per operation.
    graphs = {}
    for name, operation in operations.items():
        operation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(copies):
                operation()
        graph.replay()
        graphs[name] = graph
    torch.cuda.synchronize()
    rng = random.Random(17)
    times = {name: [] for name in graphs}
    for _ in range(samples):
        for name in rng.sample(list(graphs), len(graphs)):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(round(start.elapsed_time(end) * 1000 / copies, 3))
    return {name: dict(median_us=statistics.median(values), samples_us=values)
            for name, values in times.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    checked = check_ids()
    n = 32768
    base = torch.randn(7, n, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn_like(base)
    ids = torch.randperm(n, device="cuda")
    pairs = list(zip(base.split(1), bias.split(1)))

    def seven(select):
        for a, b in pairs:
            select(a, b, ids)

    modes = {"stock": lambda: seven(stock)}
    for tile in TILES:
        modes[f"tile_{tile}"] = lambda tile=tile: seven(lambda a, b, ids: select_target(a, b, ids, CAP, tile))
    selection = time_graphs(modes, copies=16, samples=21)
    scores = [add_softcap(a, b, CAP) for a, b in pairs]
    winners = [greedy_argmax(score) for score in scores]
    stages = time_graphs({
        "softcap": lambda: [add_softcap(a, b, CAP) for a, b in pairs],
        "argmax": lambda: [greedy_argmax(score) for score in scores],
        "remap": lambda: [ids[winner.long()] for winner in winners],
    }, copies=16, samples=21)

    from vllm.models.inkling2.nvidia.ops.gemv_q8 import gemv_q8
    scales = torch.full((n,), 0.01, device="cuda", dtype=torch.float32)
    offset = torch.randn_like(base[0])
    hidden = torch.randn(7, 2304, device="cuda", dtype=torch.bfloat16)
    latent = torch.randn(7, 256, device="cuda", dtype=torch.bfloat16)
    head = torch.randint(-127, 128, (n, 2304), device="cuda", dtype=torch.int8)
    fold = torch.randint(-127, 128, (n, 256), device="cuda", dtype=torch.int8)
    projections = time_graphs({
        "base_7_rows": lambda: gemv_q8(hidden, head, scales),
        "fold_7_calls": lambda: [gemv_q8(x, fold, scales, bias=offset) for x in latent.split(1)],
    }, copies=4, samples=21)

    def prefix(depth):
        logits = gemv_q8(hidden[:depth], head, scales)
        for i in range(depth):
            b = gemv_q8(latent[i : i + 1], fold, scales, bias=offset)
            select_target(logits[i : i + 1], b, ids, CAP)

    # Fixed synthetic latents isolate head cost. No teacher or draft backbone
    # runs here, and cutting the prefix does not simulate a shorter engine step.
    prefixes = time_graphs({str(k): lambda k=k: prefix(k) for k in (3, 4, 5, 6, 7)}, copies=4, samples=21)
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  cuda=torch.version.cuda, vocab=n, softcap=CAP, id_comparisons=checked,
                  seven_selections=selection, stock_stages=stages, projections=projections, prefix_head=prefixes)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
