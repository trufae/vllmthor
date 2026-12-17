"""CUDA correctness checks and small-row FP8 timing in the pinned Thor image."""

import argparse
from itertools import cycle
import json
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open


def check_experts(device):
    from thor_verify import budget_experts

    # Unsorted, with ties, padding and a non-unit input sum.
    scores = torch.tensor(
        [[8, 1, 8, 1, 8, 1, 8, 1], [1, 5, 5, 1, 5, 5, 5, 5], [1] * 8, [0] * 8],
        device=device,
        dtype=torch.float32,
    )
    ids = torch.arange(32, device=device, dtype=torch.int32).reshape(4, 8)
    ids[-1] = -1
    w, i = scores.clone(), ids.clone()

    def run():
        w.copy_(scores)
        i.copy_(ids)
        budget_experts(w, i, 82)

    run()
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()
    keep = torch.tensor(
        [[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 1, 1, 1, 1], [1] * 8, [0] * 8],
        dtype=torch.bool,
        device=device,
    )
    assert torch.equal(i, ids.masked_fill(~keep, -1))
    expected = scores * keep
    expected *= scores.sum(1, True) / expected.sum(1, True).clamp(min=1)
    torch.testing.assert_close(w, expected)
    # Equal scores prefer the lower column, even at the exact cutoff.
    i.copy_(ids)
    w.fill_(1)
    budget_experts(w, i, 50)
    assert i[2].tolist() == [16, 17, 18, 19, -1, -1, -1, -1]
    return (keep.sum(1)).tolist()


def check_policy(device):
    from thor_verify import _thor_policy_kernel

    slots = torch.tensor([2, 0], dtype=torch.int32, device=device)
    temp = torch.tensor([0.0, 0.0, 1.0], device=device)
    scores = torch.zeros((2, 7, 16), device=device)
    scores[0, :, 0] = 15
    output = torch.full((3,), -1, dtype=torch.int32, device=device)
    result = {}
    for threshold, widths in [(0.0, [8, -1, 8]), (0.03, [2, -1, 8]), (0.1, [1, -1, 8])]:
        _thor_policy_kernel[(2,)](
            scores, None, None, slots, temp, output, threshold, threshold, num_warps=1
        )
        assert output.tolist() == widths
        result[str(threshold)] = widths
    # Compare every selected width with an independent, scalar prefix search.
    torch.manual_seed(717)
    scores = torch.randn((32, 7, 16), device=device) * 3
    slots = torch.randperm(32, device=device, dtype=torch.int32)
    temp = torch.linspace(0, 1.5, 32, device=device)
    output = torch.empty(32, dtype=torch.int32, device=device)
    for cost in (2, 5, 12):
        _thor_policy_kernel[(32,)](
            scores, None, None, slots, temp, output, 0.03, 0.03, cost, num_warps=1
        )
        for row, slot in enumerate(slots.tolist()):
            logits = scores[row].double() / (float(temp[slot]) or 1.0)
            q = logits.softmax(-1).amax(-1)
            survival = q.cumprod(0).tolist()
            expected = max(
                range(8), key=lambda j: (1 + sum(survival[:j])) / (100 + cost * j)
            )
            assert int(output[slot]) == expected + 1
        result[f"cost_{cost}"] = output.float().mean().item()
    return result


def check_table(target, device):
    from ple_int3 import lookup, pack_shard

    sample_size = 8 if device == "cpu" else 1024
    index = json.loads((target / "model.safetensors.index.json").read_bytes())
    samples = []
    for name, file in index["weight_map"].items():
        if ".ngram_embedding.shard_" in name and name.endswith(".weight"):
            with safe_open(target / file, framework="pt", device="cpu") as f:
                samples.append(f.get_slice(name)[:sample_size].view(torch.uint8))
    # Include zeros and every finite E4M3 encoding.
    raw = torch.arange(256).to(torch.uint8).reshape(2, 128)
    raw[:, 127] = 0
    source = torch.cat([torch.zeros_like(raw), raw, *samples]).view(torch.float8_e4m3fn)
    packed = pack_shard(source, device)
    layer = SimpleNamespace(
        weight=packed,
        weight_scale=torch.tensor([0.75], device=device),
        params_dtype=torch.float32,
    )
    ids = torch.arange(len(source) - 1, -1, -1, device=device)
    actual = lookup(layer, ids).flip(0)
    assert not lookup(
        layer, torch.tensor([[-1, len(source)]], device=device)
    ).count_nonzero()
    data = source.to(device).float().view(-1, 8, 16)
    peak = data.abs().amax(2, True)
    levels = torch.tensor([1, 3, 6, 10], device=device)
    distance = (data.abs().unsqueeze(-1) * 10 - peak.unsqueeze(-1) * levels).abs()
    quant = levels[distance.argmin(-1)]
    reference = (torch.where(data.signbit(), -quant, quant) * peak * 0.075).reshape(
        -1, 128
    )
    torch.testing.assert_close(actual, reference)
    original = data.flatten() * 0.75
    return {
        "rows": len(source),
        "bytes_per_row": packed.shape[1],
        "relative_error": float((original - actual.flatten()).norm() / original.norm()),
        "cosine": float(torch.cosine_similarity(original, actual.flatten(), dim=0)),
    }


def fp8(rows, n, copies):
    from check_router import bench
    from thor_decode import _thor_wide_fp8_kernel, wide_tiles

    def fp(shape):
        return torch.randn(*shape, device="cuda").to(torch.float8_e4m3fn)

    x = fp((rows, 2048))
    # Repeating a single matrix can benchmark L2 instead of model traffic.
    weights = [fp((n, 2048)) for _ in range(copies)]
    w = weights[0]
    scale = torch.rand(rows, 16, device="cuda")
    ws = torch.rand(n // 128, 16, device="cuda")
    output = torch.empty(rows, n, dtype=torch.bfloat16, device="cuda")
    default = (*wide_tiles(rows, n, False), 5)
    selected = (*wide_tiles(rows, n, True), 5)
    results = []
    for tile, warps, stages in [default] + [
        (t, w, s)
        for t in (32, 64, 128)
        for w in (2, 4)
        for s in (3, 5)
        if (t, w, s) != default
    ]:

        def run(tile=tile, warps=warps, stages=stages, w=w):
            _thor_wide_fp8_kernel[(n // tile,)](
                x,
                scale,
                w,
                ws,
                output,
                rows,
                *ws.stride(),
                n,
                tile,
                num_stages=stages,
                num_warps=warps,
            )

        run()
        if not results:
            reference = output.clone()
        assert torch.equal(reference, output)
        matrices = cycle(weights)

        def rotate(fn=run, tensors=matrices):
            fn(w=next(tensors))

        results.append(
            {"tile": tile, "warps": warps, "stages": stages, "us": bench(rotate)}
        )
    return {
        "rows": rows,
        "n": n,
        "copies": copies,
        "selected": selected,
        "candidates": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", type=Path, required=True, help="FP8 PLE bundle target directory"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--copies",
        type=int,
        default=8,
        choices=(1, 8),
        help="rotate eight matrices to exceed cache capacity or reuse one",
    )
    args = parser.parse_args()
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    if device == "cpu":
        if args.sweep:
            parser.error("--sweep requires CUDA")
        # In a GPU-free container vLLM normally installs dummy decorators.
        # Use the actual Triton interpreter for this process only.
        import triton
        import triton.language as tl
        import vllm.triton_utils as utils

        utils.triton, utils.tl = triton, tl
    torch.manual_seed(717)
    stream = (
        torch.cuda.stream(torch.cuda.Stream()) if device == "cuda" else nullcontext()
    )
    with torch.inference_mode(), stream:
        result = {
            "device": device,
            "experts": check_experts(device),
            "policy": check_policy(device),
            "ple": check_table(args.target, device),
        }
        print(result, flush=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        if args.sweep:
            result["fp8"] = []
            for n in (9216, 12288):
                for m in (8, 16):
                    item = fp8(m, n, args.copies)
                    result["fp8"].append(item)
                    print(
                        m,
                        n,
                        item["candidates"][0],
                        min(item["candidates"], key=lambda c: c["us"]),
                        flush=True,
                    )
                    args.out.write_text(json.dumps(result, indent=2) + "\n")
