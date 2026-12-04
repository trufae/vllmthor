#!/usr/bin/env python3
"""Compare FP8 and BF16 Qwen4 expert and QSA indexer kernels on Thor."""

import argparse
import json
import math
from pathlib import Path
import random

import torch
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config

from tune_moe import BLOCK_SHAPE, DTYPE, EXPERTS, HIDDEN, INTERMEDIATE, TOP_K
from tune_moe import capture, measure, weight


def experts(args, order):
    tuned = {}
    if args.fp8_config:
        tuned = {
            int(k): v for k, v in json.loads(args.fp8_config.read_text()).items()
            if k != "triton_version"
        }

    scale = 1 / 64
    fp8_weights = (
        weight((EXPERTS, 2 * INTERMEDIATE, HIDDEN)),
        weight((EXPERTS, HIDDEN, INTERMEDIATE)),
    )
    # A power-of-two scale gives both arms the same stored weight values.
    # BF16 expands them once before timing. FP8 still quantizes activations.
    bf16_weights = tuple(w.to(torch.bfloat16).mul_(scale) for w in fp8_weights)
    quant = fp8_w8a8_moe_quant_config(
        torch.full((EXPERTS, 2 * INTERMEDIATE // 128, HIDDEN // 128), scale, device="cuda"),
        torch.full((EXPERTS, HIDDEN // 128, INTERMEDIATE // 128), scale, device="cuda"),
        block_shape=BLOCK_SHAPE,
    )
    results = {}
    for count in args.tokens:
        cases = []
        for _ in range(4):
            x = torch.randn(count, HIDDEN, dtype=torch.bfloat16, device="cuda")
            logits = torch.randn(count, EXPERTS, device="cuda")
            scores, experts = logits.topk(TOP_K)
            cases.append((x, scores.softmax(-1), experts.int()))
        fp8_config = get_default_config(count, EXPERTS, INTERMEDIATE, HIDDEN,
                                        TOP_K, DTYPE, BLOCK_SHAPE)
        if tuned:
            fp8_config = tuned[min(tuned, key=lambda size: abs(size - count))]
        bf16_config = get_default_config(count, EXPERTS, INTERMEDIATE, HIDDEN, TOP_K, None)
        fp8_graph, fp8_out = capture(fp8_config, cases, fp8_weights, quant)
        bf16_graph, bf16_out = capture(bf16_config, cases, bf16_weights,
                                       FUSED_MOE_UNQUANTIZED_CONFIG)
        diff = fp8_out.float() - bf16_out.float()
        rel_rms = (diff.norm() / bf16_out.float().norm()).item()
        if rel_rms >= 0.1:
            raise RuntimeError(f"M={count} output RMS error exceeded 10%: {rel_rms:.3f}")
        fp8_us, bf16_us = measure([(0, fp8_graph), (1, bf16_graph)],
                                 7, 8 if count >= 128 else 16, order)
        results[count] = {
            "fp8_us": fp8_us, "bf16_us": bf16_us, "relative_rms_error": rel_rms,
            "fp8_config": fp8_config, "bf16_config": bf16_config,
        }
        print(f"M={count}: FP8 {fp8_us:.1f} µs, BF16 {bf16_us:.1f} µs, "
              f"BF16/FP8 {bf16_us / fp8_us:.2f}×", flush=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


def qsa_indexer(args, order):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_decode

    tokens_per_page = 1088
    ratio = 4
    heads = 4
    head_dim = 128
    width = 3  # MTP-2 queries per request.
    budget = 2048
    pages = math.ceil(524288 / tokens_per_page)
    fp8_keys = weight((pages, tokens_per_page // ratio, 1, head_dim))
    fp8_queries = [weight((width, heads, head_dim)) for _ in range(4)]
    bf16_keys = fp8_keys.bfloat16()
    bf16_queries = [query.bfloat16() for query in fp8_queries]
    blocks = torch.arange(pages, device="cuda", dtype=torch.int32)[None, :]

    results = {}
    for context in args.contexts:
        visible = torch.arange(context // ratio - width + 1, context // ratio + 1,
                               device="cuda", dtype=torch.int32)
        graphs = []
        selections = []
        for index, (keys, queries) in enumerate(((fp8_keys, fp8_queries), (bf16_keys, bf16_queries))):
            output = torch.empty((width, budget // ratio), device="cuda", dtype=torch.int32)
            qsa_select_paged_decode(queries[0], keys, blocks, visible, budget, ratio, width, output)
            # Keep each graph's externally allocated output alive across replay.
            selections.append((output, output.clone()))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for query in queries:
                    qsa_select_paged_decode(query, keys, blocks, visible, budget, ratio, width, output)
            graphs.append((index, (graph, queries)))
        fp8_us, bf16_us = measure(graphs, 7, 16, order)
        fp8_topk, bf16_topk = [reference.cpu().tolist() for _, reference in selections]
        overlap = min(len(set(a) & set(b)) / (budget // ratio) for a, b in zip(fp8_topk, bf16_topk))
        if overlap < 0.97:
            raise RuntimeError(f"Context={context} top-k overlap below 97%: {overlap:.3f}")
        results[context] = {"fp8_us": fp8_us, "bf16_us": bf16_us, "min_topk_overlap": overlap}
        print(f"Context={context}: FP8 {fp8_us:.1f} µs, BF16 {bf16_us:.1f} µs, "
              f"BF16/FP8 {bf16_us / fp8_us:.2f}×", flush=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("experts", "qsa-indexer"), default="experts")
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 3, 12, 128, 512])
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 65536, 262144])
    parser.add_argument("--fp8-config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(1234)
    order = random.Random(1234)
    if args.component == "experts":
        experts(args, order)
    else:
        qsa_indexer(args, order)


if __name__ == "__main__":
    main()
