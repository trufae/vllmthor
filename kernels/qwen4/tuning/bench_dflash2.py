#!/usr/bin/env python3
"""Isolated Thor probes for the pinned Mjolnir DFlash2 image. No server changes."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
import sys
import tempfile
from types import SimpleNamespace

import torch


def capture(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def measure(graphs, iterations, rounds=9):
    order = random.Random(42)
    names = list(graphs)
    samples = {name: [] for name in names}
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(rounds):
        order.shuffle(names)
        for name in names:
            graph, _ = graphs[name]
            graph.replay()
            start.record()
            for _ in range(iterations):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(round(1000 * start.elapsed_time(end) / iterations, 3))
    return {"median_us": {k: median(v) for k, v in samples.items()}, "samples_us": samples}


def strided_indexer(stock, folder):
    """Port only the bounded tile loop from kernel/fixes. Keep the image's top-k."""
    source = Path(stock.__file__).read_bytes()
    if sha256(source).hexdigest() != "f964ed5091f916ea3a8d3652db4b4c92f69d300f6a033408284e742a034c8679":
        raise RuntimeError("Unexpected Mjolnir indexer version. Review the tile loop first.")
    text = source.decode()
    for before, after in (
        ("tile_start = tl.program_id(1) * TILES_PER_PROG", "tile_start = tl.program_id(1)"),
        ("tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))",
         "tl.cdiv(max_visible, BLOCK_N)"),
        ("tl.range(tile_start, tile_end, num_stages=STAGES)",
         "tl.range(tile_start, tile_end, tl.num_programs(1), num_stages=STAGES)"),
        ("    grid = (\n        num_requests,\n        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),",
         "    grid = (\n        num_requests,\n        min(triton.cdiv(columns, _DECODE_BLOCK_N), max(1, budget // num_requests)),"),
    ):
        if text.count(before) != 1:
            raise RuntimeError(f"Unexpected match count for {before!r}")
        text = text.replace(before, after)
    path = folder / "strided_indexer.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("strided_indexer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def qsa(folder):
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock

    candidate = strided_indexer(stock, folder)
    width, page, heads, dim = 8, 304, 4, 128
    # Match the running server's 1216-token pages and the next launch's 512K cap.
    for requests in (1, 4):
        for limit in (262144, 524288):
            pages = (limit + 4 * page - 1) // (4 * page)
            batch = requests * width
            q = torch.randn((batch, heads, dim), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((requests * pages, page, 1, dim), device="cuda", dtype=q.dtype)
            table = torch.randperm(requests * pages, device="cuda", dtype=torch.int32).view(requests, pages)
            visible = torch.full((batch,), 128, device="cuda", dtype=torch.int32)

            def select(module):
                ids = torch.empty((batch, 512), device="cuda", dtype=torch.int32)
                module.qsa_select_paged_decode(q, k, table, visible, 2048, 4, width, ids)
                return ids

            graphs = {"stock": capture(lambda: select(stock))}
            for budget in (256, 512, 1024):
                candidate.budget = budget
                graphs[f"stride{budget}"] = capture(lambda: select(candidate))
            # Replay the same graphs with different device-side lengths. Check
            # every ordered ID, including underfull rows and the causal tail.
            for length in (512, 2048, 2052, 8192, 32768, 131072, limit, "mixed"):
                if requests == 1 and length == "mixed":
                    continue
                lengths = [length] * requests if length != "mixed" else [512, 2048, 32768, limit][:requests]
                groups = [(n - width + t + 1) // 4 for n in lengths for t in range(width)]
                visible.copy_(torch.tensor(groups, dtype=torch.int32, device="cuda"))
                for name, (graph, ids) in graphs.items():
                    graph.replay()
                    torch.testing.assert_close(ids, graphs["stock"][1], rtol=0, atol=0)
                timing = measure(graphs, 24) if length not in (2048, 2052) else {}
                yield dict(component="qsa", requests=requests, limit=limit, context=length,
                           ordered_ids_checked=batch * 512, **timing)


def candidate_head(snapshot):
    from mjolnir import dflash2_head as d
    from safetensors import safe_open
    from vllm.model_executor.layers.logits_processor import _topk

    shard = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]["lm_head.weight"]
    with safe_open(snapshot / shard, framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight").cuda()
    assert w.shape == (248320, 2048) and w.dtype == torch.bfloat16
    w8, scale = d.lmhead.quantize_rows(w)
    lp = SimpleNamespace(head_dtype=None, scale=1.0, soft_cap=None)
    upstream = d.CandidateHead(SimpleNamespace(weight=w), lp, 16, w8, scale)

    def stock(x):
        values, ids = _topk(torch.nn.functional.linear(x, w), 16)
        return ids.long(), values.float()

    def rescore(x, variant):
        sl = d._shortlist_topk(d.fp8_scores(x, w8, scale), 32)
        rows = w.index_select(0, sl.flatten())
        if variant == "batched":
            exact = torch.bmm(x[:, None, :], rows.view(len(x), 32, -1).transpose(1, 2))[:, 0]
        else:
            # One BF16 GEMM over the gathered rows. Each input only consumes its own slice.
            exact = torch.nn.functional.linear(x, rows).view(len(x), len(x), 32).diagonal().T
        values, sel = torch.topk(exact, 16, dim=-1, sorted=True)
        return sl.gather(-1, sel), values.float()

    variants = {"upstream": upstream, "batched": lambda x: rescore(x, "batched"),
                "cross": lambda x: rescore(x, "cross")}
    for m in (7, 16, 32, 56, 14, 21, 28):
        x = d._probe_inputs(w, m, seed=m)
        checks = {}
        for name, fn in variants.items():
            overlap, error = d.compare(fn, stock, x)
            checks[name] = dict(overlap=overlap, max_diff=error,
                                passes_thresholds=overlap > 0.95 and error < 0.05)
        timing = {}
        if m in (7, 14, 21, 28):
            graphs = {name: capture(lambda: fn(x)) for name, fn in {"stock": stock, **variants}.items()}
            timing = measure(graphs, 4)
        yield dict(component="draft", rows=m, startup_probe=m in (7, 16, 32, 56),
                   checks=checks, **timing)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("qsa", "draft", "both"), default="both")
    parser.add_argument("--snapshot", type=Path, default=Path("/weights"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "results": []}
        for name, probe in (("draft", candidate_head(args.snapshot)), ("qsa", qsa(Path(tmp)))):
            if args.component not in (name, "both"):
                continue
            for row in probe:
                report["results"].append(row)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                print({k: v for k, v in row.items() if k != "samples_us"}, flush=True)


if __name__ == "__main__":
    main()
