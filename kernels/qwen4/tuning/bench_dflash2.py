#!/usr/bin/env python3
"""Isolated Thor probes for the pinned Mjolnir DFlash2 image. No server changes."""

import argparse
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch

from thor_dflash2 import INDEXER, transform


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
    text = transform(Path(stock.__file__).read_bytes(), INDEXER, budget="budget")
    path = folder / "strided_indexer.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("strided_indexer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def qsa(folder, width):
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock

    candidate = strided_indexer(stock, folder)
    # Page size aligns with GDN state and depends on the number of draft rows.
    page, heads, dim = (304 if width == 8 else 288), 4, 128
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
                # Keep the actual score buffer alive for validation after graph replay.
                original = module._topk
                scores = None

                def record(logits, *args, **kwargs):
                    nonlocal scores
                    scores = logits
                    original(logits, *args, **kwargs)

                with patch.object(module, "_topk", record):
                    module.qsa_select_paged_decode(q, k, table, visible, 2048, 4, width, ids)
                return ids, scores

            graphs = {name: capture(lambda: select(stock)) for name in ("stock", "repeat")}
            for budget in (256, 512, 1024):
                candidate.budget = budget
                graphs[f"stride{budget}"] = capture(lambda: select(candidate))
            # Persistent top-k is unordered even across two identical stock runs.
            # Compare every live score and the multiset of selected scores.
            # Keep order and membership discrepancies visible in the report.
            for length in (512, 2048, 2052, 8192, 32768, 131072, limit, "mixed"):
                if requests == 1 and length == "mixed":
                    continue
                lengths = [length] * requests if length != "mixed" else [512, 2048, 32768, limit][:requests]
                groups = [(n - width + t + 1) // 4 for n in lengths for t in range(width)]
                visible.copy_(torch.tensor(groups, dtype=torch.int32, device="cuda"))
                live = torch.arange(pages * page, device="cuda")[None, :] < visible[:, None]
                ref, values = graphs["stock"][1]
                differences = {}
                full = visible >= 512
                for name, (graph, (ids, logits)) in graphs.items():
                    graph.replay()
                    if name == "stock":
                        continue
                    torch.testing.assert_close(logits[live], values[live], rtol=0, atol=0)
                    torch.testing.assert_close(ids[~full], ref[~full], rtol=0, atol=0)
                    if full.any():
                        def selected(index):
                            rows = index[full].long()
                            assert ((rows >= 0) & (rows < visible[full, None])).all()
                            assert (rows.sort().values.diff(dim=1) > 0).all()
                            return values[full].gather(1, rows).sort().values

                        torch.testing.assert_close(selected(ids), selected(ref), rtol=0, atol=0)
                    differences[name] = {
                        "reordered_or_changed": int((ids != ref).sum()),
                        "different_set_rows": int((ids.sort().values != ref.sort().values).any(1).sum()),
                    }
                timing = measure(graphs, 24) if length not in (2048, 2052) else {}
                yield dict(component="qsa", requests=requests, limit=limit, context=length, width=width,
                           visible_scores=int(live.sum()), id_differences=differences, **timing)


def load_head(snapshot):
    from safetensors import safe_open

    shard = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]["lm_head.weight"]
    with safe_open(snapshot / shard, framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight").cuda()
    assert w.shape == (248320, 2048) and w.dtype == torch.bfloat16
    return w


def target_screen(snapshot, repeats):
    """Mask the strongest tokens to exercise the worst possible top-k displacement."""
    from mjolnir.dflash2_head import _probe_inputs
    from mjolnir.qwen4exp.screened_head import ScreenedLMHead

    w = load_head(snapshot)
    head = ScreenedLMHead(w, len(w), 32, 32)
    for m in (1, 4, 8, 16, 24, 32):
        for k, extra in ((1, 1), (1, 3), (20, 2), (20, 12), (30, 2)):
            missing = different = 0
            for seed in range(repeats):
                x = _probe_inputs(w, m, seed=seed + 40)
                full = torch.nn.functional.linear(x, w)
                masked = full.topk(extra, dim=-1).indices
                screened = head(x, k + extra)
                full.scatter_(1, masked, -torch.inf)
                screened.scatter_(1, masked, -torch.inf)
                values, ids = full.topk(k, dim=-1)
                missing += int((~screened.gather(1, ids).isfinite()).sum())
                different += int((values != screened.topk(k, dim=-1).values).sum())
            yield dict(component="screen", m=m, k=k, stop=extra, rows=m * repeats,
                       missed=missing, diff=different)


def candidate_head(snapshot, repeats, depth):
    from mjolnir import dflash2_head as d
    from vllm.model_executor.layers.logits_processor import _topk

    w = load_head(snapshot)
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
    service_rows = tuple(depth * i for i in range(1, 5))
    shapes = tuple(dict.fromkeys((7, 16, 32, 56, *service_rows)))
    for i, m in enumerate(shapes * repeats):
        seed = m + 100 * (i // len(shapes))
        x = d._probe_inputs(w, m, seed=seed)
        checks = {}
        for name, fn in variants.items():
            overlap, error = d.compare(fn, stock, x)
            checks[name] = dict(overlap=overlap, max_diff=error,
                                passes_thresholds=overlap > 0.95 and error < 0.05)
        timing = {}
        if i < len(shapes) and m in service_rows:
            graphs = {name: capture(lambda: fn(x)) for name, fn in {"stock": stock, **variants}.items()}
            timing = measure(graphs, 4)
        yield dict(component="draft", rows=m, seed=seed, startup_probe=i < 4,
                   checks=checks, **timing)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("qsa", "draft", "both", "screen"), default="both")
    parser.add_argument("--depth", type=int, choices=(3, 7), default=7)
    parser.add_argument("--snapshot", type=Path, default=Path("/weights"))
    parser.add_argument("--repeats", type=int, default=5, help="Draft check seed sets including startup")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "results": []}
        probes = {"draft": candidate_head(args.snapshot, args.repeats, args.depth),
                  "qsa": qsa(Path(tmp), args.depth + 1), "screen": target_screen(args.snapshot, args.repeats)}
        for name, probe in probes.items():
            if args.component != name and not (args.component == "both" and name != "screen"):
                continue
            for row in probe:
                report["results"].append(row)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                print({k: v for k, v in row.items() if k != "samples_us"}, flush=True)


if __name__ == "__main__":
    main()
