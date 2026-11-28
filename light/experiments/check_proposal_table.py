"""Compare direct and precomputed proposal scores on the verified coding corpus."""

import _light_path

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.runtime.proposal_head import ProposalHead, correction_table
from train_proposal_head import tensors


def check(corpus, weight_file, strength, device):
    weights = json.loads(weight_file.read_bytes())
    params = {k: torch.tensor(v, device=device) for k, v in weights["weights"].items()}
    head = SimpleNamespace(params=params, buckets=len(params["bias"]), strength=strength, table=None)
    records = {k: v.to(device) for k, v in tensors(corpus["cases"]).items()}
    names = ("candidates", "scores", "stock", "previous", "depth")
    inputs = [records[k] for k in names]
    direct, delta = ProposalHead.rerank(head, *inputs)
    table = correction_table(params)
    head.table = table
    cached, lookup = ProposalHead.rerank(head, *inputs)
    if not torch.equal(direct, cached) or not torch.equal(delta, lookup):
        raise ValueError("A recorded candidate score or selected token changed")
    row = dict(weights=weight_file.name, strength=strength, rows=len(direct), scores=delta.numel(),
               device=device, table_bytes=table.nbytes, stock_changes=int((cached != records["stock"]).sum()),
               correct=int((cached == records["gold"]).sum()), maximum_score_difference=float((delta - lookup).abs().max()))
    if device == "cuda":
        # Replay one real row per depth, using a fresh winner as the next input, as in serving.
        indices = [(records["depth"] == i).nonzero()[0].item() for i in range(7)]
        depths = [[records[k][i:i+1] for k in names[:3]] for i in indices]
        anchor = records["previous"][indices[0]:indices[0]+1]
        def block():
            last = anchor
            for depth, values in enumerate(depths):
                last, _ = ProposalHead.rerank(head, *values, last, depth)
            return last
        timings = []
        for mode in ("direct", "table", "table", "direct"):
            head.table = table if mode == "table" else None
            torch.cuda.synchronize()
            for _ in range(5):
                block()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                last = block()
            for _ in range(10):
                graph.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(250):
                graph.replay()
            end.record()
            end.synchronize()
            timings.append(dict(mode=mode, repeats=250, microseconds_per_seven=start.elapsed_time(end)*1000/250,
                                last=int(last.item())))
        if len({r["last"] for r in timings}) != 1:
            raise ValueError("Captured graphs selected different tokens")
        row["gpu_graphs"] = timings
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with gzip.open(args.results / "proposal-trajectories.json.gz", "rt") as stream:
        corpus = json.load(stream)
    trials = []
    for name in ("initial", "tuned"):
        fit = json.loads((args.results / f"proposal-{name}-fit.json").read_bytes())
        trials.append(check(corpus, args.results / f"proposal-{name}-weights.json", fit["strength"], args.device))
    args.output.write_text(json.dumps(trials, indent=2) + "\n")
