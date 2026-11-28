#!/usr/bin/env python3
"""Compare both GPU suffix drafters with a CPU oracle on reused request buffers."""

import _light_path

import argparse
from functools import partial
import json
from pathlib import Path
import random

import torch

from experiments.runtime.kernels.draft_extension import extend_draft


def reference(draft, history, depth):
    extra = depth - 7
    best = (0, -1)
    for pos in range(max(0, len(history) - extra - 1024), len(history) - extra):
        for length in range(1, min(4, pos + 1) + 1):
            if history[pos + 1 - length:pos + 1] == draft[-length:]:
                best = max(best, (length, pos))
    length, pos = best
    tail = history[pos + 1:pos + 1 + extra] if length else [draft[-1]] * extra
    return draft + tail, length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, help="Write batch-one suffix kernel GPU timings")
    args = parser.parse_args()
    rng = random.Random(27)
    cases = [([3, 4, 5, 2, 4, 5, 7], x) for x in (
        [], [7], [5, 7, 23], [4, 5, 7, 18, 19, 7, 31, 41],
        [4, 5, 7, 18, 19, 4, 5, 7, 21, 22], [7, 20, 21] + [0] * 1024)]
    cases.extend(([rng.randrange(8) for _ in range(7)],
                  [rng.randrange(8) for _ in range(rng.randrange(1050))]) for _ in range(80))
    slots = list(reversed(range(len(cases))))
    gpu_slots = torch.tensor(slots, device="cuda")
    history = torch.full((len(cases), 1100), 7, dtype=torch.int32)
    lens = torch.empty(len(cases), dtype=torch.int32)
    for slot, (_, ids) in zip(slots, cases):
        history[slot, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
        lens[slot] = len(ids)
    history, lens = history.cuda(), lens.cuda()
    for depth in (8, 9):
        drafts = torch.tensor([d + [-1] * (depth - 7) for d, _ in cases], device="cuda")
        counts = torch.zeros(5, dtype=torch.int64, device="cuda")
        extend_draft[(len(cases),)](drafts, history, lens, gpu_slots, counts, history.stride(0),
                                    depth, 1024)
        expected = [reference(d, ids, depth) for d, ids in cases]
        assert drafts.tolist() == [row for row, _ in expected]
        assert counts.tolist() == [sum(n == i for _, n in expected) for i in range(5)]
        drafts[:, 7:].fill_(-1)
        extend_draft[(len(cases),)](drafts, history, lens, gpu_slots, None, history.stride(0), depth, 1024)
        assert drafts.tolist() == [row for row, _ in expected]
        print(f"depth {depth}: {len(cases)} complete proposals matched", flush=True)
    if args.timings:
        from check_selection import time_graphs
        # A full window, with the last four learned IDs in the history.
        history = torch.arange(2048, device="cuda", dtype=torch.int32).view(1, -1)
        lens = torch.tensor([history.shape[1]], device="cuda", dtype=torch.int32)
        slot = torch.zeros(1, device="cuda", dtype=torch.int64)
        operations = {}
        for depth in (8, 9):
            draft = torch.arange(1100, 1100 + depth, device="cuda").view(1, -1)
            for label, counts in (("plain", None), ("metrics", torch.zeros(5, device="cuda", dtype=torch.int64))):
                operations[f"depth{depth}_{label}"] = partial(
                    extend_draft[(1,)], draft, history, lens, slot, counts, history.stride(0), depth, 1024)
        result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, copies=32, samples=21,
                      proposals_checked_per_depth=len(cases), timings=time_graphs(operations, 32, 21))
        args.timings.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
