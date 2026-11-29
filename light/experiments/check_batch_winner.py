#!/usr/bin/env python3
"""Measure winner remapping through the batched DSpark sampling path."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

from check_q8_single_row import ARGMAX_SOURCE, DSPARK_SOURCE, ROOT, graph_times, load_functions, load_module

MODULE = Path("light/experiments/runtime/kernels/batch_vocab.py")
BASELINE_REVISION = "6703a6b0265b101ee023a285f9d39c21f1773eac"
VLLM_MARKOV = "vllm.models.inkling2.nvidia.dspark"
FULL, SHORTLIST, WIDTH, RANK, DEPTH = 65536, 32768, 2304, 256, 7
DEVICE, BF16 = "cuda", torch.bfloat16
CASES = {
    1: ((3,), (1,), (-1,)),
    2: ((3, 1), (1, 3), (2, -1)),
    4: ((3, 1, 0, 2), (2, 0, 3, 1), (1, -1, 3, -1)),
}


def normal(*shape):
    return torch.randn(shape, device=DEVICE, dtype=BF16)


def q8(width):
    return (torch.randint(-127, 128, (FULL, width), device=DEVICE, dtype=torch.int8),
            torch.rand(FULL, device=DEVICE) * 0.0002)


def fixture(packed, markov, greedy):
    q8_base, q8_fold = q8(WIDTH), q8(RANK)
    head = SimpleNamespace(
        markov_rank=RANK, fold_q8=q8_fold, fold_bias=normal(FULL) * 0.03,
        rnn_bias=normal(3 * RANK).float() * 0.01,
        rnn_proj=SimpleNamespace(weight=normal(3 * RANK, 2 * RANK + 2 * WIDTH) * 0.01),
        markov_w1=torch.nn.Embedding.from_pretrained(normal(FULL, RANK) * 0.25),
    )

    def context(hidden, f_rnn):
        hidden = hidden.view(f_rnn.shape[0], DEPTH, WIDTH).transpose(0, 1)
        features = torch.cat((hidden, f_rnn.expand_as(hidden)), dim=-1)
        weights = head.rnn_proj.weight[:, 2 * RANK:]
        raw = torch.addmm(head.rnn_bias, features.flatten(0, 1), weights.T, out_dtype=torch.float32)
        return raw.view(DEPTH, f_rnn.shape[0], 3 * RANK)

    def step(state, prev, context):
        features = torch.cat((state, head.markov_w1(prev)), dim=-1)
        raw = torch.addmm(context, features, head.rnn_proj.weight[:, :2 * RANK].T, out_dtype=torch.float32)
        state, latent = markov["markov_gate"](raw, state)
        return state, packed(latent, *q8_fold, head.fold_bias)

    head.context = context
    model = SimpleNamespace(model=SimpleNamespace(markov_head=head), lm_head_q8=q8_base,
                            compute_base_logits=lambda x: packed(x, *q8_base), markov_step=step,
                            markov_argmax=lambda a, b: greedy(markov["add_softcap"](a, b, 30.0)))
    table = torch.stack([torch.randperm(FULL, device=DEVICE)[:SHORTLIST].sort().values for _ in range(4)])
    return model, table


def make_spec(model, table, requests):
    rows = torch.arange(requests * (DEPTH + 1), device=DEVICE).view(requests, DEPTH + 1)
    spec = SimpleNamespace(
        model=model, num_speculative_steps=DEPTH, light_ids=table.clone(),
        f_rnn=normal(requests, WIDTH) * 0.125, sample_indices=rows[:, 1:].flatten(),
        sample_idx_mapping=torch.empty(requests * DEPTH, device=DEVICE, dtype=torch.long),
        _anchor_idx=rows[:, 0], draft_tokens=torch.empty((requests, DEPTH), device=DEVICE, dtype=torch.long),
        input_buffers=SimpleNamespace(input_ids=torch.randint(FULL, (rows.numel(),), device=DEVICE)),
    )
    return spec, normal(rows.numel(), WIDTH) * 0.125


def set_slots(spec, slots):
    device_slots = torch.tensor(slots, device=DEVICE, dtype=torch.long)
    spec.sample_idx_mapping.copy_(device_slots.repeat_interleave(DEPTH))


def check_replays(ops, spec, table, cases):
    graphs = {}
    for name, operation in ops.items():
        operation()
        torch.cuda.synchronize()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            operation()
    results = []
    for i, slots in enumerate(cases):
        set_slots(spec, slots)
        spec.light_ids.copy_(table.roll(i, dims=0))
        values = {}
        for name, graph in graphs.items():
            graph.replay()
            values[name] = spec.draft_tokens.tolist()
        assert all(tokens == values["baseline"] for tokens in values.values()), (slots, values)
        results.append({"slot_order": slots, "table_rotation": i, "token_ids": values})
    spec.light_ids.copy_(table)
    set_slots(spec, cases[0])
    return results


def remap_times(current, spec, slots, samples):
    requests = len(slots)
    slot_ids = torch.tensor(slots, device=DEVICE, dtype=torch.long)
    rng = torch.Generator(device=DEVICE).manual_seed(19047 + requests)
    winners = list(torch.randint(SHORTLIST, (DEPTH, requests), device=DEVICE, generator=rng).unbind())
    draft = torch.empty_like(spec.draft_tokens)

    def copy_lookup():
        ids = spec.light_ids.index_select(0, slot_ids)
        for i, winner in enumerate(winners):
            draft[:, i] = ids.gather(1, winner[:, None]).squeeze(1)

    def direct_lookup():
        for i, winner in enumerate(winners):
            draft[:, i] = spec.light_ids[slot_ids, winner]

    def fused_lookup():
        for i, winner in enumerate(winners):
            prev = winner.new_empty((requests,))
            current._save_winners[(1,)](
                spec.light_ids, slot_ids, winner, draft[:, i], prev, requests, *spec.light_ids.stride(),
                draft.stride(0), triton.next_power_of_2(requests), num_warps=1,
            )

    return graph_times({"baseline": copy_lookup, "direct": direct_lookup, "fused": fused_lookup},
                       copies=32, samples=samples)


def run(args, baseline, current, markov, greedy, packed):
    torch.manual_seed(19047)
    model, table = fixture(packed, markov, greedy)
    result = {"revision": BASELINE_REVISION, "device": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "triton": triton.__version__, "seed": 19047,
              "vocab": SHORTLIST, "full_rows": FULL, "width": WIDTH, "rank": RANK, "depth": DEPTH,
              "samples": args.samples, "graph_sequences": 4, "batches": {}}
    with patch.dict(sys.modules, {VLLM_MARKOV: SimpleNamespace(markov_gate=markov["markov_gate"])}):
        for requests, cases in CASES.items():
            spec, hidden = make_spec(model, table, requests)
            set_slots(spec, cases[0])
            ops = {"baseline": partial(baseline.sample_scoped, spec, "rows", requests, hidden)}
            if current is not None:
                for lookup in ("direct", "fused"):
                    ops[lookup] = partial(current.sample_scoped, spec, "rows", requests, hidden, winner_lookup=lookup)
            checks = check_replays(ops, spec, table, cases)
            timings = graph_times(ops, copies=4, samples=args.samples)
            result["batches"][requests] = {"materialized_baseline_bytes": requests * SHORTLIST * table.element_size(),
                                           "replay_checks": checks, "chain": timings}
            if current is not None:
                result["batches"][requests]["remap_only"] = remap_times(current, spec, cases[0], args.samples)
            print(requests, {key: value["median_us"] for key, value in timings.items()}, flush=True)
        if current is not None:
            spec, hidden = make_spec(model, table, 2)
            set_slots(spec, CASES[2][0])
            mask_ops = {
                "baseline": partial(baseline.sample_scoped, spec, "mask", 2, hidden),
                "direct": partial(current.sample_scoped, spec, "mask", 2, hidden, winner_lookup="direct"),
                "fused": partial(current.sample_scoped, spec, "mask", 2, hidden, winner_lookup="fused"),
            }
            result["mask_checks"] = check_replays(mask_ops, spec, table, CASES[2])
            backing = spec.draft_tokens.new_full((2, DEPTH * 2), -1)
            spec.draft_tokens = backing[:, ::2]
            strided_ops = {
                "baseline": partial(baseline.sample_scoped, spec, "rows", 2, hidden),
                "fused": partial(current.sample_scoped, spec, "rows", 2, hidden, winner_lookup="fused"),
            }
            result["strided_checks"] = check_replays(strided_ops, spec, table, CASES[2])
            assert backing[:, 1::2].eq(-1).all().item()
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vllm-source", type=Path, required=True, help="Light-patched vllm package directory")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--samples", type=int, default=21)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    markov = load_functions(args.vllm_source / DSPARK_SOURCE,
                            {"_round_bf16", "_markov_gate_kernel", "markov_gate",
                             "_add_softcap_kernel", "add_softcap"})
    greedy = load_functions(args.vllm_source / ARGMAX_SOURCE,
                            {"_argmax_partial", "_argmax_finish", "greedy_argmax"})["greedy_argmax"]
    packed = load_module("packed_q8", ROOT / "inkling_kernels/gemv_q8.py").gemv_q8
    with TemporaryDirectory(prefix="batch-winner-baseline-") as directory:
        source = Path(directory) / MODULE.name
        source.write_bytes(subprocess.check_output(
            ["git", "show", f"{BASELINE_REVISION}:{MODULE}"], cwd=ROOT,
        ))
        baseline = load_module("batch_winner_baseline", source)
        current = None if args.baseline_only else load_module("batch_winner_current", ROOT / MODULE)
        result = run(args, baseline, current, markov, greedy, packed)
        files = [source, args.vllm_source / DSPARK_SOURCE, args.vllm_source / ARGMAX_SOURCE]
        if current is not None:
            files.append(ROOT / MODULE)
        result["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
