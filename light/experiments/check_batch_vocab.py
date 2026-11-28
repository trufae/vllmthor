"""Compare request-indexed Q8 projections with independent packed DSpark kernels."""

import _light_path

import argparse
import json
from pathlib import Path
import statistics

import torch
from experiments.runtime.kernels.batch_vocab import indexed_q8
from vllm.models.inkling2.nvidia.dspark import gemv_q8


@torch.inference_mode()
def run():
    torch.manual_seed(4711)
    device = "cuda"
    full_size, shortlist = 65536, 32768
    ids = torch.stack([torch.randperm(full_size, device=device)[:shortlist].sort().values for _ in range(4)])
    cases = []
    for width, steps in ((2304, 7), (256, 1)):
        q = torch.randint(-120, 121, (full_size, width), device=device, dtype=torch.int8)
        scale = torch.rand(full_size, device=device) / 256
        bias = torch.randn(full_size, device=device, dtype=torch.bfloat16) if steps == 1 else None
        for order in ([3], [2, 0], [1, 3, 0, 2]):
            slots = torch.tensor(order, device=device)
            hidden = torch.randn(len(order), steps, width, device=device, dtype=torch.bfloat16)
            def verify():
                expected = []
                for i, slot in enumerate(slots.tolist()):
                    rows = ids[slot]
                    expected.append(gemv_q8(hidden[i], q[rows], scale[rows], bias[rows] if bias is not None else None))
                expected = torch.stack(expected)
                error = (out.float() - expected.float()).abs()
                return dict(equal=torch.equal(out, expected), max_abs=error.max().item(),
                            same_argmax=torch.equal(out.argmax(-1), expected.argmax(-1)))
            indexed_q8(hidden, (q, scale), ids, slots, bias)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = indexed_q8(hidden, (q, scale), ids, slots, bias)
            graph.replay()
            initial = verify()
            slots.copy_((slots + 1) % len(ids))
            graph.replay()
            moved = verify()
            samples = []
            for _ in range(9):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(32):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / 32)
            cases.append(dict(width=width, steps=steps, order=order, initial=initial, remapped=moved,
                              graph_us=statistics.median(samples)))
    return dict(device=torch.cuda.get_device_name(), full_rows=full_size, shortlist=shortlist, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run()
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(not c[k]["equal"] for c in report["cases"] for k in ("initial","remapped")):
        raise SystemExit("Indexed and packed projections differ")
