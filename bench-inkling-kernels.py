#!/usr/bin/env python3
"""CUDA-graph kernel A/Bs; run inside the Inkling image with this repo mounted."""

import argparse
import json
from pathlib import Path
import runpy

import torch
from triton.testing import do_bench_cudagraph

from inkling_kernels.alignment import moe_align_block_size
from inkling_kernels.gemv_q8 import gemv_q8, quantize_rows
from vllm.models.inkling2.nvidia.ops.linear import linear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reference = runpy.run_path(str(Path(__file__).parent / "inkling-thor.py"))[
        "thor_moe_align_block_size"
    ]
    results = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cases": []}

    def compare(name, baseline, optimized):
        baseline()
        optimized()
        torch.cuda.synchronize()
        # Alternate the order to reduce clock/temperature drift.
        a, b = [], []
        for run in range(4):
            for func, samples in ((baseline, a), (optimized, b))[::1 if run % 2 == 0 else -1]:
                samples.append(do_bench_cudagraph(func, rep=200) * 1000)
        import statistics
        old, new = statistics.median(a), statistics.median(b)
        item = {"name": name, "baseline_us": old, "optimized_us": new, "speedup": old / new}
        results["cases"].append(item)
        print(f"{name:28} {old:10.2f} -> {new:10.2f} us  {old / new:.2f}x", flush=True)

    torch.manual_seed(110)
    with torch.inference_mode():
        for tokens in (1, 8, 32, 128, 2048):
            ids = torch.randint(-1, 128, (tokens, 8), device="cuda", dtype=torch.int32)
            compare(f"alignment {tokens} tokens",
                    lambda: reference(ids, 64, 128, True),
                    lambda: moe_align_block_size(ids, 64, 128, True))
        for name, n, k, m in (("draft LM head", 201024, 2304, 8),
                               ("draft Markov fold", 201024, 256, 1),
                               ("draft layer", 4608, 2304, 8)):
            weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.01
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            quantized = quantize_rows(weight, "int8")
            if name == "draft Markov fold":
                bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
                compare(name, lambda: torch.addmm(bias, x, weight.T),
                        lambda: gemv_q8(x, *quantized, bias=bias))
            else:
                compare(name, lambda: linear(x, weight), lambda: gemv_q8(x, *quantized))
            del weight, x, quantized
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
