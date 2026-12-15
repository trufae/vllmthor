#!/usr/bin/env python3
"""Verify and time the 61-part Qwen4 greedy reduction on CUDA."""

import torch
from triton.testing import do_bench_cudagraph

from vllm.v1.worker.gpu.sample.greedy_argmax import _argmax_finish


def main():
    torch.manual_seed(42)
    rows, parts = 64, 61
    values = torch.randn((rows, parts), device="cuda")
    indices = torch.arange(rows * parts, dtype=torch.int32, device="cuda")
    indices = indices.reshape(rows, parts)
    out = torch.empty(rows, dtype=torch.int64, device="cuda")

    values[0].fill_(float("-inf"))
    values[1].fill_(-1)
    values[1, 0] = -0.0
    values[1, 60] = +0.0
    values[2, 1] = values[2, 32] = float("inf")
    values[3].fill_(-100)
    values[3, 60] = -2
    values[4].fill_(-1)
    zero = torch.zeros((), device="cuda")
    values[4, 17] = torch.nextafter(zero, torch.ones_like(zero))
    values[4, 32] = 0

    def run(v, i, o):
        return _argmax_finish[(v.shape[0],)](v, i, o, parts, 64, num_warps=1)

    kernel = run(values, indices, out)
    expected = indices.gather(1, values.argmax(1, keepdim=True)).flatten().long()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    print(f"{rows} rows matched. Registers per thread = {kernel.n_regs}.")
    for count in (1, 3, 8, 64):
        v, i, o = values[:count], indices[:count], out[:count]
        milliseconds = do_bench_cudagraph(lambda: run(v, i, o), rep=300)
        print(f"{count:>2} rows    {1000 * milliseconds:.3f} µs")


if __name__ == "__main__":
    main()
