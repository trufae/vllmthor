"""Check all six DSpark row copies against PyTorch and time sparse updates on Thor."""

import _light_path

import argparse
import json
from pathlib import Path
import statistics

import torch
from experiments.runtime.kernels.vocab_rows import ShortlistRowCopy


@torch.inference_mode()
def trial(device, rows, width, rank):
    generator = torch.Generator().manual_seed(1289)
    def data(shape, dtype):
        return torch.randint(-99, 100, shape, generator=generator).to(device=device, dtype=dtype)

    full = [data((rows, width), torch.int8), data((rows,), torch.float32),
            data((rows, rank), torch.int8), data((rows,), torch.float32),
            data((rows,), torch.bfloat16), data((rows, rank), torch.bfloat16)]
    local = [row[:rows // 2].clone() for row in full]
    ids = torch.arange(rows // 2, device=device)
    reports = []
    for count in (1, 4, 16, 64):
        positions = torch.randperm(rows // 2, generator=generator)[:count].to(device)
        tokens = torch.randint(rows // 2, rows, (count,), generator=generator).to(device)
        expected = ids.clone()
        expected[positions] = tokens

        def torch_copy():
            for source, destination in zip(full, local, strict=True):
                destination.index_copy_(0, positions, source.index_select(0, tokens))
            ids.index_copy_(0, positions, tokens)

        for block in (None, 128, 256):
            if block:
                fused = ShortlistRowCopy(full, local, block)
                def copy():
                    fused(positions, tokens, ids)
            else:
                copy = torch_copy
            # Poison the destination so every variant has to write the correct rows.
            for tensor in local:
                tensor.index_fill_(0, positions, 0)
            ids.index_fill_(0, positions, 0)
            copy()
            assert torch.equal(ids, expected)
            assert all(torch.equal(t, s.index_select(0, ids)) for s, t in zip(full, local, strict=True))
            record = dict(rows_changed=count, implementation=f"fused-{block}" if block else "torch",
                          all_rows_match=True)
            if device == "cuda":
                samples = []
                for _ in range(9):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(32):
                        copy()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000 / 32)
                record["grouped_us"] = samples
                record["median_us"] = statistics.median(samples)
            reports.append(record)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interpreter", action="store_true",
                        help="Run with TRITON_INTERPRET=1 on CPU for a correctness check")
    args = parser.parse_args()
    device = "cpu" if args.interpreter else "cuda"
    width, rank = (273, 59) if args.interpreter else (2304, 256)
    report = dict(device="CPU interpreter" if args.interpreter else torch.cuda.get_device_name(),
                  width=width, rank=rank, trials=trial(device, 512 if args.interpreter else 8192, width, rank))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
