"""Compare the SM110 E4M3 attention reader with exactly dequantized BF16 storage."""

import json
import sys
from pathlib import Path

import torch
from vllm.models.inkling2.nvidia.ops.attention_sm90 import MODE_OUT_LSE, rel_attention


@torch.inference_mode()
def main():
    torch.manual_seed(1701)
    heads, kv_heads, dim, length, page = 8, 2, 128, 509, 16
    device = torch.device("cuda")
    blocks = (length + page - 1) // page
    table = torch.randperm(blocks, dtype=torch.int32, device=device)[None, :]
    seq = torch.tensor([length], dtype=torch.int32, device=device)
    # Preserve the real packed K/V storage strides for both inputs.
    packed = torch.randn(blocks, page, kv_heads, 2 * dim, device=device, dtype=torch.bfloat16)
    quantized = packed.to(torch.float8_e4m3fn)
    report = dict(device=torch.cuda.get_device_name(), seed=1701, sequence_length=length, cases=[])
    for queries in (1, 8, 96):
        q = torch.randn(queries, heads, dim, dtype=torch.bfloat16, device=device)
        rel = torch.randn(queries + 128, heads, 512, dtype=torch.bfloat16, device=device)
        offsets = torch.tensor([0, queries], dtype=torch.int32, device=device)
        for window in (0, 256):
            outputs = []
            for kv in (packed, quantized.to(torch.bfloat16), quantized):
                k, v = kv.split(dim, -1)
                out = torch.empty(queries, heads, dim, device=device)
                lse = torch.empty(heads, queries, device=device)
                rel_attention(q, k, v, out, lse, rel, block_table=table, cache_seqlens=seq,
                              cu_seqlens_q=offsets, max_query_len=queries, softmax_scale=dim**-0.5,
                              window=window, num_splits=1, mode=MODE_OUT_LSE)
                outputs.append((out, lse))
            control, dequantized, candidate = outputs
            equal = all(torch.equal(a, b) for a, b in zip(dequantized, candidate))
            report["cases"].append(dict(queries=queries, window=window, equal_dequantized=equal,
                                        output_max_abs=(control[0]-candidate[0]).abs().max().item(),
                                        lse_max_abs=(control[1]-candidate[1]).abs().max().item(),
                                        finite=all(torch.isfinite(t).all().item() for t in candidate)))
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
    if not all(c["equal_dequantized"] and c["finite"] for c in report["cases"]):
        raise SystemExit("Cached attention disagreed with dequantized reference")


if __name__ == "__main__":
    main()
