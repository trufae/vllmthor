"""Measure SM110 attention specialization, numerical agreement and warm replay on paired layouts."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter


def measure(cache):
    import torch
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import MODE_OUT_LSE, rel_attention

    torch.manual_seed(1701)
    device = torch.device("cuda")
    heads, kv_heads, dim, page, length = 8, 2, 128, 16, 509
    blocks = (length + page - 1) // page
    table = torch.randperm(blocks, dtype=torch.int32, device=device)[None, :]
    seq = torch.full((2,), length, dtype=torch.int32, device=device)
    packed = torch.randn(blocks, page, kv_heads, 2 * dim, dtype=torch.bfloat16, device=device)
    k, v = packed.split(dim, -1)
    rows = []
    with torch.inference_mode():
        for tokens in (15, 16):
            q = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=device)
            rel = torch.randn(tokens + 128, heads, 512, dtype=torch.bfloat16, device=device)
            offsets = torch.tensor([0, tokens], dtype=torch.int32, device=device)
            reference = None
            for offset in (0, 1):
                for stride in (16, 17):
                    lens = seq[offset:offset+1]
                    out = torch.empty(tokens, heads, dim, device=device)
                    lse = torch.empty(heads, stride, device=device)[:, :tokens]
                    out.fill_(float("nan"))
                    lse.fill_(float("nan"))
                    def invoke():
                        rel_attention(q, k, v, out, lse, rel, block_table=table, cache_seqlens=lens,
                                      cu_seqlens_q=offsets, max_query_len=tokens, softmax_scale=dim**-0.5,
                                      window=256, num_splits=1, mode=MODE_OUT_LSE)

                    before = set(cache.glob("*/_rel_attention_kernel.json"))
                    torch.cuda.synchronize()
                    start = perf_counter()
                    invoke()
                    torch.cuda.synchronize()
                    first_ms = (perf_counter() - start) * 1000
                    after = set(cache.glob("*/_rel_attention_kernel.json"))
                    if not after:
                        raise ValueError("The private cache did not record the attention kernel")
                    if not torch.isfinite(out).all() or not torch.isfinite(lse).all():
                        raise ValueError("An attention output or log-sum-exp was incomplete")
                    digests = [sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest() for t in (out, lse)]
                    if reference is not None and digests != reference:
                        raise ValueError(f"Layout changed attention values at {tokens} tokens")
                    reference = digests
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(32):
                            invoke()
                    graph.replay()
                    torch.cuda.synchronize()
                    samples = []
                    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    for _ in range(7):
                        begin.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        samples.append(round(begin.elapsed_time(end)*1000/32, 4))
                    rows.append(dict(tokens=tokens, seq_lens_address_mod16=lens.data_ptr() % 16, lse_stride=lse.stride(0),
                                     output_sha256=digests, new_specializations=sorted(p.parent.name for p in after-before),
                                     cache_entries=len(after), first_call_ms=round(first_ms, 3),
                                     graph_us_per_call=samples, median_graph_us=median(samples)))
    return dict(device=torch.cuda.get_device_name(), seed=1701, sequence_length=length, mode="out_lse",
                window=256, graph_calls=32, runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--compare", type=Path, help="Also verify all outputs against the stock image")
    args = p.parse_args()
    with TemporaryDirectory(prefix="light-attention-triton-") as tmp:
        os.environ["TRITON_CACHE_DIR"] = tmp
        result = measure(Path(tmp))
    if args.compare:
        stock = json.loads(args.compare.read_text())
        fields = ("tokens", "seq_lens_address_mod16", "lse_stride", "output_sha256")
        result["stock_source"] = args.compare.name
        result["matches_stock"] = all(all(a[k] == b[k] for k in fields)
                                      for a, b in zip(result["runs"], stock["runs"], strict=True))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if result.get("matches_stock") is False:
        raise SystemExit("Attention output disagrees with the stock image")
