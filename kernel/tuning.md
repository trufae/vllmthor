# Qwen4 tuning results on Jetson AGX Thor

The tests used the same Qwen4-35B-A3B-FP8 checkpoint, vLLM image, and BF16 KV
format as the [kernel archive](../README.md). Each test ran in isolation.

| Configuration | Short decode | Cached 64K decode | Mixed decode | Cold 64K TTFT | Min. available RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP-3, batch 4,096, 1M context | 41.9 tok/s | 37.9 tok/s | 9.6 tok/s | 21.36 s / 55.29 s | 2.1 GiB |
| MTP-2, batch 4,096, 1M context | 47.9 tok/s | 40.5 tok/s | 16.0 tok/s | 120.90 s / 16.17 s | 1.7 GiB |
| MTP-2, batch 8,192, 1M context | 49.6 tok/s | 43.4 tok/s | 16.3 tok/s | 73.22 s / 13.80 s | 1.6 GiB |
| 512K context and 28.21 GiB KV cache | 47.2 tok/s | 42.0 tok/s | 3.9 tok/s | 13.90 s / 13.81 s | 8.6 GiB |
| 512K, smaller cache, tuned MoE tiles | 49.9 tok/s | 46.2 tok/s | 16.8 tok/s | 13.76 s / 13.63 s | 12.3 GiB |
| 512K, smaller cache, `--qsa-fixes` bundle | 50.2 tok/s | 50.6 tok/s | 16.9 tok/s | 20.90 s / 13.61 s | 9.8 GiB |

The first three configurations used a fixed 40.49 GiB KV cache. The last three
used MTP-2 and an 8,192-token scheduling budget. The patched bundle used stock
MoE tile settings and mounted the eight source files recorded in the
[override checksums](results/qsa-overrides.sha256), which cover QSA,
hyperconnection, PLE, and expert alignment. The short decode hashes matched
between the patched bundle and its matched stock arm for all three repeats.
Long-prompt hashes varied between unpatched configurations too. Answer
quality needs a separate evaluation. The later
`_hc_down_silu_mma.py` override is outside the tested eight-file snapshot.

Short decode is the median of three 256-token requests. The long tests use a
64,000-token body. The two cold requests use different prefixes and each warm
request repeats the preceding prompt. Mixed decode measures a 384-token
stream while another request prefills a cold long prompt. The patched bundle
ran two mixed repeats and the other configurations ran one. Some cold
requests paid for Triton compilation, which is why the table gives both
samples. MTP-1 exited during startup and has no throughput measurement.

The [FP8 expert sweep](results/moe-results.json) tested 11 token counts with
256 experts, hidden width 2,048, intermediate width 512, and top-k 8. The
best validated tiles reduced the 32-token kernel time from 2,298 to
2,103 µs. During 35 seconds of live load the GPU ran at 1,575 MHz, peaked at
89.9°C, and showed no thermal clock limit or throttle alerts. The isolated
patched run peaked at 88.4°C. [Thermal readings](results/production-thermal.csv)

The board retained CUDA memory after some container exits. Reclaiming the
cached pages recovered about 80 GiB and made repeated starts possible.
The benchmark runs used pinned KV-cache reservations to avoid the startup
profiler’s dependency on concurrent unified-memory changes. [NVIDIA issue 5661165](https://docs.nvidia.com/jetson/archives/r38.4/ReleaseNotes/Jetson_Linux_Release_Notes_r38.4.pdf#page=11)

## Serving configuration

The restored server uses 512K context, MTP-2, a batch budget of 8,192 tokens, a
28.21 GiB KV cache, and the tuned expert tiles. It sustained **17.0 and
16.7 tok/s** in two mixed-load verification runs. Cold 64K prefill reached
its first token in **14.42 and 14.48 seconds**. The QSA bundle remains
available through the launcher's opt-in flag. [Serving settings](results/production-selection.json) · [Verification samples](results/production-mixed-recheck.json)

```bash
./run-qwen4.sh --thor-tuned
```

## Reproduce the benchmark

[bench_serve.py](bench_serve.py) measures streaming requests against a running
server. Use `--mixed-only --mixed-repeats 2` to check mixed serving with two
different cold prefixes. [tune_moe.py](tune_moe.py) runs the kernel sweep
inside the pinned image on an idle GPU. Full HTTP measurements are in
[results](results/).

## FP8 versus BF16

[bench_precision.py](bench_precision.py) compared both precisions on the same
Thor GPU while inference was idle. Each arm used the same synthetic weight
values and inputs. The BF16 expert arm expanded the FP8 weights once before
timing. The FP8 expert arm used the tuned tiles and timed activation
quantization with the expert GEMMs. The BF16 arm used vLLM’s default
unquantized tiles. Times are medians of CUDA graph replays.

| Routed-expert batch | FP8 | BF16 | BF16 time / FP8 time |
| ---: | ---: | ---: | ---: |
| 1 token | 118.9 µs | 223.4 µs | 1.88× |
| 3 tokens | 331.1 µs | 643.9 µs | 1.94× |
| 12 tokens | 1,085.3 µs | 2,175.6 µs | 2.00× |
| 128 tokens | 3,336.2 µs | 7,388.1 µs | 2.21× |
| 512 tokens | 3,676.9 µs | 7,891.3 µs | 2.15× |

The stock QSA indexer test combined paged scoring and top-k selection for
one request with three decode queries, matching MTP-2. Top-k selections agreed
for every checked row on the synthetic inputs.

| Context length | FP8 index cache | BF16 index cache |
| ---: | ---: | ---: |
| 4,096 tokens | 25.3 µs | 33.2 µs |
| 65,536 tokens | 43.5 µs | 44.6 µs |
| 262,144 tokens | 83.3 µs | 89.1 µs |

[Expert samples](results/precision-experts.json) · [QSA indexer samples](results/precision-indexer.json)

## Paired `--thor-fast` test

Both profiles used 512K context, MTP-2, an 8,192-token scheduling budget,
28.21 GiB of BF16 KV cache, and the same tuned expert tiles. `--thor-fast`
also loaded the [13-file Python override snapshot](results/thor-fast-overrides.sha256).
Each arm used fresh long-prefix tags and completed with zero unrelated output
tokens.

| Metric | `--thor-tuned` control | `--thor-fast` |
| --- | ---: | ---: |
| Short decode | 50.8 tok/s | 52.0 tok/s |
| Decode after cold 64K prefill | 44.9 tok/s | 51.3 tok/s |
| Decode after cached 64K prefill | 47.3 tok/s | 44.1 tok/s |
| Mixed decode | 17.2 tok/s | 17.3 tok/s |
| Cold 64K time to first token | 13.41 s | 13.42 s |
| Mixed decode p95 stream gap | 365 ms | 403 ms |

All three short output digests matched between arms. The tested long and
mixed prompts produced different digests. The measured changes apply to the
bundle as a whole. [Control samples](results/thor-tuned-control.json) ·
[Fast samples](results/thor-fast.json) · [Fast launch settings](results/thor-fast-settings.json)
