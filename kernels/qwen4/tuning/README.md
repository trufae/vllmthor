# Qwen4 tuning results on Jetson AGX Thor

For `run-qwen4-good.sh`, see [local NVFP4 results](#local-512k-performance-on-thor).

## Earlier FP8 and MTP tests

The following tests used the same Qwen4-35B-A3B-FP8 checkpoint, vLLM image, and BF16 KV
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

Use `--short-only --decode-prompt code.txt --decode-prompt prose.txt` to
compare single-stream decode on two prompt files. Each prompt gets a separate
median for decode and end-to-end output throughput, completion digests, and
draft acceptance when the server exposes the counters. Use the same files,
sampling settings, and repeat count for each server.

## DFlash2 on Thor

The tightest published vLLM comparison on the same board used Mjolnir's
Qwen4 branch with full decode graphs, the n-gram table in GPU memory,
small-batch hyperconnection kernels, and RadixArk DFlash2 at depth seven.
FP8 measured 65.2 tok/s at short context and 69.5 at 32K. RadixArk NVFP4
measured 74.9 and 83.7 tok/s respectively, and 197.7 tok/s total across four
short-context requests. The FP8 recipe scored 82.1 on its hard tool-call
benchmark, versus 80.4 for NVFP4. [Mjolnir PR #92](https://github.com/GoBrrr-ai/mjolnir/pull/92)

Build the image from the benchmarked branch. The November 30 published image
predates Qwen4 support. The PR supplies the Qwen4-specific DFlash2 feature taps,
QSA cache changes, and FlashInfer graph fixes.

```bash
mjolnir_dir="$HOME/.cache/vllmqwen/mjolnir"
git clone --branch feat/qwen4-35b-a3b --single-branch https://github.com/pastoriomarco/mjolnir.git "$mjolnir_dir"
git -C "$mjolnir_dir" checkout --detach 7a433c07de7cb54ed60aab3e7c2e9c26a0fbac05
docker build -f "$mjolnir_dir/docker/vllm-thor/Dockerfile" \
  -t vllmqwen-mjolnir:qwen4-pr92 "$mjolnir_dir"
```

Populate the existing Hugging Face cache when a pinned snapshot is missing.
The FP8 launch needs these two snapshots.

```bash
uvx --from huggingface-hub hf download Qwen/Qwen4-35B-A3B-FP8 --revision 4d35041fcd017a5608bd83bb65388757919d029c
uvx --from huggingface-hub hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
QWEN4_MJOLNIR_DIR="$mjolnir_dir" ./run-qwen4.sh --thor-dflash2
```

Both modes use the upstream recipe's tokenizer and
the local Hugging Face cache. vLLM uses that cache for its weight-loading
lock, even when it runs offline. For a single-request benchmark, set
`MAX_CONCURRENT_REQUESTS=1` and `MAX_MODEL_LEN=40960`.
On a Thor with a CUDA 13.0 driver, set `QWEN4_CUDA_COMPAT=1` to allow the
CUDA 13.2 image to use minor-version compatibility.

### Run the four-request NVFP4 benchmark

The published 197.7 tok/s is the mean total decode rate for four concurrent
requests with no prior context. The same test averaged 53.5 tok/s per request.
The NVFP4 snapshot requires about 43.7 GiB of disk space. It shares the
DFlash2 draft and Docker image with FP8. Download the weights first, then
stop any existing model server before starting this one.

```bash
uvx --from huggingface-hub hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
uvx --from huggingface-hub hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
```

```bash
QWEN4_CUDA_COMPAT=1 MAX_CONCURRENT_REQUESTS=4 ./run-qwen4.sh --thor-dflash2-nvfp4
```

In another terminal, wait for the API to become ready. Use the local
`tokenizer-compat` directory to count tokens. Compare the total `tg128`
throughput over six runs with Mjolnir's result. The launcher explicitly
disables FlashInfer autotuning for NVFP4 because this vLLM build ignored
the YAML setting in the FP8 run.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
tok="$HOME/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7/tokenizer-compat"
uvx llama-benchy@0.4.0 --base-url http://127.0.0.1:8000/v1 --model qwen4 \
  --tokenizer "$tok" --pp 2048 --tg 128 --depth 0 --concurrency 4 \
  --runs 6 --latency-mode generation --no-cache --exact-tg
```

The earlier local llama-benchy run used FP8. With that checkpoint's tokenizer, a 40,960-token
limit, 4,096 batched tokens and one slot, llama-benchy averaged
[45.6 tok/s over six runs](results/dec15-benchy-fp8-c1.json) at concurrency
one. The greedy completion tests below use different prompts and sampling.

### Local 512K performance on Thor

`./run-qwen4-good.sh` uses the balanced profile. Set
`QWEN4_DFLASH_TUNING=batch` for several concurrent sampling requests or
`QWEN4_DFLASH_TUNING=stock` to restore the original NVFP4 recipe.
The direct `./run-qwen4.sh --thor-dflash2-nvfp4` command still defaults to
stock. The server must restart to change profiles.

We tested the same NVFP4 checkpoint and PR #92 image on Jetson AGX Thor in
MAXN mode with four slots, a 524,288-token limit, a budget of 8,192 batched
tokens, and FP8 KV. Each row used a fresh server. The first three columns are
mean **total** decode tokens/s for six llama-benchy 0.4.0 runs after warmup,
using 2,048 prompt tokens, 128 generated tokens, depth zero, no cache and
`--exact-tg`. The client used seed 42 for prompt offsets and UUID suffixes.
Server sampling remained stochastic. The remaining columns are median
single-request greedy decode tokens/s for three 256-token completions per
prompt. Python asks for a streaming merge, prose for a database migration
guide, and JSONL for repeated event records.

| Profile | C1 | C2 | C4 | Python | Prose | JSONL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock, K=7 | 55.1 | 92.6 | 147.9 | 96.8 | 56.7 | 161.5 |
| Head and indexer changes, K=7 | 74.6 | 113.7 | 163.1 | 115.7 | 57.8 | 180.1 |
| Head and indexer changes, K=3 | 70.5 | 109.6 | 175.2 | 92.4 | 69.6 | 115.8 |
| Balanced, K=7 | 71.8 | 113.2 | 168.7 | 128.6 | 68.5 | 186.9 |
| Batch, K=3 | 72.3 | 105.9 | 180.1 | 98.8 | 67.6 | 114.8 |

[Serving samples and profile summaries](results/dec15-thor-serving.json)
include both per-request and aggregate means. At four requests, stock averaged
40.8 tokens/s per request, balanced 46.3 and batch 48.4. The JSON keys in
table order are `stock`, `tuned`, `k3`, `side7` and `side3`. The intermediate profiles
show the effects of changing draft depth before adding the FP8 matrix
kernels. Sampling variance is substantial, and some differences between
tuned rows are smaller than the run-to-run standard deviations. The published
197.7 tokens/s result uses a separate run and a 256K recipe. The tests here
measure short prompts on a 512K server. Only the indexer microbenchmark
exercised a full 512K context.

All tested servers passed an automatic stock-lookup tool call and exact
retrieval of a code from a 36,144-token input with a JSON schema. JSONL
output hashes matched. Python and prose hashes varied even across repeated
stock requests. In six additional short cases, the batch profile excluded
the requested stop IDs throughout the minimum generation length. These
checks cover specific behaviors and cannot establish
overall quality parity.

#### What changes in the container

[thor_dflash2.py](thor_dflash2.py) checks the source hashes before applying
the changes in the disposable container. An unknown source revision keeps
the original recipe and logs a warning. The base image, checkout and model
files stay unchanged. These are targeted ports to the current kernels.
The original PTX hook remains off.

- **DFlash2 candidate selection** uses a BF16 batched matrix multiply to
  rescore the 32 FP8 candidates. The original FP32 rescore failed 8 of 35
  K=7 probes. The BF16 variant passed every probe at K=7 and K=3 with zero
  score difference on shared IDs. Top-16 ID overlap was at least 96.87%.
  The original startup accuracy checks and rejection sampler remain active.
  At seven rows, the projection and top-k took 2.26 ms versus 6.07 ms for
  the full BF16 fallback.
- **Target head** keeps the stop-token processor active for `min_tokens`.
  It extends the screened width by the number of possible exclusions, so
  top-20 sampling with two stop IDs screens at least 22 logits. Other
  processors, structured outputs, logprobs and unsupported widths retain the
  full projection. A stress test masked the highest-scoring tokens. No true
  top-k entry was screened out. Ten of 30,600 sorted scores differed from
  full projection, all at width 32. The new masked path caps the width at
  22. The original unmasked width limit is unchanged.
- **Sparse attention** reuses the bounded tile loop with a budget of 512
  Triton programs shared across active requests. At four requests and 8K
  context, K=7 selection fell from 53.33 to 38.55 µs. At 512K the two stock
  K=3 replays took 733 and 756 µs, versus 752 µs for the bounded grid.
  The GPU tests matched all visible scores and the sorted selected scores.
  Stock top-k itself varies in order. With 513 visible groups for 512 slots,
  tied scores sometimes change membership, including between stock runs.
- **Side projections and shared experts** extend Mjolnir's small-batch
  Triton matrix kernels to 160 projections across 40 layers. Tile choices
  depend on the weight shape and number of rows. Most projections revert
  to CUTLASS above 16 rows. The FP8 formats are unchanged. Accumulation
  order can change BF16 rounding.

The [kernel results](results/dec15-thor-kernels.json) include an additional
four-request CUDA profile of the intermediate K=7 profile using 48 generated
tokens per request. NVFP4 experts accounted for 34.45% of summed GPU kernel
time and GDN decode for 7.4%. Kernel durations can overlap. Profiling ran
separately from throughput measurements.

### Audit the running NVFP4 server

Run `./run-qwen4-good.sh --audit` while serving traffic. It uses container
metadata, file hashes, filtered log entries, compiler cache files and
`/metrics`. It submits no prompts and makes no GPU calls. For JSON, run
`python3 -B kernels/qwen4/tuning/audit_dflash2.py`. Use `--url` with the
server root URL if the API is bound to a specific interface.

The [December 15 stock snapshot](results/dec15-nvfp4-audit.json) covers the four-slot
NVFP4 server started with 262,144 tokens per request before the tuning work.
The launcher now defaults to 524,288. Look for the requested profile, four
`Qwen4 Thor tuning applied` entries, the candidate self-check and the actual
K in the adaptive verification line. The legacy match counters can stay at
zero while the new kernels are active.

| Local work | Evidence from the running Mjolnir image |
| --- | --- |
| [Qwen4 Light](../../../kernel/qwen4-light/) | The archive has 59 PTX files. The shared cache contains 15 of its 20 Triton kernel names. Warmup and prior runs contribute entries. A name match cannot establish what ran on a request. |
| [Greedy PTX](../overrides/greedy/) | The one edited specialization needs the 61-part `_argmax_finish` reduction. The launcher omits the hook and no cache key matched. |
| [Python overrides](../../../kernel/fixes/) | All 13 corresponding files in the image have different hashes. DFlash2 starts Docker directly and bypasses the override mounts in `run.sh`. |
| Expert, GDN and embedding work | Startup selected FlashInfer CuTe DSL NVFP4 experts, CUDA GDN speculative decode and an FP8 n-gram table on the GPU. The previous FP8 expert tiles, Triton GDN patch and pinned-host lookup target other paths. |
| Hyperconnections | Mjolnir selected its small-batch FP8 kernels for 81 down and 81 up projections. |
| Sparse attention | The main QSA KV cache uses FP8. The paged decode indexer uses BF16 compressed keys. The bounded scoring loop remains applicable. |

**Draft projection.** Although the recipe requests an FP8 shortlist, the
DFlash2 self-check logged 0.984 top-16 overlap and a maximum shared-score
difference of 0.125. The image requires overlap above 0.95 and a difference
below 0.05. It retained the full BF16 projection over a 248,320 by 2,048
weight matrix (1.017 GB). The new profiles use the batched BF16 rescore.
The probe below compares it with a second BF16 method and the image's FP32
rescore at the existing thresholds.

**Target projection.** The target FP8 screen initialized independently.
It supports eligible greedy and limited top-k batches. Sampling options,
logits processors and structured output can force full projection. To see the
actual split and fallback reasons, enable Mjolnir's counters at the next
planned restart. The first command replaces the current server.

```bash
QWEN4EXP_LM_HEAD_SCREEN_STATS=30 ./run-qwen4-good.sh
# In another terminal during traffic
docker logs --tail 500 qwen4-vllm 2>&1 | grep -F '[screened-head] stats'
```

**Draft length.** Across 62,125 drafts the server accepted 1.334 of seven
proposals on average. Positions 5–7 contributed 0.101 tokens per draft.
Assuming one bonus token and unchanged acceptance for positions 1–4, a
four-token draft would have to cut average step time by more than 4.33% to
break even. The checkpoint specifies an eight-token block. The image derives
the convolution width from the configured draft count and already masks
some verification work with adaptive verification. The batch profile tests three proposals. Its JSONL results illustrate the
cost of cutting the draft on highly predictable text.

### Isolated DFlash2 tests

[bench_dflash2.py](bench_dflash2.py) builds a temporary copy of the exact
image's QSA indexer and changes only the decode scoring grid and loop.
The SHA-256 guard rejects a changed upstream file. The stock grid uses
1,026 scoring programs per request at 256K and 2,052 at 512K with 304
compressed keys per page. At 8,192 visible tokens only 32 tiles score keys.
The other programs read the length and return. A bounded grid gives each
program more tiles at long context, which may cost throughput there.

The CPU check below compared 1,726,376 visible scores exactly across five
cases including the 2,048-token boundary, a five-query block, 256K and
mixed requests up to 512K. Both variants compiled offline for SM110a with
two warps and 26,624 bytes of shared memory at both limits. At 256K the
eight-query stock PTX matched the cached version after excluding the PTX
version directive. The CPU check stops before CUDA top-k.

```bash
docker run --rm --pull=never --runtime=runc --network=none --cpus=2 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/kernels/qwen4/tuning:/bench:ro" --entrypoint python3 \
  vllmqwen-mjolnir:qwen4-pr92 -B /bench/check_dflash2.py
```

Reserve an idle GPU for the next command. It uses the pinned target's
output weights and synthetic inputs, separate caches and CUDA graph replays.
It leaves the server running. Check for zero running and waiting requests
before starting and unchanged generation counters afterwards. The draft
probe times all variants, including those that fail accuracy checks. The
QSA probe checks live scores and selected score multisets, and records ID
differences against stock and a second stock replay. Pass `--depth 3` for
the batch shapes or `--component screen` for the masked top-k stress test.
These timings cover individual operations only.

```bash
out=$(mktemp -d)
weights="${HF_CACHE:-$HOME/.cache/huggingface}/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4"
docker run --rm --pull=never --runtime=nvidia --network=none --shm-size=256m \
  -e 'NVIDIA_REQUIRE_CUDA=cuda>=13.0' -e OMP_NUM_THREADS=2 -e MAX_JOBS=3 \
  -e VLLM_TRITON_USE_TD=1 -e CUTE_DSL_ARCH=sm_110a -e HF_HUB_OFFLINE=1 \
  -v "$weights:/weights:ro" -v "$PWD/kernels/qwen4/tuning:/bench:ro" \
  -v "$out:/out" --entrypoint python3 vllmqwen-mjolnir:qwen4-pr92 \
  -u /bench/bench_dflash2.py --out /out/probe.json \
  --snapshot /weights/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7
echo "$out/probe.json"
```

### December 15 single-stream measurements

Each cell is the median decode rate over three 256-token greedy completions
with one slot and a 40,960-token context limit. Both MTP arms used the
December 7 FP8 draft update, tuned MoE tiles, BF16 KV, and FP32 recurrent state.

| Backend | Python | Prose | JSONL |
| --- | ---: | ---: | ---: |
| Qwen4 image, MTP-2 | 44.1 tok/s | 40.7 tok/s | 47.3 tok/s |
| Qwen4 image, MTP-2, `--thor-fast` kernels, device n-gram table, greedy PTX | 44.1 tok/s | 39.6 tok/s | 47.3 tok/s |
| Mjolnir FP8, RadixArk DFlash2 K=7 | 83.9 tok/s | 91.8 tok/s | 109.0 tok/s |

The local override bundle produced the same JSONL output as the control.
Python and prose had different output digests. Both arms were repeatable
internally on all three prompts. The PTX reduction passed its separate
exact-index checks. The full bundle showed no decode gain on this suite.

The DFlash2 run accepted 3.64, 4.86, and 6.88 of seven proposals per draft
on the three prompts, respectively. End-to-end rates including the first
token were 80.4, 84.4, and 101.6 tok/s. The run used the Mjolnir recipe's FP8
KV and BF16 recurrent state. Python and prose differed from the MTP control
at greedy sampling. The JSONL output matched and an automatic tool call
returned the expected function name and arguments.

On one 32,768-token prompt the first token took 8.16–8.26 s cold and
0.26–0.28 s with a cached prefix across three runs per condition. Decode
reached 59.7–67.3 tok/s cold and 62.3–67.7 tok/s cached. The long
responses differed across repeated greedy requests in both conditions.
In a separate retrieval check, raw completion found the code and added
extra text. Schema-constrained chat returned the exact code from 36,144 input tokens.
[Local request samples and prompts](results/dec15-short-decode.json)

## Exact greedy PTX reduction

The optional [greedy PTX replacement](../overrides/greedy/) uses hardware warp
reductions for the maximum and for the lowest winning index. It matches one
archived SM110 specialization with 61 partial maxima. The partial kernel
normalizes NaNs to negative infinity. The final reduction handles masked
parts and preserves the lowest-index tie rule, including ties at signed zero.
Use it with the original Qwen4 image and the existing Python overrides.

```bash
QWEN4_PTX_OVERRIDES=./kernels/qwen4/overrides/greedy ./run-qwen4.sh --thor-fast
```

Run [bench_greedy.py](bench_greedy.py) inside the same image with the
`kernel/fixes` greedy sampler mounted as in `--thor-fast`. Compare a run
with the PTX hook enabled to one without it. The hook logs the matched
specialization. The microbenchmark checks emitted token indices exactly.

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
