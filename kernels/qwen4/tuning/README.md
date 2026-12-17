# Qwen4 tuning results on Jetson AGX Thor

For `run-qwen4-good.sh`, start with the [Thor tuning lessons](THOR_LESSONS.md)
and [local NVFP4 results](#local-512k-performance-on-thor).
The [memory and timing breakdown](THOR_MEMORY.md) separates draft weight
traffic, resident memory and synchronization costs on Thor.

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

`./run-qwen4-good.sh` uses the full model with the
[Latin draft](#latin-draft-on-thor) and a 32 GiB KV cache at 512K.
See the [comparison with text-only Exuo](../exuo/TRIALS.md) for newer measurements.
Set `QWEN4_DFLASH_TUNING=balanced` to restore the previous default,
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
| Previous Latin, K=7 | 79.3 | 116.8 | 159.5 | 133.9 | 62.9 | 209.3 |
| Compact, K=7, restricted target | 82.1 | 117.5 | 191.2 | 187.0 | 90.5 | 254.6 |

The [updated Latin default](THOR_MEMORY.md#editing-long-prompts) measured
92.0, 136.6 and 181.1 total tokens/s at C1, C2 and C4 with the same client
seed. That section includes a second comparison and the 100K edit results.
The [follow-up runs](results/dec15-thor-followup.json) include the last
two rows. For compact, four-request totals ranged from 182.9 to 204.8
tokens/s. One-request standard deviations were 4.4 for Latin and 10.5
for compact. The difference between their single-request means is small
relative to that spread. Compact changes the output distribution. Greedy
Python and prose completions also varied between runs. On a separate
seven-prompt mix compact delivered 84.7 pooled tok/s and Latin 85.7.
See the [long-context measurements](THOR_MEMORY.md#long-context-profiling)
for large requests and [GPU bottlenecks](THOR_MEMORY.md#current-bottlenecks)
for the kernel breakdown.

[Serving samples and profile summaries](results/dec15-thor-serving.json)
include both per-request and aggregate means. At four requests, stock averaged
40.8 tokens/s per request, balanced 46.3 and batch 48.4. The JSON keys in
table order are `stock`, `tuned`, `k3`, `side7` and `side3`. The intermediate profiles
show the effects of changing draft depth before adding the FP8 matrix
kernels. Sampling variance is substantial, and some differences between
tuned rows are smaller than the run-to-run standard deviations. The published
197.7 tokens/s result uses a separate run and a 256K recipe. The tests here
measure short prompts on a 512K server. The indexer and draft attention probes exercise positions up to 512K
using synthetic inputs.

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
The original PTX hook remains off. The Latin profile also installs
[the long-prompt changes](THOR_MEMORY.md#what-changes-on-the-gpu).
See the [audit examples](THOR_LESSONS.md#check-a-running-server) to
distinguish the requested profile from the kernels that initialized.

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

### Latin draft on Thor

The default launcher includes [long-prompt optimizations](THOR_MEMORY.md#editing-long-prompts)
on the pinned NVFP4 image. `QWEN4_THOR_LONG=0 ./run-qwen4-good.sh --original`
keeps the Latin draft and switches off the new cache and kernel changes
for an A/B test. The other tuning profiles retain their previous behavior.

```bash
./run-qwen4-good.sh --original
```

See [where Latin saves memory](THOR_MEMORY.md#where-latin-saves-memory)
for the byte counts, CUDA trace measurements and proposed follow-up tests.

With `--original`, the `latin` profile uses seven DFlash2 proposals. It
keeps the NVFP4 target, its full input and output vocabulary, KV and recurrent
state precision, and rejection sampler. Both adaptive verification cutoffs
are 0.03. This allows more positions to be checked when the draft is less
confident. [thor_latin.py](thor_latin.py) builds a 98,304-ID list from
the pinned tokenizer at startup. It keeps all raw bytes, special tokens,
Latin merges through U+024F, general punctuation, and the first ASCII
merges by BPE rank. It excludes Chinese character merges from proposal search.
The target can still read and emit any original token. The filter also omits
rare ASCII merges and other scripts, so acceptance can fall on those inputs.

The five draft MLPs keep their BF16 weights and add FP8 copies of both
projections. At up to 32 rows, Mjolnir's block FP8 kernel uses 128×128 weight
scales and quantizes each activation row in groups of 128. Larger batches
use the original method. No new checkpoint or persistent vocabulary file is
needed. Changed proposals and rounding can change generated text. Use
`QWEN4_DFLASH_TUNING=balanced ./run-qwen4-good.sh` for the previous default.

The five draft attention layers now use `TRITON_ATTN` with tensor descriptors
off. This removes a per-step CPU wait for sequence lengths. Draft KV stays
BF16 and the target keeps QSA. [thor_verify.py](thor_verify.py) computes
the adaptive verification width for each request in one GPU kernel. It
uses the realized candidate probabilities, the request's temperature and
the same 0.03 cutoffs. The original implementation handles sharded draft
caches and other shapes. Target verification and rejection still run.

| Set `QWEN4_DFLASH_TUNING` to | Draft | Target screen | Draft attention |
| --- | --- | --- | --- |
| `latin` (default) | 98,304 IDs, FP8 MLP | Full | Triton |
| `compact` (experimental) | 140,360 IDs, FP8 MLP | 140,360 IDs on eligible batches | Triton |
| `wide` | All IDs, FP8 MLP | Full | FlashInfer |
| `balanced` | All IDs, BF16 MLP | Full | FlashInfer |
| `batch` | Balanced with three proposals | Full | FlashInfer |
| `stock` | Unmodified Mjolnir recipe | Full | FlashInfer |

Use `wide` to isolate the FP8 MLP change from balanced. For an explicit
speed versus quality experiment, start with
`QWEN4_DFLASH_TUNING=compact ./run-qwen4-good.sh`. This also reduces the
target output matrix used in greedy and ordinary top-k sampling. The
[compact projection](THOR_MEMORY.md#compact-output-projection) changes
the target distribution, including on English text. Input tokenization
stays intact. The optimization cannot enforce a language policy.

Check `./run-qwen4-good.sh --audit` for `vt shortlist 98304 x 2048` and
`FP8 draft MLP enabled for 10 projections`. The VT startup probe draws from
the original vocabulary, including excluded IDs. Its overlap metric measures
candidate overlap on those probes. It cannot measure answer quality.

To time seven single-request workloads on an otherwise idle server, run

```bash
python3 -B kernels/qwen4/tuning/bench_draft.py --out /tmp/qwen4-stream.json
```

The client warms the model, shuffles prompts, and collects decode timing,
first-token latency, output hashes and draft counters. It aborts on detected
competing traffic. With a separate profiler-enabled test server, `--profile`
captures two more 48-token requests after timing. The normal launcher keeps
profiling disabled. To check the actual draft weights on an idle GPU, stop
the server first and run

```bash
docker run --rm --pull=never --runtime nvidia --network=none \
  -e 'NVIDIA_REQUIRE_CUDA=cuda>=13.0' -e HF_HUB_CACHE=/weights -e HF_HUB_OFFLINE=1 \
  -v "$HOME/.cache/huggingface/hub:/weights:ro" \
  -v "$PWD/kernels/qwen4/tuning:/bench:ro" --entrypoint python3 \
  vllmqwen-mjolnir:qwen4-pr92 -B /bench/check_latin.py
```

On the real draft weights, the worst relative L2 output error over 40 FP8
projection checks was 3.74% against BF16 on random inputs. All ten BF16
fallbacks matched exactly. These are projection checks, separate from the
answer tests below.

To test the fused policy, paged draft attention and compact target with
the installed weights, repeat the Docker command above with
`/bench/check_compact.py` in place of `/bench/check_latin.py`.

#### Draft profiling on December 15

The following comparisons predate Triton draft attention and fused
verification. See the [follow-up trials](THOR_MEMORY.md#follow-up-trials)
for the current launcher.

[Profile summaries and measured runs](results/dec15-thor-draft.json) use
the same NVFP4 target, four slots, K=7 and 512K limit. The seven-workload
comparison uses three 192-token requests per prompt. Python, PostgreSQL
prose and JSON records are greedy. Debugging, Spanish prose, a cache
explanation and an 8,192-token event log use temperature 1, top-k 20,
top-p 0.95 and seeds 911–913. Decode rate divides the total tokens after
the first token by total first-to-last-token time. Step time divides that
time by the server's draft count. The first balanced and 65K trials
also interleaved a Chinese prompt that is excluded from all these figures.
The 65K trial kept 65,536 low-ranked and control IDs with BF16 draft MLPs.
Different outputs and request order make these timing estimates noisy.

In separate CUDA traces of 48-token JSONL requests, the ten draft MLP
matrix multiplies per step fell from a median 2.22 to 1.08 ms. The draft
vocabulary scan fell from 2.07 to 0.82 ms. These timings compare balanced
to the earlier Latin profile and exclude the split-K
reduction and selection overhead. The baseline trace spent 37.6% of summed
kernel time on routed experts and 24.2% on the skinny FP8 projections.
The corresponding shares on the 8K event log were 22.7% and 25.8%.
The baseline and Latin runs produced identical 192-token JSONL sequences.
Less predictable tasks can lose enough accepted proposals to offset the
kernel savings.

A separate full-vocabulary sweep held K=7 and the target fixed. It shuffled
four pairs of Mjolnir adaptive verification cutoffs within each prompt and
seed, using 160 output tokens for 84 requests. Lower cutoffs retain more
candidate positions for verification and can increase work per step.
The original 0.3 greedy and 0.1 sampled settings gave 76.6 tok/s. The best
pair in that sweep, 0.03 and 0.01, gave 81.4 tok/s. It won 13 of 21 pairs.
For a follow-up we used the best greedy and sampled cutoffs separately,
both 0.03, with the Latin draft. This sweep did not change production
verification settings for balanced or batch.

| Draft | All | Python | Debug | Prose | JSONL | Spanish | Cache | Log (8K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced, first pass | 74.7 | 106.2 | 61.5 | 58.5 | 180.6 | 66.9 | 59.5 | 73.3 |
| Balanced, repeat | 79.5 | 105.1 | 64.8 | 66.6 | 182.4 | 60.8 | 76.4 | 76.7 |
| Lowest ranks, 65K | 78.2 | 105.0 | 64.3 | 69.6 | 183.5 | 63.1 | 65.2 | 74.5 |
| Latin, original cutoffs | 79.2 | 93.9 | 59.8 | 78.4 | 185.6 | 58.8 | 78.3 | 76.7 |
| Latin, both cutoffs 0.03 | 77.4 | 125.1 | 60.2 | 54.2 | 186.0 | 62.8 | 73.1 | 80.8 |

The first three numeric columns below use the six-run llama-benchy setup above.
The other three use the separate 256-token greedy prompts from that test.
The balanced row comes from the earlier run on this board.

| Draft | C1 | C2 | C4 | Python | Prose | JSONL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced | 71.8 | 113.2 | 168.7 | 128.6 | 68.5 | 186.9 |
| Latin, original cutoffs | 72.4 | 106.2 | 167.3 | 113.6 | 60.5 | 178.6 |
| Latin, both cutoffs 0.03 | 71.6 | 103.9 | 176.7 | 123.3 | 70.1 | 211.1 |

The earlier Latin draft with both cutoffs at 0.03 had the best four-request
throughput of the two Latin variants and the faster Python runs. Standard
single-request performance was within the observed variation of balanced.
The 211.1 tok/s result applies to predictable JSONL with identical output
hashes, and the 192-token JSONL test showed a much smaller improvement.

Both Latin configurations passed the automatic SKU tool call, schema-based
retrieval at 36,144 input tokens, and six minimum-length masking checks.

With thinking disabled and temperature zero, balanced matched 7 of 8
short English, Spanish and Python answers exactly. The Latin draft with
original cutoffs matched 6 of 8. Latin with 0.03 cutoffs matched 5 of 8.
Balanced got the set size wrong and Latin with 0.03 cutoffs got the slice
wrong. The latter also added extra text to the correct set size and ID.
The JSON includes these prompts, expected answers and up to 60 characters
of each reply. This small check cannot establish general quality parity.
Keep balanced for exact-format tasks and validate against your own prompts
before relying on the shortlist. The next section repeats the
comparison with a larger output budget and thinking enabled.

### Chat quality and reasoning effort

The pinned chat template defaults to high reasoning effort. The launcher
leaves this setting up to each chat request. The earlier speed tests use
raw completions or explicitly disable thinking for short answers. To try
low effort on a running server, send this chat request.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 17 times 23 plus 6?"}],"temperature":0,"max_tokens":1536,"chat_template_kwargs":{"reasoning_effort":"low"}}'
```

Omit the `chat_template_kwargs` field for the template default. Check whether
your client sends `enable_thinking: false` if you see unexpectedly short
answers. To test the running API without changing its configuration, run
`./run-qwen4-good.sh --quality`. This sends 48 requests sequentially.

[check_answers.py](check_answers.py) runs 16 short English, Spanish and
Python questions once per setting at temperature zero with a 1,536-token
allowance for each. It compares the final answer after trimming whitespace.
Extra Markdown or explanations count as misses. The client discards the
separate reasoning field. Add `--out /tmp/answers.json` when running the
Python script directly to save timings and up to 120 characters per answer.
The [local results](results/dec15-thor-answers.json) include model-generated
tokens and full response time. Reasoning tokens count against the output
budget. The three profiles share the same NVFP4 target and tokenizer.


Here are exact matches and median wall time per request. Each mode used
the same prompts in the same order, so later runs may benefit from cached
prompt prefixes.

| Profile | Off | Default high | Low |
| --- | ---: | ---: | ---: |
| Stock | 10/16, 0.18 s | 14/16, 0.57 s | 14/16, 0.41 s |
| Balanced | 10/16, 0.18 s | 13/16, 0.77 s | 15/16, 0.42 s |
| Latin with FlashInfer | 9/16, 0.20 s | 14/16, 0.71 s | 16/16, 0.42 s |

Stock made arithmetic and slicing mistakes with thinking off. Its two
default-mode misses were both correct strings wrapped in Markdown. Low
effort had one incorrect slice and one formatting miss. An earlier stock
pass with a smaller 60-token cap in the off condition scored 9/16 off and
13/16 on high. One answer hit that cap. No answers hit the cap in the
equal-budget comparison above.

On balanced, the three default-mode misses contained the correct value plus
extra text or Markdown. The only low-effort miss was backticks around the
correct string. With thinking off the model also computed wrong values.
The earlier Latin profile had two format misses at high effort and none at low
effort. For these short tasks, try low effort before disabling thinking.
The tests cover one run of each question. They cannot establish which
effort is best for harder problems or isolate checkpoint quantization from
other model behavior.

### Audit the running NVFP4 server

The summary reports reused and queried tokens since startup. This ratio
is weighted by tokens across all requests. A low rate may simply mean
that your requests have different prefixes. The startup events show which
kernels ran during initialization or capture. Use a request trace for
attribution on a particular prompt.

Run `./run-qwen4-good.sh --audit` while serving traffic. It uses container
metadata, file hashes, filtered log entries, compiler cache files and
`/metrics`. It submits no prompts and makes no GPU calls. For JSON, run
`python3 -B kernels/qwen4/tuning/audit_dflash2.py`. Use `--url` with the
server root URL if the API is bound to a specific interface.

The [December 15 stock snapshot](results/dec15-nvfp4-audit.json) covers the four-slot
NVFP4 server started with 262,144 tokens per request before the tuning work.
The launcher now defaults to 524,288. Look for the requested profile, the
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

**Stock draft projection.** Although the recipe requests an FP8 shortlist, the
DFlash2 self-check logged 0.984 top-16 overlap and a maximum shared-score
difference of 0.125. The full-vocabulary FP8 check requires overlap above
0.95 and a difference below 0.05. The stock server therefore retained
the full BF16 projection over a 248,320 by 2,048 weight matrix (1.017 GB).
The new profiles use the batched BF16 rescore.
The probe below compares it with a second BF16 method and the image's FP32
rescore at the existing thresholds.

The Latin `vt` shortlist intentionally omits IDs from the probe vocabulary.
The pinned image checks shared-score differences in this mode and applies
the 0.95 overlap threshold only to the full-vocabulary FP8 mode. The
[updated audit](results/dec15-thor-probes.json) reported 0.480 overlap
and zero shared-score difference with the 98,304-row shortlist active.
Use actual acceptance counters and answer checks to evaluate that draft.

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
