# Qwen4 Exuo inference on Jetson AGX Thor

## Choose a profile

See [the launch comparison and new experiments](TRIALS.md) for the default and optional policies.

The earlier long coding tests used **`./run-qwen4-good.sh --exuo`**.
It kept eight experts active, got 16/16 exact coding answers on both
launches, and reached 133.7 tok/s on a cached 100K prefix. Six active
experts did well on short tasks but dropped to 129.3 tok/s on that
prefix. Four reached 138.5 tok/s there with poorer answer checks.

Use the [local Mjolnir setup](../tuning/README.md#dflash2-on-thor) and
Exuo revision `c5595e5` or later in `../exuo`. See `../exuo/CLI.md`
(updated at `3474889`) from the repository root for installation, export,
verification, calibration and rollback instructions. Run one server at a time.

```bash
./run-qwen4-good.sh --exuo-fast                               # combined coding trial
./run-qwen4-good.sh --exuo --router aligned                   # Exuo, 8 active, aligned router
./run-qwen4-good.sh --original                                # original Latin profile
./run-qwen4-good.sh --exuo                                    # text only, 8 active
./run-qwen4-good.sh --exuo --experts-per-token 6              # less computation
./run-qwen4-good.sh --exuo --experts-per-token 4              # aggressive
./run-qwen4-good.sh --exuo --ple-nvfp4                        # smaller storage
```

With no arguments the launcher uses the full model with the Latin draft
and the 32 GiB cache from the [new comparison](TRIALS.md). Other draft
tuning modes also use the full checkpoint. The server defaults to four slots, 524,288 tokens per request
including output, and an unauthenticated listener on **0.0.0.0:8000**.
Use `QWEN4_HOST=127.0.0.1` for local access. Start commands can replace the
named Qwen4 server and drop the OS page cache. Set `QWEN4_RECLAIM=0` to skip
that drop.

## Measured throughput and answer checks

All Exuo runs below use the 80% cutoff. The number after a router is
the active expert count. Unmarked Exuo entries use FP8 PLE. NVFP4 in
the tables refers to PLE compression. The target's routed experts were
already NVFP4 in every run. The two compressed runs also changed routing,
so they establish storage savings and do not isolate quantization's
impact on speed or quality.

These results come from one Thor on 16 December 2026. Rows in each table
represent separate launches. A single-client decode number is the median
of (generated tokens minus one) divided by time from first to last token.
The four-client decode column is also a per-request median. Wall and total
throughput divide all generated tokens by elapsed batch time, including
the first token. All four throughput columns use tok/s. Output strings
vary even at temperature zero on this stack. These are measurements of
whole runs, with no guarantee of a fixed percentage gain.

### Eight coding tasks after the same 102,400-token Python reference

The [harness](bench_code.py) warmed the prefix and both concurrency levels.
Each measurement used the same reference followed by a short task, with
192 generated tokens, two passes per concurrency and the client order
reversed on the second pass. All profiles reused 102,144 tokens per
request. The decoded prefix SHA-256 was
`ac16281700a5bd50dff65cacf5d9832d11d724513100dcf87fdb159cbbc9f9c3`.
Wins count tasks where median single-client decode beat the original.

| Run | 1 decode | 1 wall | 4 decode each | 4 total | Accepted per draft, 1 / 4 | 1 client wins /8 |
|---|---:|---:|---:|---:|---:|---:|
| [Original](results/optimization/control-context.json) | 125.2 | 104.3 | 78.6 | 228.5 | 2.57 / 2.88 | — |
| [Compact, 8](results/optimization/old-context.json) | 137.1 | 113.3 | 75.4 | 229.3 | 2.88 / 2.77 | 5 |
| [Padded, 8](results/optimization/repeat-context.json) | 133.7 | 114.0 | 81.3 | 233.9 | 2.90 / 2.92 | 6 |
| [Padded, 6](results/optimization/sixspeed-context.json) | 129.3 | 111.2 | 86.0 | 239.2 | 2.56 / 2.68 | 6 |
| [Padded, 4](results/optimization/fourspeed-context.json) | 138.5 | 119.3 | 90.3 | 249.0 | 2.57 / 2.42 | 5 |
| [NVFP4 aligned, 4 + edges](results/optimization/mixed-context.json) | 127.8 | 109.1 | 88.3 | 215.0 | 2.27 / 2.22 | 6 |

These are follow-up requests on cached code. Eight active experts with
the padded router gave 6.8% higher median decode and 2.4% more total
throughput at four clients than the original. Four active experts gave
10.6% and 9.0%, respectively. The four-expert run lost to the original
on three individual tasks. At one client its 119.3 wall tok/s represented
457 UTF-8 bytes/s, while the eight-expert padded run had 114.0 wall
tok/s and 469 bytes/s. Comparing token rates alone can hide differences
in what was generated.

With four clients the mixed policy accepted only 2.22 proposals per
draft versus 2.88 for the original. Its higher median per-client decode
coincided with **lower** overall throughput because elapsed time includes
the slowest request in each batch. The mixed configuration uses
`--ple-nvfp4 --router aligned --experts-per-token 4 --full-edge-layers 4`.
It changes three variables together, so its score cannot identify the
effect of any single one.

### Short coding prompts

These runs used the same eight tasks without the reference, with 22–32
prompt tokens and 192 generated tokens. Both tests ignore EOS to compare
equal output budgets, so throughput alone says little about the usefulness
of a complete answer. The columns on the right are separate exact-match
chat checks using [check_answers.py](../tuning/check_answers.py) and
`../exuo/examples/coding.json`. Both suites have 16 questions.

| Run | Passes | 1 decode | 1 wall | 4 decode each | 4 total | Coding /16 | General /16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Original](results/optimization/control-code.json) | 3 | 157.9 | 152.2 | 94.8 | 305.6 | 15 | 13 |
| [Compact, 8](results/optimization/old-code.json) | 3 | 168.9 | 167.1 | 99.5 | 325.7 | 15 | 12 |
| [Padded, 8](results/optimization/repeat-code.json) | 3 | 164.3 | 157.7 | 106.0 | 333.5 | 16 | 14 |
| [Padded, 6](results/optimization/sixspeed-code.json) | 3 | 182.4 | 169.7 | 109.5 | 356.8 | 16 | 12 |
| [Padded, 4](results/optimization/fourspeed-code.json) | 3 | 180.8 | 171.7 | 112.3 | 363.8 | 11 | 11 |
| [NVFP4 aligned, 4 + edges](results/optimization/mixed-code.json) | 3 | 179.1 | 164.5 | 111.9 | 337.5 | 12 | 11 |

The six-expert repeat got all 16 coding answers exactly right. The four
general misses all contained the expected answer with formatting or
explanations. Its first run scored 14/16 on coding with one truncation.
The same small exact-match tests can produce different scores on another
launch. Six active experts preserved single-client short-prompt draft
acceptance in the repeat (3.41 versus the original 3.41), while four
active fell to 3.00.

The padded router won at four clients against compact on both workloads.
Compact had slightly higher median single-client decode. Their long
single-client wall rates differed by less than 1%. A changed draft
acceptance rate can outweigh hundreds of microseconds of kernel savings.
Explicit `--exuo` keeps eight active and pads only the logits.
Use `--original` to reproduce the unpruned runs.

The coding and general scores give exact strings equal weight. On the
four-expert repeat, four coding misses contained the expected answer with
extra formatting or explanation. One hit the output limit. A general
test returned `ofin` instead of `ofil`. On the mixed policy, the answer
to JavaScript's `typeof undefined` was `number`. Even the padded eight
returned `Mdi` instead of `dra` in a slicing task. An additional spot
check with EOS allowed showed a four-expert merge implementation using
per-input indices as tie-breakers. It could reorder equal keys across
inputs. We did not execute generated code or measure pass rates on
production programs.

### Fresh prompts and edits

A separate test used 102,400 tokens of Python with a fresh prefix, a
midpoint retrieval marker, sampling at temperature 1, two warm requests,
then a change after token 81,920. All runs reused 102,144 on repeats and
80,256 on the edit. The edit generated 64 tokens. Raw marker retrieval
is a separate greedy completion. With one fresh sample per run and
different generated text, the decode columns can move substantially.

| Run | Fresh TTFT (s) | Fresh decode | Warm decode | Edited TTFT (s) | Raw marker |
|---|---:|---:|---:|---:|---:|
| [Original](results/optimization/control-long.json) | 17.14 | 108.8 | 73.6 / 94.0 | 3.89 | no |
| [Padded, 8](results/optimization/repeat-long.json) | 17.74 | 98.3 | 101.8 / 105.8 | 4.04 | no |
| [Padded, 6](results/optimization/balanced6-long.json) | 17.71 | 107.8 | 101.0 / 110.5 | 3.97 | yes |
| [Padded, 4](results/optimization/four-long.json) | 17.22 | 74.8 | 135.4 / 122.9 | 3.92 | no |
| [NVFP4 aligned, 6](results/optimization/fast-long.json) | 19.44 | 98.1 | 142.4 / 103.3 | 3.99 | no |
| [NVFP4 aligned, 4 + edges](results/optimization/mixed-long.json) | 17.11 | 91.8 | 143.9 / 95.2 | 3.89 | no |

The original and eight-expert Exuo both missed the raw Python marker.
Both passed all three retrieval tests through the chat API on a separate
100K incident archive, including after changing the marker. The edit
reused 51,072 tokens. See the [original](results/optimization/control-chat.json),
[padded](results/optimization/repeat-chat.json) and
[compressed six-expert](results/optimization/fast-chat.json) chat runs.
None of these tests fills four simultaneous 512K windows.

### Earlier runs and measurement noise

| Run | Passes | 1 decode | 1 wall | 4 decode each | 4 total | Coding /16 | General /16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Original, profiler enabled](results/optimization/original-code.json) | 2 | 117.5 | 117.5 | 69.4 | 236.7 | — | — |
| [Compact, 8, profiler enabled](results/optimization/compact-code.json) | 2 | 124.7 | 119.7 | 75.8 | 255.8 | — | — |
| [Compact, 6](results/optimization/six-code.json) | 2 | 132.6 | 130.6 | 86.7 | 276.8 | 15 | 15 |
| [NVFP4 aligned, 6](results/optimization/fast-code.json) | 4 | 139.2 | 132.1 | 88.3 | 277.8 | 13 | 13 |
| [Padded, 8](results/optimization/padded-code.json) | 3 | 152.2 | 151.7 | 94.7 | 312.2 | 16 | 14 |
| [Padded, 6](results/optimization/balanced6-code.json) | 4 | 168.9 | 163.7 | 104.9 | 334.5 | 14 | 12 |
| [Padded, 4](results/optimization/four-code.json) | 3 | 185.2 | 168.2 | 112.0 | 363.4 | 10 | 12 |

The first two servers had profiling enabled and had already captured
CUDA traces. Recording was off during their timings. They are included
to show how much speeds moved between launches. Use the unprofiled
original above as the comparison for active expert counts. The two
padded eight-expert launches alone ranged from 152.2 to 164.3 tok/s
at one client. Short samples are noisy.

The [clock samples](results/optimization/clocks.json) record the GPU
GPC and memory bandwidth manager frequencies at approximately one-second
intervals during the later tests. The board used MAXN mode 0. Most
readings were 1,575 and 4,266 MHz. This check can miss short dips and
does not measure memory bandwidth or power.

## What changes the cost of a token?

The [initial run](README.md#speed-and-correctness-of-the-original-compact-router)
lost 6% in aggregate with four clients and essentially tied at one.
There are three separate effects.

1. Removing 311 experts at the default cutoff changes the available choices.
   Each of the 40 layers still picks eight routed experts, so there are
   **320 routed assignments per token** plus the shared experts. With
   `--experts-per-token 6` there are 240, with four there are 160.
   `--experts-per-token 4 --full-edge-layers 4` keeps eight in the first
   and last four layers for a total of 192. These switches require no
   export. They change model behavior, including on English code.
2. Reducing the output vocabulary saves work. But the new router widths
   of 237–255 triggered separate softmax and top-k CUDA kernels. With
   `--router padded` (the Exuo default), only batches of up to 32 rows
   pad the logits to 256 with negative infinity. This restores fused
   selection while keeping the compact projections and expert IDs.
   `--router compact` reproduces the earlier dispatch. The experimental
   `--router aligned` also pads the BF16 projection once at load time,
   with a bias masking the extra entries. It costs about 40 MiB extra and
   changes rounding. Larger prefill batches keep the compact dispatch.
3. DFlash2 tries seven tokens per draft. A cheaper step can still give
   lower throughput when fewer tokens are accepted. Different responses,
   batching and changing clocks affect server measurements. In particular,
   a small router kernel improvement alone cannot explain a large change
   in total throughput across restarts.

### CUDA measurements

The [original](results/optimization/original-trace.json) and
[compact](results/optimization/compact-trace.json) traces used separate
96-token profiling runs. Values below are percentages of summed decode
kernel duration. Kernels may overlap. The traces do not measure throughput.

| Kernel | Original, 1 | Compact, 1 | Original, 4 | Compact, 4 |
|---|---:|---:|---:|---:|
| NVFP4 experts | 39.21 | 33.07 | 49.91 | 48.23 |
| Output head | 5.58 | 3.23 | 4.44 | 2.83 |
| Router selection | 0.71 | 1.63 | 0.81 | 1.19 |

Small FP8 projections and reductions consumed another 32.85% at one
client on compact. These and the experts dominate the short decode.
The PLE lookup and hash group was around 0.01% in that trace.

[Isolated GPU trials](results/optimization/router.jsonl) measured the
gate projection plus selection with CUDA graphs. Median microseconds per
layer across widths 237, 244, 249, 252 and 255 with eight active experts
were as follows.

| Rows | Compact | Padded | Aligned |
|---|---:|---:|---:|
| 8 | 24.061 | 18.723 | 6.955 |
| 32 | 24.226 | 18.189 | 7.327 |

Across 20 cases covering six and eight active experts, padded changed
zero selected indices and had maximum absolute weight error 5.96e-8.
Aligned changed 17 positions with maximum error 0.00842. All returned
IDs were in bounds and input padding stayed masked. This sample cannot
guarantee identical generations. The padded savings at 8 rows extrapolate
to about 0.21 ms over 40 layers on this microbenchmark.

## Checkpoint size and mapping

| Target + DFlash2 | Safetensors bytes, including headers | Engine load, GiB |
|---|---:|---:|
| Original | 47,668,242,132 | 41.33 |
| Exuo, FP8 PLE | 43,532,708,972 | 39.68 |
| Exuo, NVFP4 PLE | 34,572,528,708 | 31.37 |

The 80% [compressed export](results/optimization/ple4.json) saves
13.10 GB (27.47%) relative to the original. Engine load excludes later
cache and graph allocations. Both variants default to a 32 GiB KV cache
on this board. Each checkpoint occupies its own disk space.

The 20.48 GB hashed n-gram embedding table (PLE) stays indexed by the
original token IDs. Only the requested rows are read per step. The
optional export packs it into 11.52 GB with two E2M1 values per byte,
the even column in the low nibble, an E4M3 scale per 16 values, and the
original global scale divided by six. It uses the engine's native NVFP4
lookup. This is a lossy storage optimization. Dense vocabulary pruning
cannot simply delete hash buckets shared by arbitrary token sequences.

The exporter verified retained weights, remapped vocabulary rows, experts
and the draft against the sources, and regenerated the packed blocks for
comparison. An independent numeric check decoded 131,072 PLE rows.
[FP8](results/optimization/fp8-audit.json) was exact and
[NVFP4](results/optimization/nvfp4-audit.json) had cosine similarity
0.99553 and relative L2 error 0.0944. These metrics do not measure answer
quality. All 98,304 draft candidates mapped back to the original sequence
in order. All six text samples round-tripped, taking 7,459 tokens instead
of 7,458. We found no evidence of a shifted vocabulary or expert map.

### Vary the pruning rule without loading a model

```bash
for p in 60 70 80 85 90 100; do ./run-qwen4-good.sh --exuo-plan --threshold "$p"; done
./run-qwen4-good.sh --exuo-build --threshold 85 --ple-nvfp4
./run-qwen4-good.sh --exuo --threshold 85 --ple-nvfp4
```

The cutoff applies to each expert's **observed selections** in the
[calibration trace](routes.json). Strictly more than P percent must come
from the designated Greek, Chinese, Japanese and Russian script positions.
Ties and unseen experts stay. This small, corpus-dependent sample cannot
establish an expert's training specialty. At thresholds 60, 70, 80, 85,
90 and 100 the respective counts removed are 1,158, 590, 311, 208, 112
and zero. A cutoff of 100 still trims the vocabulary and omits the visual
tower and unused MTP predictor. Byte fallback can still represent other
scripts.

The default bundle lives in `~/.cache/vllmqwen/qwen4-exuo`. Other
thresholds add `-pP` (for example `-p85`) and NVFP4 adds `-ple4`.
A custom `QWEN4_EXUO_DIR` must match the requested export. Changing the
active count or router leaves the files intact.

## Repeat the experiments

We used Thor in MAXN with dynamic clocks, the pinned
`vllmqwen-mjolnir:qwen4-pr92` image and the same 32 GiB KV cache even on
the original model. The memory fraction is a startup check when KV size
is explicit. The test server used loopback with reclaim disabled. The
examples below use the default port 8000 instead of the temporary test
port. Run from the repository root in Bash.

```bash
export QWEN4_HOST=127.0.0.1 QWEN4_RECLAIM=0
export GPU_MEMORY_UTILIZATION=0.30 QWEN4_KV_CACHE_BYTES=34359738368
./run-qwen4-good.sh --exuo
```

In a second terminal, use a fresh directory per server. The first test
establishes a short-prompt reference, the second tests repeated coding
requests with a shared cached prefix. The third includes fresh prefill
and edits. The last three check answers.

```bash
out=$(mktemp -d)
echo "$out"
x=kernels/qwen4/exuo
t=kernels/qwen4/tuning
cat /usr/lib/python3.12/{enum,dataclasses,statistics,functools,typing,inspect,argparse,ast,pathlib}.py > "$out/library.py"
python3 -B "$x/bench_code.py" --repeats 3 --out "$out/code.json"
python3 -B "$x/bench_code.py" --prefix-file "$out/library.py" --prefix-tokens 102400 --repeats 2 --out "$out/context.json"
python3 -B "$t/bench_context.py" --source "$out/library.py" --lengths 102400 --tokens 192 --warm-runs 2 --edit --out "$out/long.json"
python3 -B "$t/check_answers.py" --modes default --cases ../exuo/examples/coding.json --out "$out/coding.json"
python3 -B "$t/check_answers.py" --modes default --out "$out/qa.json"
python3 -B "$t/bench_context.py" --lengths 102400 --tokens 128 --warm-runs 0 --edit --chat-check --out "$out/chat.json"

# Compare the saved runs. Substitute your own files for a new comparison.
python3 -B "$x/compare_code.py" "$x"/results/optimization/*-code.json
python3 -B "$x/compare_code.py" "$x"/results/optimization/*-context.json
```

The Python source SHA-256 was
`106619957db322d8dd87883cb6e00bfe26f63745e362127dabd63ca2932864be`.
The fixed prefix mode detokenizes the selected slice before hashing
it. This guards against silently comparing different source lengths.
Its TTFT includes sending the full token ID list over local HTTP.
`compare_code.py` rejects different budgets or prefix hashes and incomplete
passes. The byte rate counts generated UTF-8 bytes over wall time.

### Recreate the profiles and audit

For profiling only, stop the test server, then start a private server
with a new trace directory. The launcher limits profiling to loopback.
In another terminal run the profile command and summarize its traces,
substituting the directory printed by the first terminal.

```bash
trace=$(mktemp -d)
echo "$trace"
QWEN4_TRACE_DIR="$trace" QWEN4_HOST=127.0.0.1 ./run-qwen4-good.sh --exuo --router compact
```

```bash
python3 -B kernels/qwen4/exuo/bench_code.py --profile-only --tokens 96
python3 -B kernels/qwen4/tuning/trace_context.py "$trace"/group*.gz
```

With the server stopped, benchmark the routers and inspect either cached
bundle. The mapping audit requires the original snapshot.

```bash
x=kernels/qwen4/exuo
docker run --pull=never --rm --runtime nvidia --network none \
    -e 'NVIDIA_REQUIRE_CUDA=cuda>=13.0' -v "$PWD/$x:/src:ro" \
    --entrypoint python3 vllmqwen-mjolnir:qwen4-pr92 -B /src/check_router.py
e=$(realpath ../exuo)
q="${HF_CACHE:-$HOME/.cache/huggingface}/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
bundle="$HOME/.cache/vllmqwen/qwen4-exuo-ple4"
PYTHONPATH="$e" uv run --no-project --with-requirements "$e/requirements.txt" \
    python -B "$x/check_mapping.py" "$q" "$bundle" --sample-ple --text \
    "$e"/{bench_gguf,vocabulary}.py "$e"/examples/routes/{en,es}.txt \
    kernels/qwen4/tuning/{check_answers,bench_draft}.py
```
