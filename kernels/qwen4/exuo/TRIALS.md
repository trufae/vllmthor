# Thor coding experiments

## Choosing a launch command

| Command | When to use it |
|---|---|
| `./run-qwen4-good.sh` or `--original` | Full target with the Latin DFlash2 draft. Fastest average for the mixed workload. Best language coverage. |
| `./run-qwen4-good.sh --exuo --ple-nvfp4` | Fastest average among stripped profiles on the mixed workload. Requires a separate 34.57 GB bundle. |
| `./run-qwen4-good.sh --exuo-fast` | Combined Exuo settings. Faster short fixed-length coding with adaptive routing and verification. |
| `./run-qwen4-good.sh --exuo --router aligned` | Eight active experts on the smaller text-only target. Good cached decode rates. |
| `./run-qwen4-good.sh --exuo` | Eight active experts with padded routing, the Exuo control. |
| `./run-qwen4-good.sh --exuo --experts-per-token 4` | Highest average short throughput, frequent failures on exact answers. |
| `./run-qwen4-good.sh --exuo --ple-int3` | Lowest model load, with lossy in-memory packing. |

Both the original and Exuo now use a fixed 32 GiB KV cache at the
default 512K context with Latin tuning. On the full model, setting
only `GPU_MEMORY_UTILIZATION=0.80` restores automatic cache sizing.
The cache budget was held constant throughout this comparison.

## One client

Use the default for a mix of coding and chat. For sustained short code
generation, `--exuo-fast` retained 45 exact answers on average. Four
experts generated another four tokens/s but dropped to 28.5 exact.
For long coding sessions with a warm prefix, use `--exuo --router aligned`.
It had the highest average cached decode rate. The two launches differed
by 34.4 tokens/s, so the size of that advantage is uncertain.

| Arguments | Short decode tok/s | Cached decode tok/s | 16 completions (s) | 80 requests (s) | Exact /64 |
|---|---:|---:|---:|---:|---:|
| No flags | 134.8 | 113.8 | 27.85 | 54.4 | 45.3 |
| `--exuo --ple-nvfp4` | 138.7 | 111.1 | 27.38 | 58.2 | 43.5 |
| `--exuo --router aligned` | 138.1 | 130.0 | 26.53 | 60.1 | 43 |
| `--exuo-fast` | 145.0 | 110.8 | 26.59 | 61.3 | 45 |
| `--exuo --experts-per-token 4` | 149.0 | 111.7 | 26.69 | 117.5 | 28.5 |

These are the single-client samples from the [same launches](results/trials/runs.json).
For each launch, sum the wall times in `code["1"].elapsed_by_batch`
and `context["1"].elapsed_by_batch`, scaling each sum by `8 / n` for
eight completions with short prompts and eight with the warm 102,400-token
prefix. Add `answers_s` for the 64 serial questions. Average the launch
totals for each profile. This excludes every four-client batch.

## December 17, 2026 measurements

We tested **13 profiles in 20 launches** on one Jetson AGX Thor in MAXN
with dynamic clocks. The ranking uses elapsed time for **96 requests**.
It combines work on eight coding prompts under four conditions with 64 serial questions
that allow the model to stop. A fast decoder can still take much longer
to finish an answer if it produces extra text. Check the exact scores
alongside the times. Exact comparisons count extra markup as an error
even when the value is correct.

| Profile | Launches | Short 1 | Short 4 | Cached 1 | Cached 4 | Exact coding / general / engineering | 64 answers (s) | 96 requests (s) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Full model | 3 | 134.8 | 261.5 | 113.8 | 199.4 | 15.3 / 14.3 / 15.7 | 26.5 | 68.0 |
| NVFP4 PLE | 2 | 138.7 | 268.9 | 111.1 | 207.1 | 15.5 / 13 / 15 | 30.9 | 71.4 |
| Aligned, 8 | 2 | 138.1 | 268.7 | 130.0 | 218.1 | 15 / 14 / 14 | 33.6 | 72.9 |
| Combined | 2 | 145.0 | 299.4 | 110.8 | 219.6 | 15.5 / 14 / 15.5 | 34.8 | 73.5 |
| Verify cost 4% | 1 | 121.0 | 263.7 | 119.1 | 204.7 | 16 / 13 / 16 | 37.9 | 78.9 |
| Aligned, 8 + NVFP4 PLE | 1 | 144.6 | 278.2 | 107.6 | 223.3 | 15 / 15 / 13 | 38.9 | 78.9 |
| Padded, 8 | 1 | 139.0 | 263.9 | 111.1 | 190.0 | 16 / 13 / 14 | 37.6 | 79.4 |
| Common characters | 1 | 130.2 | 267.2 | 102.2 | 196.4 | 16 / 14 / 13 | 39.1 | 81.8 |
| INT3 PLE | 1 | 139.5 | 268.4 | 104.4 | 191.1 | 15 / 14 / 12 | 40.5 | 82.7 |
| FP8 tiles | 1 | 130.3 | 268.6 | 113.3 | 189.5 | 15 / 14 / 18 | 41.7 | 82.9 |
| Adaptive 82% | 2 | 137.2 | 283.7 | 111.9 | 218.0 | 15.5 / 14.5 / 14 | 43.2 | 83.0 |
| Padded, 6 | 1 | 132.8 | 279.6 | 103.4 | 194.2 | 13 / 14 / 10 | 44.3 | 85.3 |
| Padded, 4 | 2 | 149.0 | 316.8 | 111.7 | 214.7 | 11.5 / 10 / 7 | 90.8 | 129.5 |

* **One client** shows median decode tokens/s. **Four clients** shows
  total tokens/s including the first token. The cached workload reuses
  a 102,400-token Python reference. Each coding completion generates
  192 tokens with EOS suppressed. There were one or two passes per
  condition, normalized to eight completions each. Elapsed time sums
  batch wall times, counting concurrent work once. It excludes server
  startup, initial prefix prefill, warmups and the separate language checks.
* **Exact answers** cover 16 coding and 16 general questions with the
  default thinking setting, plus 32 engineering questions with thinking
  off. Each suite ran once per launch, temperature zero, limit 1,536
  tokens per response. The speed prompts were timed only. The exact
  suites do not establish that the generated programs run correctly.
* The table averages each metric across fresh launches with equal weight.
  See the [per-launch results](results/trials/runs.json) for options,
  prefix hashes, cache hits, load sizes, timing samples, missed case
  indices (zero-based) and truncations. `options` gives the equivalent
  explicit command arguments. The six-expert launch and second aligned
  launch used provisional no-argument defaults. The third full-model
  launch used the final default without flags or cache overrides.
  Dynamic clocks and variable output lengths affect these measurements.
  See the [previous day's runs](OPTIMIZATION.md#measured-throughput-and-answer-checks)
  for an independent comparison with different absolute speeds.

## Which setting helps?

* **Finished workload.** The full model finished in 71.7, 65.5 and
  66.9 seconds with 45, 45 and 46 exact answers. The no-argument
  launcher uses this profile. Among the smaller targets the NVFP4
  PLE bundle came closest, taking 74.9 and 68.0 seconds with 43 and
  44 exact. The difference between the two averages was 3.4 seconds,
  smaller than the variation across launches. The sample supports a
  default for this workload, with limited evidence for a lasting lead.
* **Time spent generating answers.** The full model generated 2,870
  to 2,969 tokens for the 64 questions. Four experts generated 11,170
  to 11,324. A higher decode rate could not compensate for those
  longer responses. On fixed-length code alone the full model took
  41.5 seconds on average and the combined Exuo settings took 38.8.
* **Coding throughput.** The combined Exuo profile averaged 145.0
  tokens/s short and 299.4 with four clients. It finished the full
  workload in 82.4 and 64.6 seconds with 44 and 46 exact answers.
  One answer ran into the generation cap on the first launch.
  The aligned eight-expert runs had cached decode medians of 112.8
  and 147.2. The adaptive router alone varied from 99.6 to 124.2.
  These ranges make a single launch a poor basis for a default.
* **Maximum short throughput.** Four experts reached 147.9 and 150.2
  tokens/s with one client and 306.8 and 326.8 total with four.
  They took 98.7 and 82.9 seconds on the 64 questions and scored
  31 and 26 exact. Both launches hit two output limits. Select this
  tradeoff with `--exuo --experts-per-token 4`.
* **Memory.** vLLM reported 28.95 GiB at model load with INT3 PLE,
  31.33 GiB with NVFP4, 39.68 GiB with padded FP8, 39.71 GiB with
  aligned FP8 and 41.33 GiB for the full model. These figures exclude
  KV cache and other runtime allocations. INT3 crossed the 30 GiB
  target and scored 41/64. It left the on-disk bundle unchanged.
* **Language coverage.** On ten separate Arabic, Hindi and Chinese
  checks the full-model launches scored 9/10, 10/10 and 10/10.
  The padded Latin export scored 2/10. The [common export](results/trials/common.json)
  reduced total prompt tokens from 487 to 409 and scored 3/10.
  The original remains the better choice for these tasks.

All Exuo rows use the bundled trace and the strict 80% pruning cutoff.
Start with `--exuo` and add the indicated option. The combined profile (`--exuo-fast`)
uses `--router aligned --stream-tiles --adaptive-experts 82 --verify-cost 4`.
The aligned NVFP4 row uses `--router aligned --ple-nvfp4`. Other
individual experiments change one setting from padded FP8 with
eight experts. None reached 200 tokens/s short or 150 tokens/s cached
for single-client median decode.

## What transfers from Ciru

The [Ciru-Cyber card](https://huggingface.co/JordiMurgo/Qwen4-35B-A3B-Ciru-Cyber)
describes an AMD Strix Halo conversion, reports three short decode runs
and gives nominal prompt sizes for two-token responses. It provides
no matched Thor speed or general-quality comparison. The
[upstream MASTERCLASS ablation](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS)
separates several runtime changes. These are the parts relevant to Exuo.

* **Draft verification.** Ciru reports a gain from choosing how much to
  verify using its hardware timings and calibrated confidence. Thor
  already uses a 98,304-ID draft shortlist and a seven-proposal adaptive
  verifier. The pinned draft has block size eight. The experimental
  `--verify-cost 4` scores widths one through eight on the GPU. For
  each extra proposal it adds the cumulative probability of accepting
  the prefix to the expected committed tokens. It divides that expectation
  by `1 + 0.04 × extra rows` and chooses the highest rate. Four percent
  is an experimental parameter. The policy uses raw
  draft probabilities and a linear cost estimate. It does not import
  AMD latency data or assume the larger 16-position draft works here.
  The default policy uses `--verify-percent 3`. Both mask extra expert
  work while keeping target verification, rejection and graph shape.
* **Calibration.** Ciru measured quantization against activations routed
  to individual experts. Exuo has counts of selected experts. Counts
  can estimate exposure to deletion, but lack the activation statistics
  needed to redo Hessian-based quantization. The new `--calibration`
  option lets each expert be evaluated against the actual IDs being
  removed, across 14 documents. Use the paired exporter's `--plan`
  with `--held-out` on separate prompts. Instructions are in
  `../exuo/CLI.md` from the repository root.
* **Quality.** Ciru found coding regressions even when a numerical loss
  improved. Check actual answers with normal stopping. The fixed-token
  speed tests suppress EOS. In addition to the original two answer sets,
  use the 32 engineering questions covering exact tool arguments,
  language syntax, Spanish and Unicode filenames.
* **Prefix caching.** The current Thor runner already retains checkpoints
  every 1,216 tokens with the pinned cache layout. The [edit test](../tuning/THOR_MEMORY.md#editing-long-prompts)
  exercises both unchanged prefixes and a changed suffix. A cache hit
  on a repeated prompt alone cannot establish that edits work.

## Other trials

* `--adaptive-experts 82` ranks the eight softmax winners, keeps the
  smallest of four, six or eight covering 82% of their mass and rescales
  the weights to the original sum. It masks unused slots with the
  router's padding sentinel. It applies to batches of up to 32 rows,
  including short prefills. Wider batches keep eight. This can change
  an answer with batch geometry or cached-prefix reuse. It requires
  top eight with no full-edge override. Reducing the live assignments
  may still incur padded kernel work.
* `--keep-characters common` adds 1,496 entries to the standard Latin
  tokenizer. `all` adds 8,202. Both preserved the same draft shortlist
  and round-tripped all [13 test documents](results/trials/chars.json).
  Each requires its own bundle. Shorter input alone says little about
  generation quality.
* `--ple-int3` packs only the resident PLE embedding from an existing
  FP8 bundle. Each group of 16 stores its FP8 peak and sixteen signed
  three-bit indices with magnitudes 0.1, 0.3, 0.6 or 1.0 times the peak.
  A zero block stays zero. Individual zero values in a nonzero block round
  to the smallest magnitude. This yields 56 bytes per row versus 72
  for NVFP4 and 128 for FP8. Across [131,072 sampled rows](results/trials/precision.json)
  relative L2 error was 16.20% versus 20.02% for uniform three-bit
  magnitudes and 9.44% for NVFP4. INT3 increases startup work and
  changes the model. Disk weights stay FP8. This path requires one GPU.
* `check_kernels.py --sweep` compares FP8 tile sizes, stages and warp
  counts for both wide projections. It compares every candidate against
  the current BF16 output. An isolated kernel timing needs confirmation
  with the complete model before changing the dispatch.

## Route calibration

The [Latin](results/trials/routes/latin.json),
[common](results/trials/routes/common.json) and
[all](results/trials/routes/all.json) counts use the same 9,010
original positions. The [held-out sample](results/trials/routes/held-out.json)
covers 359,680 choices across 1,124 tokens of engineering questions
and answers. At the 80% cutoff, the exact Latin trace removes 923
experts and displaces 2.255% of those choices. With a cutoff of 92%
it removes 272 and displaces 0.487%. The bundled trace removes 311
and displaces 0.553% at 80%. These are [exposure estimates](results/trials/exposure.json)
before rerouting. The speed trials use the bundled trace throughout.

```bash
r=kernels/qwen4/exuo/results/trials/routes
./run-qwen4-good.sh --exuo-plan --calibration "$r/latin.json" --threshold 92
```

## FP8 streaming sweep

The [single-matrix run](results/trials/hot.json) repeatedly reads the same
weights. In a model, layers use different projections. The
[first](results/trials/stream1.json) and [second](results/trials/stream2.json)
streaming runs rotate eight matrices in the CUDA graph. Each measurement
covers the FP8 projection kernel alone. The table shows the mean of the
two run medians in microseconds. The fastest tile from each pair is
available with `--stream-tiles`. All settings used five pipeline stages.

| Rows | Output width | Standard tile / warps | Trial tile / warps | Standard µs | Trial µs |
|---:|---:|---|---|---:|---:|
| 8 | 9,216 | 64 / 4 | 32 / 4 | 131.7 | 113.2 |
| 16 | 9,216 | 64 / 4 | 32 / 2 | 114.6 | 104.1 |
| 8 | 12,288 | 32 / 4 | 64 / 4 | 147.4 | 137.6 |
| 16 | 12,288 | 32 / 4 | 32 / 2 | 152.4 | 147.8 |

The four-row case and all other shapes keep their previous dispatch.
To repeat the single-matrix variant add `--copies 1` to the sweep below.

## Reproduce the checks

For each profile, use the [same host and server settings](OPTIMIZATION.md#repeat-the-experiments)
and a new directory. Run the following in a second shell from the
vllmqwen root. Use `n=1` for one pass or `n=2` to repeat the coding
prompts with the order of the client counts reversed. Keep other
clients off the server.

```bash
out=$(mktemp -d)
echo "$out"
x=kernels/qwen4/exuo
t=kernels/qwen4/tuning
n=2
cat /usr/lib/python3.12/{enum,dataclasses,statistics,functools,typing,inspect,argparse,ast,pathlib}.py > "$out/library.py"
python3 -B "$x/bench_code.py" --tokens 192 --repeats "$n" --out "$out/code.json"
python3 -B "$x/bench_code.py" --tokens 192 --repeats "$n" --prefix-file "$out/library.py" --prefix-tokens 102400 --out "$out/context.json"
python3 -B "$t/check_answers.py" --modes default --cases ../exuo/examples/coding.json --out "$out/coding.json"
python3 -B "$t/check_answers.py" --modes default --out "$out/qa.json"
python3 -B "$t/check_answers.py" --modes off --cases ../exuo/examples/engineering.json --out "$out/extra.json"
python3 -B "$x/compare_code.py" --workload "$out"
```

Pass multiple output directories after `--workload` to rank individual
launches. The comparison checks the prefix hash, output budget, full
passes, at least 100,000 cached tokens per request on average and
complete, ordered answer suites with the expected thinking modes.
Keep the same question files for all runs. To repeat the separate
language probes, use the six cases in `../exuo/examples/checks-ar-hi.json`
followed by the four Chinese cases from `../exuo/examples/checks.json`
with `../exuo/check_chat.py`.

For offline precision and tokenizer checks, run from Exuo in its Python
environment. Set `q` to the pinned original snapshot. The table comparison
below reads the NVFP4 bundle created with `--exuo-build --ple-nvfp4`.

```bash
x=../vllmqwen/kernels/qwen4/exuo
t=../vllmqwen/kernels/qwen4/tuning
work=$(mktemp -d)
PYTHONPATH="$PWD" python "$x/check_mapping.py" "$q" "$HOME/.cache/vllmqwen/qwen4-exuo-ple4" --compare-int3
PYTHONPATH="$PWD:$t" python "$x/preview_chars.py" "$q" "$work" examples/routes/*.txt "$x/ja.txt" bench_gguf.py serve-qwen4.sh
```

For the isolated CUDA checks, run on an idle Thor from the vllmqwen root.
Use the default FP8 bundle and a writable output directory.

```bash
work=$(mktemp -d)
docker run --rm --pull=never --runtime=nvidia --network=none \\
  -e 'NVIDIA_REQUIRE_CUDA=cuda>=13.0' -e CUTE_DSL_ARCH=sm_110a -e PYTHONPATH=/tuning \\
  -v "$PWD/kernels/qwen4/exuo:/src:ro" -v "$PWD/kernels/qwen4/tuning:/tuning:ro" \\
  -v "$HOME/.cache/vllmqwen/qwen4-exuo/target:/target:ro" -v "$work:/reports" \\
  --entrypoint python3 vllmqwen-mjolnir:qwen4-pr92 \\
  -B /src/check_kernels.py --target /target --sweep --out /reports/kernels.json
```

For the [CPU correctness check](results/trials/cpu.json), replace
`--runtime=nvidia` with `--runtime=runc -e TRITON_INTERPRET=1` and omit
`--sweep`. This compares widths to a scalar search on 32 synthetic
requests at each of three costs. It also checks ties, padding and
rescaling in the router. For INT3 it compares the packed lookup with
the closest signed magnitude using eight rows from each of 128 shards
plus four edge-case rows. GPU mode additionally checks CUDA graph replay
and uses 1,024 rows per shard. The interpreter cannot measure GPU latency.
