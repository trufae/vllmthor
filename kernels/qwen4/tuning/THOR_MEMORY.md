# Qwen4 memory traffic and decode time on Thor

The Latin draft cuts the weight data for one pass through its vocabulary
projection and MLPs from **845 to 372 MiB**. It also retains the BF16 MLP
weights for fallback, so the corresponding resident buffers shrink by
**about 113 MiB**. A separate cost remains in both profiles. Every complete
decode step in four CUDA traces included a CPU read of four bytes during
draft preparation.

## What that means for serving

Use `./run-qwen4-good.sh` for the balanced default. To try the smaller
draft on code and Latin text, start a new server with
`QWEN4_DFLASH_TUNING=latin ./run-qwen4-good.sh`. The main model can still
read and generate the entire vocabulary. Other scripts and rare identifiers
can require more work from the verifier.

| Profile | One request | Two requests | Four requests | Greedy Python | Repeated JSONL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 71.8 | 113.2 | 168.7 | 128.6 | 186.9 |
| Batch | 72.3 | 105.9 | 180.1 | 98.8 | 114.8 |
| Latin | 71.6 | 103.9 | 176.7 | 123.3 | 211.1 |

Rates are output tokens/s. The concurrency columns are six-run mean totals
for 2,048 input and 128 generated tokens. The last two columns are median
single-request rates on separate 256-token greedy completions. All used a
524,288-token limit. The benchmark prompts were much shorter than that limit.
See the [serving setup](README.md#local-512k-performance-on-thor) and
[Latin trials](README.md#draft-profiling-on-december-15).

On the seven-prompt mix, balanced measured 74.7 and 79.5 tok/s in two runs.
Latin measured 77.4. The clearest gain came on predictable JSONL with
matching output hashes. Smaller draft projections alone do not establish a
general speedup. The number of proposals the target accepts also matters.

## Where Latin saves memory

These are tensor sizes calculated from the pinned model and
[draft configuration](thor_latin.py). Each row counts the corresponding
weights once. Hardware caches, split reductions, activation traffic and
kernel scheduling affect the bytes that actually reach DRAM.

| Weight payload used by the draft | Balanced | Latin | Difference |
| --- | ---: | ---: | ---: |
| FP8 vocabulary, 2,048 columns | 485 MiB | 192 MiB | 293 MiB |
| Five MLPs, two projections each | 360 MiB | 180 MiB | 180 MiB |
| Total for one pass | 845 MiB | 372 MiB | 473 MiB |

- **Vocabulary.** The draft searches 98,304 of 248,320 rows. It retains
  raw bytes, special tokens, Latin text, punctuation and common ASCII merges.
  At seven proposal rows, the FP32 score tensor shrinks from 6.63 to
  2.63 MiB. The draft still rescores 32 candidates per row with BF16
  weights and returns the best 16. The target's own screen is unchanged.
- **MLPs.** Each layer has 12,288 × 2,048 and 2,048 × 6,144 weights.
  The five layers contain 188,743,680 weights. At up to 32 eligible rows,
  Latin uses one-byte FP8 copies in place of two-byte BF16 reads.
  Larger batches fall back to the original BF16 projections.
- **Resident buffers.** The draft vocabulary copy and row scales save
  293.57 MiB. The FP8 MLP copies add 180 MiB, their block scales add
  45 KiB, and the 64-bit vocabulary map adds 0.75 MiB. The net saving
  for those buffers is 112.78 MiB. This estimate excludes temporary
  tensors, the allocator, CUDA graph pools and the KV cache.

On the traced JSONL request the ten draft matrix multiplies together fell
from a median 2.22 to 1.08 ms per step. The vocabulary scan fell from 2.07
to 0.82 ms. These timings exclude split reductions and selection.
The [draft measurements](results/dec15-thor-draft.json) also include the
65K experiment and the Latin variant with the original verification cutoffs.

## What the four-byte copy costs

The [trace summary](results/dec15-thor-memory.json) covers four separate
48-token requests at concurrency one. Across all **57 complete intervals**,
draft preparation contained one four-byte read into pageable host memory,
four uploads totaling 360 bytes and one page-index kernel. The copy volume
is tiny. The dependency on its result can delay submission of subsequent
GPU work.

| Profile and input | Steps | Step, ms | CPU copy call, ms | GPU read, µs | Gap after read starts, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced, 8K event log | 27 | 36.95 | 19.95 | 2.62 | 1.86 |
| Balanced, JSONL | 6 | 42.94 | 29.10 | 3.94 | 1.58 |
| Latin, 8K event log | 18 | 41.37 | 23.07 | 3.86 | 1.86 |
| Latin, JSONL | 6 | 42.30 | 30.47 | 3.26 | 1.32 |

Each timing is a median. The CPU call includes waiting for earlier GPU
operations. Adding that wait to the step time would count overlapping work
twice. The gap column measures time with no recorded GPU kernel, transfer
or memset between the start of the read and the first draft matrix multiply.
On the balanced 8K trace this covers about 5% of a step. Profiling adds
overhead, and the interval includes other preparation work. Only an
unprofiled comparison can show how much time a change recovers.

The pinned FlashInfer backend in
`vllm/v1/attention/backends/flashinfer.py` reads `seq_lens.cpu()` when
native paged attention needs exact lengths. The observed sequence fits
that path. The CUDA-only trace does not identify a Python call site.
The recipe already skips building draft metadata during the target pass
with `MJOLNIR_SKIP_TARGET_DRAFT_METADATA=1`. The draft pass still needs
correct lengths after rejected proposals.

### How to check the traces

The traces came from the pinned PR #92 image with the Torch CUDA profiler
enabled on a private test server. The normal launcher keeps profiling off.
On a profiler-enabled instance, the following command times the seven
workloads first and then records the two extra requests.

```bash
python3 -B kernels/qwen4/tuning/bench_draft.py \
  --url http://127.0.0.1:18104 --out /tmp/stream.json --profile
```

In the server's Torch trace directory, use the `long` and `records` files.
The [summary](results/dec15-thor-memory.json) includes the image digest
and SHA-256 of each original compressed trace. To reproduce the measurements
in a Chrome trace viewer or from the JSON events, use the following procedure.

1. Sort GPU kernels, copies and memsets by start time. Measure a step from
   one target `_screen_kernel` start to the next. Keep only intervals
   containing `_gather_draft_sampled_kernel`, `_prepare_dflash_inputs_kernel`
   and a subsequent `nvjet` matrix multiply. This excludes the initial
   prefill and any trailing partial interval.
2. Between draft input preparation and that first matrix multiply, count
   pageable device-to-host reads, host-to-device transfers and
   `_copy_page_indices_kernel` launches. Match the read to the CPU
   `cudaMemcpyAsync` event by correlation ID.
3. For the gap column, clip GPU events on all streams to the interval
   between the read start and the matrix multiply start. Merge overlapping
   spans before subtracting their duration from the interval. Take the
   median of each metric across complete steps. Raw times are in µs.

## Experiments to run next

| Question | Controlled change | What to check |
| --- | --- | --- |
| Can the draft avoid waiting on the CPU? | Confirm the call site, then test GPU-resident page indices and final-page lengths for uniform decode. Keep native planning for unsupported batches. | Compare exact page tables, lengths and draft outputs across rejections, page boundaries and reused slots. Recheck the gap and unprofiled throughput. |
| Can full-vocabulary drafting keep the MLP savings? | Enable only the draft FP8 MLPs on balanced. Retain all 248,320 IDs and the original verification cutoffs. | Compare accepted tokens/step and step duration on Python, Spanish, prose and JSONL. Expect about 180 MiB of extra resident weights. |
| Can expert traffic fall further? | Profile the current four-request path before changing routing, padding or the NVFP4 kernels. Earlier traces put routed experts at 23–38% of summed GPU kernel time. | Count live rows, expert assignments and bytes per accepted token. Validate routing and outputs at one, two and four active requests. |
| Which proposals justify their cost? | Vary verification cutoffs independently of vocabulary and precision. Compare fixed K=3 and K=7 before testing adaptive depth. | Measure accepted tokens per millisecond and request latency. The earlier threshold winner beat the control on only 13 of 21 pairs. |
| Can screening avoid another full score pass? | Test passing a compact candidate set to sampling for eligible top-k requests. | Preserve global token IDs, ordering, stop masks, probabilities and fallback for logprobs and unsupported processors. |

For each trial, keep the target, context limit and reasoning setting fixed.
Run `./run-qwen4-good.sh --bench` and `./run-qwen4-good.sh --quality`
separately. Check the [reasoning comparison](README.md#chat-quality-and-reasoning-effort)
before attributing an answer change to a kernel. Use short prompts and
long inputs, and keep CUDA profiling outside throughput measurements.
