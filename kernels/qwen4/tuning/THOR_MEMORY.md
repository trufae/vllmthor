# Qwen4 memory traffic and decode time on Thor

For the current launcher, start with the [100K edit results](#editing-long-prompts)
and [lessons from the Thor experiments](THOR_LESSONS.md). The earlier
traces below explain which operations motivated the changes.

The Latin draft cuts the weight data for one pass through its vocabulary
projection and MLPs from **845 to 372 MiB**. It also retains the BF16 MLP
weights for fallback, so the corresponding resident buffers shrink by
**about 113 MiB**. The current launcher also removes the draft's
per-step CPU read of sequence lengths. An optional [compact target](#compact-output-projection)
removes another 403 MiB of FP8 vocabulary weights.

## What that means for serving

Use `./run-qwen4-good.sh --original` for the full target with the Latin draft. For the previous
default use `QWEN4_DFLASH_TUNING=balanced ./run-qwen4-good.sh`. In both
profiles the main model can still
read and generate the entire vocabulary. Other scripts and rare identifiers
can require more work from the verifier.

| Profile | One request | Two requests | Four requests | Greedy Python | Repeated JSONL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 71.8 | 113.2 | 168.7 | 128.6 | 186.9 |
| Batch | 72.3 | 105.9 | 180.1 | 98.8 | 114.8 |
| Earlier Latin with FlashInfer | 71.6 | 103.9 | 176.7 | 123.3 | 211.1 |
| Previous Latin | 79.3 | 116.8 | 159.5 | 133.9 | 209.3 |
| Compact, 140,360 IDs | 82.1 | 117.5 | 191.2 | 187.0 | 254.6 |

Rates are output tokens/s. The concurrency columns are six-run mean totals
for 2,048 input and 128 generated tokens. The last two columns are median
single-request rates on separate 256-token greedy completions. All used a
524,288-token limit. The benchmark prompts were much shorter than that limit.
See the [updated Latin default](#editing-long-prompts), the
[serving setup](README.md#local-512k-performance-on-thor) and the
[Latin trials](README.md#draft-profiling-on-december-15).

On the seven-prompt mix, balanced measured 74.7 and 79.5 tok/s in two runs.
The earlier Latin run measured 77.4. The clearest gain came on predictable JSONL with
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
native paged attention needs exact lengths. A separate one-time stack
trace at the read confirmed the DFlash speculator as the caller.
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

## Compact output projection

Use `QWEN4_DFLASH_TUNING=compact ./run-qwen4-good.sh` to trade output
coverage for a smaller target matrix. The startup code constructs the
restricted FP8 projection directly from the BF16 head. It leaves the
NVFP4 checkpoint, tokenizer and on-disk size unchanged.

The target has separate 248,320 × 2,048 BF16 matrices for token embeddings
and the language-model head. Reducing the input table alone would save
little decode traffic because each input looks up a single row. The
experts and the hashed n-gram embedding table serve many languages.
A different quantization bit width cannot remove a language from those
shared weights.

1. For the target screen, quantize only the selected 140,360 rows. This
   removes 43.5% of the dot products in that projection. The draft reuses
   its FP8 weights and row scales after checking the source pointer and
   the complete ID map. The two FP8 matrices total 677 MiB in Latin and
   274.14 MiB in compact, before scales and workspace. Both computations
   still read the matrix separately because their hidden states differ.
2. Keep the error bounds and BF16 rescore. The selector converts surviving
   rows to original token IDs before reading BF16 weights. Exact scores
   go directly into the original vocabulary layout. All other entries
   start at negative infinity.
3. Apply temperature and stop masks on original IDs. Eligible top-k/top-p
   filtering gathers the compact scores, runs the existing sampler, then
   scatters back for rejection. The step still allocates full-width logits.
   The scope ends with the sample call, including on exceptions.

**Coverage matters.** The first trial applied the draft's 98,304-ID cap
to the target too. That cut 42,056 ASCII merges, including ID 184368
(`JET`). All four tool tests returned a wrong SKU, either `JETS` or
`JETSOM-42` for `JETSON-42`. The shipped compact list restores every
ASCII merge. It can still change English output and some Latin scripts
extend beyond the included Unicode ranges. All 256 byte tokens and control tokens stay
available, so even compact can spell other scripts. Input still uses the
original tokenizer. Unsupported batches use the full target, including
requests for logprobs, structured outputs, token restrictions or penalties,
and sampled requests without a supported top-k. A single such request can
change the distribution of another request in the same batch. This option
cannot guarantee that non-Latin text will never appear.

In the rejected 98K target trial with FlashInfer held fixed, the
median target screen kernel fell from 2.725 to 1.109 ms and top-k/top-p
from 1.064 to 0.376 ms. The latter timings exclude gather and scatter.
The seven-prompt rate barely moved. The average accepted proposals per
step fell from 2.46 to 2.35. Only restrict the target after testing your
workload. To confirm sharing, look for `Thor compact draft reuses target
FP8 rows` and `lm_head 140360 x 2048` in the audit.

## Follow-up trials

The [December 15 measurements](results/dec15-thor-followup.json) use a
fresh server per row and the same four slots and 512K limit. Timings
precede CUDA profiling. Each run of `bench_draft.py --tokens 128 --runs 2`
sends 14 sequential requests across seven prompts. Pooled throughput
divides the 1,778 tokens following the first tokens by total decode time.
Step time and accepted proposals are arithmetic means across requests.

| Draft and target | Pooled tok/s | ms/step | Accepted/step |
| --- | ---: | ---: | ---: |
| Earlier Latin, FlashInfer | 78.5 | 36.69 | 2.46 |
| Wide, FlashInfer and original cutoffs | 78.8 | 34.84 | 2.34 |
| Earlier Latin with 98K target trial | 79.3 | 35.61 | 2.35 |
| Latin with Triton draft attention | 85.8 | 32.80 | 2.46 |
| Latin with Triton and fused policy | 85.7 | 32.85 | 2.53 |
| 98K target trial with Triton and fused policy | 87.6 | 31.30 | 2.30 |
| Compact, 140,360 IDs | 84.7 | 31.82 | 2.36 |

The most consistent change was the shorter draft preparation. The
FlashInfer control had a pageable read in 49 of 50 complete decode
intervals. With Triton draft attention there were zero in 46 intervals.
The median gap from draft preparation to the first matrix multiply fell
from 1.34–1.85 ms to 5–6 µs across the 8K, JSONL and four-request traces.
The default profile uses the image's existing Triton attention with tensor
descriptors disabled. Forcing descriptors triggered a compiler error in
`triton_unified_attention.py` on this Thor.

The fused verification policy also removes intermediate tensors and
multiple kernel launches. In a separate four-request microbenchmark, 500
calls averaged 220 µs for eager operations and 14 µs for the fused version.
It matched all 8,206 tested widths with permuted slots, greedy and sampled
requests and missing candidates. Floating-point rounding close to a cutoff
can still change the chosen width. The serving experiment above did not
resolve a gain from fusion alone.

The 140,360-row screen retained the restricted BF16 reference's entire
top-k on random inputs at (rows, k) of (1, 1), (8, 20), (16, 22) and
(32, 32). The GPU test compared every finite score with a tolerance of
1% relative plus 0.0001 absolute. The sampler mask matched the full-layout
reference at k=20 and p=0.95. Direct causal FP32 attention and the paged
BF16 draft kernel differed by at most 0.20% in relative L2 norm across
the tested layouts, including page boundaries and positions through 512K.

**Answer quality.** The default Latin profile matched 11/16 answers with
thinking disabled, 14/16 on high and 16/16 on low. Compact scored 6/16,
14/16 and 14/16 respectively. The compact low-effort misses added extra
text or Markdown. With thinking disabled it also got Python slices wrong.
Both profiles passed the 36,144-token schema retrieval, six minimum-length
tests and concurrent requests with changing sampling constraints. Compact
passed all four tool calls after the ASCII merges were restored. The
small test set does not establish quality parity.

## Current bottlenecks

These measurements predate the fused prefill and wide FP8 changes in
`e60eada`. Percentages use summed kernel time inside complete Latin
decode steps. They exclude the initial prefill and the final incomplete
step. The four-request trace includes the tail as requests finish. Times
on separate CUDA streams can overlap. They do not measure achieved memory
bandwidth or guarantee a particular end-to-end speedup.

| Kernel group | Single, 8K event log | Single, JSONL | Four sampled requests |
| --- | ---: | ---: | ---: |
| Routed NVFP4 expert GEMMs | 28.2% | 43.8% | 38.7% |
| Small FP8 matrix kernels and split reductions | 31.7% | 27.8% | 9.4% |
| CUTLASS FP8 | <0.1% | <0.1% | 14.2% |
| Gated DeltaNet decode | 2.8% | 2.0% | 8.3% |
| Target screen, selection and exact rescore | 6.5% | 5.1% | 6.9% |
| QSA kernels | 4.1% | 2.2% | 0.7% |
| Draft vocabulary screen | 2.3% | 2.0% | 1.6% |
| Draft attention | 1.2% | 0.1% | 0.1% |

The Latin profile had no pageable reads during draft preparation in all 50
complete intervals. The fraction of step time without a recorded kernel,
copy or memset was 0.7–1.2%. The board reported MAXN mode 0. Its clocks
still scale with demand. The GPU ran at its 1,575 MHz ceiling in 23 of 24
one-second samples during greedy completions. Clock frequency alone
cannot identify a memory bandwidth limit.

The most promising levers are expert traffic and the cost per accepted
proposal. Across the six-run serving benchmark at all three concurrencies,
the default accepted 1,551 of 2,370 first proposals, then 983, 625, 369,
215, 123 and 68 at subsequent positions. A seventh token helped on only
2.9% of those steps. Repeated JSONL accepted nearly seven proposals per
step, so a fixed short draft would sacrifice much of that gain.

### Testing whether fewer verifications help

In an isolated Latin trial we changed the sampled cutoff only while three
or four requests were active. The server recorded a histogram of proposed
widths on the GPU. Each width includes one target position. Eight seeds
each ran all three cutoffs in randomized order. Each run generated 128
tokens for four simultaneous 2,048-token prompts with a common event log
and four different tasks. These custom streaming rates use the time from
the first emitted chunk to the last completion. The llama-benchy numbers
above use a different client and workload.

| Cutoff | Mean planned width at 3+ requests | Accepted per draft, all requests | Total tok/s | Pairs faster than 0.03 |
| --- | ---: | ---: | ---: | ---: |
| 0.03 | 4.29 | 1.40 | 145.6 | — |
| 0.12 | 3.45 | 1.43 | 163.6 | 6/8 |
| 0.30 | 2.57 | 1.14 | 149.4 | 4/8 |

The middle cutoff reduced planned width by 19.5%. The model routes each
live row to eight of 256 experts in each of 40 layers. A reduction of
0.835 rows corresponds to roughly 267 fewer expert assignments per
eligible request step if every plan is applied. These are predicted
widths. Mixed prefills and shorter drafts can bypass the padding mask.
Weight reuse across rows and kernel tile padding also affect memory
traffic. The test did not measure physical DRAM bytes.

The gain did not carry over to a separate six-run llama-benchy check at
concurrency four. With the 0.12 cutoff for sampled batches of at least
three, that check averaged 154.0 ± 7.4 tok/s against 159.5 ± 5.4 in the
original Latin run (mean ± run standard deviation). The launcher keeps
0.03. Under three requests the trial and the launcher used the same policy.

## Long-context profiling

Run `./run-qwen4-good.sh --bench-long` against an idle server. The
default workload generates deterministic incident records, inserts a
verification code at the midpoint and asks for Python to analyze the
records. It measures the first request with a fresh prefix, repeats with
the same prefix and then asks for the code. The launcher also tests an
edit at 80% of the prompt. Regular timed requests sample 128 tokens
and edits sample 64 with temperature 1, top-k 20 and top-p 0.95. Cache hits come
from the engine counters. Time to first token includes transport of the
token IDs, scheduling, prefill and initial decoding. To save timings, use
[bench_context.py](bench_context.py) directly.

```bash
python3 -B kernels/qwen4/tuning/bench_context.py --edit --out /tmp/contexts.json
```

For source review, pass `--source path/to/corpus.py --lengths 102400`.
The file must tokenize to at least the requested context less the short
task and marker. The benchmark sends the source to the configured endpoint.
The source workload asks for tests of the scheduling code.

On a private server with Torch CUDA profiling enabled, add `--profile`.
After all timings for each prompt length, a separate 48-token generation
changes the first input token to measure cold prefill and steady decode.
Profiled rates are excluded from the timing results. Summarize the
server's compressed or uncompressed traces with

```bash
python3 -B kernels/qwen4/tuning/trace_context.py /path/to/ctx*.pt.trace.json.gz
```

The analyzer separates prefill at the first target screen after the last
QSA prefill kernel. It counts only complete intervals between target screens
with both draft preparation and draft gathering. Kernel groups use name
matches and report percentages of summed kernel time. Cache hits and time
to first token should be checked alongside those timings.

### Long prompts on Thor

[Per-request timings and CUDA kernel groups](results/dec15-thor-context.json)
cover one active request on the four-slot server before `e60eada`. Each row uses one
uncached generation and two repeats. Repeats used different sampling seeds.
The repeated first-token time is their median. Decode rates exclude the
first token and pool the remaining tokens over elapsed generation time.
The 100K source workload used Python from the pinned image's vLLM GPU
worker, asking for scheduling tests. The two profiles used separately
tagged prefixes. Each timed prompt contained exactly the indicated number
of token IDs. These tests exclude the time to tokenize the corpus.

| Profile and workload | Input | Cold first token | Repeated first token | Reused tokens | Cold decode tok/s | Repeat decode tok/s | Pooled tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Latin, incident logs | 8,192 | 1.51 s | 0.245 s | 7,296 | 82.1 | 111.3 | 99.5 |
| Latin, incident logs | 32,768 | 6.23 s | 0.270 s | 31,616 | 82.4 | 106.3 | 96.9 |
| Latin, incident logs | 102,400 | 18.32 s | 0.271 s | 102,144 | 92.2 | 90.9 | 91.3 |
| Latin, Python | 102,400 | 18.29 s | 0.256 s | 102,144 | 68.7 | 91.9 | 82.6 |
| Compact, Python | 102,400 | 18.24 s | 0.252 s | 102,144 | 85.8 | 85.9 | 85.9 |

**Time to first token dominates a new 100K request.** Keeping the shared
prefix byte-for-byte stable can save about 18 seconds on the next turn if
its KV blocks remain cached. Changes early in the prompt or cache eviction
can erase that benefit. Throughput varied with accepted proposals.
Neither the cold nor repeated columns isolate a cache effect on generation.

The separate Latin profiles used zero cached prompt tokens. Sparse
attention grew from 16.1% to 19.1% of prefill kernel time on the log
archive. At 102,400 tokens, GDN prefill and convolution accounted for
18.3%, hyperconnection mixing and normalization for 17.3%, and activation
quantization for 7.1%. Python gave a similar breakdown. These traces
motivated the [fused prefill path](#what-changes-on-the-gpu).
The QSA index scoring kernel alone accounted for 1.7% of 100K log prefill.

Once generation began on the two 100K inputs, routed expert and small FP8
matrix kernels still accounted for 54–56% of summed GPU kernel time. Sparse
attention took about 4.3%, top-512 selection about 3% and QSA index scoring
about 1%. A faster output head has little leverage on cold prefill because
the target screen takes under 0.2% of those kernel times.

**Retrieval depends on the request.** For the raw completion follow-up,
Latin emitted the code at 8K but missed it at 32K and on both 100K inputs.
Compact emitted the code on the 100K source follow-up. For a separate chat
check we placed the marker into the generated logs and asked for only the
code in a single user message. At 32,813 and 102,445 total input tokens,
Latin returned exactly the requested value with both low and default
reasoning, at temperature zero. The chat framing, prompt layout and
generation budget differ from the raw completion. Four successful replies
cannot establish general long-context recall. To run both kinds of check
on an idle server, use

```bash
python3 -B kernels/qwen4/tuning/bench_context.py --lengths 32768 102400 \
  --chat-check --out /tmp/long-chat.json
```

## Editing long prompts

The largest gain in [the paired runs](results/dec15-thor-edits.json) came
from keeping intermediate cache checkpoints. When the prompt changed at
token 82,000, vLLM reused 80,256 tokens from the earlier request. The
previous Latin server had to compute the whole prompt again. See
[time through the last token](THOR_LESSONS.md#what-the-user-waits-for)
for the effect on a complete request.

| One connection, 102,400 input tokens | Previous Latin | Updated Latin | Previous settings rerun |
| --- | ---: | ---: | ---: |
| First token after editing logs | 20.19 s | 3.85 s | 18.15 s |
| First token after editing Python | 20.61 s | 3.90 s | 18.35 s |
| Mean first token on new prompts | 19.74 s | 17.42 s | 18.21 s |
| Mean first token on identical repeats | 0.261 s | 0.243 s | 0.239 s |
| Generation on logs | 79.0 tok/s | 90.7 tok/s | 112.2 tok/s |
| Generation on Python | 79.9 tok/s | 88.7 tok/s | 79.6 tok/s |
| Generation across both workloads | 79.4 tok/s | 89.7 tok/s | 93.1 tok/s |

After repeating the original settings with `QWEN4_THOR_LONG=0`, both
edits still saved over 14 seconds with the update. Time to first token
on new prompts improved by 4–12% compared with the two controls. The
three runs do not establish an overall generation speedup.

Each launcher served two new prompts per workload and two repeats per
prompt on an idle Thor. Each generated 192 tokens with seeds 851, 852
and 853. The first round also changed eight input tokens and generated
64 more tokens per workload. The edit timings are individual observations.
The generation rates pool tokens after the first over generation time for
the 12 regular requests. The tests used the same input IDs between versions
and excluded tokenization. They used separate server starts and dynamic
clocks. Estimated verification step times in table order were 32.46,
30.53 and 30.12 ms. Accepted tokens per draft were 1.61, 1.76 and
1.84. Despite matching seeds, the 12 sampled outputs all differed
between the two control runs and between each control and the update.
These tests cannot separate clock changes, acceptance variation and
kernel gains.

### Full 512K window

A separate check filled the 524,288-token window with 524,160 incident
archive tokens and 128 generated tokens. Time to first token was 98.90 s
on the new prompt and 0.378 s on the repeat, which reused 524,096 tokens.
An edit after token 419,328 reused 415,872 tokens and took 23.45 s to
first token. The raw retrieval check found the code in the middle.
This was one client on the updated server. Four simultaneous full windows
were not tested.

### Short requests and answer checks

The six-run means below measure total output tokens/s during generation.
Each request has 2,048 input tokens and 128 generated tokens. The standard
`--bench` chooses random prompt offsets. The fixed client uses seed 42 for
prompt offsets and UUIDs. Server sampling and board clocks still vary.

| Short requests | One client | Two clients | Four clients |
| --- | ---: | ---: | ---: |
| Previous Latin, standard | 89.30 | 132.24 | 187.90 |
| Updated Latin, standard | 95.55 | 139.95 | 182.34 |
| Previous Latin, earlier fixed client | 79.27 | 116.80 | 159.46 |
| Updated Latin, fixed client | 91.97 | 136.57 | 181.05 |
| Previous settings rerun, fixed client | 95.87 | 132.71 | 183.84 |

The fixed-client rerun used the same rollback as the long tests.
With four clients the update was 2.79 tok/s slower than the rerun.
The standard deviations were 7.80 and 3.72 tok/s respectively. These
measurements show no consistent gain for short requests.

At 32,768 and 102,400 tokens, chat returned the exact verification code
with both low and default reasoning. Replacing the code at the midpoint
produced the new answer in both cases while reusing 14,592 and 51,072
tokens respectively. Both raw completions contained their codes in this
run. Earlier raw completion tests sometimes missed the 100K code.

On the 16 short questions, default and low reasoning each got 14 exact
answers. Both default misses included the right answer with extra formatting
or explanation. Low reasoning made one substantive error. With reasoning
off only eight answers matched. No response was truncated. These checks
cover a small sample and cannot establish general quality parity.

### Cache behavior

For the pinned BF16 recurrent state and FP8 attention cache, vLLM
aligns blocks to 1,216 tokens. Its usual 8,192-token budget fits six
blocks per long prefill chunk. The previous retention interval of zero
preserved the final replay boundary but could drop earlier recurrent
states. Setting the retention interval to one block keeps the aligned
checkpoints that prefill actually produces. An 80,256-token hit is
eleven 7,296-token chunks. Exact repeats reused 102,144 tokens in both
versions. DFlash sliding-window attention requires block-aligned lookup,
so the launcher leaves the hash unit alone. An explicit recurrent state
dtype override leaves retention to vLLM because the alignment can change.

Reuse still requires an identical token prefix and resident cache blocks.
Additional checkpoints take space in the existing cache and can be
evicted under pressure. When building requests, keep the system message,
tool definitions and unchanged source text stable if their meaning allows
it. A changing timestamp at the start can invalidate everything after it.
The launcher preserves message order, tool semantics and all user content.

### What changes on the GPU

* [Hyperconnections](thor_prefill.py) combine the residual, normalize
  each stream and quantize the result in one kernel for eligible batches
  of at least 512 rows. The FP8 down projection consumes the quantized
  values and column-major scales directly. The gate reconstructs the
  rounded BF16 values from the residual, inverse RMS and norm weights.
  This saves a separate read and write of 114 MiB each per 7,296-row
  invocation. Across 79 projections and 14 such chunks this avoids about
  246 GiB of logical BF16 buffer traffic. Actual DRAM savings depend on
  caching, extra norm weight reads and other traffic.
* [Wide FP8 projections](thor_decode.py) quantize the 2,048 input
  channels once per row and share those values across output tiles.
  The kernel covers 9,216 and 12,288 output channels at up to 16 rows.
  Smaller projections retain the existing kernel with quantization
  inside the multiply.

The [prefill check](check_prefill.py) compared residuals, activation bytes,
scales and gated outputs at five row counts, with both shared and separate
norm weights and with and without injection. All 20 cases matched byte
for byte. The median time for the tested operations on 7,296 rows went
from 3.31 to 2.35 ms. The two projections between normalization and gate
mixing were excluded from this isolated timing.

The [decode check](check_decode.py) compared 24 wide FP8 projections
against the previous small-batch path. All BF16 outputs matched exactly.
At eight rows the median fell from 70 to 29 µs for 9,216 outputs and
from 111 to 58 µs for 12,288 outputs. At 16 rows the corresponding
timings went from 74 to 31 µs and from 63 to 51 µs.
The timing loop reuses weights and can benefit from hardware caches.
Layer-to-layer speedups in the server can be smaller.

### Trials left out of the default

The original FlashInfer NVFP4 expert kernels remain active. Matching
256 by 128 tiles across two thread blocks initially looked promising.
In a shuffled sweep of 16 tactics and two alternate output clearing
settings, the two-block version took 1.25 ms versus 1.21 ms for the
original 128 by 128 tiles at 32 rows. It also lost on all three
eight-row trials. Other choices varied with the routing sample. The
deterministic finalize check matched exactly at six batch sizes. The
usual atomic sums had similar rounding error for both versions.

For sparse attention, a separate physical-slot lookup kept the tested
outputs exact but failed to consistently improve long prefill. The
alternative paired FP8 loads regrouped floating-point sums and changed
outputs. The launcher retains the original sparse attention kernel.
No checkpoint, vocabulary, routing or speculative threshold changes
were needed for this round.

### Reproducing the checks

Use the default launcher for the new settings. For a comparison restart
with `QWEN4_THOR_LONG=0 ./run-qwen4-good.sh --original`. With each server idle run

```bash
./run-qwen4-good.sh --audit
./run-qwen4-good.sh --bench-long
./run-qwen4-good.sh --bench
./run-qwen4-good.sh --quality
python3 -B kernels/qwen4/tuning/bench_context.py --lengths 32768 102400 \
    --edit --chat-check --out /tmp/edited-chat.json
python3 -B kernels/qwen4/tuning/bench_context.py --lengths 524160 \
    --tokens 128 --warm-runs 1 --edit --out /tmp/full-window.json
```

The [paired study procedure](THOR_LESSONS.md#how-to-compare-the-next-change)
includes the exact source corpus and the edit at token 82,000. The
standard long test edits the prompt at 80% of its length. Adding
`--chat-check` also substitutes a new verification code halfway through
the conversation and checks that the server answers with the new value.
Run the numerical checks separately on an idle GPU. These need the pinned
image and no model weights.

```bash
docker run --rm --pull=never --runtime runc --network none \
    -v "$PWD:/repo:ro" -w /repo --entrypoint python3 vllmqwen-mjolnir:qwen4-pr92 \
    -B -m unittest discover -s tests -p test_qwen4_long.py -v
docker run --rm --pull=never --runtime nvidia \
    -e 'NVIDIA_REQUIRE_CUDA=cuda>=13.0' -e CUTE_DSL_ARCH=sm_110a \
    -e VLLM_TRITON_USE_TD=0 -v "$PWD/kernels/qwen4/tuning:/t:ro" \
    --entrypoint bash vllmqwen-mjolnir:qwen4-pr92 \
    -c 'python3 -Bu /t/check_prefill.py && python3 -Bu /t/check_decode.py --time'
```
