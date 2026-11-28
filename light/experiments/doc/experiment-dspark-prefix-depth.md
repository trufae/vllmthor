# Shorter DSpark prefixes on Thor

## Why seven

The checkpoint defines a block of eight positions. One is the known anchor. The draft backbone processes the block together and the local INT8 head projects all seven base-logit rows in one call. In the Markov head each winner becomes the previous token for the next state update. This requires seven successive decisions to generate this checkpoint's full proposal. The target checks the prefix in one batched pass. On an ordinary decode step it can commit the accepted prefix and one target token, up to eight tokens total. The checked-out Inkling speculator rejects adaptive verification and its model constructor enforces seven configured draft tokens. [Checkpoint configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/config.json) · [Inkling speculator](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/speculator.py) · [Inkling draft model](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/dspark.py)

## Would fewer steps improve throughput?

In a separate archived Thor trace covering 3,578 native blocks, the fraction accepting each successive position was **68.95%, 46.45%, 33.29%, 22.16%, 16.71%, 12.16% and 8.27%**. This was a full-vocabulary probabilistic draft on code, prose and math. The table reuses those seven-step prefixes to price a cut. Its GPU timing column is a separate 32K greedy microbenchmark using fixed synthetic latents, the base and fold INT8 projections and fused selection. [Archived counts and timed prefix samples](../results/selection-thor.json)

| Proposals kept | Expected tokens committed on the archived prefixes | Reduction in whole-block time needed to beat seven | Local projection + selection time on Thor |
| ---: | ---: | ---: | ---: |
| 3 | 2.487 | >19.26% | 387.52 µs |
| 4 | 2.708 | >12.06% | 415.69 µs |
| 5 | 2.876 | >6.63% | 439.55 µs |
| 6 | 2.997 | >2.69% | 467.94 µs |
| 7 | 3.080 | Reference | 493.18 µs |

For a prefix of length `k`, estimated progress is `1 + sum(P(position i is accepted), i=1..k)` on ordinary, nonterminal blocks. Compare that progress divided by the **entire block time**, including draft backbone, recurrent head, target verification and dispatch. Keeping four saved 77.50 µs in the measured head and would require a 12.06% shorter whole block under the archived acceptance mix. The measurements do not establish that four wins. Shorter blocks can also change subsequent anchor positions and expert routing.

## Four, six and seven proposals on Thor

The experimental `--draft-depth 4` runs the trained eight-position backbone and projects only the first four sample rows. It makes four recurrent Markov decisions. The checkpoint still declares seven speculative slots. Light sets vLLM's batch-size-one verification schedule to four, so the worker submits the four valid IDs and requests a five-row target decode graph. Seven uses the original head and eight-row target graph. All depth timing arms use greedy stock selection, INT8 draft weights, the 32K draft vocabulary and full-target verification. The first seven-proposal calibration used the production defaults. The matched sequence ran four, seven and six with identical diagnostic settings, a fresh engine and the same warmup for each profile. [Prefix head](../runtime/draft_depth.py) · [Engine settings](../../target.py)

On seeded synthetic tensors, the actual INT8 Markov head took **648.89 µs for seven positions and 544.49 µs for four**, a 104.40 µs saving (16.1%). Across 32 graph replays each at batch one and two, all 384 prefix IDs matched the native implementation and the head left the unused buffer slots untouched. Each replay changed the hidden states, context features and anchor IDs. In the deployed Torch 2.14 image a repeat measured 624.01 µs at seven, 582.58 µs at six and 511.42 µs at four. All 576 six-step prefix IDs and 384 four-step prefix IDs matched. The timings include the base projection, context projection, recurrent update, folded bias and stock selection at batch one. They exclude the backbone, target and scheduler. The reference methods and target graph-size lookup were checked against the arm64 deployment image. [GPU checker](../check_draft_depth.py) · [Raw timings and environment](../results/draft-depth-head.json)

Use `--draft-metrics` on a diagnostic run to record actual drafted/verified counts, accepted and verified IDs per position, and up to 64 target forward graph timings in milliseconds with their replay widths. For four, check that positions 5–7 receive zero verifications and that steady decode launches five-row target graphs. The GPU events surround the captured target forward. The output head, rejection sampler and draft pass occur outside that interval. The clock and counters can be inspected through `/health`; the sdb runner records the snapshots. [Metrics collection](../../target.py) · [Profile hook](../runtime/draft_depth.py)

The seven-proposal control ran the fixed rendered code, prose and math prompts three times each on the restarted server at checkpoint `c9d0283`. It produced 4,608 tokens at **52.79 checked tok/s**, including prefill and HTTP time. All nine token sequences matched the previous stock run. [Checked control](../results/draft-depth-7-checked.json)

| Fresh seven-proposal Pocket Mai control | Result after the repair | Provider output tokens | Total measured task time | Output / wall time |
| --- | --- | ---: | ---: | ---: |
| Recursive output filenames | Failed public and held-out checks | 2,952 | 48.90 s | 60.4 tok/s |
| Terminal flags | Failed public and held-out checks | 11,040 | 194.96 s | 56.6 tok/s |

Both Pocket Mai invocations for each task exited normally. The same stock configuration passed the recursive task after a repair in the earlier trial. The fresh real-task result is 0/2, despite identical token IDs on the separate fixed prompts. The parent and upstream regression controls passed the runner's expectations for both tasks. [Full attempts and grades](../results/draft-depth-7-sdb.json)

**Matched four versus seven.** With native counters enabled in both arms, four reached 56.61 checked tok/s and seven reached 53.11 (+6.6% across the three equal-length prompts). The median target forward fell from 43.14 ms at eight rows to 36.46 ms at five rows. All 64 samples per arm had the corresponding width. On the two Pocket Mai tasks the four-proposal server verified exactly four IDs per counted block, with zero verifications in positions 5–7. Seven solved the recursive output task after repair in 55.19 s and failed terminal flags in 164.27 s. Four failed both, taking 29.84 s and 117.87 s respectively. The four-proposal terminal run submitted no file diff. [Four checked replay](../results/draft-depth-4-checked.json) · [Four task grades](../results/draft-depth-4-sdb.json) · [Matched seven task grades](../results/draft-depth-7-matched-sdb.json)

**Tuning the depth.** We tried six because four lost coding throughput. Six produced exactly the same 512 output IDs as four on each fixed prompt, making their throughput directly comparable for identical generated work. Four beat six on every prompt. All three depths used the stock selector and warm kernels. The checked total weights all nine timed requests by their 512 output tokens. Per-prompt rates and target graph timings are medians.

| Proposals | Code tok/s | Prose tok/s | Math tok/s | Checked total tok/s | Target forward, median of 64 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | **74.46** | 42.37 | 51.31 | 53.11 | 43.14 ms |
| 6 | 69.82 | 41.40 | 53.94 | 52.59 | 42.07 ms |
| 4 | 71.43 | **45.98** | **57.79** | **56.61** | **36.46 ms** |

The six-proposal verifier replayed seven-row graphs. Removing only the seventh proposal saved 1.08 ms on the target forward. Removing three saved 6.68 ms. These are the first 64 graph replays during warmup with the fixed code prompt. [Six checked replay](../results/draft-depth-6-checked.json)

**Pocket Mai task results.** Times include the diagnostic, failed attempts, build and grading. The parent and the upstream reference fix were checked independently for each task. The six-proposal run solved recursive filenames on its first attempt in 26.40 s. Its terminal-flags run made no on-disk edit. The stock calibration and matched seven-proposal runs also differed on recursive filenames, so one success per profile is insufficient to select a coding default. [Matched seven grades](../results/draft-depth-7-matched-sdb.json) · [Six grades](../results/draft-depth-6-sdb.json) · [Four grades](../results/draft-depth-4-sdb.json)

| Proposals | Recursive output filenames | Provider output / task wall | Terminal flags | Provider output / task wall |
| ---: | --- | ---: | --- | ---: |
| 7 | Pass after repair, 55.19 s | 3,876 / 70.2 tok/s | Fail, 164.27 s | 9,382 / 57.1 tok/s |
| 6 | Pass first attempt, 26.40 s | 1,861 / 70.5 tok/s | Fail, 143.13 s | 8,617 / 60.2 tok/s |
| 4 | Fail, 29.84 s | 1,759 / 59.0 tok/s | Fail, 117.87 s | 7,377 / 62.6 tok/s |

**Token agreement.** Within each arm all three fixed-prompt repeats were deterministic. Between four and seven the first output IDs differed at zero-based positions 20 on code, 93 on prose and 20 on math. We asked each server for one target token on those exact prefixes. Both chose the four-proposal answer on code and the seven-proposal answer on prose and math. Across 25 one-token probes, including later positions along both continuations, the two servers agreed with each other on 24. The scores at these boundaries and their margins were not recorded. A default change would affect generated text. [Raw target-only probes and replay method](../results/draft-depth-probes.json)

**Why a single depth gives mixed results.** On the seven-proposal run the last position was accepted on 20.0% of code blocks, 0.4% of prose blocks and 1.9% of math blocks. The table uses HTTP wall time and provider output per recorded draft block. Seven uses three timed 512-token repeats, and four uses an additional warm repeat on the same prompt IDs to collect per-prompt counters. Model output length was fixed. The code completions differed between depths.

| Workload | Wall ms/block, 7 → 4 | Output tokens/block, 7 → 4 |
| --- | ---: | ---: |
| Code | 50.86 → 43.43 | 3.79 → 3.10 |
| Prose | 47.76 → 41.52 | 2.02 → 1.91 |
| Math | 47.48 → 41.22 | 2.44 → 2.38 |

The shorter code block saved 14.6% in time and lost 18.2% in progress. On prose and math, progress fell by less than the block time. This motivates measuring recent prefix acceptance for routing, especially when tool calls and prose share a response. [Four-proposal counters and probes](../results/draft-depth-probes.json) · [Seven-proposal counters](../results/draft-depth-7-matched-checked.json)

**Decision.** Keep seven as the coding default. Four led aggregate replay throughput, and six had the fastest passing patch on one historical bug. Replicate the successful six-proposal case on held-out repositories before promoting a depth. For a subsequent dynamic trial, use recent accepted-prefix lengths and whole-block times to choose four or seven before graph dispatch. Occasionally use seven to measure late-position acceptance in contexts usually routed to four. Compare against both fixed depths on held-out Pocket Mai tasks. [Dynamic Speculation Lookahead](https://arxiv.org/abs/2405.04304)

## What would eight or nine proposals buy?

The deployed checkpoint has one anchor and seven mask positions. Its vLLM model constructor requires exactly seven configured speculative tokens. An experiment with eight or nine therefore needs a source for one or two extra draft IDs and a target verification path that can score them. One candidate inside Light is to match the end of the seven-token draft against text already present in the request, append the next one or two IDs from that occurrence, and verify the whole prefix in one pass. The subsequent [eight-proposal](experiment-dspark-depth-8.md) and [nine-proposal](experiment-dspark-depth-9.md) trials ran this comparison with fixed-width verification. [Checkpoint and implementation](#why-seven)

The seven-proposal control gives a break-even estimate. Holding its first seven guesses and block starts fixed, an eighth guess can add a token only on blocks that accepted all seven. Two extra guesses can add at most two on those blocks. The table assumes every extra guess on an eligible block is correct. It shows the **maximum extra wall time per block**, averaged across all blocks, that a longer draft could spend and still tie seven. Compute it as measured ms/block × extra guesses × fraction accepting seven ÷ output tokens/block. [Per-prompt counts, output IDs and wall times](../results/draft-depth-7-matched-checked.json)

| Fixed prompt | Blocks accepting all seven | Extra budget for 8 | Extra budget for 9 |
| --- | ---: | ---: | ---: |
| Code | 81 / 405 (20.0%) | 2.68 ms/block | 5.36 ms/block |
| Prose | 3 / 759 (0.4%) | 0.09 ms/block | 0.19 ms/block |
| Math | 12 / 630 (1.9%) | 0.37 ms/block | 0.74 ms/block |

On the two real Pocket Mai tasks, all seven survived on 246/865 blocks (28.4%) for recursive filenames and 279/2,902 (9.6%) for terminal flags. The proposed adaptive four/seven trial remains open. To evaluate a longer draft, log what the suffix lookup would have proposed at each block and score it against subsequent target-checked IDs. If enough extensions match, time the actual longer verification shapes, then compare fixed seven with the conditional extension on held-out Pocket Mai patches. Record checked tok/s, test pass rate and time to a passing patch. [Pocket Mai task counters and grades](../results/draft-depth-7-matched-sdb.json)

## Reproduction

Run the prefix checker inside the patched image, then start each depth separately with stock selection. Collect the same counters on each timing arm. Each fresh engine warms all three prompts before the corresponding timed repeats. [Benchmark](../benchmark.py) · [Server flags](../../server.py)

```sh
python3 /work/light/experiments/check_draft_depth.py /tmp/depth-head.json
```

```sh
depth=4
light/run-inkling-light.sh --draft-depth "$depth" --draft-selection stock --draft-metrics
```

From a second shell, set `depth` to the running profile.

```sh
python3 light/experiments/benchmark.py "/tmp/checked-depth$depth.json" --engine light --checked-only --unchecked 0 \
  --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py "/tmp/sdb-depth$depth.json" --repo /path/to/sdb \
  --diagnose-first --tasks recursive_output terminal_flags
```

The six-proposal first-pass filename edit passed its public and upstream tests but reserved insufficient space for the C filename terminator. After checking that invariant, the six-proposal arm has **0/2** and the matched seven-proposal arm retains **1/2**. [Reviewed hashes and comparison](experiment-patch-readback.md)
