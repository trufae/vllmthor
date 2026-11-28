# Give frequent code tokens room in the 32K DSpark shortlist

Full-vocabulary drafting previously needed 315 verifier blocks to generate 1,536 fixed code tokens. The fixed 32K shortlist needed 405 for the same output. This experiment keeps the 32,768-row draft kernels and changes which tokens they can propose. The default selector first takes conversation controls and frequent tokens from the current prompt, then fills the remaining rows from two tokenizer ID ranges. The candidate inserts a fixed list of code tokens immediately before those ranges. The full target still scores and verifies every position. [Vocabulary implementation](../../verified_vocab.py) · [Full-vocabulary comparison](experiment-native-policies.md#full-vocabulary-greedy-result)

**Keep seven proposals and stock expert tiles. Carry 1,024 code-ranked rows forward as the shortlist candidate.** Against the fresh zero-row control it added 9.00% mixed checked tok/s, 23.39% on the fixed code prompt, and 1.08% on identical real provider calls. Both solved the same two of five edits, with one wrong and four missing factual fields in each. The five-edit total fell 6.48 CLI s, but time on the two successful edits together rose 2.58 s. The one sweep supports a modest inference gain. The [held-out edits on aHolyC and Parla](experiment-shortlist-heldout-edits.md) test whether time to a working edit or success rate improves on additional repositories. Four thousand ninety-six rows lost the escaping fix. [Four-arm results](../results/code-vocab-comparison.json) · [Identical provider calls](../results/code-vocab-common-requests.json)

## Fitting and held-out coverage

FR-Spec reported a 1.12× average speedup over EAGLE-2 using a vocabulary ranked by token frequency. Ben Shoham measured coverage on assistant responses and modeled the projection cost as vocabulary size changed. Light already uses a reduced draft head, so this trial holds the projection size fixed and measures whether different rows increase verified tokens per block. The training inputs here are source files. Pocket Mai's tool calls and reasoning provide the transfer test. [FR-Spec, ACL 2025](https://aclanthology.org/2025.acl-long.198/) · [Balancing Coverage and Draft Latency](https://arxiv.org/abs/2603.05210)

The builder counted 678,804 tokens in 288 tracked files from pinned V, Pocket Mai and PicoClaw checkouts. For each repository it took the first 96 eligible paths in SHA-256 order. Eligible files were source or Markdown between 128 bytes and 48 KiB, outside third-party directories. It ranked tokens absent from the empty-prompt stock shortlist by frequency with token ID as a deterministic tiebreaker. The experiment reserves 256, 1,024 or 4,096 rows for the highest-ranked tokens. Pinned revisions, paths, counts, the tokenizer hash and ranked IDs are in the result. [Builder](../build_code_vocab.py) · [Frozen rankings and coverage](../results/code-vocab-prior.json)

| Occurrences outside the fixed-size shortlist | Stock | 256 ranked rows | 1,024 ranked rows | 4,096 ranked rows |
| --- | ---: | ---: | ---: | ---: |
| 96 held-out Mai source files, 278,651 tokens, empty prompt | 74,269 | 23,728 | 15,038 | 6,808 |
| Generated code, 512 tokens, actual rendered prompt | 61 | 22 | 10 | 7 |
| Generated prose, 512 tokens, actual rendered prompt | 44 | 37 | 38 | 30 |
| Generated math, 512 tokens, actual rendered prompt | 86 | 42 | 40 | 35 |

The generated replies are the first saved repetitions of the existing checked requests. At 4,096 rows the code shortlist recovered 55 occurrences and displaced one. On prose it recovered 24 and displaced ten. Mai and the generated replies supplied no training counts. These measurements establish which tokens can be proposed. A token entering the shortlist can still lose to another draft token. Verifier blocks and measured wall time determine the speed result.

Common Python formatting accounted for much of the code gain. A single token for two newlines occurred ten times, a space followed by an equals sign eight times, a space followed by an arrow five times, and an empty pair of parentheses four times. All four previously fell outside the prompt's shortlist. [Saved code IDs](../results/checked-512.json) · [Ranked token IDs](../results/code-vocab-prior.json)

## Pocket Mai comparison

Run 256, 1,024 and 4,096 rows followed by a fresh stock control. All four use fixed seven proposals, fixed 32K, stock expert tiles and the same workspace paths. Test the nine fixed replays, three sdb fixes, two acr fixes, twelve factual questions and four test-status reports. Record verifier blocks, exact input/output digests on comparable turns, provider output tokens, first-pass and reviewed eventual passes, elapsed time including failures, wrong fields and omissions. Compare the actual tests and diff with any claim of a successful fix. All four settings completed the graded tasks.

The optional coverage trace counts emitted IDs outside the actual fixed shortlist on each measured native chat call, including reasoning and tool output from the model. The paired replay report totals those misses and measured tokens for each attempt. This tests whether the offline coverage gain transfers to the agent's generated work. The timer for the handler ends before computing the count. The client's elapsed time includes the instrumentation in each arm. [Chat trace](../../chat.py) · [Request ledger comparison](../compare_agent_replays.py)

```sh
python3 light/experiments/build_code_vocab.py /tmp/code-vocab-prior.json --repo-root /path/to/checkouts --hub /path/to/models--thinkingmachines--Inkling-2-Mini
light/run-inkling-light.sh --sampler native --draft-metrics --trace-chat-ids --trace-vocab-coverage --draft-vocab 32768 --draft-code-rows 1024
python3 light/experiments/benchmark.py /tmp/code-rows-checked.json --engine light --checked-only --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py /tmp/code-rows-sdb.json --repo ~/prg/sdb --diagnose-first --tasks recursive_output terminal_flags generated_escapes --workspace-root /tmp/code-rows-workspaces
python3 light/experiments/pmai_edit_benchmark.py /tmp/code-rows-acr.json --edit patch --workspace-root /tmp/code-rows-workspaces
python3 light/experiments/pmai_claim_benchmark.py /tmp/code-rows-claims.json --balanced --behavior --workspace-root /tmp/code-rows-workspaces
python3 light/experiments/pmai_status_benchmark.py /tmp/code-rows-status.json --workspace-root /tmp/code-rows-workspaces
```

## Verified blocks on the 256-row pilot

All nine checked requests returned the same token IDs with 256 reserved rows as with the earlier 32K and full-vocabulary stock-tile controls. Each workload generated 1,536 tokens across three repeats. Reserving 256 rows reduced code verifier blocks from 405 to 336 and raised code throughput from 73.42 to 86.55 tok/s. Across the three workloads it reached 56.32 tok/s versus 52.36 for that earlier 32K run. The fresh zero-row control subsequently reproduced the 405 code blocks and reached 72.58 code tok/s. [256-row run](../results/native-code-prior-256-checked.json) · [Earlier fixed 32K](../results/native-tiles-stock-open-checked.json) · [Full vocabulary](../results/native-full-tiles-control-checked.json)

| Workload | Measured blocks, stock / 256 rows | Minimum blocks on those IDs, stock / 256 / 1,024 / 4,096 / full | Measured tok/s, stock / 256 |
| --- | ---: | ---: | ---: |
| Code | 405 / 336 | 282 / 222 / 204 / 204 / 192 | 73.42 / 86.55 |
| Prose | 759 / 741 | 249 / 240 / 243 / 240 / 192 | 41.80 / 42.53 |
| Math | 630 / 573 | 339 / 252 / 249 / 246 / 192 | 50.63 / 54.94 |

The minimum uses the actual output IDs and the shortlist for that rendered prompt. Give the first target token for free. From each block start, accept up to seven consecutive eligible tokens, then emit one unrestricted target token for the correction or bonus. Advancing to the furthest reachable position minimizes the number of blocks because the next reachable endpoint cannot move backward as the starting position moves forward. An exhaustive shortest-path check agreed for every binary membership pattern up to length ten at depths one through four. This oracle assumes perfect prediction inside the shortlist. [Calculation](../measure_vocab_blocks.py) · [Counts and output digests](../results/code-vocab-block-limits.json)

On code, increasing the reserve from 1,024 to 4,096 rows recovers three more token occurrences per 512-token reply but leaves the minimum block count unchanged. On prose the extra code entries in the 1,024-row list make the bound slightly worse than at 256. In the live larger-row comparisons the measured code block count fell from 324 to 321. For any later shortlist fit, evaluate how many verifier blocks a recovered token can save on held-out sequences alongside frequency.

### What the fresh stock control establishes on fixed prompts

Every shortlist matched all 4,608 stock output IDs. Reserving 1,024 rows reduced verifier blocks from 1,794 to 1,641 and took 81.26 s instead of 88.57 s. Across the four configurations HTTP wall time per verifier block stayed within 49.37–49.59 ms, including prefill and request overhead. The observed speed gain came from more committed tokens per block. The metric below divides total time by all recorded blocks, so it includes more than the individual GPU kernel duration. [Fresh stock replays](../results/native-code-prior-stock-checked.json) · [Verifier block accounting](../results/code-vocab-block-limits.json)

| Reserved rows | Verifier blocks | Output tokens per block | HTTP wall ms per block | Mixed checked tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,794 | 2.569 | 49.37 | 52.02 |
| 256 | 1,650 | 2.793 | 49.59 | 56.32 |
| 1,024 | 1,641 | 2.808 | 49.52 | 56.71 |
| 4,096 | 1,626 | 2.834 | 49.43 | 57.33 |

## Pocket Mai results

| Fixed 32K configuration | Checked code / mixed tok/s | First / reviewed fixes of 5 | All five edits, CLI s | Edits, output tok/CLI s | Factual fields wrong / missing of 44 | Status fields wrong / missing of 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier stock | 73.42 / 52.36 | 1 / 2 | 549.30 | 63.02 | 1 / 4 | 0 / 1 |
| 256 ranked rows | 86.55 / 56.32 | 1 / 2 | 532.35 | 61.87 | 1 / 4 | 0 / 1 |
| 1,024 ranked rows | 89.55 / 56.71 | 1 / 2 | 503.92 | 62.22 | 1 / 4 | 0 / 1 |
| 4,096 ranked rows | 90.49 / 57.33 | 1 / 1 | 488.12 | 63.63 | 1 / 4 | 0 / 1 |
| Fresh stock | 72.58 / 52.02 | 1 / 2 | 510.39 | 63.20 | 1 / 4 | 0 / 1 |

The fixed code rate covers three repeats of the same code prompt. The mixed rate includes three repeats each of code, prose and math. The edit rate covers every generated token, including reasoning and unsuccessful attempts, across five distinct repository issues. Each reviewed success had a supported completion report. No arm in the table claimed a fix that the tests contradicted. [Reviewed edit outcomes](../results/native-edit-outcomes.json)

All four configurations shared 108 identical provider calls from 27 of 29 paired attempts. They emitted 19,037 tokens on the same rendered inputs, with the same output IDs, cache counts, settings and response metadata. Across those calls:

| Ranked rows | Output tokens outside the shortlist | Handler seconds | Output tok/handler s | Throughput change vs stock |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 612 | 311.17 | 61.18 | — |
| 256 | 420 | 309.55 | 61.50 | +0.53% |
| 1,024 | 343 | 307.86 | 61.84 | +1.08% |
| 4,096 | 279 | 306.15 | 62.18 | +1.64% |

Each pair stops at the first diverging call, and this table takes the prefix common to all four. It excludes later different work, which the five-edit CLI totals still charge. The 1,024-row run reached 14.29 reviewed fixes per CLI hour versus 14.11 stock, 13.53 at 256 and 7.38 at 4,096. The fresh stock run took 521.18 s through independent tests versus 514.85 s at 1,024. [Four-way matched calls](../results/code-vocab-common-requests.json) · [Stock versus 256](../results/code-prior-256-agent-replay.json) · [Stock versus 1,024](../results/code-prior-1024-agent-replay.json) · [Stock versus 4,096](../results/code-prior-4096-agent-replay.json)

The 256-row run solved the acr clone-depth edit on its first attempt (13.82 CLI s) and the sdb escaping edit after one repair (92.93 CLI s across both attempts). The latter's diff changed both exporters and passed the public and held-out checks. The other three edits failed. Across all five tasks the client used 532.35 s, including failures, vs 549.30 s for the earlier stock 32K run that solved the same two. The earlier acr fixture was dated differently. The fresh stock and all reserved-row runs use the same committed fixture date. [sdb diffs and tests](../results/native-code-prior-256-patch.json) · [acr diffs and tests](../results/native-code-prior-256-acr.json)

The 256-row run recorded 543.06 s across all five tasks when timing through both independent test suites and including the initial public diagnostic. For the two successful edits that measure was 14.46 s for clone depth and 96.16 s for escaping. Installation and generation of the upstream reference fixtures are excluded. Earlier acr transcripts do not have this timer. [Timing and completion grades](../results/native-edit-outcomes.json)

The new shortlist passed ten of twelve factual questions, with 39 correct fields, one wrong and four missing. It gave 33 for the numeric accessor. The execution oracle returned 11. All four missing fields were on the stack question. The four test-status responses had 15/16 correct fields and one omission. These counts matched the earlier stock 32K result. No edit was reported complete that the project tests contradicted. [Factual answers](../results/native-code-prior-256-expanded-claims.json) · [Test-status reports](../results/native-code-prior-256-status.json)

To separate model speed from a change in the amount of work, compare the initial provider calls in each attempt, stopping at the first different input or output digest, cache count, sampling request size or result metadata. The full-vocabulary stock control and 256-row run had 111 such calls across 28 of 29 paired attempts. Both emitted 18,020 tokens in those calls. The summed handler time was 283.85 s for full vocabulary and 279.56 s for 256 rows, a 1.54% throughput advantage on this subset. The matching requests include prefill and decoding. The whole-client totals above also charge diverging work. The fresh 32K stock comparison uses the same measurement. [Per-attempt matched calls](../results/code-prior-256-full-control-agent-replay.json)

The 256-row run also reproduced the stock 512-token math answer exactly. Its Euclid argument and concrete values 31 and 211 were correct. It stopped before completing either alternative argument. The first 24 checked reports contained five distinct math answers. All had correct numerical values, and none finished the full request within the cap. The wider K=128 tile's output used an invalid premise to justify existence of the prime divisor. [Five distinct answers and arithmetic checks](../results/fixed-math-review.json)

### 1,024 reserved rows

All nine outputs again matched stock. With 1,024 rows the code prompt used 324 verifier blocks and reached **89.55 tok/s**, versus 336 blocks and 86.55 tok/s at 256. Prose used three extra blocks (744) and reached 42.42 versus 42.53 tok/s. Math stayed at 573 blocks, with 55.06 versus 54.94 tok/s. The mixed rate was 56.71 versus 56.32 tok/s, a 0.69% increase. All three code replays generated identical IDs at both sizes. [1,024-row measurements](../results/native-code-prior-1024-checked.json) · [Same-output block limits](../results/code-vocab-block-limits.json)

The 1,024-row run solved the same two edits as the 256-row run and completed all five in 503.92 CLI s, 28.43 s sooner. The two successful edits together took 110.12 CLI s versus 106.75 s at 256. Most of the total saving came on the failed checkout-reuse task (249.79 vs 280.94 CLI s). Across the five edits the 1,024-row run emitted 31,355 tokens versus 32,935. Timing through the independent tests gave 514.85 vs 543.06 s. [1,024-row sdb attempts](../results/native-code-prior-1024-patch.json) · [1,024-row acr attempts](../results/native-code-prior-1024-acr.json)

Both sizes missed the same four stack fields, gave the same wrong numeric accessor result and omitted one test-status field. Across both suites they answered 13/16 questions fully correctly. For 28 of 29 paired attempts, at least the first provider call matched in input IDs, output IDs, cache counts and request parameters. Those 118 matching calls emitted 21,885 tokens. Increasing the reserve from 256 to 1,024 reduced tokens outside the shortlist from 474 to 390 (2.17% to 1.78%). The handlers took 347.38 vs 345.61 s, a 0.51% improvement in throughput on identical work. This is smaller than the 5.34% reduction in whole-edit CLI time, which included shorter generated trajectories. [Matched provider calls](../results/code-prior-256-1024-agent-replay.json) · [Factual grades](../results/native-code-prior-1024-expanded-claims.json) · [Status grades](../results/native-code-prior-1024-status.json)

### 4,096 reserved rows

All nine fixed outputs matched 1,024 rows. Across the three repeats per workload, verifier blocks fell from 324 to 321 for code, 744 to 738 for prose, and 573 to 567 for math. The larger reserve reached 90.49, 42.90 and 55.67 tok/s respectively, or 57.33 tok/s over all 4,608 tokens (+1.10% over 1,024 rows). The exact same generated LRU implementation passed all 900 reference operations. Its response had an unclosed final Markdown fence at the 512-token cap. Pocket Mai solved one of five edits, the first-attempt acr clone-depth fix. It recorded 488.12 CLI s and 498.43 s through the independent tests. This gave 7.38 reviewed fixes per CLI hour versus 14.29 at 1,024 rows. Factual and status grades were unchanged. [Fixed outputs and timings](../results/native-code-prior-4096-checked.json) · [Executable code checks](../results/fixed-code-semantics.json)

The 4,096-row run lost the escaping fix and went **0/3 on sdb**. For the first five sdb attempts all provider output IDs matched 1,024. On call four of the escaping repair, both arms received the same 10,084-token prompt with 7,680 cached tokens. At 1,024 rows the model patched both exporters, passed all tests and finished the repair in 61.67 s. At 4,096 it made two more reads, wrote no changes, gave no final answer and spent 109.27 s. The executable still returned a truncated string. Across the 36 common provider calls the 4,096-row run was 0.88% faster, yet the three edits cost 286.70 vs 240.42 CLI s and one fewer succeeded. [Provider-call divergence](../results/code-prior-1024-4096-agent-replay.json) · [Failed repair and tests](../results/native-code-prior-4096-patch.json)

Across all suites, 118 common calls emitted 21,885 tokens. Moving from 1,024 to 4,096 rows reduced out-of-shortlist tokens from 390 to 301 and handler time from 345.61 to 343.34 s (+0.66% throughput). The five-edit CLI total was 15.79 s shorter despite the lost fix because the failing acr checkout-reuse task ended 62.05 s sooner. [Per-call comparison](../results/code-prior-1024-4096-agent-replay.json) · [acr attempts](../results/native-code-prior-4096-acr.json) · [Factual fields](../results/native-code-prior-4096-expanded-claims.json)

The same repair prompt also appeared with 7,680 cached tokens in the earlier full-vocabulary and rolling-32K stock-tile controls. The full-vocabulary control produced the exact fourth-call output IDs seen at 4,096 rows and failed. The rolling control reproduced the exact fourth-call output IDs seen at 1,024 and passed. At 256 rows the fourth output digest was different from both, but it also made a successful patch call. The [controlled repair replay](experiment-shortlist-repair-replay.md) repeats this edit at 1,024 and 4,096 rows with a matched cache prefix and records the first differing output token and the boundaries of the native decode step. This would test how reproducibly a shortlist change affects the choice to read or patch. [Full-vocabulary request comparison](../results/code-prior-256-full-control-agent-replay.json) · [Rolling control attempts](../results/native-tiles-rolling-control-patch.json)

### What the shortlist changes about seven proposals

The 1,024-row shortlist accepted all seven proposals on **105/324 code blocks**, **3/744 prose blocks** and **12/573 math blocks**. At the stock 32K code shortlist the seventh proposal was accepted on 81/405 blocks. Later proposals became more useful on code as its vocabulary coverage improved. [Stock counters](../results/native-tiles-stock-open-checked.json) · [1,024-row counters](../results/native-code-prior-1024-checked.json)

Holding the measured block starts fixed, count one target token per block plus the accepted positions. Positions five through seven added 30.20% to positions one through four plus the target token on code, 2.61% on prose and 7.13% on math. An eighth position could only be reached after all seven matched. Even if it then always matched, the additional progress at those same starts would be at most 6.82%, 0.20% and 0.78% respectively. These are local limits on the sampled blocks. Changing width also changes future block starts and hardware cost. This makes elapsed time per committed token a better switching signal than the fraction of blocks accepting all seven by itself. [Adaptive-depth measurements](experiment-dspark-adaptive-depth.md)

The held-out stock/1,024/stock comparison finished. The three configurations each produced one fully working fix out of two and took 96.47, 100.65 and 95.13 CLI s. The 1,024-row result initially passed both frozen tests, then failed the independently reproduced multiline and nested initializer layouts. Seven identical real calls took 51.68 handler s, inside the 51.59–52.52 s stock range. Keep these ranked rows opt-in for agent use. [Held-out trials and source review](experiment-shortlist-heldout-edits.md)
