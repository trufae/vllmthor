# A code-trained draft head

**Implemented for trial.** The native path uses Inkling's seven DSpark proposal positions. Light also has a prompt-fitted draft head. A coding-specific proposer could improve acceptance for new identifiers, diffs and tool arguments. The target must verify every proposed ID in this comparison. [Existing fitted head](../../draft.py) · [Full-vocabulary policies](experiment-native-policies.md)

Collect frozen, teacher-verified coding trajectories and keep the training repositories disjoint from the tuning and held-out repositories. Store the commit, request, exact prefix and teacher token for each example. Measure the existing fitted head under verification before training a small residual head on the same draft features. Compare stock, prompt-fitted and offline-trained proposals against the same frozen target. Count accepted IDs at each depth and charge fitting, weight loading and updates to elapsed time.

Use real Pocket Mai patch and repository-question workloads for each arm. Record first and repaired passes, wrong API or completion claims, checked tok/s, and seconds to a passing patch. Collection and CPU fitting are complete. The live comparison starts with the trained code path at zero correction strength.

## Tool exhaustion during collection

The real Pocket Mai client read three lines of the first pinned V file in three successive tool calls during a scripted provider replay. It then asked for a final answer with no advertised tools, retaining the same trace group. Light accepted the first three training requests and rejected the fourth during normal preparation. The collector now accepts that final checked native text path. On the same four captured requests, all prepared prompt IDs, routing and headers matched the tracing-off control. The serving path also compares the generated token IDs directly with the scheduler's committed prefix before saving labels. This replay checks client and renderer behavior. It contains no model-generated training examples. [Before/after renderer results](../results/proposal-client-trace-replay.json) · [Checked chat path](../../chat.py)


## Verifying the actual proposals

The first live collection on the pinned V file made four successful model calls and generated 833 tokens, including a 640-token final response. All four traces were saved, with zero usable rows and 411 failed alignment checks. vLLM's synchronous scheduler can receive seven `-1` placeholders on an ordinary unconstrained chat. They describe the width of the step. The verifier uses the actual IDs in the worker's request-state row. The collector now reads that row and checks its IDs against the seven recorded ranking winners. The scheduler still receives its original proposal list. This readback synchronizes the collector only. [First failed live corpus](../results/proposal-width-only-first-attempt.json.gz) · [Worker readback](../runtime/proposal_head.py)

In a CPU replay of the installed scheduler interface, both real IDs and width-only offers recovered the same three causal labels through the first rejection. A wrong worker ID, a contradictory concrete scheduler ID, or an incorrect preceding token each prevented those labels from being accepted. Live collection and training require the same checks on the GPU. [Positive and negative replay results](../results/proposal-scheduler-replay.json)

The corrected collector ran all twelve real conversations in 163.36 s on the updated Pocket Mai client. The 47 provider calls generated 7,804 tokens with 7,447 usable ranking rows. All 2,116 worker readbacks corresponded to width-only scheduler offers. For every call the stored prompt and generated IDs matched the server digests and the token totals matched the Pocket Mai ledger. The audit also checked that each later draft position followed a correctly verified predecessor. [Corpus](../results/proposal-trajectories.json.gz) · [Independent audit by repository](../results/proposal-corpus-audit.json) · [Served request receipts](../results/proposal-collection-receipts.txt)

| Source | Conversations | Generated tokens | Verified ranking rows | Stock correct | Teacher ID in top eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| V, training | 5 | 3,207 | 3,074 | 2,316 | 2,684 |
| Pocket Mai Swift, training | 4 | 2,383 | 2,277 | 1,688 | 2,039 |
| Mai Go, tuning | 3 | 2,214 | 2,096 | 1,680 | 1,887 |

### What fitting changed on the Go tuning repository

| Model | Selected epoch and correction strength | Right / 2,096 | Stock errors fixed / stock hits lost | CPU fit through weight write | Weight file |
| --- | --- | ---: | ---: | ---: | ---: |
| Stock DSpark | Baseline | 1,680 (80.15%) | — | — | — |
| Rank four, 256 buckets | 12 epochs, 0.25 | 1,691 (80.68%) | 19 / 8 | 0.91 s | 51,970 bytes |
| Rank eight, 512 buckets | 2 epochs, 1.0 | 1,687 (80.49%) | 18 / 11 | 0.96 s | 186,315 bytes |

Rank four gained three, six and two correct token choices on the normalization, nearest-neighbor and distance cases. Rank eight gained one, four and two. At full correction after twelve epochs both models fell below stock, to 1,632 and 1,614 correct. Of the 416 stock errors, 209 had no correct candidate in the top eight. These three questions selected the epoch and strength. Their teacher-token agreement measures neither coding accuracy nor speed on unseen projects. The sdb, acr and radare2 serving trials assess that transfer. [Rank-four fit and grid](../results/proposal-initial-fit.json) · [Rank-eight fit and grid](../results/proposal-tuned-fit.json)

## Reproducible candidate

Use real Pocket Mai coding conversations from the V standard library and Pocket Mai Markdown renderer as training data. Use Go vector utilities from a third repository, Mai, to select strengths and epoch counts. The sdb, radare2 and acr evaluation cases appear in neither split. The collector exports only pinned source files to each workspace. Every stored ranking has a verified token, causal prefix position, previous token, stock winner, top eight IDs and their frozen DSpark logits. After the first rejection there are no further labels from that speculative block. Compare the emitted stream with the teacher labels and reject misaligned traces. [Pinned training cases and collection](../collect_proposal_trajectories.py) · [Native trace and reranking](../runtime/proposal_head.py)

Fit a rank-four head with 256 token buckets, then a rank-eight head with 512. Each models a token bias plus a previous-token and depth-dependent correction to the eight logits. Select correction strength on the tuning repository. Count all teacher IDs outside the top eight as unreachable. Report improvements and regressions in one-step agreement, then measure actual prefix acceptance and elapsed time in free generation. The target still checks every prediction. Separately compare the existing prompt-fitted head with seven- and fourteen-token spans, scoring each entire span against the full target and emitting its prefix and correction at the first mismatch. Time feature extraction and fitting as part of the trial. [CPU fit and tuning](../train_proposal_head.py) · [Verified fitted spans](../../adaptive.py)

```sh
light/run-inkling-light.sh --sampler native --proposal-head collect
python3 light/experiments/collect_proposal_trajectories.py light/experiments/results/proposal-trajectories.json.gz
python3 light/experiments/train_proposal_head.py light/experiments/results/proposal-trajectories.json.gz /tmp/weights.json /tmp/fit.json --rank 8 --buckets 512
```

Run the selected weights with `--proposal-head /work/light/experiments/results/<weights-file> --proposal-strength <selected-strength>`. Run the prompt-fitted controls with `--fitted-span 7 --sampler fitted` and then span 14. Use the same fixed-ID calls, three sdb patches, two acr edits and repository questions as the stock head.

## First live results for the seven-token prompt-fitted span

On the same nine 512-token requests, the prompt-fitted sampler delivered **19.62 checked tok/s**. Stock DSpark controls delivered 51.75–52.64. Fitting took 16.45 s and draft steps took 2.23 s across 234.84 wall seconds. Eliminating those two costs alone would still leave this implementation well behind stock. All nine output digests differed from the opening stock control. The first repeated input for each workload diverged at zero-based output positions 20 (code), 104 (prose) and 5 (math). Both paths use the same target revision. The fitted path predicts an anchor, then uses prompt log probabilities to check a span. [Fitted timings and token IDs](../results/native-fitted-seven-checked.json) · [Stock timings and token IDs](../results/native-target-base-checked.json)

The real Pocket Mai agent passed the sdb recursive-filename repair on its first attempt in 158.98 CLI seconds, or 159.63 s through independent grading. The new filename allocations cover the stem, optional output directory, extension and terminator. The agent accurately reported the fixed filenames but gave a misleading explanation of the original bug. Removing the four-character `.txt` suffix produced `name.sdb` correctly. The subsequent replacement of its final character produced `name.sdc`. This is one completed task in the five-edit comparison. [Original prompt, submitted diff and test runs](../results/native-fitted-seven-patch.json) · [Allocation review](../results/recursive-filename-capacity-review.json)

The six provider calls for that edit offered 3,094 tokens and accepted 1,208 (39.0%). The first proposal position contributed 320 accepted tokens and the seventh contributed 76. Of 158.76 handler seconds, 106.04 went to obtaining target anchors and features, 44.80 to verifying spans, 6.19 to fitting and 0.83 to taking draft steps. The two target operations account for 95% of the handler time on this edit. [Per-attempt phase costs](../results/fitted-seven-first-edit-phase-costs.json) · [Request-linked grader](../grade_fitted_proposals.py)

Across all three sdb tasks, the prompt-fitted sampler produced one independently verified fix in **862.08 CLI s**, with three 180-second timeouts. Both stock controls also fixed one of three in 272.03 and 275.97 s. Stock solved escaping, while the fitted sampler solved filenames. All three opening inputs matched in rendered token IDs and had zero prefix-cache hits. The fitted escaping repair changed only the tool exporter. It passed 9/9 direct byte checks there, while the command exporter passed 3/9 and the project regression still failed. Its timed-out final response contained no claim about the outcome. [Matched model calls](../results/fitted-seven-vs-stock-sdb-calls.json) · [Both compiled escape helpers](../results/fitted-seven-escape-checks.json)

The fitted sdb ledger covered 27 completed model calls. It accepted 4,194 of 13,433 proposals (31.2%). Target anchor acquisition and span verification took 440.14 and 197.82 handler seconds. The three timeouts are included in the CLI total. The per-call ledger covers completed replies that reached Pocket Mai. All four subsequent basic repository questions passed, with 14/14 fields correct in 66.24 CLI seconds on the upgraded client. [sdb phase timings](../results/fitted-seven-sdb-phase-costs.json) · [Four factual answers](../results/native-fitted-seven-claims.json) · [Client-change boundary](experiment-pmai-client-upgrade.md)

On the upgraded Pocket Mai executable the same running engine fixed acr clone depth on its first answer in 75.08 CLI s. Checkout reuse failed twice by timeout. The two tasks took 435.30 s. Across both sides of the client upgrade the raw score was 2/5 on first answers and 2/5 after repair, with five timeouts and 1,297.37 CLI seconds. Compare those results by client version. On the twelve expanded questions, all run with the new executable, ten passed in 209.04 CLI s. Of 44 required fields, 39 were correct, four were omitted on the stack question, and one numeric value was wrong. The agent said 33 where the executable sdb numeric accessor returned 11. [acr tests and replies](../results/native-fitted-seven-acr.json) · [Factual grades](../results/native-fitted-seven-expanded-claims.json) · [Compiled numeric oracle](../results/claim-sdb-negative-oracle.json)

Across the five edits and twelve expanded questions, 87 completed provider replies accounted for 22,925 proposed tokens and 7,572 accepted (33.0%). A separate accounting of the entire run found five additional model replies absent from Pocket Mai's completed usage ledgers after timeouts. The [disconnect experiment](experiment-stream-cancellation.md) measures that overhead separately. [Acceptance and timings by attempt](../results/fitted-seven-phase-costs.json)

The [scored feature reuse experiment](experiment-fitted-feature-reuse.md) tests whether the verifier can also supply the activation rows needed by the next proposal, avoiding a separate target call.

### Restarting exactly where answers first diverge

A fourth 512-token run on the fitted engine reproduced all three earlier fitted digests. It delivered 19.51 checked tok/s. The code, prose and math workloads accepted 352/657 (53.6%), 161/1,227 (13.1%) and 261/887 (29.4%) proposed IDs. [Fixed-input counters and token IDs](../results/fitted-seven-fixed-counters.json)

Starting from each original input plus the exact shared output before its first disagreement, the same server generated the next eight IDs four times in native, fitted, fitted, native order.

| Input | Shared output tokens | Native continuation on both calls | Fitted continuation on both calls | Cached input tokens in call order |
| --- | ---: | --- | --- | --- |
| Code | 20 | Original fitted sequence | Original fitted sequence | 64, 0, 64, 64 |
| Prose | 104 | Original fitted sequence | Original stock sequence | 128, 0, 0, 128 |
| Math | 5 | Original stock sequence | Original stock sequence | 0, 0, 0, 0 |

The two samplers agreed on code and math after the restart. They exchanged their original continuations on prose, where cache hits also differed. An original full-generation digest alone therefore cannot identify a wrong proposal or a faulty verifier. The remaining prose discrepancy calls for a same-prefix comparison with identical cache state and recorded target scores. [Twelve live same-prefix calls](../results/fitted-seven-prefixes.json)

### Cost of ranking eight candidates

Run the fitted rank-four weights once at strength zero through the same seven-position code path before applying the selected strength. Zero retains the native winner on a tie and still computes the top eight candidates and their corrections. Compare its verifier blocks, acceptance counts and token IDs with stock. Its fixed-prompt and real Pocket Mai timings will measure what the added operations cost before charging or crediting changes in acceptance to training. The other two fitted strengths are selected on the separate Mai tuning corpus.

The fit saves real tuning rows by draft depth, including a changed choice and an unchanged choice where both exist. On loading, the serving reranker must reproduce the eight reference corrections and selected token for each row at the requested strength. Worker readback identifies the installed sampler, weights digest, rank and number of changed choices. These checks run outside the timed requests. Collection time covers real conversations and copying traces. The fit report measures reading the corpus through writing weights, and worker readback includes weight-loading and probe time. A teacher label records the frozen model's generated token. Independent project tests grade code only in the downstream evaluation. [Training probes](../train_proposal_head.py) · [Serving check](../runtime/proposal_head.py)

At zero correction strength the loaded rank-four worker reproduced all fourteen startup probes, changed zero winners and took 0.40 s to load and check. It delivered **50.94 checked tok/s** over 4,608 tokens. Two prior stock controls reached 51.98 and 52.64. On each of the three fixed inputs, all nine outputs across the suite, every verifier-block count and every per-position acceptance count matched both controls. The 1,794 blocks proposed 12,558 tokens. Separate launches can differ in temperature and timing, so the roughly 2–3% throughput gap is a reason to test the serving cost again on stock with the current client. [Nine fixed calls](../results/native-trained-zero-checked.json) · [Matched counter deltas](../results/proposal-zero-fixed-comparison.json)

On the updated Pocket Mai client the zero-strength agent correctly identified the `.sdc` filename derivation problem. It used six read-only calls on the opening attempt and another six on repair. Its second answer announced an edit and the checkout still had no diff. Both attempts failed, taking 19.36 and 9.97 CLI s. That is an unfulfilled intent, with no claim that the project passed. [Both answers and independent grades](../results/native-trained-zero-patch.json)

The [precomputed proposal-score experiment](experiment-proposer-score-table.md) measures the cost of replacing the small per-position tensor reductions with table lookups at the selected strength.

## Final rank-four serving comparison

The updated Pocket Mai executable ran both arms. Changing correction strength from zero to 0.25 changed seven of fourteen startup probe winners. The nine fixed responses reproduced all the same output IDs. Throughput rose from 50.94 to 51.99 checked tok/s. Code used 411 verification blocks versus 405 at zero strength, prose used 765 versus 759, and math used 609 versus 630. The gain was concentrated on math. [Zero strength](../results/native-trained-zero-checked.json) · [Selected strength](../results/native-trained-initial-checked.json)

| Rank-four strength | Checked tok/s, 4,608 tokens | Reviewed fixes, first / after feedback | Five edits, CLI s | Output tok/CLI s | Timeouts | Expanded facts, strict / fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 50.94 | 1 / 1 of 5 | 477.04 | 59.42 | 0 | 11/12 · 42/44 |
| 0.25 | 51.99 | 1 / 1 of 5 | 540.31 | 54.52 | 1 | 11/12 · 42/44 |

Both arms fixed acr clone depth on the first attempt, in 12.22 and 12.62 CLI seconds respectively, and made one supported completion claim each. The other four edits failed independent review. On sdb escaping, both edits passed the public probe but left the second exporter broken. On the factual suite both gave two incorrect values on the same negative-index question, omitted zero fields and took 59.77 and 60.98 CLI seconds. At strength 0.25 the terminal-option repair timed out. Keep the stock proposer. The selected strength gained 1.05 checked tok/s against its zero-strength control and cost 63.26 more CLI seconds for the same fixes. The rank-eight deployment, precomputed table and fourteen-token fitted arm were deferred when the queue closed. [Reviewed edit grades](../results/proposal-strength-edit-grades.json) · [Matched requests](../results/proposal-strength-requests.json) · [Zero-strength facts](../results/native-trained-zero-expanded-claims.json) · [Selected-strength facts](../results/native-trained-initial-expanded-claims.json)
