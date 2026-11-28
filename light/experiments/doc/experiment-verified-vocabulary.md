# Refreshing Inkling's verified draft vocabulary

**The fixed and rolling vocabulary trials are complete.** Keep depth seven, temperature zero, full-target verification, native sampling and small-route alignment. Compare a fixed 32K shortlist with fixed 49K, then with a 32K shortlist refreshed at the first block boundary crossing each 64 committed tokens. Repeat with interval 128 to price the update. Maintain the most recent 256 committed IDs. The changing rows are replaced in the existing GPU buffers, including their base and recurrent projection weights, scales, biases and ID mapping. Rebuild the prompt shortlist on a new request. The target continues to check each proposal with the full vocabulary. [Implementation](../../verified_vocab.py)

The decision requires independently passing patches, checkable repository facts and elapsed time. The fixed prompts measure checked HTTP tok/s, and the native counters record accepted IDs by position, refresh calls, changed rows and wall time spent issuing the refresh. At a fixed width the rolling superset can contain a different greedy draft winner, and row order can change a tied draft winner. Compare output IDs as well as speed.

Use the same fresh resident server per arm. For the two fixed baselines set `--draft-vocab 32768` or `49152` and omit the refresh flag. Run one profile at a time.

```sh
light/run-inkling-light.sh --draft-metrics --sampler native --draft-depth 7 --draft-vocab 32768 --draft-vocab-refresh 64
python3 light/experiments/benchmark.py /tmp/checked.json --engine light --checked-only --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py /tmp/patch.json --repo /path/to/sdb --diagnose-first --tasks recursive_output terminal_flags generated_escapes
python3 light/experiments/pmai_claim_benchmark.py /tmp/claims.json --repo-root /path/to/clones
```

The claims runner exports a pinned public header, implementation and tests for each repository into a fresh Pocket Mai workspace. Each field has a declared answer, including explicitly absent APIs. It records wrong values, omitted fields, invalid output, tool calls and provider output tokens. A blank answer has zero coverage and fails. Independent patch tests and claim accuracy are distinct measurements. [Claim grader](../pmai_claim_benchmark.py) · [Patch grader](../pmai_repo_benchmark.py)

## Opening control

Fixed 32K measured **50.35 checked tok/s** across the nine timed fixed-prompt calls. Pocket Mai passed **0/3 patches initially, 1/3 after repair**, and answered **14/14 factual fields**. The successful patch took 38.93 s. The fixed 49K comparison started after the opening control. [Checked requests](../results/native-fixed32-checked.json) · [Patch grades](../results/native-fixed32-patch.json) · [Factual grades](../results/native-fixed32-claims.json) · [Interrupted terminal-flags attempt and factual audit](experiment-native-policies.md#opening-32k-greedy-control)

## Widening the fixed vocabulary

The 49K arm reached **51.69 checked tok/s**, versus 50.35 for 32K. The nine output-ID digests matched. More importantly, **both arms used exactly 1,794 draft blocks and accepted the same number at every position**: 1,104, 675, 411, 240, 165, 114 and 96. Both accepted an average of 1.56 draft tokens per verification block. The timing difference is concentrated in code, where the first two opening-control repetitions were slower. Widening produced no acceptance gain on these prompts. The table includes the paired Pocket Mai results. A closing fixed-32K control remains scheduled. [49K timing and counters](../results/native-fixed49-checked.json) · [32K timing and counters](../results/native-fixed32-checked.json)

| Fully recorded Pocket Mai trials | Fixed 32K | Fixed 49K |
| --- | ---: | ---: |
| Historical patches, first attempt | 0/3 | 0/3 |
| Historical patches, after repair | 1/3 | 0/3 |
| Total seconds on the three patch tasks, including failures | 317.37 | 295.76 |
| Answered factual fields correct / wrong / omitted | 14 / 0 / 0 | 14 / 0 / 0 |
| Seconds for the four factual tasks | 21.36 | 20.94 |

The 49K recursive repair produced a diff and passed the public diagnostic, then failed the upstream test covering the output directory. Its final answer asserted both output locations worked. On generated escapes, both 49K answers asserted ordinary characters never advance the output pointer. The pinned parent increments it unconditionally at the bottom of the loop. All three 49K patch tasks failed, so its 21.61 s shorter total gives no improvement in time to a successful patch. Keep 32K as the fixed default on this evidence. The closing control will help characterize timing variation. [49K patch transcripts and independent tests](../results/native-fixed49-patch.json) · [49K claim records](../results/native-fixed49-claims.json)

Before starting the rolling arm, a CUDA graph on Thor replayed the incremental update against six reference tensors. Across six refreshes, ten slots changed, all 60 control IDs stayed pinned and a new request restored the original rows at the captured addresses. This checks the update mechanics with a 1,024-row synthetic shortlist. The live experiment uses model weights and 32K rows. [CUDA test](../check_verified_vocab.py) · [Thor result](../results/rolling-vocab-graph.json)

## Rolling every 64 tokens

The 32K rolling shortlist reached **55.16 checked tok/s** over the same 4,608 generated tokens, **9.6% above the opening fixed-32K control**. All nine output-ID digests matched. It needed **1,692 verification blocks versus 1,794** and accepted **1.72 versus 1.56 draft tokens per block**. Positions 5–7 accounted for 465 accepted tokens versus 375. Across the timed requests the observer made 63 refreshes and replaced 975 rows. It spent 3.07 s of host wall time issuing the updates, which may include waiting for earlier GPU work. The interval-128 trial and closing fixed control remain scheduled. [Rolling records](../results/native-rolling64-checked.json) · [Opening fixed control](../results/native-fixed32-checked.json)

| Pocket Mai outcome | Fixed 32K | Rolling 32K every 64 |
| --- | ---: | ---: |
| Patches passing on the first attempt | 0/3 | 1/3 |
| Patches passing with one repair allowed | 1/3 | 2/3 |
| Recursive output filenames, seconds to pass | 38.93 | 25.80 |
| Terminal flags, seconds spent on a failed patch | 168.41 | 95.94 |
| Generated escaping, seconds spent | 110.02, failed | 58.42, passed |
| Total seconds across all three tasks, including failures | 317.37 | 180.16 |
| Correct / wrong / omitted factual fields | 14 / 0 / 0 | 14 / 0 / 0 |
| Seconds across the four factual tasks | 21.36 | 21.57 |

Times include the initial public reproduction and any repair. Totals use unrounded task times. The rolling arm used **43.2% less wall time across these three tasks**. Its recursive fix passed both checks on the first attempt. Its escaping repair correctly identified the extra output-pointer increment and passed the compiled regression. On terminal flags the model said it would apply a fix, submitted no change and failed twice. This is an incomplete action. The factual questions had no observed errors in either arm. Three patches and four questions do not establish a general hallucination rate. [Rolling patch transcripts, diffs and tests](../results/native-rolling64-patch.json) · [Rolling factual answers](../results/native-rolling64-claims.json)

Keep the 64-token refresh as the leading candidate for replication. The opening control includes a rerun of the failed terminal-flags case, and a bandwidth-limited research-checkpoint download overlapped part of the series. A fresh fixed control and an independent repository comparison will help distinguish repeatable gains from run variation.

The follow-up retains interval 128 and repeats interval 64 on a fresh server before the closing fixed-32K run. All three run the original suite, two independently graded acr edits and the expanded twelve-question factual suite. The extra questions include wrong-but-plausible API names and behaviors that depend on more than one line of source. The separate research-checkpoint download overlapped part of this series. The repeated and closing runs will help assess timing drift. [Held-out patches](experiment-edit-format.md) · [Expanded question set](experiment-symbol-grounding.md)

The three fixed prompt families saw throughput increases of 1.45% to 26.08% for interval 64 relative to opening 32K. The code family had the slowest opening warm repetitions. On the one patch both arms solved, time including reproduction and repair fell from 38.93 s to 25.80 s. Across *all* patch CLI calls, including failures, provider outputs per CLI second were 63.60 for stock and 62.01 for rolling. The rolling arm solved more work in fewer seconds even with this lower application-level token rate. [Paired per-task summary](../results/native-initial-comparison.json) · [Reproduction from raw trials](../compare_native_trials.py)

## Refreshing every 128 verified tokens

The interval-128 arm reached **55.34 checked tok/s** and matched all nine output digests from fixed 32K. Interval 64 reached 55.16. Code, prose and math at interval 128 measured 82.64, 42.41 and 53.96 tok/s, respectively. Widening the interval reduced the number of refreshes from 63 to 27 and rows changed from 975 to 483. It used 1,704 verifier blocks versus 1,692 for interval 64. The totals were 83.27 and 83.54 seconds. The fixed-token timings alone give little reason to choose between the intervals. [Interval-128 measurements](../results/native-rolling128-checked.json) · [Interval-64 measurements](../results/native-rolling64-checked.json)

Index creation and upload occupied **99.3%** of the 1.35 seconds inside the interval-128 observer. That includes time waiting for prior GPU work on the stream. A [pinned asynchronous index upload](experiment-pinned-shortlist-indices.md) tests whether removing the host wait improves correct-task latency.

On three real sdb fixes, interval 128 solved recursive filenames on the first attempt in 21.83 s. It failed terminal flags twice, with one 180-second timeout, and failed escaping twice without changing the file. Total time was **377.58 s for 1/3 passes**, versus **180.16 s for 2/3** at interval 64. Interval 128 answered 14/14 basic facts and 16/16 status fields correctly. Across the sdb work, the observer spent **9.20 of 9.26 s** inside index creation and upload over 171 refreshes. Keep interval 64 as the candidate for replication. [Interval-128 attempts and counters](../results/native-rolling128-patch.json) · [Factual grades](../results/native-rolling128-claims.json) · [Status grades](../results/native-rolling128-status.json)

Interval 128 also passed the acr clone-depth fix on the first attempt. Checkout reuse failed on both attempts, with a timeout on repair. Across the two tasks it passed **1/2 in 241.95 CLI seconds**, versus 1/2 in 162.65 s for full greedy. It answered **10/12** expanded questions in 70.40 s, with 38 correct fields, two wrong and four omitted. Both policies missed the same fields. Interval 128 predicted 33 for a numeric accessor that returned 11 in the compiled checkout. [acr attempts](../results/native-rolling128-acr.json) · [Expanded answers](../results/native-rolling128-expanded-claims.json) · [Executable oracle](../results/heldout-behavior-oracles.json)

## Interval-64 replication

| Synchronous 32K policy | Checked tok/s | sdb first pass | sdb after repair | Total sdb seconds | Output tokens per CLI second on sdb |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed seven, opening control | 50.35 | 0/3 | 1/3 | 317.37 | 63.60 |
| Refresh every 64, first launch | 55.16 | 1/3 | 2/3 | 180.16 | 62.01 |
| Refresh every 64, fresh launch | 54.68 | 0/3 | 1/3 | 351.26 | 65.27 |

The repeat reproduced every fixed output and each draft-acceptance count. It solved escaping on repair, failed recursive filenames after claiming success, and failed terminal flags. The first launch also solved escaping on repair and solved recursive filenames on its first attempt. Basic factual answers again scored 14/14. The repeat scored 15/16 fields on the separate test-status questions with one omission. The checked-speed improvement replicated. The first launch's improvement in successful patches and elapsed task time did not. [Matched totals](../results/native-full-policy-comparison.json) · [Repeat patch transcripts](../results/native-rolling64-repeat-patch.json) · [Status reports](../results/native-rolling64-repeat-status.json) · [Working-directory control](experiment-pmai-workspace.md)


On acr the synchronous repeat solved clone-depth on its first attempt in 9.15 CLI seconds and failed checkout reuse twice. Both tasks together took 144.57 s. Its expanded answers contained 40 correct fields, zero wrong and four missing. One fully correct negative-index answer included a prose explanation and failed the JSON-only requirement. Strict success remained 10/12. [acr replay](../results/native-rolling64-repeat-acr.json) · [Separate factual and format grades](experiment-claim-audit.md)

A third synchronous launch reached 54.96 checked tok/s with the same nine sequences and 1,692 verifier blocks. Relative to the newer fixed-32K stock control at 52.36 tok/s, the gain was 4.97% mixed and 11.91% on code. Both configurations solved only escaping on repair, taking 281.79 and 282.51 s respectively across all three sdb tasks. [Per-workload timing and patch review](experiment-full-vocab-tiles.md#rolling-vocabulary-with-stock-tiles)
