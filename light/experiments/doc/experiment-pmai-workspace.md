# Matching the checkout path across Pocket Mai runs

The two interval-64 launches produced identical token IDs on all nine fixed prompts. Their three sdb tasks passed 2/3 in 180.16 s and 1/3 in 351.26 s. The user message for each opening sdb attempt matched across launches. Pocket Mai also sends the working directory in a system message, and each historical trial created a differently named temporary checkout. [First run](../results/native-rolling64-patch.json) · [Repeat](../results/native-rolling64-repeat-patch.json)

Pocket Mai 1.16.4 sent the first HTTP request for the actual recursive-filename task at path A, then B, then A again. Each run started with a new checkout, conversation and ledger. After canonicalizing JSON key order, the full requests matched across the two A runs. The B request differed. Its path appeared exactly once, in the system message. Substituting a shared placeholder for the path made all three hashes identical. The local receiver acknowledged each request. Its results establish an input difference. The live server trial measures the effect on successful edits. [Capture and hashes](../results/pmai-workspace-request-capture.json) · [Capture driver](../check_pmai_working_directory.py)

On three fresh native server launches run fixed seven, rolling 32K at interval 64, then fixed seven again. Use directories A/B/A in the first launch, B/A/B in the second and A in the closing control. Every time, recreate the same historical files with fresh conversations and ledgers. Run the sdb recursive-filename fix and the acr clone-depth fix. Record first and repaired passes, false completion claims, CLI time and cached tokens. Differences between repeats at the same path measure residual variation. Prefix caching and generated tool requests can still differ on later calls.

```sh
python3 light/experiments/check_pmai_working_directory.py /tmp/path-capture.json
python3 light/experiments/pmai_repo_benchmark.py /tmp/path-a-sdb.json --workspace-root /tmp/light-run-a --repo ~/prg/sdb --diagnose-first --tasks recursive_output
python3 light/experiments/pmai_edit_benchmark.py /tmp/path-a-acr.json --workspace-root /tmp/light-run-a --edit patch --tasks depth_flags
```

## Fixed-seven A/B/A on the same server

Six real Pocket Mai edits used fresh checkouts and conversations on one fixed-seven Light server. All three acr clone-depth patches passed the public and private tests. Two sdb filename edits passed those tests but reserved only the stem length plus two bytes for the suffix and its terminator. The source review rejected both. The third sdb edit failed the output-directory regression after explicitly claiming it had fixed that case. Each path condition therefore produced one reviewed fix out of two. [Task grades, ledgers, and matched token digests](../results/workspace-fixed-comparison.json) · [Filename capacity reviews by diff hash](../results/recursive-filename-capacity-review.json)

| Run | sdb first / repaired project result | Reviewed fixes | Seconds to verified acr fix | Total CLI s | Output tokens | Output tok/CLI s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A opening | Fail / pass | 1/2 | 11.70 | 51.76 | 3,371 | 65.13 |
| B | Pass on first attempt | 1/2 | 13.39 | 40.56 | 2,606 | 64.25 |
| A repeat | Fail / fail | 1/2 | 13.21 | 60.95 | 4,829 | 79.23 |

Changing A to B changed the opening prompt IDs on both tasks and kept the prompt lengths at 3,707 tokens on sdb and 3,742 on acr. Reusing A reproduced the opening prompt IDs on both. On sdb the two A attempts generated identical outputs through the first four calls. On the fifth they had the same rendered prompt but 5,376 versus 6,656 cached tokens, and generated different outputs. On acr the first output divergence across the A runs was on call two with 3,712 versus 4,736 cached tokens. Path B also began with 3,200 cached tokens, compared with zero in the opening A run. These controls establish that a stable path removes one input difference. They also show why neither path choice nor a kernel can be credited with the timing spread in these three pairs. The rolling B/A/B and fresh fixed-seven closing control complete the cross-engine comparison. [Original path-only provider capture](../results/pmai-workspace-request-capture.json) · [Grader](../grade_workspace_trials.py)

## Rolling shortlist and fresh fixed-seven control

The rolling launch ran three sdb/acr pairs, and the fresh fixed-seven control ran one. All four acr edits passed on their first attempt. Only the opening rolling B agent produced a reviewed sdb fix, after a repair. It reserved enough room for the directory, stem, suffix and terminator. The two failed rolling sdb cases produced `palette.` in place of `palette.c`. One first attempt claimed success on a file that failed to compile. Its repair accurately reported adding the missing declaration, yet the filename test still failed. [Fourteen real task grades, timing and pairwise comparisons](../results/workspace-path-comparison.json) · [Claim reviews](../results/edit-completion-reviews.json)

| Engine and path | Reviewed fixes | Seconds to verified sdb / acr fix | Total CLI s | Output tokens | Output tok/CLI s |
| --- | ---: | --- | ---: | ---: | ---: |
| Rolling B opening | 2/2 | 54.52 / 11.49 | 62.80 | 5,259 | 83.75 |
| Rolling A | 1/2 | — / 17.10 | 49.02 | 3,522 | 71.85 |
| Rolling B repeat | 1/2 | — / 9.09 | 34.11 | 2,645 | 77.56 |
| Fresh fixed A | 1/2 | — / 11.92 | 51.94 | 3,371 | 64.90 |

On rolling B the first sdb output divergence was again on call five with 5,376 versus 6,656 cached tokens. The acr replies and diffs matched even though output IDs diverged on call two. At fixed A, restarting the engine reproduced all opening attempt IDs on both tasks, the same two reviewed outcomes and the same combined 3,371 tokens. Total CLI time was 51.76 and 51.94 s. The one successful sdb repair at rolling B did not repeat at the same path. Match checkout paths and the cache starting state when estimating kernel speed from model-driven edits. [Grader](../grade_workspace_trials.py)

## Reproducible acr diagnostics

The wider K=128 tile and its stock control used the same absolute acr checkout. On clone depth, their opening user prompts matched. On checkout reuse, the original runner created two Git commits at the current time and printed their hashes in the opening reproduction. Both hashes changed between launches even when the source files and failure were identical. On repair the runner also sent its test duration, which varied between executions. Both kernels failed checkout reuse and solved clone depth. Their two-task totals of 185.47 and 274.41 CLI seconds include different reuse prompts. [Attempt-by-attempt comparison](../results/humming-k128-agent-replay.json) · [Stock prompts](../results/native-tiles-stock-open-acr.json) · [K=128 prompts](../results/native-tiles-tuned-repeat-acr.json)

The grader now fixes the Git author and committer dates to the value that produced the opening stock reproduction. It keeps stdout, stderr, exit codes and timings in the raw records. The client receives the diagnostics without elapsed time, with transient fixture directories normalized. Compare fresh stock and K=128 launches through the same Pocket Mai client, in clone-depth/checkout-reuse order at the same paths. Check the opening prompts, independently graded edits and provider tokens. A different error from an actually different first edit can still change the repair input. [Benchmark](../pmai_edit_benchmark.py)

The first live K=64 run with this fixture reproduced the original stock opening user message byte for byte on checkout reuse. Both spent six calls and 5,029 output tokens, made the same five tool reads and searches, returned an empty answer and left the script unchanged. The parent failed and the upstream fix passed both checks. As expected, the repair inputs differed from historical stock. The first stock repair request consumed its entire 2,048-token budget while the first K=64 repair request emitted a tool call after 67 tokens. Both ultimately failed the public test. This makes comparing the two repair times a poor measure of kernel speed. [Live fixed-date trial](../results/native-tiles-k64-gate-acr.json)

On the second live launch with the fixed fixture, both the opening and repair prompts matched the first fixed-fixture launch. The K=64 gate-only and two-projection clients made the same tool calls with the same recorded evidence, submitted the same failing repair and used 7,764 tokens on the repair in each arm. Repair times were 134.58 and 134.53 s. [Gate-only acr run](../results/native-tiles-k64-gate-acr.json) · [Two-projection acr run](../results/native-tiles-k64-both-acr.json)

Across the 18 distinct pre-fix checkout-reuse trials with actual model calls and recorded Git hashes, all 18 opening hash pairs differed. None of the 18 solutions passed. This count excludes the disconnected fixed-four trial and the duplicate of its recovery result. The historical outcomes and time spent are still measurable. Timing differences on that task include variation in the model input.

### Stock and K=128 with the fixed fixture

Launch stock and K=128 fresh and run just the two acr edits in the same order on each. The recorded user prompts match for both opening attempts and for the reuse repair. Both servers passed clone depth on the first attempt. Both failed checkout reuse twice. The earlier K=128 elapsed-time advantage reversed under this comparison. The earlier servers had also handled sdb and factual workloads before acr.

| Fresh server | Clone depth, first attempt | Reuse, first + repair | Total CLI s | Provider output tokens | Provider tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 14.78 s | 50.66 + 47.56 s | 113.00 | 6,752 | 59.75 |
| K=128 gate/up | 18.43 s | 79.46 + 35.67 s | 133.56 | 8,121 | 60.81 |

Each reuse repair wrote a real diff. Stock said a changed pin would be honored after fetching. K=128 said it would trigger a fresh clone. Both public tests observed the old revision after the pin changed, and both upstream regressions exited 1. Each configuration made one contradicted completion claim in three attempt replies. Stock's first attempt spent all five available tool calls on reads and searches, then said it could not patch. K=128's first reply was empty. [Stock edits and tests](../results/native-acr-fixture-stock-acr.json) · [K=128 edits and tests](../results/native-acr-fixture-k128-acr.json) · [Matched prompts and server requests](../results/humming-stable-diagnostics-agent-replay.json)

```sh
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-controls.json --controls-only
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-stable.json --workspace-root /tmp/light-k64-workspaces --edit patch
```

To compare real Pocket Mai trajectories, save stdout and stderr from each Light server. The replay comparison uses the final Swift completion ID and call count to find each attempt’s consecutive server requests. It checks summed input, output, cached and reasoning counts against the client ledger. It compares tool names, recorded arguments and read-result hashes, visible replies, actual diffs and per-call token counts. Per-call counts alone do not identify the tokens in hidden reasoning. All these joins assume one serial client. [Comparison script](../compare_agent_replays.py)

```sh
python3 light/experiments/compare_agent_replays.py /tmp/agent-pair.json --prefixes light/experiments/results/native-tiles-stock-open light/experiments/results/native-tiles-tuned-repeat --server-logs /tmp/stock-server.log /tmp/tile-server.log
```
