# When a Pocket Mai repair is worth running

On the fresh stock-seven server, Pocket Mai spent 86.42 s on the acr checkout-reuse task, left the file untouched and returned an empty answer. Its diagnostic repair then spent 173.08 s and also returned neither an answer nor an edit. Stopping after the first attempt would have returned the same failed task sooner. A successful repair on another task would reverse that tradeoff. [Two actual attempts](../results/native-tiles-stock-open-acr.json)

## Retrospective comparison

The cohort comprises the 24 completed native sdb and acr edit reports through the repeated stock Humming control. Take recorded first/repair pairs where the first CLI completed, the first attempt failed, the target diff was empty, other files were intact, and both attempts made at least one provider call. Compare decisions using information available before the repair. Charge all recorded repair CLI time including unsuccessful attempts and timeouts. Repeated runs include the same historical bugs.

| Stop after the first attempt when | Repairs that would be skipped | Observed passing repairs lost | Observed retry CLI seconds | Observed retry output tokens |
| --- | ---: | ---: | ---: | ---: |
| No edit was made | 42 | 10 | 4,103.80 | 255,015 |
| No edit and at least 2,048 provider output tokens | 14 | 2 | 1,526.84 | 94,445 |
| No edit and an empty final answer | 6 | 0 | 744.28 | 44,212 |

A missing edit alone would have discarded ten repairs that passed tests, eight of which also survived the filename review. Using output tokens as a second condition would still have discarded two. The empty-answer condition selected six failed repairs across three distinct bugs, including three attempts at acr checkout reuse. One of the six repair runs timed out. One passed the public reproduction and still failed the full grade, so skipping all six would have discarded some partial progress. These are times actually spent on retries. The table estimates what could have been avoided and gives no evidence of an increase in inference tok/s. An empty answer with a passing on-disk edit is a success and is excluded. [Frozen run list and decisions](../results/repair-stop-retrospective.json) · [Replay implementation](../grade_repair_stops.py)

## Prospective test on real agents

Freeze the empty-answer and empty-diff rule before the repeated K=128 gate/up tile, the two K=64 schedules and the closing seven-proposal control. Each engine runs the three sdb and two acr tasks through Pocket Mai. Let every ordinary diagnostic repair run so the cost and any sacrificed passing patch are observable. Keep counts by repository and configuration. Inspect both the functional grade and the independent filename review if a stopped repair passes. This stage holds out launches of the existing tasks. Generalization to a new bug requires a separate case.

```sh
python3 light/experiments/grade_repair_stops.py /tmp/repair-stop-transfer.json light/experiments/results/native-{tiles-tuned-repeat,tiles-k64-gate,tiles-k64-both,fixed32-close}-{patch,acr}.json
```

The closing stock server also supplies the opening ordinary-retry baseline for a live client test. Run the opt-in stop rule, then repeat the original policy for sdb terminal flags and generated escaping plus acr checkout reuse at the same absolute checkout paths. The narrower rule preserves the original diagnostics and prompts. A marked skip counts as a failed task. Measure actual wall time, edits, provider tokens and any change in eventual success. The live test runs on the closing fixed-seven launch.

```sh
python3 light/experiments/pmai_repo_benchmark.py /tmp/sdb-stop.json --repo ~/prg/sdb --diagnose-first --workspace-root /tmp/light-stop-cases --tasks terminal_flags generated_escapes --stop-blank-repair
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-stop.json --edit patch --workspace-root /tmp/light-stop-cases --tasks reuse_pin --stop-blank-repair
```

Use the same commands without `--stop-blank-repair` for the controls. Production keeps the ordinary diagnostic repair while the prospective comparison runs.

The first later launch illustrates this tradeoff on a different run. With K=128 gate/up, the initial terminal-flags attempt returned an empty answer after 4,358 output tokens and left the file untouched. The ordinary repair took 141.36 CLI s and 8,615 output tokens. It produced a real diff and fixed the visible version command, then failed the upstream check that a count request without an argument must fail. The frozen rule would have avoided that repair time and still scored a failing task, but the resulting trees would differ. Both client answers were empty. [Prospective terminal attempts](../results/native-tiles-tuned-repeat-patch.json)

### Four prespecified transfer runs

The frozen blank-answer plus empty-diff rule selected four retries over 20 real edit tasks on the K=128 repeat, two K=64 configurations and the closing fixed-seven control. All four retries changed files and failed independent checks. Together they used 544.82 CLI seconds and 31,907 provider output tokens. The three acr retries produced the same diff on the same task. These times measure the ordinary repairs that ran. The prospective live skip comparison uses the same fixed-seven engine. [Transfer records](../results/repair-stop-transfer.json)

| Stock-retry configuration | Retry the rule would skip | CLI s | Output tokens | Observed result of allowing the retry |
| --- | --- | ---: | ---: | --- |
| K=128 gate/up repeat | sdb terminal flags | 141.36 | 8,615 | Passed the public version check, failed the upstream check for a missing count argument. |
| K=64 gate/up | acr checkout reuse | 134.58 | 7,764 | Added a revision marker. The public fixture still found the old checkout after the pin changed. |
| K=64 gate/up and down | acr checkout reuse | 134.53 | 7,764 | Same diff and failing public and held-out outcomes as gate/up only. |
| Fixed seven | acr checkout reuse | 134.35 | 7,764 | Same diff. The independent checkout fixture still failed both changed-pin and missing-pin checks. |

Stopping on *any* missing first edit would have skipped fifteen retries and lost three reviewed fixes. The measured advantage of requiring a blank answer is specific to these pinned bugs. [Real K=64 gate/up attempts](../results/native-tiles-k64-gate-acr.json) · [Two-projection attempts](../results/native-tiles-k64-both-acr.json)


## A blank first answer followed by a CLI-passing repair

On the previously unseen 1.16 cost-ratio run, the frozen rule selected two repairs. Both first attempts returned an empty answer and untouched source. Allowing the retries consumed 307.82 CLI seconds and 19,324 output tokens. The acr retry consumed 175.09 s, again returning an empty answer and no edit. The sdb terminal-flags retry took 132.73 s, returned an empty answer and applied a patch that **passed the CLI regressions**. A linked caller showed that it also terminated the host process on nine terminal-option cases. Applying the rule to this cohort would lose one functional pass and zero fixes that survived the library check. A blank answer alone cannot predict whether retrying will produce a working change. [Frozen-rule replay](../results/repair-stop-ratio116.json) · [Independent caller](../results/sdb-terminal-library-returns.json)

Across the full four-run adaptive depth comparison (20 edit tasks), the same rule selected those two retries and one additional terminal-flags retry on the closing control. The third consumed 139.63 CLI seconds, produced 8,691 tokens and left the file unchanged. The three selected retries used **447.44 CLI seconds and 28,015 tokens**. None produced a reviewed fix. Stopping every repair after an untouched first attempt would have discarded seven reviewed fixes across these runs. These are observed costs of allowing the retries. A fresh Pocket Mai trial measures the behavior when the client actually skips them. [Per-retry outcomes](../results/repair-stop-depth-controls.json)

## Live Pocket Mai retry comparison

The two sdb tasks completed with the skip policy enabled. Both first replies contained text and the client allowed both repairs. Escaping passed and terminal flags failed, as on the opening ordinary control. Escaping reproduced all 13 provider calls and 6,237 output tokens across its two attempts. On terminal flags, the first request used the same prompt with zero cached tokens in the opening control and 3,200 in the skip arm. The output first diverged on call four. Terminal flags took 151.86 and 129.55 CLI seconds respectively, although neither arm skipped a retry. Compare the three-arm times alongside the cache counts and actual skip decisions. [Live sdb attempts](../results/repair-stop-blank-patch.json) · [Ordinary opening attempts](../results/native-fixed32-close-patch.json)

The closing ordinary control also solved escaping and failed terminal flags. Terminal flags took 230.42 CLI seconds, including a timed-out 180.02-second repair. Escaping took 114.18 seconds. All three runs submitted the same passing 491-byte escape patch. Under the closing control, Pocket Mai's first reply blamed both ordinary-character handling and capacity. The ordinary-string test passes on the parent and both parent helpers already reserve four bytes per input byte plus four. Its final reply correctly described the edits and the double advance on escapes, but incorrectly blamed ordinary characters being overwritten. Fixed seven therefore also produced a false explanation under a different cache history. The closing escaping call opened with 3,648 cache hits versus zero in the skip arm and diverged on its first output sequence. All three sdb runs allowed both retries. [Closing transcripts](../results/repair-stop-close-patch.json) · [Paired requests](../results/repair-stop-sdb-warm-calls.json) · [Compiled byte checks for all three diffs](../results/repair-stop-sdb-escape-bytes.json)

On acr checkout reuse the live rule actually fired. Pocket Mai spent 41.98 CLI seconds and 2,355 output tokens on the first attempt, returned a blank answer and left the tree unchanged. The runner recorded the skip and the failing changed-pin regression. The opening ordinary run spent 86.84 seconds on its first attempt and 134.35 seconds on its failed repair. Its first request had 512 cached tokens against zero in the stop arm; the model outputs first differed on call two. The wall-time difference also includes these different first attempts. [Actual stop and fixture](../results/repair-stop-blank-acr.json) · [Opening ordinary retry](../results/native-fixed32-close-acr.json)

The live grader joins their transcripts to the serial server log. It verifies identical user prompts, records first differing calls and cache counts, and grades only the three prespecified edits.

```sh
python3 light/experiments/grade_repair_stops.py /tmp/repair-stop-live.json \
  --live-prefixes light/experiments/results/native-fixed32-close light/experiments/results/repair-stop-blank light/experiments/results/repair-stop-close \
  --server-log /path/to/fixed32-close-server.log
```

| Three real edits | Ordinary opening | Stop after blank answer and empty diff | Ordinary closing |
| --- | ---: | ---: | ---: |
| First-pass / eventual reviewed fixes | 0/3 · 1/3 | 0/3 · 1/3 | 0/3 · 1/3 |
| Repairs skipped | 0 | 1 | 0 |
| Total CLI seconds | 466.50 | 264.83 | 432.14 |
| Seconds through independent grading | 474.06 | 271.51 | 439.75 |
| Provider output tokens | 29,443 | 16,544 | 25,752 |
| Output tokens per CLI second | 63.12 | 62.47 | 59.59 |
| Timed-out attempts | 0 | 0 | 1 |

The stop arm finished 167.30–201.67 CLI seconds sooner across these three tasks. Only the acr retry was skipped. That retry cost 134.35 seconds in the opening control and 67.49 seconds in the closing control. The closing first reply was nonblank, so it would have remained eligible for an ordinary repair even with the stop rule enabled. It incorrectly said `files_patch` was unavailable. Pocket Mai had offered that tool and invoked it on repair; the final tree stayed unchanged. The opening acr repair passed 9/11 extra checkout assertions, exactly the same nine as the unchanged tree in both later runs. Upstream passed all eleven. [Independent checkout runs](../results/repair-stop-live-checkouts.json)

Every arm made one supported completion claim for escaping. The closing escape report also included the incorrect diagnosis above. Keep the narrow rule opt-in for latency-sensitive retries. Its observed benefit is avoiding some work on failed tasks, and both ordinary runs had different cache histories. New bugs are needed to estimate how often it discards a fix. [Paired retry grades, times and first-call evidence](../results/repair-stop-live-comparison.json) · [Closing acr transcript](../results/repair-stop-close-acr.json)

## Does the stop rule survive a change of model?

The two stock controls and both trained heads ran the same five edits with ordinary repairs. Of 16 completed, failed first attempts that left the tree unchanged, seven subsequent repairs passed independent review. Adding a 2,048-output-token threshold would still have discarded two of those fixes. Requiring an empty visible answer as well selected three retries, all on the same acr checkout bug. All three produced patches that failed the project checks. Those retries consumed 385.53 CLI seconds and 22,631 output tokens. The result supports keeping the diagnostic retry when the agent has provided a diagnosis. The narrower rule's saving here is a retrospective estimate on a repeated bug. [All 16 decisions and measured retry costs](../results/repair-stop-target-adapters.json) · [Quality comparison across heads](experiment-target-adapter.md)
