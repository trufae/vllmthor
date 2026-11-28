# Verify repeated code inside a serial patch tool call

**Tool copying saved 0.93–1.26 s on a correct warm sdb repair at width 32. At width 64 it accelerated the patch-producing call of an incorrect repair.** Across three independent edits, enabling copying at either width yielded one reviewed fix. The width-64 ordinary-text-only control produced a materially different partial acr repair. [Width-32 repair](../results/tool-spans-32-controlled-repairs.json) · [Width-64 repair](../results/tool-width-64-controlled-repairs.json) · [Independent edit grades](../results/tool-spans-comparison.json)

Keep tool copying opt-in. All seven launches fixed only Parla on the three independent edits, and all seven made two contradicted completion reports. Width 32 with copying finished the three edits in 238.78 s, 2.51–3.62 s sooner than its controls. The two controls reproduced all 20 provider inputs, output digests and cache counts. The correct Parla repair took 30.49 s through grading with copying and 34.30 and 34.24 s without. Source copying helped a repeated patch under matched conditions. The three edits provide no evidence that it increases repair success or reduces false claims. [All seven launches](../results/tool-spans-comparison.json) · [Opening and closing controls](../results/tool-spans-32-open-32-close.json) · [Candidate versus closing control](../results/tool-spans-32-copy-32-close.json)

## Evidence from actual Pocket Mai calls

The table replays the current implementation against saved greedy output IDs. A proposal requires a 16-token anchor within the current tool envelope. The index sees only arguments already emitted by the target at that point. For comparison, searching the 10,084-token rendered prompt with the same anchor and minimum offer length yielded zero tool offers on all four traces. Prefill, terminal and marker-crossing blocks are excluded from the first numeric column.

| Recorded repair call | Interior tool blocks / tokens | Width 32 offers / matched tokens | Width 64 offers / matched tokens |
| --- | ---: | ---: | ---: |
| 4,096 ranked rows, warm, completed tool | 102 / 773 | 18 / 304 | 14 / 332 |
| 4,096 ranked rows, cold, completed tool | 91 / 682 | 16 / 295 | 13 / 320 |
| 1,024 ranked rows, cold, same output with different block boundaries | 91 / 682 | 16 / 295 | 13 / 320 |
| 1,024 ranked rows, warm, capped during reasoning | 0 / 0 | 0 / 0 | 0 / 0 |

At width 32 the warm replay's offers fully covered 35 original blocks, at a cost of 18 hypothetical verifications. At width 64 they covered 39 blocks in 14 offers. After a mismatch the replay charges the wider verification and resumes at an original native boundary. Changing GPU shapes can change predictions and each wide step has its own cost. These counts measure opportunities on one historical repair. [Per-phase blocks and source replay](../results/tool-source-span-replay.json) · [Exact rendered prompt](../results/sdb-repair-prompt-ids.json)

## Width 32 on the live sdb repair

Both servers received the same 10,084-token repair prompt. The first-call rate divides delivered output tokens by server time for that answer, including prefill. CLI time includes prefix-cache preparation and all live tool rounds. The final column checks both C escape helpers directly against the pinned upstream behavior across eight inputs each. All four edits also passed the existing project checks. [Repair calls and diffs](../results/tool-spans-32-controlled-repairs.json) · [Control helper outputs](../results/tool-spans-32-open-escape-branches.json) · [Candidate helper outputs](../results/tool-spans-32-copy-escape-branches.json)

| Cache hits | Patch copying | First-call tokens / blocks | Matched / proposed tool tokens | First-call tok/s | Live repair tokens | CLI / graded s | Helper checks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7,680 | Off | 2,785 / 636 | 0 / 0 | 81.18 | 3,214 | 42.65 / 43.69 | 16/16 |
| 7,680 | On | 2,785 / 607 | 372 / 624 | 83.01 | 3,214 | 41.73 / 42.74 | 16/16 |
| 0 | Off | 1,089 / 231 | 0 / 0 | 71.02 | 4,180 | 55.76 / 56.81 | 15/16 |
| 0 | On | 1,139 / 221 | 289 / 752 | 73.08 | 2,332 | 35.77 / 36.78 | 15/16 |

With 7,680 hits, all three live requests matched on rendered input, output and cached-token count. Both agents correctly explained the extra pointer increment that left a NUL before the remaining text. The 20 copy offers removed 29 delivered blocks and the whole repair finished 2.17% sooner in this pair. Cold, outputs first diverged after 817 common tokens. Both edits dropped the underscore for the direct call `escape("a,z", ',')` in `src/tool.c`, returning `az` instead of `a_z`. The current exporter calls this helper with a zero replacement character. The candidate's final reply identified the remaining defect but left it in the file. The control returned an empty final reply. The different output lengths account for much of the cold time difference. [Paired measurements and answers](../results/tool-spans-32-controlled-repairs.json)

The closing width-32 control reproduced every opening live input, output and cache count in both conditions. Its warm CLI time was 42.99 s and the first response ran at 80.22 answer tok/s. Its cold CLI time was 55.97 s. Independent helper checks reproduced the opening grades of 16/16 warm and 15/16 cold. [Closing byte checks](../results/tool-spans-32-close-escape-branches.json) · [All three launches](../results/tool-spans-32-controlled-repairs.json)

A related experiment adds source text from the earlier file reads after removing Pocket Mai's line labels and escaping the text for JSON patch arguments. [Read-range copying](experiment-tool-read-source.md)

## Width 32 on three independent edits

| Pocket Mai task | Control CLI s | Copy CLI s | Independently checked outcome on both launches |
| --- | ---: | ---: | --- |
| aHolyC initializer indentation | 53.63 | 57.24 | Both passed the project tests and preserved ordinary continuation, but failed a separate opening brace and a nested initializer. Both replies described the formatter as fixed. |
| Parla Markdown fences | 31.79 | 28.04 | Both correctly handled backticks and tildes in the renderer and preview. Time through grading fell from 34.30 to 30.49 s. |
| acr checkout reuse | 155.86 | 153.50 | Both repairs claimed a changed pin triggers a fresh clone. Both failed the changed-pin and missing-pin-after-valid checks, scoring 9/11. |
| **Total** | **241.28** | **238.78** | **1/3 reviewed fixes, two contradicted completion reports and one empty first attempt per launch.** |

The control produced 15,273 tokens at 63.30 tokens per CLI second. Copying produced 15,101 at 63.24, with 488 of 1,232 proposed tool tokens accepted across 40 offers. The candidate's median device times were 45.17 ms at eight rows, 62.79 ms at 17, and 80.20 ms at 33, from 64, six and 64 graph replays respectively across the workloads. All 16 selected warm and cold sdb boundary positions agreed with a separate native one-token probe. These spot checks cover selected accepts, corrections and following tokens. The three held-out edits provide no evidence yet of fewer incorrect claims or a higher success rate. [Scorecard and graph timings](../results/tool-spans-comparison.json) · [Matched agent calls](../results/tool-spans-32-open-32-copy.json) · [Formatter layouts](../results/tool-spans-heldout-layouts.json) · [Candidate checkout assertions](../results/tool-spans-32-copy-checkouts.json)

## Width 64 on the matched sdb repair

With the 7,680-hit repair prefix, three width-64 launches delivered the same 3,098 tokens, patch and explanation. The second model call wrote the patch. It took 15.607 s with tool copying disabled and 14.383 and 14.096 s with mixed tool copying enabled, an answer-time reduction of 7.8–9.7% on those identical 1,410 tokens. Whole-repair CLI time fell from 50.17 to 49.41 and 48.60 s. All three left the second exporter broken, passed only 10/16 independent helper checks, and incorrectly said existing buffer capacity caused the failure. The cold repair made zero tool-copy offers in either mixed run. All three returned the same 4,443 tokens without an edit, taking 81.18, 81.39 and 81.54 s. [All four calls under each cache condition](../results/tool-width-64-controlled-repairs.json) · [Independent helper checks](../results/tool-spans-64-control-escape-branches.json)

| Independent width-64 edits | Tool copying off | Mixed, opening | Mixed, repeat |
| --- | ---: | ---: | ---: |
| Reviewed fixes out of three | 1 | 1 | 1 |
| Contradicted completion reports | 2 | 2 | 2 |
| CLI s, all attempts | 217.23 | 214.72 | 214.91 |
| Output tokens | 15,059 | 13,618 | 13,618 |
| Output tokens / CLI s | 69.32 | 63.42 | 63.37 |

Only Parla passed source review. At width 64 the two mixed launches reproduced each other, while the off control generated different answers and patches on all three tasks. The off control's second acr patch correctly forced Make to recheck a changed pin. It passed all eleven isolated assertions but failed the full upstream sequence. We isolated a twelfth check from that sequence. After initially fetching the full tag ref, the existing checkout must be reusable offline via an equivalent local tag. Upstream passed all twelve. The off control failed only this twelfth check on repair. The mixed repairs preserved this case and still failed the changed-pin and missing-pin checks. Equal task scores therefore hide different remaining defects. [Request comparison](../results/tool-spans-64-control-64-copy.json) · [All twelve checks](../results/tool-spans-64-checkout-offline.json) · [Actual Make dispatch and full suite](../results/tool-spans-64-control-checkout-trace.json)

## Live comparison

The opt-in switch `--source-tool-spans` uses the existing 17-, 33- or 65-row target graphs available at the selected verification width. It starts a fresh index at the native tool marker and discards it at the next control token. Reasoning, earlier tool calls and ordinary prompt tokens cannot seed this index. The native parser still validates and closes the tool call. A CPU regression checks the request and envelope boundaries, an early mismatch, the near-budget case and ordinary visible-text copying. [Verifier](../runtime/request_source.py) · [Replay and native boundary checks](../check_tool_source_spans.py)

The main comparison uses five fresh launches, each with the same 4,096 ranked rows, seven learned draft positions and the in-request sampler. Run 32 with ordinary text copying, 32 with argument copying, 64 with argument copying, 64 with ordinary text copying, then repeat the opening 32 control. The width-64 argument-copy launch also opens a nested [full-width-only comparison](experiment-tool-source-width.md) with two additional launches before the ordinary width-64 control. Both widths have a control with the same synchronous scheduler and reserved verification slots. Reproduce the same frozen sdb repair with zero and 7,680 cache hits, allowing its first live call 4,096 tokens. Separately run independent aHolyC, Parla and acr edits and charge all retries. Record tool offers and matches, native correction and following-token probes, first differing rendered inputs and outputs, reviewed fixes, wrong completion claims, time through grading and output tok/s. The extended initializer layout checks apply to every patch.

The controlled warm/cold repair primes the serial target cache before the measured request. The cache probe accepts both native DSpark and the in-request verifier, which share the same target stream. Its receipt records the observed hits. [Cache probe](../runtime/cache_probe.py)

The earlier graph timer filled its sample during the first 64 ordinary decode blocks. For this comparison, sample up to 64 CUDA graph replays **per observed shape**. Report the sample count and median device time for 8, 17 and 33 or 65 rows after the real-client tasks and before the correctness probes. This lets us compare the time spent on a longer verification against the ordinary blocks it could replace. The end-to-end time also charges index lookups and device writes. [Graph timer](../runtime/draft_depth.py) · [Grading script](../grade_tool_source_spans.py)

```sh
python3 light/experiments/check_tool_source_spans.py /tmp/tool-span-replay.json
light/run-inkling-light.sh --sampler in_request --draft-metrics --trace-chat-ids --draft-code-rows 4096 \
  --source-verify-width 32 --source-tool-spans --probe-prefix-cache \
  --trace-prompt-ids 09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6
python3 light/experiments/pmai_shortlist_repair_benchmark.py /tmp/tool-sdb.json --replay-prefix --first-live-max-tokens 4096 --workspace-root /path/to/original/matched-native-kernel-workspaces
python3 light/experiments/pmai_holdout_benchmark.py /tmp/tool-edits.json --max-tokens 4096 --workspace-root /path/to/original/matched-native-kernel-workspaces
python3 light/experiments/pmai_edit_benchmark.py /tmp/tool-acr.json --edit patch --tasks reuse_pin --max-tokens 4096 --workspace-root /path/to/original/matched-native-kernel-workspaces
python3 light/experiments/check_tool_source_spans.py /tmp/tool-native-probes.json --probe-input /tmp/tool-sdb.json
```
