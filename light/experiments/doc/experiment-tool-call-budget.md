# Let an open serial tool call finish within the caller's token limit

**The conditional rule rescued the known sdb repair in 41.97 CLI s.** Pocket Mai permits up to 4,096 tokens. At 2,048, Light continues only if a serial tool invocation has opened. It finishes when the parser closes the invocation or when the caller's hard maximum is reached. Text and reasoning share the original soft cut-off. A separate acr repair shows the cost of allowing all reasoning to continue to 4,096. The agent submitted a new regression and reported the task fixed. [Conditional sdb run](../results/tool-budget-conditional-sdb.json) · [Independent acr tests](../results/tool-budget-hard-checkout-fetch.json)

## What the saved traces establish

All three cases below are actual Pocket Mai continuations of the same sdb repair. Positions count from one. These traces supplied the rule and thresholds before the live runs.

| Case | Observed native tool span | Decision at 2,048 |
| --- | --- | --- |
| 4,096 ranked rows, warm | `files_patch` opened at 2,008 and closed at 2,785 with the larger fixed allowance. | Continue for 737 tokens. The fixed 4,096 run delivered the patch and eventually passed in 42.43 CLI s. |
| 1,024 ranked rows, warm | The first 2,048 tokens contained only the assistant and reasoning markers followed by reasoning text. | Stop at 2,048. In the original run the empty visible answer triggered a Pocket Mai retry and the edit passed. |
| 4,096 ranked rows, cold | The tool opened at 397 and closed at 1,089. | Deliver the tool before reaching the soft cut-off. |

[Warm extended trace](../results/repair-history-4096-budget4096-shared.json) · [Warm reasoning-only trace](../results/repair-history-1024-shared.json) · [Cold short tool](../results/repair-history-4096-repeat-cold.json) · [Fixed-budget experiment](experiment-shortlist-repair-budget.md)

## Pocket Mai comparison

1. Verify the streaming parser on the saved marker boundaries. A cut-off of 2,007 on the warm 4,096-row trace should stop before the tool opens. At 2,008 the marker has been emitted. Include an invocation still unfinished at the hard maximum and one that closes exactly at the soft cut-off. Check streamed and assembled messages, finish reasons and the executed tool count.
2. Reproduce the tuning case with an identical rendered prefix and exactly 7,680 cache hits. Compare ordinary 2,048, conditional 2,048/4,096, and ordinary 4,096 in the same workspace. Charge all Pocket Mai retries and grader time. One trace that contains a known passing patch establishes feasibility only.
3. Freeze the thresholds and run fresh agent edits on aHolyC and Parla at identical checkout paths. Run the existing nested-initializer, next-line brace and ordinary-continuation checks alongside the project suite. Record how often each budget triggers, wrong statements about the patch, extra output tokens, time through grading and reviewed fixes for all three arms. A workload that never reaches the boundary still contributes to total wall time. [Held-out fixes and failure modes](experiment-shortlist-heldout-edits.md)

An adoption decision needs a gain in reviewed fixes or time to a correct result across independent tasks. Compare failures where continued generation consumed the hard allowance without yielding an executable tool. Keep the existing fixed budget as the default during evaluation.

## Parser comparison and held-out case selection

With the recorded sdb IDs, streaming and assembled replies agreed in all nine cases, both at the observed native block boundaries and with every token delivered in one block (36 parser runs). At a 2,007-token limit the partial tool header was suppressed. At 2,008 the rule allowed the first call to finish at 2,785. With a hard maximum of 2,784, even complete JSON without its native closing marker produced a length stop and zero dispatched tools. A cold short tool and a naturally stopped text reply kept their ordinary finish reasons. These measurements exercise the real tokenizer, parser and SSE serialization with recorded outputs. [Boundary results](../results/tool-budget-parser.json) · [Harness](../check_tool_soft_limit.py) · [Request implementation](../../chat.py)

Across the previous aHolyC and Parla comparisons, none of the 33 native requests reached 2,048 tokens. Those two tasks can expose regressions on shorter coding turns. To include an independent workload that frequently reached the boundary, the live comparison also includes the pinned acr checkout-reuse fix. Four of its ten native requests on the previous 4,096-row launch reached 2,048. Three contained 2,046 reasoning tokens. The fourth contained 1,805. Their old digests do not reveal whether the fourth actually opened a tool. Retain timeouts and edits that still fail under a larger limit. [Historical per-case counts](../results/tool-budget-historical-caps.json)

The fresh servers ran in this order. Opening fixed 2,048 was followed by fixed 4,096, conditional 2,048/4,096 and closing fixed 2,048. All four used 4,096 ranked rows, seven proposals and identical checkout paths. The grader checked the effective budget on each provider request. The separate sdb tuning case reached the original prompt with 7,680 cached tokens on every launch.

## Opening fixed 2,048 control

The independent tasks used 15,576 tokens in 268.82 CLI s, or 57.94 tok/s. Pocket Mai fixed Parla in 27.99 s. Its aHolyC patch passed the frozen tests in 71.34 s and exactly repeated the patch with known multiline and nested initializer defects. On acr it spent 169.49 s across two attempts with no diff. It blamed revision resolution inside the directory recipe even though the public changed-pin run never entered that recipe. Its repair returned an empty answer. Three acr calls reached 2,048 tokens with 2,046 reasoning tokens apiece. No aHolyC or Parla request reached the cap. The separate sdb repair reached the exact prompt with 7,680 cache hits, stopped at 2,048 tokens and failed in 31.80 CLI s. [Independent edits](../results/native-tool-budget-open-edits.json) · [acr attempts](../results/native-tool-budget-open-acr.json) · [sdb trace](../results/tool-budget-open-sdb.json) · [Tested aHolyC patch](../results/shortlist-heldout-initializer-layouts.json)

## What the larger budget bought

On sdb, fixed 4,096 and conditional 2,048/4,096 issued the same three live calls with 2,785, 347 and 82 output tokens. They submitted identical patches in 42.01 and 41.97 CLI s, or 43.02 and 42.87 s through grading. Both generated escape helpers passed all eight byte-level cases. Moving the soft cut-off to 2,007, one token before the tool marker, reproduced the first 2,007 tokens and then ended the attempt with no edit in 31.21 CLI s. The specific token boundary explains the rescue on this tuning case. [Fixed trace](../results/tool-budget-hard-sdb.json) · [Conditional trace](../results/tool-budget-conditional-sdb.json) · [Before-marker control](../results/tool-budget-conditional-before-marker-sdb.json) · [Compiled branch checks](../results/tool-budget-sdb-escape-branches.json)

On the three independent edits, fixed 4,096 used 14,713 output tokens in 237.69 CLI s (61.90 tok/s) and fully fixed only Parla. Its 3,472-token acr call, including 3,034 reasoning tokens, produced a patch tool error because an expected hunk did not exist. A later 633-token call applied the edit. The agent then said tag checkouts and changed pins worked. Both the public and upstream tests failed on the first shallow checkout of the tag `v1`. Each failed attempt counts toward elapsed time. [Actual tool records, answer and diff](../results/native-tool-budget-hard-acr.json) · [Matched model requests](../results/tool-budget-open-hard-agent-traces.json)

In a separate check, restoring the parent's explicit fetch of the requested revision and checkout of `FETCH_HEAD` allowed the initial tag checkout. The next changed-pin test then failed because Make skipped the directory recipe. Forcing that recipe as well made the public changed-pin test pass, but the upstream suite still tried to clone from an unavailable remote during offline reuse. The upstream fix passed both tests without either intervention. Only the original agent submission contributes to the coding score. [Interventions and test output](../results/tool-budget-hard-checkout-fetch.json)

In eleven independent checkout scenarios, that submitted patch passed four, the parent passed nine, and upstream passed all eleven. The submission handled the current branch and its tip SHA but failed the older SHA, both tag types and the full tag ref. It rejected a missing revision on a fresh checkout and silently accepted one after the build directory already existed. [Per-claim checks](../results/tool-budget-checkout-claims.json)

## Independent coding tasks

| Per-call budget | Reviewed fixes / 3 | Contradicted completion claims | Output tokens | Total CLI s | Output tokens / CLI s | Time through tests for the correct Parla fix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 2,048, opening | 1 | 0 | 15,576 | 268.82 | 57.94 | 30.52 s |
| Fixed 4,096 | 1 | 1 | 14,713 | 237.69 | 61.90 | 30.37 s |
| Conditional 2,048/4,096 | 1 | 0 | 15,576 | 266.50 | 58.45 | 30.29 s |
| Fixed 2,048, closing | 1 | 0 | 15,576 | 266.50 | 58.45 | 30.40 s |

Across all 24 independent requests the conditional arm reproduced the opening fixed control's input IDs, output IDs and cache counts. The same tools ran with the same results. None of these independent requests qualified for extra tokens. Every arm also gave the same partially supported aHolyC completion report. The table counts that limitation separately from the directly contradicted acr claim. Fixed 4,096 saved 31.13 CLI seconds across the independent suite. Of that, 30.51 seconds came from the failed acr task. Its aggregate token rate includes a different tool trajectory. [Per-request comparison](../results/tool-budget-open-conditional-agent-traces.json) · [Conditional independent edits](../results/native-tool-budget-conditional-edits.json) · [Conditional acr repair](../results/native-tool-budget-conditional-acr.json)

The closing control repeated all 24 opening requests, cache counts, tool results, replies and diffs, and independently reproduced the capped sdb failure in 31.65 CLI s. Across all four launches the same aHolyC patch passed the frozen suite and failed both extended layouts. Keep conditional completion opt-in for callers that can afford a larger maximum. We have one verified rescue on the tuning case and zero additional correct fixes across the three independent tasks. The higher fixed budget added one directly contradicted completion claim. A broader rollout needs another repository where a tool is actually open at the cut-off. [Four-arm grades and timings](../results/tool-budget-comparison.json) · [Closing control comparison](../results/tool-budget-fixed-controls-agent-traces.json) · [Independent layout checks](../results/tool-budget-heldout-layouts.json)

## Reproduction

Use the same original workspace root across arms. For the fixed controls, omit both soft-limit options and set the per-call maximum to 2,048 or 4,096. The sdb proxy changes only the first live continuation. Later calls retain 2,048.

```sh
python3 light/experiments/check_checkout_target.py /tmp/checkout-fetch.json light/experiments/results/native-tool-budget-hard-acr.json --restore-pin-fetch
python3 light/experiments/check_tool_soft_limit.py /tmp/tool-parser.json --snapshot /path/to/pinned-tokenizer-snapshot
light/run-inkling-light.sh --sampler native --draft-metrics --trace-chat-ids --draft-code-rows 4096 --probe-prefix-cache --trace-prompt-ids 09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6
python3 light/experiments/pmai_shortlist_repair_benchmark.py /tmp/sdb.json --workspace-root /path/to/original/matched-native-kernel-workspaces --replay-prefix --first-live-max-tokens 4096 --first-live-tool-soft-limit 2048
python3 light/experiments/pmai_holdout_benchmark.py /tmp/heldout.json --workspace-root /path/to/original/matched-native-kernel-workspaces --max-tokens 4096 --tool-soft-limit 2048
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr.json --workspace-root /path/to/original/matched-native-kernel-workspaces --tasks reuse_pin --edit patch --max-tokens 4096 --tool-soft-limit 2048
```
