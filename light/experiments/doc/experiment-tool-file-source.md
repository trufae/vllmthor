# Reuse complete Pocket Mai file reads inside patch arguments

**Keep whole-file copying experimental.** In the live Pocket Mai comparison it delivered the correct Parla edit about three seconds sooner, triggered an extra repair on aHolyC, and added over 92 seconds to the failed acr edit. The candidate and opening control each fixed one of the three tasks. On the first recorded aHolyC patch, replaying the same output with the file body available had raised matched tokens from 290 to 594 at width 64. The live model followed a different trajectory. [End-to-end grades and counters](../results/tool-reads-comparison.json) · [Per-request replays](../results/tool-file-source-replay.json) · [Range-only experiment](experiment-tool-read-source.md)

## Evidence supplied to the model

The reproduction executes the two recorded `files_read` calls in Swift Pocket Mai 1.16.4 at the pinned parent revisions. The provider receives the file as a text part inside a named file wrapper. Both tool-result hashes match the original client records. The script removes only the observed wrapper and checks the recovered bytes against Git and the source text against the original rendered model prompt. For aHolyC this yields 15,237 bytes or 9,131 JSON-escaped source tokens. For Parla it yields 25,093 bytes or 8,714 such tokens. The extra argument to the verifier uses only text already present in the request. [Reproduction script](../check_tool_file_source.py) · [Source extraction](../runtime/tool_read_source.py)

The four served token sequences, their original block boundaries and the two shared input sequences are archived with the request IDs. Replaying from the archive reproduced the complete result from the original server logs. [Compressed token traces](../results/tool-file-source-traces.json.gz)

| Recorded request | Source spans from current tool only, matched tokens / offers | With file body, matched tokens / offers | Original blocks covered, before → after |
| --- | ---: | ---: | ---: |
| aHolyC, control output | 290 / 22 | 594 / 30 | 34 → 77 |
| aHolyC, closing mixed output | 293 / 23 | 596 / 31 | 23 → 64 |
| Parla, control output | 16 / 2 | 36 / 4 | 2 → 4 |
| Parla, closing mixed output | 14 / 2 | 34 / 4 | 2 → 4 |

All rows use a maximum width of 64 with a 16-token fallback. The two output traces per task come from separate native-verifier launches. The replay records width 32 as well. Eight additional offers under this policy on the formatter covered 41–43 additional original blocks. The renderer needed two extra offers to cover two extra blocks. The actual live continuation, graph shape costs and correct-edit latency determine whether the extra verification pays. [Observed inputs, outputs and cache counts](../results/tool-file-source-replay.json)

Before the whole-file launch, the earlier mixed control had median target GPU times of 44.90 ms for eight rows, 64.55 ms for 17 and 100.42 ms for 65. Applied to the trace with native tool blocks, the formatter's 43 additional covered blocks, ten additional wide offers and two fewer short offers project a **1.06 s reduction** in graph work. Parla's two additional covered blocks and two wide offers project a **0.11 s increase**. These estimates hold the saved output and original boundaries fixed and omit indexing, host and draft costs. [Measured graph shapes](../results/tool-spans-comparison.json) · [Per-task calculation](../results/tool-file-source-replay.json)

## Live comparison

Use four fresh width-64 engines in order. The opening uses the current tool alone. The second adds numbered read ranges. The third adds complete direct whole-file reads to that same range policy. The closing repeats the opening. Hold fixed the seven learned proposals, 4,096 ranked code rows, input character budget, output allowances, tool permissions and checkout paths. Reject partial-file notices, missing call IDs and mismatched filenames. Compare the two cache conditions of the frozen sdb repair separately from the three repository edits. aHolyC and Parla supplied the evidence for tuning. The acr checkout repair tests transfer.

```sh
python3 light/experiments/check_tool_file_source.py /tmp/file-read-replay.json --tokenizer "$TOKENIZER_JSON"
light/run-inkling-light.sh --sampler in_request --source-verify-width 64 --source-tool-spans files \
  --draft-code-rows 4096 --draft-metrics --trace-chat-ids --probe-prefix-cache \
  --trace-prompt-ids 09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6
```

## Live formatter and renderer

The whole-file engine found exactly one earlier read containing 9,131 seed tokens on the first formatter patch. The opening control emitted 2,951 tokens on that call in 39.06 handler seconds. The candidate emitted 2,439 in 35.57 s and the first output difference occurred after 1,635 common tokens on identical input with 3,584 cache hits. Actual tool matches fell from 293 to 252 on the changed output, including 102 from the file. The original fixed-output replay had projected 596 matches. Only the first, 44-token read request was identical across the two initial attempts. [Live edit transcripts](../results/native-tool-spans-reads-files-edits.json) · [Opening comparison](../results/tool-reads-open-reads-files-calls.json) · [Replay](../results/tool-file-source-replay.json)

The initial formatter edit failed the public reproduction. After a second Pocket Mai attempt, the ordinary continuation and upstream tests passed, but separate-opener and nested initializers still failed when compiled independently. The reply asserted that the fix was in place. Combined CLI time was 95.96 s against 56.93 s for the opening control, which also missed those layouts. On Parla, the candidate's reported capture groups and the compiled outputs agreed. The correct edit took 30.85 s through grading, versus 33.77 s for the opening control and 33.80 s for range-only. Both patch requests changed output tokens. [Compiled formatter layouts](../results/tool-reads-heldout-layouts.json) · [Verified completion claims](../results/shortlist-heldout-claims.json) · [Range-only comparison](../results/tool-reads-open-reads-calls.json)

## Transfer to acr checkout reuse

The whole-file candidate spent 58.08 CLI s on its first attempt and 161.04 s on its repair. The first attempt made no edit. The repair left a 928-byte diff and returned an empty answer. Both attempts passed 10/12 isolated checkout checks. A changed pin and a missing pin after a valid checkout still failed. The two attempts used 14,152 output tokens and 219.12 CLI s, versus 7,622 tokens and 126.65 s in the opening control. Neither fixed the reported bug. [Actual attempts and diff](../results/native-tool-spans-reads-files-acr.json) · [Twelve independently executed checkout behaviors](../results/tool-reads-checkouts.json)

Across the three tasks, whole-file copying produced 22,632 output tokens in 343.40 CLI s (65.91 tok/s). The opening and range-only runs each produced 13,618 tokens in 214.91 CLI s (63.37 tok/s). The higher rate came with 9,014 additional tokens and 128.49 additional seconds. Whole-file copying yielded one contradicted completion claim, one supported claim, two attempts without a completion claim and one empty answer. The opening yielded two contradicted claims, one supported claim and one attempt without a completion claim. The narrower claim count gives no evidence of greater reliability on these tasks. [Per-attempt grades and timing](../results/tool-reads-comparison.json)

| Fresh engine | Reviewed fixes | CLI s, all edits and retries | Output tok/CLI s | Seconds to correct Parla edit, including grading |
| --- | ---: | ---: | ---: | ---: |
| Current tool, opening | 1/3 | 214.91 | 63.37 | 33.77 |
| Add numbered reads | 1/3 | 214.91 | 63.37 | 33.80 |
| Add numbered and whole-file reads | 1/3 | 343.40 | 65.91 | 30.85 |
| Current tool, closing | 1/3 | 212.99 | 63.94 | 33.72 |

The closing control reproduced the opening inputs, outputs and cache hits on all 22 calls. Its complete acr task took 125.29 CLI s. Across the three edits, whole-file copying took 60–61% longer than the two controls. All four arms missed the two independent formatter layouts and the same changed-pin and missing-pin regressions. [Opening versus closing requests](../results/tool-reads-open-reads-close-calls.json) · [Checkout results](../results/tool-reads-checkouts.json) · [Formatter results](../results/tool-reads-heldout-layouts.json)

### Native checks at the first differing token

After the closing workload, we supplied the exact shared token prefix up to each first live patch divergence and requested one native greedy token twice. For the formatter, both probes matched the opening token, ID 1,413, after 1,635 common output tokens. For Parla, both matched the whole-file token, ID 149,863, after 454 common output tokens. The formatter probes had 12,288 and 12,352 cached tokens on the extended prefix. Both Parla probes had 11,840. Both original patch requests started with 3,584 cached tokens. Twenty separately sampled tool-copy boundary checks had agreed with native on the whole-file engine. Inspecting the actual first divergences showed the native preference could go either way, even when the repository-level verdict stayed the same. [Native first-divergence probes](../results/tool-file-source-native-divergence.json) · [Sampled tool-copy boundaries](../results/tool-spans-reads-files-heldout-native-probes.json)
