# Copy patch arguments from earlier file reads

**Copying from numbered reads saved 1.41–1.73 CLI seconds on an identical warm sdb repair.** The copied 1,410-token response ran at 113.63 tok/s versus 100.12 and 100.73 in the two controls. The project regression still failed. The three other repository edits used direct whole-file reads and supplied zero range-copy offers. Keep this option available for workloads that use numbered ranges. [Real Pocket Mai results](../results/tool-reads-comparison.json) · [Fixed-output replay](../results/tool-read-source-replay.json)

## What the patch tool repeats

Pocket Mai showed the model five numbered ranges from two sdb files before the repair call. Its patch tool later emitted some of the same code in JSON strings. Searching the original prompt missed those matches. Line numbers split otherwise continuous code, and the JSON representation spells tabs, quotes and newlines differently. The candidate pairs each range with the actual tool call ID, validates the printed line sequence, removes the line labels and encodes the source as a JSON string. It indexes only the latest complete reads fitting a 32,768-character input budget. A separator prevents a proposal from crossing a range boundary.

Light does this work lazily once a patch or other tool envelope has generated an eligible anchor. The same verifier selects a continuation from the read ranges or the current tool arguments and checks the proposed tokens against the target. The five recorded tool payloads reproduce their original Pocket Mai result hashes. All 230 numbered lines matched the pinned source files, and the serving renderer and replay tokenizer agreed on all 3,030 IDs including five separators. [Pocket Mai reads and pinned revision](../results/sdb-repair-read-ranges.json) · [Range parser](../runtime/tool_read_source.py) · [Verifier](../runtime/request_source.py)

## Replay against delivered tokens

Each cell counts matches on the exact saved output. The last column counts original native blocks entirely covered by those matches. The full replay covers six calls from one task with three distinct outputs. The third output ended during reasoning and generated no tool offers under either policy. [All calls and input representations](../results/tool-read-source-replay.json)

| Cache hits | Width | Source available | Offers | Matched tokens | Original blocks covered |
| ---: | ---: | --- | ---: | ---: | ---: |
| 7,680 | 32 | Current tool | 18 | 304 | 35 |
| 7,680 | 32 | Reads and current tool | 22 | 527 | 64 |
| 0 | 32 | Current tool | 16 | 295 | 35 |
| 0 | 32 | Reads and current tool | 17 | 479 | 60 |
| 7,680 | 64 | Current tool | 14 | 332 | 39 |
| 7,680 | 64 | Reads and current tool | 14 | 582 | 72 |
| 0 | 64 | Current tool | 13 | 320 | 39 |
| 0 | 64 | Reads and current tool | 11 | 523 | 67 |

The width-64 selector used an earlier read for eight warm offers and six cold offers. Those reads contributed 308 and 261 matches respectively. A new verification shape can change the block boundaries and the greedy continuation. These counts alone establish neither live speed nor fix quality. [Representation replay script](../check_tool_read_source.py)

## Thor comparison

Use width 64, seven learned proposals, the 4,096-row code shortlist and the same synchronous verifier in four fresh launches. Use current-tool copying in the opening and closing controls, then compare the range-only and full-file treatments between them. Repeat the sdb repair with zero and 7,680 cache hits, then run the independent aHolyC formatter, Parla Markdown and acr checkout tasks through Pocket Mai on each launch. Charge read preparation, all model calls, all retries and time to a reviewed fix. Record per-source acceptance, graph times by shape, output tok/s, the first divergent output token, wrong completion claims and independent helper, layout and checkout checks. [Matched workload commands](experiment-tool-source-spans.md#live-comparison) · [Live grader](../grade_tool_source_spans.py)

The fresh opening control reproduced all 22 model requests, output digests and cache counts from the previous mixed width-64 launch on the three repository edits. It fixed Parla in 33.77 s through grading, failed aHolyC and acr, and gave two contradicted completion reports. Across the three edits it produced 13,618 tokens in 214.91 CLI s (63.37 tok/s). On the frozen sdb repair it finished in 48.63 s warm and 80.67 s cold. Neither patch passed the project regression. The warm edit passed 10/16 independently executed helper checks and advised increasing an already adequate buffer. The cold run correctly explained the cursor defect and left the tree unchanged, scoring 5/16. [Matched historical requests](../results/tool-reads-previous-open-calls.json) · [Outcome and latency](../results/tool-reads-comparison.json) · [Independent byte checks](../results/tool-reads-sdb-bytes.json)

The formatter, renderer and checkout-reuse agent all selected `files_read` in this control. Replaying two of those real file bodies motivated the [whole-file treatment](experiment-tool-file-source.md) in the third launch.

### Range-only results on the frozen sdb repair

| Source / cache hits | Complete live tokens | CLI s | Live tokens per CLI s | Tool matches / offers across calls | Helper checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current tool, 7,680 | 3,098 | 48.63 | 63.71 | 369 / 16 | 10/16 |
| Add ranges, 7,680 | 3,098 | 46.90 | 66.06 | 653 / 16 | 10/16 |
| Current tool, closing, 7,680 | 3,098 | 48.31 | 64.13 | 369 / 16 | 10/16 |
| Current tool, 0 | 4,443 | 80.67 | 55.08 | 0 / 0 | 5/16 |
| Add ranges, 0 | 4,443 | 80.45 | 55.23 | 0 / 0 | 5/16 |
| Current tool, closing, 0 | 4,443 | 80.08 | 55.48 | 0 / 0 | 5/16 |

The warm second request produced exactly the same 1,410 tokens and had the same 10,048 input cache hits in both runs. Its answer took 14.08 s on the opening control and 12.41 s with read ranges (100.12 and 113.63 tok/s). Nine of the sixteen offers in the candidate came from the earlier file reads and matched 351 tokens. The complete warm repair gained 1.73 CLI s. Read preparation across its four live requests took 12.4 ms. In the cold case it cost 13.7 ms and supplied zero offers. All four provider requests in each cache condition reproduced the opening input and output IDs, cache hits, final answer and diff. Both conditions still failed the project regression. [Warm range-only repair](../results/tool-spans-reads-shared-sdb.json) · [Cold range-only repair](../results/tool-spans-reads-cold-sdb.json) · [Opening warm control](../results/tool-spans-reads-open-shared-sdb.json) · [Opening cold control](../results/tool-spans-reads-open-cold-sdb.json)

All 14 separately evaluated native next-token probes agreed at sampled positions around warm tool-copy acceptances and corrections. Across the three other repository edits, the range-only engine found zero eligible ranges. It exactly reproduced all 22 opening model inputs, outputs and cache counts. Both arms used 13,618 tokens in 214.91 CLI s, passed 1/3 after review and produced two contradicted completion reports. The passing Parla edit took 33.80 versus 33.77 s through grading. In both acr attempts the candidate passed 10/12 isolated checks but failed a changed pin and a missing pin after a valid checkout. The aHolyC patch still misindented both additional initializer layouts. [Native boundary probes](../results/tool-spans-reads-shared-native-probes.json) · [Paired independent requests](../results/tool-reads-open-reads-calls.json) · [Twelve checkout behaviors](../results/tool-reads-checkouts.json) · [Formatter output](../results/tool-reads-heldout-layouts.json)

The closing control reproduced all 22 opening model inputs, output streams and cache counts. Its three edits took 212.99 CLI s, and the correct Parla fix took 33.72 s through grading. Its warm sdb patch response took 14.00 s for the same 1,410 tokens. The range-only candidate consequently beat both controls on that warm repair and fell between them on the cold repair. [Opening and closing requests](../results/tool-reads-open-reads-close-calls.json) · [Closing warm repair](../results/tool-spans-reads-close-shared-sdb.json) · [Closing cold repair](../results/tool-spans-reads-close-cold-sdb.json)

```sh
python3 light/experiments/check_tool_read_source.py /tmp/tool-read-replay.json --tokenizer "$TOKENIZER_JSON"
light/run-inkling-light.sh --sampler in_request --source-verify-width 64 --source-tool-spans reads \
  --draft-code-rows 4096 --draft-metrics --trace-chat-ids --probe-prefix-cache \
  --trace-prompt-ids 09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6
```
