# Require a full-width source match inside a patch tool

**Keep mixed offers when running the width-64 patch verifier.** Full-width-only took 221.74 CLI seconds across three independent edits, against 214.72 and 214.91 for the two mixed controls. All three fixed only Parla and made two contradicted completion reports. They also failed the sdb repair in both cache conditions. [Graded results](../results/tool-spans-comparison.json) · [Matched controls](../results/tool-spans-64-copy-64-copy-close.json)

When Light finds repeated code inside the arguments of a single tool call, its width-64 policy can offer 64 tokens or fall back to 16. The fallback can cost more than continuing with native seven-proposal decoding. The candidate requires 64 available source tokens before issuing a tool offer. The target still checks every offered ID and can reject on the first token. [Sampler](../runtime/request_source.py) · [Initial tool-copy experiment](experiment-tool-source-spans.md)

## Frozen Pocket Mai repairs

Replay the actual delivered tokens and native block boundaries. The last column counts original blocks fully covered by the offers. These traces came from one sdb escaping repair with two cache conditions, including a repeat of the cold output under a different draft shortlist.

| Repair and cache | Allowed tool offers | Offers | Tokens proposed | Tokens matched | Original blocks covered |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,096 ranked rows, warm | 16 or 64 | 14 | 512 | 332 | 39 |
| Same warm repair | 64 | 6 | 384 | 274 | 34 |
| 4,096 ranked rows, cold | 16 or 64 | 13 | 448 | 320 | 39 |
| Same cold repair | 64 | 5 | 320 | 262 | 34 |

In both completed repairs the eight short offers matched 58 of their 128 positions. Dropping them gave back five originally covered native blocks. If those block boundaries held in live inference and other costs were equal, dropping them would save device time whenever eight 17-row verifications cost more than five eight-row native steps. The 1,024-row cold replay reproduced the cold counts. Neither policy made an offer on the 1,024-row warm reply that exhausted its budget during reasoning. [Raw replay of all four calls](../results/tool-source-span-replay.json)

## Thor comparison

### Matched repairs on three width-64 launches

All three launches received identical inputs and produced identical output IDs, cache counts, final answers and diffs throughout all four live calls under each cache condition. Only the second warm call proposed a copy. Results include the actual Pocket Mai tool rounds. [All eight pairs of model requests](../results/tool-width-64-controlled-repairs.json)

| Cache / policy | Live tokens | Patch-producing call, matched / proposed in offers | Seconds for that answer | Complete repair CLI s | Project outcome |
| --- | ---: | --- | ---: | ---: | --- |
| 7,680 hits, 16 or 64 | 3,098 | 369 / 592 in 16 | 14.383 | 49.41 | One exporter fixed, upstream test failed |
| 7,680 hits, full 64 | 3,098 | 302 / 448 in 7 | 14.234 | 48.98 | Same patch, 10/16 byte checks |
| 7,680 hits, mixed repeat | 3,098 | 369 / 592 in 16 | 14.096 | 48.60 | Same patch, 10/16 byte checks |
| Cold, 16 or 64 | 4,443 | No offers | — | 81.39 | No edit |
| Cold, full 64 | 4,443 | No offers | — | 81.63 | No edit |
| Cold, mixed repeat | 4,443 | No offers | — | 81.54 | No edit |

On the 1,410-token warm call that produced the patch, the candidate's 14.234 s fell between the mixed controls at 14.383 and 14.096 s. Nine fewer checks gave up 67 matched tokens. All three warm answers said the buffers needed resizing even though both reserve four times the input length plus four. Each cold answer eventually diagnosed the double increment and left the tree untouched. On the repeated mixed launch, all eight native one-token probes agreed at selected boundaries of the second warm call, including after a rejected token. All 12 selected positions also agreed on the independently graded aHolyC and Parla patch calls. [Helper checks](../results/tool-spans-64-full-escape-branches.json) · [Warm patch boundaries](../results/tool-spans-64-copy-close-shared-native-probes.json) · [Independent edit boundaries](../results/tool-spans-64-copy-close-heldout-native-probes.json)

On the three independent edits, the opening mixed launch passed Parla, missed two aHolyC initializer layouts and failed acr checkout reuse. The model issued two contradicted completion reports. The cohort consumed 214.72 CLI s for 13,618 tokens, or 63.42 tokens per CLI second. The four aHolyC calls matched the width-32 copying launch on every input, output and cache count. They took 56.72 versus 57.06 server seconds for the same 3,881 output tokens. Much of the end-to-end time difference between widths came from an unsuccessful acr attempt taking a different path. [Graded edits and graph timings](../results/tool-spans-comparison.json) · [Request comparison](../results/tool-spans-32-copy-64-copy.json) · [Checkout checks](../results/tool-spans-64-copy-checkouts.json)

| Independent Pocket Mai edits | Mixed, opening | Full width only | Mixed, closing |
| --- | ---: | ---: | ---: |
| Reviewed fixes out of three | 1 | 1 | 1 |
| Contradicted completion reports | 2 | 2 | 2 |
| Accepted / proposed tool tokens | 636 / 1,904 | 642 / 1,728 | 636 / 1,904 |
| Tool verification offers | 38 | 27 | 38 |
| Total CLI s, including failures | 214.72 | 221.74 | 214.91 |
| Tokens per CLI second | 63.42 | 63.83 | 63.37 |

The full-width policy spent 7.02 more seconds across these edits. On aHolyC it generated a different patch after diverging on call two with the same prompt and 3,584 cache hits. Both patches passed the project tests and failed the same two independent layouts. Parla and both acr attempts reproduced every input, output and cache count across 18 calls. The sole reviewed fix, Parla, took 31.18 and 31.58 CLI s respectively. The closing mixed launch reproduced all 22 opening input and output digests, cache counts, final answers and diffs. Its confirmed Parla repair took 31.45 CLI s. Across the two mixed controls, requiring 64 tokens throughout cost 6.83–7.02 s for the same reviewed outcomes. [Closing comparison](../results/tool-spans-64-full-64-copy-close.json) [Call comparisons](../results/tool-spans-64-copy-64-full.json) · [Independent formatter tests](../results/tool-spans-heldout-layouts.json) · [Full-width checkout tests](../results/tool-spans-64-full-checkouts.json)

### Run conditions

Use three consecutive width-64 launches with the same 4,096 ranked rows and seven DSpark proposals. Run mixed offers, full-width offers, then mixed offers again. For each launch, replay the warm and cold Pocket Mai repairs and run the independent aHolyC formatter, Parla parser and acr checkout tasks. Measure output tok/s and CLI seconds including failures, time to a reviewed fix, wrong completion claims, observed offer lengths, native token agreement at source boundaries and GPU times by graph shape. A higher acceptance percentage can coincide with fewer tokens reused. The deployment decision depends on the live timings and grades. [Run commands and independent cases](experiment-tool-source-spans.md#live-comparison) · [Grader](../grade_tool_source_spans.py)

```sh
python3 light/experiments/check_tool_source_spans.py /tmp/tool-source-width.json
light/run-inkling-light.sh --sampler in_request --source-verify-width 64 --source-tool-spans full \
  --draft-code-rows 4096 --draft-metrics --trace-chat-ids --probe-prefix-cache \
  --trace-prompt-ids 09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6 \
  --trace-prompt-ids 7ac89e0af6866e4486f0530dff072ee7a8025366bdce9e31263392f3a88cdb53 \
  --trace-prompt-ids 239e9132e2e785f899531957f3bf4e199ff861affecceb9539f13005e9089f64 \
  --trace-prompt-ids c532ac683a8715479289f1e3d8b65d6a336fcc1cd40cb65dfbb41d9048c9de2f
python3 light/experiments/check_tool_source_spans.py /tmp/warm-probes.json --probe-input /tmp/tool-sdb.json
python3 light/experiments/check_tool_source_spans.py /tmp/heldout-probes.json \
  --heldout-input /tmp/tool-edits.json --server-log /path/to/launch-server.log
```
