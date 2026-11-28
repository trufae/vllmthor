# Adaptive draft depth on the same long Pocket Mai repair

**Fixed seven and the host-timed controller each solved one of the two cache conditions. Cost ratio 1.19 solved neither.** Host timing delivered a correct warm repair in 47.86 s through project grading. Fixed seven took 62.37 and 62.86 s. The host-timed model also proposed an unnecessary allocation change in its reply. Both fixed controls returned an empty final reply after editing. Keep host timing opt-in and include the model's diagnosis alongside the edit grade. [Eight graded repairs](../results/depth-repair-comparison.json)

The eight-block controller produced 4,608 checked tokens 8.5–9.8% faster than fixed seven and solved three of five repository edits on both runs. On the five edits, just 597 output tokens occurred in identical provider calls before the fixed-seven and opening adaptive conversations diverged. Those tokens took 13.26 handler seconds fixed and 13.18 adaptive. The complete edits used 32,254 and 23,821 output tokens respectively. The two engines did different amounts of work. A controlled continuation can show how they handle a long, identical patch request. [Paired provider calls](../results/depth-fixed-and-timed-agent-replay.json) · [Complete edit outcomes](../results/adaptive-depth-cost-ratio-edits.json)

## Paired repair in sdb

Use the existing 10,084-token sdb escaping repair after the formatter and renderer tasks on each of four fresh engines. Compare fixed seven, host-timed adaptive four/seven, adaptive with cost ratio 1.19, and closing fixed seven. Run each repair twice with either zero or 7,680 cached tokens. Reverse cache order on the second and fourth engines. Keep the ordinary 32K vocabulary, 4,096-token limit on the measured call and 2,048-token limit on later calls. The primer runs only after the two independent edits finish. Count this known sdb task separately from transfer to new repositories. [Frozen Pocket Mai conversation](experiment-shortlist-repair-replay.md#holding-the-repair-conversation-fixed) · [Independent transfer protocol](experiment-dspark-depth-transfer.md)

Pocket Mai performs nine recorded file reads and the harness verifies their contents. The model generates the repair from the fourth request of the repair turn onward. Require the identical rendered prompt digest and observed cache count before comparing calls. Record the first differing output token and its block position, committed tokens per block, observed widths in reasoning and tool arguments, request handler time and tokens/s. Include the complete repair CLI time, actual tool operations, both project regressions, and the sixteen exporter byte checks. Compare the explanation with the behavior of the original helper. Different outputs can still produce the same correct diff or different factual explanations. [Replay harness](../pmai_shortlist_repair_benchmark.py) · [Byte checks](../check_escape_branches.py) · [Previous explanation grades](../results/depth-controller-escape-explanations.json)

```sh
light/run-inkling-light.sh --sampler native --draft-metrics --adaptive-depth-window 8 \
  --probe-prefix-cache --trace-chat-ids \
  --trace-prompt-ids 09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6
python3 light/experiments/pmai_shortlist_repair_benchmark.py /tmp/depth-repair-cold.json \
  --replay-prefix --first-live-max-tokens 4096 --cold \
  --workspace-root /path/to/original/matched-native-kernel-workspaces
```

Omit `--cold` for the 7,680-hit condition.

## Fresh fixed-seven control

Both fixed-seven repairs passed the repository's existing tests. Only the warm repair passed all 16 separately executed helper checks. The cold edit dropped the underscore when a caller asked the helper to replace a comma. Both sessions ended without a final answer. The four live calls in each row exclude the scripted prior reads. [Paired grades and request costs](../results/depth-repair-comparison.json) · [Compiled helper results](../results/depth-repair-branches.json)

| Initial cache hits | First output tokens / delivered blocks | First answer tok/s | Complete live tokens | CLI s | Helper checks | Final reply |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 1,089 / 235 | 70.62 | 4,180 | 55.75 | 15/16 | Empty |
| 7,680 | 4,096 / 671 | 109.47 | 5,707 | 61.34 | 16/16 | Empty |

The warm first response exhausted its full 4,096-token allowance without delivering a patch call. Its 668 complete reasoning blocks emitted 4,091 tokens. A later call patched the files. The cold first response issued a tool call and contained 91 complete tool blocks accounting for 682 tokens. These cache conditions led to different work, different patches and different quality on the same initial input. Compare each adaptive trial to its matching cache condition. [Cold repair](../results/depth-repair-open-cold.json) · [Warm repair](../results/depth-repair-open-shared.json) · [Grader](../grade_depth_repairs.py)

## Adaptive repair outcomes

| Native depth | Cache hits | First tokens / blocks | First answer tok/s | All live tokens | CLI s | Byte checks | Seconds through a correct repair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Host-timed four/seven | 0 | 638 / 215 | 48.34 | 1,977 | 37.89 | 15/16 | — |
| Host-timed four/seven | 7,680 | 852 / 265 | 64.00 | 3,481 | 46.81 | 16/16 | 47.86 |
| Four/seven, ratio 1.19 | 0 | 638 / 218 | 47.93 | 3,415 | 56.24 | 10/16 | — |
| Four/seven, ratio 1.19 | 7,680 | 757 / 228 | 65.87 | 2,642 | 41.32 | 10/16 | — |
| Fixed seven, closing | 0 | 1,089 / 235 | 70.33 | 4,180 | 56.03 | 15/16 | — |
| Fixed seven, closing | 7,680 | 4,096 / 671 | 108.57 | 5,707 | 61.85 | 16/16 | 62.86 |

The opening and closing fixed controls reproduced all four live provider requests in each cache condition, including the output IDs and hit counts. Cold handler time across those requests was 55.31 and 55.59 s. Warm handler time was 60.91 and 61.42 s. Both closing patches matched the corresponding opening diff. [Closing cold run](../results/depth-repair-close-cold.json) · [Closing warm run](../results/depth-repair-close-shared.json) · [Matched request costs](../results/depth-repair-comparison.json)

Fixed seven and host timing each solved the warm repair. Host timing reached its verified fix in 47.86 s versus 62.37 s for opening fixed seven, even though the fixed decoder emitted tokens faster on the first response. Under cold-cache timing both passed the project tests and failed the independent comma substitution in `src/tool.c`. The timed cold answer additionally claimed that the original cursor advanced past the allocation. The helper allocates four bytes per input byte plus four and advances at most three positions per byte. Its defect was a zero-filled gap. The warm timed answer correctly identified the gap but proposed an unnecessary allocation change. [Complete timings and review](../results/depth-repair-comparison.json) · [Independent bytes](../results/depth-repair-branches.json) · [Explanation checks](../results/depth-controller-escape-explanations.json)

Both 1.19 repairs fixed only `src/tool.c`, failed the project regression and explicitly identified work remaining in `src/main.c`. Both repeated the unnecessary allocation advice. The cold host-timed and 1.19 first requests produced identical 638-token outputs in 15.84 and 16.01 handler seconds, using 215 and 218 blocks. Their later requests diverged. All eight planned continuations use the same initial 10,084 prompt tokens, with cache hits verified per condition. CLI and time through project grading start at the repair turn and include the recorded reads played back by Pocket Mai. The independent helper checks compiled afterward confirm which submitted edits qualify. [Cold host-timed trace](../results/depth-repair-timed-cold.json) · [Cold ratio trace](../results/depth-repair-ratio119-cold.json) · [Warm ratio trace](../results/depth-repair-ratio119-shared.json)
