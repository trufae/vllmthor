# Pocket Mai's client window on a resumed coding session

Both resumed coding histories triggered an automatic working-context summary at an 8,192-token client window. At 16,384 and 32,768 tokens the real Pocket Mai client sent the full history without a summary. The model's context capacity on Thor was 262,144 throughout the native context trial. The tested Pocket Mai commands are `/set ctx.window 16384` and `/set ctx.strategy adaptive`. The agent configuration names the window `options.contextWindowTokens`. [Pinned sdb and acr cases](experiment-pmai-session-context.md#repository-tasks)

## What reaches the provider

In each capture, Pocket Mai 1.16.4 reopens the same saved chat after the checkout changes. The provider prescribes reads of the updated files. When asked to summarize, it returns a brief that omits the original sign-off value. This lets us check what evidence the client forwards. Acting-model answers and speed require live model runs.

| Client window | sdb summary calls / all calls | acr summary calls / all calls | Required sign-off in final request | Earlier and current file versions both present |
| ---: | ---: | ---: | --- | --- |
| 8,192 | 3 / 6 | 3 / 5 | Neither repository | Neither repository |
| 16,384 | 0 / 3 | 0 / 2 | Both repositories | Both repositories |
| 32,768 | 0 / 3 | 0 / 2 | Both repositories | Both repositories |

The updated file marker reached the final request in all six captures. Within each repository the entire final message array had the same digest at 16,384 and 32,768. This identifies 16,384 as the smallest tested window that avoided summarization on these two transcripts. Longer histories may still need reduction. [sdb 8K](../results/session-window-sdb-8192-capture.json) · [16K](../results/session-window-sdb-16384-capture.json) · [32K](../results/session-window-sdb-32768-capture.json) · [acr 8K](../results/session-window-acr-8192-capture.json) · [16K](../results/session-window-acr-16384-capture.json) · [32K](../results/session-window-acr-32768-capture.json)

## Live test on stock fixed seven

**All eight real Pocket Mai sessions passed. Setting the declared client window to 16,384 reduced combined time to the two correct answers to 10.34 s from 125.51 and 134.33 s at 8,192.** The serving model kept its 262,144-token capacity throughout. The earlier transcript, paths, actual repositories, stock adaptive strategy, 768-token output allowance and independent four-field grades were fixed. Order at the two wider windows was reversed across repositories. Every run preserved the required sign-off and reported the current values with zero wrong, omitted, extra or stale fields. [Eight live ledgers and grades](../results/session-window-native-comparison.json)

| Repository and window, in execution order | Summary calls | Summary tokens | All output tokens | Seconds to strict pass | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: |
| sdb, 8K opening | 4 | 3,072 | 3,321 | 58.89 | 56.40 |
| sdb, 16K | 0 | 0 | 249 | 4.49 | 55.47 |
| sdb, 32K | 0 | 0 | 249 | 3.39 | 73.42 |
| sdb, 8K closing | 7 | 4,374 | 4,623 | 78.18 | 59.14 |
| acr, 8K opening | 5 | 3,804 | 4,311 | 66.62 | 64.71 |
| acr, 32K | 0 | 0 | 415 | 5.81 | 71.47 |
| acr, 16K | 0 | 0 | 415 | 5.85 | 70.90 |
| acr, 8K closing | 5 | 3,370 | 3,785 | 56.16 | 67.40 |

All four 8K runs attempted to compact and eventually fell back to the original history. All four wider runs skipped compaction. Within each repository the two wider runs had identical acting-model input and output IDs. The 32K sdb run had more prefix-cache hits on later calls. Results support using at least 16K for these histories on a provider with capacity for the rendered requests. The two transcripts do not select a universal setting for longer sessions.

### Client estimate versus actual model input

Across the two wider windows there were five distinct rendered requests. On sdb the client estimated 11,022, 12,801 and 13,094 tokens. Light actually received 12,752, 14,849 and 15,078. On acr the estimates were 10,689 and 11,735 versus actual counts of 11,805 and 13,068. Counting the 768-token answer reserve, the largest prompt needed 15,846 on sdb and 13,836 on acr. Both fit the 16K window. The largest underestimate was 2,048 tokens. A hard fit decision near a provider limit merits checking the provider count. Reusing the preceding call's observed token-count error would have left residual errors of +318, −64 and +217 on the three distinct later requests. This arithmetic used the recorded history and ledgers. Its effect on a live compaction decision remains unmeasured. [Per-turn estimates and actual counts](../results/session-window-token-estimates.json) · [Replay](../check_session_token_estimates.py)

```sh
python3 light/experiments/pmai_session_context_benchmark.py /tmp/sdb-window-capture.json --case sdb --strategy adaptive --window 16384 --capture-only --workspace-root /tmp/window-capture
python3 light/experiments/pmai_session_context_benchmark.py /tmp/sdb-window-live.json --case sdb --strategy adaptive --window 16384 --workspace-root /tmp/window-live
```
