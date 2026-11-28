# Raising the cap on one real repair request

At 4,096 ranked rows and 7,680 cache hits, Pocket Mai's fourth sdb repair call used its entire 2,048-token allowance. It correctly described the skipped byte, produced no tool call and left both exporters untouched. At 1,024 rows, the same request also hit the cap, then the client continued and produced a passing patch. This experiment asks whether the 4,096-row run needed more output tokens on that individual request. [Matched inputs and independent grades](experiment-shortlist-repair-replay.md)

Replaying the exact saved output IDs through Light's streaming parser distinguished the two capped replies. At 1,024 rows, 2,046 of 2,048 tokens were classified as reasoning and the user-visible reply was empty. Pocket Mai made another request. At 4,096 rows, the parser counted 1,924 reasoning tokens and returned a visible, correct diagnosis ending with an instruction to fix both files. The client stopped. Neither capped reply contained a completed tool call. [Parsed messages and reasoning-token counts](../results/shortlist-repair-first-replies.json)

An isolated Pocket Mai 1.16.4 control reproduced that client decision. Both runs rebuilt the recorded reads and delivered the observed text with a `length` finish and no tool call. After the empty text, the CLI sent another request with feedback to keep reasoning brief and call the next tool. With the visible diagnosis, it ended the turn immediately. This explains why the 1,024-row run got another opportunity to patch. The actual model still had to produce a working edit on its later requests. [Captured follow-up messages](../results/shortlist-repair-client-stop.json)

On the same 4,096-row server, replay the frozen history and compare a **2,048 → 4,096 → 2,048** cap on that call. The first 2,048 run comes from the reversed-order cache repeat. Each trial starts from the pinned original checkout and resets the prefix cache. Require the same 10,084 input IDs and exactly 7,680 hits on the measured request. Later calls retain their 2,048-token allowance. A CPU proxy check confirmed that two consecutive requests reached its upstream provider with limits of 4,096 and 2,048. The benchmark also verifies the limits in the live server request ledger.

Compare the output IDs through token 2,048 to see whether the larger limit preserved the earlier reasoning. Record the first actual tool, whether both exporters change on disk, the upstream and public regressions, unsupported claims, provider output tokens and time through a correct repair. Charge extra tokens and failed attempts to the candidate. [Replay driver](../pmai_shortlist_repair_benchmark.py)

## Measured result

**The larger cap recovered the fix.** All three live requests had identical rendered input, 7,680 cache hits and identical first 2,048 output tokens. The model opened a `files_patch` envelope at token 2,008. Both controls reached their cap inside the JSON and no patch was delivered. With 4,096 available, the envelope closed at token **2,785**, requiring 737 more tokens. The reasoning-token count stayed at 1,924. The extra generation completed the tool arguments. Pocket Mai applied that patch, generated a second patch and returned an accurate completion report. The submitted helper bodies matched the upstream fix and passed all 16 branch checks as well as the public and project regressions. [Raw comparison](../results/shortlist-repair-budget-comparison.json) · [Passing diff, tests and traced IDs](../results/repair-history-4096-budget4096-shared.json) · [Helper checks](../results/sdb-escape-branch-checks.json)

| Cap on the fourth repair call | First live response | Live output tokens / handler s | Repair CLI s | Seconds through grading | Independently solved |
| --- | --- | ---: | ---: | ---: | --- |
| Opening 2,048 | Correct visible diagnosis, incomplete patch | 2,048 / 31.77 | 32.09 | 32.89 | No |
| 4,096 | Complete patch tool call at token 2,785 | 3,214 / 41.98 | 42.43 | 43.48 | Yes |
| Closing 2,048 | Exact opening response, incomplete patch | 2,048 / 31.52 | 31.83 | 32.62 | No |

This was one tuning case with a replayed prefix. The larger limit added 10.34–10.61 CLI seconds and 1,166 live output tokens to obtain a passing edit. Its higher aggregate rate of 76.57 vs 64.46–64.98 tokens per handler second includes different work. For transfer, the existing [agent-budget experiment](experiment-agent-budgets.md) now includes 3,072 and 4,096 tokens for real edits with low effort. The proposed [conditional tool-call budget](experiment-tool-call-budget.md) would give a serial tool call already open at the ordinary budget room to close within an explicit hard maximum. The trace establishes when that rule would trigger on this case. General benefit and latency on unrelated edits still need measurement. [Opening control](../results/repair-history-4096-repeat-shared.json) · [Closing control](../results/repair-history-4096-budget2048-close-shared.json)

```sh
python3 light/experiments/pmai_shortlist_repair_benchmark.py /tmp/repair-budget4096.json \
  --workspace-root /path/to/original/matched-native-kernel-workspaces \
  --replay-prefix --first-live-max-tokens 4096 --compare-to /tmp/repair-budget2048.json
python3 light/experiments/repair_history.py /tmp/client-stop.json --workspace-root /tmp/sdb-client-stop
```
