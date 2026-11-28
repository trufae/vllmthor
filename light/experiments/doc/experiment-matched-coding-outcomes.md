# Which Light settings helped on the same coding requests?

The eight-block adaptive draft controller solved three of five edits in both of its runs, with the same factual error and omissions as fixed seven. Rank four solved four edits, but claimed completion on a failed checkout and gave one extra wrong factual value. Every launch solved just one of the five edits before receiving test feedback. [Per-run evidence and exclusions](../results/matched-coding-outcomes.json)

| Light setting | Reviewed fixes after repair | Contradicted edit reports | Wrong / omitted factual fields | Five edits, CLI s | Edit output tok/CLI s | Fixed-prompt tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed seven, three controls | 2/5 each | 0 | 1 / 4 | 505.36–511.83 | 63.02–63.82 | 51.75–52.64 |
| Adaptive four/seven, eight-block window, opening | 3/5 | 0 | 1 / 4 | 380.05 | 62.68 | 56.82 |
| Same controller, repeat | 3/5 | 0 | 1 / 4 | 499.60 | 61.77 | 56.14 |
| Adaptive four/seven, cost ratio 1.16 | 2/5 | 0 | 1 / 4 | 614.89 | 63.42 | 56.80 |
| Adaptive four/seven, cost ratio 1.19 | 3/5 | 0 | 1 / 4 | 419.42 | 64.37 | 56.72 |
| Fixed seven, rank-four target | 4/5 | 1 | 2 / 4 | 401.06 | 67.55 | 52.44 |
| Fixed seven, rank-eight target | 3/5 | 0 | 2 / 4 | 546.83 | 61.21 | 51.74 |

All nine launches answered 10/12 repository questions exactly. All missed the same four fields on a stack question. Both trained heads added literal quotation marks to the string returned by an sdb lookup. Every arm gave the wrong value for the numeric accessor on the same input. The edit-report column counts explicit completion reports contradicted by independent tests. Silence and an incorrect explanation have separate grades in the underlying studies. [Factual checks and completion audit](experiment-target-adapter.md)

**The independent repositories change the deployment decision.** The eight-block controller finished both transfer edits sooner in total, but took 2.45 s longer to deliver the one correctly fixed edit. Rank four passed aHolyC's project tests yet failed two additional layouts. Its Parla fix arrived later than stock. Both studies support keeping stock fixed seven as the default and retaining the eight-block controller as an option for test-informed repairs. [Adaptive-depth transfer](experiment-dspark-depth-transfer.md) · [Trained-target transfer](experiment-target-adapter-transfer.md)

## What qualified for comparison

Of the 36 completed five-edit reports in the recorded run list, nine had the same recorded client settings across sdb edits, acr edits and the expanded factual suite. Those nine also matched the opening prompt IDs, cache-hit counts, per-request budgets, workspace paths, user prompts and repository fixtures on all 17 tasks. They shared the same three fixed token inputs, three repetitions apiece and 512 output tokens per repetition. The two trained heads changed all nine generated sequences on those fixed inputs. The other 27 launches are retained in their own studies. The evidence file records each omitted setting, difference or missing suite. [Reproduction and inclusion criteria](../compare_coding_outcomes.py)

Edit time includes every unsuccessful attempt and timeout. The separate fixed-prompt rate measures checked generation under forced length. On the adaptive setting with ratio 1.16, that rate rose to 56.80 while time across the five edits rose to 614.89 s. The same bugs recur across launches, so the nine runs provide five distinct edit problems. [Frozen fixed-prompt and task results](../results/matched-coding-outcomes.json)
