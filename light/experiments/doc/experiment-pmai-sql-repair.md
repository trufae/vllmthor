# Diagnostic repair on SQL fixtures

Swift Pocket Mai reads two files and applies a real patch to `report.sql` in a fresh workspace. The four SQLite reports cover invoice totals across a one-to-many join, merging intervals, historical prices and downtime inside a reporting window. Each has two independent databases with explicit expected rows. The harness runs the edited query on both. It grades the on-disk result, the CLI exit status and whether the agent preserved the schema and workspace contents. [Harness](../patch_benchmark.py) · [Fixtures and expected rows](../fixtures/patch-repair.json)

A failing diagnostic triggers exactly one additional CLI attempt in each of two branches. Both resume the same saved conversation from the same failed file. The control learns that the test failed. The feedback branch also receives the diagnostic input, expected rows and actual rows or SQLite error. The held-out input and grade stay outside both conversations. A diagnostic pass ends the workflow even if the held-out grade fails. The harness supplies test feedback between CLI runs.

With checked Light running locally and `pmai` on the path, reproduce the two orders from the repository root.

```bash
python3 light/experiments/patch_benchmark.py /tmp/patch-repair.json
python3 light/experiments/patch_benchmark.py /tmp/patch-repair-reverse.json --tasks outage_minutes asof_price coverage_islands invoice_totals
```

Each CLI attempt gets up to five model turns, four tool calls, 1,536 output tokens per turn and 150 seconds. The two retry branches have equal budgets. Each workflow's time includes the common first attempt and any retry it actually uses, including unsuccessful attempts and diagnostic grading. The offline held-out grade and experiment bookkeeping are excluded. [Forward order](../results/patch-repair.json) · [Reverse order](../results/patch-repair-reverse.json)

| Workflow on synthetic SQL cases | Passed both tests, two runs of four tasks | Total workflow time | Solved tasks/hour |
| --- | ---: | ---: | ---: |
| Stop after first patch | 4/8 | 220.06 s | 65.4 |
| One retry told only that the test failed | 6/8 | 328.19 s | 65.8 |
| One retry with diagnostic input, expected rows and actual output | 6/8 | 295.86 s | 73.0 |

Both retries recovered the same two additional cases. The diagnostic-feedback branch used 32.33 fewer seconds in total. On both interval attempts the diagnostic-feedback patch passed its visible test and failed the held-out test. The grader treats intervals ending at 20 and starting at 21 as separate. The natural-language request said “touching integer intervals”, which leaves room for a different interpretation. These are four synthetic cases repeated in separate orders. The counts measure patch behavior on those cases.
