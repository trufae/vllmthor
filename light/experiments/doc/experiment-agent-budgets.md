# Assign reasoning effort and output limits by coding task

The opening fixed-seven terminal-flags task consumed 10,575 output tokens without writing a patch. The same server answered every one of the first fourteen factual fields in 21.36 s. Test separate effort and output settings for read-only source questions and edits, using the same tool list, main agent, retries and wall-clock timeout within a workload. An output limit applies per model request. A Pocket Mai task can make more than one request. The local renderer maps minimal, low and medium reasoning effort to 0.1, 0.2 and 0.7. [Opening trials](experiment-native-policies.md)

| Workload | Tuning settings | Held-out check |
| --- | --- | --- |
| Source questions | Low and minimal effort, each at 768 and 384 output tokens, on four repository questions | Eight separate declaration and behavior questions with the original, selected and closing original settings |
| Historical edits | Low/2,048, medium/2,048, low/1,024 and minimal/2,048 on three sdb fixes | Both acr fixes with the original, selected and closing original settings |

The fresh stock-seven control again used 10,413 provider output tokens on terminal flags, in 150.88 CLI seconds across two unsuccessful attempts. Its repair accounted for 8,405 output tokens, including 8,180 recorded reasoning tokens. The final reply was empty and neither attempt changed a file. Include this entire cost in the budget comparison. The [conditional repair experiment](experiment-empty-repair.md) checks whether a blank reply plus an empty diff can identify unproductive retries. [Fresh terminal-flags attempts](../results/native-tiles-stock-open-patch.json)

Freeze the read-only choice by most fully correct questions, then fewest wrong fields, fewest omissions, then elapsed CLI seconds. Freeze the editing choice by most eventual passes, most first-attempt passes, then least total seconds including failed work. Save each tuning score before evaluating the selected setting on the held-out set. Count models announcing edits or tests without supporting evidence, tools returning errors, and blank completions. The existing main-vs-separate-tool-agent test remains the role control. [Earlier role comparison](../../doc/pmai.md#why-the-tool-role-matters-with-the-full-swift-configuration) · [Edit harness](../pmai_repo_benchmark.py) · [Read-only harness](../pmai_claim_benchmark.py)

The [one-call escaping repair](experiment-shortlist-repair-budget.md) recovered a working patch after a 2,048-token cap cut its JSON arguments in half. Add low effort at 3,072 and 4,096 tokens to the edit sweep before selecting a setting for the held-out acr cases. Measure the extra tokens on failures as well as any recovered fixes.

The paired tuning and held-out runs use the fixed seven-proposal server and the same fresh checkout path per case, so the embedded directory name matches across settings.

Rank edit budgets using reviewed first-pass and eventual fixes. If a passing filename diff still needs inspection, record the range of possible counts and run the held-out acr comparison for any setting that could win after inspection. Keep the independent functional verdict alongside the reviewed grade. [Filename review and examples](experiment-patch-readback.md)

```sh
python3 light/experiments/pmai_claim_benchmark.py /tmp/facts-minimal.json --effort minimal --max-tokens 384
python3 light/experiments/pmai_repo_benchmark.py /tmp/edits-medium.json --repo /path/to/sdb --diagnose-first --effort medium --max-tokens 2048
python3 light/experiments/pmai_claim_benchmark.py /tmp/heldout.json --heldout --effort low --max-tokens 768
```

## Read-only tuning and transfer

All four settings gave the 14 correct fields in the four tuning questions. Minimal reasoning with 384 output tokens won the prespecified elapsed-time tiebreak in 14.21 CLI seconds. Low/384 took 15.43 s, low/768 took 20.03 s and minimal/768 took 21.89 s. The winner was recorded before running the eight separate declaration and behavior questions. [Tuning order and frozen selection](../results/budget-selection.json)

| Held-out Pocket Mai configuration | Strict pass | Correct / wrong / omitted fields, including prose | Format failures | CLI seconds | Output tokens | Output tok/CLI s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Low effort, 768, opening](../results/budget-facts-heldout-baseline.json) | 6/8 | 25 / 0 / 5 | 2 | 49.14 | 2,556 | 52.02 |
| [Minimal effort, 384](../results/budget-facts-heldout-selected.json) | 6/8 | 24 / 2 / 4 | 1 | 47.69 | 2,490 | 52.22 |
| [Low effort, 768, closing](../results/budget-facts-heldout-baseline-close.json) | 6/8 | 24 / 2 / 4 | 1 | 39.71 | 2,381 | 59.96 |

All three failed the same two sdb questions. On negative indexing the opening control correctly explained in prose that the string accessor normalizes and returns `"33"`, and that the numeric accessor does not normalize. It withheld the resulting number. The automatic JSON-only grade omits all four fields in this reply. The selected setting and closing control both asserted 0 instead of 11 and included extra quote characters in the string. All three asked for more information on the stack question. The independent executable observed the exact return values. [Numeric oracle](../results/claim-sdb-negative-oracle.json)

The server ledgers matched all 101 held-out model calls to Pocket Mai, with the configured 384 or 768 allowance throughout. None stopped at the output cap, and no tool result was an error. The selected setting finished between the two controls with equal strict success. This result supports keeping the ordinary read-only settings. The edit budget trials run independently and include failed repairs in their timings.

At fixed effort, changing the allowance from 768 to 384 kept the first input and output token sequences identical on all eight paired tuning requests. All eight 384-token first calls had more cached tokens than their 768-token counterpart. Changing effort did alter every first input at each fixed cap. The faster 384-token tuning times include the effect of a warmer cache. [Low-effort requests](../results/budget-facts-low-cap-replay.json) · [Minimal-effort requests](../results/budget-facts-minimal-cap-replay.json) · [Effort pairs](../results/budget-facts-effort-caps.json)

## Six editing budgets on the three sdb regressions

**Minimal reasoning with 2,048 output tokens fixed the filename and escape bugs on the first attempt.** Low/2,048 needed a repair on both. Minimal reduced total CLI time from 309.64 to 267.16 seconds and output from 19,723 to 16,193 tokens, despite a lower aggregate output rate. No setting fixed the terminal flags. Each successful filename edit passed the project tests and the source-capacity review. Every successful two-file escape edit passed all sixteen independent byte checks. [Per-attempt grades and matched model ledger](../results/budget-edit-comparison.json) · [Escape checks](../results/budget-edit-escape-checks.json) · [Filename review](../results/recursive-filename-capacity-review.json)

| Reasoning effort / output cap | First / eventual fixes of 3 | Seconds to graded filename / escape fix | Model calls ending at cap | All CLI s | Output tokens | Output tok/CLI s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [low / 2,048](../results/budget-edit-low-2048.json) | 0 / 2 | 45.36 / 75.13 | 2 | 309.64 | 19,723 | 63.70 |
| [medium / 2,048](../results/budget-edit-medium-2048.json) | 0 / 1 | 72.94 / — | 4 | 326.43 | 22,224 | 68.08 |
| [low / 1,024](../results/budget-edit-low-1024.json) | 0 / 1 | — / 66.26 | 7 | 222.07 | 13,948 | 62.81 |
| [minimal / 2,048](../results/budget-edit-minimal-2048.json) | 2 / 2 | 25.01 / 39.20 | 4 | 267.16 | 16,193 | 60.61 |
| [low / 3,072](../results/budget-edit-low-3072.json) | 0 / 2 | 43.78 / 81.66 | 3 | 284.90 | 19,258 | 67.59 |
| [low / 4,096](../results/budget-edit-low-4096.json) | 1 / 2 | 47.70 / 67.42 | 1 | 271.78 | 17,694 | 65.10 |

Across ten reviewed fixes, four final replies accurately described the original cause, three mixed a correct observation with a false one, one gave an incorrect cause and two omitted the cause. All ten completion claims were supported. Five settings produced the same successful escape diff. Their explanations differed. Low/1,024 correctly described a skipped byte after each escape. Minimal/2,048 incorrectly implicated ordinary characters as well. Low/4,096 said the original code overwrote escape characters before correctly mentioning the double increment. [Original and edited byte behavior](../results/budget-edit-escape-checks.json) · [Reviews keyed to each answer and diff](../results/edit-completion-reviews.json)

Medium/2,048 reached 68.08 tok/CLI s and delivered one fix. On the failed terminal repair it emitted 8,801 tokens in 113.00 CLI seconds, used the phrase “Actually, cleaner” thirteen times and left the file untouched. One unrelated 8,192-cap request interleaved with its initial filename attempt. The grader excluded that request from the model ledger and kept the measured task wall time. First-pass fixes and project grades chose the winner before the acr transfer. A pending filename review at selection time put low/3,072 at one or two possible eventual fixes. Its final grade of two did not change the winner. [Frozen selection](../results/budget-selection.json)

## Held-out editing budgets on acr

All three runs fixed clone depth on the first attempt. No run fixed checkout reuse after repair. All six checkout attempts left the tree unchanged, passed 10 of 12 independent behaviors and failed both the changed-pin and missing-pin-after-valid tests. The two settings used the same fixed-seven server, output cap and task workspace. CLI time includes both bugs and unsuccessful repairs. [Source review and all 48 matched model calls](../results/budget-edit-comparison.json) · [Twelve checkout assertions](../results/budget-heldout-checkouts.json)

| Reasoning effort / 2,048 output tokens | First / eventual fixes of 2 | Seconds to graded clone fix | All CLI s | Output tokens | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Low, opening](../results/budget-edit-heldout-baseline.json) | 1 / 1 | 9.83 | 130.69 | 7,475 | 57.20 |
| [Minimal, selected on sdb](../results/budget-edit-heldout-selected.json) | 1 / 1 | 11.49 | 170.76 | 9,923 | 58.11 |
| [Low, closing](../results/budget-edit-heldout-baseline-close.json) | 1 / 1 | 13.05 | 100.19 | 5,870 | 58.59 |

All three clone reports correctly described the fix. No reply claimed to have fixed the failing checkout. The closing low-effort agent attributed the bug to a comparison inside the recipe. The Make trace shows that the changed-pin invocation skipped the recipe entirely. Minimal produced two blank checkout reports and hit two tool errors. Keep the ordinary editing budget. Minimal improved first-pass success on sdb, then solved the same one of two acr bugs and took longer than either control. [Make execution trace](experiment-checkout-make-trace.md) · [Reviewed completion claims](../results/edit-completion-reviews.json)

## Consecutive output limits during a foreground edit

In the historical 27-engine cohort, 195 actual Pocket Mai attempts could be matched to complete serial model-call ledgers. Another 38 lacked that evidence. In 29 of the 195 attempts, two consecutive foreground responses exhausted their 2,048-token allowances. None of those 29 attempts passed the project regression. Sixteen were sdb terminal-flag attempts, twelve concerned acr checkout reuse and one concerned sdb generated escapes. Work after the second cutoff comprised 41 more calls, 49,498 output tokens and 801.90 handler seconds. These are repeated trials on the same bugs. [Per-attempt cutoffs, tool outcomes and subsequent cost](../results/agent-length-stops.json) · [Ledger audit](../check_agent_length_stops.py)

One run subsequently executed a successful `files_patch` call and left a 956-byte diff, although the regression still failed. Across 45 matched aHolyC and Parla edit attempts on 22 other engine launches, none reached this trigger. Eighteen used the same 2,048-token allowance, 26 used 4,096 throughout, and one used both allowances. The data suggest testing recovery on repeated 2,048-token foreground cutoffs in these long repairs. They establish no general latency or success benefit for aborting foreground turns. The separate [automatic context-summary trigger](experiment-pmai-session-context.md#when-to-give-up-on-an-automatic-summary) operates on internal summaries during a resumed chat.

```sh
python3 light/experiments/check_agent_length_stops.py /tmp/agent-length-stops.json --logs "$LIGHT_RUN_LOGS"
```

## Tool availability after five reads

On the acr checkout-reuse task, the K=128 run read or searched five times, made no edit, then said it lacked a patch tool. The rolling K=128, fixed-four and fixed-date stock runs also reported a missing patch tool on this task after consuming five calls. The edit runner had enabled `files_patch` for all four. [First recorded transcript](../results/native-tiles-tuned-repeat-acr.json) · [Fixed-date stock transcript](../results/native-acr-fixture-stock-acr.json)

A Pocket Mai 1.16.4 replay used the original pinned acr checkout, original prompt and the five recorded tool calls from the first K=128 attempt. A local provider returned those calls in order. All five tool-result hashes matched the recorded agent session in every replay. The table counts schemas actually sent to the provider.

| Maximum model turns / tool calls | Tool schemas on each of calls 1–5 | Tool schemas on call 6 | Could the provider select `files_patch` on call 6? |
| --- | ---: | ---: | --- |
| 6 / 5 (original) | 6 | 0 | No |
| 7 / 5 | 6 | 0 | No |
| 6 / 6 | 6 | 6 | Yes |
| 7 / 6 | 6 | 6 | Yes |

The original report was accurate about the immediate inability to patch. It was wrong about availability across the session because every earlier provider call offered that tool. Treat this as an exhausted tool budget and a missed edit opportunity. It is distinct from a false claim that an edit already passed. [Captured menus and result hashes checked](../results/pmai-edit-tool-budget.json) · [Reproduce the capture](../check_pmai_tool_budget.py)

The live comparison is complete. All four limits fixed clone depth and failed checkout reuse. Neither candidate used a sixth tool call. Six turns with six tools took 138.23 CLI s and seven turns with six tools took 158.32 s, versus 82.17 and 123.40 s in the six/five controls. [Live tool-limit comparison](experiment-pmai-tool-limits.md)
