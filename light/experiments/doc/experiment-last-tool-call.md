# Telling Pocket Mai how many tool calls it has left to make an edit

Across the same 27 engine configurations used for the tool-dispatch audit, 177 real sdb and acr attempts had both an explicit tool-call allowance and complete tool results. **88 spent the entire allowance on file reads or searches and ended with an unchanged tree.** All 88 final calls returned successfully. Just three repeated the exact arguments and result of an earlier call. Of those 88 attempts, 78 got a repair turn and 12 eventually yielded a reviewed fix. Six other attempts used every earlier slot on a read and selected a patch on the last call. Five changed the tree and two passed review on that attempt. The remaining 51 historical attempts lacked an explicit saved cap and five had incomplete tool results. These are repeated attempts on the same bugs. [Per-attempt results](../results/pmai-last-tool-call.json) · [Cohort audit](../check_last_tool_call.py)

| Edit task | Entire allowance spent on reads | Patch selected on last call after reads |
| --- | ---: | ---: |
| sdb recursive filenames | 25 | 2 |
| sdb terminal flags | 26 | 0 |
| sdb generated escaping | 28 | 1 |
| acr checkout reuse | 9 | 3 |

The four live acr configurations in the [tool-limit trial](experiment-pmai-tool-limits.md) each fixed 1/2 bugs. Neither wider configuration used its sixth tool call. Compare two additions to the user’s edit prompt. The first states the actual tool-call allowance for this attempt. The second gives the same allowance and asks the agent to reserve one call for an edit when the evidence supports it. Both leave the agent free to read again or finish without an edit. The amount is six in the sdb harness and five in the acr comparison, including retries under a new agent run. [sdb runner](../pmai_repo_benchmark.py) · [acr runner](../pmai_edit_benchmark.py)

In three prescribed-tool replays, the real CLI forwarded the original prompt with the selected instruction on all six provider requests. All five returned read hashes matched the original acr attempt in every replay. All three menus contained the same six schemas before exhaustion and zero schemas afterward. This checks that the wording reaches the model without altering the tool policy. [Provider captures](../results/pmai-last-tool-guidance.json)

The live tuning trial used the sdb escaping bug, first without guidance, then with a stated allowance, a reserved-call instruction, and a closing unmodified control. Rank the two candidates by independently reviewed fixes, then first-pass fixes, then elapsed time including grading. The selected prompt was frozen before testing the two acr bugs. The 12 historical repairs that succeeded make it important to grade eventual success as well as first-pass rate.

```sh
python3 light/experiments/check_last_tool_call.py /tmp/last-call.json
python3 light/experiments/check_pmai_tool_budget.py /tmp/last-call-prompts.json --test-reminders
python3 light/experiments/pmai_repo_benchmark.py /tmp/sdb-reserve.json --repo ~/prg/sdb --tasks generated_escapes --diagnose-first --patch-review reserve-call --workspace-root /tmp/last-call-work
```

## Live tuning on sdb escaping

All four agents patched on their first attempt. All four passed the public diagnostic, so Pocket Mai received no repair request. **Zero of the four fixes passed the independent review.** The two reminders spent the last available call on a successful patch. Their diffs and test outcomes differed. The reserve wording and closing control fixed the public and project regressions, but both failed comma replacement in the generator. The pinned byte check returned `az` for `a,z` where the upstream routine returned `a_z`. [Graded runs and tool positions](../results/last-call-sdb-comparison.json) · [Sixteen helper checks per submitted edit](../results/last-call-escapes.json)

| Prompt, in order | First patch slot / allowance | Helper checks | CLI s | Seconds through grade | Output tokens | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain, opening | 6/6 | 10/16 | 60.53 | 62.82 | 4,557 | 75.28 |
| State allowance | 6/6 | 10/16 | 47.74 | 50.01 | 3,235 | 67.76 |
| Reserve a call | 6/6 | 15/16 | 27.48 | 29.92 | 1,528 | 55.60 |
| Plain, closing | 5/6 | 15/16 | 29.89 | 32.34 | 1,689 | 56.50 |

Opening and allowance-only agents changed one of the two files. The allowance-only agent announced that it would edit the second file. Its tool budget was exhausted. Reserve and closing both reported the routines fixed. The independent failure invalidates those completion claims. The closing explanation additionally said every ordinary character was overwritten. The parent passed the ordinary-string check. By the predeclared ranking both candidates had zero reviewed fixes and the reserve wording advanced on time. [Frozen choice](../results/last-call-selection.json) · [Completion review](../results/edit-completion-reviews.json)

## Transfer to two acr bugs

All three arms solved clone depth on the first attempt and all six checkout-reuse attempts left the tree unchanged. Reuse passed ten out of twelve independent behaviors, missing the changed pin and the missing pin after a previously valid one. Each first reuse attempt spent five calls without a patch. All three final repair texts consisted only of the client's output-limit message. None claimed checkout reuse was fixed. [Joined model and tool records](../results/last-call-acr-comparison.json) · [Twelve checkout behaviors](../results/last-call-checkouts.json)

| Prompt | Reviewed fixes | Seconds to verified clone-depth fix | Clone tool calls | Total CLI s | Output tokens | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain, opening | 1/2 | 14.19 | 3 | 175.50 | 10,130 | 57.72 |
| Reserve a call | 1/2 | 8.82 | 2 | 161.85 | 9,305 | 57.49 |
| Plain, closing | 1/2 | 11.93 | 3 | 171.54 | 10,012 | 58.37 |

The reserve agent patched clone depth on call two and finished. The controls each made one additional read. This saved 3.11–5.36 seconds to a verified fix on that case. It changed neither the rate of reviewed fixes nor the number of incorrect checkout-reuse claims. Total CLI and time through a correct grade include different amounts of work, and these warm runs used one server. Keep the reminder optional. The experiment supports reporting an edit's actual checks before calling it complete. Giving the loop more slots and disclosing the slots have now both been tested on these bugs.
