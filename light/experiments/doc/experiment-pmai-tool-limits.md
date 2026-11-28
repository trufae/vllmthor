# Giving Pocket Mai a sixth tool call for an acr edit

Four earlier attempts spent all five tool calls on reads or searches, then reported that they lacked a patch tool. The edit runner had enabled `files_patch`. A replay of the actual five reads on the pinned acr checkout reproduced their tool-result hashes. With five tool calls allowed, Pocket Mai sent zero tool schemas on request six. Raising the model-turn limit alone left the menu empty. Raising the tool-call limit to six retained all six schemas, including the patch tool. [Per-request menu](../results/pmai-edit-tool-budget.json) · [Original live failures](experiment-agent-budgets.md#tool-availability-after-five-reads)

The live comparison uses two actual acr bugs, clone depth and checkout reuse. Recreate each checkout at the same path. Keep low reasoning, 2,048 output tokens, fixed seven proposals, baseline permissions and the public diagnostic fixed. Run six model turns with five tools, six with six, seven with six and a closing six/five control. Count reviewed patches, time through the independent tests, failed-task time, output tokens, and inaccurate claims. Charge retries and grade checkout variants against twelve behaviors, including reuse after a changed pin and failure after a missing one.

```sh
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-six.json --edit patch --max-turns 6 --max-tool-calls 6 --workspace-root /tmp/pmai-acr-work
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-seven.json --edit patch --max-turns 7 --max-tool-calls 6 --workspace-root /tmp/pmai-acr-work
```

## Live results

**Giving the agent another tool call or another model turn yielded the same one verified fix in two tasks and took longer than either six-turn/five-tool control.** All four runs fixed clone depth on their first attempt with the same diff. Every checkout-reuse attempt stayed at the parent and passed 10/12 independent behaviors. Each missed the changed pin and the missing pin after a previously valid one. [All 61 model calls matched to Pocket Mai](../results/acr-tool-limit-comparison.json) · [Independent checkout tests](../results/acr-tool-limit-checkouts.json)

| Run, model turns / tool calls | Reviewed fixes | Seconds to graded clone fix | Tool calls executed on checkout, first / repair | Total CLI s | Output tokens | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [open, 6 / 5](../results/acr-tool-budget-open.json) | 1/2 | 8.99 | 5 / 5 | 82.17 | 4,651 | 56.60 |
| [six-calls, 6 / 6](../results/acr-tool-budget-six-calls.json) | 1/2 | 9.02 | 5 / 4 | 138.23 | 8,109 | 58.66 |
| [extra-turn, 7 / 6](../results/acr-tool-budget-extra-turn.json) | 1/2 | 9.17 | 5 / 5 | 158.32 | 9,378 | 59.24 |
| [close, 6 / 5](../results/acr-tool-budget-close.json) | 1/2 | 8.98 | 5 / 5 | 123.40 | 7,330 | 59.40 |

On the first checkout attempt, all four limits reproduced every input and output token. The agent made five calls and concluded with the same mistaken diagnosis. The recorded Make trace shows that Make skipped the recipe the agent blamed. None claimed to have applied a fix. Every repair opened by selecting the advertised but disabled discovery wrapper, made zero patches and produced a blank final answer. Neither candidate ever used a sixth tool call. [Execution trace](experiment-checkout-make-trace.md) · [Proxy mismatch](experiment-pmai-tool-proxy.md)

The first repair output difference across controls occurred on the second model call, with 6,400 cached input tokens in the opening versus 6,528 in the closing run. The controls themselves differed by 41.23 CLI seconds. Keep the original limits on these tasks. The follow-up made the allowance visible. Reserving a call shortened the clone fix, and all three arms again solved 1/2 bugs. [Prompt experiment](experiment-last-tool-call.md)
