# Show GNU Make's actual decision on an acr repair

**Showing Make's decision shortened a failed Pocket Mai task from 179.68 and 179.15 seconds to 73.74 seconds. All three runs left the file untouched.** The traced agent spent half its ten tool calls repeating searches with identical results. Keep the trace as a diagnostic. This test found no improvement in repair success. [Paired measurements](../results/acr-checkout-make-trace-grade.json)

From 30 earlier Pocket Mai attempts on the same dated checkout-reuse fixture, 22 left the script untouched and eight produced four distinct modified scripts. Adding a marker to the changed-pin directory recipe showed that Make skipped it on the parent and on every modified script. Each submitted edit failed the original public and private tests. Upstream entered the recipe and passed both. The four script variants include repairs generated with stock, K=128, ranked shortlists and full-vocabulary configurations. [Exact variants, originating runs, and test output](../results/acr-checkout-target-dispatch.json)

| Generated script | Changed-pin recipe entered as submitted | Public / private verdict as submitted | After adding the directory to `.PHONY` |
| --- | --- | --- | --- |
| Pinned parent, also the outcome of 22 attempts | No | Fail / fail | Entered. Public passed, private failed. |
| Four distinct agent patches from eight attempts | No in all four | Fail / fail in all four | Entered in all four. Public passed, private failed. |
| Pinned upstream fix | Yes | Pass / pass | Entered. Both passed. |

The intervention appended `.PHONY: project` to the generated Makefile. It did not change the agent's submitted script or its score. With the recipe enabled, the parent and all four agent variants still tried to clone from the unavailable remote during the project suite. The public pass therefore identifies one necessary behavior on these outputs. Local reuse of an existing pin is a separate requirement.

## Real-client comparison

Without tracing, the public diagnostic reported the expected and actual Git commits. Enabling GNU Make's `--trace` on the second invocation adds one line to the failing parent diagnostic, `make: 'project' is up to date.` The controls independently verified that the parent still fails both tests and the upstream fix passes both. Pocket Mai receives the public command output only. The private tests, counterfactual edits and upstream source stay outside its workspace. [Captured controls](../results/acr-checkout-make-trace-controls.json)

Pocket Mai 1.16.4 ran quiet, traced, then quiet again on one 4,096-row, seven-proposal Light server. Each first request reset the prefix cache, primed an unrelated 512-token prefix and recorded zero actual cache hits. All three used the same workspace, renderer, 2,048-token cap and tool permissions. The only change to the opening prompt was the one extra line of Make output. Both quiet controls reproduced all twelve rendered inputs, output sequences, cache counts, tool results and final replies. Each arm made six model calls on the initial attempt and another six on repair. [Actual requests, tool calls and grades](../results/acr-checkout-make-trace.json)

| Public diagnostic | Passing fixes | Tool calls / errors | Repeated successful reads | Output tokens | CLI s | Through grading, s | Output tokens / CLI s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quiet, opening | 0/1 | 8 / 1 | 0 | 11,474 | 179.68 | 181.44 | 63.86 |
| With Make trace | 0/1 | 10 / 0 | 5 | 4,268 | 73.74 | 75.31 | 57.88 |
| Quiet, closing | 0/1 | 8 / 1 | 0 | 11,474 | 179.15 | 180.82 | 64.05 |

The traced agent searched for `acr-wrap` four times and `Changed pin` three times with the same arguments and the same returned content for each search. It promised an edit on its first attempt and returned an empty answer on repair. Both quiet controls incorrectly described the patch tool as unavailable throughout the session. By the final call of the initial attempt, each had used its entire five-tool allowance on reads, and that last provider request had no tool schema. Both later called `list-tools` during repair. Pocket Mai offered that tool as `list_tools` and the disabled client dispatcher rejected it. A [matched CLI replay](experiment-pmai-tool-proxy.md) reproduced the exact error. No arm claimed it had finished the fix. The shorter traced time reflects 7,206 fewer generated tokens on a failure. [Completion reviews](../results/edit-completion-reviews.json) · [Tool availability under this budget](experiment-agent-budgets.md#tool-availability-after-five-reads)

```sh
python3 light/experiments/check_checkout_target.py /tmp/dispatch.json light/experiments/results/native-*-acr.json
python3 light/experiments/pmai_edit_benchmark.py /tmp/trace-controls.json --controls-only --make-trace --tasks reuse_pin
python3 light/experiments/pmai_cache_benchmark.py /tmp/make-trace.json --compare-make-trace --workspace-root /tmp/matched-make-trials
python3 light/experiments/check_checkout_claims.py /tmp/claim-checks.json /tmp/make-trace.json light/experiments/results/native-tool-budget-hard-acr.json
```

The next completed draft-temperature trial produced a fifth distinct submitted checkout patch. It independently repeated the same outcome. Its generated rule never ran on the changed pin, enabling the rule passed the public test, and the offline project regression still failed. The 0.08 agent's repair ended with an empty answer. [Separate 0.08 intervention](../results/draft-noise-008-checkout-dispatch.json) · [Exact patch and test results](../results/native-noise008-acr.json)

A different 4,096-token repair failed at the initial shallow tag checkout. Restoring the two parent Git commands let the test reach the changed pin, where Make skipped the recipe again. Forcing the recipe as well passed the public changed-pin test and still failed offline reuse. This patch belongs to the separate fixed-budget comparison. [Original diff and intervention results](../results/tool-budget-hard-checkout-fetch.json)

## Which checkout claims held up

Eleven isolated assertions used the upstream fixture, a fresh remote and a fresh checkout per assertion. They distinguish checking out an old SHA from the current branch tip, and rejecting a missing pin on a new checkout from rejecting it after a successful checkout. Each submitted script was applied to the pinned parent. The CPU grader also reproduced its recorded public verdict and fixture commit IDs. Repeated outputs are counted once per distinct diff for the behavior comparison. [Assertions and independent grader](../check_checkout_claims.py)

| Script in 50 measured attempts | Attempts | Distinct changed scripts | Independent behaviors passed / 11 |
| --- | ---: | ---: | --- |
| Unchanged parent | 39 | 0 | 9. A changed pin and a missing pin after an existing checkout both failed. |
| Earlier changed scripts | 10 | 5 | 9 each. All failed the same two assertions as the parent. |
| Fixed 4,096-token repair | 1 | 1 | 4. The current SHA, branch, same-SHA offline retry and missing pin on a fresh checkout passed. Tags, the full tag ref, the older SHA and the changed or missing pin on an existing checkout failed. The offline-tag fixture already failed during its initial checkout. |
| Pinned upstream fix | Reference | 1 | 11. |

These are eleven behaviors on one issue, across 22 dated edit reports and the three Make-trace runs. They preserve the original project grade. The failing 4,096-token submission really did work with the tested branch and newest hash, while regressing five behaviors the parent already supported. [All submitted variants, test outputs and source report names](../results/acr-fixed-date-claim-checks.json)

## How often a tool returned exactly the same evidence

In the 27-engine historical Pocket Mai cohort, 225 edit attempts had complete tool outcomes (1,047 calls). Of 932 successful read-only calls, 788 retained both full arguments and a result digest. Among those, 31 repeated the same tool with identical arguments and returned identical content within the same attempt. The count resets after every tool outside the four read-only tools. It excludes rereads after edits and places no value on a match whose content might have changed. Eight further attempts lacked complete tool records.

Of the 31 repeats, 27 were searches and four were range reads. They appeared in 23 attempts, all of which failed the project checks. Twenty-four repeat calls occurred in acr checkout reuse, four in sdb escaping, and three in sdb terminal behavior. Multiple engines tackled the same five historical tasks. This gives a target for testing duplicate-result handling. It does not establish how many patches a different response would rescue. [Call positions, arguments and hashes](../results/pmai-repeat-reads.json) · [Audit](../check_pmai_repeat_reads.py)

Each repeated call could be linked to the model response that selected it. Together those 31 responses consumed 22,554 output tokens and 382.40 s in Light's handler. The measurement includes the model's work before it emitted the tool call. A client that displays a short receipt after a repeat has already incurred this cost. A live comparison needs to measure whether the next decision changes and whether the agent reaches a correct edit sooner. [Per-call server timings](../results/pmai-repeat-reads.json)
