# How much output does Pocket Mai need to answer the snapshot question?

In the first real 7,168-token sdb snapshot trial, all four chats exited successfully with an empty answer. The model spent 98.7% of its output tokens reasoning. Eleven of twelve provider calls ran to the 384-token limit. The evidence for all three requested fields was present in the rebuilt input. [Stock controls, grades and source evidence](experiment-snapshot-reuse.md)

Keep the source, question, client, tools, three turns, checkout path, fixed-seven model and native sampler constant. Run with per-request limits of 768 and 1,536 tokens, then repeat 384 on a closing stock server. Each candidate gets a fresh engine and four conversations across the two revisions. Independently check the rendered prompt IDs against the captured client inputs and the applied output limit against every provider request. [Runner](../pmai_snapshot_benchmark.py) · [Answer and request grader](../grade_snapshot_trials.py)

Choose the smallest budget with a strictly correct JSON answer on the first query of both revisions, then report its warm repeats and wall time. The comparison verifies matching opening token IDs across all four launches. [Four-arm grader](../compare_snapshot_budgets.py) Report exact passes, incorrect or stale fields, omissions, length stops, tool errors and cached tokens. If every budget fails, leave the deployment setting unchanged. The larger snapshot and attention-format comparison retains its original 384-token control.

| Allowance per call | Correct answers | Correct / wrong / omitted fields | CLI seconds for four chats | Calls / length stops | Provider output tokens | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 384, opening | 0/4 | 0 / 0 / 12 | 62.89 | 12 / 11 | 4,394 | 69.86 |
| 768 | 4/4 | 12 / 0 / 0 | 33.32 | 5 / 0 | 2,203 | 66.11 |
| 1,536 | 4/4 | 12 / 0 / 0 | 33.56 | 5 / 0 | 2,203 | 65.64 |
| 384, closing | 0/4 | 0 / 0 / 12 | 63.55 | 12 / 11 | 4,394 | 69.14 |

At 768 the agent correctly named the old and new Meson constructors, their different link expressions and the count of six benchmarks on both first and repeat reads. Its first edited chat tried an invalid tool name and recovered on the next provider call. Each opening input matched the corresponding 384 run in both token IDs and cache hits. The parent and edited repeats finished in 4.86 and 4.96 s with 8,256 and 8,384 cached tokens. [Raw live trial](../results/snapshot-budget-768.json) · [Request and factual grades](../results/snapshot-budget-768-comparison.json)

The 1,536 arm reproduced all five provider input and output sequences, cache-hit counts and finish reasons observed at 768. Both increased allowances used exactly 2,203 output tokens in total. [Larger-budget request evidence](../results/snapshot-budget-1536-comparison.json)

The closing 384 run reproduced all twelve opening input and output sequences, cache-hit counts and finish reasons. At 768, the four conversations took **47.0–47.6% less CLI time** than the controls and returned all twelve requested fields correctly. Each arm had one tool error. The larger allowance saved seven provider calls by giving the model room to finish. Select 768 for the larger-input transfer. [Four-arm comparison](../results/snapshot-output-budget-comparison.json) · [Closing request evidence](../results/snapshot-budget-close-comparison.json)

At 768 the parent took 643 generated tokens cold and 425 on repeat. The edited first attempt generated 170 tokens for the rejected call and 541 for the answer. Its repeat answered directly in 424. The cold-to-warm differences therefore include different work by the model as well as prefix reuse. The visible answers were identical within each revision. [Provider and token ledgers](../results/snapshot-budget-768.json)

On a fresh fixed-seven engine, 768 also passed all four queries on the 126,976-token appended snapshot, including the two edited queries that contained both revisions. The first edited response took 30.83 s and the repeat took 7.25 s, with zero stale fields in either. [Input, cache and grading evidence](experiment-snapshot-reuse.md#real-appended-snapshot-at-126976-source-tokens)
