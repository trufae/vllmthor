# Alternate-input execution examples for coding questions

Symbol retrieval passed 3/4 behavior questions, and hand-selected source supplied every reference excerpt. Both still predicted zero for a numeric sdb array accessor that returned 11. Test whether a real observation from the pinned implementation helps Pocket Mai reason about a different input. [Source-only comparison](experiment-symbol-grounding.md#four-behavior-questions-through-pocket-mai)

The runner builds the pinned sdb library and the pinned radare2 list implementation before any model request. For the latter it uses the installed radare2 development library for dependencies and records function entry during sorting. It calls both sdb accessors on `41,52,63`, records two fruit pushes followed by a pop, sorts lists of lengths 23 and 26, and moves the head of a four-item list containing K through N. The evaluated questions use a different array, list sizes 24 and 25, and the three-item A/B/C list. Only the observed inputs and stdout enter the agent's workspace. The expected question fields, grading and independent execution checks stay with the runner. [Example recorder](../capture_behavior_examples.py) · [Independent question checks](../check_behavior_claims.py)

Start with symbol retrieval at 4,096 tokens and a runner.txt file stating that output was withheld. Next give the same tool-enabled client that file with its observed output. The tuned version also includes the identical record in the user message to avoid spending a tool call on retrieval. Finish with a fresh withheld control. Keep the checkout paths, tool-call and output limits, kernel and serving session fixed. Check whether the model transfers the observed behavior to the requested input, copies the example's literal values, or still reports an incorrect value. Record first-attempt task passes, wrong and missing fields, CLI seconds, provider tok/s and the cost of producing the examples. This estimates the value of having appropriate prewritten probes.

```sh
python3 light/experiments/capture_behavior_examples.py /tmp/behavior-examples.json
python3 light/experiments/pmai_claim_benchmark.py /tmp/withheld.json --behavior --tasks sdb-stack sdb-negative r2-sort r2-move --evidence symbols --focus-tokens 4096 --workspace-root /tmp/behavior-example-cases --examples /tmp/behavior-examples.json --example-delivery withheld
```

Repeat the client command with separate result files and delivery modes `file`, `inline` and `withheld`. The run used one warm Light server with seven proposals, a 32K rolling shortlist refreshed every 64 tokens, synchronous index upload and the fused-256 row kernel.

Two reserved questions test transfer before choosing any setting from their results. One uses a four-element sdb array with negative indices inside and outside its bounds. The other moves the tail, then an interior node, of a sorted four-element RList. The runner compiles and executes those cases to validate all eight grading fields. It withholds their outputs from Pocket Mai and reuses only the original different-input traces. Freeze the choice between file and inline delivery by most strict passes on the four tuning questions, then fewest wrong fields, then fewest missing fields, then least CLI time. Evaluate the selected delivery between two withheld controls using `--transfer`.

## Four tuning questions

| Delivery | Strict passes | Fields correct / wrong / missing | Pocket Mai seconds | Provider output tok/s over CLI time |
| --- | ---: | ---: | ---: | ---: |
| [Withheld, opening](../results/behavior-examples-open.json) | 3/4 | 15 / 1 / 0 | 36.94 | 39.77 |
| [Available in file](../results/behavior-examples-file.json) | 2/4 | 11 / 5 / 0 | 28.56 | 55.19 |
| [Also shown inline](../results/behavior-examples-inline.json) | 4/4 | 16 / 0 / 0 | 31.21 | 47.30 |
| [Withheld, closing](../results/behavior-examples-close.json) | 2/4 | 11 / 5 / 0 | 21.80 | 63.91 |

Only the inline run correctly returned 11 for the numeric accessor. The example reported 41 for an array starting with 41. The agent applied the behavior to the array starting with 11. The file-only agent read the example on this question and still predicted 33. On the stack question, both the file-only and closing control named the wrong push and pop delegates. Their two numeric sentinel values were correct as numbers, but the question explicitly requested the macro names. The five wrong fields in those two runs each include three factual errors and two errors in how the values were expressed. All sixteen tuning replies obeyed the JSON format. [Compiled examples and timings](../results/behavior-alternate-input-examples.json) · [Selection recorded before transfer](../results/behavior-examples-selection.json)

Cold build time was 4.48 s for sdb and 0.33 s for the list probe. Executing all four examples on the built binaries took another 0.005 s. Adding that one-time cost brings the inline arm to 36.02 s for its four answers. Probe authoring time was outside the measurement. The server stayed warm across all arms, and the closing control reused more cached input tokens than the opening control. The timings measure that particular run order.

## Transfer to two reserved inputs

| Delivery | Strict passes | Fields correct / wrong / missing | Pocket Mai seconds | Provider output tok/s over CLI time |
| --- | ---: | ---: | ---: | ---: |
| [Withheld, opening](../results/behavior-examples-transfer-open.json) | 0/2 | 5 / 3 / 0 | 19.28 | 35.79 |
| [Inline, selected on tuning cases](../results/behavior-examples-transfer-selected.json) | 0/2 | 4 / 4 / 0 | 16.99 | 37.55 |
| [Withheld, closing](../results/behavior-examples-transfer-close.json) | 1/2 | 5 / 3 / 0 | 15.67 | 48.26 |

The perfect tuning score did not carry over. Inline predicted numeric results of 39 and 0 for offsets −2 and −5. The pinned implementation returned 17 for both. It also reported that moving the existing tail cleared the sorted flag and that moving Q produced `QPRS`. The executable preserved the flag on the first move and produced `PRSQ` on the second. All four errors were explicit incorrect predictions. No fields were missing. Inline latency fell between the two controls. [Predictions](../results/behavior-examples-transfer-selected.json) · [Independent executions](../results/behavior-alternate-input-examples.json)

The final-request logs matched all 22 Pocket Mai answers. On the two transfer tasks, all arms received 846 of the 1,791 characters in the reference code excerpts through symbol selection, with zero of three excerpts fully present. The agent could also read repository files. On the four tuning tasks, the opening and inline arms both retained 1,825 of 2,665 reference characters through symbol selection, including three of nine complete excerpts. [Request-matched source coverage](../results/behavior-examples-coverage.json)

Keep alternate-input examples experimental. They corrected one recurring prediction when only the stored values changed. They gave no improvement on the reserved control-flow cases and supplied no evidence of a general reduction in hallucinations. The [whole-function read trial](experiment-function-reads.md) tests whether Pocket Mai can retrieve complete implementations and follow the relevant helpers on these same questions.
