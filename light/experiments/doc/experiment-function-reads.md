# Reading whole functions through Pocket Mai

The symbol selector split the code for two boundary questions. Showing a real observation on a different input also failed to resolve those questions. Pocket Mai already offers a read-only `files_get_function` tool which returns a named definition with its line boundaries and revision. This trial tests whether the agent can locate the implementation, follow a helper and predict the behavior more accurately within the same four-tool-call limit. [Previous boundary results](experiment-runtime-examples.md#transfer-to-two-reserved-inputs) · [Factual harness](../pmai_claim_benchmark.py)

Use the same fused-256, pinned-index, seven-proposal engine for every arm. Keep symbol retrieval at 4,096 input tokens, low effort, 768 output tokens per request, stable checkout paths and the same six executable answer keys. The opening control has grep and line-range reads. Then expose the function tool without changing the question. The tuned arm exposes it and directs the model to read the named functions and needed helpers. Finish with the original tools and question. The additional tool schema itself occupies input tokens. Log actual calls and returned function text, as well as errors, exact field grades, CLI time and provider output tokens. A nominally available tool may never be invoked. [Runnable CLI](../pmai_claim_benchmark.py) · [Recorded tool results](../patch_benchmark.py)

The two boundary questions reuse the negative-offset and interior-node cases on which inline examples performed poorly. The other four questions test stack behavior, the two accessors at −1, the sorting threshold and moving a head node. These are previously measured cases. This comparison tests the intervention on the known failures and checks for regressions elsewhere.

```sh
python3 light/experiments/pmai_claim_benchmark.py /tmp/functions-boundary-available.json --transfer --workspace-root /tmp/light-function-cases --evidence symbols --focus-tokens 4096 --function-tool available
python3 light/experiments/pmai_claim_benchmark.py /tmp/functions-behavior-available.json --behavior --tasks sdb-stack sdb-negative r2-sort r2-move --workspace-root /tmp/light-function-cases --evidence symbols --focus-tokens 4096 --function-tool available
```

Run each question set with `--function-tool none`, `available`, `guided`, and `none` in order, preserving separate reports. Match each final completion ID to the server’s source-selection log. The executable oracle and the result of a file function read provide independent checks on what code and values the model had available.

## Results on the rolling seven-proposal engine

Each row comprises six actual Pocket Mai tasks. Two asked about the negative offsets and list moves. Four asked about stack operations, the negative-one accessor, sorting and a head move. All 24 final completion IDs matched the Light source-selection log. Rates divide provider output tokens by total CLI seconds.

| Tools and instruction | Strict, boundary / 2 | Strict, other / 4 | Correct / wrong / omitted fields out of 24 | Total CLI s | Provider output tok/s | Successful function reads / attempts |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Opening grep and range control | 1 | 3 | 20 / 4 / 0 | 61.56 | 40.45 | — |
| Function tool available | 1 | 3 | 21 / 3 / 0 | 62.14 | 40.44 | 0 / 1 |
| Guided function reads | 1 | 3 | 19 / 1 / 4 | 50.65 | 46.06 | 6 / 9 |
| Closing grep and range control | 1 | 3 | 20 / 4 / 0 | 58.25 | 44.04 | — |

All four modes passed the same four questions. The guided client finished about 8–11 seconds sooner. Its lower count of wrong values came with four omissions on one question. The available-only arm corrected the quoting on a JSON string even though its only function call failed. This sample cannot attribute that correction to reading a function. [Boundary opening](../results/function-read-boundary-open.json) · [Available](../results/function-read-boundary-available.json) · [Guided](../results/function-read-boundary-guided.json) · [Closing](../results/function-read-boundary-close.json) · [Other opening](../results/function-read-behavior-open.json) · [Available](../results/function-read-behavior-available.json) · [Guided](../results/function-read-behavior-guided.json) · [Closing](../results/function-read-behavior-close.json)

All six successful function reads returned the exact bytes from the named revision. All four failed calls supplied the start of a function in source characters as the optional declaration line. For example, the numeric accessor starts at byte 1,184 on line 65, the string accessor at byte 1,516 on line 83, and the list sort at byte 14,452 on line 715. In the boundary task the guided client received the entire 852-byte string accessor and 330-byte numeric accessor. On its final request the selector retained 294 of the 852 characters from the string accessor and 282 of 330 from the numeric accessor in those tool replies. Separate excerpts from the repository source were also available. The agent asked for both bodies again and supplied none of the four values. [Byte checks and requested arguments](../results/function-read-source-checks.json) · [Completion-specific source spans](../results/function-read-coverage.json)

### Recovering a read when a byte offset is supplied as a line

Pocket Mai 1.16.4 reproduced all four recorded error result hashes on the pinned checkouts. Repeating each real call with the same path and function name and omitting only `line` returned the exact source bytes on all four. The inputs covered three distinct declarations. `sdb_array_get_num` starts at byte 1,184 on line 65, `sdb_array_get` at byte 1,516 on line 83, and `r_list_sort_with_user` at byte 14,452 on line 715. The sdb string accessor failed on two different questions. The comparison used the actual file tool and a local provider prescribing the calls. It verifies the recovery mechanism. Its task-level effect on retries and factual accuracy remains unmeasured. [Four matched error and recovery records](../results/function-lookup-name-retry.json)

The newer local Pocket Mai executable at revision `1f9516ed` reproduced all four error-result hashes and recovered the exact source bytes on all four name-only retries. [Client replay](../results/pmai-client-function-lookup.json) · [Binary identities](experiment-pmai-client-revisions.md)

For read-only function lookup, retain the name matches before applying the optional line. When a line misses and the name is unique, return the definition and its actual declaration line. When several definitions match the name, reuse Pocket Mai's existing list of candidate lines. The mutation tool also calls the same resolver and depends on its declaration and revision checks. Scope the recovery to the read entry point. [Reproduction script](../check_function_lookup_retry.py)

```sh
python3 light/experiments/check_function_lookup_retry.py /tmp/function-lookup-retry.json
```

## Preserving a function read across tool calls

On the fresh stock seven-proposal server, compare the same guided prompt with a Light setting that prefers complete previous function results when the focus budget permits. A second treatment instructs Pocket Mai to use path and name first, supplying a declaration line only to disambiguate. Test both changes individually and together, then repeat the guided control. All arms use the same 4,096 input-token cap, checkout path and tool budget. Rank the three candidates on the two known boundary questions by strict passes, wrong fields, omitted fields and CLI seconds, in that order.

Freeze the selected setting before evaluating two new cases between two fresh guided controls. One sets and clears array elements and asks for the stored text and both size counts. The other joins two lists, reverses the result and checks how the sorted flag and empty donor behave. An external executable built from each pinned revision supplies the eight reference values. Both compiled probes ran successfully and agreed on all eight reference values. No probe output enters the agent checkout. [Executions and exact values](../results/function-retain-holdout-oracles.json) [Independent probe](../check_function_holdout.py) · [Budgeted selection](../../context.py)

```sh
python3 light/experiments/check_function_holdout.py /tmp/function-holdout-oracles.json
python3 light/experiments/pmai_claim_benchmark.py /tmp/retained-boundary.json --transfer --evidence symbols --focus-tokens 4096 --function-tool retained --workspace-root /tmp/retained-function-cases
python3 light/experiments/pmai_claim_benchmark.py /tmp/retained-holdout.json --function-holdout --evidence symbols --focus-tokens 4096 --function-tool retained --workspace-root /tmp/retained-function-cases
```

Use `--function-tool guided` for the original selector and add `--function-name-first` for the argument hint. For serial tool conversations the harness records each returned function’s message index. The coverage grader intersects the definition text in that tool reply with retained spans for the same final completion ID. This measures how much of a previously retrieved body reached the final request. The matched trial follows the stock kernel baseline on the same server. [Coverage grader](../grade_evidence_coverage.py)

### Matched results on stock seven

All 16 measured final requests matched the Light selection log. Each setting ran once per question. The opening and closing controls used identical client settings, and their times varied substantially. Rates below use provider output tokens divided by whole CLI seconds. [Source selection and returned-function coverage](../results/function-retain-coverage.json)

| Setting on the two known boundary questions | Strict passes / 2 | Correct / wrong / omitted fields | CLI s | Output tok/s |
| --- | ---: | --- | ---: | ---: |
| Opening guided control | 1 | 6 / 2 / 0 | 22.26 | 46.27 |
| Retain complete tool results | 1 | 6 / 2 / 0 | 8.98 | 72.16 |
| Give path and name first | 0 | 2 / 2 / 4 | 16.87 | 39.71 |
| Both changes | 0 | 4 / 4 / 0 | 14.98 | 46.53 |
| Closing guided control | 1 | 6 / 2 / 0 | 9.00 | 72.03 |

Retention alone won the prespecified comparison between candidates. On these tuning tasks it selected no additional earlier complete function. Its one successful lookup was the latest tool result, which the ordinary control already preserved. The closing control emitted exactly the same 648 output tokens in aggregate and took 0.02 s longer. The combined intervention did preserve both the 852- and 330-character accessors on the offset question, yet the agent returned three wrong values. Supplying complete source did not resolve that error. [Frozen selection and tuning scores](../results/function-retain-selection.json) · [Combined replies](../results/function-retain-boundary-both.json)

| Setting on the two new questions | Strict passes / 2 | Exact fields correct / wrong / omitted | Program behavior correct / contradicted / omitted | CLI s | Output tok/s |
| --- | ---: | --- | --- | ---: | ---: |
| Opening guided control | 0 | 1 / 3 / 4 | 2 / 2 / 4 | 18.17 | 39.30 |
| Retain complete tool results | 0 | 3 / 1 / 4 | 4 / 0 / 4 | 26.05 | 57.11 |
| Closing guided control | 0 | 2 / 2 / 4 | 3 / 1 / 4 | 12.03 | 59.02 |

All three wrote the reversed list as `F,D,B`. The required three-letter field was `FDB`. The exact grader records one discrepancy for that field in every arm. A separate review credits the order of the nodes. The retained arm correctly predicted that reversal preserves the sorted flag and that rejoining the empty donor returns zero. The opening control got both behaviors wrong, and the closing control got the return value wrong. The retained answer is semantically complete on this one case. It took 18.32 s. [Opening replies](../results/function-retain-holdout-open.json) · [Retained replies](../results/function-retain-holdout-selected.json) · [Closing replies](../results/function-retain-holdout-close.json) · [Field-by-field review](../results/function-retain-holdout-review.json)

All three omitted the four sdb values. For this question, the retained selector included all 1,333 characters of the array setter and all 1,714 of the insertion helper previously returned by Pocket Mai. The two controls retained 77 and 48 characters respectively in those tool replies. The retained client still finished with a statement that it could reason through the behavior and supplied no values. On the list question, the selected spans cover two messages of exactly the two returned tool-result lengths, 663 and 450 characters. The saved conversation did not fit the simple serial message layout used for the automated per-function match on that turn. Keep retention opt-in. It reduced factual contradictions on one new list question at higher latency, while strict success remained 0/2. [Matched coverage](../results/function-retain-coverage.json)
