# Constraining Inkling after native tool and answer selection

Compare native automatic tool selection with an XGrammar rule triggered by the actual Inkling JSON tool marker. The model can reason and choose when to call a tool. After the marker, the grammar permits a declared name and the argument schema paired with that name. A separate rule activates on the visible text marker and constrains the requested response object. Both paths use full-target verified generation. Repeated layouts reuse the serialized rules and vLLM's compiler cache. The benchmark permits an unknown value in every requested field. The schema specifies the field type and supplies no correct answer or list of repository symbols. [Rules](../../reply_grammar.py) · [Chat integration](../../chat.py)

Run the twelve grounded Pocket Mai questions with native generation, tool constraints only, visible-answer constraints only, both, then a closing native control. Apply the tool constraint separately on both historical acr fixes. Record wrong answers, omitted fields and JSON parse failures separately. A tool call can conform to its schema and still ask for a nonexistent file. Record the tool name, requested path and actual tool-result error independently from the final claim grade. Compare CLI time, provider tokens, and time to a passing edit. [Claim oracle](../pmai_claim_benchmark.py) · [Edit regressions](experiment-edit-format.md)

The [tool dispatcher trial](experiment-pmai-tool-proxy.md) found eleven historical calls for which the client advertised the proxy name and then rejected execution. A grammar which permits the actual advertised names can select those tools legitimately. Count these separately from names the model supplies outside the menu and from malformed arguments. [Real CLI menu and dispatch checks](../results/pmai-proxy-dispatch.json)

The CPU matcher check covers a valid number, an incorrect number of the same type, a wrong type, a valid tool, an invented tool and a missing required argument. The actual Inkling tokenizer and compiled matcher met all six expectations, including permitting a wrong numeric value. [Matcher results](../results/inkling-grammar-machine.json) · [Matcher check](../check_reply_grammar.py)

Replaying the original output token IDs against the six actual Pocket Mai tool schemas accepted every token of five sdb repair traces. Three calls contained complete patch envelopes (two distinct outputs), one ended inside a patch and one never reached a tool. On the capped call the grammar accepted the 2,048-token prefix and rejected a message-end token at that cutoff. Grammar validity therefore preserves these known edits and still requires enough output budget to finish an argument. This CPU replay uses the same schemas as the original repair request and measures no change in live decoding time. [Token-level replay and cutoff checks](../results/inkling-grammar-recorded-tools.json) · [Captured schemas](../results/pmai-proxy-dispatch.json)

## Sixty real Pocket Mai questions on Thor

Every arm ran the same twelve questions against pinned sdb and radare2 source. Each requested four or three repository facts, for 44 fields in total. The fixed-seven engine, workspace paths, tools and 768-token output allowance were shared. The server log confirms which calls used a native tagged grammar or a whole-answer JSON schema. The CLI times cover the full task, including file reads and all model round trips. [Grades, request comparisons and tool outcomes](../results/grammar-facts-comparison.json) · [Grader](../grade_grammar_trials.py)

| Treatment | Strict passes / 12 | Correct / wrong / omitted fields | Invalid answer format | Constrained / total provider calls | CLI s | Output tok/CLI s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Native, opening | 10 | 38 / 2 / 4 | 1 | 0 / 51 | 71.47 | 50.72 |
| Tool names and arguments | 10 | 38 / 2 / 4 | 1 | 43 / 50 | 50.90 | 68.00 |
| Answer object | 9 | 39 / 2 / 3 | 0 | 50 / 50 | 62.84 | 55.69 |
| Tools and answer | 9 | 39 / 2 / 3 | 0 | 50 / 50 | 62.59 | 55.92 |
| Native, closing | 10 | 38 / 2 / 4 | 1 | 0 / 50 | 44.00 | 78.65 |

All five arms had zero client tool errors. Tool-only and the closing native control emitted exactly the same 3,461 tokens across the same 50 model calls. On the 38 common-prefix calls with matching prompts, outputs and cache counts they delivered 77.61 and 81.67 tok per handler second respectively. The opening native control shared no cache-matched initial call with the closing control across these questions. The opening and closing total times show how strongly warm state affected this workload. [Request-level comparisons](../results/grammar-facts-comparison.json)

The largest answer-grammar cost appeared on the first tool request of each question, even though those calls returned no final answer. Across twelve first requests, the same 794 tool-call tokens took 8.32 handler seconds on native, 18.12 with answer constraints and 25.12 with both constraints. On the next 26 matching tool requests, the same 1,919 tokens took 23.46, 23.69 and 23.55 seconds respectively. The first request for each answer layout accounted for 9.79 of 10.02 additional seconds with answer constraints and 16.79 of 16.89 with both. This comparison holds model inputs, output IDs and cached-token counts fixed. [Matched costs by request position](../results/grammar-facts-comparison.json)

A separate CPU process compiled the actual twelve distinct answer layouts and the Pocket Mai tool schemas. With the deployed 201,024-entry model vocabulary, eight compiler threads and a 512 MiB cache, first compilation of all twelve layouts totaled 60.65 ms for answers and 127.01 ms for tools plus answers. One thread took 74.22 and 130.27 ms. These timings exclude tokenizer and compiler construction, server admission, scheduling, prefill, token masking and GPU inference. The isolated compilation measurements account for only a small fraction of the first-request gap in magnitude. The next live run records request submission and time to the first nonempty native token block. [Compiler settings and per-layout timings](../results/grammar-shape-compile.json)

The answer constraint converted a prose nonanswer about the sdb stack into a valid object. The model named the correct pop helper but wrongly said that push appends, and left the two empty-stack fields null. On the negative-index question it corrected the numeric result from 0 to 11 and still put extra literal quotes in the string result. On radare2 it changed a correct answer about the presence of `r_list_prepend` into null. Both answer-constrained modes generated identical inputs and outputs at the same cache counts across all 50 calls. A valid response object recovered one net field, lost one completely correct task, and left the number of contradicted fields at two. Keep automatic answer constraints opt-in for these workloads. [Opening answers](../results/grammar-none.json) · [Answer-constrained responses](../results/grammar-answers.json) · [Tool and answer responses](../results/grammar-both.json)

Replaying these visible answers identified a [field-order experiment](experiment-grammar-field-order.md). Alphabetical property order excluded nine of the opening model's ten correct JSON answers.

## Two real acr repairs

| Treatment | Reviewed fixes | Seconds through grading for the correct clone-depth fix | CLI s including failed retries | Output tokens | Output tok/CLI s | Actual tool errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, opening | 1/2 | 10.03 | 142.82 | 7,974 | 55.83 | 2 |
| Tool grammar | 1/2 | 13.10 | 188.68 | 11,025 | 58.43 | 2 |
| Native, closing | 1/2 | 9.34 | 175.82 | 10,195 | 57.99 | 2 |

All three produced the expected pinned clone and fetch commands and the unpinned clone command, with and without configured depth. Each reported the fix accurately. On checkout reuse, all six first and repair attempts left the source unchanged. The original source passed 10/12 isolated checks and failed both changing the pin and requesting a missing pin after a valid checkout. The tool grammar ran on 15/16 model calls. It took 3.07–3.77 seconds longer through grading on the successful edit and spent 176.24 CLI s on the failed task. It produced an empty final repair reply, as did the closing control. None of the three arms made a false completion claim. [All calls, claims and timing](../results/grammar-edit-comparison.json) · [Independent checkout behaviors](../results/grammar-edit-checkouts.json) · [Actual constrained patches and answers](../results/grammar-acr-tools.json)

Each arm tried to read the workspace root and requested the advertised but disabled `list-tools` wrapper. Both calls had valid shapes. On the constrained checkout repair, four model requests reached the 2,048-token limit, and the complete repair emitted 9,979 tokens without a patch. Keep automatic tool constraints opt-in. The trials found neither a reduction in tool errors nor a higher fix rate. [Proxy dispatch diagnosis](experiment-pmai-tool-proxy.md) · [Consecutive foreground output limits](experiment-agent-budgets.md#consecutive-output-limits-during-a-foreground-edit)

```sh
python3 light/experiments/check_reply_grammar.py /tmp/repair-grammars.json --capture light/experiments/results/pmai-proxy-dispatch.json --repairs light/experiments/results/repair-history-{4096-budget4096-shared,4096-budget2048-close-shared,4096-repeat-cold,1024-shared,1024-cold}.json
python3 light/experiments/pmai_claim_benchmark.py /tmp/both-grammars.json --balanced --behavior --grammar both
python3 light/experiments/pmai_edit_benchmark.py /tmp/tool-grammar-edit.json --edit patch --constrain-tools
```

The [field-order follow-up](experiment-grammar-field-order.md) recovered one factual tuning answer, tying native at 10/12. All five settings missed both independent behavior questions. The separate [title reuse experiment](experiment-grammar-title-cache.md) matched token IDs and cache hits when measuring the first-use cost.
