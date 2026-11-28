# Preserve the requested field order in a constrained coding answer

The live answer grammar reduced strict success from 10/12 to 9/12. Pocket Mai serializes JSON dictionaries with sorted keys. Light also serializes the schema with sorted keys for the grammar cache. XGrammar follows the schema's property order when it compiles these object constraints. The prompt already names the required fields in the user's order, and the schema's `required` array preserves that order across transport. [Live comparison](experiment-tool-grammar.md#sixty-real-pocket-mai-questions-on-thor) · [Light serializer](../../reply_grammar.py)

On the compiled CPU matcher, the stock grammar accepted only **one of ten correct opening replies** in the exact text returned by Pocket Mai. When the object properties followed the required list, it accepted **all ten**. The eleventh JSON reply had two wrong factual fields. The tuned matcher accepted that text too. Both matchers rejected the twelfth reply, which was prose. Re-encoding the same eleven JSON objects alphabetically made them all acceptable to the stock matcher. The arithmetic compares grammar acceptance on finished responses and includes no latency estimate. [Twelve text replays using the Inkling tokenizer](../results/grammar-field-order.json)

The opt-in `answer_required_order` setting applies to the top-level response object. It presents the declared required properties first in the supplied array order and retains optional properties afterward. The field types, required keys and permissible values remain the same. For this experiment all fields allow null. The model receives no answer values in the grammar. [Scoped change and normal chat paths](../../chat.py) · [Benchmark option](../pmai_claim_benchmark.py)

On the radare2 declaration question, a fresh real Pocket Mai read reproduced the tool-result hash and returned `R_API RListIter *r_list_prepend(RList *list, void *data);` at line 78. The schema sent by the actual client listed `prepend_declared` first in its alphabetized property map and last in its required array. The native closing control and both answer-constrained runs had the same first tool output, same header result, identical final input IDs and 4,352 cached tokens. Both constrained runs emitted `"prepend_declared":null`, and native emitted `true`. This localizes the difference to answer generation with the same evidence. The live ordering trial isolates the effect of moving that field. [Captured schema, declaration and request digests](../results/grammar-r2-field-evidence.json) · [CLI reproduction](../check_grammar_field_evidence.py)

## Live factual answers

Required order recovered the radare2 declaration answer in both the matcher and real generation. It tied the native controls at 10/12 strict passes. It also made three wrong factual assertions, including naming `sdb_array_push` as the implementation of push. The native controls omitted all four stack fields. Required order returned the wrong numeric accessor result of 0 where the executable oracle gave 11. All 60 real CLI tasks completed with a matched model ledger and zero tool errors. The 44 fields include both present- and absent-symbol questions. [Per-question answers and timings](../results/grammar-order-facts-comparison.json)

| Run in execution order | Strict passes | Correct / wrong / omitted fields | Requested key order | CLI seconds | Output tokens | Output tok/CLI s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Native opening | 10/12 | 38 / 2 / 4 | 11/12 | 69.00 | 3,625 | 52.54 |
| Alphabetical opening | 9/12 | 38 / 3 / 3 | 1/12 | 70.50 | 3,500 | 49.65 |
| Required order | 10/12 | 39 / 3 / 2 | 12/12 | 62.64 | 3,496 | 55.81 |
| Alphabetical closing | 9/12 | 39 / 2 / 3 | 1/12 | 45.97 | 3,500 | 76.13 |
| Native closing | 10/12 | 38 / 2 / 4 | 11/12 | 44.00 | 3,461 | 78.66 |

Both alphabetical runs answered `null` for the declaration of `r_list_prepend`. Required order and both native runs answered `true` and got the other three fields correct. Both alphabetical runs, the required-order run and the closing native control had the same tool-result hash, identical final prompt IDs and 4,352 cached tokens on that radare2 question. The opening native control took one additional tool call. The same server handled each arm in sequence. The 25-second difference between the native controls limits speed attribution. Key order is reported separately from strict success, which accepts any JSON object ordering.

## Transfer to independently executed behavior questions

Each setting ran the same two new questions about sdb empty array slots and radare2 list joins. **All five settings scored 0/2.** Constraining the answer filled four fields that the native controls left unanswered on sdb. Most of the newly supplied values were wrong. The required-order answer predicted four slots with four occupied elements. The executable reported five slots with two occupied elements. On radare2 every setting said a second join succeeded by returning 1. It returned 0. [Per-field predictions and CLI timings](../results/grammar-order-holdout-comparison.json) · [Compiled oracles](../results/function-retain-holdout-oracles.json)

| Run | Correct / wrong / omitted fields | CLI seconds | Output tokens | Output tok/CLI s |
| --- | --- | ---: | ---: | ---: |
| Native opening | 3 / 1 / 4 | 15.26 | 587 | 38.46 |
| Alphabetical opening | 4 / 4 / 0 | 12.72 | 603 | 47.39 |
| Required order | 4 / 4 / 0 | 10.93 | 603 | 55.16 |
| Alphabetical closing | 3 / 5 / 0 | 9.46 | 603 | 63.74 |
| Native closing | 3 / 1 / 4 | 7.58 | 569 | 75.08 |

Keep structured answers opt-in. Following the user's required field order is a reasonable setting when the caller explicitly needs a grammar. It recovered one tuning task and preserved the requested order on both transfer tasks. The wrong and omitted fields give no evidence of improved factual reliability on transfer. Seven further real CLI runs isolated the [first-use cost of a new schema title](experiment-grammar-title-cache.md). [Client wire settings](../results/grammar-order-wire-options.json)

```sh
python3 light/experiments/check_reply_grammar.py /tmp/grammar-order-replay.json --answers light/experiments/results/grammar-none.json
python3 light/experiments/pmai_claim_benchmark.py /tmp/grammar-order-live.json --balanced --behavior --grammar answers --answer-required-order --workspace-root /tmp/light-grammar-cases
python3 light/experiments/pmai_claim_benchmark.py /tmp/grammar-order-transfer.json --function-holdout --grammar answers --answer-required-order --workspace-root /tmp/light-grammar-cases
```
