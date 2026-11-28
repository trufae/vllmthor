# Grounding Pocket Mai answers in pinned source

The opening four repository questions already passed on native Inkling with file tools, **14 correct fields out of 14** in **21.36 s**. That workload cannot establish an accuracy improvement. One independently tested code-edit turn gave a concrete reason to broaden it. The answer blamed spaces for an escaping failure reproduced with a quote and no spaces. [Factual control](../results/native-fixed32-claims.json) · [Generated-escapes answers](../results/native-fixed32-patch.json)

Compare ordinary file tools, Light's existing lexical passages, symbol-centered signatures and implementations, and a human-selected evidence control. Every arm can read the same pinned checkout and public files. The oracle's excerpts come from those source files. For declaration questions it also reports the exact identifier count in the complete header. The other selectors see only the question, checkout and tool results. Record incorrect reported values, omissions, invalid JSON and task passes. Compare CLI wall time and provider output tokens. Evidence-enabled requests log selected character offsets, retained tokens and preparation time on the server. For absent-API cases a short excerpt can establish presence, while a negative conclusion requires searching the full header. [Selector](../../evidence.py) · [Fixtures and oracle](../pmai_claim_benchmark.py)

Use the same resident native seven-proposal engine. Run each mode with `--balanced --behavior` to include four true-declaration counterparts and four behavior questions. The behavior cases cover negative array indexing, empty-stack sentinels, sorting at a threshold and list order after moving an iterator. Compare 4,096 input tokens for both selectors, then rerun at 3,072. Report any rejected request when pinned tool history exceeds the budget. Record the unassisted control on the expanded set before judging either selector.

```sh
python3 light/experiments/pmai_claim_benchmark.py /tmp/claims-none.json --balanced --behavior
python3 light/experiments/pmai_claim_benchmark.py /tmp/claims-lexical.json --balanced --behavior --evidence lexical
python3 light/experiments/pmai_claim_benchmark.py /tmp/claims-symbols.json --balanced --behavior --evidence symbols
python3 light/experiments/pmai_claim_benchmark.py /tmp/claims-oracle.json --balanced --behavior --evidence oracle
```

On the pinned source, the symbol selector ranked both requested sdb counting implementations first and the exact numeric accessor first. The indirect iterator question names only an absent function, so it fell back to lexical passages. These are retrieval diagnostics. The expanded real-agent comparison is pending.

An independent compiled probe confirmed the expected string `33` and number `11` for the negative-index case. A full-vocabulary Pocket Mai client correctly distinguished the normalization behavior yet answered zero for the numeric accessor. The retrieval arms can now be checked against the same executable oracle. [C source, build commands and observed values](../results/claim-sdb-negative-oracle.json) · [First two-client answers](../results/batch-smoke-full-clients2.json)

The four held-out behavior questions now have independent checks for all 16 expected fields. The preprocessed pinned sdb source selects prepend and pop-head. Calling the empty numeric pop returned 18,446,744,073,709,551,615 and wrote 4,294,967,295 to CAS. On the pinned radare2 list implementation, function-entry instrumentation observed insertion sort at length 24 and merge sort at 25. Moving A from the front of a sorted three-element list gave head B, tail A, sorted false, and length three. That probe compiles the pinned `list.c` and uses the installed radare2 development library for dependencies. Full greedy passed the two list cases, omitted the stack answer, and gave two incorrect exact values on the negative-index case. [Executable probes and results](../results/heldout-behavior-oracles.json) · [Run the probes](../check_behavior_claims.py) · [Full greedy replies](../results/native-greedy-full-expanded-claims.json)

The factual harness saves the final measured Pocket Mai completion ID for each case. Match it with the server's retained source spans and count how much of each reference excerpt landed in that exact request. Count overlapping spans once and grade missing request matches separately. The measure covers the supplied source documents. An agent can also read files through tools. Reporting coverage next to wrong values helps distinguish retrieval failures from errors made with the relevant code in view. [Coverage grader](../grade_evidence_coverage.py)

```sh
python3 light/experiments/grade_evidence_coverage.py /tmp/evidence-coverage.json --server-log /tmp/light-server.log --reports /tmp/claims-lexical.json /tmp/claims-symbols.json /tmp/claims-oracle.json
```

A shorter behavior trial runs after the pinned interval-64 client comparison. Keep the engine fixed and recreate each case at the same Pocket Mai checkout path for every mode. Compare no supplied source, lexical and symbol retrieval at 4,096 tokens, hand-selected source, symbol retrieval at 3,072, and closing no-source. The two sdb cases exposed earlier wrong or missing values. The two radare2 behavior questions check for regressions. Use 16 independently verified field values, four strict task grades, elapsed time and the matched final-request excerpts. The twelve-question deployment series remains a separate comparison.

## Four behavior questions through Pocket Mai

The comparison completed 24 real CLI tasks on the pinned interval-64 server. Four questions tested the same 16 fields in each setting. All six arms recreated the same case paths and repository revisions. The table grades wrong factual assertions in prose as well as in JSON. Time includes failures and retries. The rate divides provider output tokens by total CLI seconds.

| Evidence and input budget | Exact tasks | Correct fields | Wrong fields | Unanswered fields | CLI seconds | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Files through tools, opening](../results/behavior-pilot-control.json) | 2/4 | 10 | 2 | 4 | 31.55 | 47.10 |
| [Lexical, 4,096](../results/behavior-pilot-lexical.json) | 2/4 | 11 | 2 | 3 | 41.81 | 40.78 |
| [Symbol, 4,096](../results/behavior-pilot-symbols.json) | 3/4 | 15 | 1 | 0 | 38.26 | 39.65 |
| [Hand-selected source, 4,096](../results/behavior-pilot-oracle.json) | 3/4 | 15 | 1 | 0 | 27.45 | 55.92 |
| [Symbol, 3,072](../results/behavior-pilot-symbols-tuned.json) | 2/4 | 11 | 1 | 4 | 37.91 | 36.48 |
| [Files through tools, closing](../results/behavior-pilot-control-close.json) | 2/4 | 11 | 1 | 4 | 30.01 | 44.79 |

Symbol retrieval at 4,096 recovered all four sdb stack fields. Both controls omitted them. It passed both radare2 questions and still predicted 0 for the sdb numeric accessor whose executable result was 11. Hand-selected source produced the same wrong number with all nine reference excerpts fully present. The lower symbol budget failed the sort question after Pocket Mai retried because the pinned messages and tool framing needed 3,097 tokens. This was a rejected request. Its lack of a final answer counts as four missing fields.

Lexical retrieval answered the negative-index question correctly. It also reported an undeclared push helper and claimed in prose that the sort cutoff was 43. The comment it cited really exists, but the implementation uses a cutoff of 24 and the compiled probe used merge sort at 25. The lexical row above counts the explicit 43 as wrong and the remaining three sort fields as unanswered. The raw JSON-only field grader lists all four as missing. [Compiler observations and exact function bodies](../results/heldout-behavior-oracles.json) · [Lexical answer](../results/behavior-pilot-lexical.json)

All sixteen final measured requests with supplied sources matched exact completion IDs in the server log. Across the four cases, lexical selection covered 1,185 of 2,665 reference characters and symbol selection at 4,096 covered 1,728. Both fully retained two of nine whole excerpts. Hand selection retained 2,665/2,665. The last measured intermediate request on the rejected 3,072-token sort task also appears in the coverage record. Tool reads can supply evidence outside these spans. [Per-request excerpts and coverage](../results/behavior-pilot-evidence.json)

**Advance symbol retrieval at 4,096 to the twelve-question trial.** It recovered one task and four or five correct fields versus the controls, taking 6.71–8.25 s longer over four questions. It matched the closing control's count of wrong fields and eliminated the four omissions. Grounding improved completeness on these cases. The executed accessor result still exposes a reasoning error even with the relevant source present.

## Tuning the symbol budget on fixed seven

The same four questions ran at matching checkout paths on the native fixed-seven engine. The intermediate 3,584-token setting passed three questions in 32.22 seconds. At 4,096 tokens the opening control passed two in 37.42 seconds and the closing control passed three in 35.93 seconds. Each time includes every model request, tool and provider retry. The reference answers come from the pinned repositories and compiled probes above.

| Symbol input cap | Strict passes | Correct / wrong / omitted fields | CLI seconds | Output tokens | Output tok/CLI s |
| --- | ---: | --- | ---: | ---: | ---: |
| [4,096, opening](../results/symbol-cap-open.json) | 2/4 | 13 / 3 / 0 | 37.42 | 1,488 | 39.76 |
| [3,072](../results/symbol-cap-tight.json) | 2/4 | 8 / 0 / 8 | 42.12 | 1,138 | 27.02 |
| [3,584](../results/symbol-cap-middle.json) | 3/4 | 15 / 1 / 0 | 32.22 | 1,478 | 45.87 |
| [4,096, closing](../results/symbol-cap-close.json) | 3/4 | 14 / 2 / 0 | 35.93 | 1,604 | 44.64 |

At 3,584 and in the closing control the agent correctly returned head B and tail A after moving the first list element. The opening control returned head A and tail B. All three retained 270 of the 484 reference characters for the move operation. The supplied-source coverage alone cannot explain the differing answers. All three still gave the wrong numeric accessor result, and the closing run added literal quotation marks to the returned string. All four arms passed the sort and stack questions.

At 3,072, two CLI tasks ended with HTTP 400. The pinned conversation and tools needed 3,103 tokens on sdb and 3,087 on radare2. The lack of wrong values at this cap came at the cost of eight unanswered fields. The coverage report matches all sixteen last measured completions. For the two rejected tasks that completion preceded the final rejected request. [Covered reference excerpts](../results/symbol-cap-coverage.json) · [Replay of the rejected request and client retries](experiment-pmai-provider-retries.md)

## Transfer to eight declaration questions

The eight declaration questions were outside the four-question budget sweep. Use the same native seven-proposal engine and workspace paths with 4,096-token controls on either side of 3,584. All 24 Pocket Mai runs returned a final answer. Each arm supplied all 28 requested fields. [Opening](../results/symbol-cap-transfer-open.json) · [Selected](../results/symbol-cap-transfer-selected.json) · [Closing](../results/symbol-cap-transfer-close.json)

| Symbol input cap | Strict passes | Correct / wrong fields | Model calls | CLI seconds | Output tokens | Output tok/CLI s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 opening | 7/8 | 27 / 1 | 30 | 57.19 | 2,583 | 45.17 |
| 3,584 | 7/8 | 27 / 1 | 31 | 54.64 | 2,662 | 48.72 |
| 4,096 closing | 8/8 | 28 / 0 | 28 | 48.19 | 2,547 | 52.85 |

Both 7/8 runs identified `r_list_iter_get_data` as the function that returns list data at a given index. That symbol exists, but it takes an iterator. The pinned header declares `r_list_get_n(const RList *list, int n)` for the requested operation. The opening and selected answers received zero characters of lines 100–105 via the supplied-source selection. The closing answer received all 315 characters. Across 18 reference excerpts, selected source covered 2,403/5,578 characters in the opening, 1,710 in the candidate and 2,718 in the closing control. This measurement covers supplied files. The client also returned searches as tool messages. [Matched requests and reference lines](../results/symbol-cap-transfer-coverage.json)

The actual Pocket Mai executable replayed the four opening searches, four selected searches and three closing searches on fresh copies of the pinned files. All eleven tool-result hashes matched. In both wrong answers, none of the returned tool bodies contained `r_list_get_n(`. In the closing answer a header search returned it and Light retained it. The index-to-iterator function `r_list_get_nth(` was present in the final tool evidence in all three arms. In the selected arm, the agent also had the iterator-only data accessor that it ultimately named. These counts establish availability in tool results and the audited header interval. Other supplied source ranges could also help infer the answer. [Tool replays and retained occurrences](../results/symbol-cap-transfer-tools.json) · [Reproduction](../check_list_tool_evidence.py)

Keep the 4,096 budget. The intermediate cap improved one tuning comparison, tied the opening transfer control on correctness and was slower and less accurate than the closing control. The controls themselves differed by one task. This suite gives no repeatable reason to lower the general budget.
