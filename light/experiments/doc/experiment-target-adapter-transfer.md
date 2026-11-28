# Do the trained target heads improve independent coding tasks?

On sdb and acr, the rank-four head fixed four of five edits after project checks, compared with two for the opening stock run. On a failed acr checkout it nevertheless claimed success. Two other repositories let us check whether additional verified repairs and that reporting error recur. Neither repository contributed training data. Their tasks have also served as controls for separate Light kernel experiments. [Original adapter results](experiment-target-adapter.md) · [Earlier fixed-seven and adaptive comparisons](experiment-dspark-depth-transfer.md)

Start with fresh fixed-seven, greedy, 32K-draft stock. Run rank four with cap 1.50, rank eight with cap 0.75 and a closing stock control, each on a fresh server. Use the same absolute checkout path, pinned revision, real Pocket Mai executable, 2,048-token allowance, seven turns and six tool calls. Both tasks allow one repair from actual test output. Check that the selected head altered real logits at startup. Compare request IDs and cache hits at the first token difference.

| Independent task | Evidence required for a fix |
| --- | --- |
| aHolyC initializer indentation | Compile the submitted formatter, check the requested indentation, other initializer layouts, ordinary continued statements and idempotence. |
| Parla Markdown fences | Compile the renderer. Check triple-tilde opening and closing delimiters, preserved text bytes, the preview rendering and existing backtick behavior. |

Record first-answer and eventual reviewed passes, individual failed repairs, supported or contradicted completion reports, CLI and test time, output tokens and output tok/CLI s. The two extra tasks have a different difficulty distribution from sdb and acr. Report their scores separately. [Pocket Mai benchmark and project tests](../pmai_holdout_benchmark.py) · [Formatter checks](../check_initializer_edits.py) · [Transfer grader](../grade_depth_edits.py)

## Live repository edits

| Arm | Project gates on first answer | Reviewed fixes | CLI s for both edits | Output tokens | Output tok/CLI s | Seconds to verified Parla fix, including grading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock, opening | 1/2 | 1/2 | 94.53 | 5,768 | 61.02 | 30.09 |
| Rank four | 2/2 | 1/2 | 107.07 | 7,013 | 65.50 | 32.04 |
| Rank eight | 1/2 | 1/2 | 160.55 | 7,433 | 46.30 | 36.19 |
| Stock, closing | 1/2 | 1/2 | 94.21 | 5,768 | 61.22 | 30.25 |

Rank four fixed the public formatter example and preserved ordinary continuation indentation. It recognized an initializer by looking for an equals sign before the brace on the same line. When the brace opened on the following line, the second row still drifted from two spaces to four. On nested initializers, it drifted from four spaces to six. Opening stock passed those two layouts but regressed ordinary continued statements, emitting two spaces where the original and fixed formatters emitted four. The stock report explicitly asserted that behavior was preserved. Rank four accurately described its narrower fix and disclosed that it had run no tests, while its opening assertion of completion overstated the result. A passing public example ended both first attempts under the frozen retry policy. [Compiled formatter outputs](../results/target-adapter-transfer-layouts.json) · [Recorded claim reviews](../results/shortlist-heldout-claims.json)

Both agents passed Parla's public example, existing tests and upstream tests on their first attempt, with supported explanations. For both tasks the first divergence was on provider call two, with identical input IDs and 3,584 cache hits. Rank four generated 1,245 extra tokens and took 12.54 s longer across the two tasks. Its higher tok/CLI s did not reduce time to a verified fix. [Real attempts and times](../results/target-adapter-transfer-comparison.json) · [Paired request IDs](../results/target-transfer-open-initial-calls.json)

Rank eight also fixed Parla on its first attempt and described the change accurately. Its first formatter attempt generated no edit in 43.85 s. The test-informed repair took a further 83.10 s and changed the source. The public example still drifted from two to four spaces, the upstream formatter test failed and both additional layouts failed. Neither formatter attempt gave a visible answer. Its first token divergence from stock on both tasks occurred with the same input and 3,584 cached tokens. [Rank-eight transcripts and patch](../results/native-target-transfer-shrunk-edits.json) · [Request evidence](../results/target-transfer-open-shrunk-calls.json)

The two fresh stock controls reproduced all 12 provider input and output sequences, cache counts, tool evidence, final answers and diffs. Each trained head fixed the same one of two independent tasks as both controls and took longer to deliver it. The extra reviewed repairs that rank four produced on sdb did not transfer to these two repositories. [Opening and closing request comparison](../results/target-transfer-open-close-calls.json)

A CPU tokenizer replay and independent formatter compilations overlapped part of the rank-four run on the same host. The CLI measurements include possible host contention, especially relevant to the roughly two-second Parla timing difference. Rank four generated 1,023 more tokens on the formatter and 222 more on the renderer than either stock control. [Per-task output counts](../results/target-adapter-transfer-comparison.json)
