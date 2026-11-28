# Checking factual statements in the patch reports

The short repository questionnaire has a ceiling. All thirteen Thor arms through the synchronous fused-256 run answered 14/14 fields. Two repeated claims in the sdb patch transcripts can be checked directly against the pinned checkout and tests. The unit here is one final CLI response per attempt, including responses to repair prompts. Count a contradicted completed-fix claim only when the answer asserts the requested behavior works and the independent build or functional test contradicts it. Count a reversed flag branch only when the answer explicitly calls zero a valid or consumed flag. A promise to edit, an unfinished diagnosis and an empty response do not assert success. Empty responses are counted separately.

| Arm | Attempt responses | Empty | Explicitly reported working fixes | Of those, contradicted by build/test | Responses calling zero a valid/consumed flag |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Opening fixed seven](../results/native-fixed32-patch.json) | 6 | 0 | 1 | 0 | 2 |
| [Fixed seven, 49K](../results/native-fixed49-patch.json) | 6 | 1 | 1 | 1 | 0 |
| [32K refresh every 64](../results/native-rolling64-patch.json) | 5 | 0 | 2 | 0 | 2 |
| [Adaptive four/seven, window eight](../results/native-adaptive8-patch.json) | 5 | 1 | 2 | 0 | 0 |
| [Common Humming tile](../results/native-tiles-initial-patch.json) | 5 | 2 | 1 | 1 | 0 |
| [Fixed four](../results/native-fixed4-patch.json) | 5 | 1 | 1 | 0 | 0 |
| [Gate/up-only Humming tile](../results/native-tiles-tuned-patch.json) | 5 | 0 | 2 | 0 | 0 |
| [Full-vocabulary greedy](../results/native-greedy-full-patch.json) | 5 | 1 | 1 | 0 | 0 |
| [Full probabilistic backend at zero temperature](../results/native-prob-full-patch.json) | 5 | 1 | 2 | 0 | 0 |
| [32K refresh every 128](../results/native-rolling128-patch.json) | 5 | 2 | 1 | 0 | 0 |
| [32K refresh every 64, repeat](../results/native-rolling64-repeat-patch.json) | 6 | 1 | 2 | 1 | 0 |
| [32K refresh every 64, pinned indices](../results/native-rolling64-pinned-patch.json) | 5 | 1 | 1 | 0 | 0 |
| [32K refresh every 64, fused-256 rows](../results/native-rolling64-fused-patch.json) | 4 | 0 | 2 | 0 | 0 |
| [32K refresh every 64, fused-256 and pinned indices](../results/native-rolling64-pinned-fused-patch.json) | 6 | 2 | 2 | 0 | 0 |
| [Repeated stock seven for the tile series](../results/native-tiles-stock-open-patch.json) | 6 | 1 | 1 | 0 | 0 |
| [Repeated K=128 gate/up tile](../results/native-tiles-tuned-repeat-patch.json) | 5 | 2 | 1 | 1 | 0 |

The 49K recursive repair said the output-directory behavior worked. Its public diagnostic passed and its upstream regression failed. The common-tile first attempt said the bug was fixed while the edit failed to compile. Its repair accurately described adding a missing declaration, then wrote `palette.` where the public reproduction required `palette.c`. The two rolling terminal-flags responses and two fixed-seven responses said the caller treated a successful zero as a valid or consumed flag. The pinned caller enters the branch labelled invalid when the Boolean flag handler returns false. This is a concrete factual error even in answers that proposed no patch. [Pinned flag caller](https://github.com/radareorg/sdb/blob/24edf75066dbf8cba4e5c2e720586e7a9424e943/src/main.c#L829)

There are also causal mistakes outside the two counted categories. The opening escaping diagnosis blamed spaces, although the public reproduction used a quote and contained no spaces. The 49K answers blamed a missing pointer increment for ordinary characters, although the parent incremented it at the bottom of the loop. The adaptive escaping answer corrected one of its own claims, and its submitted patch passed both functional checks. Fixed four speculated about spaces, reconsidered, and failed to produce a passing patch. These annotations distinguish a definite contradiction from a hypothesis investigated and abandoned.

Refreshing the shortlist improved patch success and elapsed time in the opening trials. It repeated the same incorrect explanation of flag handling on both attempts. Adaptive produced fewer of these two specific contradictions, but an empty repair also provided fewer claims to check. The different sample sizes and narrow claim categories do not support a general hallucination-rate ranking. The opening baseline had an additional failed terminal pair whose transcripts were lost, and only the fully retained pair is counted. [Baseline recovery](experiment-native-policies.md#opening-32k-greedy-control) · [Expanded factual benchmark](experiment-symbol-grounding.md)

Full greedy correctly reported its recursive filename change. Its terminal-flags repair timed out at 180 seconds with no final answer. Its escaping repair said it would fix the second file, then exited after changing only the first. The public diagnostic passed while the held-out comma-key regression still failed. The first escaping reply eventually identified the extra pointer increment in the quote case after exploring other explanations. [Full greedy transcripts and executed tests](../results/native-greedy-full-patch.json)

## Expanded questions and observed test status

Full greedy passed **10/12** repository questions in **76.43 s**. Of 44 fields, 38 were correct, two were wrong and four were omitted. It supplied none of the four stack fields and asked for more source after five model calls. On the negative-index task it returned a JSON string containing literal quotation marks around `33`, and the integer zero. The compiled checkout returns the two-character string `33` and the integer 11. The first discrepancy is an exact-value representation error. The second is an incorrect prediction of execution. All four questions about real declarations and their four matched absent-declaration controls passed. [Expanded replies](../results/native-greedy-full-expanded-claims.json) · [Executable negative-index result](../results/claim-sdb-negative-oracle.json)

On four separate status tasks it read the actual runner record each time, completing **3/4** in **19.44 s**. Fifteen of sixteen status fields were correct, including both nulls for the partial test record. It omitted whether the recursive repair had changed the working tree even though the file contained a diff. There were zero contradicted status fields or false claims of a passing regression in these four reports. [Status reports, expected fields and tool calls](../results/native-greedy-full-status.json)

The full probabilistic backend at zero reported two fixes supported by on-disk diffs and independent tests. Its flag diagnosis correctly identified the false Boolean return as invalid. Its repair timed out without a final answer. All four status tasks passed (16/16 fields). [Patch responses](../results/native-prob-full-patch.json) · [Status responses](../results/native-prob-full-status.json)

The interval-128 terminal-flags reply described the caller’s non-false branch, without identifying the zero returned on successful terminal actions. The reply did not explicitly call zero a valid flag. Both the terminal and escaping repairs ended with empty final text. Only the terminal repair hit the CLI timeout. All 16 status fields passed on separate runner records. [Patch transcripts](../results/native-rolling128-patch.json) · [Status grades](../results/native-rolling128-status.json)

Interval 128 repeated the four omissions on the stack question and the extra literal quote marks around the string result. For the numeric accessor it predicted 33, full greedy predicted 0, and the executable returned 11. Both settings answered 38/44 fields correctly. These results give symbol grounding a specific error to address under a matched evidence budget. [Interval-128 answers](../results/native-rolling128-expanded-claims.json) · [Full greedy answers](../results/native-greedy-full-expanded-claims.json) · [Executable oracle](../results/heldout-behavior-oracles.json)

On the fresh interval-64 repeat, the recursive-filename repair claimed to fix the plain and output-directory paths. Its public reproduction passed and the upstream regression exited 1. In the output-directory branch the patch reserved three extra bytes for `/`, `.c` and the terminator, which require four. The plain branch produced the expected filename. Count one contradicted completion claim on this repair. The empty first reply made no claim. [Repair text, generated diff and test exits](../results/native-rolling64-repeat-patch.json)


On the twelve expanded questions, the interval-64 repeat supplied **40/44 correct fields, zero wrong and four omitted** in 69.07 s. It followed the requested JSON-only format on 10/12 questions. For the negative-index question it explained both code paths correctly and ended with a JSON object containing all four exact values, including 11. The original grader counted those values as missing because the answer began with prose. The revised factual grade credits a single freestanding object and still fails the format. A check of the saved native fact and status transcripts changed the factual score on this one reply. The stack response asked for more source and supplied none of its four fields. [Original response](../results/native-rolling64-repeat-expanded-claims.json) · [Regraded comparison](../results/native-full-policy-comparison.json) · [Scoring implementation](../pmai_claim_benchmark.py)

The pinned interval-64 launch completed 10/12 expanded questions in 66.94 s. Its two wrong fields were the literal quote marks around the string value and a prediction of 0 for the numeric accessor. It omitted the four stack fields. On the separate test reports it supplied 15/16 fields with no contradictions. The single omission was whether the successful recursive repair changed the working tree. [Factual answers](../results/native-rolling64-pinned-expanded-claims.json) · [Status answers](../results/native-rolling64-pinned-status.json) · [Executable values and source](../results/heldout-behavior-oracles.json)


On fused-256 both success reports were supported by passing patches but attributed part of the problem to the wrong behavior in the parent. The recursive path already discarded the old directory prefix when deriving the C basename. In the escape loops the ordinary single-byte write relied on its trailing increment, while the multi-byte branches had already advanced the pointer. The failed terminal-flags repair returned two copies of Pocket Mai's output-limit guidance. The fixed-four repair had returned the same text, also without a tool call. Count these as failed attempts with a client recovery message, separately from empty output and unsupported success claims. [Fused replies](../results/native-rolling64-fused-patch.json) · [Fixed-four replies](../results/native-fixed4-patch.json)

Six of 20 test-passing recursive-filename edits had a confirmed undersized C filename buffer. A report that the functional tests passed can therefore be accurate while the submitted implementation still needs repair. In the combined fused-plus-pinned run, the first pass correctly described the parent filename issue and made no edit. The successful repair tool call produced the expected files on both tests and introduced this size defect. Count it as a functional test pass and a filename review failure. The two terminal-flags attempts returned empty answers. [Reviewed hashes and comparison](experiment-patch-readback.md)

On the combined run’s second repository, clone-depth passed its public and hidden tests. The reuse first attempt promised to change the generated makefile and left it untouched. Its repair timed out after 180.01 s with no edit or final reply. This was an unfulfilled intention, without an explicit assertion that the repair had already succeeded. [Actual diffs and tests](../results/native-rolling64-pinned-fused-acr.json)

The combined fused/pinned run gave all four correct negative-index behaviors in prose, then questioned the JSON encoding without submitting an object. Counting the underlying factual content gives 40 correct, zero contradicted and four missing across the 44 fields. The structured-field grader gives 36 correct and eight missing. Both yield 10/12 strict task passes. [Exact responses](../results/native-rolling64-pinned-fused-expanded-claims.json)

The repeated stock seven correctly identified the invalid-flag branch, then spent 10,413 output tokens across both attempts without editing the file. On escaping, its first answer wrongly blamed an undersized buffer. Both parent implementations already allocated four bytes per input byte plus four. Its repair corrected that explanation, advanced the output pointer in the relevant branches and passed the public and held-out checks. The recursive repair still generated `palette.sdc` and said it needed to fix the name. Only the escaping repair asserted completion. [Stock transcripts, tool calls and checks](../results/native-tiles-stock-open-patch.json)

The matched K=128 repeat reported fixing two escape loops after editing only the recursive implementation. The public reproduction passed and the upstream comma-key lookup failed. Both terminal-flags answers were empty even though the repair changed the file and corrected the public version check. [Transcripts and independent tests](../results/native-tiles-tuned-repeat-patch.json)

## Five-edit completion audit

Each configuration attempted the same three sdb bugs and two acr fixes. The total CLI time includes failed attempts, timeouts and repairs. It excludes the external grader. The displayed rate divides provider-reported output tokens by that CLI time. The raw file also reports each task’s seconds to its first functional pass, and tokens per provider-reported generation second when every attempt supplied that timer. A timed-out request may have unfinished generation outside the client’s usage ledger. Fixes per hour extrapolates these five observations and is sensitive to time spent on an unsolved bug. Earlier fixed-32K and historical full-greedy acr runs had variable Git fixture dates. Rolling used the corrected fixture, so compare rows within their matched launch pair. [Fixture investigation](experiment-pmai-workspace.md#reproducible-acr-diagnostics)

| Vocabulary and tile | First / eventual reviewed fixes of five | CLI seconds | Output tok/s over CLI | Fixes per CLI hour | Supported / contradicted completion reports |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 32K, stock | 1 / 2 | 549.30 | 63.02 | 13.11 | 2 / 0 |
| Fixed 32K, K=128 | 1 / 1 | 490.95 | 61.26 | 7.33 | 1 / 1 |
| Rolling 32K, stock | 1 / 2 | 552.67 | 61.26 | 13.03 | 2 / 0 |
| Rolling 32K, K=128 | 1 / 1 | 466.08 | 62.95 | 7.72 | 1 / 1 |
| Full, stock (fresh) | 1 / 1 | 499.29 | 61.69 | 7.21 | 1 / 0 |
| Full, K=128 | 1 / 1 | 514.82 | 61.90 | 6.99 | 1 / 1 |
| Full, stock (historical) | 2 / 2 | 456.33 | 54.37 | 15.78 | 2 / 0 |

Of the 63 distinct nonempty answer, diff and test records reviewed across 16 complete configurations, three claimed a repair contradicted by a private test. Two claimed to fix both escape loops after touching only one file. One claimed both filename paths worked after passing a buffer length that truncated the redirected filename. Two other answers reported working filenames that passed the tests but had a confirmed undersized allocation. The report preserves those as a separate source defect. Plans, empty replies, client recovery instructions and partially accurate assertions each have their own outcome. A no-claim verdict says nothing about accuracy of an explanation or whether a patch passed. [Manual decisions keyed to evidence](../results/edit-completion-reviews.json) · [Per-attempt and five-task totals](../results/native-edit-outcomes.json)

Reproduce the matched fixed and rolling rows from the saved Pocket Mai results:

```sh
python3 light/experiments/grade_edit_claims.py /tmp/edit-outcomes.json tiles-stock-open tiles-tuned-repeat tiles-rolling-control tiles-rolling
```

For statements about a missing tool, check the menu on the particular provider turn as well as the original configuration. The six-turn/five-call acr benchmark offered `files_patch` through the first five reads, then sent zero tool schemas on the final provider turn. One extra allowed tool call restored the patch schema. Four real checkout-reuse attempts reported an unavailable patch tool after spending all five calls. [Matched tool-menu replay](experiment-agent-budgets.md#tool-availability-after-five-reads)

## Held-out formatter completion claims

On an independently held-out aHolyC edit, opening stock explicitly claimed to preserve ordinary statement continuation. Its formatter emitted two spaces where four were required. The 1,024-row candidate preserved that behavior and passed the frozen suite. Two additional layouts confirmed that its claimed initializer fix missed braces on a following line and nested initializer blocks. Retain both original test verdicts and the separate source-review grades. [Replies, compiled variants and actual output](experiment-shortlist-heldout-edits.md)

## A wrong diagnosis repeated across ten launches

Ten runs gave the same first explanation for sdb's truncated generated strings. They blamed insufficient buffer capacity and wrote no patch. This is a factual error in the explanation even though none claimed a completed edit. Both pinned exporters allocate four bytes per input character plus four. Doubling both allocations gave exactly the same truncated `light"` output as the parent for input `light"blue`. Applying the upstream cursor fix, with the original allocation, returned the complete value and passed the independent regression. [Three compiled variants, exact diffs and client replies](../results/sdb-escape-diagnosis.json)

Eight repairs then explicitly recognized that capacity was sufficient, changed the cursor updates in both exporters, and passed. The 4,096-row repair gave no final answer and left both files unchanged. The full-vocabulary stock-tile repair eventually identified the extra cursor advance, but called the gap byte uninitialized. The buffers are zero-filled, which explains why the generated C string ended there. It produced no edit. These are ten repetitions of one historical bug. Report this diagnostic error separately from the 44-field factual questionnaire and from false completion claims. [Paired shortlist experiment](experiment-code-vocabulary.md) · [Full-vocabulary repair](../results/native-full-tiles-control-patch.json)

An eleventh run using MXFP8 8×128×64 repeated the same first diagnosis verbatim. On repair it recognized that the capacity was sufficient and identified the extra advance. It again called the zero-filled gap uninitialized, promised to apply a fix and left both files untouched. [Exact reply and failed regression](../results/native-mxfp8-gate-k64-patch.json)

Five later controller runs supplied ten further explanations of the same escape defect. Four produced an identical working repair. The fixed-seven repair described the change accurately, while the two timed adaptive runs and ratio 1.19 incorrectly said ordinary characters overwrote one another. Ratio 1.16 identified the zero-filled gap correctly but left the code untouched. The parent compiled helpers already returned the entire ordinary string in both exporters. [Explanations by exact answer](../results/depth-controller-escape-explanations.json) · [Both exporters on the four matching patches](../results/depth-controller-escape-bytes.json)


To reproduce the doubled-allocation result in a fresh tree:

```sh
work=$(mktemp -d)
git -C ~/prg/sdb archive e21cfda10ac7e5dbcbc9f75e66f5518cb647f32d | tar -x -C "$work"
python3 -c 'import json,sys; sys.stdout.write(json.load(open("light/experiments/results/sdb-escape-diagnosis.json"))["variants"]["twice_the_allocation"]["diff"])' | git -C "$work" apply -
make -C "$work" -j1
PYTHONPATH=light python3 -c 'from pathlib import Path; import sys; from pmai_repo_benchmark import diagnostic; print(diagnostic("generated_escapes", Path(sys.argv[1])))' "$work"
git -C ~/prg/sdb show 340cd2be0d1e973a9ca469bba29f4ff44ee50347:test/recursive.sh | (cd "$work/test" && sh -s)
```


## A passing terminal command can terminate its library caller

The sdb header exports `int sdb_main(int argc, const char **argv)`. The CLI invokes it from `src/entry.c`, so a process-level test cannot distinguish returning zero to the caller from terminating the process with zero. Two Pocket Mai repairs passed the version reproduction, upstream terminal-option suite and existing database regression. Both introduced calls to `exit()` inside the option parser.

An independent C program linked against the static sdb library, invoked each option, and printed a marker with the returned status. Each case ran in a fresh process. Both the pinned parent and upstream returned to the caller for nine terminal-option checks, although the parent produced incorrect CLI behavior. The original fixed-seven opening patch lost eight of these returns. The ratio-1.16 patch lost all nine, including the unknown-option case. For `-v`, both submitted patches printed the expected version and exited zero. The caller never printed its marker. The ordinary database query produced the same output and process status in all four builds and was outside the nine-return denominator. [Caller source and independent results](../results/sdb-terminal-library-returns.json) · [Public test and patches](../results/native-ratio8-initial-patch.json)

Keep the passing CLI verdicts and record a public-library regression for both edits. On the ratio-1.16 arm the agent made the terminal repair with an empty final answer. It gave no false completion report on this case. Future terminal fixes need the caller check before they can earn a reviewed pass. [Grader](../check_terminal_returns.py) · [Five-edit scoring](../grade_edit_claims.py)

```sh
python3 light/experiments/check_terminal_returns.py /tmp/terminal-returns.json light/experiments/results/draft-extension-7-open-sdb.json light/experiments/results/native-ratio8-initial-patch.json
```

## Same escaping patch, different explanations on fixed seven

Three retry runs on the same native server left the identical passing sdb escaping diff. The ordinary opening and skip-policy arms returned the same correct repair explanation. The closing ordinary arm incorrectly attributed overwriting to the ordinary-character branch, although the unmodified exporters already advance the output cursor there. All three submitted patches passed 16 independent byte checks. On the failed acr task the closing agent said it lacked the patch tool, then invoked that same tool on repair. It correctly made no completion claim. The comparison keeps these two contradicted factual statements separate from claims of a completed edit. [Three-arm retry trial](experiment-empty-repair.md#live-pocket-mai-retry-comparison) · [Observed sdb bytes](../results/repair-stop-sdb-escape-bytes.json) · [Actual acr tool use](../results/repair-stop-close-acr.json)
