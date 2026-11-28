# Reviewing a Pocket Mai edit before claiming success

Six of 20 test-passing Pocket Mai edits to the historical sdb recursive-filename bug allocated one byte too few for the generated C filename. This changes how we interpret the gate/up Humming result. Two of its three sdb fixes passed the functional tests. Only the escaping fix also survived the filename capacity check, leaving one of three. The opening fixed-seven control retained its one passing fix. [Reviewed patch hashes and individual reasons](../results/recursive-filename-capacity-review.json) · [Humming patches and tests](../results/native-tiles-tuned-patch.json) · [Fixed-seven patches and tests](../results/native-fixed32-patch.json)

## What the tests and review cover

The public diagnostic checked output filenames. The upstream regression generated the files with and without an output directory, compiled the C file, queried its result and checked the database. The pinned implementation delegates the allocation size to its allocator. A C string containing the filename stem followed by `.c` needs three more bytes than the stem, including the terminator. The new review checked this invariant in each distinct test-passing recursive-filename diff available at the time of review. All 18 unique diffs applied cleanly to the same historical parent. Three runs submitted the same diff. The scope is the capacity of the resulting filename on successful allocation. Other properties of these edits and patches for other tasks require their own checks. [Upstream regression and on-disk diffs](../results/native-rolling64-pinned-fused-patch.json) · [Review evidence](../results/recursive-filename-capacity-review.json)

| Configuration with a confirmed sizing defect | Originally test-passing sdb tasks | After filename capacity review |
| --- | ---: | ---: |
| [Six proposals, prefix comparison](../results/draft-depth-6-sdb.json) | 1/2 | 0/2 |
| [Single-case selection audit](../results/selection-sdb-audit.json) | 1/1 | 0/1 |
| [Fixed four, native-policy comparison](../results/native-fixed4-patch.json) | 1/3 | 0/3 |
| [Humming gate/up, stock down](../results/native-tiles-tuned-patch.json) | 2/3 | 1/3 |
| [Probabilistic draft backend, temperature zero](../results/native-prob-full-patch.json) | 2/3 | 1/3 |
| [Fused rows with pinned indices](../results/native-rolling64-pinned-fused-patch.json) | 2/3 | 1/3 |

Three of these six allocated the stem plus two and then wrote the terminator as a third byte. Three shrank an existing buffer to that same size before appending the suffix. Some generated comments explicitly said the terminator was covered. The historical functional tests passed in all six runs. The separate test-report audit counts what a model said about its test results. An accurate report of a passing test can accompany a defective patch. New successful filename diffs stay pending in the reviewed column until someone inspects them. [Review, including the 14 adequate-capacity occurrences](../results/recursive-filename-capacity-review.json) · [Claim audit](experiment-claim-audit.md)

The archived tool transcripts identify a successful final edit and subsequent reads for eight of the 20 occurrences. Seven had no later successful file or line-range read of the target. Three of those seven had the sizing defect. The eighth did reread the target and also had the defect. Its old transcript retained the path but omitted the line arguments. The other twelve runs lack the tool-result details needed for this check. This motivates testing guided review alongside simple readback. [Example of a read after a defective edit](../results/native-prob-full-patch.json)

## Real-agent comparison

The stock seven-proposal Humming control supplies the opening run. Its default prompt requests an edit and provides the public reproduction. On the same live server, ask Pocket Mai to read its changed lines from disk and correct any mistakes. The tuned prompt also directs its attention to sizes, boundaries, return values and changed paths. Finish with the original instructions. The wording applies to all cases. It gives no expected filename, correct buffer size or upstream patch. Keep the checkout path, output budget, turn and tool limits, and single diagnostic repair fixed. The controls and candidates run sequentially on the same warm server.

The tuning task is the recursive-filename bug. Carry both prompts to the held-out generated-escaping fix and the acr shallow-clone-depth fix. Record first and eventual functional passes, the separate filename review, seconds including failed work, provider output tokens per CLI second and unsupported statements about completion. The tool transcript can tell us whether a successful edit was followed by a read of the affected file. A read alone cannot establish that the agent noticed an error. The comparison below used the same server after the fresh stock control. [sdb harness](../pmai_repo_benchmark.py) · [acr harness](../pmai_edit_benchmark.py)

```sh
python3 light/experiments/pmai_repo_benchmark.py /tmp/review-readback-sdb.json --repo ~/prg/sdb --diagnose-first --workspace-root /tmp/light-readback-cases --patch-review readback --tasks recursive_output generated_escapes
python3 light/experiments/pmai_edit_benchmark.py /tmp/review-readback-acr.json --edit patch --workspace-root /tmp/light-readback-cases --patch-review readback --tasks depth_flags
```

Run each harness in the order `none`, `readback`, `contracts`, `none`, preserving separate reports. The original stock control also ran additional tasks. The comparison uses only the named cases from it.

### Opening stock and first readback results

The ordinary stock client failed the recursive filename task in 33.52 s. With readback requested, the first attempt also failed. The repair passed the public check, the upstream regression and the existing delkey test. After its successful patch call, Pocket Mai actually reread lines 358–410 of the edited file and accurately explained the filename buffer size. Its new allocation can hold the shortened path and its terminator.

The same patch introduces a second cleanup of the same pointer if the directory-prefixed database-path allocation fails. The pinned heap helper receives the pointer by value and releases the allocation. The ordinary success-path tests passed. Count this as a functional and filename-size pass **and a failure after source review**. The first 20 historical filename results in the earlier table remain a separate cohort. [Readback transcript, exact patch and test exits](../results/patch-review-readback-sdb.json) · [Source review keyed by diff hash](../results/recursive-filename-capacity-review.json) · [Stock control](../results/native-tiles-stock-open-patch.json)

## Matched results across sdb and acr

These are 12 actual Pocket Mai tasks on one stock-seven server. The tuning bug was recursive filename construction. The two transfer tasks were generated escaping and acr clone depth. Every arm used the same absolute paths and one permitted diagnostic repair. The elapsed column sums CLI seconds on all three tasks, including failed attempts. The sdb-specific wall times in the raw report also include the initial diagnostic and visible recheck. A requested reread counts once per edited attempt. The range column requires a later successful read of the affected file whose requested range intersects a line added in the submitted diff.

| Prompt | First / eventual test passes out of 3 | After source review | CLI s | Output tok/s | Reread file / included an added line, out of 3 edited attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opening ordinary prompt | 1 / 2 | 2 | 138.92 | 65.13 | 2 / 1 |
| Read back the changed lines | 1 / 2 | 1 | 128.23 | 69.71 | 2 / 2 |
| Read back and check sizes, boundaries and return values | 2 / 2 | 2 | 105.16 | 65.77 | 3 / 2 |
| Closing ordinary prompt | 2 / 3 | 2 | 110.78 | 69.38 | 0 / 0 |

The closing ordinary prompt passed all three functional tests. Its recursive repair resized the filename to the stem length plus two, one byte short for the terminated suffix. It also lost the original pointer if resizing failed. Across the four arms, none delivered a recursive patch that passed both the project tests and the source review. The focused review was fastest and tied both ordinary controls on reviewed passes. The gap to the closing control was 5.63 s over three tasks. Keep ordinary prompting as the default. [Combined grades, time and tool calls](../results/patch-review-comparison.json) · [Closing sdb edits](../results/patch-review-close-sdb.json) · [Source review keyed by diff](../results/recursive-filename-capacity-review.json)

The focused client solved generated escaping on its first attempt in 30.67 s including the diagnostic and check. It read the modified escape loop and then suggested it still needed another increment in the replacement branch. The pinned recursive exporter passes zero as the replacement character on all four calls. That branch cannot run inside its nonempty-character loop. The CLI exporter that passes a comma already advances in that branch. The independent compile-and-query checks passed. On the filename task the same client reread lines 1–30, while the change was in the function around line 358, and produced `palette..c`. Counting any read of the file would overstate compliance with the instruction. The generic readback prompt instead patched only one of the two escape implementations, passing the visible reproduction and failing the upstream comma-key check. [Focused sdb replies and tests](../results/patch-review-contracts-sdb.json) · [Generic readback replies](../results/patch-review-readback-sdb.json)

All four arms solved acr clone depth on the first attempt, taking 14.91, 10.36, 13.63 and 13.88 CLI seconds in run order. Both prompted clients actually read the edited script afterward. The transcripts support their completion claims. No arm claimed to have personally run the external tests. [Opening acr](../results/native-tiles-stock-open-acr.json) · [Readback](../results/patch-review-readback-acr.json) · [Focused](../results/patch-review-contracts-acr.json) · [Closing](../results/patch-review-close-acr.json)

```sh
python3 light/experiments/grade_patch_readbacks.py /tmp/patch-review-comparison.json
```
