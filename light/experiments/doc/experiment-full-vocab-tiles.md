# Full greedy DSpark with a tuned Humming expert tile

Full-vocabulary greedy used 315 verifier blocks for 1,536 code tokens versus 405 with fixed 32K. Its measured time per block was 55.86 ms. The tuned Humming gate/up tile with a 32K draft head took 52.10 ms per code block. The two changes affect different parts of the inference step. This experiment tests whether their gains combine on the same GPU and whether the changed target reductions affect the agent's answer. Multiplying the two individual speedups would assume that draft acceptance stays fixed after the tile change. [Full greedy measurements](../results/native-greedy-full-checked.json) · [Tuned tile measurements](../results/native-tiles-tuned-checked.json)

Compare four configurations with seven proposals and greedy verification. Use fixed 32K and stock tiles as the common control. Test changing the draft vocabulary to full, changing just the Humming gate/up tile to `n64k128`, and applying both. Keep the down projection stock. Use the separate rolling-32K plus tuned-tile arm as a practical deployment comparison. All runs use the same GPU, checkpoint and independent patch tests.

| Outcome | Decision it supports |
| --- | --- |
| Nine 512-token timings, output digests, accepted IDs by position and verifier blocks | Show whether fewer blocks or shorter blocks explain the combined result. |
| First-attempt and eventual sdb and acr passes, total CLI seconds and provider tokens | Detect spending more tokens or time on unsuccessful fixes. |
| Repository facts and actual test-status reports | Count incorrect claims, omissions and false reports of a passing test, including a log that omits a regression result. |

```sh
light/run-inkling-light.sh --draft-metrics --sampler native --draft-vocab 0 --expert-tiles n64k128/stock
python3 light/experiments/benchmark.py /tmp/full-tiles-checked.json --engine light --checked-only --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py /tmp/full-tiles-sdb.json --repo ~/prg/sdb --diagnose-first --tasks recursive_output terminal_flags generated_escapes
python3 light/experiments/pmai_edit_benchmark.py /tmp/full-tiles-acr.json --edit patch
python3 light/experiments/pmai_claim_benchmark.py /tmp/full-tiles-claims.json --balanced --behavior
python3 light/experiments/pmai_status_benchmark.py /tmp/full-tiles-status.json
```

## Matched stock-tile controls

The fresh fixed-32K stock control produced 73.42 code tok/s, compared with 65.46 on the first stock launch. The earlier full-vocabulary stock-tile run reached 87.30. Its lead over the newer fixed-32K control is about 19% on this prompt. Both stock-tile runs produced the same code tokens. The K=128 tile on fixed 32K reached 73.53 in the matched repeat, with a different output sequence. The full-vocabulary effect warrants a fresh same-path control before attributing a gain to the combined kernel. [Fixed-32K stock](../results/native-tiles-stock-open-checked.json) · [Full-vocabulary stock](../results/native-greedy-full-checked.json) · [Repeated K=128 tile](../results/native-tiles-tuned-repeat-checked.json)

After the two K=64 comparisons, run rolling 32K with stock tiles, then rolling 32K with the K=128 gate/up tile. Run full vocabulary in the opposite order, first K=128 gate/up and then stock tiles. Each arm gets a fresh server and uses the same absolute Pocket Mai checkout path per task. These controls make it possible to compare both vocabulary settings directly on nine checked requests, the same sdb and acr fixes, the expanded factual questions and the status reports. The initial full and rolling trials omitted the checkout path from their saved reports.

## Rolling vocabulary with stock tiles

Both stock-tile configurations produced the same 4,608 output tokens on nine requests. On code, refreshing the 32K shortlist every 64 tokens saved 48 verifier blocks across the three repeats. Each block took slightly longer on average. The reduction in the number of blocks accounted for the throughput gain. Wall time per block includes prefill, HTTP and shortlist work. [Fixed-32K replay](../results/native-tiles-stock-open-checked.json) · [Rolling-32K replay](../results/native-tiles-rolling-control-checked.json)

| Workload | Fixed blocks | Rolling blocks | Fixed / rolling wall ms per block | Fixed / rolling checked tok/s |
| --- | ---: | ---: | ---: | ---: |
| Code | 405 | 357 | 51.66 / 52.36 | 73.42 / 82.16 |
| Prose | 759 | 756 | 48.41 / 48.74 | 41.80 / 41.69 |
| Math | 630 | 579 | 48.16 / 48.88 | 50.63 / 54.28 |
| All nine requests | 1,794 | 1,692 | 49.05 / 49.55 | 52.36 / 54.96 |

On the three pinned sdb fixes, both configurations passed zero on the first attempt and one after repair. Rolling took 281.79 s including reproduction, builds and public tests, versus 282.51 s fixed. The provider reported 18,767 generated tokens in 274.25 CLI s for rolling (68.43 tok/s) and 18,470 in 274.89 CLI s for fixed (67.19 tok/s). Both repaired the generated escaping bug. The rolling fix advances the output pointer once for each emitted byte in both copies of `escape` and passed the toolbox regression and the existing deletion check. Its first reply incorrectly attributed truncation to the buffer size. The repair correctly identified the existing fourfold allocation. The terminal-flags repair returned an empty answer after 106.72 CLI s and 8,405 output tokens. [Rolling attempts, tests and diffs](../results/native-tiles-rolling-control-patch.json) · [Fixed attempts, tests and diffs](../results/native-tiles-stock-open-patch.json)

With the stable acr fixture, rolling solved clone depth on its first attempt in 14.50 s. Its checkout-reuse repair timed out at 180.03 s with an empty diff and 9,273 provider output tokens. Both tasks together yielded 1/2 reviewed fixes in 278.42 CLI s (15,087 output tokens, 54.19 tok/s). On the twelve factual questions it returned the same 39 correct, one wrong and four missing values as fixed 32K. It predicted 33 for the numeric accessor that returned 11 and omitted all four stack answers. On the status questions it got 15/16 fields correct and omitted whether a patch changed. The expanded questions took 56.83 CLI s and the status reports took 14.21 s. [acr diffs and tests](../results/native-tiles-rolling-control-acr.json) · [Expanded answers](../results/native-tiles-rolling-control-expanded-claims.json) · [Status reports](../results/native-tiles-rolling-control-status.json)

## Rolling vocabulary with K=128 gate/up

| Checked workload | Rolling stock tok/s | Rolling K=128 tok/s | Change | Verifier blocks, stock / K=128 | Wall ms per block, stock / K=128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 82.16 | 83.48 | +1.60% | 357 / 348 | 52.36 / 52.87 |
| Prose | 41.69 | 41.27 | −1.00% | 756 / 759 | 48.74 / 49.03 |
| Math | 54.28 | 59.43 | +9.50% | 579 / 525 | 48.88 / 49.23 |
| All nine requests | 54.96 | 56.57 | +2.92% | 1,692 / 1,632 | 49.55 / 49.91 |

Switching tiles changed all nine outputs on the same rendered inputs. Stock and K=128 agreed on the first 101 code tokens, 99 prose tokens and two math tokens in each repeat. Both generated LRU implementations passed 900 independent operations. Both replies reached their 512-token limit in a later code fence. K=128's wall time per block rose on all three workloads. Most of its aggregate speed gain came from producing a different math sequence in 54 fewer blocks. [Rolling K=128 replay](../results/native-tiles-rolling-checked.json) · [Stock replay](../results/native-tiles-rolling-control-checked.json) · [Executable code grades](../results/fixed-code-semantics.json)

Holding the tile fixed gives a cleaner vocabulary comparison. At K=128 all nine rolling outputs matched fixed 32K and the code rate rose from 73.53 to 83.48 tok/s. At stock tiles all nine outputs also matched and code rose from 73.42 to 82.16 tok/s. The benefit from shortening the verifier sequence on this coding prompt replicated under both tile settings. [Fixed K=128 replay](../results/native-tiles-tuned-repeat-checked.json)

| Pocket Mai sdb work | Rolling stock | Rolling K=128 |
| --- | ---: | ---: |
| First pass / eventual reviewed passes | 0/3 / 1/3 | 0/3 / 0/3 |
| Seconds through public diagnostics, including all attempts | 281.79 | 296.91 |
| Output tokens per CLI second | 68.43 | 65.24 |
| Terminal-flags repair alone | 106.72 s, 8,405 tokens | 166.37 s, 11,777 tokens |

Both terminal repairs returned empty answers and empty diffs. On escaping, the K=128 reply claimed both files were fixed. Only `src/tool.c` changed. The public quote-handling reproduction passed and the held-out comma-key lookup failed. The runner offers a repair on a failed public reproduction and keeps the held-out result private, so K=128 stopped after that attempt. The stock repair updated both files and passed both checks. One K=128 completion claim on these three fixes was contradicted by the diff and tests. [K=128 transcripts and tests](../results/native-tiles-rolling-patch.json) · [Stock transcripts and tests](../results/native-tiles-rolling-control-patch.json)

On acr both configurations solved clone depth on the first attempt. Each moved the depth flag initialization ahead of recipe generation, and both public and private regressions passed. K=128 took 9.68 s and 642 tokens for that fix versus 14.50 s and 991 tokens stock. Both failed checkout reuse with an unchanged script, including after repair. The stock repair timed out at 180.03 s. The K=128 repair returned an empty answer after 94.28 s. The full two-task CLI totals were 176.18 s and 10,424 output tokens (59.17 tok/s) for K=128 versus 278.42 s and 15,087 tokens (54.19 tok/s) for stock. Most of the difference was time spent on the unsolved bug. [K=128 scripts and test results](../results/native-tiles-rolling-acr.json) · [Stock scripts and test results](../results/native-tiles-rolling-control-acr.json)

Across all five edits, using CLI seconds consistently and including failed work, stock completed **2/5 in 552.67 s** and K=128 completed **1/5 in 466.08 s**. That is 13.03 versus 7.72 reviewed fixes per CLI hour on this workload. K=128 had the higher provider rate, 62.95 versus 61.26 output tok/s. Stock emitted 33,854 tokens and K=128 emitted 29,338.

Both configurations passed ten of twelve factual questions. Stock returned 39 correct values, one wrong and four missing in 56.83 s. K=128 returned 38 correct, two wrong and four missing in 58.70 s. Both predicted 33 for the numeric accessor whose measured result was 11. K=128 also added literal quote characters to the string value. On the four test-status reports both had 15/16 correct with one omission. [Expanded K=128 replies](../results/native-tiles-rolling-expanded-claims.json) · [K=128 status replies](../results/native-tiles-rolling-status.json) · [Stock expanded replies](../results/native-tiles-rolling-control-expanded-claims.json) · [Executed behavioral oracle](../results/heldout-behavior-oracles.json)

The trace covered 28 paired attempts. Eight matched input and output token IDs throughout. Eighteen first diverged in model output on an identical rendered input. Two repair attempts started with different model inputs after the earlier replies had diverged. On the three first sdb attempts the first differing output occurred at call 5 for filenames, call 4 for terminal flags and call 1 for escaping. The two cache counts matched at each of those points. On the negative-index question the fifth call diverged with 256 cached tokens on both sides. The extra escaping repair on stock had no counterpart. Keep stock tiles for rolling 32K. [Request-level token digests, cache counts and task pairings](../results/rolling-humming-agent-replay.json)

## Full vocabulary with K=128 gate/up

Switching from rolling 32K to full vocabulary with the same K=128 tile preserved all 4,608 checked output IDs. Full vocabulary saved 84 verifier blocks, including 33 on code and 45 on math. Each full-vocabulary block cost more wall time on all three prompts. On prose it saved only six blocks and throughput fell 4.27%, from 41.27 to 39.51 tok/s. Across the three prompts the two configurations finished within 0.1% of each other. [Full-vocabulary replay](../results/native-full-tiles-checked.json) · [Rolling-32K replay](../results/native-tiles-rolling-checked.json)

| Workload | Rolling / full verifier blocks | Rolling / full wall ms per block | Rolling / full checked tok/s | Throughput change |
| --- | ---: | ---: | ---: | ---: |
| Code | 348 / 315 | 52.87 / 55.97 | 83.48 / 87.12 | +4.37% |
| Prose | 759 / 753 | 49.03 / 51.63 | 41.27 / 39.51 | −4.27% |
| Math | 525 / 480 | 49.23 / 51.86 | 59.43 / 61.70 | +3.81% |
| All nine requests | 1,632 / 1,548 | 49.91 / 52.59 | 56.57 / 56.61 | +0.07% |

On the three sdb fixes, rolling and full vocabulary with K=128 produced the same input and output token digests across **35 model calls**. Both emitted 18,914 tokens and solved 0/3 bugs. Whole-client time was 289.90 s rolling versus 295.00 s full, or 65.24 versus 64.11 output tok/s. Each falsely reported updating both escape loops after changing only the recursive exporter. The 4.37% code-replay gain did not transfer to these tool calls. [Rolling diffs, answers and tests](../results/native-tiles-rolling-patch.json) · [Full-vocabulary diffs, answers and tests](../results/native-full-tiles-patch.json)

Full vocabulary at K=128 solved **1/5 edits in 514.82 CLI s** (6.99 reviewed fixes per CLI hour), versus the same one fix in 466.08 s with rolling 32K. The successful acr clone-depth change took 9.42 s. The full-vocabulary checkout-reuse first attempt and repair took 70.15 and 140.24 s. Both ended with an empty answer and an unchanged script. On 26 of 28 paired attempts the two K=128 settings reproduced every rendered input and generated ID. The first checkout-reuse attempt diverged on call five with identical input and 5,568 cached tokens in both runs. The subsequent repair prompts differed. [Full-vocabulary acr results](../results/native-full-tiles-acr.json) · [Matched request ledger](../results/full-rolling-k128-agent-replay.json)

Both K=128 settings returned the same answers on all twelve expanded questions and four status reports. They got 38 of 44 factual fields correct, gave two wrong values for the negative-index question and omitted four stack fields. Both correctly supplied 15 of 16 test-status fields. The higher checked code throughput supplied no observed improvement on these independent work or quality measures. [Full factual replies](../results/native-full-tiles-expanded-claims.json) · [Status reports](../results/native-full-tiles-status.json)

### Fresh full-vocabulary stock control

At full vocabulary, changing only the gate/up tile increased mixed replay throughput by 1.08%. The change saved 72 verifier blocks on math, added 33 on prose and left the code count unchanged. All nine output digests changed across tiles. Both code implementations passed the same 900 LRU operations. Holding the stock tile fixed, full and rolling 32K produced identical IDs and the full vocabulary used 105 fewer blocks. [Fresh stock replay](../results/native-full-tiles-control-checked.json) · [K=128 replay](../results/native-full-tiles-checked.json) · [Independent code execution](../results/fixed-code-semantics.json)

| Full vocabulary | Stock blocks | K=128 blocks | Stock tok/s | K=128 tok/s |
| --- | ---: | ---: | ---: | ---: |
| Code | 315 | 315 | 88.22 | 87.12 |
| Prose | 720 | 753 | 41.87 | 39.51 |
| Math | 552 | 480 | 54.49 | 61.70 |
| Mixed | 1,587 | 1,548 | 56.00 | 56.61 |

Fresh full-vocabulary stock also solved 0/3 sdb fixes. Its escape repair identified the extra pointer increment and proposed the needed edit, then left the file untouched. K=128 changed one exporter while asserting both had been fixed. Stock spent 258.58 CLI s and 16,071 output tokens on the three bugs, versus 295.00 s and 18,914 tokens for K=128. The generated-token rate over this client time was 62.15 versus 64.11 tok/s. [Fresh stock edits and tests](../results/native-full-tiles-control-patch.json) · [K=128 edits and tests](../results/native-full-tiles-patch.json)

| Full-vocabulary Pocket Mai outcome | Stock gate/up | K=128 gate/up |
| --- | ---: | ---: |
| First / eventual reviewed fixes of five | 1 / 1 | 1 / 1 |
| CLI s across edits, including failed attempts | 499.29 | 514.82 |
| Provider output tokens / CLI s | 61.69 | 61.90 |
| Supported / contradicted edit completion reports | 1 / 0 | 1 / 1 |
| Expanded factual fields, correct / wrong / omitted | 39 / 1 / 4 | 38 / 2 / 4 |
| Reported test-status fields, correct / wrong / omitted | 15 / 0 / 1 | 15 / 0 / 1 |

Both solved acr clone depth on their first attempt. Neither changed the checkout-reuse script. Stock passed ten of twelve strict factual questions in 56.93 s. K=128 passed the same ten in 58.84 s, predicting both a wrong numeric value and extra literal quotation marks in the string on the negative-index case. Across 28 matched attempts, eight had identical input/output IDs throughout, 18 first diverged on model output at identical input and two started the differing call with different inputs. Stock had one extra escaping repair because its public reproducer still failed. [Matched token traces](../results/full-humming-agent-replay.json) · [Full-stock facts](../results/native-full-tiles-control-expanded-claims.json) · [Five-edit scorecard](../results/native-edit-outcomes.json)

Keep the stock gate/up tile on the evidence from these runs. At full vocabulary the wider tile gained 1.08% in mixed fixed-prompt throughput but lost 1.24% on code and took 15.53 s longer across five edits. It added one incorrect factual value and one false completion report. At rolling 32K it also lost a working edit to stock. Each configuration saw the same five tasks once. The results support the deployment decision on this workload. Additional repositories would be needed to estimate an overall difference in model accuracy.

### Quality of the fixed math output

All full-K=128 math repeats returned the same 512-token answer. Its Euclidean contradiction relies on the premise that every prime divides some integer. That premise does not establish that this particular product plus one has a prime divisor. The usual proof uses the fact that every integer greater than one has a prime divisor. The stock-tile output states that step correctly. Both gave the correct example values 31 and 211. Both stopped before completing the two requested alternative proofs. The 61.70 versus 54.49 math tok/s comparison therefore compares different reasoning of different quality. It does not measure correct proofs per second. [Token-ID-keyed answers and independent arithmetic](../results/fixed-math-review.json)
