# Asynchronous upload of rolling shortlist indices

On the interval-128 run, 27 updates changed 483 rows during 4,608 verified tokens. **1.343 of 1.352 seconds** inside the refresh observer elapsed while creating and uploading the two index tensors. Dispatching the six row copies and updating the ID map took **0.0059 seconds** of host time. The upload measurement includes waiting behind earlier GPU work. Moving that wait elsewhere could leave the response time unchanged. [Per-prompt timing counters](../results/native-rolling128-checked.json) · [Isolated row-copy timings](../results/rolling-vocab-row-gpu-first.json)

The same timing pattern occurred on actual Pocket Mai edits. Across the three sdb fixes, 171 refreshes changed 1,071 rows. Index creation and upload accumulated 9.20 s of the 9.26 s observer time, and row dispatch accumulated 0.035 s. The full tasks took 377.58 s including the initial reproduction and failed attempts. [Live Pocket Mai counters and outcomes](../results/native-rolling128-patch.json)

The candidate packs slot numbers and token IDs into a single pinned CPU tensor. It queues one asynchronous transfer on the same CUDA stream that consumes the indices. The row-copy implementation and shortlist selection can remain stock. PyTorch manages the pinned allocation until the transfer finishes. The experiment also crosses this upload with the selected fused row kernel to measure the two changes separately. [Update implementation](../../verified_vocab.py)

Before running clients, replay the CUDA graph across insertions, evictions and prompt changes. Queue 64 different replacement sets without host synchronization, take a snapshot of each graph output and check every row of all six packed tensors and the ID map. Then compare pageable and pinned uploads with the same 64-token refresh interval across the nine fixed prompts, real sdb and acr patches, source questions and test-status reports. Record response time, output tokens, independently passing edits, contradicted claims and time spent uploading indices. A shorter host timer is sufficient evidence only for a shorter host wait.

```sh
python3 light/experiments/check_verified_vocab.py --refresh-upload pinned --refresh-kernel torch
light/run-inkling-light.sh --sampler native --draft-metrics --draft-vocab-refresh 64 --refresh-upload pinned
python3 light/experiments/benchmark.py /tmp/pinned-checked.json --engine light --checked-only --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py /tmp/pinned-sdb.json --repo ~/prg/sdb --diagnose-first --tasks recursive_output terminal_flags generated_escapes
python3 light/experiments/pmai_edit_benchmark.py /tmp/pinned-acr.json --edit patch
python3 light/experiments/pmai_claim_benchmark.py /tmp/pinned-facts.json --balanced --behavior
python3 light/experiments/pmai_status_benchmark.py /tmp/pinned-status.json
```

## Thor graph replay

PyTorch, fused-128 and fused-256 each passed all 64 queued snapshots using pinned uploads. The test checked the token-ID mapping and all six packed tensors. Their storage addresses stayed fixed across replay and the original rows were restored. These are correctness results for the upload. The 64-token synchronous repeat and pinned Pocket Mai runs will measure service time and independently passing edits. [PyTorch](../results/rolling-pinned-torch-graph.json) · [Fused-128](../results/rolling-pinned-fused128-graph.json) · [Fused-256](../results/rolling-pinned-fused256-graph.json)

At interval 64 the synchronous repeat delivered 54.68 checked tok/s, compared with 55.16 on the first run. Both completed 4,608 tokens with the same nine digests, 1,692 verifier blocks and 975 row replacements across 63 refreshes. Index creation and upload occupied 3.094 s of the repeat's 3.115 s refresh time. Row dispatch took 0.013 s. The full nine requests took 84.28 s. This is the matched reference for the pinned run. [First synchronous run](../results/native-rolling64-checked.json) · [Synchronous repeat](../results/native-rolling64-repeat-checked.json)

## Matched fixed-prompt result

| Upload at interval 64 | Host time building and sending indices | Total refresh observer | Wall time for 4,608 tokens | Checked tok/s |
| --- | ---: | ---: | ---: | ---: |
| Synchronous | 3.09422 s | 3.11524 s | 84.2754 s | 54.6779 |
| Pinned, asynchronous | 0.00577 s | 0.02687 s | 84.2787 s | 54.6758 |

The 63 refreshes replaced the same 975 rows and the target verified 1,692 blocks in each run. All nine output digests matched. The pinned transfer removed about 3.09 seconds of host waiting. The full replay finished within 0.004 seconds of its control. Code ran at 82.05 versus 81.57 tok/s, prose at 41.42 versus 41.50, and math at 53.94 versus 54.02. Moving the synchronization off the upload did not improve aggregate throughput in this single-client replay. The live patch and factual comparisons measure the effect with real tool turns. [Pinned replay](../results/native-rolling64-pinned-checked.json) · [Synchronous replay](../results/native-rolling64-repeat-checked.json)


## Pocket Mai edits on sdb

| Interval-64 upload | Recursive output | Terminal flags | Generated escapes | Passes after repair | Total task time | Output tokens per CLI second |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Synchronous, first run | First attempt | Failed | Repair | 2/3 | 180.16 s | 62.01 |
| Synchronous, fresh run | Failed | Failed | Repair | 1/3 | 351.26 s | 65.27 |
| Pinned | First attempt | Failed | Repair | 2/3 | 302.06 s | 64.07 |

The pinned run spent 24.07 s on recursive output, 206.59 s on terminal flags and 71.39 s on escaping, including the public reproduction and failed attempts. Its only explicit success report described the recursive fix and the tests supported it. The escaping edit also passed on disk, although its final text still discussed checking the parser. The fresh synchronous control incorrectly claimed both recursive paths were fixed. All three configurations passed the four short factual questions. Earlier controls span both the same patch count as pinned and a lower count. The three sdb tasks give no stable end-to-end improvement to attribute to the upload. [Pinned patches](../results/native-rolling64-pinned-patch.json) · [Fresh synchronous patches](../results/native-rolling64-repeat-patch.json) · [First synchronous patches](../results/native-rolling64-patch.json) · [Short factual answers](../results/native-rolling64-pinned-claims.json)

The pinned sdb index timer accumulated 0.0224 s across 270 refreshes and 1,481 rows. The fresh synchronous run accumulated 15.2106 s across 325 refreshes and 1,696 rows. The CLI conversations generated different amounts of work. A low-priority single-CPU repeat of the factual reference build ran during part of the pinned terminal-flags case, after the fixed-length replay. [Per-task counters](../results/native-rolling64-pinned-patch.json) · [Matched replay and task totals](../results/native-full-policy-comparison.json)

## Held-out fixes and factual answers

| Real Pocket Mai workload | Synchronous repeat | Pinned upload |
| --- | --- | --- |
| Two acr fixes | 1/2 in 144.57 CLI s, 59.35 output tok/s | 1/2 in 170.97 CLI s, 48.64 output tok/s |
| Twelve factual questions | 10/12 exact replies in 69.07 s. 40 correct fields, 0 wrong, 4 omitted. | 10/12 exact replies in 66.94 s. 38 correct fields, 2 wrong, 4 omitted. |
| Four patch-status reports | 3/4 in 19.39 s. 15 correct fields, 0 wrong, 1 omitted. | 3/4 in 16.53 s. 15 correct fields, 0 wrong, 1 omitted. |

Both launches solved clone-depth on the first attempt and failed checkout reuse twice. Including the public reproduction and measured public and hidden test commands, the sum of CLI and test times was 147.01 s synchronous and 173.72 s pinned. The pinned negative-index answer added literal quote marks to the returned string and predicted 0 for a numeric accessor that returned 11. The synchronous reply gave all four correct values after a prose explanation. Both omitted the stack answer and the same working-tree status field. [Pinned acr](../results/native-rolling64-pinned-acr.json) · [Pinned facts](../results/native-rolling64-pinned-expanded-claims.json) · [Pinned status](../results/native-rolling64-pinned-status.json) · [Paired results](../results/native-full-policy-comparison.json)

**Keep pinned upload opt-in.** The isolated upload removed a host synchronization, but the fixed-length speed was flat, the two repositories moved in different directions, and there is no observed reduction in factual errors. Keep the separately tuned fused row experiment to test whether changing the GPU work yields an end-to-end gain.

With fused-256 row copies, pinned upload completed the nine-request replay in 83.60 s at 55.12 checked tok/s. The two stock-row synchronous launches spanned 54.68–55.16. All nine outputs matched. The combined trial completed 2/3 sdb functional fixes in 290.47 s, retaining 1/3 after the filename check, and 1/2 acr fixes in 211.67 s. [Four-way timing comparison](experiment-shortlist-row-kernel.md#single-client-checked-replay)
