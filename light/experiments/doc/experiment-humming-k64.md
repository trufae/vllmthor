# Humming tiles that retain the stock K reduction width

The faster 8×64×128 gate/up tile changed all nine checked completions. Comparing the saved token IDs shows how early the difference appears. Each prompt was replayed three times. For each of these settings the repeats of a given prompt produced the same digest. [Stock IDs](../results/native-fixed32-checked.json) · [Common-tile IDs](../results/native-tiles-initial-checked.json) · [Tuned gate/up IDs](../results/native-tiles-tuned-checked.json)

| 512-token output | Common 8×128×128, matching initial tokens | Gate/up 8×64×128, matching initial tokens |
| --- | ---: | ---: |
| Code | 101 | 101 |
| Prose | 93 | 99 |
| Math | 54 | 2 |

An 8×128×64 alternative changes the size of the output tile and retains the stock reduction width of 64. On the first measured NVFP4 layer, its BF16 results matched stock element for element for both projections under both routing distributions. On the broad routing case it cut gate/up time from 858.51 to 845.27 µs and down time from 402.49 to 396.00 µs. On the narrow case, those times rose from 258.48 to 259.12 µs and from 148.89 to 152.02 µs. This makes the end-to-end result sensitive to which experts real tasks select. Equality on these four layer checks also leaves open whether all target token sequences will match. [Per-shape measurements](../results/sm110-expert-tiles.json) · [Implementation](../runtime/kernels/expert_tiles.py)

## Scheduled Pocket Mai comparison

Compare a fresh stock seven-proposal run, the 8×128×64 tile on gate/up only, and the same tile on both projections. The existing 8×64×128 gate/up repeat measures the cost and benefit of allowing the wider reduction. Use fixed 32K for the direct comparisons. Run the K=128 gate/up repeat and both K=64 tiles before combining tile changes with rolling or full vocabulary. The closing fixed-seven run repeats the stock settings. Recreate each case at the same absolute path across these launches. Run with an otherwise idle Thor. Measure nine checked completions, three sdb fixes, two acr fixes, twelve factual questions and four status questions. Count first-pass and eventual fixes, missing fields, wrong answers and failed-run time. Compare the actual output token IDs before interpreting a throughput difference.

```sh
light/run-inkling-light.sh --sampler native --draft-metrics --expert-tiles n128k64/stock
python3 light/experiments/benchmark.py /tmp/k64-checked.json --engine light --checked-only --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py /tmp/k64-sdb.json --workspace-root /tmp/light-k64-workspaces --repo ~/prg/sdb --diagnose-first --tasks recursive_output terminal_flags generated_escapes
python3 light/experiments/pmai_edit_benchmark.py /tmp/k64-acr.json --workspace-root /tmp/light-k64-workspaces --edit patch
python3 light/experiments/pmai_claim_benchmark.py /tmp/k64-api.json --workspace-root /tmp/light-k64-workspaces
python3 light/experiments/pmai_claim_benchmark.py /tmp/k64-facts.json --workspace-root /tmp/light-k64-workspaces --balanced --behavior
python3 light/experiments/pmai_status_benchmark.py /tmp/k64-status.json --workspace-root /tmp/light-k64-workspaces
```

For the tuned setting use `--expert-tiles n128k64/n128k64`. For both controls use `stock/stock`. Save separate outputs for each launch.

The opening stock replay for this series reached 52.36 checked tok/s, up from the earlier 50.35. All nine digests and all three per-prompt verification block counts matched the earlier stock run. On code, the new stock rate is 73.42 tok/s versus 73.89 on the first K=128 gate/up run. This establishes how much of the original apparent advantage can occur between stock launches. [Repeated stock requests](../results/native-tiles-stock-open-checked.json) · [Per-prompt comparison](experiment-humming-tiles.md#repeated-stock-control)

The K=128 repeat subsequently reached 53.29 checked tok/s. Code throughput differed from paired stock by only 0.15%, while math gained 8.36% with a different token sequence. K=64 now tests whether changing the output tile can improve timing on the same generated work. [Repeated K=128 comparison](experiment-humming-tiles.md#repeated-k128-gateup-tile)

## K=64 on gate/up only

All nine 512-token completions matched stock, as did the acceptance counts at each of the seven proposal positions. The gate-only tile preserved the generated work on these inputs and took slightly longer in each workload. Its broad-routing layer-level gain did not translate into faster checked inference. [Stock measurements](../results/native-tiles-stock-open-checked.json) · [Gate-only measurements](../results/native-tiles-k64-gate-checked.json)

| Checked workload | Stock tok/s | K=64 gate/up tok/s | Change | Verifier blocks in each arm |
| --- | ---: | ---: | ---: | ---: |
| Code | 73.42 | 72.58 | −1.15% | 405 |
| Prose | 41.80 | 41.68 | −0.28% | 759 |
| Math | 50.63 | 50.48 | −0.29% | 630 |
| All 4,608 tokens | 52.36 | 52.10 | −0.49% | 1,794 |

On three sdb bugs, stock and K=64 gate/up each passed 0/3 on the first attempt and 1/3 after repair. Both fixed generated escaping. Both missed the recursive filename and terminal flags. Each used 18,470 provider output tokens in 41 requests. The three tasks took 282.51 s on stock and 282.62 s on K=64 including builds and public diagnostics. Client-only rates were 67.19 and 67.16 provider tok/s. Reading all six final answers showed the same incorrect initial explanation about the escape buffer, then the same passing repair. The repair was the only explicit completion claim and the independent tests confirmed it. [Gate-only edits, answers and tests](../results/native-tiles-k64-gate-patch.json) · [Stock edits and tests](../results/native-tiles-stock-open-patch.json)

On acr both solved clone depth with the same patch, on their first attempt, in 14.91 s stock and 14.53 s K=64. With the Git fixture date pinned, the first checkout-reuse attempt also matched in prompt, visible response, tool evidence and per-call counts. It took 86.42 versus 86.50 s. The new reproducible repair diagnostic changed that prompt. K=64 then spent 134.58 s, edited the script and still failed both tests. Stock spent 173.08 s without an edit. Both repairs returned an empty answer. The repair accounts for almost all of the difference in total acr CLI time, 274.41 versus 235.61 s. [K=64 acr results](../results/native-tiles-k64-gate-acr.json) · [Historical stock results](../results/native-tiles-stock-open-acr.json) · [Diagnostic comparison](experiment-pmai-workspace.md#reproducible-acr-diagnostics)

Both configurations passed **10/12 expanded factual questions**. Each gave 39 correct fields, one wrong value and four omissions in 57.65 s stock and 56.25 s K=64. Both predicted 33 for the numeric accessor that returned 11 and requested more source for all four stack fields. Both returned 14/14 declaration fields and 15/16 test-status fields. The missing status field was whether the recursive repair changed the working tree. [Factual answers](../results/native-tiles-k64-gate-expanded-claims.json) · [Declarations](../results/native-tiles-k64-gate-claims.json) · [Status reports](../results/native-tiles-k64-gate-status.json)

Across both repositories and the three question suites, **28 of 29 attempts** matched stock on user prompt, visible answer, recorded tool evidence, submitted diff where applicable, and the per-call input, cached, output and reasoning token counts. These were 126 provider calls and 29,945 output tokens in each arm. Total CLI time was 469.69 s stock and 466.92 s K=64 (63.75 and 64.13 provider tok/s). The sole unmatched attempt was checkout-reuse repair. Only the fixed replay stores complete output IDs. On this sample the gate-only tile preserved the observed coding quality, with elapsed time within 1% in both replay and matched real-client work. Keep stock gate/up as the default. [Request-level comparison](../results/humming-k64-gate-agent-replay.json)

## K=64 on both projections

With both gate/up and down set to 8×128×64, all nine 512-token outputs still matched stock. Each workload used the same verifier block counts as stock, 405 for code, 759 for prose and 630 for math. Throughput fell on all three. Across all requests the rate was **51.81 checked tok/s**, compared with 52.10 for gate/up alone and 52.36 for stock. Code ran at 72.21 tok/s (−1.65% vs stock), prose at 41.44 (−0.86%) and math at 50.18 (−0.88%). Both K=64 launches reported the same 1.575 GHz GPU and 4.266 GHz memory clocks at the request boundaries. The full-client comparison follows the checked replay on the same server. [Two-projection measurements](../results/native-tiles-k64-both-checked.json)

All three configurations submitted the same six sdb answers and diffs. The successful escaping patch took 95.61 s on stock, 95.75 s with K=64 gate/up and 96.22 s with both projections changed. Including the two unsuccessful tasks, the totals were 282.51, 282.62 and 284.09 s. All used the same 18,470 output tokens, at 67.19, 67.16 and 66.77 provider tokens per CLI second. [Two-projection Pocket Mai edits and grades](../results/native-tiles-k64-both-patch.json)

With the fixed Git fixture, the two K=64 configurations matched on **all 29 Pocket Mai attempts**, including the failed checkout-reuse repair. They produced the same visible answers, recorded tool evidence, submitted diffs and per-request token counts over 132 provider calls and 37,709 output tokens per configuration. Gate/up alone took 601.50 CLI s (62.69 tok/s) and both projections took 604.38 s (62.39 tok/s). Against original stock, the 28 comparable attempts took 469.69 s stock and 469.85 s with both projections changed. [Comparison of both K=64 configurations](../results/humming-k64-projections-agent-replay.json) · [Comparison with stock](../results/humming-k64-both-agent-replay.json)

The two-projection client solved 1/2 acr fixes in 236.32 s and passed 10/12 expanded factual questions in 56.53 s. It repeated the same wrong numeric answer, omitted the same four stack fields, and supplied 15/16 test-status fields with zero contradictions. Neither K=64 tile improved the number of reviewed fixes or correct answers, and both lowered checked throughput on every fixed workload. Keep the stock NVFP4 tiles for coding. [acr](../results/native-tiles-k64-both-acr.json) · [Expanded factual grading](../results/native-tiles-k64-both-expanded-claims.json) · [Test-status grading](../results/native-tiles-k64-both-status.json)
