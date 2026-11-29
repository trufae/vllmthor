# One stable sort per chunk for shared MoE alignment

## Baseline and tuning

The parent revision is `630237076045867053915694abbf87b88dd2a390`. Its count stage launches one CTA for each pair of expert and 256-route chunk. Each CTA loads all routes in that chunk, scans its matches for local ranks, writes its expert count and initializes a fraction of the output. At 4,096 routes and 128 experts, the grid has 2,048 CTAs and performs 524,288 logical route-to-expert comparisons. [Kernel](../../../inkling_kernels/alignment.py)

The trial keeps the existing prefix and scatter implementations. The new count kernel validates IDs in their original dtype, sorts expert and source-slot keys once per chunk, and derives the stable rank from the start of each expert run. The final row of each run writes its count after a CTA barrier that separates zero initialization from these writes. All CTAs initialize disjoint ranges of the padded outputs.

The tuning sweep tested chunks of 32, 64, 128 and 256 routes, using one to four warps. It compared a local histogram with zero initialization and counts derived from the sorted runs. At 512 spread routes neither approach improved the full alignment. At 4,096 spread routes the best first-sweep median was 7.337 µs with 256 routes per CTA and four warps, compared with 7.720 µs at 128 routes and one warp and 14.655 µs for baseline. At 65,536 spread routes the 128-route, one-warp version took 17.879 µs and the 256-route, four-warp version took 29.912 µs. Smaller chunks cause the existing grouped prefix scan to kick in earlier. The threshold sweep repeated both shapes and checked intermediate route counts and extreme block sizes. The 256-route shape retained an advantage at 8,192–32,768 routes. The opt-in uses a single 128-route shape because it saved time at both ends of the tested range and avoided another dispatch case. The archived 512-route timing was about 21–22 µs. The current paired controls are the reference for this change. [Raw sweep and repeat samples](../results/sorted-route-chunks-thor.json)

The opt-in applies to int32 and int64 IDs with at least 2,048 routes, 64–256 experts and at most 128 rows per expert block. Other shapes use the existing path, including small decode batches.

## Matched GPU measurements

Both runs used Thor, PyTorch 2.13.0+cu130 and Triton 3.7.1. The medians below are from the second run, with 21 CUDA-event samples per case after ten warmups. Each sample captures 32 complete alignment invocations. The paired graphs use shuffled replay order and include a duplicate baseline. [Raw results](../results/sorted-route-chunks-thor.json)

| Routes | Experts | Rows per block | All one expert, baseline → sorted, µs | Spread, baseline → sorted, µs |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 128 | 8 | 4.567 → 4.566 | 4.583 → 4.575 |
| 2,048 | 64 | 8 | 6.172 → 5.065 | 6.426 → 5.383 |
| 2,048 | 128 | 8 | 9.494 → 6.124 | 9.571 → 6.305 |
| 2,048 | 256 | 128 | 13.268 → 6.506 | 13.468 → 6.668 |
| 4,096 | 128 | 8 | 14.092 → 7.087 | 14.608 → 7.685 |
| 32,768 | 128 | 8 | 79.817 → 17.552 | 83.498 → 21.203 |
| 65,536 | 128 | 8 | 154.651 → 12.003 | 160.866 → 17.511 |
| 65,537 | 128 | 8 | 155.955 → 13.876 | 161.932 → 19.322 |

The run also covers all-invalid inputs and mixed int64 IDs. Of the 80 paired medians that selected the candidate across both runs, 79 fell. The first run's 2,048-route, 128-expert, single-expert pattern took 18.172 µs for the baseline, 27.278 µs for the duplicate baseline and 18.477 µs for the candidate. The repeat took 9.494, 9.498 and 6.124 µs. The 512-route cases select the existing kernel and serve as controls.

Separate stage captures for spread IDs at 4,096 routes show the count stage falling from 9.780 to 2.040 µs while the larger prefix table increases prefix time from 3.313 to 4.207 µs. At 65,536 routes, count falls from 140.003 to 5.923 µs and the grouped prefix falls from 12.176 to 3.964 µs. These stage captures time each operation separately.

## Correctness and reproduction

The timed checker runs both wrappers against the CPU reference for every shape and input pattern before measuring. The separate CUDA regression passed 18 graph replays with strided int64 IDs, invalid wide values, one-expert inputs, all-invalid inputs, partial chunks, seven rows per block, and the dispatch boundary. It checks padded row indices, expert block IDs and padded totals. [CUDA regression](../../../tests/check_inkling_kernels.py) · [Timing checker](../check_sorted_route_chunks.py)

From the repository root on Thor:

```sh
python tests/check_inkling_kernels.py --cuda
python light/experiments/check_sorted_route_chunks.py /tmp/sorted-route-chunks.json
```

Set `INKLING_MOE_ALIGNMENT_SORT_CHUNKS=1` before starting Light to enable the trial.

## Pocket Mai comparison proposal

The regular Light service was running during these measurements. The matched Pocket Mai comparison is pending, and the serving default remains the original count kernel. Capture qualifying prefill route sizes on both arms before comparing an actual coding task. The proposed workload is the pinned sdb recursive-output repair. Use matching model, flags, caches, budgets and checkout paths, enable `--trace-chat-ids` on both arms, and retain the independent grade, wall time, provider token counts and trace digests. [Task and grader](../pmai_repo_benchmark.py)
