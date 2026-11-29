# One sort for small expert routing on Thor

The single-sort path reduced complete 64-route alignment from 2.515 to 1.813 µs for spread IDs with eight rows per block. The repeat measured 2.477 to 1.709 µs. All padded row indices, expert block IDs and totals matched the CPU reference. The path is available through `LIGHT_SMALL_ROUTE_SORT_ONCE=1`. [Kernel](../../kernels/routes.py) · [Raw Thor results](../results/small-route-sort-once-thor.json)

## Baseline and tuning

The baseline is `e5d18dc46b4626ddf3e0b577b0ec056e568b3f07`. It runs one CTA per potential output block. Each CTA sorts the same expert-and-original-position keys and selects its output rows. At 64 routes, 128 experts and eight rows per block, its grid has 64 CTAs.

The first sweep compared one-CTA implementations that wrote padding with a split scatter, a merged scatter, or bulk sentinel initialization. It varied one, two and four warps per CTA. One-warp initialization was competitive at eight routes and beat split and merged writes for the 64-route, 8-row cases. A prototype with 64 routes and 128 rows per block had little separation from the baseline. The opt-in path uses one CTA for int32 or int64 inputs when there are multiple possible output blocks, at most 80 routes and at most 5,120 output row slots. [Prototype timings](../results/small-route-sort-once-thor.json)

The new kernel sorts once and computes each row's rank inside its expert group. It derives the padded destination from the group boundary when all routes fit within a single expert block. For larger route counts, a prefix sum inserts padding after each expert's final row. One CTA initializes the entire output to sentinels, synchronizes, then writes real rows and expert block IDs. The SASS records the initialization stores, `BAR.SYNC` and the scatter stores in that order. The legacy int32 kernels for 8 and 64 routes emit the same instructions and operands before and after factoring out the shared sort key code.

## Matched GPU measurements

Thor ran PyTorch 2.13.0+cu130 and Triton 3.7.1. Timings include the whole GPU alignment. Each sample is a CUDA-event interval for 64 captured invocations, after ten graph warmups. The two runs use 21 shuffled samples per case and include a duplicate capture of the legacy baseline. The benchmark uses same-expert, spread, all-invalid and fixed-seed mixed inputs. The second run's medians are below.

| Routes | Rows per block | Same expert, baseline → once, µs | Spread, baseline → once, µs | All invalid, baseline → once, µs |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 1.632 → 1.419 | 1.640 → 1.419 | 1.636 → 1.414 |
| 8 | 64 | 1.684 → 1.429 | 1.636 → 1.375 | 1.566 → 1.336 |
| 64 | 8 | 2.475 → 1.781 | 2.477 → 1.709 | 2.344 → 1.681 |
| 64 | 16 | 2.348 → 1.709 | 2.346 → 1.729 | 2.342 → 1.708 |
| 64 | 64 | 2.203 → 1.778 | 2.184 → 1.853 | 2.195 → 1.782 |
| 80 | 64 | 2.847 → 2.426 | 2.845 → 2.429 | 2.845 → 2.433 |

For the 64-route, 8-row spread case the first run saved 27.9% and the repeat saved 31.0%. Initial eight-route and wide captures had higher absolute timings in both arms. The improvements and the duplicate baseline captures are retained per shape and input. The 64-route, 128-row case selects the legacy kernel and served as a timing control.

The held-out CUDA regression compares every output buffer against the CPU oracle. It exercises 30 graph replays across ten shapes using strided int64 inputs, including the `2**32` invalid ID, all-one-expert inputs, all-invalid inputs, non-power-of-two dimensions and a fallback shape. The distinct packed int32 timing inputs also passed the same oracle before timing. [Regression](../../../tests/check_inkling_kernels.py) · [Timing checker](../check_small_route_sort_once.py)

## Reproduction

From the repository root on Thor:

```sh
python tests/check_inkling_kernels.py --cuda
python light/experiments/check_small_route_sort_once.py /tmp/small-route-sort-once.json
```

## Pocket Mai comparison proposal

The regular Light service was running during these measurements. The matched serving comparison remains pending. The historical Pocket Mai trace attributed 0.22% of summed kernel time to small-route alignment and did not record its exact launch shapes. Use matched baseline and opt-in launches with `--trace-chat-ids`, the same model and cache state, and the same absolute checkout paths. The proposed real task is the sdb recursive-output filename repair with its pinned parent and upstream controls. Compare time through independent grading, tool calls, provider tokens and output IDs. [Historical profile](experiment-sm110-profile.md) · [Task and grader](../pmai_repo_benchmark.py)
