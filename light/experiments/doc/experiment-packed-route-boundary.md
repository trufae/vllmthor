# One reduction for the small-route block boundary

## Baseline and tuning

At `8acd143b4aa163d6a11335e116f906d71db8ca51`, each CTA in Light's default small aligner finds the first sorted position for its output block with a minimum reduction. A second minimum extracts the expert at that position. The signed sorting keys are nonnegative after ID validation, and decoding them emits signed division and remainder corrections. [Kernel](../../kernels/routes.py)

The first two sweeps compared unsigned decoding, a bounded gather, their combination, and storing the sorted position and expert in the same value for a single reduction. In the second sweep, the median percentage latency reductions across the 24 cases were 0.9%, 2.5%, 3.7%, and 4.7%, respectively. At 64 spread routes and eight rows per block, the baseline ran at 2.342 µs, the combined gather at 2.303 µs, and the packed version at 2.243 µs.

The follow-up puts the expert in the high bits, as in the existing sort key, and replaces the source slot with the sorted position. This derives both fields from `WIDTH`. Each block has at most one matching boundary, so the unsigned minimum returns that key or the sentinel `E * WIDTH`. The sentinel decodes to an unused expert and a start beyond the sorted input. This encoding performed similarly to the first packed version and uses the existing field width. The candidate keeps the existing sorting and scan, including non-power-of-two output block sizes. [Sweep and follow-up readings](../results/packed-route-boundary-thor.json)

Enable the candidate with `LIGHT_SMALL_ROUTE_PACKED_BOUNDARY=1`. It applies to up to 80 routes when the Light wrapper uses `_small_routes`. The existing ROUTE3 single-sort kernel takes precedence on its eligible shapes. Use `LIGHT_SMALL_ROUTE_SORT_ONCE=0` for an isolated ROUTE6 comparison.

## Matched GPU measurements

Thor ran PyTorch 2.13.0+cu130 and Triton 3.7.1. Each timing sample measures a replay of 64 full alignment calls. The two runs use 21 shuffled CUDA-event samples per case after ten graph warmups. Both include a separately captured duplicate baseline. The table shows the second run's medians. [Raw paired runs](../results/packed-route-boundary-thor.json)

| Routes | Rows per block | Experts | Spread baseline, µs | Spread packed, µs |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 128 | 1.616 | 1.567 |
| 8 | 64 | 128 | 1.464 | 1.340 |
| 63 | 7 | 13 | 2.132 | 2.015 |
| 64 | 8 | 128 | 2.330 | 2.229 |
| 64 | 64 | 128 | 2.198 | 2.065 |
| 64 | 128 | 128 | 2.177 | 2.070 |
| 80 | 64 | 128 | 2.837 | 2.707 |

Across both runs, 85 of 88 case medians fell. The other three were one-route cases, where the int32 variants compile to the same instruction stream. They tied or differed by up to 0.016 µs against the primary baseline. For 64 spread routes and eight rows per block, the first run measured 2.586 to 2.460 µs and the repeat measured 2.330 to 2.229 µs. The corresponding int32 SASS has 301 instruction sites and 16 CTA barrier sites, down from 315 and 19. All 11 int32 shapes kept identical instructions and operands with the flag disabled.

## Correctness and reproduction

The timings compare every row, expert ID and padded total with the CPU oracle before graph capture. The held-out shapes cover a one-route input, a partial tile with seven rows per block, the 2,048-expert limit, and the 128-row fallback from ROUTE3. The full CUDA regression also passed with the ROUTE6 flag enabled. It covers strided and wide IDs, replay with changed input and the pre-existing ROUTE3 and ROUTE4 checks. [CUDA regression](../../../tests/check_inkling_kernels.py) · [Timing checker](../check_small_route_decode.py)

From the repository root on Thor, with `nvdisasm` on the path:

```sh
LIGHT_SMALL_ROUTE_PACKED_BOUNDARY=1 python tests/check_inkling_kernels.py --cuda
python light/experiments/check_small_route_decode.py /tmp/packed-boundary-sweep.json --sweep initial --samples 15
python light/experiments/check_small_route_decode.py /tmp/packed-boundary-tuned.json --sweep tuned --samples 15 --repeats 1
python light/experiments/check_small_route_decode.py /tmp/packed-boundary-paired.json
```

## Pocket Mai comparison proposal

The running Light service used the earlier module during the GPU checks. The historical Pocket Mai trace attributed 0.22% of summed GPU kernel time to small-route alignment. For a matched serving comparison, use the pinned sdb recursive-output repair and record the live route shapes. Run baseline and candidate with ROUTE3 disabled on matching checkout paths and with the same model, cache conditions, tool settings and budgets. Enable `--trace-chat-ids` on both and compare independent grades, wall time, provider tokens and output IDs. The serving comparison is pending. [Historical profile](experiment-sm110-profile.md) · [Task and grader](../pmai_repo_benchmark.py)
