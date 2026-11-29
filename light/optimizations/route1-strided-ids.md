# ROUTE1 · Strided expert route IDs

**Classification** Correctness. **Scope** Light's small-route alignment and the shared Triton MoE alignment on Thor. [Small-route wrapper](../kernels/routes.py) · [Shared wrapper](../../inkling_kernels/alignment.py)

Both wrappers flattened the route IDs with `reshape(-1)`. A flattened view can retain stride two, while the Triton kernels load route IDs at adjacent addresses. At `3cb8c3d731bdb00139f37692ba73dcf22a91a963`, an input with eight logical routes to expert zero and expert one in the interleaved storage produced 16 padded rows. The packed control produced eight. At 64, 128 and 512 routes the padded totals agreed, but the first expert block contained even source offsets instead of consecutive offsets.

Both entry points now make the flattened input contiguous before launching. PyTorch reuses the existing storage when the flattened tensor is already contiguous. On a strided view it materializes the logical IDs in row order. Count and scatter read the same packed input.

The Thor regression compares all padded rows, expert block IDs and totals against the independent CPU reference. Both wrappers passed packed and stride-two inputs at 8, 64, 128 and 512 routes. Three graph replays at each size and entry point cover all-zero, mixed valid and invalid, and all-invalid IDs. The regression failed before the fix, and the existing large-route CUDA checks, SM110 compilation and Thor CPU tests also passed after it. [CUDA checker](../../tests/check_inkling_kernels.py) · [CPU reference](../../inkling-thor.py#L166)

Run from the repository root in the Thor Python environment.

```sh
python tests/check_inkling_kernels.py --cuda
python tests/check_inkling_kernels.py --compile
python -m unittest discover -s tests -p test_inkling_thor.py
```

## Thor timings

The following medians are from the second run with mixed expert IDs and 128 experts, using blocks of eight rows. The packed input is materialized once outside the graph. Its comparison uses the original and fixed wrappers on identical logical IDs. The strided result includes the normalization inside the graph. The checker compares all three output buffers before timing.

| Routes | Before, packed, µs | Fixed, packed, µs | Fixed, stride two, µs |
| ---: | ---: | ---: | ---: |
| 8 | 1.253 | 1.253 | 2.147 |
| 64 | 2.338 | 2.340 | 3.219 |
| 128 | 2.787 | 2.793 | 3.688 |
| 512 | 4.459 | 4.454 | 5.613 |

Each case uses 31 interleaved CUDA-event samples after ten warmups. Each event interval contains 64 graph-captured alignments. Across the two runs and both input patterns, the packed medians differed by at most 0.026 µs. The measured strided-input cost was 0.875–1.159 µs across 15 of the 16 cases. The first all-zero eight-route capture was slower across all arms and put that difference at 3.160 µs. Its repeat measured 0.886 µs. The raw samples include the duplicate packed control. The timings cover GPU graph replay and leave Python dispatch and served latency unmeasured. [Timing checker](../experiments/check_route_layout_timing.py) · [Raw samples](../experiments/results/route-layout-thor.json)

```sh
python light/experiments/check_route_layout_timing.py /tmp/route-layout-thor.json
```
