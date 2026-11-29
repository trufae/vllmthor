# ROUTE3 · Sort small-route IDs once

**Classification** Latency. **Status** Opt-in. **Scope** Small MoE alignment for int32 and int64 route IDs. [Kernel](../kernels/routes.py)

With 64 routes and eight rows per block, the original grid sorts the same IDs in 64 CTAs. The opt-in kernel sorts in one CTA, computes padded destinations, and writes the same rows, expert IDs and total. It is selected for up to 80 routes and 5,120 output row slots when the grid would otherwise have multiple output blocks.

```sh
LIGHT_SMALL_ROUTE_SORT_ONCE=1 ./light/run-inkling-light.sh --decode-alignment small
```

On Thor, spread IDs at 64 routes and eight rows per block improved from 2.515 to 1.813 µs and from 2.477 to 1.709 µs on repeat. All 30 CUDA graph replays in the alignment regression passed. These are local GPU timings. The matched Pocket Mai comparison is pending. [Experiment and reproduction](../experiments/doc/experiment-small-route-sort-once.md) · [Raw samples](../experiments/results/small-route-sort-once-thor.json)
