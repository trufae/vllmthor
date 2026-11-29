# ROUTE6 · Recover the small-route block boundary in one reduction

The small-route kernel packs the expert and sorted position into one unsigned value for its minimum reduction. The CTA decodes both values from that result. At 64 routes and eight rows per block, the int32 SASS drops from 315 to 301 instruction sites and from 19 to 16 CTA barrier sites. The flag-off instruction stream is identical to the baseline for all 11 checked int32 shapes. [Kernel](../kernels/routes.py)

The [experimental launcher](../run-experimental.sh) defaults `LIGHT_SMALL_ROUTE_PACKED_BOUNDARY` to `1`. For shapes covered by ROUTE3, `LIGHT_SMALL_ROUTE_SORT_ONCE=1` takes precedence. Run `LIGHT_SMALL_ROUTE_SORT_ONCE=0 ./light/run-experimental.sh` from the repository root to measure ROUTE6 on those shapes.

On Thor at 64 spread routes and eight rows per block, whole-alignment latency fell from 2.586 to 2.460 µs and from 2.330 to 2.229 µs on repeat. The CUDA regression passed with the flag enabled. A matched Pocket Mai comparison is pending. [Experiment](../experiments/doc/experiment-packed-route-boundary.md) · [Raw samples](../experiments/results/packed-route-boundary-thor.json)
