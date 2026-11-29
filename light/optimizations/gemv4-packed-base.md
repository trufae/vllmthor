# GEMV4 · Packed INT8 base projection

**Classification** Latency. **Status** GPU trial. **Scope** Serial packed DSpark base projection with seven BF16 positions over 32,768 INT8 rows and width 2,304. [Kernel](../../inkling_kernels/gemv_q8.py)

Sweeping warp counts, pipeline stages, tile shapes and transposed dot layout identified four stages with the original tiles as the leading test candidate. It matched all 1,032,199 held-out BF16 values and all seven dependent draft IDs on both runs. The full seven-pick graph improved from 591.104 to 584.520 µs on the first run and rose from 585.432 to 597.620 µs on repeat. The candidate is available in the checker, and a live Pocket Mai comparison remains unrun. [Experiment and reproduction](../experiments/doc/experiment-packed-base-q8.md) · [Raw Thor samples](../experiments/results/packed-base-q8-thor.json)
