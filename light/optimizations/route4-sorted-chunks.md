# ROUTE4 · Sort each shared MoE alignment chunk once

The shared alignment count kernel runs one CTA per expert and chunk. At 4,096 routes and 128 experts it launches 2,048 count CTAs. The opt-in sorts once per 128-route chunk and gets both stable row ranks and counts from the sorted expert runs, using 32 count CTAs at that shape. The existing prefix and scatter handle expert ordering and padding across chunks. [Kernel](../../inkling_kernels/alignment.py)

Enable the trial with `INKLING_MOE_ALIGNMENT_SORT_CHUNKS=1`. It covers int32 and int64 route IDs, at least 2,048 routes, 64–256 experts and up to 128 rows per block.

The Light launcher forwards the flag into Docker. At startup, `inkling-thor.py` installs `alignment.py` as vLLM's `thor_alignment.py`. That installed module reads the flag when Python imports it, then checks the shape on each alignment call. Start a fresh container to pick up both the installed source and the environment setting. [Launcher](../run-inkling-light.sh) · [Installer](../../inkling-thor.py) · [Flag reader](../../inkling_kernels/alignment.py)

On Thor with 128 experts, spread IDs and eight rows per block, full alignment went from 14.608 to 7.685 µs at 4,096 routes and from 160.866 to 17.511 µs at 65,536 routes. All 18 CUDA graph regression replays matched the CPU reference. The matched Pocket Mai serving comparison is pending. [Experiment and reproduction](../experiments/doc/experiment-sorted-route-chunks.md) · [Raw samples](../experiments/results/sorted-route-chunks-thor.json)
