# Idle GPU time during verified source copying

A real Pocket Mai source-verification pass accepted all 96 proposed tokens after a 5,008-token prefix. The GPU had no recorded kernel, copy or memset running for **62.13 ms of 199.50 ms** between its first and last kernel. For 55.30 ms of those gaps the host had yet to enter the CUDA call that submitted the next observed device operation. Native decode showed 1.99 ms in the same category over 538.28 ms. [Launch correlations and idle intervals](../results/sm110-launch-gaps.json) · [Original live tasks](experiment-sm110-profile.md)

| Nsight interval | Kernels / distinct kernel submissions | Elapsed ms | Kernel busy ms | Copy or memset only ms | GPU idle ms | Idle before next submission began, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 native decode blocks | 12,753 / 393 | 538.28 | 531.72 | 0.47 | 6.09 | 1.99 |
| Source verification | 1,281 / 1,281 | 199.50 | 137.32 | 0.05 | 62.13 | 55.30 |

Decode used 20 CUDA graph launches for 12,380 of its kernels. Source verification submitted all 1,281 kernels individually. In the latter trace, 21 gaps of at least 1 ms accounted for 42.87 ms. Of all 62.13 idle milliseconds, 3.16 occurred inside the next CUDA submission, and 3.67 after it returned. The GPU spent 54.72 idle milliseconds outside every traced CUDA API. Module-load calls overlapped 3.48 idle milliseconds. CPU sampling was disabled. The trace identifies submission delay without isolating a specific host function or establishing how much persists once warm. [Analyzer](../check_gpu_launch_gaps.py)

The two profiled acr attempts took 21.73 and 20.37 CLI seconds. Both failed the strict complete-file task. Eliminating all 55.30 ms observed before submission could remove at most that amount from this single interval if the rest of the trace stayed the same. A task speedup needs an uninstrumented comparison including failed attempts. [Whole-task grades](../results/sm110-profile-copy-acr.json)

## First and repeated launch shapes

Twenty of the 21 gaps of at least 1 ms immediately preceded the first occurrence of a kernel launch shape in the captured source score. A shape here consists of the recorded kernel name, grid dimensions, block dimensions, registers per thread and shared memory. The 103 first occurrences accounted for **45.56 of the 55.30 ms** spent idle before the next host submission began. The other 1,178 kernel launches accounted for 9.31 ms and copies or memsets for 0.43 ms. A shape's first appearance in the capture can follow earlier executions outside the profiler. These values make a matched warm replay a higher priority than rewriting a frequently repeated kernel on the strength of this trace. [Idle time by observed launch shape](../results/sm110-launch-history.json)

## Repeating the same real source span

The optional `copy-repeat` profiler takes the first qualifying span, records its original score, then replays its exact prefix and proposal twice using independent cache namespaces. If the original had cached blocks, it seeds each namespace to the observed boundary before the measured replay. It records actual hits, leader-token digests, accepted length, and synchronized score time per pass. The real client receives the original score. Compare gaps across replays only when the recorded cache hits and leaders agree. Seed work is outside each score range. The scorer's original result and isolated seeds passed a CPU control with a prescribed scorer. The live three-range capture is reported below. [Profiler](../profile_native.py) · [Target scorer](../../target.py)

```sh
python3 light/experiments/check_gpu_launch_gaps.py /tmp/launch-gaps.json --decode /tmp/decode/light.sqlite --copy /tmp/copy/light.sqlite
LIGHT_PROFILE_DIR=/tmp/light-copy-repeat LIGHT_PROFILE_PATH=copy-repeat light/run-inkling-light.sh --draft-metrics --sampler auto
python3 light/experiments/pmai_edit_benchmark.py /tmp/copy-repeat-acr.json --edit output --tasks depth_flags --copy-policy last
```

## Matched live replays

On the real acr clone-depth turn the prefix contained 4,420 tokens and the candidate contained 96. All three scores had exactly 4,416 cached tokens, the same causal leader digest, and 96/96 accepted tokens. With independent cache namespaces the two repeats took 143.81 and 143.60 ms versus 155.00 ms for the original score. The first pass occurred inside an already active agent session. This is a different prefix from the original 5,008-token trace. [Original and repeated scores](../results/sm110-copy-repeat-scores.json) · [Measured GPU intervals](../results/sm110-copy-repeat-gaps.json)

| Pass | Synchronized score ms | First-to-last kernel ms | Kernel busy ms | Idle ms | Idle before next submission ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 155.00 | 151.49 | 129.88 | 21.56 | 18.40 |
| Repeat 1 | 143.81 | 140.62 | 135.59 | 4.99 | 3.12 |
| Repeat 2 | 143.60 | 140.52 | 136.03 | 4.44 | 2.91 |

Each pass launched 1,281 kernels individually. Neither warm repeat had a device-idle gap of 1 ms or more. Even eliminating every warm gap would recover at most 4.44–4.99 ms from these intervals under otherwise identical execution. The original agent response included prose around its script and failed the strict file format in 23.53 CLI seconds. Its repair returned an applicable script and passed both shell regressions in 41.93 CLI seconds. These client times include profiling and internal replays. The model received only the original scores. [Actual edits and test outcomes](../results/sm110-profile-copy-repeat-acr.json)

On the warm repeats, Humming projections ran alone for 60.95 and 57.58 ms. The NVFP4 gate/up specialization alone accounted for 52.02 and 49.58 ms. Its down projection overlapped other work. On that same 100-row span the alternative block increased gate/up time to 53.40 and 53.48 ms on the two warm replays. Both complete scores stayed within 0.5 ms of stock. Separate per-range analysis excludes the two cache primers. [First warm kernel profile](../results/sm110-copy-repeat_1-kernels.json) · [Second warm kernel profile](../results/sm110-copy-repeat_2-kernels.json) · [Projection experiment](experiment-source-gate-tiles.md)
