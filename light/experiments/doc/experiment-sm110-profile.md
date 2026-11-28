# Profiling checked decode and source verification on SM110

Capture 16 consecutive native decode blocks from a Pocket Mai patch request after skipping prefill and the first transition. Separately capture one real source-verification pass with at least 96 proposed tokens. The launcher mounts the host Nsight Systems installation and captures individual CUDA graph nodes inside a CUDA profiler API range. Cold model loading stays outside that range. The range records actual committed counts or accepted prefix length. The export reports kernel name, launches, summed GPU time and elapsed time from first to last kernel. Summed kernel durations can overlap. Profiling adds overhead, so use ordinary uninstrumented paired runs for user-facing throughput comparisons. [Range](../profile_native.py) · [SQLite summarizer](../summarize_profile.py)

```sh
LIGHT_PROFILE_DIR=/tmp/light-nsys-decode LIGHT_PROFILE_PATH=decode light/run-inkling-light.sh --draft-metrics --sampler native
python3 light/experiments/pmai_repo_benchmark.py /tmp/profile-patch.json --repo /path/to/sdb --diagnose-first --tasks recursive_output
```

After the profiled server exits, export the report and aggregate the measured range. For a copy capture use `LIGHT_PROFILE_PATH=copy`, `--sampler auto`, and a complete-file Pocket Mai request. The native trace below identifies the kernel to tune. The source-verification trace and its whole-task grade appear below.

```sh
nsys export --type sqlite -o /tmp/light-decode.sqlite /tmp/light-nsys-decode/light.nsys-rep
python3 light/experiments/summarize_profile.py /tmp/light-decode.sqlite /tmp/light-nsys-decode/range.json /tmp/light-kernels.json
```

## Native Pocket Mai trace

The first real tool turn used a 3,694-token prompt and ended its native stream after ten NVTX decode ranges. Nsight recorded **12,753 launches**, **531.72 ms** with at least one GPU kernel active, and **538.28 ms** from the first kernel start to the last finish. Cumulative kernel durations sum to **643.02 ms** because programmatic dependent launches overlap on this stream. The serial tool call closed before the planned 16 blocks. Its per-step committed counts were unavailable in this capture. The trace has the actual block count, prompt size and kernel timestamps. The profiled recursive-filename task failed its hidden grade on both attempts. Use the unprofiled controls for wall-time comparisons. [Nsight kernel summary](../results/sm110-decode-kernel-profile.json) · [Pocket Mai task](../results/sm110-profile-patch.json)

| Kernel family | Finding on this range |
| --- | --- |
| Humming expert projections | Four kernel specializations, 960 launches, **308.49 ms** cumulative and **206.40 ms** running alone. The two NVFP4 projections accounted for 268.04 ms cumulative. |
| Routed-output combine | 480 launches and 102.37 ms cumulative, but just **0.40 ms** running alone. Most of the measured span overlaps Humming's down projection. Its cumulative share overstates the time a standalone rewrite can recover. |
| Draft INT8 GEMV | 230 launches and 16.24 ms cumulative, or 2.53% of summed kernel time. |

This result moves the next optimization to the gate/up and down projection tiles in the existing SM110 Humming path. Compare the stock 8×256×64 NVFP4 tile with three alternative N/K shapes at the actual layer width and eight verified rows. Keep FP32 accumulation, deterministic reduction, route order, MXFP8 layers and larger batches fixed. Independently time both projections on narrow and broad expert distributions, then benchmark a common tile and the tuned gate/up–down pair on the complete fixed-prompt, patch and claim workload. Numerical diffs, eligibility and individually failed JIT configurations count as results. [Tile microbenchmark](../check_expert_tiles.py) · [Experimental schedules](../runtime/kernels/expert_tiles.py)

The [expert-tile experiment](experiment-humming-tiles.md) records per-projection timings, numerical differences and the configurations selected for Pocket Mai.

The target output projection is a smaller candidate. The trace shows one `nvjet_sm110_tss_512x8_64x3_2x1_v_bz_TNT` launch after the final hidden-state gather and before the logits soft cap in each of ten decode steps. It ran alone for 38.51 ms, or 7.24% of GPU busy time. Halving this kernel's duration would save about 19.25 ms over ten steps with the rest of that trace fixed. This bounds the value of trying a faster small-batch vocabulary projection. A coding-task speedup and agreement of greedy winners would still need measurement. [Per-kernel timings](../results/sm110-decode-kernel-profile.json)

## Source verification on an actual acr edit

Pocket Mai asked for the complete corrected `acr-wrap` script. In one check with a 5,008-token causal prefix, the target accepted **96/96** proposed source tokens. Nsight observed **1,281 launches**, **137.32 ms** GPU busy, **199.50 ms** from first to last kernel and **167.46 ms** summed kernel durations. The measured span therefore contained 62.19 ms with no kernel running. This is a profiled interval and does not identify how much of the gap an uninstrumented implementation can remove. The four Humming projections again led at 89.49 ms cumulative and 60.68 ms exclusive. The combine kernels accumulated 29.33 ms and ran alone for 0.36 ms. [Copy trace](../results/sm110-copy-kernel-profile.json)

The exact accepted span did not yield a passing edit. Neither complete response was a shell-script block the runner could apply. The CLI spent 21.73 s and 20.37 s on the two attempts. Report copy-prefix acceptance alongside the final edit grade. The [in-request verification trial](experiment-in-request-source.md) measures whether avoiding the extra scoring request pays off in unprofiled agent sessions. [Real edit transcripts and tests](../results/sm110-profile-copy-acr.json)

## How much could retiling the BF16 target head save?

The pinned checkpoint stores `model.llm.unembed.weight` in BF16 with shape 201,024 × 2,304, or 926,318,592 bytes. The ten target projection launches averaged 3.851 ms. Counting one full external weight read per launch implies 240.5 GB/s. NVIDIA lists 273 GB/s peak memory bandwidth for this Jetson AGX Thor developer kit. At that peak a single weight read alone would take 3.393 ms. Under the one-read assumption a perfect BF16 retile could remove about 4.58 ms from the 538.28 ms ten-step timeline, or 0.86% more throughput if every saved interval shortened wall time. The trace did not count DRAM bytes. Cache residency, contention, weight representation or changing how many requests share a weight read can change the estimate. [Calculation and assumptions](../results/sm110-unembed-bandwidth-estimate.json) · [NVIDIA Jetson Thor specifications](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/)

For the [concurrent-agent comparison](experiment-concurrent-agents.md), measure whether sharing a projection over more active decode rows improves tasks per second while preserving each client's latency and correctness. Reordering this same single-request BF16 multiply has little headroom under the measured weight traffic model.

The [launch-gap analysis](experiment-source-launch-gaps.md) found 55.30 ms of GPU idle time before the host entered the next submission during source verification, compared with 1.99 ms during native decode. The follow-up repeats the same real prefix at a matched cache boundary.
