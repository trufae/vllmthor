# 9 verified proposals per block on Thor

Nine reached **49.04 checked tok/s** with the original route cutoff and **48.36** with the wider kernel. Seven measured **52.16** before the candidates and **52.50** afterward. Tuned nine passed **2/3** Pocket Mai patches after repair. The terminal-flags repair reached the 180-second per-attempt timeout.

Light generates the checkpoint's seven learned guesses, then appends two tokens from this request's committed history. A Triton kernel scans 1,024 candidate endpoints for the longest match to the last one to four draft IDs. Ties go to the most recent complete continuation. With no match, it repeats the seventh ID in the extra slots. The full target verifies all 9 guesses in one pass and can commit at most 10 tokens. The learned draft keeps its eight-position input graph. The worker reserves the wider verification buffer and the draft KV update consumes every target row. The draft loader recomputes its own graph sizes from its native depth. [Draft kernel](../runtime/kernels/draft_extension.py)

A later [library-caller check](experiment-claim-audit.md#a-passing-terminal-command-can-terminate-its-library-caller) found that the opening seven-proposal terminal repair called `exit()` inside the exported `sdb_main()` function. It passed the recorded CLI tests and lost eight caller returns preserved by the parent and upstream. The recorded opening control therefore has one reviewed fix out of its two edits. [Four linked builds](../results/sdb-terminal-library-returns.json)

## Method

The November 28, 2026 run used Thor in MAXN mode, Inkling-2-Mini revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, vLLM image `f95362fc89f9` (build `7cb5dae22`) and Pocket Mai 1.16.4.

The control is seven proposals with stock greedy selection, a 32,768-row INT8 draft head, eight experts per token, a 262,144-token window and batch size one. The initial 9-proposal run uses the same alignment cutoff of 64 routes. Its 10-row target decode needs 80 routes, which exceeds that cutoff. The tuned run enables Light's existing single-launch stable alignment through 80 routes. All other knobs and the suffix lookup stay fixed. Each profile starts a fresh engine on the same Thor with metrics enabled. The opening control ran first, followed by initial eight, initial nine, tuned nine, tuned eight and the closing control. The run order is seven, eight initial, nine initial, nine tuned, eight tuned. [Alignment kernel](../../kernels/routes.py) · [Native prefix comparison](experiment-dspark-prefix-depth.md)

The fixed prompts have identical rendered input IDs, one untimed warmup and three measured 512-token outputs each. Checked tok/s includes HTTP, prefill and decode. The graph interval measures the target forward only. Pocket Mai receives two pinned historical sdb checkouts with the reproduction, the same tools, seven turns, six tool calls and 2,048 output tokens per turn. It may repair a failed diagnostic once. Grading rebuilds the edited file and runs the upstream regression outside the agent workspace. [Prompt benchmark](../benchmark.py) · [Task revisions and grader](../pmai_repo_benchmark.py)

A third task, selected before the tuned runs, tests a historical failure to preserve escaped characters in generated C. It requires edits in two source files and compiles the resulting lookups. Run it only on the tuned widths and the closing seven-proposal control, after the other workloads. The full upstream regression stays outside the Pocket Mai workspace. [Held-out fix and regression](https://github.com/radareorg/sdb/commit/340cd2be0d1e973a9ca469bba29f4ff44ee50347)

## Measured results

Each throughput cell uses 1,536 output tokens per prompt. The total divides 4,608 tokens by timed HTTP wall time. The GPU column is the median of the first 64 target-forward CUDA graph replays during warmup. At seven, that sample varied from 51.31 to 43.50 ms between controls. Use the full HTTP interval for the throughput comparison.

| Profile | Code tok/s | Prose tok/s | Math tok/s | Total tok/s | Target rows | Target forward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Seven, opening](../results/draft-extension-7-open-checked.json) | 70.22 | 42.25 | 51.03 | 52.16 | 8 | 51.31 ms |
| [Nine, initial](../results/draft-extension-9-checked.json) | 69.97 | 38.92 | 47.20 | 49.04 | 10 | 47.78 ms |
| [Nine, tuned](../results/draft-extension-9-tuned-checked.json) | 68.95 | 38.38 | 46.56 | 48.36 | 10 | 48.33 ms |
| [Seven, closing](../results/draft-extension-7-close-checked.json) | 73.29 | 41.97 | 50.83 | 52.50 | 8 | 43.50 ms |

At batch one, the suffix kernel itself took **11.15 µs** without counters and **14.00 µs** with counters on a synthetic full window. Medians use 21 shuffled CUDA-event samples of 32 captured launches. This isolates device execution and excludes host dispatch. The GPU matched the CPU reference on 86 complete proposals per width, with and without counters. The routing kernel matched the reference in 50 graph replays, and all 11 existing Thor and kernel unit tests passed in the deployed image. [GPU checks and timing samples](../results/draft-extension-kernel.json)

### Accepted extensions

These counts divide target-accepted IDs in each extra position by all verified native DSpark blocks for the tuned profile. Other chat work, including checked source-copy calls, contributes to task time. A match in request history is only a guess. The full target decides whether the extra token can be committed.

| Workload | Verified blocks | Accepted eighth | Accepted ninth |
| --- | ---: | ---: | ---: |
| Code | 396 | 60 (15.2%) | 42 (10.6%) |
| Prose | 759 | 0 (0.0%) | 0 (0.0%) |
| Math | 630 | 0 (0.0%) | 0 (0.0%) |
| Recursive output | 782 | 83 (10.6%) | 61 (7.8%) |
| Terminal flags | 4,266 | 250 (5.9%) | 164 (3.8%) |
| Generated escapes | 1,119 | 97 (8.7%) | 72 (6.4%) |

Across three 512-token code completions, seven used 405 blocks and tuned 9 used 396. For the same output length, this reduction can absorb only 2.3% more average wall time per block. Prose and math used the same block counts as seven.

### Pocket Mai patches

Each cell reports the independent grade, time through the public build and diagnostic, and provider output tokens divided by that task time, across attempts. Timing excludes the offline held-out grader and pre-run reference checks. The third task was reserved for the tuned comparison.

| Profile | Recursive filenames | Terminal flags | Generated escapes |
| --- | --- | --- | --- |
| [Seven, opening](../results/draft-extension-7-open-sdb.json) | Pass after repair · 34.9 s · 2,164 at 62.0 tok/s | Pass after repair · 162.0 s · 9,707 at 59.9 tok/s | Unrun |
| [Nine, initial](../results/draft-extension-9-sdb.json) | Fail · 68.4 s · 4,429 at 64.8 tok/s | Fail · 192.0 s · 10,730 at 55.9 tok/s | Unrun |
| [Nine, tuned](../results/draft-extension-9-tuned-sdb.json) | Pass after repair · 58.2 s · 3,222 at 55.3 tok/s | Fail · 249.5 s · 12,649 at 50.7 tok/s | [Pass after repair · 74.4 s · 4,020 at 54.0 tok/s](../results/draft-extension-9-tuned-holdout.json) |
| [Seven, closing](../results/draft-extension-7-close-sdb.json) | Fail · 52.5 s · 3,528 at 67.1 tok/s | Fail · 163.6 s · 9,971 at 61.0 tok/s | [Fail · 102.0 s · 6,260 at 61.4 tok/s](../results/draft-extension-7-close-holdout.json) |

## Decision

Keep seven as the throughput default. Enabling single-launch alignment for 80 routes cost 1.4% at nine. The initial and tuned runs were 6.6% and 7.9% below the closing seven-proposal throughput. Tuned nine was the only profile to solve the reserved generated-C patch, in 74.4 s including its repair. The opening seven-proposal control solved both original bugs and the closing seven-proposal control failed both. Each tuned profile saw the reserved patch once. These runs establish a throughput ranking and leave the patch-quality ranking open. All six profiles emitted the same 512 IDs for each fixed prompt on all three repeats. The suite measures patch correctness and contains no separate hallucination labels.

## Reproduction

Start each profile separately on an idle Thor with the same kernel cache and checkpoint. Run the control with `--draft-depth 7 --decode-alignment small`, then use `small` and `wide` for the two 9-proposal runs.

```sh
light/run-inkling-light.sh --draft-depth 9 --decode-alignment wide --draft-metrics
```

In another terminal, use a distinct output path for every profile. Run the final command for the tuned width and closing control.

```sh
python3 light/experiments/benchmark.py /tmp/depth9-wide-checked.json --engine light --checked-only \
  --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py /tmp/depth9-wide-sdb.json --repo /path/to/sdb \
  --diagnose-first --tasks recursive_output terminal_flags
python3 light/experiments/pmai_repo_benchmark.py /tmp/depth9-wide-holdout.json --repo /path/to/sdb \
  --diagnose-first --tasks generated_escapes
```

Run the GPU checks outside the timed workload.

```sh
docker exec inkling-light python3 /work/light/experiments/check_draft_extension.py --timings /tmp/extension-kernel.json
docker exec inkling-light python3 /work/light/experiments/check_routes.py
```
