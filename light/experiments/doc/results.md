# Thor measurements

## Checked agent tasks

The running Light defaults finished the Swift Pocket Mai README task in 9.08 s versus stock's 9.04 s. An earlier launch produced a shorter summary and finished in 8.02 s. On an exact file edit through a Swift tool call, Light took 2.54 s versus 4.56 s for stock. Throughput across that task was 214 versus 112 tok/s. On an 84-section configuration edit with one read, the running Light defaults passed 3/3 and reached 272 tok/s across the CLI. Native DSpark on the same server reached 112 tok/s. Three fixed 512-token workloads using identical saved prompt IDs averaged 51.5 tok/s on checked Light and 54.3 on stock. [Pocket Mai timings](../../doc/pmai.md) · [Checked copy experiments](sampling.md) · [Fixed-length control](../results/checked-512.json)

## One engine resident

On the repeated 512-token test with only Light loaded, unchecked generation reached **2,023.9 tok/s** and one repair reached **654.9 tok/s**. The former spent a median 102 ms in the target, 13 ms preparing the adapted model and 131 ms generating draft blocks. A repair sweep took a further 523 ms at the median. This Light run used the 266,240-token server configuration with 16 GiB reserved for teacher KV. The one-client GPU process snapshots reported 36,101 MiB for Light and 79,511 MiB for the separately launched optimized server. These readings describe unified memory at the sampling instant. Each session used its own serving configuration. [Light records](../results/isolated-light.json) · [Resident configuration](../results/isolated-environment.json)

The optimized baseline, run on its own using the same image, tokenizer, prompt IDs and 512-token output budget, achieved **54.27 tok/s**. The measured speedups were **37.29×** unchecked and **12.07×** with one repair. All three runs per workload had the same output digest within each arm. The unchecked code output matched the first four optimized tokens, the repaired output the first eight. [Optimized records](../results/isolated-optimized.json) · [Light records](../results/isolated-light.json)

| Workload | Optimized Inkling, tok/s | Light unchecked, tok/s | Light with one repair, tok/s |
| --- | ---: | ---: | ---: |
| Code | 81.1 | 1,996.1 | 656.0 |
| Prose | 41.1 | 2,017.8 | 652.5 |
| Math | 53.6 | 2,058.6 | 656.2 |
| **Combined** | **54.3** | **2,023.9** | **654.9** |

The isolated natural-stop tests again gave 3/6 short answers correct unchecked, 4/6 after repair and 6/6 with full-answer checking. The six checked requests took a combined 2.25 s. Optimized Inkling also passed all six on its separate run. Four out of four requested short function calls had correct names and values, taking 0.58–6.74 s each. The numeric-only reply to a tool result still failed. A separate source-grounded tool-routing task at 256K also failed. [Optimized short answers](../results/isolated-optimized-quality.json) · [Light short answers](../results/isolated-quality.json) · [Long-context tool](../results/focused-262144-tool.json)

## Original paired run

One Jetson AGX Thor, MAXN power mode, CUDA 13.0, one client, greedy sampling. Both servers received the same rendered prompt IDs, including the direct-answer prefix, and returned exactly 512 generated IDs. Each arm warmed up on each prompt shape. Three measured repetitions rotated request order. Rates divide total returned token IDs by summed client wall time, including HTTP, target prefill, fitting and optional repair. The baseline was the running Triton alignment + INT8 draft and draft-layer profile. Both server processes were resident during the comparison. Measurements exclude service startup. The raw records include output samples, prefix agreement, timing components and four-gram diversity. [Benchmark records](../results/throughput.json) · [Machine and baseline settings](../results/environment.json)

| Workload | Optimized Inkling | Light | Light with one repair |
| --- | ---: | ---: | ---: |
| Code | 82.2 | 1,795.4 | 736.3 |
| Prose | 40.9 | 1,772.3 | 725.6 |
| Math | 53.4 | 1,848.2 | 745.5 |
| **Combined tok/s** | **54.2** | **1,804.7** | **735.7** |
| **Speedup** | **1.0×** | **33.3×** | **13.6×** |

The median fast request spent 148 ms in the full target, 14 ms preparing the localized draft and 131 ms emitting the draft. One repair sweep took a further 420 ms at the median. An earlier cold-shape 512-token request took 145 tokens/s versus 1,529 immediately afterward. Short natural-stop answers often spend most of their time in prefill or checking.

On synthetic BF16 projection inputs, CUDA-event medians for seven head rows were 6.87 ms with the padded vocabulary and 0.35 ms with the shortlist. For eight gate/up rows they were 0.58 ms at full width and 0.029 ms at local width. These are warm microbenchmarks. Sixteen GPU cases checked the custom score kernel against an FP32 reference, including tail masking, tied maxima, repetition counts and changed inputs during graph replay. [GPU results](../results/kernels.json)

## Answer quality and tool calls

| Natural-stop outcome | Optimized Inkling | Light unchecked | One repair | Full answer check |
| --- | ---: | ---: | ---: | ---: |
| Short text tasks passing | 6/6 | 3/6 | 4/6 | 6/6 |
| Total wall time for the six | 1.03 s | 1.42 s | 1.50 s | 2.43 s |

Unchecked Light failed exact copying, sorting and producing a specified JSON object. Repair fixed the object. Checking fixed all three failures on this set. In the 512-token tests, median initial agreement with the optimized output was three tokens unchecked and five with repair. The long code sample diverged after four tokens. A long continuation that compiles and solves its task is a materially harder test than emitting 512 tokens. [Short answers and latencies](../results/quality.json) · [Long output excerpts](../results/throughput.json)

All four requested function calls returned the correct name and typed arguments, including open city names and closed clock settings. The call latencies ranged from 0.77 to 10.75 seconds, including first use of the JSON grammar. All six text-versus-function routing decisions were correct. Five of the six complete interactions met their oracle. In the remaining interaction, the tool reported 23 degrees and the user asked for digits only. Checked Inkling answered `23°C`. This is a real failure of the requested format. [Requests, expected values and actual responses](../results/quality.json)

The fixed-length experiment used a forced token budget and included special IDs in the output count. It amplifies the part of the calculation that Light makes cheap. The practical workload tables report wall time and correctness with natural stops. All experiments used one Thor, one checkpoint and a small set of English prompts. Repeated greedy runs measure timing variation on those prompts. They add no independent quality examples.

The earlier paired timing experiment kept both engines resident and sent requests serially. Both engines drew from Thor’s unified memory. During a subsequent long-context startup the previous port 8000 service exited with code 137. The host log did not establish the cause. The single-engine runs above avoid this overlap. Treat the paired results as historical observations under that configuration. [Machine configuration](../results/environment.json) · [Long-context results](long-context.md)

## Reproducing the experiment with one resident engine

Collect each arm in its own engine session. Both sessions use the same native token IDs and 512-token generation budget. The Light client reads the checked-in prompt IDs by default. To compare against a fresh baseline, supply its saved JSON with `--prompt-file`. Keep the two output files for workload-level comparisons.

With only the standard optimized model running on port 8000, run the following.

```bash
python3 light/experiments/benchmark.py /tmp/optimized.json --engine optimized
python3 light/experiments/quality.py /tmp/optimized-quality.json --engine optimized
```

After the standard server exits, verify that its compute process is gone. Thor uses unified memory. The repository’s cache cleaner drops reclaimable Linux page cache and runs in a loop. If needed, run it with suitable privileges while the GPU is idle, and stop it before launching Light. On this host the cached Inkling model is under `/root/.cache/huggingface`. The `HF_CACHE` launch setting accepts the host path Docker should mount.

With only Light running on port 8001, run the following.

```bash
python3 light/experiments/benchmark.py /tmp/light.json --engine light --prompt-file /tmp/optimized.json
python3 light/experiments/quality.py /tmp/light-quality.json --engine light
python3 light/experiments/check_service.py
docker exec inkling-light python3 /work/light/experiments/check_context.py
docker exec inkling-light python3 /work/light/experiments/check_kernels.py
docker exec inkling-light python3 /work/light/experiments/check_routes.py
```

Run these checks in sequence while the Light server is idle. `check_service.py` exercises the live HTTP API, including streaming text, tool calls and token accounting. `check_context.py` uses the checkpoint tokenizer and parser to exercise serial and parallel tool boundaries, cutoff handling, and the 256K input budget. The two kernel checks compare shortlist scores and expert routing with reference outputs on the GPU.
