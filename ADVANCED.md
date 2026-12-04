# Advanced configuration and tuning

This guide contains the model-specific details and tuning options for the
launchers documented in the [README](README.md). The defaults are intended to
start reliably; change one setting at a time and compare both speed and output
quality.

## Hardware assumptions

The target tested here is the 128 GB Jetson AGX Thor Developer Kit. NVIDIA
specifies a Blackwell GPU, 128 GB of unified LPDDR5X at 273 GB/s, native FP4
acceleration, and a power envelope up to 130 W.

Unified memory means model weights, KV cache, CUDA graphs, the OS, and other
applications use the same pool. A 20 GB model download can require much more
than 20 GB while serving.

## Configuration variables

Every launcher selects a profile and then executes `run.sh`. Environment
variables override that profile's defaults:

| Variable | Qwen3.8 default | Purpose |
| --- | --- | --- |
| `MODEL_PROFILE` | `qwen` | Internal profile selected by the wrapper |
| `SERVER_IMAGE` | `vllm/vllm-openai:v0.34.0` | Profile-specific Docker image |
| `MODEL` | `Inferact/Qwen3.8-27B-NVFP4` | Hugging Face target repository |
| `DRAFT_MODEL` | `incoai/Qwen3.8-27B-DFlash2` | Matching speculative-draft repository |
| `SERVED_MODEL` | `qwen38` | Model name exposed by the API |
| `MAX_MODEL_LEN` | `131072` | Combined prompt and output-token limit |
| `GPU_MEMORY_UTILIZATION` | `0.35` | Unified-memory fraction available to vLLM |
| `MAX_CONCURRENT_REQUESTS` | `4` | Active generation slots (`--max-num-seqs`) |
| `MAX_NUM_SEQS` | unset | Backwards-compatible alias for `MAX_CONCURRENT_REQUESTS` |
| `MAX_NUM_BATCHED_TOKENS` | unset | Optional per-iteration token budget. `run-qwen4.sh` and Ornith default to `8192`, and Inkling defaults to `2048`. |
| `PORT` | `8000` | OpenAI-compatible API port |
| `HF_CACHE` | `$HOME/.cache/huggingface` | Host model-cache directory |
| `VLLM_CACHE` | `$HOME/.cache/vllm/<profile>` | Persistent vLLM compile cache |
| `HF_TOKEN` | empty | Optional Hugging Face access token |
| `CONTAINER_NAME` | profile-specific | Docker container name |
| `MUSE_MODEL_FILE` | `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` | Muse GGUF target selected by llama.cpp |
| `LFM25_SPECULATIVE_CONFIG` | unset | Optional vLLM speculative-decoding JSON for LFM2.5 |

The table shows the default Qwen3.8 values. Each wrapper selects its own model,
draft, image, context, concurrency, memory fraction, and container name before
applying overrides. `GPU_MEMORY_UTILIZATION` is ignored by Muse because that
profile uses llama.cpp. Inkling uses `vllm/vllm-openai:inkling-2-mini` for its
looped architecture. The older `VLLM_IMAGE` variable remains accepted as an
alias for `SERVER_IMAGE`.

Shared profile defaults, including the vLLM image tag, are defined in
[`profiles.sh`](profiles.sh) and loaded by `run.sh`, `stop.sh`, and `clean.sh`.

The shared image is pinned to vLLM 0.34.0. This release removes Model Runner V1
and changes the default cache block size to 64. The launchers keep explicit
`--gpu-memory-utilization` limits to leave unified memory for the OS, rather
than adopting the release's default of sizing an extensible KV cache from all
available GPU memory. See the [vLLM 0.34.0 upgrade notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0).

Multiple overrides can be combined:

```bash
MAX_MODEL_LEN=65536 MAX_CONCURRENT_REQUESTS=2 PORT=8080 ./run.sh
```

## Context and concurrency

A smaller context leaves more KV-cache headroom and usually starts more
reliably:

```bash
# Interactive, low-memory configuration
MAX_MODEL_LEN=32768 MAX_CONCURRENT_REQUESTS=1 ./run.sh

# Balanced long-context configuration
MAX_MODEL_LEN=65536 MAX_CONCURRENT_REQUESTS=2 ./run.sh
```

Current vLLM versions can profile memory and select the largest context that
fits:

```bash
MAX_MODEL_LEN=auto MAX_CONCURRENT_REQUESTS=1 ./run.sh
```

Qwen3.8 supports up to 262,144 tokens. Trying the full window requires
substantially more KV-cache memory:

```bash
MAX_MODEL_LEN=262144 MAX_CONCURRENT_REQUESTS=1 \
GPU_MEMORY_UTILIZATION=0.50 ./run.sh
```

Treat that memory fraction as an experiment. If the process is killed or CUDA
reports an out-of-memory error, lower context or concurrency before raising the
fraction further.

vLLM's HTTP server can accept more requests than this setting. It queues
requests beyond the active slots; `MAX_CONCURRENT_REQUESTS` controls how many
sequences can be processed in one scheduler iteration, not the number of TCP
connections. The pinned vLLM profiles do not impose a separate hard queue
limit.

For latency and throughput:

- `MAX_CONCURRENT_REQUESTS=1` favors one interactive request and reduces graph
  capacity.
- `MAX_CONCURRENT_REQUESTS=4` is the default for all regular vLLM profiles.
- `MAX_CONCURRENT_REQUESTS=8` may improve aggregate throughput but uses more
  memory and can increase individual-request latency.
- Prefix caching is already enabled and helps when requests share a long,
  identical prefix.
- Speculative decoding uses extra memory for a draft model in exchange for
  faster target-model decoding.

Muse is different: llama.cpp divides `--ctx-size` across its parallel slots.
The default is one 131,072-token slot. Four parallel clients receive roughly
32K tokens each:

```bash
MAX_CONCURRENT_REQUESTS=4 ./run-muse-glimmer.sh
```

## Storage and downloads

Put the Hugging Face cache on a fast NVMe drive to improve download and model
load times:

```bash
HF_CACHE=/mnt/nvme/huggingface ./run.sh
```

Use the same value when cleaning:

```bash
HF_CACHE=/mnt/nvme/huggingface ./clean.sh
```

Download sizes in the README are decimal GB and exclude the Docker image,
Hugging Face/Xet metadata, KV cache, CUDA graphs, and runtime allocations. A
plus sign separates target, projector, or speculative-draft artifacts. Muse's
19.8 GB total includes the selected 17 GB target, vision projector, and DFlash
drafter rather than every quantization in its 39.4 GB repository.

## Power and benchmarking

Inspect the active mode before benchmarking:

```bash
sudo /usr/sbin/nvpmodel -q
```

On the T5000 development kit, mode `1` is NVIDIA's sustained 120 W profile and
mode `0` is experimental MAXN. MAXN is not guaranteed to be faster under every
workload and is not recommended for prolonged heavy use. For a short,
controlled benchmark, choose the power mode first and then pin clocks and
cooling:

```bash
sudo /usr/bin/jetson_clocks --fan
sudo tegrastats
```

Changing power modes after clocks have been pinned requires a reboot. Restore
the previous clock settings with:

```bash
sudo /usr/bin/jetson_clocks --restore
```

The speeds in the README are published output/decode figures, not a controlled
comparison across every model. Qwen3.8 and Nemotron Lightning are NVIDIA
Jetson workload ranges. Qwen3.6 is a community single-Thor, 120 W,
concurrency-1 coding result. Nemotron Nano and Gemma 4 are NVIDIA Thor T5000
vLLM results; Gemma's concurrency-8 value is aggregate throughput. Muse is
NVIDIA's “up to” result with DFlash. Prompt length, output length, power mode,
software version, and speculative-token acceptance all affect performance.

There is no defensible published Thor result for either GLM profile, so no
estimate is presented as a benchmark.

## Benchmark script

`bench.sh` sends four sequential chat-completion requests through curl. It
auto-detects the first model returned by `/v1/models`, performs one warm-up
request, and reads `usage.prompt_tokens` and `usage.completion_tokens` from
each response.

```bash
./bench.sh
```

The reported rate is:

```text
completion_tokens / curl time_total
```

This is end-to-end output throughput. It includes HTTP handling, prompt
prefill, and generation, so it is more representative of client-observed speed
than raw decode throughput. The standard OpenAI response provides token counts
but not a portable per-request decode timer. Using curl timing also keeps the
script compatible with the llama.cpp Muse profile.

Available overrides:

| Variable | Default | Purpose |
| --- | --- | --- |
| `BASE_URL` | `http://localhost:8000/v1` | OpenAI-compatible API base URL |
| `MODEL` | auto-detected | API model name to request |
| `API_KEY` | empty | Optional bearer token |
| `RUNS` | `1` | Repetitions of each of the four prompts |
| `MAX_TOKENS` | `256` | Maximum completion tokens per request |
| `TEMPERATURE` | `0` | Sampling temperature |
| `REQUEST_TIMEOUT` | `600` | Curl timeout in seconds |
| `WARMUP` | `1` | Set to `0` to skip the warm-up request |

Examples:

```bash
RUNS=3 MAX_TOKENS=512 ./bench.sh
MODEL=gemma4 ./bench.sh
BASE_URL=http://192.168.1.20:8000/v1 ./bench.sh
```

For comparable results, keep power mode, clocks, context size, concurrency,
and background load constant. The script is sequential and measures
single-request behavior; it does not measure multi-client aggregate
throughput.

## Model-specific notes

### Bonsai 2 status

Bonsai 2 is attractive for Thor: the official 27B ternary model is only 5.95
GB in PTQ1_0 or 7.21 GB in PQ2_0, and Prism recommends PQ2_0 for Blackwell.
However, it is not currently a drop-in model for either runtime in this
repository:

- The GGUF files require Prism ML's llama.cpp fork. Stock llama.cpp rejects the
  fork-specific formats, so NVIDIA's standard Thor llama.cpp image cannot load
  them.
- Prism's prebuilt matrix includes Linux ARM64 CPU and Linux x64 CUDA, but not
  Linux ARM64 CUDA. Thor would currently require an unvalidated source build of
  the custom CUDA runtime.
- The separate Bonsai 2 vLLM plugin requires vLLM 0.29.0 and has only been
  validated on Linux x86_64 with one A100 and one executing request. Its own
  documentation says simultaneous GPU batching is not validated.

For those reasons there is no `run-bonsai2.sh` yet. Merely pointing `MODEL` at
the repository would either fail to load or use the wrong kernels. Once Prism
publishes a Linux ARM64 CUDA build or confirms the vLLM plugin on Jetson Thor,
the 7.21 GB PQ2_0 path is the first one to revisit. There is currently no
published Thor tokens/s result.

### Qwen3.8-27B

The default profile uses an NVFP4 target, FP8 KV cache, DFlash2 with seven
speculative tokens, a 131K context, and four sequences. It is text-only even if
a compatible target repository contains multimodal components.

NVIDIA also publishes `nvidia/Qwen3.8-27B-NVFP4`. It is compatible enough to
test as a target override:

```bash
MODEL=nvidia/Qwen3.8-27B-NVFP4 ./run.sh
MODEL=nvidia/Qwen3.8-27B-NVFP4 ./clean.sh
```

Compare both correctness and throughput before changing the permanent default.

### Qwen3.6-35B-A3B

This profile uses NVIDIA's NVFP4 target and the matching Z-Lab DFlash draft.
The Thor configuration uses Marlin MoE, FlashAttention, a 65K context, four
sequences, and 12 speculative tokens. Its draft KV cache stays at `auto`
because quantized draft KV has caused compatibility failures in tested builds.

```bash
./run-qwen36.sh
```

It is configured for text-only serving. A community single-Thor configuration
reported 116.5 output tok/s averaged across four coding workloads and a 139.1
tok/s peak.

### Qwen4-35B-A3B

```bash
./run-qwen4.sh
```

The `qwen4` API model uses the official FP8 checkpoint and the dedicated
`vllm/vllm-openai:qwen4` ARM64 image. The checkpoint includes a native MTP
draft. The profile uses Qwen4's reasoning and tool-call parsers. [vLLM Qwen4 serving recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)

The launcher defaults to a 524,288-token context and an 8,192-token scheduling
budget. Set `MAX_MODEL_LEN=1048576` to use the model's full 1M context.

Set `QWEN4_MTP_TOKENS=2 ./run-qwen4.sh` to try two proposals per step or set
`QWEN4_MTP_TOKENS=0` to disable speculative decoding. An explicitly set
`QWEN4_SPECULATIVE_CONFIG` takes precedence.

Set `QWEN4_KV_CACHE_BYTES` to reproduce a measured KV-cache reservation. vLLM
uses the explicit byte budget for KV allocation when this setting is present.

Run `./run-qwen4.sh --thor-tuned` to reproduce the measured serving profile.
It loads the tuned expert tiles and reserves 28.21 GiB for KV at the default
512K context. `--thor-fast` also loads the custom Python kernel overrides.
[Thor benchmark results](kernels/qwen4/tuning/README.md)

The release image ships with CUDA 13.2. If the NVIDIA container runtime
rejects the official image on Thor because of its CUDA 13.2 requirement, the
launcher retries with a CUDA 13.0 minimum and runs a PyTorch kernel before
proceeding. This uses the host driver through CUDA minor-version compatibility.
The fallback uses Triton for vision attention because the default FlashAttention
kernel depends on newer PTX support.
Some newer CUDA features and PTX can still require a newer driver. JetPack 7.2
or later provides native CUDA 13.2 or newer. [NVIDIA CUDA minor-version
compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
[Jetson AGX Thor setup](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/quick_start.html)

The Thor profile uses a BF16 attention KV cache and an FP8 sparse indexer
cache. The wrapper defaults to a 1,048,576-token context and four active
requests. Set `MAX_MODEL_LEN` or `MAX_CONCURRENT_REQUESTS` to adjust them.
It uses a 4,096-token batch budget and a 65% vLLM GPU memory budget. The 60.2 GB
checkpoint includes a 20.5 GB N-gram table that vLLM places in host RAM by
default. Allow space for both the checkpoint and the Docker image. [Qwen4 FP8
checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)

The launcher downloads Qwen4 over HTTP by default. In a terminal, Hugging Face
shows byte progress alongside the completed-file count. Set
`HF_HUB_DISABLE_XET=0` to use Xet.

### Ornith 1.5 35B-A3B

This profile pairs Ornith's official NVFP4 target with its matching DFlash
draft. Ornith 1.5 is a reasoning-oriented coding and agentic model derived from
the Qwen3.5 MoE architecture: it has about 35B total parameters and activates
about 3B per token. The launcher exposes reasoning and tool calls through the
Qwen parsers and serves the language model only.

```bash
./run-ornith.sh
```

The DFlash authors validate vLLM 0.28.0 with eight speculative tokens and a
32K context. This profile keeps the validated eight-token draft block but
defaults to a 65,536-token context on Thor. It also raises vLLM's per-iteration
token budget from 2,048 to 8,192 so speculative decoding does not reduce the
scheduler below vLLM's recommended performance threshold. Increasing it further
can improve long-prompt or concurrent throughput at the cost of greater
temporary memory use and potentially worse interactive latency:

```bash
MAX_NUM_BATCHED_TOKENS=16384 ./run-ornith.sh
```

The official checkpoint is W4A16 NVFP4: the weights are FP4, but the activations
remain BF16. vLLM therefore uses its weight-only Marlin kernel and emits a
generic warning about native FP4 support. This does not mean Thor lacks FP4
hardware; native FP4 MoE execution requires a W4A4 checkpoint with quantized
activations. Selecting a CUTLASS or FlashInfer FP4 backend cannot convert the
checkpoint at load time. A W4A4 re-quantization of the original BF16 Ornith
model is required to remove that limitation. The launcher enables Marlin's
experimental atomic-add reduction because Ornith's small expert dimensions meet
vLLM's optimization guard. Disable it for an A/B comparison with:

```bash
VLLM_MARLIN_USE_ATOMIC_ADD=0 ./run-ornith.sh
```

The first startup compiles model graphs and may spend around 30 seconds in
`torch.compile`. The launcher persists `/root/.cache/vllm` in a profile-specific
host directory, so later containers can reuse compatible compiled artifacts.
The Triton `tl.make_block_ptr` deprecation notice during compilation is emitted
by an upstream kernel and does not affect serving.

The profile also overrides the checkpoint's FP8 KV-cache metadata with BF16:
vLLM's FlashAttention implementation only supports FP8 KV cache on SM90 and
SM100, not Thor's SM110a GPU. The model itself supports up to 262,144 tokens,
so longer contexts can be tested with fewer active requests:

```bash
MAX_MODEL_LEN=131072 MAX_CONCURRENT_REQUESTS=1 ./run-ornith.sh
```

Treat the profile as experimental until the exact target/draft pair is tested
on Thor. There is currently no published Thor throughput result.

### Nemotron Nano 9B v2

The official model card lists Jetson AGX Thor as tested hardware. This is the
smallest profile and is useful when latency and memory headroom matter most.
The runner enables the float32 Mamba SSM cache required by the model card.

```bash
MAX_MODEL_LEN=65536 MAX_CONCURRENT_REQUESTS=2 ./run-nemotron.sh
```

Its tool-call parser is a Python plugin shipped in the model repository rather
than the Qwen parser.

### LFM2.5 24B-A2B

This is Liquid AI's largest LFM2.5 MoE checkpoint, post-trained for agentic
workloads: 24.0B total parameters, 2.45B active per token, and a 131,072-token
context window. It is a reasoning-only model and always emits a thinking trace
before its answer. All experts remain resident, so its memory requirement
follows the full model size even though decode compute follows the smaller
active-parameter count. The profile uses Liquid AI's official block-quantized
W8A8 FP8 checkpoint, a roughly 24.8 GB download. FP8 halves the weight traffic
and storage compared with the 48.0 GB BF16 checkpoint while retaining BF16 for
layers excluded from quantization.

```bash
./run-lfm25.sh
```

The profile follows the official vLLM recipe with compressed-tensors kernel
selection, the Qwen3 reasoning parser, and native `lfm2` tool-call parser. vLLM
selects the FP8 linear and MoE kernels at load time rather than pinning a
Hopper-only backend on Thor's Blackwell GPU. On Thor it defaults to four active
sequences, an 8,192-token scheduler budget, and 40% GPU-memory utilization.
That leaves room for the FP8 weights, KV cache, and runtime allocations while
retaining most unified memory for the OS. For a single interactive client,
reduce the active slots:

```bash
MAX_CONCURRENT_REQUESTS=1 ./run-lfm25.sh
```

Liquid AI recommends `temperature=0.1`, `top_k=50`, and
`repetition_penalty=1.05` per request. Those sampling values are deliberately
not server defaults, so clients remain free to select greedy or task-specific
sampling.

Liquid AI lists an LFM2.5 24B DSpark draft as coming soon, and no compatible
EAGLE checkpoint is currently published. Both approaches require a draft
trained for this exact verifier, so the profile does not pair the 24B target
with an unrelated draft. Target-only n-gram speculation is available for
repetitive prompts and code workloads without another checkpoint:

```bash
LFM25_SPECULATIVE_CONFIG='{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":5}' \
./run-lfm25.sh
```

N-gram acceptance is workload-dependent, so benchmark it before making it a
default. The same variable can accept a DSpark or EAGLE vLLM configuration once
a verifier-specific checkpoint is published and tested. Treat the entire
profile as experimental because this new checkpoint has not been validated on
Jetson AGX Thor.

### Inkling 2 Mini

For text generation and Swift Pocket Mai tool calls, the experimental Light
server uses this checkpoint with a 256K context window on port 8001. Its guide
covers startup, checked decoding, and benchmarks against this stock profile.
[Inkling Light guide](light/doc/intro.md)

This profile serves Thinking Machines Lab's official mixed NVFP4/MXFP8
checkpoint with text and image inputs. The roughly 20.2 GB download includes
the DSpark draft in `mtp.safetensors`; no separate `DRAFT_MODEL` is needed.
It follows the [vLLM launch recipe](https://vllm-project.github.io/2026/11/20/inkling2-mini.html)
with Inkling reasoning and tool-call parsers, seven speculative tokens, and
probabilistic draft sampling.

```bash
./run-inkling-mini.sh
```

The API model name is `inkling-mini` and the management profile is `inkling`.
The dedicated `vllm/vllm-openai:inkling-2-mini` image has a Linux ARM64 build.
Keep that image unless an override also supports `Inkling2LoopForConditionalGeneration`;
the regular vLLM image pinned by this project predates Mini's release.

Thor defaults are a 127,536-token context, four active requests, 50% GPU-memory
utilization, BF16 KV cache, and a 2,048-token scheduler budget. The smaller
batch budget limits the looped model's convolution-state cache requirements.
On Thor, the launcher applies a compatibility fix inside each new container
to select FlashAttention 2 for the vision encoder. The dedicated image otherwise
hard-codes Hopper's FlashAttention 3 on SM110, causing
`hopper/flash_fwd_launch_template.h:172: no kernel image is available for execution on the device`
during image-encoder profiling. Inkling uses a custom vision implementation, so
`--mm-encoder-attn-backend` does not change this selection. The fix preserves
image inputs and leaves other GPUs on their existing paths; it does not rebuild
the Docker image or clear the model cache. A small BF16 vision-attention CUDA
check runs before model loading. The patch stops with an explanation if the
upstream source no longer matches a known version.
See the [upstream vision implementation](https://github.com/vllm-project/vllm/blob/refs/pull/69028/head/vllm/models/inkling2/nvidia/vision.py)
and [FlashAttention build configuration](https://github.com/vllm-project/flash-attention/blob/main/CMakeLists.txt).

The native fused `inkling2_conv_mix` kernel is also built only for SM90a and
SM10x. On Thor it fails at `csrc/inkling2/conv_mix.cu` during decoder profiling.
The same startup helper enables upstream's existing Triton `short_conv` plus
`attn_res` fallback for SM110, preserving the convolution cache, residual
updates, and FP32 loop-message outputs. A small CUDA check exercises both the
normalized BF16 and raw FP32 output paths before model loading. See the
[upstream convolution dispatch](https://github.com/vllm-project/vllm/blob/refs/pull/69028/head/vllm/models/inkling2/nvidia/ops/conv_mix.py).

DSpark's cache writes also use vLLM's Triton writer on Thor, preserving the
interleaved K/V layout and skipping padded slots. This avoids the native
`reshape_and_cache_flash` kernel, whose missing architecture coverage is
reported for this exact image digest in [vLLM issue #69081](https://github.com/vllm-project/vllm/issues/69081).
A CUDA check verifies both real and padded cache slots before model loading.

The helper also replaces Inkling's native MoE row-alignment call with a
fixed-shape PyTorch implementation on Thor. An unsupported native alignment
launch can leave uninitialized row indices for Humming and surface later as
a CUDA error in `swiglu` or an allocation. The replacement retains expert
grouping, block padding, flattened route indices, and invalid-route filtering
without CPU transfers or data-dependent output shapes. Humming still performs
the quantized GEMMs. Startup checks cover NVFP4 and MXFP8 expert projections
with synchronization between stages, so any remaining GPU error is localized
before model loading. The portable alignment may be slower than a native
Thor build.

The Inkling wrapper enables Triton alignment and INT8 draft projections,
including draft layers. Explicit environment values override these choices.
The fallback defaults in `run.sh` are:

| Variable | Default | Effect |
| --- | --- | --- |
| `INKLING_MOE_ALIGNMENT` | `torch` | Set `triton` for stable expert grouping in two kernel launches for up to 256 routed rows, or three launches for larger batches |
| `INKLING2_DRAFT_QUANT` | `off` | Set `int8` for separate INT8 copies of the draft LM head and Markov-fold projection |
| `INKLING2_DRAFT_QUANT_LAYERS` | `0` | With INT8 enabled, set `1` to include the draft attention and MLP projections |

Enable both optimizations, including the draft layers:

```bash
INKLING_MOE_ALIGNMENT=triton INKLING2_DRAFT_QUANT=int8 \
  INKLING2_DRAFT_QUANT_LAYERS=1 ./run-inkling-mini.sh
```

The target model's weights remain unchanged. The draft keeps its original
BF16 weights for larger batches and creates separate quantized copies for
batches of at most 64 rows. Derived copies are refreshed in place when model
weights are reloaded, preserving addresses used by CUDA graphs. The extra
copies consume memory and can reduce the available KV cache.

The INT8 port uses the
[DGX Spark recipe](https://github.com/sxuff/inkling-2-mini-spark), with its exact
DSpark source changes checked before application and the Thor cache-writer
fix preserved. Attribution and the Apache license are in `inkling_kernels/`.
For a baseline run through the wrapper, explicitly set `INKLING_MOE_ALIGNMENT=torch`,
`INKLING2_DRAFT_QUANT=off`, and `INKLING2_DRAFT_QUANT_LAYERS=0`.

On older Thor BSPs, memory can stay occupied after a CUDA server exits.
NVIDIA tracks this as issue 5661165 in the
[Jetson Linux release notes](https://docs.nvidia.com/jetson/archives/r38.4/ReleaseNotes/Jetson_Linux_Release_Notes_r38.4.pdf#page=11).
After stopping the server, reclaim those cached pages before restarting:

```bash
sudo ./reclaim-thor-memory.sh
```

This runs NVIDIA's `sync` and `drop_caches=3` workaround and prints memory
before and after reclamation. In this setup it recovered available RAM from
49 GiB to 119 GiB without restarting the machine. For controlled comparisons,
reclaim memory before every server arm and report cold and warm requests
separately; cached compilation can otherwise look like an inference speedup.

Validation on Thor: 29 routing cases matched the portable implementation
exactly on the GPU, including invalid routes, skewed expert counts, chunk
boundaries, and 16,384 routed rows. CUDA graph replay with changed routes
passed for decode and prefill sizes. Ten INT8 projections with and without
bias matched the dequantized reference within BF16 tolerance. Offline SM110
compilation and routing through Triton's CPU interpreter also passed.
These checks do not establish full-server throughput or sampled-generation
behavior. Run the CUDA/PyTorch integration tests in the model image:

```bash
docker run --rm --runtime nvidia --ipc=host \
  -v "$PWD:/work" -w /work --entrypoint python3 \
  vllm/vllm-openai:inkling-2-mini -m unittest discover -s tests -v

docker run --rm --runtime nvidia --ipc=host \
  -v "$PWD:/work" -w /work --entrypoint python3 \
  vllm/vllm-openai:inkling-2-mini bench-inkling-kernels.py
```

`tests/check_inkling_kernels.py --interpret` and `--compile` run the offline
checks with PyTorch and Triton installed. `tests/check_inkling_driver.py`
executes the compiled kernels directly through libcuda and needs only CPU
PyTorch, Triton, and access to the NVIDIA device.

For a server comparison, keep the image, context, concurrency, batch budget,
prompt set, and temperature fixed. Run the original configuration first:

```bash
python3 bench-inkling.py /tmp/inkling-baseline.json
```

Restart with only Triton alignment enabled, then with INT8 heads enabled,
then with INT8 draft layers enabled as well. Benchmark each configuration:

```bash
python3 bench-inkling.py /tmp/inkling-candidate.json \
  --compare /tmp/inkling-baseline.json
```

The benchmark sends three prompts three times, with greedy sampling and
512 generated tokens per request, and checks hashes of both reasoning and
answer text. It reports first-token latency, end-to-end throughput, and a
decode-rate estimate. The estimate uses first/last text-chunk timestamps;
SSE can group speculative tokens, so it is not an exact per-token timer.
Repeat the baseline after the candidates to check clock/temperature drift.
Sampled workloads can be timed separately with `--temperature 1` and no
hash comparison; the speedup on greedy prompts need not carry over.

The model advertises a 1,048,576-token window, but longer contexts need more
cache memory. Start with one active request when increasing context:

```bash
MAX_MODEL_LEN=131072 MAX_CONCURRENT_REQUESTS=1 ./run-inkling-mini.sh
MODEL_PROFILE=inkling ./clean.sh
```

Upstream validates Blackwell, Hopper, and DGX Spark. The image and exact
kernels remain unvalidated on Thor's SM110a GPU, so this profile is
experimental and has no published Thor throughput result.

### Nemotron 3.5 Lightning

This profile follows NVIDIA's Jetson recipe: NVFP4 target, matching DSpark
draft, FP8 KV cache, Marlin MoE, FlashInfer Mamba, stochastic rounding, and the
Nemotron reasoning parser. It defaults to a 128K context and four sequences.

```bash
MAX_MODEL_LEN=65536 MAX_CONCURRENT_REQUESTS=1 ./run-nemotron-lightning.sh
```

NVIDIA measured 123.01–138.02 output tok/s across representative writing,
reasoning, summarization, and RAG workloads.

### Gemma 4 26B-A4B

This is the useful high-end Gemma 4 choice for Thor: it has roughly 25.8B total
parameters but activates about 3.8B per token. The profile follows NVIDIA
Jetson AI Lab's Thor recipe with the Red Hat NVFP4 target, Google's 0.87 GB MTP
assistant, Gemma reasoning and tool parsers, and thinking enabled in the chat
template.

The model supports text and images and advertises a 256K context, but the
launcher starts with NVIDIA's validated 8K setting:

```bash
MAX_MODEL_LEN=32768 MAX_CONCURRENT_REQUESTS=1 ./run-gemma4.sh
```

Access to Google's assistant repository may require accepting its Hugging Face
terms and exporting `HF_TOKEN`. NVIDIA reports 50 output tok/s at concurrency
1 and 180 aggregate tok/s at concurrency 8 on its Thor T5000 workload.

### Muse Glimmer 30B

Muse uses NVIDIA's Thor-optimized llama.cpp container instead of vLLM. The
profile loads Meta's 16.8 GB K-Quant target and automatically discovers the
vision projector and DFlash drafter in the same repository. NVIDIA reports up
to 36 output tok/s on Thor with DFlash.

Reasoning is always active. Add one of these lines to the system prompt to
control its depth:

```text
Reasoning strength: low
Reasoning strength: medium
Reasoning strength: high
Reasoning strength: xhigh
```

The launcher uses port 8000 for consistency with the vLLM profiles, although a
standalone llama.cpp server commonly defaults to 8080.

### GLM-4.7-Flash

`GadflyII/GLM-4.7-Flash-NVFP4` is a community mixed-precision quantization of
the 30B-A3B model. Feed-forward experts use FP4 while attention remains BF16.
The checkpoint is about 20.5 GB and targets vLLM on Blackwell-class GPUs, but
this exact build has no published Jetson Thor validation.

The profile uses the GLM 4.7 tool parser, GLM 4.5 reasoning parser, its built-in
one-token MTP head, and disables the unsupported FlashInfer FP4 MoE path on
Thor's SM110a GPU. It starts at 32K context:

```bash
MAX_MODEL_LEN=65536 MAX_CONCURRENT_REQUESTS=1 ./run-glm47flash.sh
```

Treat it as experimental until it passes representative prompts, tool calls,
and sustained-load testing on the board.

### GLM-4.5-Air

`Firworks/GLM-4.5-Air-nvfp4` is a community checkpoint whose model card
contains a single-device DGX Spark recipe. It was tested on B200 rather than
Jetson Thor, so kernel compatibility, memory use, and speed are not guaranteed.
The profile starts eagerly at 32K context and two active sequences.

If it fails while loading, avoid repeatedly raising the memory fraction until
the OS swaps. Use GLM-4.7-Flash, Nemotron, or Qwen instead.

## Advanced cleanup

`clean.sh` removes the selected profile's container, server image, model
repository caches, remote-code cache, vLLM compile cache, and shared Xet cache.
The Xet cache can be shared by unrelated Hugging Face repositories; preserve it
when needed:

```bash
KEEP_XET_CACHE=1 ./clean.sh
```

For safety, cleanup preserves a custom `VLLM_CACHE`; remove that directory
separately when it is no longer shared or needed.

If the server was launched with overrides, pass the same values to the cleaner:

```bash
MODEL=org/target-model \
DRAFT_MODEL=org/matching-draft-model \
SERVER_IMAGE=some/image:tag \
HF_CACHE=/mnt/nvme/huggingface \
CONTAINER_NAME=custom-server \
./clean.sh
```

The cleaner removes only the selected Hugging Face model repositories, but it
does remove the selected Docker image even if another project uses the same
tag.

## Network exposure

The containers use host networking and listen on `0.0.0.0`. No API key is
configured, so the service may be reachable from the LAN. Use a firewall or
add the server's API-key option before exposing it beyond a trusted network.

## Troubleshooting

### Docker cannot see NVIDIA

Confirm that `docker info` reports the NVIDIA runtime. Repair the JetPack or
NVIDIA container-runtime installation before changing model settings.

### CUDA runs out of memory or the process is killed

Try, in order:

1. Lower `MAX_MODEL_LEN`.
2. Set `MAX_CONCURRENT_REQUESTS=1`.
3. Close other GPU and memory-heavy applications.
4. Lower `GPU_MEMORY_UTILIZATION` if the OS is under memory pressure.
5. Raise it slightly only if vLLM reports that its configured fraction is too
   small while the rest of the system has enough free memory.

### Port 8000 is already in use

```bash
PORT=8080 ./run.sh
```

Host networking means no Docker `-p` mapping is required.

### Startup appears stuck

The first run can download tens of gigabytes. Check storage and network
activity, and inspect the cache size from another terminal:

```bash
du -sh "${HF_CACHE:-$HOME/.cache/huggingface}"
```

## References

- [NVIDIA Jetson Thor specifications](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/)
- [Jetson Thor power and performance guide](https://docs.nvidia.com/jetson/archives/r38.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html)
- [vLLM serve options](https://docs.vllm.ai/en/latest/cli/serve/)
- [vLLM 0.34.0 release and upgrade notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)
- [Jetson AI Lab benchmark data](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab/blob/main/src/data/benchmarks.json)
- [Default Qwen3.8 NVFP4 checkpoint](https://huggingface.co/Inferact/Qwen3.8-27B-NVFP4)
- [NVIDIA Qwen3.8 NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)
- [Qwen3.8 DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)
- [NVIDIA Qwen3.6-35B-A3B NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)
- [Qwen3.6 DFlash draft](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)
- [Thor Qwen3.6 deployment notes](https://huggingface.co/patrickbdevaney/qwen-3.6-35b-a3b-dflash-jetson-agx-thor)
- [Ornith 1.5 35B-A3B NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4)
- [Ornith 1.5 35B-A3B DFlash draft](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-DFlash)
- [NVIDIA Nemotron Nano 9B v2 NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4)
- [Liquid AI LFM2.5 24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B)
- [Liquid AI LFM2.5 24B-A2B FP8](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8)
- [Thinking Machines Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [vLLM Inkling 2 Mini launch recipe](https://vllm-project.github.io/2026/11/20/inkling2-mini.html)
- [Inkling 2 Mini Docker image manifests](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/inkling-2-mini)
- [NVIDIA Nemotron 3.5 Lightning NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)
- [NVIDIA Jetson reasoning-model deployment guide](https://developer.nvidia.com/blog/frontier-reasoning-reaches-the-edge-how-to-deploy-and-optimize-models-on-nvidia-jetson/)
- [Jetson AI Lab Gemma 4 recipe](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab/blob/main/src/content/models/gemma4-26b-a4b.md)
- [Gemma 4 NVFP4 checkpoint](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)
- [Gemma 4 MTP assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant)
- [Jetson AI Lab Muse Glimmer recipe](https://www.jetson-ai-lab.com/models/muse-glimmer-30b/)
- [Official Muse Glimmer GGUF repository](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF)
- [GLM-4.7-Flash model card](https://huggingface.co/zai-org/GLM-4.7-Flash)
- [Experimental GLM-4.7-Flash NVFP4 checkpoint](https://huggingface.co/GadflyII/GLM-4.7-Flash-NVFP4)
- [Experimental GLM-4.5-Air NVFP4 checkpoint](https://huggingface.co/Firworks/GLM-4.5-Air-nvfp4)
- [Official Bonsai 2 GGUF model](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
- [Prism ML Bonsai demo and runtime matrix](https://github.com/PrismML-Eng/Bonsai-demo)
- [Experimental Bonsai 2 vLLM plugin](https://github.com/wonder-dot-ai/bonsai2-vllm-plugin)

Model cards and runtime flags were last checked on 2026-10-05; the LFM2.5 24B
profile was checked on 2026-10-17 and Inkling 2 Mini on 2026-11-21. Recheck the
linked source before downloading a large checkpoint after upgrading vLLM or
JetPack.
