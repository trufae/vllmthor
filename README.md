# Local LLMs on Jetson AGX Thor

Run optimized language models locally on the 128 GB Jetson AGX Thor Developer
Kit. The scripts start an OpenAI-compatible API using vLLM or NVIDIA's
Thor-optimized llama.cpp container, download the required models, and reuse the
Hugging Face cache between launches.

The default is Qwen3.8-27B with DFlash2 speculative decoding. Most vLLM
profiles use `vllm/vllm-openai:v0.34.0`. Qwen4 and Inkling 2 Mini use their
dedicated `qwen4` and `inkling-2-mini` image tags.

## Available models

| Start command | Model | Download | Thor speed |
| --- | --- | ---: | ---: |
| `./run.sh` | Qwen3.8-27B NVFP4 + DFlash2 | **30.3 GB** | **27.69–34.44 tok/s** |
| `./run-qwen38.sh` | Qwen3.8-27B NVFP4 + DFlash2 | **30.3 GB** | **27.69–34.44 tok/s** |
| `./run-qwen36.sh` | Qwen3.6-35B-A3B NVFP4 + DFlash | **24.3 GB** | **116.5 average; 139.1 peak tok/s** |
| `./run-qwen4.sh` | Qwen4-35B-A3B FP8 + MTP | **60.2 GB** | Not published for Thor |
| `./run-qwen4.sh --thor-dflash2` | Qwen4-35B-A3B FP8 + DFlash2, Mjolnir vLLM | **~61 GB** | **83.9–109.0 tok/s** c1 locally |
| `./run-qwen4-good.sh` | Qwen4-35B-A3B NVFP4 + DFlash2, Mjolnir vLLM | **~48 GB** | [Latin coding measurements on Thor](kernels/qwen4/exuo/TRIALS.md) |
| `./run-ornith.sh` | Ornith 1.5 35B-A3B NVFP4 + DFlash | **24.2 GB** | Not published for Thor |
| `./run-nemotron.sh` | Nemotron Nano 9B v2 NVFP4 | **7.85 GB** | **30 tok/s** |
| `./run-nemotron-lightning.sh` | Nemotron 3.5 Lightning NVFP4 + DSpark | **23.0 GB** | **123.01–138.02 tok/s** |
| `./run-gemma4.sh` | Gemma 4 26B-A4B NVFP4 + MTP | **17.3 GB** | **50 tok/s** c1; **180 tok/s** aggregate c8 |
| `./run-lfm25.sh` | LFM2.5 24B-A2B FP8 | **24.8 GB** | Not published for Thor |
| `./run-inkling-mini.sh` | Inkling 2 Mini NVFP4/MXFP8 + DSpark | **20.2 GB** | Not published for Thor |
| `./run-muse-glimmer.sh` | Muse Glimmer 30B K-Quant + DFlash | **19.8 GB** | **up to 36 tok/s** |
| `./run-glm47flash.sh` | GLM-4.7-Flash 30B-A3B NVFP4 | **20.5 GB** | Not published for Thor |
| `./run-glm45air.sh` | GLM-4.5-Air NVFP4 | **62 GB** | Not published for Thor |

The Qwen4 DFlash2 modes require a [local Mjolnir checkout and image](kernels/qwen4/tuning/README.md#dflash2-on-thor).
`./run-qwen4-good.sh` downloads missing snapshots with `uvx`, replaces the
previous Qwen4 server, reclaims Thor memory with `sudo`, and starts four
slots on **0.0.0.0:8000**. Each request defaults to a 512K context window
(524,288 tokens including output). The API accepts requests without authentication.
Use `QWEN4_HOST=127.0.0.1 ./run-qwen4-good.sh` for local access only.

The full target with Latin DFlash2 had the fastest average time on the
[96-request workload](kernels/qwen4/exuo/TRIALS.md). With no arguments
or `--original`, the 512K Latin launch now uses the same fixed 32 GiB KV
cache as the trials. Set `GPU_MEMORY_UTILIZATION=0.80` alone to restore
automatic sizing on the full model.

The fastest stripped setting for this mix was `--exuo --ple-nvfp4`.
For faster short coding completions, try `--exuo-fast`. To keep eight
active experts on the smaller model use `--exuo --router aligned`. The
[Exuo text-only export](kernels/qwen4/exuo/README.md) saves 4.14 GB
across the two checkpoints and can change answers. It needs `../exuo`
or `EXUO_ROOT`, and 45 GiB of additional space for the initial export.
Use `--exuo` for the padded router. See `../exuo/CLI.md` for setup.

Use `./run-qwen4-good.sh --exuo-plan --threshold 85` to preview a different
cutoff without loading weights. Adding `--ple-nvfp4` to `--exuo` reduces
the 43.53 GB Exuo pair to 34.57 GB. Adding `--experts-per-token 6` or
`4` reduces computation and can hurt accuracy. See the
[measurements, commands and quality checks](kernels/qwen4/exuo/OPTIMIZATION.md).
The [expert report](kernels/qwen4/exuo/results/experts.html)
shows which token pieces reached the 311 removed experts.

The [default Latin profile](kernels/qwen4/tuning/README.md#latin-draft-on-thor)
uses seven proposals, an FP8 draft and Triton draft attention. Its 98,304-ID
shortlist affects proposals only. With `--original` the main model keeps the complete vocabulary.
Latin also retains intermediate prefix checkpoints, fuses normalization with
FP8 quantization for long prompts and tunes the small decode matrices.
The [100K edit benchmark](kernels/qwen4/tuning/THOR_MEMORY.md#editing-long-prompts)
showed the first token arriving in about 3.9 seconds after a late edit,
down from 18–21 seconds. Generation speed varied across runs.
The [Thor tuning lessons](kernels/qwen4/tuning/THOR_LESSONS.md) explain
how to check cache reuse, kernel selection and answer quality.
Use `QWEN4_THOR_LONG=0 ./run-qwen4-good.sh --original` to compare with the previous Latin setup.
Set `QWEN4_DFLASH_TUNING=balanced` for the previous default or `batch` for
three proposals per step. Shorter drafts can slow down predictable JSONL.

`QWEN4_DFLASH_TUNING=compact ./run-qwen4-good.sh` also restricts the target
projection on eligible requests. This experimental option changes the
possible answers, including for English and code. See the
[memory and timing breakdown](kernels/qwen4/tuning/THOR_MEMORY.md) for
the tradeoffs and full-vocabulary fallbacks.
Use `QWEN4_DFLASH_TUNING=stock` to restore the original NVFP4 recipe.
[Local 512K test results](kernels/qwen4/tuning/README.md#local-512k-performance-on-thor)
show total and per-request rates.
Use `./run-qwen4-good.sh --audit` during traffic to check the running context
limit, kernel choices, prefix reuse and draft acceptance. See the [DFlash2 audit](kernels/qwen4/tuning/README.md#audit-the-running-nvfp4-server)
for the PTX comparison. Run `./run-qwen4-good.sh --bench` when the server is idle.
Use `./run-qwen4-good.sh --bench-long` to compare [cold, repeated and edited prompts](kernels/qwen4/tuning/THOR_MEMORY.md#editing-long-prompts)
with 8,192, 32,768 and 102,400 input tokens.
Use `./run-qwen4-good.sh --quality` to compare [short-answer accuracy and
latency](kernels/qwen4/tuning/README.md#chat-quality-and-reasoning-effort)
with thinking disabled, the default high effort, and low effort.

The Ornith, LFM2.5, Inkling, and GLM profiles remain experimental. The throughput
figures in the table come from different workloads.

Bonsai 2 is not listed as a launcher yet because its custom CUDA runtimes have
not been validated on Linux ARM64/Jetson Thor. See the
[Bonsai 2 status](ADVANCED.md#bonsai-2-status).

See [Advanced configuration and tuning](ADVANCED.md) for model details,
context tuning, benchmark notes, power settings, and troubleshooting.

## Requirements

- Jetson AGX Thor with JetPack 7.2
- Docker with the NVIDIA container runtime
- Internet access for the first image and model download
- At least 50 GB of free storage for most profiles
- A Hugging Face token when a selected repository is gated

Check Docker before starting:

```bash
docker --version
docker info | grep -i nvidia
```

## Upgrade JetPack in place

For an existing Thor running JetPack 7.0, `upgrade-jetpack.sh` automates NVIDIA's
supported in-place upgrade to **JetPack 7.1 / L4T r38.4**. It keeps the existing
installation and handles both `.list` and `.sources` APT repositories. This
does not reach the project's JetPack 7.2 target; moving to 7.2.1 requires a
separate installation or a board-specific image-based OTA payload.

Preview the package changes first, then run the upgrade as root:

```bash
./upgrade-jetpack.sh --dry-run
sudo ./upgrade-jetpack.sh
```

The upgrade backs up APT settings and the installed-package list under
`/var/backups`, stops this project's server, and reboots after success. Use
`--no-reboot` to reboot manually. Keep an independent backup of important data;
the configuration backup is not a full-system backup. See NVIDIA's
[in-place upgrade instructions](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_bsp.html#bsp-upgrade).

## Start

Make the scripts executable once:

```bash
chmod +x run*.sh stop.sh clean.sh bench.sh list-models.sh
```

Start the default model:

```bash
./run.sh
```

Or select another model from the table, for example:

```bash
./run-qwen4.sh
./run-gemma4.sh
./run-lfm25.sh
./run-inkling-mini.sh
./run-ornith.sh
./run-muse-glimmer.sh
./run-glm47flash.sh
```

For a gated model:

```bash
export HF_TOKEN=hf_your_token_here
./run-gemma4.sh
```

The launcher runs `docker pull` on every start and reuses cached image layers
and model files. Keep the terminal open and press `Ctrl-C` to stop the server.

After an image-version upgrade, stop the running server with `Ctrl-C` or
[`stop.sh`](#stop) from another terminal, then rerun the same
launcher. It downloads the new image and starts a fresh container using the
existing model cache. Running containers do not upgrade in place. Do not run
`clean.sh` for an upgrade: it also deletes model files. Older image tags remain
on disk until removed. If `SERVER_IMAGE` or `VLLM_IMAGE` is set, update or unset
that override to use the new default.

## Test the API

The default endpoint is `http://localhost:8000/v1`:

```bash
curl http://localhost:8000/v1/models

curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen38",
    "messages": [
      {"role": "user", "content": "Write a short CUDA optimization checklist."}
    ],
    "max_tokens": 256
  }'
```

The API model name changes with the launcher. Query `/v1/models` to see the
active name.

## Benchmark

With a model server running, execute:

```bash
./bench.sh
```

The script discovers the active model, performs a warm-up, runs four chat
queries, and reports prompt tokens, completion tokens, elapsed time, and output
tok/s. It uses the token counts returned in the OpenAI `usage` object and
curl's end-to-end request time.

Run each query twice with longer outputs:

```bash
RUNS=2 MAX_TOKENS=512 ./bench.sh
```

See [Benchmark details](ADVANCED.md#benchmark-script) for all options and how
to interpret the result.

## Common options

Most vLLM profiles process four requests concurrently by default. Qwen4 and
GLM-4.5-Air process two. Additional requests wait in vLLM's queue. To change
the number of active requests, set the following variable.

```bash
MAX_CONCURRENT_REQUESTS=8 ./run.sh
```

Use a shorter context or a different port:

```bash
MAX_MODEL_LEN=32768 MAX_CONCURRENT_REQUESTS=2 ./run.sh
PORT=8080 ./run.sh
```

Store models on NVMe:

```bash
HF_CACHE=/mnt/nvme/huggingface ./run.sh
```

All available overrides and model-specific recommendations are in
[ADVANCED.md](ADVANCED.md).

## Stop

Stop the running server from another terminal:

```bash
./stop.sh
```

The script detects running project containers automatically, including custom
names on containers started by the current launcher. It also recognizes the
standard profile names used by earlier launchers. No environment variables are
needed. Stopping keeps the Docker images and model caches. If no server is
running, the script reports that and exits successfully.

## Clean

### Keep the four-slot Qwen4 server

Run these commands as your normal user. The first previews the cleanup.
The second removes the listed downloads and prunes package caches.

```bash
./clean-qwen4.py
./clean-qwen4.py --apply
```

[The cleanup script](clean-qwen4.py) keeps the Mjolnir image, compile cache,
NVFP4 checkpoint and DFlash2 draft. It leaves containers running. It checks a
fixed list of older Hugging Face models, two GPT-OSS GGUF downloads and
unused upstream vLLM image tags. It also clears pip downloads and uses
`uv cache prune` for unused entries. Other models, Docker volumes, TensorRT
builds and shared Ollama storage stay in place.

The script uses local Docker, the Mjolnir image and `lsof`. Set `HF_CACHE` as
you did at launch if you moved the Hugging Face cache. Avoid a blanket
`hf cache prune` because both pinned snapshots can lack branch references.

### Remove a profile

`Ctrl-C` stops the server but keeps the image and model for the next run.
List every downloaded model, largest first, before deciding what to remove:

```bash
./list-models.sh
```

When models are stored on NVMe, point the listing at the same cache:

```bash
HF_CACHE=/mnt/nvme/huggingface ./list-models.sh
```

Remove everything created for the default profile with:

```bash
./clean.sh
```

Select the profile used by an alternative launcher:

```bash
MODEL_PROFILE=qwen36 ./clean.sh
MODEL_PROFILE=qwen4 ./clean.sh
MODEL_PROFILE=ornith ./clean.sh
MODEL_PROFILE=nemotron ./clean.sh
MODEL_PROFILE=nemotron35 ./clean.sh
MODEL_PROFILE=gemma4 ./clean.sh
MODEL_PROFILE=lfm25 ./clean.sh
MODEL_PROFILE=inkling ./clean.sh
MODEL_PROFILE=muse ./clean.sh
MODEL_PROFILE=glm47flash ./clean.sh
MODEL_PROFILE=glm45air ./clean.sh
```

Use the same cache path when one was supplied at startup:

```bash
HF_CACHE=/mnt/nvme/huggingface MODEL_PROFILE=gemma4 ./clean.sh
```

Cleanup removes the selected container, server image, model files, remote-code
cache, and Xet cache. See [Advanced cleanup](ADVANCED.md#advanced-cleanup) when
the Xet cache is shared with other projects or startup settings were overridden.
