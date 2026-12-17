#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FIXES_DIR="$SCRIPT_DIR/kernel/fixes"

usage() {
	cat <<'EOF'
Usage: ./run-qwen4.sh [--thor-tuned | --qsa-fixes | --thor-fast | --thor-dflash2 | --thor-dflash2-nvfp4 | --help]

Serve Qwen4-35B-A3B with vLLM on Jetson AGX Thor.

Launch modes
  No flag        Use the image's kernels and MoE tile defaults.
  --thor-tuned   Load measured FP8 expert tiles and use the 512K memory settings below.
  --qsa-fixes    Load all bundled Python overrides with the default memory settings.
  --thor-fast    Combine --thor-tuned with the Python overrides from --qsa-fixes.
  --thor-dflash2 Use the Mjolnir Thor build and RadixArk DFlash2 with FP8.
  --thor-dflash2-nvfp4  Use the Mjolnir Thor build with RadixArk NVFP4 and DFlash2.
  -h, --help     Show this help and exit.

Environment options
  MAX_MODEL_LEN             524288 tokens (512K), including the response.
  MAX_CONCURRENT_REQUESTS   4 active requests. MAX_NUM_SEQS is an alias.
  MAX_NUM_BATCHED_TOKENS    8192 tokens per scheduler iteration.
  QWEN4_MTP_TOKENS          2 draft proposals per step. Set 0 to disable MTP.
  QWEN4_SPECULATIVE_CONFIG  vLLM JSON that overrides QWEN4_MTP_TOKENS.
                            Set it to an empty string to disable speculation.
  QWEN4_ENGRAM_CONFIG       vLLM JSON for the n-gram embedding table. Use
                            '{"cpu_offload":false}' to keep it on the GPU.
  QWEN4_TEXT_ONLY           Set 1 to load only the language model.
  GPU_MEMORY_UTILIZATION    0.65 by default. Tuned modes use 0.55 at 512K.
  QWEN4_KV_CACHE_BYTES      Fixed KV cache size in bytes. Tuned modes default to
                            30291361043 (28.21 GiB) at 512K. vLLM sizes the cache
                            automatically when no fixed size is set.
  PORT                      8000 for the OpenAI-compatible API.
  CONTAINER_NAME            qwen4-vllm.
  SERVER_IMAGE              vllm/vllm-openai:qwen4. VLLM_IMAGE is an alias.

Kernel options
  QWEN4_MOE_CONFIG_DIR      Directory of expert tile JSON files. Tuned modes
                            default to kernels/qwen4/tuning/moe-config.
  QWEN4_PY_OVERRIDES        Directory of Python replacements with package-relative
                            paths. --qsa-fixes and --thor-fast use kernel/fixes.
  QWEN4_PTX_OVERRIDES       Directory of compiled Triton PTX replacements.
                            See kernels/qwen4/README.md for the file layout.
  QWEN4_GDN_DECODE_KERNEL   triton (default) or cuda (experimental).
  QWEN4_GDN_STATE_DTYPE     Override the recurrent state dtype. The original FP8
                            image uses checkpoint FP32 and Mjolnir recipes use BF16.

  The original image uses BF16 for the main KV cache and FP8 for the QSA index.
  The experimental CUDA GDN and BF16 state settings changed numerical outputs.

DFlash2 options
  QWEN4_MJOLNIR_DIR        Mjolnir checkout, default ~/.cache/vllmqwen/mjolnir.
  SERVER_IMAGE             Local image built from that checkout. DFlash2 modes
                           default to vllmqwen-mjolnir:qwen4-pr92.
  HF_CACHE                 Host Hugging Face cache root. DFlash2 needs the
                           pinned target and draft snapshots under its hub directory.
  VLLM_CACHE               DFlash2 compile cache, default ~/.cache/vllm/qwen4-mjolnir.
  QWEN4_HOST               DFlash2 bind address, default 127.0.0.1.
  QWEN4_CUDA_COMPAT        Set 1 on Thor with a CUDA 13.0 driver to permit the
                           CUDA 13.2 image to use CUDA minor-version compatibility.
  QWEN4EXP_LM_HEAD_SCREEN_STATS
                           Seconds between target head usage logs. Default off.
  QWEN4_DFLASH_TUNING      NVFP4 only. Select stock (default), balanced, batch, latin, wide or compact.
  QWEN4_THOR_LONG          Set 0 to restore the previous Latin kernels and cache policy.
  DFlash2 uses Mjolnir's kernels. It ignores the original image's Python,
  PTX and MoE tile overrides. Use ./run-qwen4-good.sh --audit to inspect it.
  The DFlash2 recipes default to 256K context, four slots, FP8 KV, and localhost.
  See kernels/qwen4/tuning/README.md for build and cache setup.

Measured performance on Thor
  Paired medians at 512K, MTP-2, an 8192-token batch budget and 28.21 GiB KV.
  Runs were isolated. The fast run loaded a checksummed 13-file Python bundle.

  Workload                            --thor-tuned    --thor-fast
  Short decode                          50.8 tok/s     52.0 tok/s
  Decode after cold 64K prefill         44.9 tok/s     51.3 tok/s
  Decode after cached 64K prefill       47.3 tok/s     44.1 tok/s
  Decode during another 64K prefill     17.2 tok/s     17.3 tok/s
  Cold 64K time to first token             13.41 s        13.42 s
  Mixed decode p95 token gap                365 ms         403 ms

  An earlier eight-file --qsa-fixes trial measured 50.2 tok/s on short
  decode and 50.6 tok/s after cached 64K prefill with stock MoE tiles.
  See kernels/qwen4/tuning/README.md for the test setup and samples.

Examples
  ./run-qwen4.sh --thor-fast
  MAX_MODEL_LEN=262144 ./run-qwen4.sh --thor-tuned
  QWEN4_MTP_TOKENS=0 ./run-qwen4.sh --thor-tuned
  QWEN4_PY_OVERRIDES=./my-edits ./run-qwen4.sh --thor-tuned

Bundled Python fixes
  QSA              Limit index scoring to live tiles and skip empty attention splits.
  GDN              Read packed Q/K/V and gates directly during speculative decode.
  FP8 experts      Use TMA for single-row expert weights and improve expert alignment.
  Embeddings       Improve per-layer n-gram embedding lookup.
  Hyperconnection  Optimize mixing and the down-projection with SiLU.
  Greedy sampling  Find the maximum logit and its index in one reduction.

  The launcher mounts each Python replacement read-only over its installed
  module. These are the current paths relative to kernel/fixes.
EOF
	if [[ -d "$FIXES_DIR" ]]; then
		find "$FIXES_DIR" -type f -name '*.py' -printf '    %P\n' | LC_ALL=C sort
	else
		echo "    (kernel/fixes is missing)"
	fi
}

run_dflash2() {
	local recipe_name="$1" recipe_dir image hf_cache compile_cache
	if [[ -n "${QWEN4_PTX_OVERRIDES:-}${QWEN4_PY_OVERRIDES:-}${QWEN4_MOE_CONFIG_DIR:-}" ]]; then
		echo "DFlash2 uses Mjolnir's kernels. Ignoring legacy PTX, Python and MoE tile overrides." >&2
	fi
	local checkout="${QWEN4_MJOLNIR_DIR:-$HOME/.cache/vllmqwen/mjolnir}"
	recipe_dir="$checkout/configs/Qwen/Qwen4-35B-A3B/$recipe_name"
	if [[ ! -r "$recipe_dir/config.yaml" || ! -r "$recipe_dir/.env" ]]; then
		echo "Missing Qwen4 configuration in $recipe_dir. Set QWEN4_MJOLNIR_DIR to the Mjolnir PR #92 checkout." >&2
		exit 2
	fi
	recipe_dir="$(realpath -e -- "$recipe_dir")"
	image="${SERVER_IMAGE:-${VLLM_IMAGE:-vllmqwen-mjolnir:qwen4-pr92}}"
	hf_cache="${HF_CACHE:-$HOME/.cache/huggingface}"
	hf_cache="$(realpath -e -- "$hf_cache/hub")"
	compile_cache="${VLLM_CACHE:-$HOME/.cache/vllm/qwen4-mjolnir}"
	mkdir -p -- "$compile_cache"
	compile_cache="$(realpath -e -- "$compile_cache")"
	source "$SCRIPT_DIR/profiles.sh"
	local -a model_mounts=(-v "$hf_cache:/data/models/huggingface")
	local -a tty_args=() runtime_args=(--runtime nvidia) engine_args=() server=(vllm "$image")
	if [[ "${QWEN4_EXUO:-0}" == 1 ]]; then
		local bundle exuo_root
		bundle="$(realpath -e -- "${QWEN4_EXUO_DIR:?Use run-qwen4-good.sh --exuo}")"
		exuo_root="$(realpath -e -- "${EXUO_ROOT:?Missing Exuo checkout}")"
		if [[ "$recipe_name" != NVFP4_SFP8_DFLASH2_FG || "${QWEN4_DFLASH_TUNING:-}" != latin ]]; then
			echo "Exuo requires the Latin NVFP4 profile." >&2
			exit 2
		fi
		model_mounts=(-v "$bundle/target:/model:ro" -v "$bundle/draft:/draft:ro"
			-v "$exuo_root/qwen4_ple.py:/opt/qwen4_ple.py:ro"
			-v "$SCRIPT_DIR/kernels/qwen4/exuo/runtime.py:/opt/thor_exuo.py:ro"
			-e QWEN4_EXUO=1 -e "QWEN4_EXUO_TOP_K=${QWEN4_EXUO_TOP_K:-8}"
			-e "QWEN4_EXUO_FULL_EDGE=${QWEN4_EXUO_FULL_EDGE:-0}"
			-e "QWEN4_EXUO_ADAPTIVE=${QWEN4_EXUO_ADAPTIVE:-0}"
			-e "QWEN4_EXUO_STREAM_TILES=${QWEN4_EXUO_STREAM_TILES:-0}"
			-e "QWEN4_EXUO_VERIFY_COST=${QWEN4_EXUO_VERIFY_COST:-0}"
			-e "QWEN4_EXUO_VERIFY_PERCENT=${QWEN4_EXUO_VERIFY_PERCENT:-3}"
			-e "QWEN4_EXUO_ROUTER=${QWEN4_EXUO_ROUTER:-padded}")
		if [[ "${QWEN4_EXUO_INT3:-0}" == 1 ]]; then
			model_mounts+=(-e QWEN4_EXUO_INT3=1 -v "$SCRIPT_DIR/kernels/qwen4/exuo/ple_int3.py:/opt/ple_int3.py:ro")
		fi
	fi
	if [[ -n "${QWEN4_KV_CACHE_BYTES:-}" ]]; then
		engine_args+=(--kv-cache-memory-bytes "$QWEN4_KV_CACHE_BYTES")
	fi
	if [[ -n "${QWEN4_TRACE_DIR:-}" ]]; then
		if [[ "${QWEN4_HOST:-127.0.0.1}" != 127.0.0.1 ]]; then
			echo "For profiling, use QWEN4_HOST=127.0.0.1." >&2
			exit 2
		fi
		mkdir -p -- "$QWEN4_TRACE_DIR"
		model_mounts+=(-v "$(realpath -e -- "$QWEN4_TRACE_DIR"):/trace")
		engine_args+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/trace","torch_profiler_activities":["CUDA"],"torch_profiler_with_stack":false}')
	fi
	if [[ -t 0 && -t 1 ]]; then
		tty_args=(-it)
	fi
	if [[ "${QWEN4_CUDA_COMPAT:-0}" == 1 ]]; then
		runtime_args+=(-e 'NVIDIA_REQUIRE_CUDA=cuda>=13.0')
	fi
	if [[ -n "${QWEN4_GDN_STATE_DTYPE:-}" ]]; then
		engine_args+=(--mamba-ssm-cache-dtype "$QWEN4_GDN_STATE_DTYPE")
	fi
	if [[ -n "${QWEN4EXP_LM_HEAD_SCREEN_STATS:-}" ]]; then
		runtime_args+=(-e "QWEN4EXP_LM_HEAD_SCREEN_STATS=$QWEN4EXP_LM_HEAD_SCREEN_STATS")
	fi
	if [[ "$recipe_name" == NVFP4_SFP8_DFLASH2_FG ]]; then
		# This vLLM build drops false values from YAML. Match the NVFP4 benchmark.
		engine_args+=(--disable-flashinfer-autotune)
		case "${QWEN4_DFLASH_TUNING:-stock}" in
			stock) ;;
			balanced|batch|latin|wide|compact)
				runtime_args+=(-v "$SCRIPT_DIR/kernels/qwen4/tuning/thor_dflash2.py:/opt/thor_dflash2.py:ro")
				if [[ "$QWEN4_DFLASH_TUNING" =~ ^(latin|wide|compact)$ ]]; then
					runtime_args+=(-v "$SCRIPT_DIR/kernels/qwen4/tuning/thor_latin.py:/opt/thor_latin.py:ro")
				fi
				if [[ "$QWEN4_DFLASH_TUNING" =~ ^(latin|compact)$ ]]; then
					runtime_args+=(-v "$SCRIPT_DIR/kernels/qwen4/tuning/thor_verify.py:/opt/thor_verify.py:ro")
				fi
				if [[ "$QWEN4_DFLASH_TUNING" == latin && "${QWEN4_THOR_LONG:-1}" == 1 ]]; then
					runtime_args+=(-e QWEN4_THOR_LONG=1
						-v "$SCRIPT_DIR/kernels/qwen4/tuning/thor_decode.py:/opt/thor_decode.py:ro"
						-v "$SCRIPT_DIR/kernels/qwen4/tuning/thor_prefill.py:/opt/thor_prefill.py:ro")
				fi
				server=(python3 "$image" /opt/thor_dflash2.py "$QWEN4_DFLASH_TUNING")
				;;
			*) echo "QWEN4_DFLASH_TUNING must be latin, wide, compact, balanced, batch or stock." >&2; exit 2 ;;
		esac
	fi
	exec docker run --pull=never --rm "${tty_args[@]}" \
		--name "${CONTAINER_NAME:-qwen4-vllm}" --label "$SERVER_LABEL=qwen4" \
		"${runtime_args[@]}" --network host --ipc=host \
		-e HF_HUB_CACHE=/data/models/huggingface \
		-e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
		-e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
		-e VLLM_TRITON_USE_TD=1 -e CUDA_MANAGED_FORCE_DEVICE_ALLOC=1 \
		-e CUTE_DSL_ARCH=sm_110a -e VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel \
		-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
		--env-file "$recipe_dir/.env" \
		"${model_mounts[@]}" -v "$recipe_dir:/recipe:ro" \
		-v "$compile_cache:/cache" \
		--entrypoint "${server[@]}" serve --config /recipe/config.yaml \
		--download-dir /data/models/huggingface --served-model-name "${SERVED_MODEL:-qwen4}" \
		--host "${QWEN4_HOST:-127.0.0.1}" --port "${PORT:-8000}" \
		--max-model-len "${MAX_MODEL_LEN:-262144}" \
		--max-num-seqs "${MAX_CONCURRENT_REQUESTS:-${MAX_NUM_SEQS:-4}}" \
		--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}" \
		--gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.80}" "${engine_args[@]}"
}

mode="${1:-}"
if (( $# > 1 )); then
	echo "Choose one launch mode. See ./run-qwen4.sh --help." >&2
	exit 2
fi
case "$mode" in
	-h|--help)
		usage
		exit 0
		;;
	--thor-dflash2) run_dflash2 FP8_SFP8_DFLASH2_FG ;;
	--thor-dflash2-nvfp4) run_dflash2 NVFP4_SFP8_DFLASH2_FG ;;
	""|--thor-tuned|--qsa-fixes|--thor-fast) ;;
	*)
		printf 'Unknown option %s. See ./run-qwen4.sh --help.\n' "$mode" >&2
		exit 2
		;;
esac

export MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
export MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-${MAX_NUM_SEQS:-4}}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
export QWEN4_MTP_TOKENS="${QWEN4_MTP_TOKENS:-2}"

if [[ "$mode" == "--thor-tuned" || "$mode" == "--thor-fast" ]]; then
	export QWEN4_MOE_CONFIG_DIR="${QWEN4_MOE_CONFIG_DIR:-$SCRIPT_DIR/kernels/qwen4/tuning/moe-config}"
	if [[ "$MAX_MODEL_LEN" == 524288 ]]; then
		export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
		export QWEN4_KV_CACHE_BYTES="${QWEN4_KV_CACHE_BYTES:-30291361043}"
	fi
fi

if [[ "$mode" == "--qsa-fixes" || "$mode" == "--thor-fast" ]]; then
	export QWEN4_PY_OVERRIDES="$FIXES_DIR"
	echo "==> Using Qwen4 kernel overrides from $QWEN4_PY_OVERRIDES"
fi
export MODEL_PROFILE=qwen4
exec "$SCRIPT_DIR/run.sh"
