#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FIXES_DIR="$SCRIPT_DIR/kernel/fixes"

usage() {
	cat <<'EOF'
Usage: ./run-qwen4.sh [--thor-tuned | --qsa-fixes | --thor-fast | --help]

Serve Qwen4-35B-A3B-FP8 with vLLM on Jetson AGX Thor.

Launch modes
  No flag        Use the image's kernels and MoE tile defaults.
  --thor-tuned   Load measured FP8 expert tiles and use the 512K memory settings below.
  --qsa-fixes    Load all bundled Python overrides with the default memory settings.
  --thor-fast    Combine --thor-tuned with the Python overrides from --qsa-fixes.
  -h, --help     Show this help and exit.

Environment options
  MAX_MODEL_LEN             524288 tokens (512K), including the response.
  MAX_CONCURRENT_REQUESTS   4 active requests. MAX_NUM_SEQS is an alias.
  MAX_NUM_BATCHED_TOKENS    8192 tokens per scheduler iteration.
  QWEN4_MTP_TOKENS          2 draft proposals per step. Set 0 to disable MTP.
  QWEN4_SPECULATIVE_CONFIG  vLLM JSON that overrides QWEN4_MTP_TOKENS.
                            Set it to an empty string to disable speculation.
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
  QWEN4_GDN_STATE_DTYPE     Checkpoint FP32 by default. bfloat16 is experimental.

  The launcher uses BF16 for the main KV cache and FP8 for the QSA index.
  The experimental CUDA GDN and BF16 state settings changed numerical outputs.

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
