#!/usr/bin/env bash

set -euo pipefail

export MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
export MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-${MAX_NUM_SEQS:-4}}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
export QWEN4_MTP_TOKENS="${QWEN4_MTP_TOKENS:-2}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--thor-tuned" || "${1:-}" == "--thor-fast" ]]; then
	export QWEN4_MOE_CONFIG_DIR="${QWEN4_MOE_CONFIG_DIR:-$SCRIPT_DIR/kernels/qwen4/tuning/moe-config}"
	if [[ "$MAX_MODEL_LEN" == 524288 ]]; then
		export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
		export QWEN4_KV_CACHE_BYTES="${QWEN4_KV_CACHE_BYTES:-30291361043}"
	fi
fi

if [[ "${1:-}" == "--qsa-fixes" || "${1:-}" == "--thor-fast" ]]; then
	export QWEN4_PY_OVERRIDES="$SCRIPT_DIR/kernel/fixes"
	echo "==> Using Qwen4 kernel overrides from $QWEN4_PY_OVERRIDES"
fi
export MODEL_PROFILE=qwen4
exec "$SCRIPT_DIR/run.sh"
