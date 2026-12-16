#!/usr/bin/env bash
# Start the four-slot Qwen4 NVFP4 + DFlash2 profile on Jetson AGX Thor.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/profiles.sh"

export QWEN4_CUDA_COMPAT="${QWEN4_CUDA_COMPAT:-1}"
export QWEN4_HOST="${QWEN4_HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
export MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-4}"
export CONTAINER_NAME="${CONTAINER_NAME:-qwen4-vllm}"
export SERVER_IMAGE="${SERVER_IMAGE:-${VLLM_IMAGE:-vllmqwen-mjolnir:qwen4-pr92}}"
export HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
export QWEN4_DFLASH_TUNING="${QWEN4_DFLASH_TUNING:-latin}"

hub="$HF_CACHE/hub"
target=RadixArk/Qwen4-35B-A3B-NVFP4
target_rev=7d83fac3c8f038eebf69d6373e332853fb5001a7
draft=RadixArk/Qwen4-35B-A3B-Dflash2
draft_rev=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
tokenizer="$hub/models--${target/\//--}/snapshots/$target_rev/tokenizer-compat"

usage() {
	cat <<'EOF'
Usage: ./run-qwen4-good.sh [--exuo | --exuo-build | --exuo-plan | --audit | --bench | --bench-code | --bench-long | --quality | --help]
  No flag   Download missing weights, stop the old Qwen4 server, reclaim
            memory with sudo, and serve on 0.0.0.0:8000 with four slots.
  --exuo    Build once and serve the experimental, text-only Latin coding
            target and matching DFlash2 draft. This changes model answers.
  --exuo-build  Export only, without touching a running server. Needs ../exuo
            (EXUO_ROOT) and 45 GiB free under QWEN4_EXUO_DIR's parent.
  --exuo-plan  Count removed experts and retained choices affected without weights.
  Exuo export options follow --exuo, --exuo-build or --exuo-plan
    --threshold PERCENT     Strict cutoff 0..100. Default 80. 100 keeps all.
    --ple-nvfp4             Requantize the hashed embedding table (lossy).
  Additional serving options follow --exuo
    --experts-per-token K   Serve with 4..8 active experts (8 by default).
                            Reducing K changes answers without another export.
    --full-edge-layers N    Keep eight active in the first and last N layers
                            when reducing K. Default 0, maximum 19.
    --router MODE           padded (default), compact, or aligned (experimental).
  --bench-code  Time coding completions with one and four clients on the live API.
  --audit   Inspect prefix reuse, kernels and draft acceptance without
            sending inference requests or restarting the server.
  --bench   Benchmark the running API at concurrency 1, 2 and 4.
  --bench-long  Measure cold, repeated and edited prompts at 8K, 32K and 100K on an idle API.
  --quality Check 16 exact answers per reasoning setting on the running API.

The Exuo bundle defaults to ~/.cache/vllmqwen/qwen4-exuo. Set QWEN4_RECLAIM=0
to skip the privileged page-cache drop. Model snapshots are never modified.
QWEN4_KV_CACHE_BYTES sets a fixed KV cache in bytes. Exuo defaults to 32 GiB.
The original model uses automatic sizing unless the variable is set.
Use QWEN4_TRACE_DIR with QWEN4_HOST=127.0.0.1 for Torch CUDA profiling.
Run as your normal user. The API has no authentication by default.
MAX_MODEL_LEN defaults to 524288 tokens (512K) per request, including output.
Set QWEN4_HOST=127.0.0.1 for local access only. PORT defaults to 8000.
Set QWEN4EXP_LM_HEAD_SCREEN_STATS=30 at launch to log target head usage
and fallback reasons during traffic every 30 seconds.
QWEN4_DFLASH_TUNING selects latin (default, FP8 draft MLPs and 98,304 draft
IDs), wide (FP8 draft MLPs, full vocabulary), balanced (previous default),
batch (three proposals), or stock (original Mjolnir). Experimental compact
shares a 140,360-ID draft and target screen on eligible requests. Other
requests, including structured outputs, retain the full target projection.
QWEN4_THOR_LONG=0 restores the previous Latin kernels and cache policy.
EOF
}

exuo=0
action="${1:-}"
if (( $# > 1 )) && [[ "$action" != --exuo && "$action" != --exuo-build && "$action" != --exuo-plan ]]; then usage >&2; exit 2; fi
case "${1:-}" in
	-h|--help) usage; exit 0 ;;
	--exuo|--exuo-build|--exuo-plan)
		exuo=1
		shift
		threshold=80
		ple=fp8
		active=8
		edge=0
		router=padded
		while (( $# )); do
			case "$1" in
				--threshold)
					[[ "${2:-}" =~ ^(0|[1-9][0-9]?|100)$ ]] || { echo "Expected --threshold 0..100" >&2; exit 2; }
					threshold=$2; shift 2 ;;
				--experts-per-token)
					[[ "${2:-}" =~ ^[4-8]$ && "$action" == --exuo ]] || { echo "Use --exuo --experts-per-token 4..8" >&2; exit 2; }
					active=$2; shift 2 ;;
				--full-edge-layers)
					[[ "${2:-}" =~ ^([0-9]|1[0-9])$ && "$action" == --exuo ]] || { echo "Use --exuo --full-edge-layers 0..19" >&2; exit 2; }
					edge=$2; shift 2 ;;
				--router)
					[[ "${2:-}" =~ ^(compact|padded|aligned)$ && "$action" == --exuo ]] || { echo "Use --exuo --router compact|padded|aligned" >&2; exit 2; }
					router=$2; shift 2 ;;
				--ple-nvfp4) ple=nvfp4; shift ;;
				*) usage >&2; exit 2 ;;
			esac
		done
		exuo_dir="$SCRIPT_DIR/kernels/qwen4/exuo"
		suffix=""
		export_options=(--threshold "$threshold")
		if [[ "$threshold" != 80 ]]; then suffix="-p$threshold"; fi
		if [[ "$ple" == nvfp4 ]]; then suffix+="-ple4"; export_options+=(--ple-nvfp4); fi
		export QWEN4_EXUO_TOP_K="$active"
		export QWEN4_EXUO_FULL_EDGE="$edge"
		export QWEN4_EXUO_ROUTER="$router"
		export EXUO_ROOT="${EXUO_ROOT:-$SCRIPT_DIR/../exuo}"
		export QWEN4_EXUO_DIR="${QWEN4_EXUO_DIR:-$HOME/.cache/vllmqwen/qwen4-exuo$suffix}"
		if [[ "$action" == --exuo-plan ]]; then
			echo "Selected bundle $QWEN4_EXUO_DIR (PLE $ple)"
			exec uv run --no-project --with-requirements "$EXUO_ROOT/requirements.txt" python -B \
				"$EXUO_ROOT/qwen4_export.py" --plan "$exuo_dir/routes.json" --threshold "$threshold"
		fi
		export VLLM_CACHE="${VLLM_CACHE:-$HOME/.cache/vllm/qwen4-exuo}"
		# A previous engine can release tens of GiB during vLLM profiling on
		# Thor. Reserve a fixed budget for the four 512K slots on this layout.
		export QWEN4_KV_CACHE_BYTES="${QWEN4_KV_CACHE_BYTES:-34359738368}"
		export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.30}"
		if [[ "$QWEN4_DFLASH_TUNING" != latin || ! -r "$EXUO_ROOT/qwen4_ple.py" ]]; then
			echo "Exuo requires ../exuo (or EXUO_ROOT) and QWEN4_DFLASH_TUNING=latin." >&2
			exit 2
		fi
		;;
	--bench-code)
		exec python3 -B "$SCRIPT_DIR/kernels/qwen4/exuo/bench_code.py" \
			--url "http://127.0.0.1:$PORT" --model "${SERVED_MODEL:-qwen4}"
		;;
	--audit)
		exec python3 -B "$SCRIPT_DIR/kernels/qwen4/tuning/audit_dflash2.py" \
			--container "$CONTAINER_NAME" --summary
		;;
	--quality)
		exec python3 -B "$SCRIPT_DIR/kernels/qwen4/tuning/check_answers.py" \
			--url "http://127.0.0.1:$PORT" --model "${SERVED_MODEL:-qwen4}"
		;;
	--bench-long)
		exec python3 -B "$SCRIPT_DIR/kernels/qwen4/tuning/bench_context.py" \
			--url "http://127.0.0.1:$PORT" --model "${SERVED_MODEL:-qwen4}" --edit
		;;
	--bench)
		mounted_model="$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/model"}}{{.Source}}{{end}}{{end}}' "$CONTAINER_NAME" 2>/dev/null || true)"
		if [[ -n "$mounted_model" && -f "$mounted_model/decn.json" ]]; then
			tokenizer="$mounted_model"
		fi
		exec uvx llama-benchy@0.4.0 --base-url "http://127.0.0.1:$PORT/v1" \
			--model "${SERVED_MODEL:-qwen4}" --tokenizer "$tokenizer" \
			--pp 2048 --tg 128 --depth 0 --concurrency 1 2 4 --runs 6 \
			--latency-mode generation --no-cache --exact-tg
		;;
	"") ;;
	*) usage >&2; exit 2 ;;
esac

if [[ -n "${QWEN4_KV_CACHE_BYTES:-}" && ! "$QWEN4_KV_CACHE_BYTES" =~ ^[1-9][0-9]*$ ]]; then
	echo "QWEN4_KV_CACHE_BYTES must be a positive integer." >&2
	exit 2
fi

if [[ ! "$PORT" =~ ^[1-9][0-9]{0,4}$ || "$PORT" -gt 65535 ||
      ! "$MAX_CONCURRENT_REQUESTS" =~ ^[1-9][0-9]*$ ]]; then
	echo "Invalid PORT or MAX_CONCURRENT_REQUESTS." >&2
	exit 2
fi

if [[ ! "${QWEN4EXP_LM_HEAD_SCREEN_STATS:-0}" =~ ^(0|[1-9][0-9]*)$ ]]; then
	echo "QWEN4EXP_LM_HEAD_SCREEN_STATS must be an integer number of seconds (0 disables)." >&2
	exit 2
fi

case "$QWEN4_DFLASH_TUNING" in
	stock) ;;
	balanced|batch|latin|wide|compact)
		if [[ ! -r "$SCRIPT_DIR/kernels/qwen4/tuning/thor_dflash2.py" ]]; then
			echo "Missing Thor tuning module. Use QWEN4_DFLASH_TUNING=stock for the original recipe." >&2
			exit 1
		fi
		if [[ "$QWEN4_DFLASH_TUNING" =~ ^(latin|wide|compact)$ && ! -r "$SCRIPT_DIR/kernels/qwen4/tuning/thor_latin.py" ]]; then
			echo "Missing Thor Latin draft module." >&2
			exit 1
		fi
		if [[ "$QWEN4_DFLASH_TUNING" =~ ^(latin|compact)$ && ! -r "$SCRIPT_DIR/kernels/qwen4/tuning/thor_verify.py" ]]; then
			echo "Missing Thor verification module." >&2
			exit 1
		fi
		if [[ "$QWEN4_DFLASH_TUNING" == latin ]]; then
			if [[ ! "${QWEN4_THOR_LONG:-1}" =~ ^[01]$ ]]; then
				echo "QWEN4_THOR_LONG must be 0 or 1." >&2
				exit 2
			fi
			if [[ "${QWEN4_THOR_LONG:-1}" == 1 && ( ! -f "$SCRIPT_DIR/kernels/qwen4/tuning/thor_prefill.py" ||
				! -f "$SCRIPT_DIR/kernels/qwen4/tuning/thor_decode.py" ) ]]; then
				echo "Missing Thor prefill or decode module." >&2
				exit 1
			fi
		fi
		;;
	*) echo "QWEN4_DFLASH_TUNING must be latin, wide, compact, balanced, batch or stock." >&2; exit 2 ;;
esac

recipe="${QWEN4_MJOLNIR_DIR:-$HOME/.cache/vllmqwen/mjolnir}/configs/Qwen/Qwen4-35B-A3B/NVFP4_SFP8_DFLASH2_FG"
if [[ "$action" != --exuo-build ]] && { [[ ! -r "$recipe/config.yaml" || ! -r "$recipe/.env" ]] ||
   ! docker image inspect "$SERVER_IMAGE" >/dev/null; }; then
	echo "Missing Mjolnir recipe or image. See kernels/qwen4/tuning/README.md for setup." >&2
	exit 1
fi

# A snapshot directory alone can be left by an interrupted download.
snapshot_ready() {
	local snapshot="$1" file
	shift
	for file in "$@"; do
		[[ -s "$snapshot/$file" ]] || return 1
	done
}

ensure_snapshot() {
	local repo="$1" revision="$2" bytes="$3" available cached=0
	local model_dir="$hub/models--${repo/\//--}"
	local snapshot="$model_dir/snapshots/$revision"
	shift 3
	snapshot_ready "$snapshot" "$@" && return 0

	# Estimate the remaining space including resumable Hub downloads.
	available="$(df -B1 --output=avail "$hub" | tail -1)"
	if [[ -d "$model_dir/blobs" ]]; then
		cached="$(du -sB1 "$model_dir/blobs" | cut -f1)"
	fi
	if (( available + cached < bytes )); then
		echo "Insufficient disk space for $repo in $hub. Free space or set HF_CACHE." >&2
		exit 1
	fi
	echo "==> Downloading $repo into $hub"
	uvx --from huggingface-hub hf download "$repo" --revision "$revision" \
		--cache-dir "$hub" --max-workers 2
	if ! snapshot_ready "$snapshot" "$@"; then
		echo "Incomplete download in $snapshot" >&2
		exit 1
	fi
}

mkdir -p -- "$hub" "${VLLM_CACHE:-$HOME/.cache/vllm/qwen4-mjolnir}"
if (( ! exuo )) || [[ ! -e "$QWEN4_EXUO_DIR" ]]; then
	ensure_snapshot "$draft" "$draft_rev" 790333844 config.json model.safetensors
	ensure_snapshot "$target" "$target_rev" 46920516696 config.json generation_config.json \
		hf_quant_config.json model.safetensors.index.json model-{00001..00011}-of-00011.safetensors \
		tokenizer-compat/{tokenizer.json,tokenizer_config.json,chat_template.jinja,merges.txt,vocab.json}
fi

if (( exuo )); then
	if [[ ! -e "$QWEN4_EXUO_DIR" ]]; then
		if [[ ! -r "$EXUO_ROOT/qwen4_export.py" ]]; then
			echo "Missing $EXUO_ROOT/qwen4_export.py. Update the Exuo checkout or set EXUO_ROOT." >&2
			exit 1
		fi
		mkdir -p -- "$(dirname -- "$QWEN4_EXUO_DIR")"
		if (( $(df -B1 --output=avail "$(dirname -- "$QWEN4_EXUO_DIR")" | tail -1) < 45 * 1024**3 )); then
			echo "Exuo needs 45 GiB free for a new checkpoint." >&2
			exit 1
		fi
		uv run --no-project --with-requirements "$EXUO_ROOT/requirements.txt" python -B \
			"$EXUO_ROOT/qwen4_export.py" --verify "${export_options[@]}" "$hub/models--${target/\//--}/snapshots/$target_rev" \
			"$hub/models--${draft/\//--}/snapshots/$draft_rev" "$exuo_dir/routes.json" "$QWEN4_EXUO_DIR"
	fi
	python3 -B "$exuo_dir/runtime.py" "$QWEN4_EXUO_DIR" "$threshold" "$ple"
	[[ "$action" != --exuo-build ]] || exit 0
	if (( active < 8 )); then echo "Experimental routing uses $active experts per token with $edge full layers at each end. Answers may change."; fi
	if [[ $router == aligned ]]; then echo "Experimental aligned router can change expert selection."; fi
	export QWEN4_EXUO=1
else
	unset QWEN4_EXUO
fi

# Check sudo before taking down the current endpoint. Leave other profiles alone.
if [[ -n "${QWEN4_TRACE_DIR:-}" && "$QWEN4_HOST" != 127.0.0.1 ]]; then
	echo "For profiling, use QWEN4_HOST=127.0.0.1." >&2
	exit 2
fi
elevate=()
if [[ ! "${QWEN4_RECLAIM:-1}" =~ ^[01]$ ]]; then
	echo "QWEN4_RECLAIM must be 0 or 1." >&2
	exit 2
fi
if (( EUID != 0 )) && [[ "${QWEN4_RECLAIM:-1}" == 1 ]]; then
	sudo -v
	elevate=(sudo)
fi
running="$(docker ps --filter "label=$SERVER_LABEL=qwen4" --format '{{.ID}} {{.Names}}')"
while read -r id name; do
	if [[ "$name" == "$CONTAINER_NAME" || "$name" == vllmqwen-research-dflash ]]; then
		echo "==> Stopping $name"
		docker stop -- "$id"
	fi
done <<< "$running"

if [[ "${QWEN4_RECLAIM:-1}" == 1 ]]; then
	echo "==> Reclaiming Thor memory"
	"${elevate[@]}" "$SCRIPT_DIR/reclaim-thor-memory.sh"
fi
echo "==> Serving Qwen4 NVFP4 + DFlash2 at $QWEN4_HOST:$PORT ($MAX_CONCURRENT_REQUESTS slots, $MAX_MODEL_LEN tokens per request)"
exec "$SCRIPT_DIR/run-qwen4.sh" --thor-dflash2-nvfp4
