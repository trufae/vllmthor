#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# The Thor shares system memory with the GPU. Respect the repository's model-server labels.
active=$(docker ps --filter label=vllmqwen.profile --format '{{.Names}}')
if [[ -n "$active" ]]; then
    echo "An inference container is already running: $active. Stop it before starting Light on this Thor." >&2
    exit 1
fi
cache=${HF_CACHE:-}
if [[ -z "$cache" ]]; then
    cache=$(docker inspect inkling-vllm inkling-upstream-validation --format '{{range .Mounts}}{{if eq .Destination "/root/.cache/huggingface"}}{{.Source}}{{end}}{{end}}' 2>/dev/null | head -n 1 || true)
    cache=${cache:-$HOME/.cache/huggingface}
fi
image=${LIGHT_IMAGE:-vllm/vllm-openai:inkling-2-mini}
port=${LIGHT_PORT:-8001}
profile_mounts=()
server=(python3 /work/light/server.py)
if [[ -n ${LIGHT_PROFILE_DIR:-} ]]; then
    nsys_root=${LIGHT_NSYS_ROOT:-/opt/nvidia/nsight-systems/2025.3.2}
    mkdir -p -- "$LIGHT_PROFILE_DIR"
    profile_mounts=(-v "$nsys_root:/opt/light-nsys:ro" -v "$(realpath "$LIGHT_PROFILE_DIR"):/trace"
                    -e "LIGHT_PROFILE_PATH=${LIGHT_PROFILE_PATH:-decode}")
    server=(/opt/light-nsys/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
            --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop
            -o /trace/light python3 /work/light/experiments/profile_native.py)
fi
# A cached snapshot is mounted read-only. All source patches are container-local.
exec docker run --rm --label vllmqwen.profile=light \
    --label "vllmqwen.experimental=${LIGHT_EXPERIMENTAL:-0}" --name "${LIGHT_CONTAINER:-inkling-light}" --runtime nvidia \
    -p "127.0.0.1:$port:8001" --shm-size 2g \
    --mount "type=bind,src=$cache,dst=/root/.cache/huggingface,readonly" \
    --mount "type=volume,src=${LIGHT_KERNEL_CACHE:-inkling-light-kernels},dst=/var/cache/light" \
    -v "$root/light:/work/light:ro" -v "$root/inkling-thor.py:/work/inkling-thor.py:ro" \
    -v "$root/inkling_kernels:/work/inkling_kernels:ro" \
    -e HF_HUB_OFFLINE=1 -e NVIDIA_VISIBLE_DEVICES=all \
    -e TRITON_CACHE_DIR=/var/cache/light/triton -e FLASHINFER_WORKSPACE_BASE=/var/cache/light \
    -e CUDA_CACHE_PATH=/var/cache/light/cuda \
    -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_ENABLE_CUDA_COMPATIBILITY=0 -e INKLING_MOE_ALIGNMENT=triton \
    -e INKLING2_DRAFT_QUANT="${INKLING2_DRAFT_QUANT:-int8}" -e INKLING2_DRAFT_QUANT_LAYERS="${INKLING2_DRAFT_QUANT_LAYERS:-1}" \
    -e INKLING2_DRAFT_FOLD_KERNEL="${INKLING2_DRAFT_FOLD_KERNEL:-}" \
    -e LIGHT_BATCH_WINNER_LOOKUP="${LIGHT_BATCH_WINNER_LOOKUP:-}" \
    -e LIGHT_INDEXED_FOLD_WARPS="${LIGHT_INDEXED_FOLD_WARPS:-}" \
    -e LIGHT_SMALL_ROUTE_SORT_ONCE="${LIGHT_SMALL_ROUTE_SORT_ONCE:-}" \
    -e LIGHT_SMALL_ROUTE_PACKED_BOUNDARY="${LIGHT_SMALL_ROUTE_PACKED_BOUNDARY:-}" \
    -e INKLING_MOE_ALIGNMENT_SORT_CHUNKS="${INKLING_MOE_ALIGNMENT_SORT_CHUNKS:-}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    "${profile_mounts[@]}" --entrypoint bash "$image" -ec \
    'python3 /work/inkling-thor.py --check-only && exec "$@"' light "${server[@]}" "$@"
