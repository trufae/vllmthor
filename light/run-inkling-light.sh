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
# A cached snapshot is mounted read-only. All source patches are container-local.
exec docker run --rm --label vllmqwen.profile=light --name "${LIGHT_CONTAINER:-inkling-light}" --runtime nvidia \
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
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    --entrypoint bash "$image" -ec \
    'python3 /work/inkling-thor.py --check-only && exec python3 /work/light/server.py "$@"' light "$@"
