#!/usr/bin/env bash

set -euo pipefail

export MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
export MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-${MAX_NUM_SEQS:-4}}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PROFILE=qwen4
exec "$SCRIPT_DIR/run.sh"
