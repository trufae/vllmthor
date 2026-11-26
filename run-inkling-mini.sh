#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PROFILE=inkling
# Allow per-run overrides for A/B testing.
export INKLING_MOE_ALIGNMENT="${INKLING_MOE_ALIGNMENT:-triton}"
export INKLING2_DRAFT_QUANT="${INKLING2_DRAFT_QUANT:-int8}"
export INKLING2_DRAFT_QUANT_LAYERS="${INKLING2_DRAFT_QUANT_LAYERS:-1}"
exec "$SCRIPT_DIR/run.sh"
