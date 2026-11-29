#!/bin/sh
set -eu

export LIGHT_CONTAINER="${LIGHT_CONTAINER:-inkling-light-experimental}"
export LIGHT_EXPERIMENTAL=1

export LIGHT_SMALL_ROUTE_SORT_ONCE="${LIGHT_SMALL_ROUTE_SORT_ONCE-1}"
export LIGHT_SMALL_ROUTE_PACKED_BOUNDARY="${LIGHT_SMALL_ROUTE_PACKED_BOUNDARY-1}"
export INKLING_MOE_ALIGNMENT_SORT_CHUNKS="${INKLING_MOE_ALIGNMENT_SORT_CHUNKS-1}"

# Serial uses the packed fold. Batched rows use the indexed fold and winner lookup.
export INKLING2_DRAFT_FOLD_KERNEL="${INKLING2_DRAFT_FOLD_KERNEL-transpose8}"
export LIGHT_INDEXED_FOLD_WARPS="${LIGHT_INDEXED_FOLD_WARPS-2}"
export LIGHT_BATCH_WINNER_LOOKUP="${LIGHT_BATCH_WINNER_LOOKUP-fused}"

if [ "${1:-}" = --batched ]; then
    shift
    set -- --batch-sessions 4 --batch-shortlist rows "$@"
else
    set -- --batch-sessions 0 "$@"
fi

exec "$(dirname -- "$0")/run-inkling-light.sh" "$@"

