#!/bin/sh
export LIGHT_BATCH_WINNER_LOOKUP=fused
export INKLING2_DRAFT_FOLD_KERNEL="${INKLING2_DRAFT_FOLD_KERNEL-transpose8}"
export LIGHT_INDEXED_FOLD_WARPS=2
export LIGHT_SMALL_ROUTE_SORT_ONCE="${LIGHT_SMALL_ROUTE_SORT_ONCE:-1}"
export LIGHT_SMALL_ROUTE_PACKED_BOUNDARY="${LIGHT_SMALL_ROUTE_PACKED_BOUNDARY:-1}"
export INKLING_MOE_ALIGNMENT_SORT_CHUNKS=1

./light/run-inkling-light.sh --batch-sessions 0
# ./light/run-inkling-light.sh --batch-sessions 4 --batch-shortlist rows

