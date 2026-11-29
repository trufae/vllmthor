#!/bin/sh
export LIGHT_BATCH_WINNER_LOOKUP=fused
export INKLING2_DRAFT_FOLD_KERNEL=stages2
export LIGHT_INDEXED_FOLD_WARPS=2

./light/run-inkling-light.sh --batch-sessions 0
# ./light/run-inkling-light.sh --batch-sessions 4 --batch-shortlist rows

