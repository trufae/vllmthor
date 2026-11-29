#!/bin/sh
export LIGHT_BATCH_WINNER_LOOKUP=fused
export INKLING2_DRAFT_FOLD_KERNEL=stages2

./light/run-inkling-light.sh --batch-sessions 0

