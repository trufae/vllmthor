#!/bin/sh
set -eu

containers=$(docker ps -q --filter label=vllmqwen.profile=light --filter label=vllmqwen.experimental=1)
if [ -z "$containers" ]; then
    printf '%s\n' 'No experimental Light container is running.'
    exit 0
fi

printf '%s\n' "$containers" | while IFS= read -r container; do
    docker stop -- "$container"
done
