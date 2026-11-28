#!/usr/bin/env bash
set -euo pipefail
router_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
umask 077
if [[ $# == 0 ]]; then
    set -- serve
fi
exec "${LEARN_PYTHON:-python3}" "$router_dir/router.py" "$@"
