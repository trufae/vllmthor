#!/usr/bin/env bash
# Reclaim Thor's cached sysmem pages after stopping a CUDA server.
set -euo pipefail

if (( EUID != 0 )); then
	echo "Run with sudo: sudo $0" >&2
	exit 1
fi

free -h
sync
printf '3\n' > /proc/sys/vm/drop_caches
free -h
