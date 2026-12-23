#!/usr/bin/env bash
# 1-second GB10 UMA safety watchdog: kills container immediately if MemAvailable < 4096 MiB.
# Usage: ./uma_watchdog.sh <container_name> [min_avail_mib=4096]
set -euo pipefail
CONTAINER="${1:?container name required}"
MIN_MIB="${2:-4096}"
while docker inspect -f "{{.State.Running}}" "$CONTAINER" 2>/dev/null | grep -q true; do
  AVAIL=$(awk "/MemAvailable:/ {print int(\$2 / 1024)}" /proc/meminfo)
  if (( AVAIL < MIN_MIB )); then
    echo "[WATCHDOG] CRITICAL: MemAvailable=${AVAIL} MiB < ${MIN_MIB} MiB! Killing $CONTAINER NOW!" >&2
    docker kill "$CONTAINER" >/dev/null 2>&1 || true
    exit 137
  fi
  sleep 1
done
