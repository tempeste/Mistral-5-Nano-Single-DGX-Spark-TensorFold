#!/usr/bin/env bash
set -euo pipefail
CONTAINER="${CONTAINER_NAME:-mistral5-nano-tf}"
if docker ps -a --format "{{.Names}}" | grep -qx "$CONTAINER"; then
  docker rm -f "$CONTAINER" >/dev/null
  echo "Stopped $CONTAINER"
else
  echo "$CONTAINER is not running"
fi
