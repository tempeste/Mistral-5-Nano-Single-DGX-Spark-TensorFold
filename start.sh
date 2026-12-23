#!/usr/bin/env bash
# Serve Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) with TensorFold on a single DGX Spark (GB10, 121 GiB UMA).
# Presets:
#   PRESET=8x1m       (default) 8 x 1,048,576 FP8 KV (8.39M KV tokens), --no-drafts, 4 GiB prompt cache (~98.1 GiB VRAM, ~13 GiB MemAvailable)
#   PRESET=8x400k     8 x 409,600 FP8 KV (3.28M KV tokens), batched MTP, native Pixtral vision ON, 8 GiB prompt cache (~79.1 GiB VRAM Turbo, ~29 GiB MemAvailable)
#   PRESET=1x1m-mtp   1 x 1,048,576 FP8 KV, calibrated depth-4 MTP, native Pixtral vision ON, 4 GiB prompt cache (~62 GiB VRAM, ~51 GiB MemAvailable)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PRESET="${PRESET:-8x1m}"
IMAGE="${IMAGE:-tensorfold-mistral5-nano:rc10}"
CONTAINER_NAME="${CONTAINER_NAME:-mistral5-nano-tf}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/NemoChonk-Nano-95B-A7B-Preview}"
SERVED_NAME="${SERVED_NAME:-Mistral-5-Nano}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8888}"
KV_FP8="${TF_NEMOCHONK_KV_FP8:-1}"
DEFAULT_MTP_PROFILE="35.33045,38.53044,41.37293,44.49243,47.55389,52.48473,55.78204,0.67986,0.51529,0.54046,0.39927,0.39474,0.41176,1.57989"

case "$PRESET" in
  8x1m)     CONTEXT="${CONTEXT:-1048576}"; PARALLEL="${PARALLEL:-8}"; PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-4}"; DRAFT_FLAG="${DRAFT_FLAG:---no-drafts}"; VISION="${VISION:-0}" ;;
  8x400k)   CONTEXT="${CONTEXT:-409600}";  PARALLEL="${PARALLEL:-8}"; PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-8}"; DRAFT_FLAG="${DRAFT_FLAG:-}";            VISION="${VISION:-1}" ;;
  1x1m-mtp) CONTEXT="${CONTEXT:-1048576}"; PARALLEL="${PARALLEL:-1}"; PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-4}"; DRAFT_FLAG="${DRAFT_FLAG:-}";            VISION="${VISION:-1}" ;;
  *) echo "Unknown PRESET=$PRESET (expected 8x1m | 8x400k | 1x1m-mtp)" >&2; exit 2 ;;
esac

# Mandatory GB10 121 GiB UMA preflight floor
AVAIL_GIB=$(awk "/MemAvailable:/ {print int(\$2 / 1048576)}" /proc/meminfo)
if (( AVAIL_GIB < 10 )); then
  echo "ABORT: only ${AVAIL_GIB} GiB MemAvailable (minimum floor 10 GiB)" >&2
  exit 1
fi

docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
mkdir -p "$PWD/cache/nv" "$PWD/logs"

EXTRA_ARGS=()
[[ -n "$DRAFT_FLAG" ]] && EXTRA_ARGS+=("$DRAFT_FLAG")
[[ "$VISION" == "1" ]] && EXTRA_ARGS+=(--vision)
[[ -n "${TENSORFOLD_API_KEY:-}" ]] && EXTRA_ARGS+=(--require-api-key)

docker run -d --name "$CONTAINER_NAME" \
  --gpus all --ipc=host --network host \
  --memory=112g --memory-swap=112g --oom-score-adj=900 \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e TENSORFOLD_MEMORY_RESERVE_GIB=8 \
  -e MEM_FLOOR_GIB=10 \
  -e TF_NEMOCHONK_KV_FP8="$KV_FP8" \
  -e TF_NEMOCHONK_GRAPHS=1 \
  -e TF_NEMOCHONK_SHORTLIST=1 \
  -e TF_NEMOCHONK_ADAPTIVE_TOPK="${TF_NEMOCHONK_ADAPTIVE_TOPK:-1}" \
  -e TF_NEMOCHONK_HEAD_MMA="${TF_NEMOCHONK_HEAD_MMA:-1}" \
  -e TF_NEMOCHONK_MTP_DEPTH="${TF_NEMOCHONK_MTP_DEPTH:-4}" \
  -e TF_NEMOCHONK_BATCH_ONE="${TF_NEMOCHONK_BATCH_ONE:-1}" \
  -e TF_NEMOCHONK_MTP_PROFILE="${TF_NEMOCHONK_MTP_PROFILE:-$DEFAULT_MTP_PROFILE}" \
  -e TF_NEMOCHONK_LARGE_PREFILL="${TF_NEMOCHONK_LARGE_PREFILL:-0}" \
  -e TF_NEMOCHONK_DENSE_FP8="${TF_NEMOCHONK_DENSE_FP8:-0}" \
  -e TF_NEMOCHONK_W2_SPARSE="${TF_NEMOCHONK_W2_SPARSE:-0}" \
  ${TENSORFOLD_API_KEY:+-e TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY"} \
  -v "$MODEL_DIR":/models/target:ro \
  -v "$PWD/cache/nv":/cache/nv \
  "$IMAGE" \
  tensorfold-nemochonk serve /models/target \
    --name "$SERVED_NAME" \
    --host "$HOST" --port "$PORT" \
    --context "$CONTEXT" --parallel "$PARALLEL" \
    --prompt-cache-gib "$PROMPT_CACHE_GIB" \
    "${EXTRA_ARGS[@]}" "$@"

# Launch 1-second UMA safety watchdog (auto-kills if MemAvailable < 4096 MiB)
nohup "$PWD/uma_watchdog.sh" "$CONTAINER_NAME" 4096 > "$PWD/logs/watchdog.log" 2>&1 < /dev/null &

for i in $(seq 1 90); do
  if ! docker inspect -f "{{.State.Running}}" "$CONTAINER_NAME" 2>/dev/null | grep -q true; then
    docker logs "$CONTAINER_NAME" | tail -n 30 >&2
    exit 1
  fi
  if curl -sf "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Ready: $SERVED_NAME ($PRESET, kv_fp8=$KV_FP8) on http://${HOST}:${PORT}/v1"
    docker logs "$CONTAINER_NAME" | grep -E "nemochonk_cuda: ready|serving " | tail -n 3
    free -h
    exit 0
  fi
  sleep 2
done
echo "Timed out waiting for $CONTAINER_NAME" >&2
exit 1
