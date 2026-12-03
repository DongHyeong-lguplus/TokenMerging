#!/usr/bin/env bash
# Run a python command in the pinned HF experiment image with the repo path rules (CLAUDE.md global).
# usage: OWNER=<name> NAME=<container> [ROLE=job] scripts/hf-docker.sh <python args...>
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-web-agent-compress-hf:0.1}"
: "${OWNER:?set OWNER}"; : "${NAME:?set NAME}"
MODEL_REV="${MODEL_REV:-$(ls "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots" | head -1)}"
DATA="$HOME/.cache/web-agent-compress-experiments"; mkdir -p "$DATA"
DETACH="${DETACH:-}"
exec docker run ${DETACH:+-d} ${RM:+--rm} --name "$NAME" --restart no --gpus all --shm-size 8g \
  --user "$(id -u):$(id -g)" \
  --label owner="$OWNER" --label launched-by=claude \
  --label web-agent-compress.role="${ROLE:-job}" \
  --label web-agent-compress.model="Qwen/Qwen3-VL-8B-Instruct@${MODEL_REV}" \
  -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e MODEL_REV="$MODEL_REV" \
  -e PYTHONPATH=/work/src:/work/scripts -e PYTHONUNBUFFERED=1 \
  -v "$REPO":/work -v "$DATA":/data -v "$HOME/.cache/huggingface":/hf:ro -w /work \
  "$IMAGE" "$@"
