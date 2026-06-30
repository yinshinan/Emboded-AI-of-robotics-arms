#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CHECKPOINT="${CHECKPOINT:-/mnt/WD/yuhan_rdp/outputs/2026.06.16/17.26.28_real_franka_vita_image_dp_measured_10fps/checkpoints/latest.ckpt}"
CONTROL_HOST="${CONTROL_HOST:-192.168.1.144}"
CONTROL_URL="${CONTROL_URL:-http://${CONTROL_HOST}:29000/ctl}"
ZMQ_URL="${ZMQ_URL:-tcp://${CONTROL_HOST}:29010}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

"$PYTHON_BIN" deploy_franka_vita_rdp.py \
  --checkpoint "$CHECKPOINT" \
  --control-url "$CONTROL_URL" \
  --zmq-url "$ZMQ_URL" \
  "$@"
