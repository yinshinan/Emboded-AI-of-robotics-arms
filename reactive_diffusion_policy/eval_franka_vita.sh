#!/bin/bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
CKPT_PATH="${CKPT_PATH:-/mnt/WD/yuhan_rdp/outputs/2026.06.15/12.58.50_real_franka_vita_image_dp_absolute_10fps/checkpoints/latest.ckpt}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/WD/yuhan_rdp/rollouts}"
TASK_NAME="${TASK_NAME:-real_franka_vita_image_dp_absolute_10fps}"
EVAL_EPISODES="${EVAL_EPISODES:-1}"
MAX_DURATION_TIME="${MAX_DURATION_TIME:-5}"

mkdir -p "${OUTPUT_DIR}"

echo "Using checkpoint: ${CKPT_PATH}"
echo "Rollout output: ${OUTPUT_DIR}"
echo "Episodes: ${EVAL_EPISODES}, max duration per episode: ${MAX_DURATION_TIME}s"
echo "Make sure robot_server/device_mapping_server/ROS camera topics are running before continuing."

CUDA_VISIBLE_DEVICES="${GPU_ID}" python eval_real_robot_flexiv.py \
    --config-name train_diffusion_unet_real_image_workspace \
    task="${TASK_NAME}" \
    +ckpt_path="${CKPT_PATH}" \
    +task.env_runner.output_dir="${OUTPUT_DIR}" \
    task.env_runner.eval_episodes="${EVAL_EPISODES}" \
    task.env_runner.max_duration_time="${MAX_DURATION_TIME}" \
    task.env_runner.enable_video_recording=False \
    task.env_runner.tcp_pos_clip_range='[[0.35,-0.18,0.02],[0.80,0.28,0.23]]' \
    task.env_runner.tcp_rot_clip_range='[[-3.1416,-0.35,-0.15],[3.1416,0.30,0.15]]'
