#!/bin/bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
RAW_INPUT_ROOT="${RAW_INPUT_ROOT:-/home/yanrihong/yanrihong_ws/manipulation/VITA/teleop/tmp/data}"
WORK_DIR="${WORK_DIR:-/mnt/WD/yuhan_rdp}"
DATASET_PATH="${DATASET_PATH:-${WORK_DIR}/franka_vita_rdp_forward_eef_zarr}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORK_DIR}/outputs}"
TASK_NAME="${TASK_NAME:-real_franka_vita_image_dp_forward_eef_10fps}"
LOGGING_MODE="${LOGGING_MODE:-disabled}"
CONVERT_DATASET="${CONVERT_DATASET:-1}"
if [[ -z "${HYDRA_RUN_DIR:-}" ]]; then
    HYDRA_RUN_DIR="${OUTPUT_DIR}/"'${now:%Y.%m.%d}/${now:%H.%M.%S}_'"${TASK_NAME}"
fi

mkdir -p "${WORK_DIR}" "${OUTPUT_DIR}"

if [[ "${CONVERT_DATASET}" == "1" ]]; then
    python -m reactive_diffusion_policy.scripts.convert_vita_hdf5_to_rdp_zarr \
        --input-root "${RAW_INPUT_ROOT}" \
        --output-root "${DATASET_PATH}" \
        --image-size 240 320 \
        --action-mode forward_eef_action \
        --overwrite
fi

CUDA_VISIBLE_DEVICES=${GPU_ID} accelerate launch train.py \
    --config-name=train_diffusion_unet_real_image_workspace \
    task=real_franka_vita_image_dp_measured_10fps \
    task.dataset_path="${DATASET_PATH}" \
    task.name="${TASK_NAME}" \
    logging.mode="${LOGGING_MODE}" \
    hydra.run.dir="${HYDRA_RUN_DIR}"
