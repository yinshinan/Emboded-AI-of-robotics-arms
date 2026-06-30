#!/bin/bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
RAW_INPUT_ROOT="${RAW_INPUT_ROOT:-/home/yanrihong/yanrihong_ws/manipulation/VITA/teleop/tmp/data2}"
WORK_DIR="${WORK_DIR:-/mnt/WD/yuhan_rdp}"
DATASET_PATH="${DATASET_PATH:-${WORK_DIR}/franka_vita_button_rdp_forward_eef_zarr}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORK_DIR}/outputs}"
TASK_NAME="${TASK_NAME:-real_franka_vita_button_image_bc_forward_eef_10fps}"
LOGGING_MODE="${LOGGING_MODE:-disabled}"
CONVERT_DATASET="${CONVERT_DATASET:-0}"
NUM_EPOCHS="${NUM_EPOCHS:-200}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-$PWD/.venv/bin/accelerate}"
RDP_ROOT="${RDP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../reactive_diffusion_policy" && pwd)}"
if [[ -z "${HYDRA_RUN_DIR:-}" ]]; then
    HYDRA_RUN_DIR="${OUTPUT_DIR}/"'${now:%Y.%m.%d}/${now:%H.%M.%S}_'"${TASK_NAME}"
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python3"
fi
if [[ ! -x "${ACCELERATE_BIN}" ]]; then
    ACCELERATE_BIN="accelerate"
fi

mkdir -p "${WORK_DIR}" "${OUTPUT_DIR}"

if [[ "${CONVERT_DATASET}" == "1" ]]; then
    "${PYTHON_BIN}" -m reactive_diffusion_policy.scripts.convert_vita_hdf5_to_rdp_zarr \
        --input-root "${RAW_INPUT_ROOT}" \
        --output-root "${DATASET_PATH}" \
        --image-size 240 320 \
        --action-mode forward_eef_action \
        --overwrite
fi

cd "${RDP_ROOT}"

CUDA_VISIBLE_DEVICES=${GPU_ID} "${ACCELERATE_BIN}" launch train.py \
    --config-path="../BC/config" \
    --config-name=train_bc_real_image_workspace \
    task=real_franka_vita_button_image_bc_forward_eef_10fps \
    task.dataset_path="${DATASET_PATH}" \
    task.name="${TASK_NAME}" \
    training.use_ema=False \
    training.num_epochs="${NUM_EPOCHS}" \
    logging.mode="${LOGGING_MODE}" \
    hydra.run.dir="${HYDRA_RUN_DIR}" \
    "$@"
