#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf


RDP_ROOT = Path(__file__).resolve().parent
VITA_TELEOP_ROOT = Path("/home/yanrihong/yanrihong_ws/manipulation/VITA/teleop")
DEFAULT_CHECKPOINT = Path(
    "/mnt/WD/yuhan_rdp/outputs/2026.06.16/"
    "17.26.28_real_franka_vita_image_dp_measured_10fps/checkpoints/latest.ckpt"
)
DEFAULT_CONTROL_HOST = os.getenv("TELEOP_CONTROL_HOST", "192.168.1.144")
DEFAULT_CONTROL_URL = os.getenv("FRANKA_SERVER_URL", f"http://{DEFAULT_CONTROL_HOST}:29000/ctl")
DEFAULT_ZMQ_URL = os.getenv("FRANKA_ZMQ_SERVER_URL", f"tcp://{DEFAULT_CONTROL_HOST}:29010")
POSE_KEYS = ("x", "y", "z", "R", "P", "Y")


if str(RDP_ROOT) not in sys.path:
    sys.path.insert(0, str(RDP_ROOT))
if str(VITA_TELEOP_ROOT) not in sys.path:
    sys.path.insert(0, str(VITA_TELEOP_ROOT))

from reactive_diffusion_policy.common.space_utils import (  # noqa: E402
    homo_matrix_to_pose_9d_batch,
    matrix4x4_to_pose_6d,
    pose_3d_9d_to_homo_matrix_batch,
    pose_6d_to_4x4matrix,
    pose_6d_to_pose_9d,
)
from reactive_diffusion_policy.workspace.base_workspace import BaseWorkspace  # noqa: E402
from toolbox.robot.policy.vita_deploy import GripperHysteresis  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deploy the RDP Franka policy through the working VITA Franka/ZMQ backend."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--control-url", default=DEFAULT_CONTROL_URL)
    parser.add_argument("--zmq-url", default=DEFAULT_ZMQ_URL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=8)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means no fixed step limit.")
    parser.add_argument("--max-duration-s", type=float, default=5.0)
    parser.add_argument("--duration-ms", type=int, default=100)
    parser.add_argument("--action-scale", type=float, default=1.0)
    parser.add_argument(
        "--velocity-axis-signs",
        nargs=6,
        type=float,
        default=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        metavar=("X", "Y", "Z", "R", "P", "YAW"),
        help="Per-axis sign multipliers for 7D velocity policies before clipping.",
    )
    parser.add_argument("--linear-gain", type=float, default=1.0)
    parser.add_argument("--angular-gain", type=float, default=1.0)
    parser.add_argument("--max-linear-vel", type=float, default=0.03)
    parser.add_argument("--max-angular-vel", type=float, default=0.20)
    parser.add_argument("--target-action-index", type=int, default=0)
    parser.add_argument("--max-camera-age-s", type=float, default=1.0)
    parser.add_argument("--resize-height", type=int, default=240)
    parser.add_argument("--resize-width", type=int, default=320)
    parser.add_argument(
        "--swap-color-channels",
        action="store_true",
        help="Swap BGR/RGB channels before inference. Keep disabled for the current VITA HDF5 data.",
    )
    parser.add_argument("--disable-rotation", action="store_true")
    parser.add_argument("--enable-arm", action="store_true", help="Actually send arm velocity commands.")
    parser.add_argument("--enable-gripper", action="store_true", help="Actually send gripper open/close commands.")
    parser.add_argument("--gripper-open-threshold", type=float, default=0.65)
    parser.add_argument("--gripper-close-threshold", type=float, default=0.35)
    parser.add_argument("--gripper-open-threshold-m", type=float, default=0.04)
    parser.add_argument("--gripper-close-threshold-m", type=float, default=0.015)
    parser.add_argument("--gripper-cooldown-s", type=float, default=0.5)
    parser.add_argument("--stop-on-stall", action="store_true")
    parser.add_argument("--stall-window-steps", type=int, default=8)
    parser.add_argument("--stall-motion-threshold", type=float, default=1e-4)
    parser.add_argument("--stall-command-threshold", type=float, default=0.01)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Load the checkpoint and run one prediction from the converted zarr dataset; no hardware.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("/mnt/WD/yuhan_rdp/franka_vita_rdp_measured_action_zarr"),
        help="Converted RDP dataset path used only for --offline-smoke.",
    )
    parser.add_argument("--smoke-index", type=int, default=0)
    return parser.parse_args(argv)


def main() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    args = parse_args()
    runtime = load_rdp_policy(args)
    if args.offline_smoke:
        run_offline_smoke(runtime, args)
        return
    run_online(runtime, args)


def load_rdp_policy(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")

    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy.eval().to(device)
    if hasattr(policy, "num_inference_steps"):
        policy.num_inference_steps = int(args.num_inference_steps)

    shape_meta = OmegaConf.to_container(cfg.shape_meta, resolve=True)
    obs_meta = shape_meta["obs"]
    return {
        "cfg": cfg,
        "policy": policy,
        "device": device,
        "shape_meta": shape_meta,
        "obs_keys": list(obs_meta.keys()),
        "n_obs_steps": int(cfg.n_obs_steps),
        "action_dim": int(shape_meta["action"]["shape"][0]),
        "checkpoint": checkpoint,
    }


def run_offline_smoke(runtime: dict[str, Any], args: argparse.Namespace) -> None:
    import zarr

    zroot = zarr.open(str(args.dataset_path.expanduser() / "replay_buffer.zarr"), mode="r")
    idx = int(args.smoke_index)
    obs = {
        "external_img": image_rgb_to_policy_chw(zroot["data"]["external_img"][idx]),
        "left_robot_tcp_pose": zroot["data"]["left_robot_tcp_pose"][idx],
        "left_robot_gripper_width": zroot["data"]["left_robot_gripper_width"][idx],
    }
    obs_history = make_repeated_history(obs, runtime["n_obs_steps"])
    action_chunk = predict_action_chunk(runtime, obs_history)
    print(
        json.dumps(
            {
                "mode": "offline_smoke",
                "checkpoint": str(runtime["checkpoint"]),
                "dataset_path": str(args.dataset_path),
                "n_obs_steps": runtime["n_obs_steps"],
                "action_dim": runtime["action_dim"],
                "action_shape": list(action_chunk.shape),
                "first_action": np.round(action_chunk[0], 6).tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def run_online(runtime: dict[str, Any], args: argparse.Namespace) -> None:
    from toolbox.cam3d.realsense import Ros2ImageCamera
    from toolbox.robot.arm.franka_http import FrankaArmHttpClient
    from toolbox.robot.arm.franka_zmq import FrankaArmZmqVelocityClient

    arm = (
        FrankaArmZmqVelocityClient(base_url=args.control_url, zmq_url=args.zmq_url)
        if args.enable_arm
        else FrankaArmHttpClient(base_url=args.control_url)
    )
    camera = Ros2ImageCamera(is_start=True, is_warmup=True)
    stop_requested = {"value": False}

    def _handle_stop(_signum, _frame):
        stop_requested["value"] = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    gripper = GripperHysteresis(
        open_threshold=args.gripper_open_threshold if runtime["action_dim"] == 7 else 1.0,
        close_threshold=args.gripper_close_threshold if runtime["action_dim"] == 7 else 0.0,
        cooldown_s=args.gripper_cooldown_s,
        state=initial_binary_gripper_state(arm, args),
    )
    history: deque[dict[str, np.ndarray]] = deque(maxlen=runtime["n_obs_steps"])
    pose_history: deque[np.ndarray] = deque(maxlen=max(1, int(args.stall_window_steps)))
    period_s = 1.0 / float(args.fps)
    started = time.monotonic()
    step = 0

    try:
        preflight = run_preflight(arm, camera, args)
        print(
            json.dumps(
                {
                    "mode": "online",
                    "enable_arm": bool(args.enable_arm),
                    "enable_gripper": bool(args.enable_gripper),
                    "checkpoint": str(runtime["checkpoint"]),
                    "control_url": args.control_url,
                    "zmq_url": args.zmq_url,
                    "fps": args.fps,
                    "n_obs_steps": runtime["n_obs_steps"],
                    "action_dim": runtime["action_dim"],
                    "max_linear_vel": args.max_linear_vel,
                    "max_angular_vel": args.max_angular_vel,
                    "preflight": preflight,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        while not stop_requested["value"]:
            loop_t0 = time.monotonic()
            if args.max_steps and step >= args.max_steps:
                break
            if args.max_duration_s and loop_t0 - started >= args.max_duration_s:
                break

            obs, current_pose6, gripper_state = read_observation(arm, camera, args)
            pose_history.append(current_pose6.copy())
            history.append(obs)
            while len(history) < history.maxlen:
                history.appendleft(obs)

            action_chunk = predict_action_chunk(runtime, list(history))
            action_idx = min(max(int(args.target_action_index), 0), action_chunk.shape[0] - 1)
            target_action = action_chunk[action_idx]
            command, debug = action_to_velocity_command(target_action, current_pose6, runtime["action_dim"], args)
            gripper_cmd = update_gripper(target_action, gripper, args)

            stall_debug = stall_status(pose_history, command, args)
            if args.stop_on_stall and stall_debug["stalled"]:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "stop_reason": "stall",
                            "current_pose6": np.round(current_pose6, 5).tolist(),
                            "stall": stall_debug,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                break

            if args.enable_arm:
                arm._cartesian_velocity_control(command)
            if args.enable_arm and args.enable_gripper and gripper_cmd:
                if gripper_cmd == "open":
                    arm.gripper_open()
                elif gripper_cmd == "close":
                    arm.gripper_close()

            if args.log_every > 0 and step % args.log_every == 0:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "sent": bool(args.enable_arm),
                            "current_pose6": np.round(current_pose6, 5).tolist(),
                            "target_action": np.round(target_action, 5).tolist(),
                            "velocity_command": command,
                            "delta_pose6": np.round(debug.get("delta_pose6", np.zeros(6)), 5).tolist(),
                            "target_gripper": round(float(target_action[-1]), 5),
                            "current_gripper_width": round(float(gripper_state.get("width", float("nan"))), 5),
                            "gripper_cmd": gripper_cmd,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

            step += 1
            elapsed = time.monotonic() - loop_t0
            if elapsed < period_s:
                time.sleep(period_s - elapsed)
    finally:
        try:
            if args.enable_arm:
                arm._stop_cartesian_velocity_control()
                arm.close()
            elif hasattr(arm, "session"):
                arm.session.close()
        finally:
            camera.close()
        print("RDP VITA-backend deploy runner stopped", flush=True)


def run_preflight(arm, camera, args: argparse.Namespace) -> dict[str, Any]:
    cfg = arm.get_config()
    robot_state = arm.get_curr()
    gripper_state = arm.gripper_get_state(refresh=True)
    obs = camera.get_obs()
    image = obs.get("v1")
    if image is None:
        raise RuntimeError("camera observation is missing v1 image")
    last_msg_time = float(getattr(camera, "_last_msg_time", 0.0) or 0.0)
    if last_msg_time and time.time() - last_msg_time > args.max_camera_age_s:
        raise RuntimeError(f"camera frame is stale by {time.time() - last_msg_time:.3f}s")
    return {
        "config_keys": sorted(cfg.keys()),
        "state_keys": sorted(robot_state.keys()),
        "gripper": {
            "is_ok": gripper_state.get("is_ok"),
            "width": gripper_state.get("width"),
            "stale": gripper_state.get("stale", False),
        },
        "camera_shape": list(np.asarray(image).shape),
    }


def read_observation(arm, camera, args: argparse.Namespace) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    obs = camera.get_obs()
    image_bgr = obs.get("v1")
    if image_bgr is None:
        raise RuntimeError("camera observation is missing v1 image")
    last_msg_time = float(getattr(camera, "_last_msg_time", 0.0) or 0.0)
    if last_msg_time and time.time() - last_msg_time > args.max_camera_age_s:
        raise RuntimeError(f"camera frame is stale by {time.time() - last_msg_time:.3f}s")

    robot_state = arm.get_curr()
    gripper_state = arm.gripper_get_state(refresh=True)
    pose6 = robot_state_to_pose6(robot_state)
    pose9 = pose_6d_to_pose_9d(pose6).astype(np.float32)
    width = np.asarray([float(gripper_state.get("width", 0.0) or 0.0)], dtype=np.float32)

    return (
        {
            "external_img": image_to_policy_chw(
                image_bgr,
                args.resize_height,
                args.resize_width,
                swap_channels=args.swap_color_channels,
            ),
            "left_robot_tcp_pose": pose9,
            "left_robot_gripper_width": width,
        },
        pose6.astype(np.float32),
        gripper_state,
    )


def predict_action_chunk(runtime: dict[str, Any], obs_history: list[dict[str, np.ndarray]]) -> np.ndarray:
    device = runtime["device"]
    obs_dict: dict[str, torch.Tensor] = {}
    for key in runtime["obs_keys"]:
        values = np.stack([obs[key] for obs in obs_history], axis=0).astype(np.float32)
        obs_dict[key] = torch.as_tensor(values, dtype=torch.float32, device=device).unsqueeze(0)

    with torch.inference_mode():
        result = runtime["policy"].predict_action(obs_dict)
    action = result["action"][0].detach().cpu().numpy().astype(np.float32)
    action_dim = runtime["action_dim"]
    if action.ndim != 2 or action.shape[1] != action_dim:
        raise RuntimeError(f"expected policy action shape (T, {action_dim}), got {action.shape}")
    return action


def make_repeated_history(obs: dict[str, np.ndarray], n_obs_steps: int) -> list[dict[str, np.ndarray]]:
    return [{key: np.asarray(value).copy() for key, value in obs.items()} for _ in range(n_obs_steps)]


def absolute_action_to_velocity_command(
    action: np.ndarray,
    current_pose6: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int], dict[str, np.ndarray]]:
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    if action.shape[0] != 10:
        raise ValueError(f"expected 10D absolute action, got {action.shape}")

    target_pose6 = pose9_to_pose6(action[:9])
    delta = target_pose6 - current_pose6.astype(np.float64)
    delta[3:] = wrap_rpy(delta[3:])
    linear = np.clip(delta[:3] * float(args.linear_gain), -args.max_linear_vel, args.max_linear_vel)
    angular = np.clip(delta[3:] * float(args.angular_gain), -args.max_angular_vel, args.max_angular_vel)
    if args.disable_rotation:
        angular[:] = 0.0

    command_values = np.concatenate([linear, angular])
    command: dict[str, float | int] = {
        key: float(np.round(value, 6)) for key, value in zip(POSE_KEYS, command_values, strict=True)
    }
    command["duration"] = int(args.duration_ms)
    command["is_async"] = 1
    return command, {"target_pose6": target_pose6, "delta_pose6": delta}


def action_to_velocity_command(
    action: np.ndarray,
    current_pose6: np.ndarray,
    action_dim: int,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int], dict[str, np.ndarray]]:
    if action_dim == 10:
        return absolute_action_to_velocity_command(action, current_pose6, args)
    if action_dim == 7:
        return velocity_action_to_command(action, args)
    raise RuntimeError(f"unsupported policy action_dim={action_dim}; expected 7 or 10")


def velocity_action_to_command(
    action: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int], dict[str, np.ndarray]]:
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    if action.shape[0] != 7:
        raise ValueError(f"expected 7D velocity action, got {action.shape}")

    signs = np.asarray(args.velocity_axis_signs, dtype=np.float64).reshape(6)
    raw = action[:6] * float(args.action_scale) * signs
    linear = np.clip(raw[:3], -args.max_linear_vel, args.max_linear_vel)
    angular = np.clip(raw[3:], -args.max_angular_vel, args.max_angular_vel)
    if args.disable_rotation:
        angular[:] = 0.0
    command_values = np.concatenate([linear, angular])
    command: dict[str, float | int] = {
        key: float(np.round(value, 6)) for key, value in zip(POSE_KEYS, command_values, strict=True)
    }
    command["duration"] = int(args.duration_ms)
    command["is_async"] = 1
    return command, {"raw_velocity_action": action[:6], "axis_signed_velocity_action": raw}


def stall_status(
    pose_history: deque[np.ndarray],
    command: dict[str, float | int],
    args: argparse.Namespace,
) -> dict[str, float | bool | int]:
    window = max(1, int(args.stall_window_steps))
    if len(pose_history) < window:
        return {
            "stalled": False,
            "window_steps": int(len(pose_history)),
            "linear_motion": float("inf"),
            "linear_command_norm": 0.0,
        }

    start = np.asarray(pose_history[0], dtype=np.float64)
    end = np.asarray(pose_history[-1], dtype=np.float64)
    linear_motion = float(np.linalg.norm(end[:3] - start[:3]))
    linear_command = np.asarray([command["x"], command["y"], command["z"]], dtype=np.float64)
    linear_command_norm = float(np.linalg.norm(linear_command))
    stalled = (
        linear_command_norm >= float(args.stall_command_threshold)
        and linear_motion <= float(args.stall_motion_threshold)
    )
    return {
        "stalled": bool(stalled),
        "window_steps": int(len(pose_history)),
        "linear_motion": linear_motion,
        "linear_command_norm": linear_command_norm,
    }


def pose9_to_pose6(pose9: np.ndarray) -> np.ndarray:
    mat = pose_3d_9d_to_homo_matrix_batch(np.asarray(pose9, dtype=np.float64).reshape(1, 9))[0]
    return matrix4x4_to_pose_6d(mat).astype(np.float64)


def robot_state_to_pose6(robot_state: dict[str, Any]) -> np.ndarray:
    ee = robot_state.get("ee")
    if ee is None:
        raise ValueError("robot_state is missing 'ee'")
    arr = np.asarray(ee, dtype=np.float64)
    if arr.shape == (4, 4):
        return matrix4x4_to_pose_6d(arr).astype(np.float64)
    flat = arr.reshape(-1)
    if flat.shape[0] >= 6:
        return flat[:6].astype(np.float64)
    raise ValueError(f"robot_state['ee'] must be 6D pose or 4x4 matrix, got {arr.shape}")


def image_to_policy_chw(
    image_hwc: np.ndarray,
    height: int,
    width: int,
    *,
    swap_channels: bool = False,
) -> np.ndarray:
    import cv2

    image = np.asarray(image_hwc)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HWC image, got {image.shape}")
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    if swap_channels:
        image = image[:, :, ::-1]
    return image_hwc_to_policy_chw(image)


def image_rgb_to_policy_chw(image_rgb: np.ndarray) -> np.ndarray:
    return image_hwc_to_policy_chw(image_rgb)


def image_hwc_to_policy_chw(image_hwc: np.ndarray) -> np.ndarray:
    image = np.asarray(image_hwc)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HWC image, got {image.shape}")
    image = np.ascontiguousarray(image)
    return np.moveaxis(image, -1, 0).astype(np.float32) / 255.0


def wrap_rpy(rpy: np.ndarray) -> np.ndarray:
    return (np.asarray(rpy, dtype=np.float64) + math.pi) % (2.0 * math.pi) - math.pi


def update_gripper(action: np.ndarray, gripper: GripperHysteresis, args: argparse.Namespace) -> str | None:
    action = np.asarray(action).reshape(-1)
    if action.shape[0] == 7:
        return gripper.update(float(np.clip(action[6], 0.0, 1.0)))

    width = float(action[9])
    if width >= args.gripper_open_threshold_m:
        return gripper.update(1.0)
    if width <= args.gripper_close_threshold_m:
        return gripper.update(0.0)
    return None


def initial_binary_gripper_state(arm, args: argparse.Namespace) -> str | None:
    try:
        state = arm.gripper_get_state(refresh=True)
        width = float(state.get("width", float("nan")))
        if not np.isfinite(width):
            return None
        mid = (args.gripper_open_threshold_m + args.gripper_close_threshold_m) / 2.0
        return "open" if width >= mid else "close"
    except Exception:
        return None


if __name__ == "__main__":
    main()
