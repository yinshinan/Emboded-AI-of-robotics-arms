#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import cv2
import h5py
import numcodecs
import numpy as np
import zarr


DEFAULT_IMAGE_SIZE = (240, 320)
DEFAULT_MAX_GRIPPER_WIDTH = 0.078
MIN_ACTION_DT_S = 1e-9


class ConversionError(RuntimeError):
    pass


def convert_dataset(
    input_root: str | Path,
    output_root: str | Path,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    max_gripper_width: float = DEFAULT_MAX_GRIPPER_WIDTH,
    action_mode: str = "absolute_next_pose",
    min_frames: int = 8,
    recursive: bool = False,
    skip_bad_episodes: bool = True,
    overwrite: bool = False,
    trim_active_actions: bool = False,
    active_action_threshold: float = 0.01,
    active_padding_before: int = 0,
    active_padding_after: int = 0,
) -> dict[str, Any]:
    """Convert VITA teleop HDF5 episodes into RDP's replay_buffer.zarr format.

    RDP's image dataset expects:
    output_root/replay_buffer.zarr/{data,meta/episode_ends}

    Supported action modes:
    - absolute_next_pose: [x, y, z, rot6d, gripper_width], shape [10].
    - velocity_command: raw operator command snapshot + gripper target, shape [7].
    - measured_action: raw VITA measured action labels + gripper target, shape [7].
    - forward_eef_action: forward-differenced EEF velocity from pose + gripper target, shape [7].
    """
    input_root = Path(input_root).expanduser()
    output_root = Path(output_root).expanduser()
    zarr_path = output_root / "replay_buffer.zarr"
    episode_paths = discover_episode_paths(input_root, recursive=recursive)
    if not episode_paths:
        raise ConversionError(f"no episode.hdf5 files found under {input_root}")

    if output_root.exists() and overwrite:
        shutil.rmtree(output_root)
    elif zarr_path.exists():
        raise ConversionError(f"output already exists: {zarr_path}; pass --overwrite")
    output_root.mkdir(parents=True, exist_ok=True)

    episodes: list[dict[str, np.ndarray]] = []
    episode_ends: list[int] = []
    skipped: list[dict[str, str]] = []
    total = 0

    for path in episode_paths:
        try:
            arrays = load_episode(
                path,
                image_size=image_size,
                max_gripper_width=max_gripper_width,
                action_mode=action_mode,
                trim_active_actions=trim_active_actions,
                active_action_threshold=active_action_threshold,
                active_padding_before=active_padding_before,
                active_padding_after=active_padding_after,
            )
        except Exception as exc:
            if not skip_bad_episodes:
                raise
            skipped.append({
                "episode": str(path.parent),
                "reason": f"{type(exc).__name__}: {exc}",
            })
            continue

        length = arrays["action"].shape[0]
        if length < min_frames:
            skipped.append({
                "episode": str(path.parent),
                "reason": f"too few frames after conversion: {length}",
            })
            continue
        episodes.append(arrays)
        total += length
        episode_ends.append(total)

    if not episodes:
        raise ConversionError("all episodes were skipped")

    write_replay_buffer(zarr_path, episodes, np.asarray(episode_ends, dtype=np.int64))
    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "zarr_path": str(zarr_path),
        "episodes_found": len(episode_paths),
        "episodes_written": len(episodes),
        "frames_written": int(total),
        "image_size": list(image_size),
        "recursive": recursive,
        "action_mode": action_mode,
        "action_shape": list(episodes[0]["action"].shape[1:]),
        "obs_keys": ["external_img", "left_robot_tcp_pose", "left_robot_gripper_width"],
        "active_trim": {
            "enabled": bool(trim_active_actions),
            "threshold": float(active_action_threshold),
            "padding_before": int(active_padding_before),
            "padding_after": int(active_padding_after),
        },
        "skipped": skipped,
    }
    (output_root / "conversion_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def discover_episode_paths(input_root: Path, recursive: bool = False) -> list[Path]:
    if input_root.is_file():
        if input_root.name != "episode.hdf5":
            raise ConversionError(f"expected an episode.hdf5 file, got {input_root}")
        return [input_root]
    pattern = "**/episode.hdf5" if recursive else "*/episode.hdf5"
    return sorted(input_root.glob(pattern))


def load_episode(
    path: Path,
    image_size: tuple[int, int],
    max_gripper_width: float,
    action_mode: str,
    trim_active_actions: bool = False,
    active_action_threshold: float = 0.01,
    active_padding_before: int = 0,
    active_padding_after: int = 0,
) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as h5:
        require_keys(h5, ["images", "timestamps"])
        if "eef_pose" in h5:
            eef_pose = np.asarray(h5["eef_pose"], dtype=np.float32)
        elif "eef_matrix" in h5:
            eef_pose = matrix_batch_to_pose_6d(np.asarray(h5["eef_matrix"], dtype=np.float64))
        else:
            raise ConversionError(f"{path} is missing eef_pose/eef_matrix")

        source_len = consistent_length(h5, ["images", "timestamps"])
        if eef_pose.shape != (source_len, 6):
            raise ConversionError(f"{path} eef pose must be shaped ({source_len}, 6), got {eef_pose.shape}")

        images = resize_images(np.asarray(h5["images"], dtype=np.uint8), image_size)
        pose9 = pose_6d_batch_to_pose_9d(eef_pose).astype(np.float32)
        gripper_width = read_gripper_width(h5, source_len, max_gripper_width)
        timestamp_for_action = np.asarray(h5["timestamps"], dtype=np.float64)
        timestamp = timestamp_for_action.astype(np.float32)

    target = np.concatenate([pose9, gripper_width], axis=1).astype(np.float32)
    action = build_action(
        h5_path=path,
        target=target,
        action_mode=action_mode,
        eef_pose=eef_pose,
        timestamps=timestamp_for_action,
    )

    zeros_vel = np.zeros((source_len, 6), dtype=np.float32)
    zeros_force = np.zeros((source_len, 1), dtype=np.float32)
    arrays = {
        "timestamp": timestamp,
        "external_img": images,
        "left_robot_tcp_pose": pose9,
        "left_robot_tcp_vel": zeros_vel,
        "left_robot_tcp_wrench": zeros_vel,
        "left_robot_gripper_width": gripper_width,
        "left_robot_gripper_force": zeros_force,
        "action": action,
        "target": target,
    }
    if trim_active_actions:
        arrays = trim_arrays_to_active_action(
            arrays,
            threshold=active_action_threshold,
            padding_before=active_padding_before,
            padding_after=active_padding_after,
        )
    return arrays


def trim_arrays_to_active_action(
    arrays: dict[str, np.ndarray],
    threshold: float,
    padding_before: int = 0,
    padding_after: int = 0,
) -> dict[str, np.ndarray]:
    action = arrays["action"]
    if action.ndim != 2 or action.shape[1] < 6:
        raise ConversionError(f"active trim requires action shaped (T, >=6), got {action.shape}")
    if threshold < 0:
        raise ConversionError(f"active action threshold must be non-negative, got {threshold}")
    if padding_before < 0 or padding_after < 0:
        raise ConversionError("active action padding must be non-negative")

    active = np.flatnonzero(np.linalg.norm(action[:, :6], axis=1) > float(threshold))
    if active.size == 0:
        return {key: value[:0] for key, value in arrays.items()}

    start = max(0, int(active[0]) - int(padding_before))
    end = min(action.shape[0], int(active[-1]) + int(padding_after) + 1)
    return {key: value[start:end] for key, value in arrays.items()}


def build_action(
    h5_path: Path,
    target: np.ndarray,
    action_mode: str,
    eef_pose: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
) -> np.ndarray:
    if action_mode == "absolute_next_pose":
        action = target.copy()
        if action.shape[0] > 1:
            action[:-1] = action[1:]
            action[-1] = action[-2]
        return action.astype(np.float32)

    if action_mode == "measured_action":
        with h5py.File(h5_path, "r") as h5:
            if "actions" not in h5:
                raise ConversionError(f"{h5_path} is missing actions for measured_action mode")
            action = np.asarray(h5["actions"], dtype=np.float32)
        if action.ndim != 2 or action.shape[1] < 7:
            raise ConversionError(f"{h5_path} actions must be shaped (T, >=7), got {action.shape}")
        if action.shape[0] != target.shape[0]:
            raise ConversionError(
                f"{h5_path} action length mismatch: actions={action.shape[0]}, target={target.shape[0]}"
            )
        action = action[:, :7].astype(np.float32)
        action[:, 6] = np.clip(action[:, 6], 0.0, 1.0)
        return action

    if action_mode == "forward_eef_action":
        if eef_pose is None or timestamps is None:
            raise ConversionError("forward_eef_action requires eef_pose and timestamps")
        arm = forward_eef_action_from_pose(eef_pose, timestamps)
        gripper = read_gripper_target_for_action(h5_path, target.shape[0])
        return np.concatenate([arm, gripper], axis=1).astype(np.float32)

    if action_mode != "velocity_command":
        raise ConversionError(f"unsupported action_mode: {action_mode}")

    with h5py.File(h5_path, "r") as h5:
        if "commands" in h5:
            action = np.asarray(h5["commands"], dtype=np.float32)
            if action.ndim != 2 or action.shape[1] < 7:
                raise ConversionError(f"{h5_path} commands must be shaped (T, >=7), got {action.shape}")
            return action[:, :7].astype(np.float32)

        if "cartesian_commands" in h5:
            arm = np.asarray(h5["cartesian_commands"], dtype=np.float32)
        elif "actions" in h5:
            raw = np.asarray(h5["actions"], dtype=np.float32)
            if raw.ndim != 2 or raw.shape[1] < 6:
                raise ConversionError(f"{h5_path} actions must be shaped (T, >=6), got {raw.shape}")
            arm = raw[:, :6]
        else:
            raise ConversionError(f"{h5_path} is missing commands/cartesian_commands/actions for velocity action")

        if arm.ndim != 2 or arm.shape[1] != 6:
            raise ConversionError(f"{h5_path} arm command must be shaped (T, 6), got {arm.shape}")

        if "gripper_target" in h5:
            gripper = np.asarray(h5["gripper_target"], dtype=np.float32)
        elif "commands" in h5:
            gripper = np.asarray(h5["commands"][:, 6], dtype=np.float32)
        elif "actions" in h5 and h5["actions"].shape[1] >= 7:
            gripper = np.asarray(h5["actions"][:, 6], dtype=np.float32)
        elif "gripper_width_norm" in h5:
            gripper = np.asarray(h5["gripper_width_norm"], dtype=np.float32)
        else:
            raise ConversionError(f"{h5_path} is missing gripper_target/actions[:,6]/gripper_width_norm")

    if arm.shape[0] != target.shape[0] or gripper.shape[0] != target.shape[0]:
        raise ConversionError(
            f"{h5_path} action length mismatch: arm={arm.shape[0]}, gripper={gripper.shape[0]}, target={target.shape[0]}"
        )
    gripper = np.clip(gripper.reshape(-1, 1), 0.0, 1.0).astype(np.float32)
    return np.concatenate([arm, gripper], axis=1).astype(np.float32)


def forward_eef_action_from_pose(eef_pose: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Forward finite difference action: action[t] moves pose[t] toward pose[t+1]."""
    eef_pose = np.asarray(eef_pose, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if eef_pose.ndim != 2 or eef_pose.shape[1] != 6:
        raise ConversionError(f"eef_pose must be shaped (T, 6), got {eef_pose.shape}")
    if timestamps.shape[0] != eef_pose.shape[0]:
        raise ConversionError(f"timestamps length {timestamps.shape[0]} does not match eef_pose {eef_pose.shape[0]}")

    action = np.zeros_like(eef_pose, dtype=np.float64)
    for idx in range(eef_pose.shape[0] - 1):
        dt = float(timestamps[idx + 1] - timestamps[idx])
        if not np.isfinite(dt) or dt <= MIN_ACTION_DT_S:
            continue
        delta = eef_pose[idx + 1] - eef_pose[idx]
        delta[3:] = [wrap_angle_delta(value) for value in delta[3:]]
        action[idx] = delta / dt
    if eef_pose.shape[0] > 1:
        action[-1] = action[-2]
    return action.astype(np.float32)


def read_gripper_target_for_action(h5_path: Path, source_len: int) -> np.ndarray:
    with h5py.File(h5_path, "r") as h5:
        if "gripper_target" in h5:
            gripper = np.asarray(h5["gripper_target"], dtype=np.float32)
        elif "actions" in h5 and len(h5["actions"]) == source_len and h5["actions"].shape[1] >= 7:
            gripper = np.asarray(h5["actions"][:, 6], dtype=np.float32)
        elif "gripper_width_norm" in h5:
            gripper = np.asarray(h5["gripper_width_norm"], dtype=np.float32)
        else:
            raise ConversionError(f"{h5_path} is missing gripper_target/actions[:,6]/gripper_width_norm")
    if gripper.shape[0] != source_len:
        raise ConversionError(f"{h5_path} gripper target length {gripper.shape[0]} does not match {source_len}")
    return np.clip(gripper.reshape(-1, 1), 0.0, 1.0).astype(np.float32)


def wrap_angle_delta(delta: float) -> float:
    return float((delta + math.pi) % (2.0 * math.pi) - math.pi)


def require_keys(h5: h5py.File, keys: list[str]) -> None:
    missing = [key for key in keys if key not in h5]
    if missing:
        raise ConversionError(f"{h5.filename} is missing datasets: {missing}")


def consistent_length(h5: h5py.File, keys: list[str]) -> int:
    lengths = {key: len(h5[key]) for key in keys}
    if len(set(lengths.values())) != 1:
        raise ConversionError(f"{h5.filename} has inconsistent lengths: {lengths}")
    return next(iter(lengths.values()))


def read_gripper_width(h5: h5py.File, source_len: int, max_gripper_width: float) -> np.ndarray:
    if "gripper_width" in h5:
        values = np.asarray(h5["gripper_width"], dtype=np.float32)
    elif "gripper_width_norm" in h5:
        values = np.asarray(h5["gripper_width_norm"], dtype=np.float32) * float(max_gripper_width)
    elif "states" in h5 and len(h5["states"]) == source_len and h5["states"].shape[1] >= 8:
        values = np.asarray(h5["states"][:, 7], dtype=np.float32)
    else:
        values = np.zeros((source_len,), dtype=np.float32)
    if values.shape[0] != source_len:
        raise ConversionError(f"{h5.filename} gripper width length does not match images")
    return values.reshape(-1, 1).astype(np.float32)


def resize_images(images: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    height, width = int(image_size[0]), int(image_size[1])
    out = np.empty((images.shape[0], height, width, 3), dtype=np.uint8)
    for idx, image in enumerate(images):
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        out[idx] = image
    return out


def pose_6d_batch_to_pose_9d(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    rot = euler_xyz_batch_to_matrix(pose[:, 3], pose[:, 4], pose[:, 5])
    rot6d = np.swapaxes(rot[:, :, :2], 1, 2).reshape(pose.shape[0], 6)
    return np.concatenate([pose[:, :3], rot6d], axis=1)


def matrix_batch_to_pose_6d(mats: np.ndarray) -> np.ndarray:
    if mats.ndim != 3 or mats.shape[1:] != (4, 4):
        raise ConversionError(f"eef_matrix must be shaped (T, 4, 4), got {mats.shape}")
    pose = np.zeros((mats.shape[0], 6), dtype=np.float32)
    pose[:, :3] = mats[:, :3, 3]
    pose[:, 3:] = matrix_batch_to_euler_xyz(mats[:, :3, :3])
    return pose


def euler_xyz_batch_to_matrix(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rot = np.empty((roll.shape[0], 3, 3), dtype=np.float64)
    rot[:, 0, 0] = cy * cp
    rot[:, 0, 1] = cy * sp * sr - sy * cr
    rot[:, 0, 2] = cy * sp * cr + sy * sr
    rot[:, 1, 0] = sy * cp
    rot[:, 1, 1] = sy * sp * sr + cy * cr
    rot[:, 1, 2] = sy * sp * cr - cy * sr
    rot[:, 2, 0] = -sp
    rot[:, 2, 1] = cp * sr
    rot[:, 2, 2] = cp * cr
    return rot


def matrix_batch_to_euler_xyz(rot: np.ndarray) -> np.ndarray:
    pitch = np.arcsin(np.clip(-rot[:, 2, 0], -1.0, 1.0))
    roll = np.arctan2(rot[:, 2, 1], rot[:, 2, 2])
    yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    return np.stack([roll, pitch, yaw], axis=1).astype(np.float32)


def write_replay_buffer(zarr_path: Path, episodes: list[dict[str, np.ndarray]], episode_ends: np.ndarray) -> None:
    root = zarr.group(str(zarr_path), overwrite=True)
    data_group = root.create_group("data")
    meta_group = root.create_group("meta")
    arrays: dict[str, np.ndarray] = {}
    for key in episodes[0].keys():
        arrays[key] = np.concatenate([episode[key] for episode in episodes], axis=0)

    compressor = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    for key, value in arrays.items():
        data_group.create_dataset(
            key,
            data=value,
            chunks=chunks_for(value),
            dtype=value.dtype,
            compressor=compressor,
            overwrite=True,
        )
    meta_group.create_dataset(
        "episode_ends",
        data=episode_ends,
        chunks=(max(1, min(1024, episode_ends.shape[0])),),
        dtype=np.int64,
        overwrite=True,
    )


def chunks_for(value: np.ndarray) -> tuple[int, ...]:
    if value.ndim == 1:
        return (min(10000, value.shape[0]),)
    if value.ndim == 2:
        return (min(10000, value.shape[0]), value.shape[1])
    if value.ndim == 4:
        return (min(100, value.shape[0]), *value.shape[1:])
    return (min(100, value.shape[0]), *value.shape[1:])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert VITA Franka HDF5 demos to RDP replay_buffer.zarr")
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--image-size", nargs=2, type=int, default=DEFAULT_IMAGE_SIZE, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--max-gripper-width", type=float, default=DEFAULT_MAX_GRIPPER_WIDTH)
    parser.add_argument(
        "--action-mode",
        choices=("absolute_next_pose", "velocity_command", "measured_action", "forward_eef_action"),
        default="absolute_next_pose",
        help=(
            "absolute_next_pose keeps the old 10D target pose action; "
            "velocity_command uses raw VITA 7D commands; "
            "measured_action uses VITA's raw 7D labels from actions; "
            "forward_eef_action rebuilds 6D arm labels from eef_pose[t+1]-eef_pose[t]."
        ),
    )
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--recursive", action="store_true", help="recursively scan all nested episode.hdf5 files")
    parser.add_argument("--fail-on-bad-episode", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--trim-active-actions",
        action="store_true",
        help="Keep only the contiguous segment where ||action[:6]|| is above the active threshold.",
    )
    parser.add_argument("--active-action-threshold", type=float, default=0.01)
    parser.add_argument("--active-padding-before", type=int, default=0)
    parser.add_argument("--active-padding-after", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = convert_dataset(
        input_root=args.input_root,
        output_root=args.output_root,
        image_size=tuple(args.image_size),
        max_gripper_width=args.max_gripper_width,
        action_mode=args.action_mode,
        min_frames=args.min_frames,
        recursive=args.recursive,
        skip_bad_episodes=not args.fail_on_bad_episode,
        overwrite=args.overwrite,
        trim_active_actions=args.trim_active_actions,
        active_action_threshold=args.active_action_threshold,
        active_padding_before=args.active_padding_before,
        active_padding_after=args.active_padding_after,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
