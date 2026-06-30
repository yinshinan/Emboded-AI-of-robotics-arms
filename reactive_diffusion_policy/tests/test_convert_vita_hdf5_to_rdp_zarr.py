from pathlib import Path

import h5py
import numpy as np
import zarr


def _write_episode(path: Path, length: int, image_value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = np.full((length, 16, 20, 3), image_value, dtype=np.uint8)
    eef_pose = np.zeros((length, 6), dtype=np.float32)
    eef_pose[:, 0] = np.linspace(0.30, 0.40, length, dtype=np.float32)
    eef_pose[:, 1] = np.linspace(-0.05, 0.05, length, dtype=np.float32)
    eef_pose[:, 2] = 0.20
    eef_pose[:, 5] = np.linspace(0.0, 0.2, length, dtype=np.float32)
    gripper_width = np.linspace(0.01, 0.04, length, dtype=np.float32)
    commands = np.zeros((length, 7), dtype=np.float32)
    commands[:, 0] = np.linspace(-0.1, 0.1, length, dtype=np.float32)
    commands[:, 1] = 0.02
    commands[:, 2] = -0.03
    commands[:, 3] = 0.04
    commands[:, 4] = -0.05
    commands[:, 5] = 0.06
    commands[:, 6] = np.linspace(0.0, 1.0, length, dtype=np.float32)
    actions = np.zeros((length, 7), dtype=np.float32)
    actions[:, 0] = np.linspace(0.3, -0.3, length, dtype=np.float32)
    actions[:, 1] = -0.12
    actions[:, 2] = 0.13
    actions[:, 3] = -0.14
    actions[:, 4] = 0.15
    actions[:, 5] = -0.16
    actions[:, 6] = np.linspace(1.0, 0.0, length, dtype=np.float32)
    timestamps = np.arange(length, dtype=np.float64) * 0.1

    with h5py.File(path, "w") as h5:
        h5.create_dataset("images", data=images)
        h5.create_dataset("eef_pose", data=eef_pose)
        h5.create_dataset("gripper_width", data=gripper_width)
        h5.create_dataset("commands", data=commands)
        h5.create_dataset("actions", data=actions)
        h5.create_dataset("timestamps", data=timestamps)


def test_vita_hdf5_conversion_writes_rdp_replay_buffer(tmp_path):
    from reactive_diffusion_policy.scripts.convert_vita_hdf5_to_rdp_zarr import (
        convert_dataset,
    )

    input_root = tmp_path / "raw"
    _write_episode(input_root / "episode_001" / "episode.hdf5", length=5, image_value=10)
    _write_episode(input_root / "episode_002" / "episode.hdf5", length=4, image_value=20)
    output_root = tmp_path / "rdp_vita_zarr"

    summary = convert_dataset(
        input_root=input_root,
        output_root=output_root,
        image_size=(8, 10),
        min_frames=1,
        overwrite=True,
    )

    root = zarr.open(str(output_root / "replay_buffer.zarr"), mode="r")
    data = root["data"]
    assert summary["episodes_written"] == 2
    assert summary["frames_written"] == 9
    assert root["meta"]["episode_ends"][:].tolist() == [5, 9]
    assert data["external_img"].shape == (9, 8, 10, 3)
    assert data["left_robot_tcp_pose"].shape == (9, 9)
    assert data["left_robot_gripper_width"].shape == (9, 1)
    assert data["action"].shape == (9, 10)
    np.testing.assert_allclose(data["action"][0, :3], data["left_robot_tcp_pose"][1, :3])
    np.testing.assert_allclose(data["action"][4], data["action"][3])


def test_vita_hdf5_velocity_conversion_uses_vita_commands(tmp_path):
    from reactive_diffusion_policy.scripts.convert_vita_hdf5_to_rdp_zarr import (
        convert_dataset,
    )

    input_root = tmp_path / "raw"
    episode_path = input_root / "episode_001" / "episode.hdf5"
    _write_episode(episode_path, length=5, image_value=10)
    output_root = tmp_path / "rdp_vita_velocity_zarr"

    summary = convert_dataset(
        input_root=input_root,
        output_root=output_root,
        image_size=(8, 10),
        action_mode="velocity_command",
        min_frames=1,
        overwrite=True,
    )

    root = zarr.open(str(output_root / "replay_buffer.zarr"), mode="r")
    data = root["data"]
    with h5py.File(episode_path, "r") as h5:
        expected = h5["commands"][:, :7]

    assert summary["action_mode"] == "velocity_command"
    assert summary["action_shape"] == [7]
    assert data["action"].shape == (5, 7)
    np.testing.assert_allclose(data["action"][:], expected)


def test_vita_hdf5_velocity_conversion_can_trim_to_active_commands(tmp_path):
    from reactive_diffusion_policy.scripts.convert_vita_hdf5_to_rdp_zarr import (
        convert_dataset,
    )

    input_root = tmp_path / "raw"
    episode_path = input_root / "episode_001" / "episode.hdf5"
    _write_episode(episode_path, length=8, image_value=10)
    with h5py.File(episode_path, "r+") as h5:
        h5["commands"][:] = 0.0
        h5["commands"][3:5, 0] = 0.2
        expected = h5["commands"][2:7, :7]

    output_root = tmp_path / "rdp_vita_velocity_active_zarr"
    summary = convert_dataset(
        input_root=input_root,
        output_root=output_root,
        image_size=(8, 10),
        action_mode="velocity_command",
        trim_active_actions=True,
        active_action_threshold=0.01,
        active_padding_before=1,
        active_padding_after=2,
        min_frames=1,
        overwrite=True,
    )

    root = zarr.open(str(output_root / "replay_buffer.zarr"), mode="r")
    data = root["data"]
    assert summary["frames_written"] == 5
    assert root["meta"]["episode_ends"][:].tolist() == [5]
    np.testing.assert_allclose(data["action"][:], expected)


def test_vita_hdf5_measured_conversion_uses_vita_actions(tmp_path):
    from reactive_diffusion_policy.scripts.convert_vita_hdf5_to_rdp_zarr import (
        convert_dataset,
    )

    input_root = tmp_path / "raw"
    episode_path = input_root / "episode_001" / "episode.hdf5"
    _write_episode(episode_path, length=5, image_value=10)
    output_root = tmp_path / "rdp_vita_measured_zarr"

    summary = convert_dataset(
        input_root=input_root,
        output_root=output_root,
        image_size=(8, 10),
        action_mode="measured_action",
        min_frames=1,
        overwrite=True,
    )

    root = zarr.open(str(output_root / "replay_buffer.zarr"), mode="r")
    data = root["data"]
    with h5py.File(episode_path, "r") as h5:
        expected = h5["actions"][:, :7]

    assert summary["action_mode"] == "measured_action"
    assert summary["action_shape"] == [7]
    assert data["action"].shape == (5, 7)
    np.testing.assert_allclose(data["action"][:], expected)


def test_vita_hdf5_forward_eef_conversion_rebuilds_action_from_pose(tmp_path):
    from reactive_diffusion_policy.scripts.convert_vita_hdf5_to_rdp_zarr import (
        convert_dataset,
    )

    input_root = tmp_path / "raw"
    episode_path = input_root / "episode_001" / "episode.hdf5"
    _write_episode(episode_path, length=5, image_value=10)
    output_root = tmp_path / "rdp_vita_forward_zarr"

    summary = convert_dataset(
        input_root=input_root,
        output_root=output_root,
        image_size=(8, 10),
        action_mode="forward_eef_action",
        min_frames=1,
        overwrite=True,
    )

    root = zarr.open(str(output_root / "replay_buffer.zarr"), mode="r")
    data = root["data"]
    expected_arm = np.zeros((5, 6), dtype=np.float32)
    with h5py.File(episode_path, "r") as h5:
        eef_pose = np.asarray(h5["eef_pose"], dtype=np.float32)
        timestamps = np.asarray(h5["timestamps"], dtype=np.float32)
        expected_gripper = np.asarray(h5["actions"][:, 6], dtype=np.float32)
    for idx in range(4):
        expected_arm[idx] = (eef_pose[idx + 1] - eef_pose[idx]) / (timestamps[idx + 1] - timestamps[idx])
    expected_arm[-1] = expected_arm[-2]

    assert summary["action_mode"] == "forward_eef_action"
    assert summary["action_shape"] == [7]
    assert data["action"].shape == (5, 7)
    np.testing.assert_allclose(data["action"][:, :6], expected_arm, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data["action"][:, 6], expected_gripper)
