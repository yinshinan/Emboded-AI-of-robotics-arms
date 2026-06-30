import argparse

import numpy as np
import pytest

from deploy_franka_vita_rdp import stall_status, velocity_action_to_command


def test_velocity_axis_signs_can_flip_x_without_flipping_z():
    args = argparse.Namespace(
        action_scale=1.0,
        velocity_axis_signs=[-1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        max_linear_vel=1.0,
        max_angular_vel=1.0,
        disable_rotation=False,
        duration_ms=100,
    )

    command, debug = velocity_action_to_command(
        np.array([0.2, -0.1, 0.3, 0.01, -0.02, 0.03, 0.0], dtype=np.float32),
        args,
    )

    assert command["x"] == pytest.approx(-0.2)
    assert command["y"] == pytest.approx(-0.1)
    assert command["z"] == pytest.approx(0.3)
    assert debug["axis_signed_velocity_action"] == pytest.approx(
        [-0.2, -0.1, 0.3, 0.01, -0.02, 0.03]
    )


def test_stall_status_detects_commanded_motion_without_pose_progress():
    args = argparse.Namespace(
        stall_window_steps=3,
        stall_motion_threshold=1e-4,
        stall_command_threshold=0.01,
    )
    pose_history = [
        np.array([0.5, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.50002, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.50004, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
    ]
    command = {"x": 0.03, "y": 0.0, "z": 0.0}

    status = stall_status(pose_history, command, args)

    assert status["stalled"] is True
    assert status["linear_command_norm"] == pytest.approx(0.03)


def test_stall_status_ignores_low_or_successful_motion():
    args = argparse.Namespace(
        stall_window_steps=3,
        stall_motion_threshold=1e-4,
        stall_command_threshold=0.01,
    )
    moving_pose_history = [
        np.array([0.5, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.501, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.502, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
    ]
    still_pose_history = [
        np.array([0.5, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.5, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.5, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
    ]

    assert not stall_status(moving_pose_history, {"x": 0.03, "y": 0.0, "z": 0.0}, args)["stalled"]
    assert not stall_status(still_pose_history, {"x": 0.001, "y": 0.0, "z": 0.0}, args)["stalled"]
