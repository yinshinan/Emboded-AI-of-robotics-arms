import math

import numpy as np

from reactive_diffusion_policy.real_world.teleoperation.spacemouse import (
    SpaceMouseState,
    normalize_axis,
    spacemouse_state_to_motion,
)
from spacemouse_teleop import SpaceMouseHttpTeleop


class FakeRobotClient:
    def __init__(self):
        self.posts = []

    def post(self, endpoint, data=None, tolerate_timeout=False):
        self.posts.append((endpoint, data, tolerate_timeout))


def test_normalize_axis_applies_deadband_and_rescales():
    value = normalize_axis(50.0, minimum=-100.0, maximum=100.0, deadband=0.1)

    assert value == (0.5 - 0.1) / 0.9
    assert normalize_axis(5.0, minimum=-100.0, maximum=100.0, deadband=0.1) == 0.0


def test_spacemouse_state_to_motion_uses_front_operator_mapping():
    state = SpaceMouseState(x=1.0, y=-0.5, z=0.25, roll=0.5, pitch=-1.0, yaw=0.25)

    linear, angular = spacemouse_state_to_motion(
        state=state,
        linear_speed=0.1,
        angular_speed=0.4,
        operator_position_front=True,
    )

    assert linear == (0.05, 0.1, 0.025)
    assert angular == (-0.2, 0.4, 0.1)


def test_integrate_tcp_clips_workspace_and_normalizes_quaternion():
    teleop = SpaceMouseHttpTeleop(
        robot_server_ip="127.0.0.1",
        robot_server_port=8092,
        workspace_limits={
            "x": (0.2, 0.35),
            "y": (-0.4, 0.4),
            "z": (0.05, 0.8),
        },
    )
    tcp = np.asarray([0.34, 0.0, 0.20, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    next_tcp = teleop._integrate_tcp(
        tcp=tcp,
        linear_velocity=np.asarray([1.0, 0.0, -2.0], dtype=np.float64),
        angular_velocity=np.asarray([0.0, 0.0, math.pi], dtype=np.float64),
        dt=0.1,
    )

    assert next_tcp[0] == 0.35
    assert next_tcp[2] == 0.05
    assert np.isclose(np.linalg.norm(next_tcp[3:]), 1.0)


def test_send_tcp_velocity_posts_velocity_endpoint():
    teleop = SpaceMouseHttpTeleop(
        robot_server_ip="127.0.0.1",
        robot_server_port=8092,
        robot_side="left",
        fps=50.0,
        control_mode="velocity",
    )
    teleop.client = FakeRobotClient()

    teleop._send_tcp_velocity(
        linear_velocity=np.asarray([0.01, -0.02, 0.03], dtype=np.float64),
        angular_velocity=np.asarray([0.10, -0.20, 0.30], dtype=np.float64),
    )

    assert teleop.client.posts == [
        (
            "/move_tcp_velocity/left",
            {
                "linear_velocity": [0.01, -0.02, 0.03],
                "angular_velocity": [0.10, -0.20, 0.30],
                "duration_ms": 40,
            },
            True,
        )
    ]
