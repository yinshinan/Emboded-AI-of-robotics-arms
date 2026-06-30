import math

import pytest

from reactive_diffusion_policy.common.data_models import MoveGripperRequest, TargetTCPRequest
from reactive_diffusion_policy.real_world.robot.franka_server_franky_http import (
    FrankyHttpBridgeServer,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.trust_env = True
        self.gets = []
        self.posts = []
        self.get_payloads = {}

    def get(self, url, timeout=None):
        self.gets.append((url, timeout))
        key = url.rsplit("/", 1)[-1]
        return FakeResponse(self.get_payloads[key])

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json, timeout))
        return FakeResponse({"is_ok": 1})


def make_bridge(fake_session):
    return FrankyHttpBridgeServer(
        host_ip="127.0.0.1",
        port=0,
        control_base_url="http://franka-control:29000/ctl",
        session=fake_session,
    )


def test_get_robot_state_converts_franky_matrix_to_rdp_tcp():
    fake = FakeSession()
    fake.get_payloads["get_curr"] = {
        "is_ok": 1,
        "ee": [
            [0.0, -1.0, 0.0, 0.31],
            [1.0, 0.0, 0.0, -0.12],
            [0.0, 0.0, 1.0, 0.42],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "joint": [0.0] * 7,
    }

    state = make_bridge(fake).get_robot_state()

    assert fake.trust_env is False
    assert fake.gets == [("http://franka-control:29000/ctl/get_curr", 2.0)]
    assert state["leftRobotTCP"] == pytest.approx(
        [0.31, -0.12, 0.42, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    )
    assert state["leftRobotTCPWrench"] == [0.0] * 6
    assert state["leftGripperState"] == [0.0, 0.0]


def test_move_tcp_maps_rdp_quaternion_to_franky_position_payload():
    fake = FakeSession()
    bridge = make_bridge(fake)

    bridge.move_tcp_command(
        "left",
        TargetTCPRequest(
            target_tcp=[
                0.10,
                0.20,
                0.30,
                math.sqrt(0.5),
                0.0,
                0.0,
                math.sqrt(0.5),
            ]
        ),
    )

    assert fake.posts == [
        (
            "http://franka-control:29000/ctl/cartesian_position_control",
            {
                "x": pytest.approx(0.10),
                "y": pytest.approx(0.20),
                "z": pytest.approx(0.30),
                "R": pytest.approx(0.0),
                "P": pytest.approx(0.0),
                "Y": pytest.approx(math.pi / 2),
                "mode": "absolute",
                "is_async": 1,
            },
            2.0,
        )
    ]


def test_move_gripper_maps_to_franky_gripper_control():
    fake = FakeSession()
    bridge = make_bridge(fake)

    bridge.move_gripper_command(
        "left", MoveGripperRequest(width=0.035, velocity=0.12, force_limit=20.0)
    )

    assert fake.posts == [
        (
            "http://franka-control:29000/ctl/gripper_control",
            {
                "mode": "move",
                "width": 0.035,
                "speed": 0.12,
                "force": 20.0,
                "is_async": 1,
            },
            2.0,
        )
    ]


def test_move_gripper_force_maps_to_franky_grasp_control():
    fake = FakeSession()
    bridge = make_bridge(fake)

    bridge.move_gripper_force_command(
        "left", MoveGripperRequest(width=0.01, velocity=0.08, force_limit=35.0)
    )

    assert fake.posts == [
        (
            "http://franka-control:29000/ctl/gripper_control",
            {
                "mode": "grasp",
                "width": 0.01,
                "speed": 0.08,
                "force": 35.0,
                "is_async": 1,
            },
            2.0,
        )
    ]


def test_move_tcp_velocity_maps_to_franky_velocity_payload():
    fake = FakeSession()
    bridge = make_bridge(fake)

    bridge.move_tcp_velocity_command(
        "left",
        linear_velocity=[0.01, -0.02, 0.03],
        angular_velocity=[0.10, -0.20, 0.30],
        duration_ms=120,
    )

    assert fake.posts == [
        (
            "http://franka-control:29000/ctl/cartesian_velocity_control",
            {
                "x": 0.01,
                "y": -0.02,
                "z": 0.03,
                "R": 0.10,
                "P": -0.20,
                "Y": 0.30,
                "duration": 120,
                "is_async": 1,
            },
            2.0,
        )
    ]


def test_zero_tcp_velocity_stops_active_franky_velocity_control_once():
    fake = FakeSession()
    fake.get_payloads["stop_cartesian_velocity_control"] = {"is_ok": 1}
    bridge = make_bridge(fake)
    bridge.move_tcp_velocity_command(
        "left",
        linear_velocity=[0.01, 0.0, 0.0],
        angular_velocity=[0.0, 0.0, 0.0],
        duration_ms=120,
    )

    bridge.move_tcp_velocity_command(
        "left",
        linear_velocity=[0.0, 0.0, 0.0],
        angular_velocity=[0.0, 0.0, 0.0],
        duration_ms=120,
    )
    bridge.move_tcp_velocity_command(
        "left",
        linear_velocity=[0.0, 0.0, 0.0],
        angular_velocity=[0.0, 0.0, 0.0],
        duration_ms=120,
    )

    assert fake.gets == [
        ("http://franka-control:29000/ctl/stop_cartesian_velocity_control", 2.0)
    ]
