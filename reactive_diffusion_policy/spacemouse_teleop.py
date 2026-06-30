#!/usr/bin/env python3
"""SpaceMouse teleoperation entrypoint for the RDP Franka HTTP server.

Run this next to ``teleop.py`` when collecting demonstrations with a 3D
SpaceMouse. The script does not talk to ROS directly; it only sends commands to
the existing robot server, so the normal RDP publisher/recorder path remains the
source of demonstration data.
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Dict, Optional, Tuple

import numpy as np
import requests
import scipy.spatial.transform as st

from reactive_diffusion_policy.common.precise_sleep import precise_wait
from reactive_diffusion_policy.real_world.teleoperation.spacemouse import (
    SpaceMouse,
    SpaceMouseState,
    spacemouse_state_to_motion,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RobotHttpClient:
    def __init__(self, host: str, port: int, read_timeout: float = 0.002):
        self.host = host
        self.port = port
        self.read_timeout = read_timeout
        self.session = requests.session()
        self.session.trust_env = False

    def _url(self, endpoint: str) -> str:
        return f"http://{self.host}:{self.port}{endpoint}"

    def get(self, endpoint: str):
        response = self.session.get(self._url(endpoint))
        response.raise_for_status()
        return response.json()

    def post(self, endpoint: str, data: Optional[dict] = None, tolerate_timeout: bool = False):
        try:
            response = self.session.post(self._url(endpoint), json=data, timeout=self.read_timeout)
        except requests.exceptions.ReadTimeout:
            if tolerate_timeout:
                return {}
            raise

        response.raise_for_status()
        return response.json()


class SpaceMouseHttpTeleop:
    def __init__(
        self,
        robot_server_ip: str,
        robot_server_port: int,
        robot_side: str = "left",
        fps: float = 60.0,
        linear_speed: float = 0.05,
        angular_speed: float = 0.40,
        control_mode: str = "pose",
        operator_position_front: bool = True,
        workspace_limits: Optional[Dict[str, Tuple[float, float]]] = None,
        spacemouse_device: Optional[str] = None,
        spacemouse_backend: str = "auto",
        spacemouse_lib_path: Optional[str] = None,
        spacemouse_max_value: float = 500.0,
        spacemouse_deadband: float = 0.05,
        gripper_open_width: float = 0.078,
        gripper_closed_width: float = 0.0,
        gripper_velocity: float = 0.1,
        gripper_force_limit: float = 7.0,
        enable_gripper: bool = True,
        enable_home_button: bool = True,
        read_timeout: float = 0.002,
    ):
        self.robot_side = robot_side
        self.fps = float(fps)
        self.control_cycle_time = 1.0 / self.fps
        self.linear_speed = linear_speed
        self.angular_speed = angular_speed
        if control_mode not in ("pose", "velocity"):
            raise ValueError(f"Unknown control_mode: {control_mode}")
        self.control_mode = control_mode
        self.operator_position_front = operator_position_front
        self.workspace_limits = workspace_limits
        self.gripper_open_width = gripper_open_width
        self.gripper_closed_width = gripper_closed_width
        self.gripper_velocity = gripper_velocity
        self.gripper_force_limit = gripper_force_limit
        self.enable_gripper = enable_gripper
        self.enable_home_button = enable_home_button

        self.client = RobotHttpClient(
            host=robot_server_ip,
            port=robot_server_port,
            read_timeout=read_timeout,
        )
        self.spacemouse = SpaceMouse(
            device_path=spacemouse_device,
            deadband=spacemouse_deadband,
            backend=spacemouse_backend,
            spnav_lib_path=spacemouse_lib_path,
            spnav_axis_scale=spacemouse_max_value,
        )

        self._last_buttons = (False, False)
        self._gripper_closed = False
        self._target_tcp: Optional[np.ndarray] = None
        self._home_tcp: Optional[np.ndarray] = None
        self._running = False

    def _current_tcp(self) -> np.ndarray:
        try:
            states = self.client.get("/get_current_robot_states")
            key = "leftRobotTCP" if self.robot_side == "left" else "rightRobotTCP"
            tcp = states[key]
        except Exception:
            tcp = self.client.get(f"/get_current_tcp/{self.robot_side}")

        tcp_array = np.asarray(tcp, dtype=np.float64)
        if tcp_array.shape != (7,):
            raise RuntimeError(f"Expected 7D TCP pose, got shape={tcp_array.shape}")
        return self._normalize_tcp_quaternion(tcp_array)

    @staticmethod
    def _normalize_tcp_quaternion(tcp: np.ndarray) -> np.ndarray:
        result = np.asarray(tcp, dtype=np.float64).copy()
        quat_norm = np.linalg.norm(result[3:])
        if quat_norm <= 1e-9:
            raise RuntimeError("Robot server returned an invalid TCP quaternion")
        result[3:] = result[3:] / quat_norm
        return result

    @staticmethod
    def _quat_wxyz_to_xyzw(quat_wxyz: np.ndarray) -> np.ndarray:
        return np.asarray([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)

    @staticmethod
    def _quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
        return np.asarray([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)

    def _clip_workspace(self, position: np.ndarray) -> np.ndarray:
        clipped = np.asarray(position, dtype=np.float64).copy()
        if self.workspace_limits is None:
            return clipped

        for index, axis_name in enumerate(("x", "y", "z")):
            if axis_name not in self.workspace_limits:
                continue
            lower, upper = self.workspace_limits[axis_name]
            clipped[index] = np.clip(clipped[index], lower, upper)
        return clipped

    def _integrate_tcp(
        self,
        tcp: np.ndarray,
        linear_velocity: np.ndarray,
        angular_velocity: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        next_tcp = tcp.copy()
        next_tcp[:3] = self._clip_workspace(next_tcp[:3] + linear_velocity * dt)

        angle = np.linalg.norm(angular_velocity * dt)
        if angle > 1e-9:
            current_rot = st.Rotation.from_quat(self._quat_wxyz_to_xyzw(next_tcp[3:]))
            delta_rot = st.Rotation.from_rotvec(angular_velocity * dt)
            next_rot = delta_rot * current_rot
            next_tcp[3:] = self._quat_xyzw_to_wxyz(next_rot.as_quat())

        return self._normalize_tcp_quaternion(next_tcp)

    def _send_tcp(self, tcp: np.ndarray):
        self.client.post(
            f"/move_tcp/{self.robot_side}",
            {"target_tcp": tcp.tolist()},
            tolerate_timeout=True,
        )

    def _send_tcp_velocity(self, linear_velocity: np.ndarray, angular_velocity: np.ndarray):
        duration_ms = max(1, int(round(self.control_cycle_time * 1000.0 * 2.0)))
        self.client.post(
            f"/move_tcp_velocity/{self.robot_side}",
            {
                "linear_velocity": np.asarray(linear_velocity, dtype=np.float64).tolist(),
                "angular_velocity": np.asarray(angular_velocity, dtype=np.float64).tolist(),
                "duration_ms": duration_ms,
            },
            tolerate_timeout=True,
        )

    def _send_gripper(self, width: float):
        self.client.post(
            f"/move_gripper/{self.robot_side}",
            {
                "width": width,
                "velocity": self.gripper_velocity,
                "force_limit": self.gripper_force_limit,
            },
            tolerate_timeout=True,
        )

    def _toggle_gripper(self):
        if not self.enable_gripper:
            return
        self._gripper_closed = not self._gripper_closed
        width = self.gripper_closed_width if self._gripper_closed else self.gripper_open_width
        logger.info("Gripper target width: %.4f", width)
        self._send_gripper(width)

    def _handle_buttons(self, state: SpaceMouseState):
        if state.buttons[0] and not self._last_buttons[0]:
            self._toggle_gripper()

        if self.enable_home_button and state.buttons[1] and not self._last_buttons[1]:
            if self._home_tcp is not None:
                logger.info("Returning target TCP to startup pose")
                self._target_tcp = self._home_tcp.copy()
                self._send_tcp(self._target_tcp)

        self._last_buttons = state.buttons

    def _compute_motion(self, state: SpaceMouseState) -> Tuple[np.ndarray, np.ndarray]:
        linear_velocity, angular_velocity = spacemouse_state_to_motion(
            state=state,
            linear_speed=self.linear_speed,
            angular_speed=self.angular_speed,
            operator_position_front=self.operator_position_front,
        )
        return np.asarray(linear_velocity, dtype=np.float64), np.asarray(angular_velocity, dtype=np.float64)

    def run(self, max_steps: Optional[int] = None, status_interval: float = 1.0):
        device_path = self.spacemouse.open()
        self._target_tcp = self._current_tcp()
        self._home_tcp = self._target_tcp.copy()

        logger.info(
            "SpaceMouse teleop started: backend=%s device=%s robot_side=%s fps=%.1f",
            self.spacemouse.active_backend,
            device_path,
            self.robot_side,
            self.fps,
        )
        logger.info("Controls: cap=XYZ/RPY velocity, button0=toggle gripper, button1=startup TCP")
        if self.workspace_limits is not None:
            logger.info("Workspace limits: %s", self.workspace_limits)

        self._running = True
        t_start = time.monotonic()
        last_loop_time = t_start
        last_status_time = 0.0
        iter_idx = 0

        try:
            while self._running:
                now = time.monotonic()
                dt = max(1e-4, now - last_loop_time)
                last_loop_time = now

                state = self.spacemouse.get_state()
                self._handle_buttons(state)

                linear_velocity, angular_velocity = self._compute_motion(state)
                if self.control_mode == "velocity":
                    self._send_tcp_velocity(linear_velocity, angular_velocity)
                    self._target_tcp = self._integrate_tcp(
                        tcp=self._target_tcp,
                        linear_velocity=linear_velocity,
                        angular_velocity=angular_velocity,
                        dt=dt,
                    )
                else:
                    self._target_tcp = self._integrate_tcp(
                        tcp=self._target_tcp,
                        linear_velocity=linear_velocity,
                        angular_velocity=angular_velocity,
                        dt=dt,
                    )
                    self._send_tcp(self._target_tcp)

                wall_now = time.time()
                if wall_now - last_status_time >= status_interval:
                    logger.info(
                        "teleop heartbeat: pos=[%.3f, %.3f, %.3f] buttons=%s gripper_closed=%s",
                        self._target_tcp[0],
                        self._target_tcp[1],
                        self._target_tcp[2],
                        state.buttons,
                        self._gripper_closed,
                    )
                    last_status_time = wall_now

                iter_idx += 1
                if max_steps is not None and iter_idx >= max_steps:
                    break

                t_wait = t_start + iter_idx * self.control_cycle_time
                precise_wait(t_wait, time_func=time.monotonic)
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received, stopping SpaceMouse teleop")
        finally:
            self._running = False
            self.spacemouse.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="3Dconnexion SpaceMouse teleop for the RDP Franka server")
    parser.add_argument("--robot-server-ip", default="127.0.0.1", help="FastAPI robot server host")
    parser.add_argument("--robot-server-port", type=int, default=8092, help="FastAPI robot server port")
    parser.add_argument("--robot-side", choices=("left", "right"), default="left", help="Robot side to command")
    parser.add_argument("--fps", type=float, default=60.0, help="Command frequency sent to the robot server")
    parser.add_argument("--linear-speed", type=float, default=0.05, help="Max linear speed in m/s")
    parser.add_argument("--angular-speed", type=float, default=0.40, help="Max angular speed in rad/s")
    parser.add_argument("--control-mode", choices=("pose", "velocity"), default="pose")
    parser.add_argument("--operator-position-front", action="store_true", default=True, help="Operator stands in front")
    parser.add_argument("--operator-position-back", action="store_true", help="Operator stands behind the robot")
    parser.add_argument("--spacemouse-device", default=None, help="Optional /dev/input event path for evdev backend")
    parser.add_argument("--spacemouse-backend", choices=("auto", "spnav", "evdev"), default="auto")
    parser.add_argument("--spacemouse-lib-path", default=None, help="Explicit libspnav.so path")
    parser.add_argument("--spacemouse-max-value", type=float, default=500.0, help="Raw full-scale value for spnav")
    parser.add_argument("--spacemouse-deadband", type=float, default=0.05, help="Normalized deadband")
    parser.add_argument("--disable-gripper", action="store_true", help="Do not send gripper commands")
    parser.add_argument("--disable-home-button", action="store_true", help="Ignore button1 startup-pose return")
    parser.add_argument("--gripper-open-width", type=float, default=0.078)
    parser.add_argument("--gripper-closed-width", type=float, default=0.0)
    parser.add_argument("--gripper-velocity", type=float, default=0.1)
    parser.add_argument("--gripper-force-limit", type=float, default=7.0)
    parser.add_argument("--x-min", type=float, default=0.20)
    parser.add_argument("--x-max", type=float, default=0.70)
    parser.add_argument("--y-min", type=float, default=-0.40)
    parser.add_argument("--y-max", type=float, default=0.40)
    parser.add_argument("--z-min", type=float, default=0.05)
    parser.add_argument("--z-max", type=float, default=0.80)
    parser.add_argument("--read-timeout", type=float, default=0.002, help="HTTP read timeout for motion posts")
    parser.add_argument("--max-steps", type=int, default=None, help="Run a finite number of loop steps")
    parser.add_argument("--status-interval", type=float, default=1.0, help="Heartbeat log interval")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    teleop = SpaceMouseHttpTeleop(
        robot_server_ip=args.robot_server_ip,
        robot_server_port=args.robot_server_port,
        robot_side=args.robot_side,
        fps=args.fps,
        linear_speed=args.linear_speed,
        angular_speed=args.angular_speed,
        control_mode=args.control_mode,
        operator_position_front=not args.operator_position_back,
        workspace_limits={
            "x": (args.x_min, args.x_max),
            "y": (args.y_min, args.y_max),
            "z": (args.z_min, args.z_max),
        },
        spacemouse_device=args.spacemouse_device,
        spacemouse_backend=args.spacemouse_backend,
        spacemouse_lib_path=args.spacemouse_lib_path,
        spacemouse_max_value=args.spacemouse_max_value,
        spacemouse_deadband=args.spacemouse_deadband,
        gripper_open_width=args.gripper_open_width,
        gripper_closed_width=args.gripper_closed_width,
        gripper_velocity=args.gripper_velocity,
        gripper_force_limit=args.gripper_force_limit,
        enable_gripper=not args.disable_gripper,
        enable_home_button=not args.disable_home_button,
        read_timeout=args.read_timeout,
    )
    teleop.run(max_steps=args.max_steps, status_interval=args.status_interval)


if __name__ == "__main__":
    main()
