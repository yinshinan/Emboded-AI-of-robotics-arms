"""
RDP-compatible Franka server that forwards commands to the franky HTTP server.

The franky process owns the real FR3 connection. This bridge preserves the
Reactive Diffusion Policy robot API and translates requests to /ctl endpoints.
"""

import os
from typing import Any, Dict, Optional

import numpy as np
import requests
import scipy.spatial.transform as st
import uvicorn
from fastapi import FastAPI, HTTPException
from loguru import logger

from reactive_diffusion_policy.common.data_models import (
    BimanualRobotStates,
    MoveGripperRequest,
    TargetTCPRequest,
)


class FrankyHttpBridgeServer:
    def __init__(
        self,
        host_ip: str = "0.0.0.0",
        port: int = 8092,
        control_base_url: Optional[str] = None,
        control_host: str = "192.168.1.144",
        control_port: int = 29000,
        request_timeout: float = 2.0,
        gripper_state_timeout: float = 0.2,
        read_gripper_state: bool = False,
        position_mode: str = "absolute",
        position_is_async: bool = True,
        velocity_is_async: bool = True,
        velocity_zero_epsilon: float = 1e-6,
        gripper_is_async: bool = True,
        session: Optional[requests.Session] = None,
        bimanual_teleop: bool = False,
        **kwargs,
    ):
        self.host_ip = host_ip
        self.port = int(port)
        self.control_base_url = self._resolve_control_base_url(
            control_base_url=control_base_url,
            control_host=control_host,
            control_port=control_port,
        )
        self.request_timeout = float(request_timeout)
        self.gripper_state_timeout = float(gripper_state_timeout)
        self.read_gripper_state = bool(read_gripper_state)
        self.position_mode = position_mode
        self.position_is_async = bool(position_is_async)
        self.velocity_is_async = bool(velocity_is_async)
        self.velocity_zero_epsilon = float(velocity_zero_epsilon)
        self.gripper_is_async = bool(gripper_is_async)
        self.bimanual_teleop = bool(bimanual_teleop)
        self.last_gripper_state = [0.0, 0.0]
        self._velocity_active = False
        self.session = session or requests.Session()
        self.session.trust_env = False

        if kwargs:
            logger.debug(f"Ignoring unsupported Franky HTTP config keys: {sorted(kwargs.keys())}")

        self.app = FastAPI()
        self.setup_routes()

    @staticmethod
    def _resolve_control_base_url(
        control_base_url: Optional[str],
        control_host: str,
        control_port: int,
    ) -> str:
        env_url = os.getenv("FRANKA_SERVER_URL")
        if env_url:
            return env_url.rstrip("/")
        if control_base_url:
            return control_base_url.rstrip("/")
        return f"http://{control_host}:{int(control_port)}/ctl"

    def setup_routes(self):
        @self.app.post("/clear_fault")
        async def clear_fault() -> Dict[str, str]:
            self._get("recover")
            return {"message": "Franka recover requested"}

        @self.app.get("/get_current_tcp/{robot_side}")
        async def get_current_tcp(robot_side: str):
            try:
                self._validate_robot_side(robot_side)
                return self.get_current_tcp()
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.error(f"Failed to get current TCP from Franky HTTP server: {exc}")
                raise HTTPException(status_code=502, detail="Failed to get current TCP")

        @self.app.get("/get_current_robot_states")
        async def get_current_robot_states() -> BimanualRobotStates:
            try:
                return BimanualRobotStates(**self.get_robot_state())
            except Exception as exc:
                logger.error(f"Failed to get robot state from Franky HTTP server: {exc}")
                raise HTTPException(status_code=502, detail="Failed to get robot state")

        @self.app.post("/move_tcp/{robot_side}")
        async def move_tcp(robot_side: str, request: TargetTCPRequest) -> Dict[str, str]:
            try:
                return self.move_tcp_command(robot_side, request)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.error(f"Failed to forward TCP command to Franky HTTP server: {exc}")
                raise HTTPException(status_code=502, detail="Failed to move TCP")

        @self.app.post("/move_tcp_velocity/{robot_side}")
        async def move_tcp_velocity(robot_side: str, request: Dict[str, Any]) -> Dict[str, str]:
            try:
                duration_ms = request.get("duration_ms", request.get("duration", 150))
                return self.move_tcp_velocity_command(
                    robot_side=robot_side,
                    linear_velocity=request.get("linear_velocity", [0.0, 0.0, 0.0]),
                    angular_velocity=request.get("angular_velocity", [0.0, 0.0, 0.0]),
                    duration_ms=int(duration_ms),
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.error(f"Failed to forward TCP velocity command to Franky HTTP server: {exc}")
                raise HTTPException(status_code=502, detail="Failed to move TCP velocity")

        @self.app.post("/move_gripper/{robot_side}")
        async def move_gripper(robot_side: str, request: MoveGripperRequest) -> Dict[str, str]:
            try:
                return self.move_gripper_command(robot_side, request)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.error(f"Failed to forward gripper command to Franky HTTP server: {exc}")
                raise HTTPException(status_code=502, detail="Failed to move gripper")

        @self.app.post("/move_gripper_force/{robot_side}")
        async def move_gripper_force(robot_side: str, request: MoveGripperRequest) -> Dict[str, str]:
            try:
                return self.move_gripper_force_command(robot_side, request)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.error(f"Failed to forward grasp command to Franky HTTP server: {exc}")
                raise HTTPException(status_code=502, detail="Failed to move gripper with force")

        @self.app.post("/stop_gripper/{robot_side}")
        async def stop_gripper(robot_side: str) -> Dict[str, str]:
            try:
                self._validate_robot_side(robot_side)
                self._post("gripper_control", {"mode": "wait", "is_async": 0})
                return {"message": "Franka gripper wait requested"}
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.error(f"Failed to forward stop gripper command to Franky HTTP server: {exc}")
                raise HTTPException(status_code=502, detail="Failed to stop gripper")

        @self.app.post("/birobot_go_home")
        async def go_home() -> Dict[str, str]:
            self._get("goto_init_pos", timeout=20.0)
            return {"message": "Franka goto_init_pos requested"}

    def _validate_robot_side(self, robot_side: str):
        if robot_side != "left":
            raise ValueError("Franky HTTP bridge currently supports only the left arm")

    def _url(self, path: str) -> str:
        return f"{self.control_base_url}/{path.lstrip('/')}"

    def _get(self, path: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        response = self.session.get(
            self._url(path),
            timeout=self.request_timeout if timeout is None else timeout,
        )
        response.raise_for_status()
        return self._checked_payload(response.json(), path)

    def _post(
        self,
        path: str,
        data: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        response = self.session.post(
            self._url(path),
            json=data,
            timeout=self.request_timeout if timeout is None else timeout,
        )
        response.raise_for_status()
        return self._checked_payload(response.json(), path)

    @staticmethod
    def _checked_payload(payload: Any, path: str) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected non-dict response from /ctl/{path}: {payload!r}")
        if payload.get("is_ok", 1) == 0:
            raise RuntimeError(f"Franka server rejected /ctl/{path}: {payload}")
        return payload

    def get_current_tcp(self):
        return self._curr_payload_to_tcp(self._get("get_curr"))

    def get_robot_state(self) -> Dict[str, Any]:
        tcp = self.get_current_tcp()
        gripper_state = self._read_gripper_state() if self.read_gripper_state else self.last_gripper_state
        return {
            "leftRobotTCP": tcp,
            "leftRobotTCPVel": [0.0] * 6,
            "leftRobotTCPWrench": [0.0] * 6,
            "leftGripperState": gripper_state,
        }

    def move_tcp_command(self, robot_side: str, request: TargetTCPRequest) -> Dict[str, str]:
        self._validate_robot_side(robot_side)
        target_tcp = [float(value) for value in request.target_tcp]
        payload = self._target_tcp_to_position_payload(target_tcp)
        self._post("cartesian_position_control", payload)
        return {"message": "Franka TCP command forwarded to franky HTTP server"}

    def move_tcp_velocity_command(
        self,
        robot_side: str,
        linear_velocity,
        angular_velocity,
        duration_ms: int = 150,
    ) -> Dict[str, str]:
        self._validate_robot_side(robot_side)
        linear_velocity = [float(value) for value in linear_velocity]
        angular_velocity = [float(value) for value in angular_velocity]
        if len(linear_velocity) != 3:
            raise ValueError(f"linear_velocity must have 3 values, got {len(linear_velocity)}")
        if len(angular_velocity) != 3:
            raise ValueError(f"angular_velocity must have 3 values, got {len(angular_velocity)}")

        velocity_norm = np.linalg.norm(np.asarray(linear_velocity + angular_velocity, dtype=np.float64))
        if velocity_norm <= self.velocity_zero_epsilon:
            if self._velocity_active:
                self._get("stop_cartesian_velocity_control")
                self._velocity_active = False
            return {"message": "Franka TCP velocity stopped"}

        payload = {
            "x": linear_velocity[0],
            "y": linear_velocity[1],
            "z": linear_velocity[2],
            "R": angular_velocity[0],
            "P": angular_velocity[1],
            "Y": angular_velocity[2],
            "duration": int(duration_ms),
            "is_async": int(self.velocity_is_async),
        }
        self._post("cartesian_velocity_control", payload)
        self._velocity_active = True
        return {"message": "Franka TCP velocity command forwarded to franky HTTP server"}

    def move_gripper_command(self, robot_side: str, request: MoveGripperRequest) -> Dict[str, str]:
        self._validate_robot_side(robot_side)
        payload = self._gripper_payload("move", request)
        self._post("gripper_control", payload)
        self.last_gripper_state = [float(request.width), float(request.force_limit)]
        return {"message": f"Franka gripper moving to width {request.width}"}

    def move_gripper_force_command(self, robot_side: str, request: MoveGripperRequest) -> Dict[str, str]:
        self._validate_robot_side(robot_side)
        payload = self._gripper_payload("grasp", request)
        self._post("gripper_control", payload)
        self.last_gripper_state = [float(request.width), float(request.force_limit)]
        return {"message": f"Franka gripper grasping with force {request.force_limit}"}

    def _target_tcp_to_position_payload(self, target_tcp):
        if len(target_tcp) != 7:
            raise ValueError(f"target_tcp must have 7 values, got {len(target_tcp)}")
        x, y, z = target_tcp[:3]
        qw, qx, qy, qz = target_tcp[3:]
        roll, pitch, yaw = st.Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz")
        return {
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "R": float(roll),
            "P": float(pitch),
            "Y": float(yaw),
            "mode": self.position_mode,
            "is_async": int(self.position_is_async),
        }

    def _gripper_payload(self, mode: str, request: MoveGripperRequest):
        return {
            "mode": mode,
            "width": float(request.width),
            "speed": float(request.velocity),
            "force": float(request.force_limit),
            "is_async": int(self.gripper_is_async),
        }

    def _curr_payload_to_tcp(self, payload: Dict[str, Any]):
        ee = payload.get("ee")
        if ee is None:
            ee = payload.get("pose")
        if _is_matrix4(ee):
            return _matrix4_to_tcp_wxyz(ee)
        if _is_pose6(ee):
            return _xyz_rpy_to_tcp_wxyz(ee)
        if _is_tcp7(ee):
            return [float(value) for value in ee]
        raise RuntimeError(f"Franka get_curr response does not contain a usable ee pose: {payload}")

    def _read_gripper_state(self):
        try:
            payload = self._get("gripper_state", timeout=self.gripper_state_timeout)
        except requests.RequestException as exc:
            logger.warning(f"Could not read Franka gripper_state; using cached state: {exc}")
            return self.last_gripper_state

        state = payload.get("data", payload)
        width = state.get("width", self.last_gripper_state[0]) if isinstance(state, dict) else self.last_gripper_state[0]
        force = state.get("force", state.get("grasping_force", self.last_gripper_state[1])) if isinstance(state, dict) else self.last_gripper_state[1]
        self.last_gripper_state = [float(width), float(force)]
        return self.last_gripper_state

    def run(self):
        logger.info(
            f"Starting Franky HTTP bridge on {self.host_ip}:{self.port}, "
            f"forwarding to {self.control_base_url}"
        )
        uvicorn.run(self.app, host=self.host_ip, port=self.port)


def _is_matrix4(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(row, list) and len(row) == 4 for row in value)
    )


def _is_pose6(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 6


def _is_tcp7(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 7


def _matrix4_to_tcp_wxyz(matrix: list[list[float]]):
    transform = np.asarray(matrix, dtype=np.float64)
    position = transform[:3, 3]
    quat_xyzw = st.Rotation.from_matrix(transform[:3, :3]).as_quat()
    return [
        float(position[0]),
        float(position[1]),
        float(position[2]),
        float(quat_xyzw[3]),
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
    ]


def _xyz_rpy_to_tcp_wxyz(pose: list[float]):
    x, y, z, roll, pitch, yaw = [float(value) for value in pose]
    quat_xyzw = st.Rotation.from_euler("xyz", [roll, pitch, yaw]).as_quat()
    return [x, y, z, float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])]


FrankaServer = FrankyHttpBridgeServer
