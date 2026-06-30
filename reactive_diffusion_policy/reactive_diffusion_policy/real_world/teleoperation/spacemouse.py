#!/usr/bin/env python3
"""3Dconnexion SpaceMouse input adapter.

The adapter prefers libspnav/spacenavd because it works well with wireless
SpaceMouse setups. If libspnav is not available, it can fall back to evdev when
the optional ``evdev`` Python package is installed.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import math
import select
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    from evdev import InputDevice, ecodes
except ImportError:  # pragma: no cover - only exercised when evdev is absent.
    InputDevice = None
    ecodes = None


logger = logging.getLogger(__name__)

SPNAV_EVENT_ANY = 0
SPNAV_EVENT_MOTION = 1
SPNAV_EVENT_BUTTON = 2


class _SpnavMotionEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("z", ctypes.c_int),
        ("rx", ctypes.c_int),
        ("ry", ctypes.c_int),
        ("rz", ctypes.c_int),
        ("period", ctypes.c_uint),
        ("data", ctypes.POINTER(ctypes.c_int)),
    ]


class _SpnavButtonEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("press", ctypes.c_int),
        ("bnum", ctypes.c_int),
    ]


class _SpnavDeviceEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("op", ctypes.c_int),
        ("id", ctypes.c_int),
        ("devtype", ctypes.c_int),
        ("usbid", ctypes.c_int * 2),
    ]


class _SpnavConfigEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("cfg", ctypes.c_int),
        ("data", ctypes.c_int * 6),
    ]


class _SpnavAxisEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("idx", ctypes.c_int),
        ("value", ctypes.c_int),
    ]


class _SpnavEvent(ctypes.Union):
    _fields_ = [
        ("type", ctypes.c_int),
        ("motion", _SpnavMotionEvent),
        ("button", _SpnavButtonEvent),
        ("dev", _SpnavDeviceEvent),
        ("cfg", _SpnavConfigEvent),
        ("axis", _SpnavAxisEvent),
    ]


class _SpnavLibrary:
    def __init__(self, cdll: ctypes.CDLL, library_path: str):
        self._cdll = cdll
        self.library_path = library_path
        self._configure_signatures()

    def _configure_signatures(self):
        self._cdll.spnav_open.restype = ctypes.c_int
        self._cdll.spnav_close.restype = ctypes.c_int
        self._cdll.spnav_fd.restype = ctypes.c_int
        self._cdll.spnav_client_name.argtypes = [ctypes.c_char_p]
        self._cdll.spnav_client_name.restype = ctypes.c_int
        self._cdll.spnav_sensitivity.argtypes = [ctypes.c_double]
        self._cdll.spnav_sensitivity.restype = ctypes.c_int
        self._cdll.spnav_remove_events.argtypes = [ctypes.c_int]
        self._cdll.spnav_remove_events.restype = ctypes.c_int
        self._cdll.spnav_poll_event.argtypes = [ctypes.POINTER(_SpnavEvent)]
        self._cdll.spnav_poll_event.restype = ctypes.c_int
        self._cdll.spnav_dev_name.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._cdll.spnav_dev_name.restype = ctypes.c_int
        self._cdll.spnav_dev_path.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._cdll.spnav_dev_path.restype = ctypes.c_int

    @classmethod
    def load(cls, explicit_path: Optional[str] = None) -> "_SpnavLibrary":
        candidate_paths = []
        if explicit_path is not None:
            candidate_paths.append(explicit_path)

        repo_root = Path(__file__).resolve().parents[3]
        candidate_paths.extend([
            str(repo_root / "spacenavd/libspnav/libspnav.so.0.4"),
            str(repo_root / "spacenavd/libspnav/libspnav.so"),
            "/usr/local/lib/libspnav.so",
            "/usr/lib/x86_64-linux-gnu/libspnav.so",
            "/usr/lib/libspnav.so",
        ])

        errors = []
        seen = set()
        for path in candidate_paths:
            if not path or path in seen:
                continue
            seen.add(path)
            try:
                return cls(ctypes.CDLL(path), path)
            except OSError as exc:
                errors.append(f"{path}: {exc}")

        raise FileNotFoundError("Could not find libspnav; tried=" + "; ".join(errors))

    def open(self) -> int:
        return self._cdll.spnav_open()

    def close(self) -> int:
        return self._cdll.spnav_close()

    def fd(self) -> int:
        return self._cdll.spnav_fd()

    def client_name(self, name: str) -> int:
        return self._cdll.spnav_client_name(name.encode("utf-8"))

    def sensitivity(self, value: float) -> int:
        return self._cdll.spnav_sensitivity(float(value))

    def remove_events(self, event_type: int) -> int:
        return self._cdll.spnav_remove_events(event_type)

    def poll_event(self) -> Tuple[int, _SpnavEvent]:
        event = _SpnavEvent()
        result = self._cdll.spnav_poll_event(ctypes.byref(event))
        return result, event

    def _read_string(self, func_name: str) -> Optional[str]:
        func = getattr(self._cdll, func_name)
        size = func(None, 0)
        if size <= 0:
            return None
        buffer = ctypes.create_string_buffer(size + 1)
        result = func(buffer, size + 1)
        if result < 0:
            return None
        return buffer.value.decode("utf-8", errors="replace")

    def device_name(self) -> Optional[str]:
        return self._read_string("spnav_dev_name")

    def device_path(self) -> Optional[str]:
        return self._read_string("spnav_dev_path")


@dataclass(frozen=True)
class SpaceMouseState:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    buttons: Tuple[bool, bool] = (False, False)
    timestamp: float = 0.0


def normalize_axis(
    value: float,
    minimum: float,
    maximum: float,
    deadband: float = 0.05,
) -> float:
    span = max(abs(minimum), abs(maximum), 1.0)
    normalized = max(-1.0, min(1.0, float(value) / span))

    if abs(normalized) <= deadband:
        return 0.0

    scaled = (abs(normalized) - deadband) / (1.0 - deadband)
    return math.copysign(scaled, normalized)


def spacemouse_state_to_motion(
    state: SpaceMouseState,
    linear_speed: float,
    angular_speed: float,
    operator_position_front: bool = True,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    linear = (-state.y, state.x, state.z)
    angular = (-state.roll, -state.pitch, state.yaw)

    if not operator_position_front:
        linear = (-linear[0], -linear[1], linear[2])
        angular = (-angular[0], -angular[1], angular[2])

    linear_velocity = tuple(component * linear_speed for component in linear)
    angular_velocity = tuple(component * angular_speed for component in angular)
    return linear_velocity, angular_velocity


class SpaceMouse:
    STATE_AXIS_NAMES = ("x", "y", "z", "roll", "pitch", "yaw")
    AXIS_NAMES = {} if ecodes is None else {
        ecodes.ABS_X: "x",
        ecodes.ABS_Y: "y",
        ecodes.ABS_Z: "z",
        ecodes.ABS_RX: "roll",
        ecodes.ABS_RY: "pitch",
        ecodes.ABS_RZ: "yaw",
    }
    BUTTON_NAMES = {} if ecodes is None else {
        ecodes.BTN_0: 0,
        ecodes.BTN_1: 1,
    }
    SPNAV_AXIS_NAMES = {
        "x": "x",
        "y": "y",
        "z": "z",
        "rx": "roll",
        "ry": "pitch",
        "rz": "yaw",
    }

    def __init__(
        self,
        device_path: Optional[str] = None,
        deadband: float = 0.05,
        grab: bool = False,
        backend: str = "auto",
        spnav_lib_path: Optional[str] = None,
        spnav_sensitivity: float = 1.0,
        spnav_axis_scale: float = 500.0,
    ):
        self.device_path = device_path
        self.deadband = deadband
        self.grab = grab
        self.backend = backend
        self.spnav_lib_path = spnav_lib_path
        self.spnav_sensitivity = spnav_sensitivity
        self.spnav_axis_scale = max(1.0, float(spnav_axis_scale))

        self._device: Optional[InputDevice] = None
        self._spnav: Optional[_SpnavLibrary] = None
        self._active_backend: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._axes_raw: Dict[str, float] = {name: 0.0 for name in self.STATE_AXIS_NAMES}
        self._axis_ranges: Dict[str, Tuple[float, float]] = {
            name: (-350.0, 350.0) for name in self.STATE_AXIS_NAMES
        }
        self._buttons = [False, False]
        self._state = SpaceMouseState(timestamp=time.time())

    @staticmethod
    def find_device_path() -> str:
        if InputDevice is None:
            raise FileNotFoundError("evdev is not installed, so /dev/input cannot be scanned")
        candidates = sorted(glob.glob("/dev/input/by-id/*3Dconnexion*event*"))
        if candidates:
            return candidates[0]
        raise FileNotFoundError("Could not find a 3Dconnexion SpaceMouse event device")

    def open(self) -> str:
        self._stop_event.clear()
        errors = []
        for backend_name in self._preferred_backends():
            try:
                if backend_name == "spnav":
                    return self._open_spnav()
                if backend_name == "evdev":
                    return self._open_evdev()
                raise ValueError(f"Unknown SpaceMouse backend: {backend_name}")
            except Exception as exc:
                errors.append(f"{backend_name}: {exc}")
                self.close()

        raise RuntimeError("Could not open SpaceMouse: " + " | ".join(errors))

    def close(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

        if self._device is not None:
            try:
                if self.grab:
                    self._device.ungrab()
            except OSError:
                pass
            self._device.close()
            self._device = None

        if self._spnav is not None:
            try:
                self._spnav.close()
            except Exception:
                pass
            self._spnav = None

        self._active_backend = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def _preferred_backends(self) -> Tuple[str, ...]:
        if self.backend != "auto":
            return (self.backend,)
        if self.device_path:
            return ("evdev", "spnav")
        return ("spnav", "evdev")

    def _open_evdev(self) -> str:
        if InputDevice is None or ecodes is None:
            raise RuntimeError("evdev backend is not available")

        self.device_path = self.device_path or self.find_device_path()
        self._device = InputDevice(self.device_path)
        capabilities = self._device.capabilities(absinfo=True)
        for code, abs_info in capabilities.get(ecodes.EV_ABS, []):
            axis_name = self.AXIS_NAMES.get(code)
            if axis_name is not None:
                self._axis_ranges[axis_name] = (float(abs_info.min), float(abs_info.max))

        if self.grab:
            self._device.grab()

        self._active_backend = "evdev"
        self._thread = threading.Thread(target=self._evdev_reader_loop, daemon=True)
        self._thread.start()
        logger.info("SpaceMouse connected: backend=evdev device=%s", self.device_path)
        return self.device_path

    def _open_spnav(self) -> str:
        self._spnav = _SpnavLibrary.load(self.spnav_lib_path)
        if self._spnav.open() == -1:
            raise RuntimeError("Could not connect to spacenavd")

        self._spnav.client_name("reactive_diffusion_policy.spacemouse")
        self._spnav.sensitivity(self.spnav_sensitivity)
        self._spnav.remove_events(SPNAV_EVENT_ANY)

        device_path = self._spnav.device_path()
        if device_path:
            self.device_path = device_path
        else:
            device_name = self._spnav.device_name() or "unknown-device"
            self.device_path = f"spnav:{device_name}"

        self._active_backend = "spnav"
        self._thread = threading.Thread(target=self._spnav_reader_loop, daemon=True)
        self._thread.start()
        logger.info(
            "SpaceMouse connected: backend=spnav device=%s lib=%s",
            self.device_path,
            self._spnav.library_path,
        )
        return self.device_path

    def _update_state_locked(self):
        self._state = SpaceMouseState(
            x=normalize_axis(*((self._axes_raw["x"],) + self._axis_ranges["x"]), deadband=self.deadband),
            y=normalize_axis(*((self._axes_raw["y"],) + self._axis_ranges["y"]), deadband=self.deadband),
            z=normalize_axis(*((self._axes_raw["z"],) + self._axis_ranges["z"]), deadband=self.deadband),
            roll=normalize_axis(*((self._axes_raw["roll"],) + self._axis_ranges["roll"]), deadband=self.deadband),
            pitch=normalize_axis(*((self._axes_raw["pitch"],) + self._axis_ranges["pitch"]), deadband=self.deadband),
            yaw=normalize_axis(*((self._axes_raw["yaw"],) + self._axis_ranges["yaw"]), deadband=self.deadband),
            buttons=(self._buttons[0], self._buttons[1]),
            timestamp=time.time(),
        )

    def _evdev_reader_loop(self):
        while not self._stop_event.is_set():
            if self._device is None:
                return

            ready, _, _ = select.select([self._device.fd], [], [], 0.1)
            if not ready:
                continue

            try:
                events = self._device.read()
            except BlockingIOError:
                continue
            except OSError:
                return

            with self._lock:
                for event in events:
                    if event.type == ecodes.EV_ABS:
                        axis_name = self.AXIS_NAMES.get(event.code)
                        if axis_name is not None:
                            self._axes_raw[axis_name] = float(event.value)
                    elif event.type == ecodes.EV_KEY:
                        button_index = self.BUTTON_NAMES.get(event.code)
                        if button_index is not None:
                            self._buttons[button_index] = bool(event.value)
                self._update_state_locked()

    def _bump_spnav_axis_range_locked(self, axis_name: str, raw_value: float):
        magnitude = max(self.spnav_axis_scale, abs(raw_value))
        current_min, current_max = self._axis_ranges[axis_name]
        if magnitude > max(abs(current_min), abs(current_max)):
            self._axis_ranges[axis_name] = (-magnitude, magnitude)

    def _handle_spnav_event_locked(self, event):
        if event.type == SPNAV_EVENT_MOTION:
            for src_name, dst_name in self.SPNAV_AXIS_NAMES.items():
                raw_value = float(getattr(event.motion, src_name))
                self._axes_raw[dst_name] = raw_value
                self._bump_spnav_axis_range_locked(dst_name, raw_value)
            self._update_state_locked()
            return

        if event.type == SPNAV_EVENT_BUTTON:
            button_index = int(event.button.bnum)
            if 0 <= button_index < len(self._buttons):
                self._buttons[button_index] = bool(event.button.press)
                self._update_state_locked()

    def _spnav_reader_loop(self):
        while not self._stop_event.is_set():
            if self._spnav is None:
                return

            fd = self._spnav.fd()
            if fd < 0:
                time.sleep(0.05)
                continue

            ready, _, _ = select.select([fd], [], [], 0.1)
            if not ready:
                continue

            with self._lock:
                while True:
                    result, event = self._spnav.poll_event()
                    if result == 0:
                        break
                    self._handle_spnav_event_locked(event)

    def get_state(self) -> SpaceMouseState:
        with self._lock:
            return self._state

    @property
    def active_backend(self) -> Optional[str]:
        return self._active_backend
