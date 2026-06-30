"""Minimal ``bson.dumps`` fallback for offline robot bringup.

The real BSON package is only used here to serialize UDP visualization payloads
for the VR/TactAR side channel. For SpaceMouse data collection, recording uses
ROS topics, so a JSON-bytes fallback is enough to keep the publisher process
running when the external package cannot be installed.
"""

from __future__ import annotations

import json
from typing import Any


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _to_jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def dumps(value: Any) -> bytes:
    return json.dumps(_to_jsonable(value), separators=(",", ":")).encode("utf-8")
