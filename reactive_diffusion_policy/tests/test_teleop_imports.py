import importlib

from omegaconf import OmegaConf


def test_teleop_import_does_not_require_robot_backend_packages():
    teleop = importlib.import_module("teleop")

    assert hasattr(teleop, "main")


def test_resolve_robot_name_uses_task_level_robot_name():
    teleop = importlib.import_module("teleop")
    cfg = OmegaConf.create({
        "task": {
            "robot_name": "franka",
            "robot_server": {
                "backend": "franky_http",
            },
        },
    })

    assert teleop.resolve_robot_name(cfg) == "franka"
