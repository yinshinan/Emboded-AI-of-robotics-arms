import threading
import multiprocessing
import time
import os

import rclpy
from reactive_diffusion_policy.real_world.real_world_transforms import RealWorldTransforms
from reactive_diffusion_policy.real_world.teleoperation.teleop_server import TeleopServer
from reactive_diffusion_policy.real_world.publisher.bimanual_robot_publisher import BimanualRobotPublisher
import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger

try:
    import psutil
except ImportError:
    psutil = None

# add this to prevent assigning too may threads when using numpy
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"
os.environ["NUMEXPR_NUM_THREADS"] = "12"
os.environ["OMP_NUM_THREADS"] = "12"

import cv2
# add this to prevent assigning too may threads when using open-cv
cv2.setNumThreads(12)

def set_process_cpu_affinity(num_cores_to_bind: int = 8):
    total_cores = psutil.cpu_count() if psutil is not None else os.cpu_count()
    if total_cores is None or total_cores <= 0:
        logger.warning("Could not determine CPU count; skipping CPU affinity setup")
        return

    num_cores = min(num_cores_to_bind, total_cores)
    cores_to_bind = set(range(total_cores - num_cores, total_cores))
    try:
        os.sched_setaffinity(0, cores_to_bind)
    except (AttributeError, OSError) as exc:
        logger.warning(f"Could not set CPU affinity to {cores_to_bind}: {exc}")


# Set CPU affinity to the last cores when possible to reduce scheduling jitter.
set_process_cpu_affinity()

def resolve_robot_name(cfg: DictConfig) -> str:
    return cfg.task.get(
        "robot_name",
        cfg.task.robot_server.get("robot_name", "flexiv-rizon"),
    )

def create_robot_publisher_node(cfg: DictConfig, transforms: RealWorldTransforms):
    rclpy.init(args=None)
    robot_publisher_node = BimanualRobotPublisher(transforms=transforms,
                                                  **cfg.task.publisher.robot_publisher)
    try:
        rclpy.spin(robot_publisher_node)
    except KeyboardInterrupt:
        robot_publisher_node.destroy_node()
        # rclpy.shutdown()

@hydra.main(
    config_path="reactive_diffusion_policy/config", config_name="real_world_env", version_base="1.3"
)
def main(cfg: DictConfig):
    # create robot server
    robot_name = resolve_robot_name(cfg)
    if robot_name == "flexiv-rizon":
        from reactive_diffusion_policy.real_world.robot.bimanual_flexiv_server import BimanualFlexivServer
        robot_server = BimanualFlexivServer(**cfg.task.robot_server)
    elif robot_name == "franka":
        franka_backend = cfg.task.robot_server.get("backend", "deoxys")
        if franka_backend == "franky_http":
            from reactive_diffusion_policy.real_world.robot.franka_server_franky_http import FrankyHttpBridgeServer as FrankaServer
        elif franka_backend == "deoxys":
            from reactive_diffusion_policy.real_world.robot.franka_server_deoxys import FrankaServer
        else:
            raise ValueError(f"Unknown Franka backend: {franka_backend}")
        robot_server = FrankaServer(**cfg.task.robot_server)
    else:
        raise ValueError(f"Unknown robot name: {robot_name}")
    robot_server_thread = threading.Thread(target=robot_server.run, daemon=True)
    # start the robot server
    robot_server_thread.start()
    # wait for the robot server to start
    time.sleep(1)

    # create optional Unity/TactAR teleop server
    transforms = RealWorldTransforms(option=cfg.task.transforms)    
    teleop_process = None
    teleop_server_cfg = OmegaConf.to_container(cfg.task.teleop_server, resolve=True)
    teleop_server_enabled = teleop_server_cfg.pop("enabled", True)
    if teleop_server_enabled:
        teleop_server = TeleopServer(robot_server_ip=cfg.task.robot_server.host_ip,
                                     robot_server_port=cfg.task.robot_server.port,
                                     transforms=transforms,
                                     **teleop_server_cfg)
        teleop_process = multiprocessing.Process(target=teleop_server.run)
        logger.debug("Teleop server Intialized!")
    else:
        logger.info("Unity/TactAR teleop server disabled by cfg.task.teleop_server.enabled")

    publisher_process = multiprocessing.Process(target=create_robot_publisher_node, args=(cfg, transforms))
    logger.debug("Bimanual publisher Intialized!")
    try:
        publisher_process.start()
        if teleop_process is not None:
            teleop_process.start()

        publisher_process.join()
        robot_server_thread.join()
    except KeyboardInterrupt:
        if teleop_process is not None:
            teleop_process.terminate()
        publisher_process.terminate()
    finally:
        # Wait for the process and thread to finish
        if teleop_process is not None:
            teleop_process.join()
            logger.info("Teleop server process finished")
        publisher_process.join()
        logger.info("Publisher process finished")


if __name__ == "__main__":
    main()
