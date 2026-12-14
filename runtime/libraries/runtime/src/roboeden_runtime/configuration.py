"""One deployment selection shared by the host and its skill workers."""

from dataclasses import dataclass
from pathlib import Path
import tomllib
import math


@dataclass(frozen=True)
class RuntimeConfiguration:
    path: Path
    robot_configs: Path
    robot_id: str
    camera_config: str
    package_config: Path
    network_source: Path
    network_checkpoints: Path
    observation_depth_margin_m: float

    @property
    def robot_dir(self):
        return self.robot_configs / self.robot_id

    def grasping_options(self):
        return dict(
            robot_id=self.robot_id,
            robot_configs=str(self.robot_configs),
            camera_config=self.camera_config,
            config_path=str(self.package_config),
            network_source=str(self.network_source),
            network_checkpoints=str(self.network_checkpoints),
        )


def load_runtime_configuration(path):
    """Resolve explicit TOML path; missing files/invalid selections fail at startup."""
    path = Path(path).expanduser().resolve(strict=True)
    data = tomllib.loads(path.read_text())
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported runtime configuration schema")
    robot, inference = data["robot"], data["inference"]
    margin = data["observation"]["depth_margin_m"]
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or margin < 0
    ):
        raise ValueError("observation.depth_margin_m must be a finite nonnegative number in metres")
    from roboeden_robot.selection import configured_robot
    selected=configured_robot(robot,path.parent)

    def resolve(value):
        return (path.parent / value).resolve(strict=True)

    return RuntimeConfiguration(
        path,
        selected.robot_configs,
        selected.robot_id,
        selected.camera_config,
        resolve(robot["package_config"]),
        (path.parent / inference["network_source"]).resolve(),
        (path.parent / inference["network_checkpoints"]).resolve(),
        float(margin),
    )

@dataclass(frozen=True)
class RobotConfiguration:
    path: Path
    robot_configs: Path
    robot_id: str
    camera_config: str


def load_robot_configuration(path):
    """Read only robot identity/calibration, without grasp networks or an application."""
    path=Path(path).expanduser().resolve(strict=True)
    data=tomllib.loads(path.read_text())
    if data.get('schema_version')!=1:raise ValueError('Unsupported robot configuration schema')
    from roboeden_robot.selection import configured_robot
    if 'robot' in data:
        selected=configured_robot(data['robot'],path.parent)
    else:
        from roboeden_robot import load_selection
        selected=load_selection(path)
    return RobotConfiguration(path,selected.robot_configs,selected.robot_id,selected.camera_config)
