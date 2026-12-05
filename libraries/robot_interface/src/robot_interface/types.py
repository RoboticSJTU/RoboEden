"""Public data contracts. All positions use metres or radians; time uses seconds."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class RGBDImage:
    name: str
    rgb: np.ndarray  # uint8 [H,W,3], RGB, top-left origin
    depth: np.ndarray  # float32 [H,W], metres along camera optical Z
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RGBFrame:
    """Recording-only pixels; consumers must not mutate or use as RGB-D."""
    name: str
    rgb: np.ndarray


@dataclass(frozen=True)
class RecordingFrame:
    images: List[RGBFrame]
    step_index: int
    sim_time: float


@dataclass(frozen=True)
class RecordingStep:
    frame: RecordingFrame
    terminated: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class RobotState:
    joint_names: Tuple[str, ...]
    joint_positions: np.ndarray  # arm only, radians, ordered by joint_names
    joint_velocities: np.ndarray  # rad/s
    gripper_joint_positions: np.ndarray  # native coordinates; diagnostics only
    gripper_position: float  # measured normalized opening, 0 closed / 1 open
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    images: List[RGBDImage]
    robot_state: RobotState
    step_index: int
    sim_time: float  # elapsed simulation time since reset
    robot_base_pose_world: np.ndarray  # float64 [4,4], T_world_base; translation in metres
    robot_base_link: str  # URDF root link whose pose is reported above
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JointPositionCommand:
    positions: np.ndarray  # [arm absolute positions..., gripper opening in 0..1]

    def __post_init__(self):
        values = np.array(self.positions, dtype=float, copy=True)
        if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError("positions must be a finite 1D arm-plus-gripper vector")
        if not 0 <= values[-1] <= 1:
            raise ValueError("positions[-1] (gripper) must be in [0, 1]")
        object.__setattr__(self, "positions", values)


@dataclass(frozen=True)
class RobotInfo:
    joint_names: Tuple[str, ...]
    joint_position_limits: np.ndarray  # [N,2], radians
    control_dt: float

    @property
    def action_names(self):
        return self.joint_names + ("gripper",)

    @property
    def action_limits(self):
        return np.vstack((self.joint_position_limits, [0.0, 1.0]))

    @property
    def action_dim(self):
        return len(self.joint_names) + 1


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    success: bool
    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated
