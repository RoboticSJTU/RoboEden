"""Implement this contract to add a simulator; algorithms never need its SDK."""
from abc import ABC, abstractmethod
from typing import Optional
from .types import JointPositionCommand, Observation, RobotInfo, StepResult


class SimulatorBackend(ABC):
    @property
    @abstractmethod
    def robot_info(self) -> RobotInfo:
        """Robot layout and control period; available after reset."""

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Observation:
        """Start an episode and return its initial observation."""

    @abstractmethod
    def get_observation(self) -> Observation:
        """Return an independent snapshot, without advancing simulation."""

    @abstractmethod
    def step(self, command: JointPositionCommand) -> StepResult:
        """Advance one control period toward the absolute joint target."""

    @abstractmethod
    def close(self) -> None:
        """Release resources; repeated calls must be safe."""
