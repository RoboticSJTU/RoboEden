"""Accepted command facts; deliberately never infer commands from measured fingers."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CommandState:
    arm_target: np.ndarray
    gripper_target: float
    command_id: int

    def __post_init__(self):
        arm=np.array(self.arm_target,dtype=float,copy=True)
        if arm.ndim!=1 or not len(arm) or not np.isfinite(arm).all():raise ValueError('arm_target must be finite nonempty vector')
        if isinstance(self.gripper_target,bool) or not np.isfinite(self.gripper_target) or not 0<=self.gripper_target<=1:raise ValueError('gripper_target must be in [0,1]')
        if type(self.command_id) is not int or self.command_id<0:raise ValueError('command_id must be nonnegative integer')
        arm.setflags(write=False);object.__setattr__(self,'arm_target',arm)

    @classmethod
    def from_feedback(cls, info):
        """Consume completed bridge step feedback, not guessed observations."""
        return cls(info['arm_target'],info['gripper_target'],info['command_id'])

    def command(self, *, gripper=None):
        """Owned [arm targets..., normalized gripper] command, no robot-limit claims."""
        value=self.gripper_target if gripper is None else gripper
        if isinstance(value,bool) or not np.isfinite(value) or not 0<=value<=1:raise ValueError('gripper must be in [0,1]')
        return np.r_[self.arm_target,value]
