"""Action validation and calibrated normalized-to-native gripper conversion."""
import numpy as np
from .types import JointPositionCommand


def split_command(command, robot_info, *, check_joint_limits=True):
    if not isinstance(command, JointPositionCommand):
        raise TypeError('Expected JointPositionCommand')
    values = np.asarray(command.positions, dtype=float)
    n = len(robot_info.joint_names)
    if values.shape != (n + 1,) or not np.isfinite(values).all():
        raise ValueError('positions must be a finite vector of length {}: arm joints followed by gripper'.format(n + 1))
    if not 0 <= values[-1] <= 1:
        raise ValueError('positions[-1] (gripper) must be in [0, 1]')
    limits = robot_info.joint_position_limits
    if check_joint_limits and (np.any(values[:-1] < limits[:, 0]) or np.any(values[:-1] > limits[:, 1])):
        raise ValueError('Joint target exceeds robot joint limits')
    return values[:-1].copy(), float(values[-1])


class GripperPositionMap:
    """Linear endpoint calibration. Native units can be metres or radians."""
    def __init__(self, closed, opened):
        self.closed = np.array(closed, dtype=float, copy=True)
        self.opened = np.array(opened, dtype=float, copy=True)
        if (self.closed.ndim != 1 or not self.closed.size or self.closed.shape != self.opened.shape
                or not np.isfinite(self.closed).all() or not np.isfinite(self.opened).all()
                or np.any(self.closed == self.opened)):
            raise ValueError('Gripper endpoints must be finite, equal-length vectors with distinct endpoints per joint')
        self.span = self.opened - self.closed

    def to_native(self, position):
        value = float(position)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('gripper position must be in [0, 1]')
        return self.closed + value * self.span

    def from_native(self, positions):
        q = np.asarray(positions, dtype=float)
        if q.shape != self.closed.shape or not np.isfinite(q).all():
            raise ValueError('Invalid native gripper state')
        # Average normalized opening across fingers; contacts may make them asymmetric.
        return float(np.clip(np.mean((q - self.closed) / self.span), 0, 1))
