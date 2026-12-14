"""Preflight online trajectories against named arm limits before submission."""
from functools import wraps

import numpy as np

# Radians. Large/unsafe commands are not repairs, even when another row is nearly legal.
ROUNDING_RAD = 1e-5


def bound_commands(commands, arm_names, joint_names, model_limits):
    a = np.asarray(commands, dtype=np.float64)
    names = list(joint_names)
    limits = np.asarray(model_limits, dtype=np.float64)
    if (not arm_names or len(set(arm_names)) != len(arm_names) or len(set(names)) != len(names)
            or limits.shape != (len(names), 2)):
        raise ValueError("Invalid named arm limit model")
    lim = limits[[names.index(n) for n in arm_names]]
    # Use the intersection with float32 physics limits so the command satisfies both precisions.
    low = np.maximum(lim[:, 0], lim[:, 0].astype(np.float32).astype(np.float64))
    high = np.minimum(lim[:, 1], lim[:, 1].astype(np.float32).astype(np.float64))
    if not np.isfinite(lim).all() or np.any(low >= high):
        raise ValueError("Invalid joint limits")
    if a.ndim != 2 or a.shape[1] != len(arm_names)+1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected finite arm targets and one gripper command per row")
    if np.any((a[:, -1] < 0) | (a[:, -1] > 1)):
        raise ValueError("Invalid gripper opening; not clipped")
    arm = a[:, :-1]
    legal = np.clip(arm, low, high)
    diff = np.abs(legal - arm)
    if not diff.any():
        return a, None
    row, j = np.unravel_index(diff.argmax(), diff.shape)
    peak = float(diff[row, j])
    if peak > ROUNDING_RAD:
        raise ValueError(f"Row {row}, {arm_names[j]} target exceeds joint limit by {peak:.8g} rad; trajectory not submitted")
    out = a.copy()
    out[:, :-1] = legal
    return out, dict(tolerance_rad=ROUNDING_RAD, max_correction_rad=peak, row=int(row),
                     joint=arm_names[j], target=float(arm[row,j]), submitted=float(legal[row,j]),
                     corrected_values=int(np.count_nonzero(diff)))


def install(controller):
    submit = controller.execute_trajectory
    @wraps(submit)
    def checked(commands, phases, **kwargs):
        names = list(controller.observation.robot_state.joint_names)
        bounded, audit = bound_commands(commands, names, controller.robot.joint_names, controller.robot.limits)
        if audit:
            controller.log.record("arm_roundoff_clip", audit)
        return submit(bounded, phases, **kwargs)
    controller.execute_trajectory = checked
    return controller
