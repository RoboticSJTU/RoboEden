"""Read motion settings and compile joint paths with gripper signals."""

import math


def motion_settings(shared):
    """Read required positive finite motion settings from the shared config."""
    planning = shared["motion_planning"]
    values = dict(
        track_spacing_m=float(planning["tracking"]["cartesian_spacing_m"]),
        joint_speed_rad_s=float(planning["execution"]["joint_speed_rad_s"]),
    )
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    return values


def command_trajectory(robot, observation, segments, *, speed, control_dt):
    """Compile named joint paths/holds into one arm-plus-gripper command matrix.

    A segment is (name, full_joint_path, gripper_signal, hold_steps). Planning
    finger coordinates and execution gripper signals are deliberately separate.
    """
    import numpy as np

    indices = [robot.joint_names.index(name) for name in observation.robot_state.joint_names]
    current = np.asarray(observation.robot_state.joint_positions, float)
    commands, phases = [], []
    for name, path, opening, hold_steps in segments:
        start = len(commands)
        for target in np.asarray(path):
            end = target[indices]
            count = max(1, int(np.ceil(np.max(abs(end - current)) / (speed * control_dt))))
            commands.extend(
                np.column_stack((np.linspace(current, end, count + 1)[1:], np.full(count, opening)))
            )
            current = end
        commands.extend([np.r_[current, opening].copy() for _ in range(hold_steps)])
        phases.append(dict(name=name, start=start, stop=len(commands), gripper=opening))
    return np.asarray(commands), phases
