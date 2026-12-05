"""Read motion settings and compile joint paths with gripper signals."""

import math
import numpy as np


def upward_cone_directions(world_from_root_rotation):
    """World vertical first; sample interior and boundary rays all around it."""
    azimuth = np.deg2rad(np.arange(0, 360, 10))
    directions = [[0.0, 0.0, 1.0]]
    for angle in np.deg2rad([10, 15]):
        directions.extend(np.column_stack((np.sin(angle) * np.cos(azimuth),
                                           np.sin(angle) * np.sin(azimuth),
                                           np.full_like(azimuth, np.cos(angle)))))
    return np.asarray(directions) @ world_from_root_rotation


def translation_tracks(start_pose, directions, distance_m, steps):
    """Fixed-orientation, straight-line targets in the robot root frame."""
    targets = np.tile(start_pose, (len(directions), steps, 1, 1))
    distances = np.linspace(0, distance_m, steps + 1)[1:]
    targets[:, :, :3, 3] += directions[:, None, :] * distances[None, :, None]
    return targets


def track_exit_directions(mp, targets, start, context):
    """Use the known joint branch first for every ray; expand seeds only on failure."""
    first = mp.ik_track(targets, start, num_retries=1, context=context)
    if len(first.valid_indices) or np.all(first.failure_reasons == "start_collision"):
        return first, [1]
    # The same trajectory grid, obstacle/attachment context and validation
    # remain in force. This is an offline solver fallback, not a robot retry.
    return mp.ik_track(targets, start, num_retries=12, context=context), [1, 12]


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
