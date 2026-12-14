"""Map public robot observations to published joint order."""

import numpy as np


def observed_configuration(robot, observation, *, reference_joints=None):
    """Map measured joints while retaining a separate planning reference."""
    profile = robot.get_parameters()
    state = observation.robot_state
    names, fingers = tuple(state.joint_names), tuple(profile["gripper_joint_names"])
    if (
        len(set(names)) != len(names)
        or set(names) & set(fingers)
        or np.shape(state.joint_positions) != (len(names),)
        or np.shape(state.gripper_joint_positions) != (len(fingers),)
    ):
        raise ValueError("Invalid observed arm/finger joint mapping")
    values = dict(zip(names, state.joint_positions))
    values.update(zip(fingers, state.gripper_joint_positions))
    return robot.configuration_from_observation(values, reference_joints=reference_joints)
