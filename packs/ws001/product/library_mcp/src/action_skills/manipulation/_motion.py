"""Shared motion conventions for the two manipulation examples."""

from dataclasses import replace

from roboeden_action_tools.motion import command_trajectory


def planning_snapshot(robot, observed, gripper):
    """Set only the planning finger joints; retain the measured pose and observation."""
    joints = observed.configuration.configuration.copy()
    profile = robot.get_parameters()
    for name in profile.get("planning_gripper_joint_names", profile["gripper_joint_names"]):
        joints[robot.joint_names.index(name)] = profile["gripper"][gripper][name]
    return replace(observed, configuration=replace(observed.configuration, configuration=joints))


def compile_segments(controller, segments, *, speed_scale=1.0):
    """Compile (phase, joint path, gripper signal, hold steps) tuples; do not move the robot."""
    return command_trajectory(
        controller.robot, controller.observation, segments,
        speed=controller.motion_settings["joint_speed_rad_s"] * speed_scale, control_dt=controller.control_dt,
    )
