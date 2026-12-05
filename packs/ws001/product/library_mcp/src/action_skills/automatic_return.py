"""Protected runtime postlude for manipulation; never a planner-selected tool."""

from pathlib import Path
import tomllib
from typing import Literal
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from roboeden_action_tools.motion import command_trajectory

CONFIG_PATH = Path(__file__).with_name("automatic_return.toml")


class ReturnSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    trigger_policy: Literal["after_each_manipulation", "explicit_boundaries"] = "after_each_manipulation"
    arm_joint_positions: tuple[float, ...]
    planning_time_s: float = Field(default=2.0, gt=0)


def should_return(*, policy, process_boundary, manipulation, completed, outcome_unknown, action_completed=True):
    """Pure trigger policy; trajectory and collision behavior remain in return_to_ready."""
    if policy not in ("after_each_manipulation", "explicit_boundaries"):
        raise ValueError("Unknown automatic-return trigger policy")
    return bool(manipulation and completed and not outcome_unknown
                and (policy == "after_each_manipulation" or (process_boundary and action_completed)))


def return_to_ready(controller):
    """Plan from current RGB-D with locked fingers and the current payload estimate."""
    controller.set_phase("automatic_return_planning")
    settings = ReturnSettings.model_validate(tomllib.loads(CONFIG_PATH.read_text()))
    robot = controller.robot
    snapshot = controller.capture_views()
    start = snapshot.configuration.configuration.copy()
    names = tuple(controller.observation.robot_state.joint_names)
    profile = robot.get_parameters()
    if names != tuple(profile["arm_joint_names"]):
        raise ValueError("Return pose requires the configured controllable arm joint order")
    if len(settings.arm_joint_positions) != len(names):
        raise ValueError("Return pose must specify every arm joint, without finger joints")
    goal = start.copy()
    goal[[robot.joint_names.index(name) for name in names]] = settings.arm_joint_positions
    goal = robot.configuration(goal)
    held = bool((controller.memory.state or {}).get("held"))
    attachment = controller.memory.payload(snapshot.T_root_eef)["attachment"] if held else None
    environment = controller.environment(snapshot, attachment)
    if attachment is not None:
        environment = environment.derive(attachment)
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    plans = controller.timing.call(
        "automatic_return_plan", robot.motion_planning.plan_trajectory,
        start, goal[None], context=environment.context, lock_joints=fingers,
        time_limit=settings.planning_time_s, config_path=controller.config_path,
    )
    controller.log.record("planning", dict(
        target_arm_joints=dict(zip(names, settings.arm_joint_positions)),
        holding_estimate=controller.memory.state.get("holding_estimate"),
        attached_payload=held, statuses=list(plans.statuses),
        source_observation_id=snapshot.observation_id,
    ))
    if not len(plans.trajectories):
        return dict(status="not_executed", reason="no_return_path")
    path = plans.trajectories[0]
    # Keep closing force on an estimated payload; never open it to return.
    opening = 0.0 if held else float(controller.observation.robot_state.gripper_position)
    commands, phases = command_trajectory(
        robot, controller.observation, [("automatic_return", path, opening, 0)],
        speed=controller.motion_settings["joint_speed_rad_s"], control_dt=controller.control_dt,
    )
    return controller.execute_trajectory(
        commands, phases, final_joints=path[-1],
        final_eef=robot.motion_planning.eefk(path[-1:])[0],
    )
