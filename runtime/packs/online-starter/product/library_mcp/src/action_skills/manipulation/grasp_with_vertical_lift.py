"""Plan approach, grasp and vertical lift from one observation, then execute once."""

from dataclasses import replace
import tomllib
import numpy as np
from roboeden_action_tools.grasp_planning import plan_grasp
from roboeden_action_tools.diagnostics import save_arrays
from roboeden_action_tools.motion import command_trajectory
from roboeden_action_tools.payload_geometry import estimate_payload_extent


def grasp_with_vertical_lift(controller, request):
    return execute_vertical_lift_grasp(controller, request)


def execute_vertical_lift_grasp(controller, request, *, candidate_provider=None):
    controller.memory.forget_held(controller.robot)
    controller.set_phase("pick_planning")
    snapshot, masks, points, environment, _ = controller.acquire_target(request)
    if len(points) < 8:
        return dict(
            status="not_executed", reason="target_depth_insufficient", point_count=len(points)
        )
    robot = controller.robot
    profile = robot.get_parameters()
    opened = snapshot.configuration.configuration.copy()
    for name in profile.get("planning_gripper_joint_names", profile["gripper_joint_names"]):
        opened[robot.joint_names.index(name)] = profile["gripper"]["open"][name]
    if not robot.motion_planning.validate_observed_motion(
        snapshot.joints, opened, context=environment.context
    ):
        return dict(status="not_executed", reason="no_opening_connection")
    planning_state = replace(
        snapshot, configuration=replace(snapshot.configuration, configuration=opened)
    )
    shared = tomllib.loads(controller.config_path.read_text())
    plan_settings = dict(
        approach_m=shared["grasping"]["approach_m"],
        config_path=str(controller.config_path),
        point_radius_m=shared["motion_planning"]["point_radius_m"],
        track_spacing_m=controller.motion_settings["track_spacing_m"],
        lift_m=controller.settings.lift_m,
    )
    plan_settings.update(controller.settings.model_dump(exclude={
        "camera_ids", "target_cloud_radius_m", "target_cloud_max_isolated_points"
    }))
    if candidate_provider is not None:
        plan_settings["grasp_orientation_weight"] = 0.0
    # Plan every motion segment before execution.
    solution, planning = plan_grasp(
        robot,
        controller.generator,
        snapshot,
        masks,
        settings=plan_settings,
        environment=environment,
        planning_state=planning_state,
        object_points=points,
        timing=controller.timing,
        directory=controller.diagnostic_directory,
        debug=controller.debug,
        candidate_provider=candidate_provider,
    )
    controller.log.record("planning", planning)
    if solution is None:
        return dict(
            status="not_executed",
            reason="no_complete_pick_path",
            planning=dict(
                candidates=planning.get("candidates"), rejected=dict(planning.get("rejected", {}))
            ),
        )
    extent = estimate_payload_extent(
        points, solution["pointcloud"], snapshot.T_world_root[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    )
    contact_eef = robot.motion_planning.eefk(solution["approach"][-1:])[0]
    final_joints = solution["lift"][-1]
    final_eef = robot.motion_planning.eefk(final_joints[None])[0]
    open_hold = (
        0
        if np.isclose(controller.observation.robot_state.gripper_position, 1.0, atol=0.001)
        else 20
    )
    segments = [
        ("open", opened[None], 1.0, open_hold),
        ("transit", solution["transit"], 1.0, 0),
        ("approach", solution["approach"], 1.0, 0),
        ("close", [], 0.0, 30),
        ("lift", solution["lift"], 0.0, 0),
    ]
    # Compile paths and gripper signals into one trajectory.
    commands, phases = command_trajectory(
        robot,
        controller.observation,
        segments,
        speed=controller.motion_settings["joint_speed_rad_s"],
        control_dt=controller.control_dt,
    )
    if controller.diagnostic_directory is not None:
        save_arrays(
            controller.diagnostic_directory / "pick_plan.npz",
            initial_joints=snapshot.joints,
            open_joints=opened,
            transit=solution["transit"],
            approach=solution["approach"],
            lift=solution["lift"],
            object_points=points,
            environment=solution["pointcloud"],
            contact_eef=contact_eef,
            final_eef=final_eef,
            **solution["attachment"],
        )
    controller.memory.bind_held(
        request.target_prompt,
        points,
        solution["attachment"],
        contact_eef,
        extent_points=extent["points"],
        support_normal=extent["normal"],
        estimate="planned_grasp",
    )
    # Submit once; the controller handles final observation and logging.
    result = controller.execute_trajectory(
        commands, phases, gripper_phase="close", final_joints=final_joints, final_eef=final_eef
    )
    return dict(
        result,
        planning=dict(
            selected=planning.get("selected"), source_observation_id=snapshot.observation_id
        ),
    )
