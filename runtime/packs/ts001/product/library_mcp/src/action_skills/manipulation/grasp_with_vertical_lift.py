"""Plan approach, grasp and near-vertical lift from one observation, then execute once."""

import tomllib

import numpy as np
from roboeden_action_tools.grasp_planning import plan_grasp
from roboeden_action_tools.diagnostics import save_arrays
from roboeden_action_tools.payload_geometry import estimate_payload_extent

from ._motion import compile_segments, planning_snapshot


def grasp_with_vertical_lift(controller, request):
    """Locate the full object, plan from open fingers, then close and lift in one command."""
    return _grasp_and_lift(controller, request, upright_round_rim=False)


def grasp_upright_round_rim(controller, request):
    """Pinch a visible circular vessel rim and lift, preserving orientation."""
    return _grasp_and_lift(controller, request, upright_round_rim=True)


def _grasp_and_lift(controller, request, *, upright_round_rim):
    controller.memory.forget_held(controller.robot)
    controller.set_phase("pick_planning")
    snapshot, masks, points, environment, _ = controller.acquire_target(request)
    if len(points) < 8:
        return dict(
            status="not_executed", reason="target_depth_insufficient", point_count=len(points)
        )
    robot = controller.robot
    planning_state = planning_snapshot(robot, snapshot, "open")
    opened = planning_state.configuration.configuration
    if not robot.motion_planning.validate_observed_motion(
        snapshot.joints, opened, context=environment.context
    ):
        return dict(status="not_executed", reason="no_opening_connection")

    settings = _grasp_settings(controller, request)
    settings["upright_round_rim"] = upright_round_rim
    contact_masks = _contact_masks_for_plan(controller, request, snapshot, masks, points)
    solution, planning = plan_grasp(
        robot,
        controller.generator,
        snapshot,
        contact_masks,
        settings=settings,
        environment=environment,
        planning_state=planning_state,
        object_points=points,
        timing=controller.timing,
        directory=controller.diagnostic_directory,
        debug=controller.debug,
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
    result = _execute_pick(controller, request.target_prompt, snapshot, solution["target_points"], opened, solution)
    return dict(result, planning=dict(
        selected=planning.get("selected"), source_observation_id=snapshot.observation_id,
    ))


def contact_region_masks(snapshot, masks, hints):
    """Restrict grasp inference while retaining independent full-object geometry."""
    from roboeden_action_tools.perception import mask_in_hint
    selected = {name: mask.copy() for name, mask in masks.items()}
    for hint in hints:
        if hint.camera_id not in snapshot.images:
            raise ValueError("Contact hint camera is absent from the current observation")
        for name, mask in selected.items():
            selected[name] = mask_in_hint(
                snapshot.images[name], mask, snapshot.images[hint.camera_id], hint.bbox_xyxy
            )
    return selected


def _grasp_settings(controller, request):
    shared = tomllib.loads(controller.config_path.read_text())
    settings = dict(
        approach_m=shared["grasping"]["approach_m"],
        config_path=str(controller.config_path),
        point_radius_m=shared["motion_planning"]["point_radius_m"],
        track_spacing_m=controller.motion_settings["track_spacing_m"],
        lift_m=controller.settings.lift_m,
        grasp_raise_m=getattr(request, "grasp_raise_m", 0.0),
    )
    settings.update(controller.settings.model_dump(exclude={
        "camera_ids", "target_cloud_radius_m", "target_cloud_max_isolated_points"
    }))
    return settings


def _contact_masks_for_plan(controller, request, snapshot, masks, points):
    # A contact hint limits finger placement, not the payload used for collision checks.
    contact_masks = contact_region_masks(snapshot, masks, request.contact_hints)
    controller.log.record("contact_region", dict(
        hints=[hint.model_dump() for hint in request.contact_hints],
        object_mask_pixels={name: int(mask.sum()) for name, mask in masks.items()},
        contact_mask_pixels={name: int(mask.sum()) for name, mask in contact_masks.items()},
        full_object_points=len(points), source_observation_id=snapshot.observation_id,
    ))
    return contact_masks


def _execute_pick(controller, target_prompt, snapshot, points, opened, solution):
    robot = controller.robot
    up_in_root = snapshot.T_world_root[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    extent = estimate_payload_extent(points, solution["pointcloud"], up_in_root)
    contact_eef = robot.motion_planning.eefk(solution["approach"][-1:])[0]
    final_joints = solution["lift"][-1]
    final_eef = robot.motion_planning.eefk(final_joints[None])[0]
    already_open = np.isclose(controller.observation.robot_state.gripper_position, 1.0, atol=0.001)
    commands, phases = compile_segments(controller, [
        ("open", opened[None], 1.0, 0 if already_open else 20),
        ("transit", solution["transit"], 1.0, 0),
        ("approach", solution["approach"], 1.0, 0),
        ("close", [], 0.0, 30),
        ("lift", solution["lift"], 0.0, 0),
    ])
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
        target_prompt,
        points,
        solution["attachment"],
        contact_eef,
        extent_points=extent["points"],
        support_normal=extent["normal"],
        estimate="planned_grasp",
    )
    return controller.execute_trajectory(
        commands, phases, gripper_phase="close", final_joints=final_joints, final_eef=final_eef
    )
