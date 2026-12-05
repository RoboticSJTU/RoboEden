"""Plan descent onto a near-horizontal surface and upward retreat, then execute once."""

from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.held_geometry import refine_payload
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.box_perception import box_points

from ._motion import compile_segments, planning_snapshot


def place_on_horizontal_surface(controller, request):
    """Plan for a closed gripper carrying the object and an open gripper leaving it behind."""
    controller.set_phase("place_planning")
    robot = controller.robot
    observed = controller.capture_views()
    controller.set_phase("held_geometry")
    payload, refinement, base = _observe_payload(controller, observed)
    snapshot = planning_snapshot(robot, observed, "close")
    # The held object is an attachment, not a second obstacle at its observed position.
    scene = without(base.pointcloud, payload["cluster_points"])
    environment = PlanningGeometry(
        robot,
        snapshot,
        scene,
        payload["cluster_points"],
        point_radius=base.point_radius,
        updatable_pointcloud=True,
        attachment=payload["attachment"],
    )

    controller.set_phase("destination_perception")
    hints = {hint.camera_id: hint.bbox_xyxy for hint in request.destination_hints}
    rows, _ = box_points(observed, scene, hints, camera_ids=controller.settings.target_camera_ids)
    target_points = scene[rows]
    if len(target_points) < 8:
        return dict(status="not_executed", reason="destination_depth_insufficient", refinement=refinement)
    sampling = controller.settings.pose_sampling.model_dump()
    controller.set_phase("place_planning")
    solution, planning = plan_placement(
        robot,
        snapshot,
        config_path=controller.config_path,
        motion=controller.motion_settings,
        gripper_vertices=controller.generator.collision_vertices(),
        environment=environment,
        payload=payload,
        target_points=target_points,
        retreat_m=controller.settings.retreat_m,
        pose_sampling=sampling,
        center_on_support=request.center_on_support,
        timing=controller.timing,
        directory=controller.diagnostic_directory,
        debug=controller.debug,
    )
    controller.log.record("planning", planning)
    if solution is None:
        return dict(
            status="not_executed",
            reason=planning.get("reason", "no_complete_place_path"),
            refinement=refinement,
            planning={
                k: v
                for k, v in planning.items()
                if k.endswith("failure")
                or k in ("reason", "ik_targets", "ik_feasible_targets", "planned_paths")
            },
        )
    result = _execute_place(controller, payload, solution)
    return dict(
        result,
        destination=request.destination,
        refinement=refinement,
        planning=dict(selected=planning.get("selected_sample")),
    )


def _observe_payload(controller, observed):
    """Refine the held estimate using live depth, without inventing unseen geometry."""
    payload = controller.memory.payload(observed.T_root_eef)
    base = controller.environment(observed, payload["attachment"])
    payload, refinement = refine_payload(
        controller.robot,
        observed,
        base,
        payload,
        config_path=controller.config_path,
        directory=controller.diagnostic_directory,
    )
    controller.log.record("refinement", refinement)
    return payload, refinement, base


def _execute_place(controller, payload, solution):
    commands, phases = compile_segments(controller, [
        ("place_transit", solution["transit"], 0.0, 0),
        ("place_descent", solution["descent"], 0.0, 0),
        ("release", [], 1.0, 20),
        ("retreat", solution["retract"], 1.0, 0),
    ])
    controller.memory.bind_held(
        payload["target_prompt"],
        payload["object_points"],
        payload["attachment"],
        payload["T_root_eef"],
        extent_points=payload["support_points"],
        support_normal=payload["support_normal"],
        estimate=payload["evidence"]["holding"],
    )
    return controller.execute_trajectory(
        commands,
        phases,
        gripper_phase="release",
        final_joints=solution.get("final_joints", solution["retract"][-1]),
        final_eef=solution["final_eef"],
    )
