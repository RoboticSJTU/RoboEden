"""Plan descent onto a near-horizontal surface and upward retreat, then execute once."""

from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.held_geometry import refine_payload
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.box_perception import box_points

from ._motion import compile_segments, planning_snapshot


def place_on_horizontal_surface(controller, request):
    """Plan for a closed gripper carrying the object and an open gripper leaving it behind."""
    return plan_and_execute_place(controller, request, container=False, nest=False)


def nest_held_bowl(controller, request):
    """Center a held tapered bowl over another bowl and insert its base before release."""
    return plan_and_execute_place(controller, request, container=False, nest=True)


def place_dish_in_open_bin(controller, request):
    return plan_and_execute_place(controller, request, container=False, nest=True, rectangular=True)


def right_bowl_in_open_bin(controller, request):
    return plan_and_execute_place(controller, request, container=False, nest=True, rectangular=True, reorient=True)


def place_held_object_in_open_bin(controller, request):
    return plan_and_execute_place(controller, request, container=False, nest=True, rectangular=True, preserve_tilt=True)


def plan_and_execute_place(controller, request, *, container, nest=False, rectangular=False, reorient=False, preserve_tilt=False):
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
    nesting_geometry = None
    if nest:
        from ..contracts import TargetRequest
        if rectangular:
            from roboeden_action_tools.box_perception import acquire_target
            _, _, target_points, _, views = acquire_target(
                observed, request.destination or "open bin", lambda _: environment, controller.timing,
                hints={hint.camera_id: hint.bbox_xyxy for hint in request.destination_hints},
                camera_ids=controller.settings.target_camera_ids, directory=controller.diagnostic_directory,
                config_path=controller.config_path, dominant_component=True,
            )
            controller.log.record("perception", dict(source_observation_id=observed.observation_id,
                                                      point_count=len(target_points), views=views))
        else:
            _, _, target_points, _, _ = controller.acquire_target(
                TargetRequest(target_prompt=request.destination or "receiving bowl", target_hints=request.destination_hints)
            )
        # Grasp-time points retain the full contour even when fingers cover
        # part of the rim at the ready pose.
        prior = controller.memory.payload(observed.T_root_eef)
        if reorient:
            from roboeden_action_tools.rim_grasp import fit_tapered_rim_axis
            try:
                normal, fit = fit_tapered_rim_axis(prior["object_points"])
            except ValueError as error:
                return dict(status="not_executed", reason=str(error))
            controller.log.record("held_rim_fit", fit)
            prior = dict(prior, support_normal=normal, support_points=prior["object_points"])
        if preserve_tilt:
            prior = dict(prior, object_points=payload["support_points"], support_points=payload["support_points"])
        nesting_geometry = dict(object_points=prior["object_points"], bottom_points=prior["support_points"],
                                support_normal=prior["support_normal"], rectangular=rectangular, reserve_space=request.reserve_space, preserve_tilt=preserve_tilt)
    else:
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
        gripper_vertices=None if nest else controller.generator.collision_vertices(),
        environment=environment,
        payload=payload,
        target_points=target_points,
        retreat_m=controller.settings.retreat_m,
        pose_sampling=sampling,
        center_on_support=getattr(request, "center_on_support", False),
        container=container,
        previous_rims=(controller.memory.previous_rims(snapshot.observation_id, snapshot.T_world_root)
                       if container else ()),
        nesting_geometry=nesting_geometry,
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
    if container and planning.get("occupied_points") == 0:
        controller.memory.remember_empty_rim(snapshot.observation_id, snapshot.T_world_root,
                                             planning["rim_center_root"], planning["rim_radius_m"])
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
