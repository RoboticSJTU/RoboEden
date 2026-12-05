"""Plan descent onto a near-horizontal surface and upward retreat, then execute once."""

from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.held_geometry import refine_payload
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.box_perception import box_points

from ._motion import compile_segments, planning_snapshot


def place_on_horizontal_surface(controller, request):
    """Plan for a closed gripper carrying the object and an open gripper leaving it behind."""
    return _place(controller, request, annular=False)


def stack_on_annular_support(controller, request):
    """Align a held ring above an observed annular face and release flat."""
    return _place(controller, request, annular=True)


def _place(controller, request, *, annular, drawer=False):
    controller.set_phase("place_planning")
    robot = controller.robot
    observed = controller.capture_views()
    controller.set_phase("held_geometry")
    payload, refinement, base = _observe_payload(controller, observed, drawer=drawer)
    if annular:
        from roboeden_action_tools.rim_center import held_rim_center
        center = held_rim_center(observed, payload)
        if center is not None:
            payload["rim_center"] = center
            refinement["rim_center_root"] = center.tolist()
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
    preferred = None
    if drawer:
        from .place_in_open_drawer import drawer_floor, drawer_region
        try:
            target_points, preferred = drawer_floor(observed, scene, target_points, request.preferred_center_hint)
        except ValueError as error:
            return dict(status="not_executed", reason=str(error))
        region, walls = drawer_region(scene, target_points, observed.T_world_root[2, :3])
        controller.log.record("drawer_floor", dict(interior_corners_root=region.tolist(), walls=walls, points=len(target_points),
                              bounds_root=[target_points.min(axis=0).tolist(), target_points.max(axis=0).tolist()],
                              preferred_root=preferred.tolist() if preferred is not None else None))
        sampling.update(max_sites=320, grid_spacing_m=.009, minimum_site_gap_m=.008,
                        tilt_angles_deg=(0,), drawer_region=region, drawer_release_gap_m=.054,
                        drawer_wall_height_m=max((wall["height_m"] for wall in walls), default=0.))
    controller.set_phase("place_planning")
    def search(sampling):
        return plan_placement(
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
            center_on_support=annular or request.center_on_support,
            annular=annular,
            preferred_site=preferred,
            timing=controller.timing,
            directory=controller.diagnostic_directory,
            debug=controller.debug,
        )

    solution, planning = search(sampling)
    if drawer and solution is None and "ik_targets" in planning:
        controller.log.record("initial_drawer_planning", planning)
        # A geometrically valid endpoint may be unreachable. Search tighter
        # sites over measured load-bearing contents and clear the observed lip.
        # The complete fall column is checked at the new release elevation.
        raised_gap = max(sampling["drawer_release_gap_m"], sampling["drawer_wall_height_m"] + .008)
        recovery = dict(sampling, grid_spacing_m=.005, minimum_site_gap_m=.004,
                        max_sites=1600, allow_contents_support=True,
                        drawer_release_gap_m=min(.082, raised_gap))
        solution, planning = search(recovery)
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
    result = _execute_place(controller, payload, solution, settle=annular)
    return dict(
        result,
        destination=request.destination,
        refinement=refinement,
        planning=dict(selected=planning.get("selected_sample")),
    )


def _observe_payload(controller, observed, *, drawer=False):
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
    if drawer and refinement.get("geometry_source") == "local_depth_cluster":
        from roboeden_action_tools.held_cylinder import refine_drawer_cylinder
        payload, fitted = refine_drawer_cylinder(controller.robot, observed, payload, controller.config_path)
        if fitted is not None:
            controller.log.record("held_cylinder", fitted)
    return payload, refinement, base


def _execute_place(controller, payload, solution, *, settle=False):
    commands, phases = compile_segments(controller, [
        ("place_transit", solution["transit"], 0.0, 8 if settle else 0),
        ("place_descent", solution["descent"], 0.0, 8 if settle else 0),
        ("release", [], 1.0, 20),
        ("retreat", solution["retract"], 1.0, 0),
    ], speed_scale=.35 if settle else 1.0)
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
