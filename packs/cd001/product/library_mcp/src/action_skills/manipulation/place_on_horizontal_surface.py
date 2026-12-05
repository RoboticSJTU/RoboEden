"""Plan descent onto a near-horizontal surface and upward retreat, then execute once."""

from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.held_geometry import refine_payload
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.box_perception import box_points

from ._motion import compile_segments, planning_snapshot


def place_on_horizontal_surface(controller, request):
    """Plan for a closed gripper carrying the object and an open gripper leaving it behind."""
    return plan_and_execute_placement(controller, request)


def stack_round_object(controller, request):
    """Place a round payload on the centered top face of a round support."""
    return plan_and_execute_placement(controller, request, stack=True)


def plan_and_execute_placement(controller, request, *, shelf=False, stack=False):
    controller.set_phase("place_planning")
    robot = controller.robot
    observed = controller.capture_views()
    controller.set_phase("held_geometry")
    if getattr(request, "held_object_hints", ()):
        payload, refinement, base = _observe_with_box(controller, observed, request.held_object_hints)
        if payload is None:
            return dict(status="not_executed", reason="held_payload_association_unverified", refinement=refinement)
    else:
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
    cameras = controller.settings.target_camera_ids
    # A point visible in another camera can lie behind the hinted support.
    # Start with depth-consistent rows from the actual image(s) containing the hint.
    hinted = [name for name in hints if cameras is None or name in cameras]
    rows, masks = box_points(observed, scene, hints, camera_ids=cameras if stack or shelf else (hinted or cameras))
    target_points = scene[rows]
    if stack:
        from roboeden_action_tools.perception import mask_world_points
        import numpy as np
        world = np.concatenate([
            mask_world_points(observed.images[name], masks[name])[1] for name in hints
        ])
        target_points = (world - observed.T_world_root[:3, 3]) @ observed.T_world_root[:3, :3]
    if len(target_points) < 8:
        return dict(status="not_executed", reason="destination_depth_insufficient", refinement=refinement)
    sampling = controller.settings.pose_sampling.model_dump()
    controller.set_phase("place_planning")
    options = dict(
        config_path=controller.config_path,
        motion=controller.motion_settings,
        gripper_vertices=controller.generator.collision_vertices(),
        environment=environment,
        payload=payload,
        target_points=target_points,
        retreat_m=controller.settings.retreat_m,
        pose_sampling=sampling,
        center_on_support=request.center_on_support,
        shelf=shelf,
        stack=stack,
        timing=controller.timing,
        directory=controller.diagnostic_directory,
        debug=controller.debug,
    )
    if shelf and getattr(request, "clear_sliding_door", False):
        options["clear_sliding_door"] = True
    searches = [options]
    if shelf:
        import numpy as np
        points = payload["object_points"]
        axis = payload["support_normal"]
        heights = points @ axis
        transverse = points - heights[:, None]*axis
        if np.ptp(heights) > 2.3*np.linalg.norm(np.ptp(transverse, axis=0)):
            searches.insert(0, dict(options, tall_shelf_payload=True))

    if not (stack or shelf):
        upright = dict(sampling, max_sites=min(6, sampling["max_sites"]),
                       yaw_samples=min(12, sampling["yaw_samples"]), tilt_angles_deg=(0,))
        searches.insert(0, dict(options, pose_sampling=upright))
        # Side grasps can place the wrist below the rim of an upright payload.
        # Search oblique approaches only after the ordinary placements fail.
        inclined = dict(sampling, yaw_samples=min(12, sampling["yaw_samples"]),
                        tilt_angles_deg=(-25, 25, -40, 40),
                        tilt_axes_deg=(0, 45, 90, 135))
        searches.append(dict(options, pose_sampling=inclined))
    for search in searches:
        solution, planning = plan_placement(robot, snapshot, **search)
        if search.get("tall_shelf_payload"):
            controller.log.record("tall_payload_planning", planning)
        if solution is not None:
            if search.get("tall_shelf_payload"):
                solution["gradual_release"] = True
                planning["tall_shelf_payload"] = True
            break
    if shelf and solution is None and planning.get("ik_targets"):
        controller.log.record("object_attitude_planning", planning)
        for gap in (0.025, 0.042):
            solution, planning = plan_placement(robot, snapshot, **options, entry_aligned_gap=gap)
            planning["entry_aligned"] = True
            if solution is not None:
                solution["gradual_release"] = True
                break
            controller.log.record(f"aligned_gap_{int(gap * 1000)}mm", planning)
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


def _observe_with_box(controller, observed, hints):
    """Use a verified box, or check the current gripper cluster against grasp-time depth."""
    import numpy as np
    from scipy.spatial import cKDTree
    from roboeden_action_tools.boxed_payload import BoxAssociationError, refine_boxed_payload

    prior = controller.memory.payload(observed.T_root_eef)
    base = controller.environment(observed, prior["attachment"])
    options = dict(config_path=controller.config_path, directory=controller.diagnostic_directory)
    try:
        payload, refinement = refine_boxed_payload(controller.robot, observed, base, prior, hints, **options)
    except BoxAssociationError as error:
        payload, refinement = refine_payload(controller.robot, observed, base, prior, **options)
        refinement["boxed_association_rejection"] = str(error)
        cluster = payload["cluster_points"]
        if len(cluster) >= 8 and refinement.get("rebuilt"):
            # In the fallback the prior has not been registered to a new pose.
            # Confirm that a majority of the measured cluster overlaps it before
            # accepting a partial view from between the fingers.
            distances = cKDTree(prior["support_points"]).query(cluster)[0]
            residual = float(np.median(distances))
            refinement["fallback_median_grasp_distance_m"] = residual
            if residual > .025:
                payload = None
        else:
            payload = None
        refinement["fallback_verified"] = payload is not None
    controller.log.record("refinement", refinement)
    return payload, refinement, base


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
    # A gripped protrusion can kick a small payload outward when the jaws
    # spring fully open. Ease open at the locked release pose before withdrawing.
    release = []
    if solution.get("settle_before_release"):
        # Allow a moving, tilted suspended payload to settle before detaching.
        release.append(("settle_at_hook", [], 0.0, 15))
    if solution.get("gradual_release"):
        measured = float(controller.observation.robot_state.gripper_position)
        for step in range(1, 9):
            opening = measured + (1.0 - measured) * step / 9
            release.append(("ease_open", [], opening, 3))
    commands, phases = compile_segments(controller, [
        ("place_transit", solution["transit"], 0.0, 0),
        ("place_descent", solution["descent"], 0.0, 0),
        *release,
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
