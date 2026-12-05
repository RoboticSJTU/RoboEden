"""Plan and execute one camera-positioning motion."""

from roboeden_action_tools.view_planning import plan_view
from roboeden_action_tools.motion import command_trajectory


def view_localized_target(controller, request):
    controller.set_phase("view_planning")
    snapshot, _, points, environment, _ = controller.acquire_target(request)
    if len(points) < 8:
        return dict(status="not_executed", reason="target_depth_insufficient")
    robot = controller.robot
    held = (controller.memory.state or {}).get("held")
    if held:
        payload = controller.memory.payload(snapshot.T_root_eef)
        from roboeden_action_tools.held_geometry import refine_payload
        from roboeden_action_tools.geometry import PlanningGeometry, without
        base = controller.environment(snapshot, payload["attachment"])
        payload, refinement = refine_payload(
            robot, snapshot, base, payload, config_path=controller.config_path,
            directory=controller.diagnostic_directory,
        )
        controller.log.record("view_payload", refinement)
        environment = PlanningGeometry(
            robot, snapshot, without(base.pointcloud, payload["cluster_points"]), points,
            point_radius=base.point_radius, attachment=payload["attachment"],
        ).derive(payload["attachment"])
    # Plan every motion segment before execution.
    angles = controller.settings.angle_constraints.model_dump(exclude_none=True)
    if getattr(request, "steep_view", False):
        angles = dict(elevation_deg=(68, 86), azimuth_deg=(135, -135), roll_deg=(-70, 70))
    elif getattr(request, "low_front_view", False):
        angles = dict(elevation_deg=(-12, 16), azimuth_deg=(135, -135), roll_deg=(-45, 45))
    solution, planning = plan_view(
        robot,
        snapshot,
        points,
        environment,
        timing=controller.timing,
        depth_margin_m=controller.observation_depth_margin_m,
        distance_range_m=controller.settings.distance_range_m,
        angle_constraints=angles,
        pose_sampling=controller.settings.pose_sampling.model_dump(),
        directory=controller.diagnostic_directory,
    )
    controller.log.record("planning", planning)
    if solution is None:
        return dict(
            status="not_executed",
            reason=planning.get("reason", "no_view_path"),
            planning=planning,
            warnings=planning.get("warnings", []),
        )
    path = solution["path"]
    opening = 0.0 if held else float(controller.observation.robot_state.gripper_position)
    segments = [("view_motion", path, opening, 0)]
    # Compile paths and gripper signals into one trajectory.
    commands, phases = command_trajectory(
        robot,
        controller.observation,
        segments,
        speed=controller.motion_settings["joint_speed_rad_s"],
        control_dt=controller.control_dt,
    )
    # Submit once; the controller handles final observation and logging.
    result = controller.execute_trajectory(
        commands,
        phases,
        final_joints=path[-1],
        final_eef=robot.motion_planning.eefk(path[-1:])[0],
    )
    return dict(result, planning=planning, warnings=planning.get("warnings", []))
