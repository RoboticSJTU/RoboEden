"""Plan descent onto a near-horizontal surface and upward retreat, then execute once."""

from dataclasses import replace
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.held_geometry import refine_payload
from roboeden_action_tools.motion import command_trajectory
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.box_perception import box_points


def place_on_horizontal_surface(controller, request):
    controller.set_phase("place_planning")
    robot = controller.robot
    observed = controller.capture_views()
    controller.set_phase("held_geometry")
    payload = controller.memory.payload(observed.T_root_eef)
    base = controller.environment(observed, payload["attachment"])
    payload, refinement = refine_payload(
        robot,
        observed,
        base,
        payload,
        config_path=controller.config_path,
        directory=controller.diagnostic_directory,
    )
    controller.log.record("refinement", refinement)
    # Use the current arm state; only planning fingers are set to closed.
    start = observed.configuration.configuration.copy()
    profile = robot.get_parameters()
    for name in profile.get("planning_gripper_joint_names", profile["gripper_joint_names"]):
        start[robot.joint_names.index(name)] = profile["gripper"]["close"][name]
    snapshot = replace(
        observed,
        configuration=replace(observed.configuration, configuration=start),
    )
    scene = without(base.pointcloud, payload["cluster_points"])
    environment = PlanningGeometry(
        robot,
        snapshot,
        scene,
        payload["cluster_points"],
        point_radius=base.point_radius,
        attachment=payload["attachment"],
    )
    controller.set_phase("destination_perception")
    rows, _ = box_points(observed, scene,
                         {h.camera_id: h.bbox_xyxy for h in request.destination_hints},
                         camera_ids=controller.settings.target_camera_ids)
    target_points = scene[rows]
    if len(target_points) < 8:
        return dict(status="not_executed", reason="destination_depth_insufficient", refinement=refinement)
    controller.set_phase("place_planning")
    # Plan every motion segment before execution.
    solution, planning = plan_placement(
        robot,
        snapshot,
        config_path=controller.config_path,
        motion=controller.motion_settings,
        gripper_vertices=controller.generator.collision_vertices(),
        environment=environment,
        payload=payload,
        target_points=target_points,
        max_release_raise_m=controller.settings.max_release_raise_m,
        retreat_m=controller.settings.retreat_m,
        pose_sampling=controller.settings.pose_sampling.model_dump(),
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
    segments = [
        ("place_transit", solution["transit"], 0.0, 0),
        ("place_descent", solution["descent"], 0.0, 0),
        ("release", [], 1.0, 20),
        ("retreat", solution["retract"], 1.0, 0),
    ]
    # Compile paths and gripper signals into one trajectory.
    commands, phases = command_trajectory(
        robot,
        controller.observation,
        segments,
        speed=controller.motion_settings["joint_speed_rad_s"],
        control_dt=controller.control_dt,
    )
    controller.memory.bind_held(
        payload["target_prompt"],
        payload["object_points"],
        payload["attachment"],
        payload["T_root_eef"],
        extent_points=payload["support_points"],
        support_normal=payload["support_normal"],
        estimate=payload["evidence"]["holding"],
    )
    # Submit once; the controller handles final observation and logging.
    result = controller.execute_trajectory(
        commands,
        phases,
        gripper_phase="release",
        final_joints=solution["retract"][-1],
        final_eef=solution["final_eef"],
    )
    return dict(
        result,
        destination=request.destination,
        refinement=refinement,
        planning=dict(selected=planning.get("selected_sample")),
    )
