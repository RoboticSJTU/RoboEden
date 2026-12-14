"""Close a drawer normal to its front face while retaining the measured contents."""
import numpy as np
from scipy.spatial import cKDTree

from roboeden_action_tools.box_perception import box_points
from roboeden_action_tools.geometry import PlanningGeometry
from roboeden_action_tools.target_cloud import _components
from .drawer_obstruction import DrawerObstruction
from ._motion import compile_segments, planning_snapshot
from .open_drawer_by_handle import handle_frame, grasp_poses, _track


def closure_geometry(cloud, patch, cabinet, center, origin, normal, side, up, diagnostics=None):
    if len(cabinet) < 8:
        raise ValueError("cabinet_edge_depth_insufficient")
    inward = -normal
    depth = (cloud - origin) @ inward
    lateral, height = cloud @ side, cloud @ up
    # A drawer may meet a desk at its lower edge. Determine lateral extent
    # inside the observed vertical-face height band, before following its edges.
    patch_height = patch @ up
    band = ((height >= np.quantile(patch_height, .08) - .004) &
            (height <= np.quantile(patch_height, .92) + .004))
    slab = np.flatnonzero((abs(depth) < .004) & band)
    labels, _ = _components(cloud[slab], .012)
    _, rows = cKDTree(cloud[slab]).query(patch)
    face = slab[labels == np.bincount(labels[rows]).argmax()]
    if len(face) < 20:
        raise ValueError("insufficient_drawer_front_depth")
    lo, hi = np.quantile(lateral[face], [.005, .995])
    within = (lateral > lo - .004) & (lateral < hi + .004)
    profile_rows = within & (abs(depth) < .004)
    face_heights = height[profile_rows]
    bottom, top = np.quantile(face_heights, [.02, .98])
    # The desk extends outward from the drawer below the panel. Its height
    # remains stationary even when the bottom edge touches the support.
    ahead = within & (depth < -.035) & (depth > -.085) & (height < np.median(patch_height))
    if np.count_nonzero(ahead) >= 20:
        support = float(np.quantile(height[ahead], .12))
        bottom = max(bottom, support + .008)
    roof_height = np.quantile(cabinet @ up, .9)
    roof_rows = within & (abs(height - roof_height) < .0038) & (depth > .02) & (depth < .4)
    if np.sum(roof_rows) < 15:
        raise ValueError("cabinet_edge_depth_insufficient")
    edge = np.quantile(depth[roof_rows], .015)
    lid = within & (abs(depth - edge) < .004) & (height > roof_height - .018)
    lip = np.quantile(height[lid], .1) if np.any(lid) else roof_height
    cap = within & (abs(height - top) < .0038) & (depth >= -.004) & (depth < min(.035, edge/2))
    if not np.any(cap):
        raise ValueError("drawer_panel_thickness_unobserved")
    thickness = np.quantile(depth[cap], .90)
    if thickness < .003 or thickness > .035:
        raise ValueError("drawer_panel_thickness_unobserved")
    travel = float(edge - thickness)
    if not .004 < travel < .38:
        raise ValueError("drawer_travel_unverified")
    # Retain stationary desk and roof. Beyond the cabinet edge only surfaces
    # inside the side walls and below the lip can move with the inner tray.
    tray = within & (height >= bottom - .003) & (height <= top + .004) & (depth >= -.004)
    inner = (lateral > lo + .012) & (lateral < hi - .012)
    moving = tray & ((depth < edge - .005) | (
        inner & (depth < edge + .08) & (height < lip - .004)))
    moving |= (np.linalg.norm(cloud - center, axis=1) < .036) & (depth < .003)
    contents = inner & (depth > thickness + .008) & (depth < edge - .01)
    blockers = cloud[contents & (height > lip - .001) & (height < roof_height + .05)]
    if diagnostics is not None:
        diagnostics.update(panel_width_m=float(hi-lo), panel_thickness_m=float(thickness),
                           cabinet_lower_edge_m=float(lip), travel_m=travel,
                           obstruction_count=len(blockers), obstruction_sample_root=blockers[:8].tolist())
    if len(blockers) > 2:
        raise DrawerObstruction("contents_exceed_observed_cabinet_opening", blockers, up, lip)
    return moving, travel, dict(panel_width_m=float(hi-lo), panel_thickness_m=float(thickness),
                               front_to_cabinet_m=float(edge), cabinet_lower_edge_m=float(lip),
                               moving_points=int(moving.sum()), travel_m=travel)


def moving_clear(mp, path, moving_tree, direction, distance, radius):
    """Validate interpolated full-arm spheres relative to the translating drawer."""
    subdivisions = 4
    fractions = np.linspace(0., 1., subdivisions + 1)[:-1]
    joints = np.vstack([((1-fractions[:, None]) * a + fractions[:, None] * b)
                        for a,b in zip(path, path[1:])] + [path[-1:]])
    spheres = mp.fk(joints)
    shift = direction * np.linspace(0, distance, len(joints))[:, None]
    local_centers = spheres[:, :, :3] - shift[:, None, :]
    distances = moving_tree.query(local_centers)[0]
    return bool(np.all(distances > spheres[:, :, 3] + radius))


def close_drawer_by_handle(controller, request):
    if (controller.memory.state or {}).get("held"):
        return dict(status="not_executed", reason="gripper_occupied")
    robot = controller.robot
    mp = robot.motion_planning
    controller.set_phase("target_perception")
    obs = controller.capture_views()
    env = controller.environment(obs)
    cloud = env.pointcloud
    def boxed(hints):
        rows, _ = box_points(obs, cloud, {h.camera_id: h.bbox_xyxy for h in hints})
        return cloud[rows]
    patch = boxed([request.panel_hint])
    cabinet = boxed([request.cabinet_hint])
    up = obs.T_world_root[2, :3]
    sample = {}
    try:
        center, normal, side, origin, _ = handle_frame(patch, boxed(request.target_hints), up)
        moving, distance, geometry = closure_geometry(cloud, patch, cabinet, center, origin, normal, side, up, sample)
    except ValueError as e:
        controller.log.record("drawer_closure_rejection", dict(sample, reason=str(e),
                              observation=obs.observation_id, panel_points=len(patch), cabinet_points=len(cabinet)))
        result = dict(status="not_executed", reason=str(e))
        if isinstance(e, DrawerObstruction):
            result["drawer_obstruction"] = e.location(obs)
        return result
    controller.log.record("drawer_closure_geometry", dict(geometry, center_root=center.tolist(),
                          outward_normal=normal.tolist(), observation=obs.observation_id))
    controller.set_phase("drawer_planning")
    profile = robot.get_parameters()
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    opened = planning_snapshot(robot, obs, "open").configuration.configuration
    if not mp.validate_observed_motion(obs.joints, opened, context=env.context):
        return dict(status="not_executed", reason="no_opening_connection")
    def context(points):
        return PlanningGeometry(robot, obs, points, [], point_radius=env.point_radius).context
    fixed = context(cloud[~moving])
    shifted = cloud.copy()
    shifted[moving] -= distance * normal
    terminal = context(shifted)
    moving_tree = cKDTree(cloud[moving])
    gripper = robot.gripper_root_poses(obs.configuration.configuration[None], T_world_root=obs.T_world_root)[0]
    grip_to_eef = np.linalg.inv(gripper) @ obs.T_world_root @ obs.T_root_eef
    sweep = profile["gripper"]["sweep"]
    tip = sweep["offset_open"][2] + .5 * sweep["extents_open"][2]
    grasps = grasp_poses(center - normal * distance, normal, side, up, tip)
    grip = {name: opened[robot.joint_names.index(name)] for name in fingers}
    # Solve the more distant, closed-drawer contact first. Reverse translation
    # here is geometric planning only. The commanded force is inward.
    direct = mp.ik(grasps @ grip_to_eef, gripper=grip, reference_joints=opened, context=terminal,
                   num_retries=12, num_solutions=None)
    ids = direct.valid_indices[:, 0]
    states = direct.valid_solutions
    checks = dict(end_states=len(states), push=0, dynamic_clear=0, approach=0, retreat=0)
    spacing = controller.motion_settings["track_spacing_m"]
    for index in np.argsort(np.linalg.norm(states - opened, axis=1)):
        end = states[index]
        eef = mp.eefk(end[None])[0]
        reverse = _track(mp, eef, end, normal, distance, min(.012, spacing), fixed)
        if reverse is None:
            continue
        checks["push"] += 1
        push = reverse[::-1]
        if not moving_clear(mp, push, moving_tree, -normal, distance, env.point_radius):
            continue
        checks["dynamic_clear"] += 1
        contact = push[0]
        approach = _track(mp, mp.eefk(contact[None])[0], contact, -grasps[ids[index], :3, 2], .065,
                          spacing, env.context)
        if approach is None:
            continue
        checks["approach"] += 1
        retreat = _track(mp, eef, end, normal, .055, spacing, terminal)
        if retreat is None:
            continue
        checks["retreat"] += 1
        transit = mp.plan_trajectory(opened, approach[-1:], context=env.context, time_limit=1,
                                     lock_joints=fingers)
        if not len(transit.trajectories):
            continue
        controller.log.record("drawer_closure_plan", dict(checks, candidate=int(ids[index])))
        commands, phases = compile_segments(controller, [
            ("open", opened[None], 1., 10), ("transit", transit.trajectories[0], 1., 0),
            ("approach", approach[::-1], 1., 0), ("brace", [], 0., 24),
            ("press", push, 0., 8), ("release", [], 1., 15), ("retreat", retreat, 1., 0),
        ], speed_scale=.65)
        return controller.execute_trajectory(commands, phases, gripper_phase="release",
                   final_joints=retreat[-1], final_eef=mp.eefk(retreat[-1:])[0])
    controller.log.record("drawer_closure_plan", checks)
    return dict(status="not_executed", reason="no_connected_closing_path", planning=checks)
