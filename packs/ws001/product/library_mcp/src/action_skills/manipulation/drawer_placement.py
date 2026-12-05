"""Fit a horizontal release footprint between the walls of an open sliding drawer."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.placement import _align_vectors
from ._motion import planning_snapshot
from .place_on_horizontal_surface import _execute_place, _observe_payload
from .slide_geometry import _face_axis, _hint_points


def drawer_opening(snapshot, scene, request):
    up = snapshot.T_world_root[:3, :3].T @ [0., 0., 1.]
    patch = _hint_points(snapshot, scene, request.floor_hints)
    floor_height = np.median(patch @ up)
    if np.quantile(abs(patch @ up - floor_height), .75) > .004:
        raise ValueError("floor_hint_needs_clear_level_patch")
    interior = _hint_points(snapshot, scene, request.interior_hints)
    floor = interior[abs(interior @ up - floor_height) < .0018]
    if len(floor) < 15:
        raise ValueError("insufficient_visible_drawer_floor")
    face = _hint_points(snapshot, scene, request.front_hints)
    side = _face_axis(face, up)
    inward = np.cross(up, side)
    if inward @ (np.median(floor, axis=0) - np.median(face, axis=0)) < 0:
        inward = -inward
    panel = np.median(face @ inward)
    # Exclude the vertical front at floor level and the near side lip. Estimate
    # lateral limits from floor returns, including the part visible under the roof.
    floor = floor[(floor @ inward > panel + .017) & (floor @ inward < panel + .22)]
    if len(floor) < 15:
        raise ValueError("insufficient_floor_behind_front")
    lateral_limits = np.quantile(floor @ side, [.008, .992])
    width = np.ptp(lateral_limits)
    middle = lateral_limits.mean()
    # Find the leading edge of the returning cabinet roof from real cloud rows
    # well inside the side walls. The roof is the upper end of the front opening.
    depth = scene @ inward - panel
    heights = scene @ up - floor_height
    roof = (abs(scene @ side - middle) < width * .28) & (depth > .028) & (depth < .24)
    roof &= (heights > .052) & (heights < .103)
    if roof.sum() < 10:
        raise ValueError("cabinet_roof_edge_unobserved")
    roof_edge = np.quantile(depth[roof], .025)
    lip = heights[roof & (depth < roof_edge + .016)]
    if not len(lip):
        raise ValueError("cabinet_vertical_clearance_unobserved")
    # Floor extends from the inside of the moving front to the roof opening.
    # 14 mm accounts for the local model's front-panel thickness and a voxel.
    depth_limits = np.array([panel + .015, panel + roof_edge - .004])
    if width < .03 or np.ptp(depth_limits) < .028:
        raise ValueError("drawer_not_sufficiently_open")
    basis = np.stack((side, inward, up))
    return basis, lateral_limits, depth_limits, floor_height, np.quantile(lip, .1)


def drawer_candidates(payload, geometry, *, raised=False, scene=None):
    basis, lateral, depth, floor_height, headroom = geometry
    side, inward, up = basis
    points = payload["support_points"]
    eef = payload["T_root_eef"]
    local = (points - eef[:3, 3]) @ eef[:3, :3]
    # Preserve the stored support face. The observed extent corrects the long axis
    # and the offset of an off-center grasp before any orientation is sampled.
    align = _align_vectors(payload["support_normal"], up) @ eef[:3, :3]
    flat = local @ align.T
    projected = flat - (flat @ up)[:, None] * up
    long_axis = np.linalg.svd(projected - projected.mean(axis=0), full_matrices=False)[2][0]
    align_yaw = np.arctan2(up @ np.cross(long_axis, side), long_axis @ side)
    poses, samples = [], []
    if raised:
        # When the opened fingers span both front and roof, release just above
        # their rims. Verify the full vertical fall column onto clear floor.
        # Exact attached-payload and hand checks still govern the robot paths.
        projected_scene = scene @ basis.T
        above_floor = projected_scene[:, 2] > floor_height + .005
        inside = ((projected_scene[:, 0] > lateral[0]) & (projected_scene[:, 0] < lateral[1])
                  & (projected_scene[:, 1] > depth[0]) & (projected_scene[:, 1] < depth[1]))
        corridor = projected_scene[above_floor & inside]

    for yaw in (0, 180, -15, 15, 165, 195, -30, 30, 150, 210, -45, 45, 135, 225,
                -60, 60, 120, 240, -90, 90):
        rotation = Rotation.from_rotvec(up * (align_yaw + np.deg2rad(yaw))).as_matrix() @ align
        coord = local @ rotation.T @ basis.T
        lo, hi = coord.min(axis=0), coord.max(axis=0)
        span = hi - lo
        free = np.array([np.ptp(lateral), np.ptp(depth)]) - span[:2]
        if min(free) < .009 or span[2] > headroom - .003:
            continue
        footprint = coord[:, :2] - (lo + hi)[:2] / 2
        if raised:
            hull = ConvexHull(footprint).equations
        for site_id, shift in enumerate((0., -.20, .20)):
            center = np.array([lateral.mean(), depth.mean() + shift * free[1]])
            for gap in ((.057, .070) if raised else (.026, .045)):
                if raised and len(corridor):
                    nearby = corridor[corridor[:, 2] <= floor_height + gap + span[2] + .002]
                    coordinates = nearby[:, :2] - center
                    if np.any(np.max(coordinates @ hull[:, :2].T + hull[:, 2], axis=1) < .002):
                        continue
                translation = np.r_[center - (lo + hi)[:2] / 2, floor_height + gap - lo[2]] @ basis
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = rotation, translation
                poses.append(pose)
                samples.append(dict(site_index=site_id, yaw_deg=yaw, release_gap_m=gap,
                                    horizontal_spare_m=free.tolist(), occupied_height_m=float(span[2])))
    if not poses:
        raise ValueError("held_footprint_or_height_exceeds_drawer_clearance")
    return np.asarray(poses), np.full(len(poses), .070), dict(samples=samples)


def place_in_open_drawer(controller, request):
    snapshot = controller.capture_views()
    payload, refinement, base = _observe_payload(controller, snapshot, drawer=True)
    scene = without(base.pointcloud, payload["cluster_points"])
    closed = planning_snapshot(controller.robot, snapshot, "close")
    env = PlanningGeometry(controller.robot, closed, scene, payload["cluster_points"],
                           point_radius=base.point_radius, updatable_pointcloud=True,
                           attachment=payload["attachment"])
    controller.set_phase("drawer_opening_fit")
    try:
        geometry = drawer_opening(snapshot, scene, request)
        basis, lateral, depth, floor_height, clearance = geometry
        controller.log.record("drawer_opening", dict(basis=basis.tolist(), lateral=lateral.tolist(),
                              depth=depth.tolist(), floor_height_m=float(floor_height),
                              settled_clearance_m=float(clearance), source=snapshot.observation_id))
        candidates = drawer_candidates(payload, geometry)
    except ValueError as error:
        return dict(status="not_executed", reason=str(error))
    controller.set_phase("drawer_placement_planning")
    solution, diagnostic = plan_placement(
        controller.robot, closed, config_path=controller.config_path, motion=controller.motion_settings,
        environment=env, payload=payload, opening_candidates=candidates, retreat_m=.10,
        timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    if solution is None:
        controller.log.record("low_release_planning", diagnostic)
        try:
            higher = drawer_candidates(payload, geometry, raised=True, scene=scene)
        except ValueError as error:
            return dict(status="not_executed", reason=str(error))
        solution, diagnostic = plan_placement(
            controller.robot, closed, config_path=controller.config_path, motion=controller.motion_settings,
            environment=env, payload=payload, opening_candidates=higher, retreat_m=.10,
            timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning", diagnostic)
    if solution is None:
        return dict(status="not_executed", reason=diagnostic.get("reason", "no_connected_drawer_place"))
    return dict(_execute_place(controller, payload, solution), planning=diagnostic["selected_sample"],
                refinement=refinement)
