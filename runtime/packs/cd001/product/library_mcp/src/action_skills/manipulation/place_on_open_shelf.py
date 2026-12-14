"""Insert a held item through a shelf opening, release it, then back out."""
from functools import partial

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from roboeden_action_tools.box_perception import box_points
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.place_planning import plan_placement
from roboeden_pointcloud import fit_support_plane
from ._motion import planning_snapshot
from .place_on_horizontal_surface import _observe_payload, _execute_place


def shelf_candidates(environment, object_points, T_root_eef, attachment, up, point_radius,
                     *, target_points, camera_center, **kwargs):
    fit = fit_support_plane(target_points, gravity_axis=up, distance_tolerance=.0025)
    if fit is None or len(fit.inlier_indices) < 8:
        raise ValueError("table_plane_not_found")
    patch = target_points[fit.inlier_indices]
    center = np.median(patch, axis=0)
    height = center @ up
    toward_camera = camera_center - center
    toward_camera -= up * (toward_camera @ up)
    if np.linalg.norm(toward_camera) < .01:
        toward_camera = -center + up * height
    toward_camera /= np.linalg.norm(toward_camera)
    lateral = np.cross(up, toward_camera)
    axes = np.column_stack((toward_camera, lateral))
    relative = environment - center
    floor = (abs(relative @ up) < .002) & (np.linalg.norm(relative, axis=1) < .30)
    floor_xy = relative[floor] @ axes
    try:
        hull = ConvexHull(floor_xy)
    except QhullError as exc:
        raise ValueError("support_geometry_degenerate") from exc
    # From a view into the open compartment, a long near-facing floor edge
    # identifies the door plane, independently of the cabinet's world yaw.
    edges = floor_xy[hull.simplices]
    lengths = np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)
    ratings = lengths * np.maximum(0., hull.equations[:, 0]) ** 2
    edge = int(np.argmax(ratings))
    outward = toward_camera if ratings[edge] < .035 else axes @ hull.equations[edge, :2]
    withdraw = outward + .12 * up
    withdraw /= np.linalg.norm(withdraw)
    support = cKDTree(floor_xy)
    # Site choices stay in the selected free patch. Neighboring observations
    # outside the hint can support the portion of the object overhanging it.
    sites = []
    for row in np.argsort(np.linalg.norm(patch - center, axis=1)):
        site = patch[row]
        if all(np.linalg.norm(site - other) >= .019 for other in sites):
            sites.append(site)
        if len(sites) == 5:
            break
    points = (object_points - T_root_eef[:3, 3]) @ T_root_eef[:3, :3]
    balls = attachment["spheres"]
    transform = attachment["T_eef_object"]
    ball_centers = balls[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    obstacles = environment[np.abs(relative @ up) > point_radius + .004]
    obstacle_tree = cKDTree(obstacles)
    poses, samples = [], []
    for yaw in (0, -30, 30, -60, 60):
        inward = Rotation.from_rotvec(up * np.deg2rad(yaw)).apply(-outward)
        side = np.cross(up, inward)
        for pitch in (0, -20, 20, -40):
            approach = Rotation.from_rotvec(side * np.deg2rad(pitch)).apply(inward)
            basis = np.column_stack((side, np.cross(approach, side), approach))
            for roll in range(0, 360, 30):
                rotation = Rotation.from_rotvec(approach * np.deg2rad(roll)).as_matrix() @ basis
                offset = points @ rotation.T
                depths = offset @ up
                planar = offset @ axes
                mid = (planar.min(axis=0) + planar.max(axis=0)) * .5
                for index, site in enumerate(sites):
                    location = (site - center) @ axes
                    footprint = planar - mid + location
                    if np.max(support.query(footprint)[0]) > .012:
                        continue
                    if np.max(footprint @ hull.equations[:, :2].T + hull.equations[:, 2]) > .001:
                        continue
                    for gap in (.010, .023):
                        origin = center + axes @ (location - mid) + up * (gap - depths.min())
                        translated = ball_centers @ rotation.T + origin
                        if np.any(obstacle_tree.query(translated)[0] < balls[:, 3] + point_radius):
                            continue
                        pose = np.eye(4)
                        pose[:3, :3], pose[:3, 3] = rotation, origin
                        poses.append(pose)
                        samples.append(dict(site_index=index, site=site.tolist(), yaw_deg=yaw,
                                            pitch_deg=pitch, roll_deg=roll, release_gap_m=gap,
                                            payload_height_m=float(np.ptp(depths))))
    if not poses:
        raise ValueError("no_observed_table_site")
    return np.asarray(poses), np.full(len(poses), .115), dict(
        table_plane=[*up.tolist(), -float(height)], table_points=len(patch),
        withdraw_direction=withdraw.tolist(), samples=samples)


def place_on_open_shelf(controller, request):
    controller.set_phase("shelf_placement_perception")
    observed = controller.capture_views()
    payload, refinement, base = _observe_payload(controller, observed)
    scene = without(base.pointcloud, payload["cluster_points"])
    hints = {hint.camera_id: hint.bbox_xyxy for hint in request.destination_hints}
    rows, _ = box_points(observed, scene, hints, camera_ids=controller.settings.target_camera_ids)
    if len(rows) < 8:
        return dict(status="not_executed", reason="shelf_floor_depth_insufficient")
    camera = observed.images[next(iter(hints))].T_world_camera[:3, 3]
    camera_root = (camera - observed.T_world_root[:3, 3]) @ observed.T_world_root[:3, :3]
    state = planning_snapshot(controller.robot, observed, "close")
    geometry = PlanningGeometry(controller.robot, state, scene, payload["cluster_points"],
                                point_radius=base.point_radius, updatable_pointcloud=True,
                                attachment=payload["attachment"])
    controller.set_phase("shelf_insertion_planning")
    solution, planning = plan_placement(
        controller.robot, state, config_path=controller.config_path, motion=controller.motion_settings,
        environment=geometry, payload=payload, target_points=scene[rows],
        candidate_generator=partial(shelf_candidates, camera_center=camera_root), retreat_m=.13,
        timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning", planning)
    if solution is None:
        return dict(status="not_executed", reason=planning.get("reason", "no_connected_shelf_path"),
                    refinement=refinement)
    return _execute_place(controller, payload, solution)
