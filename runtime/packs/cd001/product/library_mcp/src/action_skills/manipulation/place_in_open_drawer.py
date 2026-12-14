"""Place a held object on a selected side of an open tabletop drawer."""

from functools import partial
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from roboeden_action_tools.box_perception import box_points
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.place_planning import plan_placement
from roboeden_pointcloud import fit_support_plane
from ._motion import planning_snapshot
from .pull_drawer_open import drawer_geometry
from .place_on_horizontal_surface import _observe_payload, _execute_place


def drawer_candidates(environment, object_points, T_root_eef, attachment, up, point_radius,
                      *, drawer, target_points, support_normal, rim_clearance=False, **kwargs):
    fit = fit_support_plane(target_points, gravity_axis=up, distance_tolerance=.003)
    if fit is None or len(fit.inlier_indices) < 10:
        raise ValueError("table_plane_not_found")
    floor_points = target_points[fit.inlier_indices]
    height = np.median(floor_points @ up)
    front, side = drawer["normal"], drawer["lateral"]
    # The observed knob centers the upper front; project it onto the front/floor planes.
    center = drawer["center"].copy()
    center -= front * ((center - drawer["front"]) @ front)
    center += up * (height - center @ up)
    floor_offset = np.median(floor_points, axis=0) - center
    selected_side = float(floor_offset @ side)
    selected_depth = float(floor_offset @ front)
    preferred_side = 1 if selected_side > 0 else -1
    # Small-drawer local dimensions are priors, not world poses; actual geometry
    # and other contents stay in the collision world throughout insertion.
    width, exposed_depth, front_wall = .174, .114, .0105
    # Orient the broad face of a flat or looped item parallel to the support.
    # PCA uses the current held surfaces while propagated support orientation
    # provides another axis for partial views or rounded shapes.
    eef_rotation = T_root_eef[:3, :3]
    points_eef = (object_points - T_root_eef[:3, 3]) @ eef_rotation
    _, _, vh = np.linalg.svd(points_eef - np.mean(points_eef, axis=0), full_matrices=False)
    major, minor = vh[0].copy(), vh[-1].copy()
    support_local = np.asarray(support_normal) @ eef_rotation
    normals = [minor]
    if abs(minor @ support_local) < .98:
        normals.append(support_local)
    balls = attachment["spheres"]
    transform = attachment["T_eef_object"]
    centers_eef = balls[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    obstacles = environment[abs(environment @ up - height) > point_radius + .004]
    obstacle_tree = cKDTree(obstacles)
    heights = (.066, .079, .090) if rim_clearance else (.010, .024, .038, .055)
    depth_offsets = (0., .007, -.007) if rim_clearance else (0.,)
    poses, gaps, samples = [], [], []
    for normal in normals:
        longitudinal = major - (major @ normal) * normal
        if np.linalg.norm(longitudinal) < .01:
            longitudinal = vh[1] - (vh[1] @ normal) * normal
        longitudinal /= np.linalg.norm(longitudinal)
        for face in (1., -1.):
            object_axes = np.stack((longitudinal, np.cross(normal * face, longitudinal), normal * face))
            # Alternate end-for-end and opposing quarter-turn modes are distinct
            # for the manipulator even when the payload footprint is symmetric.
            for degrees in range(0, 360, 15):
                direction = Rotation.from_rotvec(up * np.deg2rad(degrees)).apply(front)
                rotation = np.column_stack((direction, np.cross(up, direction), up)) @ object_axes
                offset = points_eef @ rotation.T
                on_side, in_depth, above = offset @ side, offset @ front, offset @ up
                side_extent, depth_extent = np.ptp(on_side), np.ptp(in_depth)
                if depth_extent > exposed_depth + .003 or side_extent > width * .62:
                    continue
                # Reserve the opposing side. The current RGB-D chooses the side
                # and its floor height; translate by the actual rotated footprint.
                depth_center = -(front_wall + exposed_depth / 2)
                central_patch = abs(selected_side) < width * .18
                if central_patch:
                    depth_center = np.clip(selected_depth, -front_wall - exposed_depth + depth_extent / 2,
                                           -front_wall - depth_extent / 2)
                centers = centers_eef @ rotation.T
                for inset_index, gap_to_side in enumerate((.005, .012, .017)):
                    side_center = preferred_side * (width / 2 - side_extent / 2 - gap_to_side)
                    if central_patch:
                        side_center = selected_side + (0., -.006, .006)[inset_index]
                    for lift_index, height_gap in enumerate(heights):
                        base = center + side * (side_center - (on_side.min() + on_side.max()) / 2)
                        base += front * (depth_center - (in_depth.min() + in_depth.max()) / 2)
                        base += up * (height_gap - above.min())
                        for depth_index, depth_offset in enumerate(depth_offsets):
                            shifted = base + depth_offset * front
                            # Maintain the whole footprint inside the front face.
                            # A small back overlap is legitimate for the curved back
                            # section only where the obstacle queries allow it.
                            if (shifted - center) @ front + in_depth.max() > -front_wall + .002:
                                continue
                            if np.any(obstacle_tree.query(centers + shifted)[0] < balls[:, 3] + point_radius):
                                continue
                            pose = np.eye(4)
                            pose[:3, :3] = rotation
                            pose[:3, 3] = shifted
                            poses.append(pose)
                            gaps.append(.050 if rim_clearance else .075)
                            samples.append(dict(site_index=12*depth_index + 4*inset_index + lift_index,
                                                yaw_deg=degrees, face=face, release_gap_m=height_gap,
                                                side=preferred_side, wall_gap_m=gap_to_side,
                                                depth_extent_m=depth_extent, lateral_extent_m=side_extent))
    if not poses:
        raise ValueError("no_observed_table_site")
    return np.asarray(poses), np.asarray(gaps), dict(
        table_plane=[*up.tolist(), -float(height)], floor_points=len(floor_points),
        selected_floor_offset=[selected_side, selected_depth],
        front_center=center.tolist(), direction_outward=front.tolist(),
        direction_lateral=side.tolist(), preferred_side=preferred_side,
        samples=samples)


def place_in_open_drawer(controller, request):
    controller.set_phase("drawer_placement_perception")
    snapshot = controller.capture_views()
    payload, refinement, environment = _observe_payload(controller, snapshot)
    drawer = drawer_geometry(snapshot, environment, SimpleNamespace(target_hints=request.knob_hints))
    scene = without(environment.pointcloud, payload["cluster_points"])
    hints = {hint.camera_id: hint.bbox_xyxy for hint in request.destination_hints}
    rows, _ = box_points(snapshot, scene, hints)
    controller.log.record("drawer_placement", dict(
        knob=drawer["center"].tolist(), axis=drawer["normal"].tolist(), floor_roi_points=len(rows)))
    state = planning_snapshot(controller.robot, snapshot, "close")
    geometry = PlanningGeometry(controller.robot, state, scene, payload["cluster_points"],
        point_radius=environment.point_radius, updatable_pointcloud=True,
        attachment=payload["attachment"])
    controller.set_phase("drawer_placement_planning")
    for rim_clearance in (False, True):
        solution, planning = plan_placement(controller.robot, state, config_path=controller.config_path,
            motion=controller.motion_settings, environment=geometry, payload=payload, target_points=scene[rows],
            candidate_generator=partial(drawer_candidates, drawer=drawer, rim_clearance=rim_clearance),
            timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
        if solution is not None:
            break
        if not rim_clearance:
            controller.log.record("low_placement_planning", planning)
    controller.log.record("planning", planning)
    if solution is None:
        return dict(status="not_executed", reason=planning.get("reason", "no_connected_drawer_insertion"),
                    refinement=refinement)
    return _execute_place(controller, payload, solution)
