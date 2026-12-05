"""Plan release through a depth-localized shallow opening and withdraw the open hand."""

from functools import partial

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.perception import mask_world_points
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.placement import _align_vectors

from ._motion import planning_snapshot
from .place_on_horizontal_surface import _execute_place, _observe_payload


def _boxed_depth(snapshot, hint):
    frame = snapshot.images[hint.camera_id]
    h, w = frame.depth.shape
    x0, y0, x1, y1 = np.asarray(hint.bbox_xyxy) * [w, h, w, h]
    mask = np.zeros((h, w), bool)
    mask[int(np.ceil(y0)):int(np.ceil(y1)), int(np.ceil(x0)):int(np.ceil(x1))] = True
    _, world = mask_world_points(frame, mask)
    return (world - snapshot.T_world_root[:3, 3]) @ snapshot.T_world_root[:3, :3]


def _opening_geometry(observed, request):
    up = observed.T_world_root[2, :3]
    axes = observed.T_world_root[:2, :3].T
    rim = _boxed_depth(observed, request.rim_hint)
    mouth = _boxed_depth(observed, request.opening_hint)
    if min(len(rim), len(mouth)) < 12:
        raise ValueError("opening_or_rim_depth_insufficient")
    rim_height = np.quantile(rim @ up, .78)
    h = mouth @ up
    lower = h[(h < rim_height - .015) & (h > rim_height - .18)]
    if len(lower) < 12:
        raise ValueError("inner_floor_depth_insufficient")
    bins = np.arange(rim_height - .18, rim_height - .01, .003)
    histogram, _ = np.histogram(lower, bins)
    k = np.argmax(histogram)
    floor_height = np.median(lower[(lower >= bins[k]) & (lower <= bins[k + 1])])
    inside = mouth[(h >= floor_height - .005) & (h <= rim_height + .005)]
    xy = inside @ axes
    if len(xy) < 12 or np.min(np.ptp(xy, axis=0)) < .02:
        raise ValueError("opening_footprint_insufficient")
    hull = ConvexHull(xy)
    return axes, floor_height, rim_height, xy[hull.vertices]


def _container_candidates(environment, object_points, T_root_eef, attachment, up, point_radius,
                          *, support_normal, opening, **options):
    axes, floor, rim, polygon = opening
    hull = ConvexHull(polygon)
    # Sample only the exposed area between the observed container walls and overhang.
    step = .008
    lo, hi = polygon.min(axis=0), polygon.max(axis=0)
    x, y = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    xy = np.vstack(((lo + hi) / 2, np.column_stack((x.ravel(), y.ravel()))))
    eq = hull.equations
    boundary_clearance = -(xy @ eq[:, :2].T + eq[:, 2]).max(axis=1)
    heights = environment @ up
    wall_points = environment[(heights > floor + .012) & (heights < rim + .08)]
    walls = wall_points @ axes
    if len(walls):
        boundary_clearance = np.minimum(boundary_clearance, cKDTree(walls).query(xy)[0])
    local = (object_points - T_root_eef[:3, 3]) @ T_root_eef[:3, :3]
    center = (local.max(axis=0) + local.min(axis=0)) / 2
    correction = _align_vectors(support_normal, up)
    rotations = [Rotation.from_rotvec(up * a).as_matrix() @ correction @ T_root_eef[:3, :3]
                 for a in np.linspace(0., 2*np.pi, 36, endpoint=False)]
    poses, samples, sites = [], [], []
    for row in np.argsort(-boundary_clearance):
        if boundary_clearance[row] < .004:
            break
        site = xy[row]
        if any(np.linalg.norm(site - old) < .012 for old in sites):
            continue
        site_id = len(sites)
        count = len(poses)
        for yaw_id, rot in enumerate(rotations):
            oriented = (local - center) @ rot.T
            footprint = oriented @ axes + site
            if np.max(footprint @ eq[:, :2].T + eq[:, 2]) > -.003:
                continue
            if len(walls):
                footprint_hull = ConvexHull(footprint)
                edges = footprint_hull.equations
                near = np.linalg.norm(walls - site, axis=1) <= np.linalg.norm(footprint - site, axis=1).max() + .005
                inside = (walls[near] @ edges[:, :2].T + edges[:, 2] < .004).all(axis=1)
                nearby = wall_points[near][inside]
                if len(nearby):
                    # Check that the payload's middle clears the lip before it can
                    # rest on a tapered wall. Its lower face need not reach the floor.
                    height = oriented @ up
                    bottom = max(floor, rim - .5 * np.ptp(height) - .004)
                    seated_center = axes @ site + up * (bottom - height.min())
                    facets = ConvexHull(oriented).equations
                    lower = facets[(facets[:, :3] @ up) < 0]
                    if (((nearby - seated_center) @ lower[:, :3].T + lower[:, 3]) < .004).all(axis=1).any():
                        continue
            # The bottom clears the lip; the object falls within the unobstructed column.
            pose = np.eye(4)
            pose[:3, :3] = rot
            pose[:3, 3] = axes @ site - rot @ center
            pose[:3, 3] += up * (rim + .008 - np.min((local @ rot.T + pose[:3, 3]) @ up))
            poses.append(pose)
            samples.append(dict(site_index=site_id, yaw_deg=yaw_id*10., xy=site.tolist()))
        if len(poses) > count:
            sites.append(site)
        if len(sites) >= 12 or len(poses) >= 144:
            break
    if not poses:
        raise ValueError("no_observed_table_site")
    return np.array(poses), np.full(len(poses), .025), dict(
        table_plane=np.r_[up, -floor].tolist(), support_contact_allowed=False,
        floor_height_m=float(floor), rim_height_m=float(rim), samples=samples,
        opening_polygon=polygon.tolist(), max_center_clearance_m=float(boundary_clearance.max()))


def place_in_open_container(controller, request):
    controller.set_phase("container_perception")
    observed = controller.capture_views()
    opening = _opening_geometry(observed, request)
    controller.log.record("opening", dict(floor_height_m=float(opening[1]),
        rim_height_m=float(opening[2]), polygon=opening[3].tolist()))
    payload, refinement, base = _observe_payload(controller, observed)
    scene = without(base.pointcloud, payload["cluster_points"])
    snapshot = planning_snapshot(controller.robot, observed, "close")
    env = PlanningGeometry(controller.robot, snapshot, scene, payload["cluster_points"],
                           point_radius=base.point_radius, updatable_pointcloud=True,
                           attachment=payload["attachment"])
    controller.set_phase("container_release_planning")
    solution, planning = plan_placement(
        controller.robot, snapshot, config_path=controller.config_path, motion=controller.motion_settings,
        environment=env, payload=payload, timing=controller.timing, directory=controller.diagnostic_directory,
        debug=controller.debug, candidate_generator=partial(_container_candidates, opening=opening))
    controller.log.record("planning", planning)
    if solution is None:
        reason = planning.get("reason", "no_container_release_path")
        return dict(status="not_executed", reason="payload_footprint_outside_opening"
                    if reason == "no_observed_table_site" else reason, refinement=refinement)
    return _execute_place(controller, payload, solution)
