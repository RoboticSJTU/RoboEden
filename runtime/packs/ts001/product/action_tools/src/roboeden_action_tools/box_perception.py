"""Box-guided RGB-D geometry from mandatory agent boxes and calibrated depth.

Boxes identify an instance, not a collision-free region. All extraction operates
on copies/indices; the complete body-filtered obstacle cloud stays unchanged.
"""

import numpy as np
from scipy.spatial import cKDTree
from roboeden_pointcloud import fit_support_plane

from .perception import mask_in_hint, masked_object_points, mask_world_points
from .target_cloud import TargetCloudOptions, refine_target_cloud, _components
from .diagnostics import save_arrays

from ._pointcloud import workers as _workers


def box_masks(snapshot, hints, *, camera_ids=None):
    """Intersect calibrated box frusta across available target-source views."""
    selected = set(snapshot.images if camera_ids is None else camera_ids)
    if not selected or not selected.issubset(snapshot.images):
        raise ValueError("Requested target camera is unavailable")
    if not hints:
        raise ValueError("At least one current-image bounding box is required")
    if not set(hints).issubset(snapshot.images):
        raise ValueError("Hint camera is unavailable")
    for box in hints.values():
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Expected a normalized nonempty xyxy box")
    masks = {}
    for name, frame in snapshot.images.items():
        mask = np.zeros(frame.depth.shape, dtype=bool)
        if name not in selected:
            masks[name] = mask
            continue
        if name in hints:
            # Cull the known source-camera rectangle before dense backprojection.
            # A padded border keeps roundoff and pixel-center conventions under
            # the original calibrated depth/frustum predicate below.
            h, w = mask.shape
            lo = np.maximum(0, np.floor(np.array(hints[name][:2]) * [w, h]).astype(int) - 2)
            hi = np.ceil(np.array(hints[name][2:]) * [w, h]).astype(int) + 2
            mask[lo[1]:hi[1], lo[0]:hi[0]] = True
        else:
            mask[:] = True
        for source, box in hints.items():
            mask = mask_in_hint(frame, mask, snapshot.images[source], box)
        masks[name] = mask
    return masks


def box_points(snapshot, cloud, hints, *, camera_ids=None):
    masks = box_masks(snapshot, hints, camera_ids=camera_ids)
    rows = masked_object_points(cloud, snapshot, masks, return_indices=True)
    return rows, masks


def _support_below_roi(snapshot, cloud, rows, hints, camera_ids):
    """Find a horizontal slab outside the box and below its target surfaces.

    Fitting only outside the original ROI avoids mistaking a box's top face
    for its support. A missing/weak support is not fabricated.
    """
    up = snapshot.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
    expanded = {}
    for name, box in hints.items():
        low, high = np.array(box[:2]), np.array(box[2:])
        padding = np.maximum((high - low) * .5, .025)
        expanded[name] = (*np.maximum(0, low - padding), *np.minimum(1, high + padding))
    surrounding, _ = box_points(snapshot, cloud, expanded, camera_ids=camera_ids)
    surrounding = np.setdiff1d(surrounding, rows)
    heights = cloud[rows] @ up
    nearby = cloud[surrounding]
    nearby = nearby[((nearby @ up) < np.quantile(heights, .75) - .004)
                    & ((nearby @ up) >= heights.min() - .12)]
    fit = fit_support_plane(nearby, gravity_axis=up, distance_tolerance=.003)
    if fit is None or len(fit.inlier_indices) < 30:
        return rows, None
    plane = fit.plane
    retained = rows[(cloud[rows] @ plane[:3] + plane[3]) > .003]
    return retained, plane


def _box_center_distance(points, snapshot, hints):
    scores = []
    for name, box in hints.items():
        frame = snapshot.images[name]
        T = np.linalg.inv(frame.T_world_camera) @ snapshot.T_world_root
        camera = points @ T[:3, :3].T + T[:3, 3]
        uv = camera @ frame.K.T
        uv = uv[:, :2] / uv[:, 2, None] / np.array(frame.depth.shape[::-1])
        center = (np.asarray(box[:2]) + box[2:]) / 2
        extent = np.asarray(box[2:]) - box[:2]
        scores.append(float(np.quantile(np.linalg.norm((uv - center) / extent, axis=1), .25)))
    return float(np.mean(scores))


def geometry_masks(snapshot, cloud, rows, eligible):
    """Classify original depth pixels by their nearest observed fused cloud row.

    No filled rectangles or synthetic depth are supplied to grasp generation.
    Background pixels remain background even near the target boundary.
    """
    selected = np.zeros(len(cloud), bool)
    selected[rows] = True
    tree = cKDTree(cloud)
    result = {}
    inverse = np.linalg.inv(snapshot.T_world_root)
    for name, frame in snapshot.images.items():
        pixels, world = mask_world_points(frame, eligible[name])
        root = world @ inverse[:3, :3].T + inverse[:3, 3]
        distance, nearest = tree.query(root, workers=_workers(len(root)) if _workers else 1)
        keep = (distance <= .012) & selected[nearest]
        mask = np.zeros(frame.depth.shape, bool)
        mask[pixels[0][keep], pixels[1][keep]] = True
        result[name] = mask
    return result


def acquire_target(snapshot, prompt, prepare_environment, timing, *, hints,
                   camera_ids=None, directory=None, config_path=None,
                   target_radius_m=None, max_isolated_points=None, support_hint=None, dominant_component=False):
    """Localize one boxed object; ambiguous geometry asks for a tighter view."""
    options = TargetCloudOptions.from_config(config_path, radius_m=target_radius_m,
                                             max_isolated_points=max_isolated_points)
    environment = timing.call("perception_environment", prepare_environment, snapshot)
    cloud = environment.pointcloud
    rows, eligible_masks = timing.call("perception_roi", box_points, snapshot, cloud, hints, camera_ids=camera_ids)
    raw = rows.copy()
    diagnostics = dict(method="box_depth_geometry", input_points=len(rows), target=prompt)
    if len(rows) >= 8:
        if support_hint is None:
            rows, plane = timing.call("perception_support", _support_below_roi, snapshot, cloud, rows, hints, camera_ids)
        else:
            support_camera, bounds = support_hint
            support_rows, _ = box_points(snapshot, cloud, {support_camera: bounds}, camera_ids=(support_camera,))
            up = snapshot.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
            fit = fit_support_plane(cloud[support_rows], gravity_axis=up, distance_tolerance=.002)
            if fit is None or len(fit.inlier_indices) < 24 or len(fit.inlier_indices) < len(support_rows) * .55:
                raise ValueError("hinted_support_plane_unverified")
            plane = fit.plane
            rows = rows[(cloud[rows] @ plane[:3] + plane[3]) > .005]
            diagnostics["explicit_support_points"] = len(fit.inlier_indices)
        diagnostics.update(support_plane=None if plane is None else plane.tolist(),
                           support_removed_points=len(raw) - len(rows))
    added = removed = np.empty(0, int)
    if len(rows) >= 8:
        labels, sizes = _components(cloud[rows], .02)
        candidates = [i for i, count in enumerate(sizes) if count >= 8]
        ranked = sorted(candidates, key=lambda i: _box_center_distance(cloud[rows[labels == i]], snapshot, hints))
        if dominant_component and ranked:
            # A filled bin encloses other connected components near the box
            # center. Its wall must have substantially more connected depth
            # than any other component to resolve it by area.
            ranked.sort(key=lambda i: sizes[i], reverse=True)
            if len(ranked) > 1 and sizes[ranked[0]] < 2 * sizes[ranked[1]]:
                raise ValueError("target_geometry_ambiguous")
            ranked = ranked[:1]
        if ranked:
            winner = ranked[0]
            best = _box_center_distance(cloud[rows[labels == winner]], snapshot, hints)
            for other in ranked[1:]:
                score = _box_center_distance(cloud[rows[labels == other]], snapshot, hints)
                if sizes[other] >= .3 * sizes[winner] and score <= best + .15:
                    raise ValueError("target_geometry_ambiguous")
            selected = rows[labels == winner]
            corrected = timing.call("target_cloud_postprocess", refine_target_cloud,
                                    cloud, selected, options=options, eligible_indices=rows)
            added, removed = corrected.added_indices, corrected.removed_indices
            rows = corrected.keep_indices
            diagnostics["target_cloud_postprocess"] = corrected.diagnostics
        else:
            rows = np.empty(0, int)
        diagnostics["clusters"] = len(sizes)
    masks = geometry_masks(snapshot, cloud, rows, eligible_masks) if len(cloud) else eligible_masks
    points = cloud[rows]
    diagnostics["output_points"] = len(points)
    if directory is not None:
        arrays = dict(points=points, raw_target_points=cloud[raw], environment=cloud,
                      added_target_points=cloud[added], removed_target_points=cloud[removed],
                      joints=snapshot.joints, T_world_root=snapshot.T_world_root)
        for i, (name, frame) in enumerate(snapshot.images.items()):
            arrays.update({f"{i}_{key}": getattr(frame, key)
                           for key in ("rgb", "depth", "K", "T_world_camera")})
            arrays[f"{i}_mask"], arrays[f"{i}_camera"] = masks[name], np.array(name)
        timing.call("perception_evidence", save_arrays, directory / "perception.npz", **arrays)
    return snapshot, masks, points, environment, diagnostics
