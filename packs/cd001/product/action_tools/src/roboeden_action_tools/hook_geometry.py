"""Recover an exposed upturned branch and its bearing surface from boxed depth."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .box_perception import box_masks
from .perception import mask_world_points
from .target_cloud import _components


def _fit_branch(points, up, cap_score):
    height = points @ up
    horizontal = points - height[:, None] * up
    centered = horizontal - np.median(horizontal, axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    direction = axes[0] - (axes[0] @ up) * up
    direction /= np.linalg.norm(direction)
    along = points @ direction
    middle = (along > np.min(along) + .28 * np.ptp(along)) & (
        along < np.min(along) + .66 * np.ptp(along))
    if middle.sum() >= 12:
        centerline = horizontal[middle] - np.mean(horizontal[middle], axis=0)
        direction = np.linalg.svd(centerline, full_matrices=False)[2][0]
        direction -= (direction @ up) * up
        direction /= np.linalg.norm(direction)
        along = points @ direction
    left = along <= np.quantile(along, .20)
    right = along >= np.quantile(along, .80)
    # A loose box can clip the post or an adjacent branch at the proximal
    # end. Prefer the higher end among those without a continuing post.
    def end_score(mask):
        top = np.quantile(height[mask], .99)
        cap = points[mask & (height >= top - .0015)]
        return (cap_score(cap), top)

    if end_score(left) > end_score(right):
        direction, along = -direction, -along
    length = np.ptp(along)
    if length < .015:
        return None
    lateral = np.cross(up, direction)
    across = points @ lateral

    # The middle of the proximal shaft is free of both the cropped post and
    # the upturned end. Fit its circular section on the measured visible side.
    fraction = (along - along.min()) / length
    shaft = (fraction > .32) & (fraction < .65)
    if shaft.sum() < 12:
        return None
    section = np.c_[across[shaft], height[shaft]]
    origin = np.median(section, axis=0)
    section -= origin
    radius_guess = max(.001, np.ptp(section, axis=0).max() / 2)
    fit = least_squares(
        lambda x: np.linalg.norm(section - x[:2], axis=1) - x[2],
        [0, 0, radius_guess], loss="soft_l1", f_scale=.0007,
        bounds=([-2*radius_guess, -2*radius_guess, .4*radius_guess],
                [2*radius_guess, 2*radius_guess, 2*radius_guess]),
    )
    side, base_height = fit.x[:2] + origin
    radius = float(fit.x[2])
    if length < 3.5 * radius:
        return None

    distal = fraction > .60
    tip_top = np.quantile(height[distal], .99)
    if tip_top - base_height < 1.7 * radius:
        return None
    cap = distal & (height >= tip_top - .3*radius)
    tip = np.median(points[cap], axis=0)
    # The terminal disk is seen obliquely. Estimate its axis from the whole
    # straight shaft while preserving measured cap height and axial position.
    tip += lateral * (side - tip @ lateral)
    change = distal & (height > base_height + 1.45 * radius)
    bend = np.quantile(along[change], .05)
    seat_distance = max(np.quantile(along, .15), bend - radius)
    seat = direction * seat_distance + lateral * side + up * base_height
    return dict(tip=tip, seat=seat, outward=direction, radius_m=radius)


def observe_hook(snapshot, scene, hints):
    """Estimate the tip, shaft seat, axis and radius in robot-root coordinates.

    Box a single free branch, including its upturn and horizontal shaft to the
    inside of the bend. Keep the stand post outside the box. Scene is the
    body-filtered environment point cloud. All points and distances are metres.
    """
    if not isinstance(hints, dict):
        hints = {hint.camera_id: hint.bbox_xyxy for hint in hints}
    masks = box_masks(snapshot, hints, camera_ids=tuple(hints))
    surface = cKDTree(scene)
    patches = []
    for name in hints:
        _, world = mask_world_points(snapshot.images[name], masks[name])
        root = (world - snapshot.T_world_root[:3, 3]) @ snapshot.T_world_root[:3, :3]
        distance, _ = surface.query(root)
        patches.append(root[distance <= .012])
    points = np.vstack(patches)
    if len(points) < 20:
        raise ValueError("hook_depth_insufficient")
    labels, sizes = _components(points, .005)
    up = snapshot.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
    # Test for continuation above each apparent end against the full scene.
    # A box edge can cut a tall post at a higher elevation than the free tip.
    def cap_score(cap):
        center = np.median(cap, axis=0)
        indices = surface.query_ball_point(center + .010 * up, .016)
        relative = scene[indices] - center
        heights = relative @ up
        horizontal = relative - heights[:, None] * up
        return not np.any((heights > .004) & (np.linalg.norm(horizontal, axis=1) < .009))

    for group in np.argsort(sizes)[::-1]:
        if sizes[group] < 20:
            break
        hook = _fit_branch(points[labels == group], up, cap_score)
        if hook is not None:
            return hook
    raise ValueError("upturned_hook_geometry_unresolved")
