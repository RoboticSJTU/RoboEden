"""Recover a load-bearing crown and the visible horizontal segment of a crossbar."""
import numpy as np

from .slide_geometry import _hint_points


def _arc_geometry(points):
    if len(points) < 18:
        raise ValueError("Insufficient open-band geometry")
    origin = np.mean(points, axis=0)
    _, _, axes = np.linalg.svd(points - origin, full_matrices=False)
    xy = (points - origin) @ axes[:2].T
    # Fit the band arc. The broad, irregular ear cups occupy only its two ends.
    rng = np.random.default_rng(13)
    triples = xy[rng.integers(len(xy), size=(128, 3))]
    systems = 2 * (triples[:, 1:] - triples[:, :1])
    rhs = np.sum(triples[:, 1:] ** 2 - triples[:, :1] ** 2, axis=2)
    ok = np.abs(np.linalg.det(systems)) > 1e-5
    if not np.any(ok):
        raise ValueError("Headband outline has insufficient curvature")
    centers = np.linalg.solve(systems[ok], rhs[ok, :, None])[:, :, 0]
    radii = np.linalg.norm(triples[ok, 0] - centers, axis=1)
    span = np.linalg.norm(np.ptp(xy, axis=0))
    valid = (radii > .16 * span) & (radii < .65 * span)
    if not np.any(valid):
        raise ValueError("No arc within the observed outline")
    centers, radii = centers[valid], radii[valid]
    radial = np.linalg.norm(xy[:, None] - centers, axis=2)
    residual = abs(radial - radii)
    # Distinct covered angles favor the continuous arc over dense cup clusters.
    theta = np.arctan2(xy[:, None, 1] - centers[:, 1], xy[:, None, 0] - centers[:, 0])
    bins = ((theta + np.pi) * (36 / (2 * np.pi))).astype(int) % 36
    score = [len(np.unique(bins[residual[:, i] < .005, i])) +
             .1 * np.mean(residual[:, i] < .005) for i in range(len(centers))]
    best = int(np.argmax(score))
    center = centers[best]
    angles = np.sort(theta[:, best])
    gaps = np.diff(angles, append=angles[0] + 2 * np.pi)
    i = int(np.argmax(gaps))
    if gaps[i] < .25:
        raise ValueError("No unambiguous opening in band")
    crown_angle = angles[i] + gaps[i] / 2 + np.pi
    direction = np.array([np.cos(crown_angle), np.sin(crown_angle)])
    along = (xy - center) @ direction
    across = (xy - center) @ np.array([-direction[1], direction[0]])
    crown = (along > radii[best] * .65) & (abs(across) < .25 * radii[best])
    if crown.sum() < 3:
        raise ValueError("No measured surface on the crown")
    normal = axes[2]
    # Interpolate the inner surface at the center of the observed crown section.
    depth = np.quantile(np.linalg.norm(xy[crown] - center, axis=1), .15)
    mid_plane = np.median((points[crown] - origin) @ normal)
    arch_up = direction @ axes[:2]
    apex = origin + center @ axes[:2] + depth * arch_up + mid_plane * normal
    ends = across[along < 0]
    left, right = ends[ends < 0], ends[ends > 0]
    if not len(left) or not len(right):
        raise ValueError("Could not distinguish the two sides of the opening")
    opening = float(np.quantile(right, .05) - np.quantile(left, .95))
    return apex, arch_up, normal, opening


def _bar_geometry(points, up):
    """Choose the dominant horizontal segment, rejecting foreground hand and raised tips."""
    rng = np.random.default_rng(23)
    pairs = points[rng.integers(len(points), size=(120, 2))]
    directions = pairs[:, 1] - pairs[:, 0]
    lengths = np.linalg.norm(directions, axis=1)
    ok = (lengths > .035) & (abs(directions @ up) < .25 * lengths)
    if not ok.any():
        raise ValueError("A longer horizontal crossbar segment must be visible")
    axes = directions[ok] - (directions[ok] @ up)[:, None] * up
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    sides = np.cross(up, axes)
    delta = points[:, None] - pairs[ok, 0]
    horiz = np.einsum("nki,ki->nk", delta, sides)
    vert = delta @ up
    distances = np.hypot(horiz, vert)
    support = distances < .013
    best = int(np.argmax(support.sum(axis=0)))
    bar = points[support[:, best]]
    if len(bar) < 10:
        raise ValueError("Crossbar surface depth is sparse")
    flat = bar - (bar @ up)[:, None] * up
    _, _, vh = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    axis = vh[0]
    lateral = np.cross(up, axis)
    low, high = np.quantile(bar @ axis, [.015, .985])
    if high - low < .035:
        raise ValueError("Visible horizontal bar is too short to localize")
    side = np.median(bar @ lateral)
    heights = bar @ up
    top = np.quantile(heights, .91)
    radius = max(np.ptp(np.quantile(heights,[.05,.95])),
                 np.ptp(np.quantile(bar @ lateral,[.05,.95]))) / 2
    center = (low + high)/2 * axis + side*lateral + top*up
    return bar, axis, center, (high - low)/2, radius


def _visible_band_alignment(snapshot, points, hints):
    """Use matched depth along camera rays to refine a propagated band translation."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    if not hints:
        return points, 0, np.zeros(3)
    # Register visible depth to the grasp-propagated shape. A bounded rigid
    # correction admits small rotations around the pinch as well as translation.
    measured = _hint_points(snapshot, points, hints)
    pivot = snapshot.T_root_eef[:3, 3]
    measured = measured[cKDTree(points).query(measured)[0] < .028]
    if len(measured) < 25:
        return points, 0, np.zeros(3)
    current = points.copy()
    rotation = np.eye(3)
    offset = np.zeros(3)
    before = np.median(cKDTree(current).query(measured)[0])
    for _ in range(22):
        distance, index = cKDTree(current).query(measured)
        keep = distance <= max(.004, np.quantile(distance, .80))
        source, target = current[index[keep]], measured[keep]
        if np.linalg.norm(np.ptp(source, axis=0)) < .40 * np.linalg.norm(np.ptp(points, axis=0)):
            return points, 0, np.zeros(3)
        u, _, v = np.linalg.svd((source-source.mean(0)).T @ (target-target.mean(0)))
        step = v.T @ u.T
        if np.linalg.det(step) < 0:
            v[-1] *= -1
            step = v.T @ u.T
        translation = target.mean(0) - step @ source.mean(0)
        current = current @ step.T + translation
        rotation = step @ rotation
        offset = step @ (pivot + offset) + translation - pivot
    after = np.median(cKDTree(current).query(measured)[0])
    if (after <= before and np.linalg.norm(offset) < .018 and
            Rotation.from_matrix(rotation).magnitude() < np.radians(25)):
        return current, len(measured), offset
    return points, 0, np.zeros(3)


def _crossbar_guard(scene, center, axis, up, half, radius):
    """Infer a conservative missing bar half from its vertical post and opposite arm."""
    axial = (scene - center) @ axis
    sideways = (scene - center) @ np.cross(up, axis)
    z = (scene - center) @ up
    local = (abs(axial) < max(.12, 2*half)) & (abs(sideways) < .028)
    stalk = local & (z > -.14) & (z < -.025)
    candidates = []
    for pos in np.arange(-max(.12, 2*half), max(.12, 2*half), .007):
        mask = stalk & (abs(axial-pos)<.011)
        if mask.sum() >= 8 and np.ptp(z[mask]) > .075:
            candidates.append((int(mask.sum()), float(np.median(axial[mask]))))
    if not candidates:
        return np.empty((0,3)), None
    pole = max(candidates)[1]
    bar = (abs(sideways) < max(.015, 1.4*radius)) & (abs(axial-pole)<.19) & (z >= -2.4*radius) & (z < .035)
    if bar.sum() < 12:
        return np.empty((0,3)), None
    arm = scene[bar]
    delta = (arm-center) @ axis - pole
    mirror = arm - 2 * delta[:,None] * axis
    reach = float(np.quantile(abs(delta), .98))
    if reach < .04:
        return np.empty((0,3)), None
    return mirror, (center + pole*axis, reach)


def hang_geometry(snapshot, scene_points, held_points, destination_hints, held_hints=()):
    """Measure grasp-propagated headset geometry and unobscured support segment in root frame."""
    points = np.asarray(held_points["object_points"] if isinstance(held_points,dict) else held_points)
    points, matched, correction = _visible_band_alignment(snapshot, points, held_hints)
    up = snapshot.T_world_root[:3,:3].T @ [0.,0.,1.]
    observed = _hint_points(snapshot, scene_points, destination_hints)
    bar, axis, center, half, radius = _bar_geometry(observed, up)
    apex, arch_up, normal, opening = _arc_geometry(points)
    if opening <= 2*radius:
        raise ValueError("Estimated band opening is narrower than crossbar")
    # Candidate contacts span the observed segment, with clearance from raised ends.
    sites = center + half * np.array([.0, -.45, .45, -.65, .65])[:,None] * axis
    guard, support = _crossbar_guard(scene_points, center, axis, up, half, radius)
    if support is not None:
        pole, reach = support
        # Sites straddle the upright, with the arch away from the post and curved ends.
        sites = pole + np.array([-.38,.38,-.55,.55,-.24,.24,-.68,.68])[:,None] * reach * axis
    eef = snapshot.T_root_eef
    return dict(up=up, guard=guard, post_estimate=None if support is None else support[0], visible_depth_matches=matched, visible_correction=correction, bar_points=bar, bar_axis=axis, bar_center=center, bar_half_length=half,
                bar_span=2*half, bar_radius=radius, sites=sites, arch_apex=apex,
                arch_normal=normal, arch_up=arch_up, actual_points=points, opening_span=opening,
                band_seat_eef=(apex-eef[:3,3]) @ eef[:3,:3], band_up_eef=arch_up @ eef[:3,:3],
                band_normal_eef=normal @ eef[:3,:3])
