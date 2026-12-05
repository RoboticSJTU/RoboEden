"""Construct downward pinches across observed arcs of an upright round rim."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def rim_candidates(points, world_from_root, sweep):
    world = points @ world_from_root[:3, :3].T + world_from_root[:3, 3]
    height = np.quantile(world[:, 2], .99)
    top = world[world[:, 2] >= height - .007]
    poses, scores, sources = [], [], []
    diagnostic = dict(points=len(top), height_m=float(height))
    if len(top) >= 6:
        try:
            contour = top[ConvexHull(top[:, :2]).vertices, :2]
            center, radius = fit_circle(contour)
        except (QhullError, ValueError, np.linalg.LinAlgError):
            contour = []
        if len(contour) >= 4 and radius > .01:
            diagnostic.update(radius_m=radius, center_xy=center.tolist())
            tip = float(sweep["fingertip_depth"])
            # Pinch below the lip with the fingertip pad. Both yaw branches
            # represent the same pinch but can differ in arm and hand clearance.
            for angle in np.linspace(0, 2 * np.pi, 36, endpoint=False):
                radial = np.array([np.cos(angle), np.sin(angle)])
                lip_xy = center + radius * radial
                gap = np.linalg.norm(top[:, :2] - lip_xy, axis=1).min()
                if gap > .012:
                    continue
                for inset in (.014, .009, .019):
                    for sign in (1., -1.):
                        rotation = np.eye(3)
                        rotation[:, 2] = (0, 0, -1)
                        rotation[:2, 0] = sign * radial
                        rotation[:, 1] = np.cross(rotation[:, 2], rotation[:, 0])
                        pose = np.eye(4)
                        pose[:3, :3] = rotation
                        pose[:3, 3] = [*lip_xy, height + tip - inset]
                        poses.append(np.linalg.inv(world_from_root) @ pose)
                        scores.append(1 - gap / .012 - abs(inset - .014) * 30)
                        sources.append(dict(camera_id="fused_rim", index=len(sources)))
    return (np.asarray(poses, dtype=np.float32).reshape(-1, 4, 4),
            np.asarray(scores, dtype=np.float32), sources, {"fused_rim": diagnostic})


def fit_circle(contour):
    xy = contour - contour.mean(axis=0)
    matrix = np.column_stack((2 * xy, np.ones(len(xy))))
    cx, cy, c = np.linalg.lstsq(matrix, (xy ** 2).sum(axis=1), rcond=None)[0]
    return contour.mean(axis=0) + [cx, cy], float(np.sqrt(c + cx * cx + cy * cy))


def fit_tapered_rim_axis(points):
    """Estimate the outward mouth normal of a tapered vessel in the input frame.

    Convex hull faces span the empty mouth. Rank their normals by observed
    circular rim coverage and require a narrower cross section toward the base.
    Return (unit normal, diagnostics). Ambiguous or sparse views raise ValueError.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("invalid_rim_points")
    if len(points) < 24:
        raise ValueError("rim_depth_insufficient")
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("rim_depth_insufficient") from exc
    # Large cap triangles provide good plane hypotheses even with missing arcs.
    # Limit work for dense RGB-D inputs and omit duplicate coplanar triangles.
    a, b, c = points[hull.simplices].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    normals = hull.equations[np.argsort(areas)[::-1][:128], :3]
    candidates = []
    tried = []
    for normal in normals:
        if any(normal @ other > .99995 for other in tried):
            continue
        tried.append(normal)
        tangent = np.cross(normal, np.eye(3)[np.abs(normal).argmin()])
        tangent /= np.linalg.norm(tangent)
        axes = np.column_stack((tangent, np.cross(normal, tangent)))
        xy = points @ axes
        z = points @ normal
        top = np.quantile(z, .995)
        cap = xy[z >= top - .005]
        if len(cap) < 8 or top - np.quantile(z, .05) < .012:
            continue
        try:
            contour = cap[ConvexHull(cap).vertices]
            center, radius = fit_circle(contour)
        except (QhullError, np.linalg.LinAlgError):
            continue
        radial = np.linalg.norm(xy - center, axis=1)
        lower = radial[z <= np.quantile(z, .19)]
        taper = radius - np.quantile(lower, .80)
        if radius < .012 or taper < max(.003, .08 * radius):
            continue
        # Count angular support around the fitted circle. Points on just one
        # short arc can otherwise fit a sideways cap on the vessel wall.
        lip = (np.abs(radial - radius) <= .003) & (z >= top - .004)
        delta = xy[lip] - center
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        if len(angle) < 10:
            continue
        sector_width = 2 * np.pi / 24
        # Averaging over bin origins makes coverage less sensitive to frame yaw.
        sectors = np.mean([
            len(np.unique(np.floor((angle + offset) / sector_width).astype(int) % 24))
            for offset in (0., sector_width / 2)
        ])
        if sectors >= 9:
            candidates.append((sectors, len(angle), normal, radius, taper))
    if not candidates:
        raise ValueError("round_rim_unresolved")
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    sectors, count, normal, radius, taper = candidates[0]
    for other_sectors, _, other, _, _ in candidates[1:]:
        if other_sectors >= sectors - 1 and normal @ other < np.cos(np.deg2rad(20)):
            raise ValueError("ambiguous_round_rim_axis")
    return normal.copy(), dict(angular_coverage=float(sectors / 24),
                               rim_points=int(count), radius_m=float(radius),
                               observed_taper_m=float(taper))


def separate_rim_payload(points, world_from_root, rim):
    """Separate disconnected exterior objects from an upright round rim payload."""
    from scipy.spatial import cKDTree
    from .target_cloud import _components

    if len(points) < 8 or "center_xy" not in rim:
        return points
    pitch = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
    if pitch <= 0:
        return points
    labels, sizes = _components(points, 2.05 * pitch)
    if len(sizes) < 2:
        return points
    world = points @ world_from_root[:3, :3].T + world_from_root[:3, 3]
    radial = np.linalg.norm(world[:, :2] - rim["center_xy"], axis=1)
    radius = rim["radius_m"]
    lip = (world[:, 2] >= rim["height_m"] - .007) & (np.abs(radial - radius) <= pitch)
    # Require one dominant component carrying the actual observed lip.
    lip_counts = np.bincount(labels[lip], minlength=len(sizes))
    main = int(lip_counts.argmax())
    if lip_counts[main] < max(6, .8 * lip.sum()):
        return points
    keep = np.ones(len(points), dtype=bool)
    for label in range(len(sizes)):
        if label == main or lip_counts[label]:
            continue
        component = labels == label
        if np.quantile(radial[component], .25) > radius + 2 * pitch:
            keep[component] = False
    return points[keep]
