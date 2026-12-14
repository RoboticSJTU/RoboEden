"""Estimate a held loop's aperture using grasp-time geometry and current depth."""

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from .diagnostics import save_arrays
from .held_geometry import _retained_prior, refine_payload


def _aperture(points, support_normal):
    _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    normal = axes[-1]
    # For a loop resting flat, the source support provides a stronger normal
    # than PCA of surfaces with incomplete underside depth.
    support_normal = support_normal / np.linalg.norm(support_normal)
    if abs(normal @ support_normal) > np.cos(np.deg2rad(20)):
        normal = support_normal
    major = axes[0] - (axes[0] @ normal) * normal
    major /= np.linalg.norm(major)
    plane = np.column_stack((major, np.cross(normal, major)))
    projected = points @ plane
    low, high = np.quantile(projected, [.01, .99], axis=0)
    xy = .5 * (low + high)
    radii = np.linalg.norm(projected - xy, axis=1)
    depth = np.quantile(points @ normal, [.01, .99]).mean()
    center = plane @ xy + depth * normal
    # Reject a solid patch or a one-sided arc masquerading as an aperture.
    angle = np.arctan2(*(projected - xy).T[::-1])
    occupied = np.histogram(angle, bins=np.linspace(-np.pi, np.pi, 13))[0] > 0
    radius = np.quantile(radii, .015)
    if occupied.sum() < 9 or radius < .35 * np.median(radii):
        raise ValueError("held_loop_aperture_not_resolved")
    return center, normal, float(radius)


def _rigid(source, target):
    x, y = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - x).T @ (target - y))
    flip = np.eye(3)
    flip[-1, -1] = np.linalg.det(vt.T @ u.T)
    r = vt.T @ flip @ u.T
    return r, y - r @ x


def _register(prior, observed):
    """Align grasp memory to visible surfaces, retaining the near-finger pivot."""
    _, _, a = np.linalg.svd(prior - prior.mean(axis=0), full_matrices=False)
    _, _, b = np.linalg.svd(observed - observed.mean(axis=0), full_matrices=False)
    seeds = [np.eye(3)]
    for x in (1, -1):
        for y in (1, -1):
            r = b.T @ np.diag([x, y, x*y*np.linalg.det(b.T @ a)]) @ a
            seeds.append(r)
    # A nearly edge-on single view changes apparent PCA axes. Include wrist
    # frame perturbations around the grasp point as additional ICP basins.
    for axis in np.eye(3):
        seeds.extend(Rotation.from_rotvec(np.deg2rad(angle)*axis).as_matrix()
                     for angle in (-60, 60, 120, -120))
    prior_tree = cKDTree(prior)
    observed_tree = cKDTree(observed)
    best = None
    for r in seeds:
        t = np.zeros(3)
        for _ in range(30):
            dist, ids = prior_tree.query((observed - t) @ r)
            keep = dist <= np.quantile(dist, .92)
            source, target = prior[ids[keep]], observed[keep]
            r_new, t_new = _rigid(source, target)
            delta = np.linalg.norm(t_new - t) + .05 * np.linalg.norm(r_new - r)
            r, t = r_new, t_new
            if delta < .00004:
                break
        dist, _ = prior_tree.query((observed - t) @ r)
        back, _ = observed_tree.query(prior @ r.T + t)
        residual = float(np.quantile(dist, .8))
        # Shape ambiguity from partial surfaces is resolved in favor of a
        # small shift at the fingertips, then coverage of the source shape.
        score = residual + .30 * np.linalg.norm(t) + .25 * np.quantile(back, .6)
        if best is None or score < best[0]:
            best = (score, r, t, residual)
    _, r, t, residual = best
    if residual > .012 or np.linalg.norm(t) > .030:
        raise ValueError("held_loop_depth_registration_unreliable")
    return r, t, residual


def _band_attachment(points, center, normal, voxel_radius):
    """Cover the measured band in overlapping angular sectors, preserving its hole.

    Each occupied voxel has a circumscribing sphere. Within a sector the hull
    fills occluded thickness between observed and registered grasp surfaces.
    """
    rel = points - center
    plane_x = rel[np.argmax(np.linalg.norm(rel - (rel @ normal)[:, None] * normal, axis=1))]
    plane_x = plane_x - (plane_x @ normal) * normal
    plane_x /= np.linalg.norm(plane_x)
    theta = np.arctan2(rel @ np.cross(normal, plane_x), rel @ plane_x)
    size = voxel_radius * 2 / np.sqrt(3)
    occupied = [np.floor(points / size).astype(int)]
    for start in np.arange(-np.pi, np.pi, np.pi / 8):
        offset = (theta - start + np.pi) % (2*np.pi) - np.pi
        local = points[np.abs(offset) <= np.pi / 8]
        if len(local) < 4 or np.linalg.matrix_rank(local - local.mean(axis=0)) < 3:
            continue
        hull = ConvexHull(local)
        lo, hi = np.floor(local.min(axis=0)/size), np.floor(local.max(axis=0)/size)
        grid = np.stack(np.meshgrid(*(np.arange(a, b + 1, dtype=int) for a, b in zip(lo, hi)),
                                    indexing="ij"), axis=-1).reshape(-1, 3)
        centers = (grid + .5)*size
        # Keep every voxel intersecting the hull by testing its nearest corner
        # against each supporting plane. False positives here are conservative.
        normals = hull.equations[:, :3]
        bound = size*.5*np.abs(normals).sum(axis=1) - hull.equations[:, 3]
        occupied.append(grid[np.all(centers @ normals.T <= bound, axis=1)])
    centers = (np.unique(np.vstack(occupied), axis=0) + .5)*size
    balls = np.column_stack((centers, np.full(len(centers), voxel_radius))).astype(np.float32)
    return {"spheres": balls, "T_eef_object": np.eye(4, dtype=np.float32)}


def observe_loop(controller, snapshot):
    """Return (payload, source environment, loop in EEF coordinates, diagnostics)."""
    pose = snapshot.T_root_eef
    wrist = pose[:3, :3]
    prior = controller.memory.payload(pose)
    base = controller.environment(snapshot, prior["attachment"])
    payload, diagnostics = refine_payload(
        controller.robot, snapshot, base, prior, config_path=controller.config_path,
        directory=controller.diagnostic_directory,
    )
    local = (prior["object_points"] - pose[:3, 3]) @ wrist
    extent = (prior["support_points"] - pose[:3, 3]) @ wrist
    center, normal, radius = _aperture(local, prior["support_normal"] @ wrist)
    cluster = payload["cluster_points"]
    shift = np.zeros(3)
    rotation = np.eye(3)
    if len(cluster) >= 8:
        measured = (cluster - pose[:3, 3]) @ wrist
        rotation, shift, residual = _register(np.unique(np.vstack((extent, local)), axis=0), measured)
        aligned = (extent @ rotation.T + shift) @ wrist.T + pose[:3, 3]
        retained = _retained_prior(aligned, cluster, snapshot)
        full = np.unique(np.vstack((cluster, retained)), axis=0)
        payload.update(support_points=full,
                       support_normal=wrist @ rotation @ normal)
        diagnostics.update(alignment_residual_p80_m=residual, retained_prior_points=len(retained),
                           alignment_shift_eef_m=shift.tolist())
        if controller.diagnostic_directory is not None:
            save_arrays(controller.diagnostic_directory / "held_loop_registration.npz",
                        observed_eef=measured, source_eef=extent, rotation=rotation, shift=shift,
                        T_root_eef=pose, observed_root=cluster, aligned_root=full)
    center = rotation @ center + shift
    normal = rotation @ normal
    from roboeden_pointcloud import get_voxel_radius
    shape = (payload["support_points"] - pose[:3, 3]) @ wrist
    attached = _band_attachment(shape, center, normal, get_voxel_radius(controller.config_path))
    payload["attachment"] = attached
    diagnostics["band_cover_spheres"] = len(attached["spheres"])
    radial = -center + (center @ normal) * normal
    if np.linalg.norm(radial) < radius * .3:
        raise ValueError("held_loop_grasp_over_aperture")
    loop = dict(center_eef=center, normal_eef=normal, radial_eef=radial/np.linalg.norm(radial),
                radius_m=radius)
    diagnostics.update(estimated_aperture={k: np.asarray(v).tolist() for k, v in loop.items()})
    return payload, base, loop, diagnostics
