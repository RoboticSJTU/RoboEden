"""Estimate payload bottom extent from a nearby plane, or retain visible points."""

import numpy as np
from roboeden_pointcloud import fit_support_plane


def estimate_payload_extent(points, environment, up, *, max_gap_m=0.12):
    points, environment, up = np.asarray(points), np.asarray(environment), np.asarray(up)
    heights = points @ up
    fallback = dict(points=points, normal=up, source="visible_surface", assumption="unseen_bottom_unknown")
    if not len(environment):
        return fallback
    center = np.mean(points, axis=0)
    delta = environment - center
    horizontal = delta - (delta @ up)[:, None] * up
    radius = np.max(np.linalg.norm((points - center) - ((points - center) @ up)[:, None] * up, axis=1))
    local = environment[
        (np.linalg.norm(horizontal, axis=1) <= radius + 0.04)
        & (environment @ up <= heights.min() + 0.003)
        & (environment @ up >= heights.min() - max_gap_m)
    ]
    fit = fit_support_plane(local, gravity_axis=up, distance_tolerance=0.003)
    if fit is None:
        return fallback
    normal, d = np.asarray(fit.plane[:3]), float(fit.plane[3])
    if normal @ up < 0:
        normal, d = -normal, -d
    signed = points @ normal + d
    if normal @ up < np.cos(np.deg2rad(10)) or signed.min() < -0.003 or signed.min() > max_gap_m:
        return fallback
    projected = points - signed[:, None] * normal
    return dict(
        points=np.vstack((points, projected)),
        normal=normal,
        source="nearby_plane_projection",
        assumption="object_bottom_near_observed_plane",
    )
