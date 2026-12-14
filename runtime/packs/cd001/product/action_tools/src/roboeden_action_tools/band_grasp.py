"""Radial pinch poses for a rigid loop resting on a horizontal support."""

import numpy as np

from .held_loop import _aperture


def band_candidates(snapshot, points, gripper):
    up = snapshot.T_world_root[2, :3]
    center, axis, radius = _aperture(points, up)
    if abs(axis @ up) < .8:
        raise ValueError("loop_not_resting_flat")
    delta = points - center
    planar = delta - (delta @ up)[:, None] * up
    major = planar[np.argmax(np.linalg.norm(planar, axis=1))]
    major /= np.linalg.norm(major)
    minor = np.cross(up, major)
    theta = np.arctan2(planar @ minor, planar @ major)
    heights = points @ up
    poses, scores, sources = [], [], []
    tip_depth = gripper["sweep"]["fingertip_depth"]
    for index, angle in enumerate(np.arange(-np.pi, np.pi, np.pi / 18)):
        dist = (theta - angle + np.pi) % (2*np.pi) - np.pi
        sector = np.abs(dist) < np.pi / 12
        if sector.sum() < 3:
            continue
        radial = np.cos(angle)*major + np.sin(angle)*minor
        local = points[sector]
        low, high = np.quantile(heights[sector], [.10, .90])
        if high - low < .004:
            continue
        # Put a pad on each side of this wall. Thin sectors keep the opposite
        # band and the dial away from the jaws and leave the aperture open.
        radial_extent = (local - center) @ radial
        thickness = np.ptp(radial_extent)
        location = center + np.median(radial_extent) * radial
        for depth in (.72, .52, .88):
            tip_height = high - depth * (high - low)
            for sign in (1, -1):
                x = sign * radial
                tangent = np.cross(up, x)
                for tilt in np.deg2rad([0., 15., -15., 30., -30., 45., -45.]):
                    z = -up * np.cos(tilt) + tangent * np.sin(tilt)
                    R = np.column_stack((x, np.cross(z, x), z))
                    pose = np.eye(4)
                    pose[:3,:3] = R
                    tip = location + up * (tip_height - location @ up)
                    pose[:3,3] = tip - tip_depth * z
                    poses.append(pose)
                    scores.append(1 - thickness / radius - abs(depth - .72)*.2)
                    sources.append(dict(camera_id="fused_band", index=index))
    return (np.asarray(poses).reshape(-1,4,4), np.asarray(scores), sources,
            dict(fused_band=dict(candidates=len(poses), aperture_radius_m=radius)))
