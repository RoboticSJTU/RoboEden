"""Release poses for a shallow held dish supported by another dish."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .placement import _align_vectors


def dish_candidates(environment, object_points, T_root_eef, attachment, up, point_radius, *,
                    support_normal, target_points, pose_sampling, center_on_support,
                    gripper_vertices=None):
    points = np.asarray(object_points)
    target = np.asarray(target_points)
    if len(points) < 20 or len(target) < 24:
        raise ValueError("support_geometry_degenerate")
    _, spreads, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    if spreads[2] > .45 * spreads[1]:
        raise ValueError("support_geometry_degenerate")
    # Midrange in the broad plane estimates the center with uneven depth sampling.
    coordinates = points @ axes.T
    midpoint = (np.quantile(coordinates, .01, axis=0) + np.quantile(coordinates, .99, axis=0)) / 2
    center = midpoint @ axes
    radius = np.linalg.norm(coordinates[:, :2] - midpoint[:2], axis=1)
    heights = coordinates[:, 2]
    rim = radius >= np.quantile(radius, .75)
    inside = radius <= np.quantile(radius, .35)
    face = axes[2] * (1 if np.median(heights[rim]) >= np.median(heights[inside]) else -1)
    # A centered destination patch can include a few rim or background readings.
    target_center = np.median(target, axis=0)
    distances = np.linalg.norm(target - target_center, axis=1)
    patch = target[distances <= np.quantile(distances, .8)]
    _, singular, support_axes = np.linalg.svd(patch - patch.mean(axis=0), full_matrices=False)
    normal = support_axes[2]
    normal = normal if normal @ up >= 0 else -normal
    if normal @ up < np.cos(np.deg2rad(35)) or singular[1] / np.sqrt(len(patch)) < .004:
        raise ValueError("support_geometry_degenerate")
    height = np.quantile(patch @ normal, .9)
    target_center += normal * (height - target_center @ normal)
    T = T_root_eef
    points_eef = (points - T[:3, 3]) @ T[:3, :3]
    center_eef = (center - T[:3, 3]) @ T[:3, :3]
    align = _align_vectors(face, normal) @ T[:3, :3]
    grip_side = -(align @ center_eef)
    tilt_axis = np.cross(grip_side, normal)
    tilt_axis /= max(np.linalg.norm(tilt_axis), 1e-10)
    spheres = attachment["spheres"]
    A = attachment["T_eef_object"]
    ball_centers = spheres[:, :3] @ A[:3, :3].T + A[:3, 3]
    # A dish rim sits above its central patch. Use the observed scene near
    # the destination to choose the lowest non-intersecting release height.
    nearby = environment[np.linalg.norm(environment - target_center, axis=1) < radius.max() + .12]
    tree = cKDTree(nearby)
    poses, gaps, samples = [], [], []
    for tilt in (0, 8, 15):
        tilt_rot = Rotation.from_rotvec(tilt_axis * np.deg2rad(tilt)).as_matrix()
        for yaw in np.arange(pose_sampling["yaw_samples"]) * (2*np.pi/pose_sampling["yaw_samples"]):
            R = Rotation.from_rotvec(normal * yaw).as_matrix() @ tilt_rot @ align
            axis = normal @ R
            low = np.min(points_eef @ axis)
            gap = .018
            if gripper_vertices is not None:
                gap = max(gap, point_radius + .006 + low - np.min(gripper_vertices @ axis))
            if gap > .035:
                continue
            pos = target_center - R @ center_eef
            pos += normal * (height + gap - (low + pos @ normal))
            release_offset = 0.
            while gap + release_offset <= .040:
                trial = pos + normal * release_offset
                balls = ball_centers @ R.T + trial
                distances = tree.query(balls)[0]
                if np.all(distances >= spheres[:, 3] + point_radius + .002):
                    break
                release_offset += .003
            else:
                continue
            pos += normal * release_offset
            gap += release_offset
            pose = np.eye(4)
            pose[:3,:3], pose[:3,3] = R, pos
            poses.append(pose)
            lowest = np.min(ball_centers @ axis + pos @ normal - spheres[:,3])
            gaps.append(max(.022, height + point_radius + .008 - lowest))
            samples.append(dict(site_index=0, release_gap_m=gap, tilt_deg=tilt, yaw_deg=np.rad2deg(yaw)))
    if not poses:
        raise ValueError("release_height_exceeds_allowance")
    return np.asarray(poses), np.asarray(gaps), dict(
        samples=samples, table_plane=[*normal, -height], destination_center=target_center.tolist(),
        dish_face=face.tolist(), target_patch_points=len(patch),
        dish_spreads=spreads.tolist(), sites=[target_center.tolist()],
    )
