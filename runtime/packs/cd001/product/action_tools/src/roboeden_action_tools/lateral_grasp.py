"""Side-on neck grasps for constrained insertion of an elongated upright item."""

import numpy as np


def neck_grasps(points, contacts, up, gripper):
    if len(contacts) < 8:
        raise ValueError("lateral_grasp_requires_visible_neck")
    centered = points - np.mean(points, axis=0)
    _, spread, axes = np.linalg.svd(centered, full_matrices=False)
    axis = axes[0] if axes[0] @ up > 0 else -axes[0]
    if spread[0] < 1.7*spread[1] or axis @ up < .85:
        raise ValueError("upright_long_axis_unresolved")
    tangent = np.eye(3)[np.argmin(abs(axis))]
    first = np.cross(axis, tangent)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    plane = np.column_stack((first, second))
    level = np.median(contacts @ axis)
    half_band = max(.006, .4*np.ptp(contacts @ axis))
    band = points[np.abs(points @ axis-level) < half_band]
    if len(band) < 8:
        raise ValueError("lateral_grasp_requires_visible_neck")
    # A calibrated circular fit locates the shaft midline even when the camera
    # only sees the near side. Fit in a local tangent frame for conditioning.
    center0 = band.mean(axis=0)
    xy = (band-center0) @ plane
    design = np.column_stack((2*xy, np.ones(len(xy))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, np.sum(xy**2, axis=1), rcond=None)
    radius = np.sqrt(max(0., np.sum(coefficients[:2]**2)+coefficients[2]))
    width = gripper["sweep"]["extents_open"][0]
    if rank < 3 or not .003 < radius < .46*width:
        raise ValueError("neck_diameter_unresolved")
    center = center0 + plane @ coefficients[:2] + axis*(level-center0 @ axis)
    pad = np.array(gripper["sweep"]["offset_open"])
    extents = np.array(gripper["sweep"]["extents_open"])
    pad[2] += .5*(extents[2]-extents[1])
    toward = center - axis*(center @ axis)
    toward /= max(1.e-9,np.linalg.norm(toward))
    poses, scores, sources = [], [], []
    for angle in np.deg2rad(np.arange(0,360,15)):
        inward = np.cos(angle)*first + np.sin(angle)*second
        jaw = np.cross(axis,inward)
        for pitch in np.deg2rad([0, -12, 12]):
            approach = np.cos(pitch)*inward + np.sin(pitch)*axis
            for flip in (1., -1.):
                rot = np.column_stack((jaw*flip,np.cross(approach,jaw*flip),approach))
                pose = np.eye(4)
                pose[:3,:3] = rot
                pose[:3,3] = center-rot @ pad
                poses.append(pose)
                scores.append(.75 + .18*(inward@toward) + .07*np.cos(pitch))
                sources.append(dict(camera_id="observed_neck_geometry", index=len(sources)))
    return (np.array(poses),np.array(scores),sources), dict(axis=axis.tolist(), center=center.tolist(),
        band_points=len(band), contact_points=len(contacts), radius_m=float(radius))
