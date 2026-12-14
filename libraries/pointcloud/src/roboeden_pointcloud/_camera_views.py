"""Generate and screen camera poses in the point cloud's root frame."""

import numpy as np

from ._visibility import depth_interval


def viewing_range(camera, margin, requested=None):
    """Clamp each requested distance bound to the usable optical-depth interval."""
    interval = depth_interval(camera, margin)
    if interval is None:
        return None, []
    if requested is None:
        return interval, []
    clipped = tuple(float(x) for x in np.clip(requested, *interval))
    warnings = []
    if not np.allclose(clipped, requested, rtol=0, atol=1e-12):
        warnings.append(
            dict(
                code="distance_range_clipped",
                requested_m=list(requested),
                effective_m=list(clipped),
                usable_depth_m=list(interval),
            )
        )
    return clipped, warnings


def angle_samples(bounds, defaults, *, periodic=False, count=3):
    if bounds is None:
        return np.unique(defaults)
    low, high = bounds
    if periodic and low > high:
        high += 360
    samples = np.linspace(low, high, count)
    return np.unique((samples + 180) % 360 - 180 if periodic else samples)


def camera_rotation(azimuth, elevation, roll=0):
    """Root-frame target-to-camera azimuth/elevation; right-hand roll about optical +Z."""
    az, el, roll = np.radians([azimuth, elevation, roll])
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    z = -direction
    x = np.array([-np.sin(az), np.cos(az), 0.0])
    y = np.cross(z, x)
    return np.column_stack(
        (np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y, z)
    )


def view_rotations(current_pose, center, constraints, pose_sampling=None):
    """Sample each supplied angular interval; omitted axes have no acceptance bounds."""
    sampling = dict(
        azimuth_step_deg=45,
        elevation_deg=(-45, 0, 45, 90),
        roll_deg=(0,),
        constrained_axis_samples=3,
    )
    sampling.update(pose_sampling or {})
    count = sampling["constrained_axis_samples"]
    direction = current_pose[:3, 3] - center
    az = np.degrees(np.arctan2(direction[1], direction[0]))
    el = np.degrees(np.arctan2(direction[2], np.linalg.norm(direction[:2])))
    azimuths = angle_samples(
        constraints.get("azimuth_deg"),
        np.r_[az, np.arange(-180, 180, sampling["azimuth_step_deg"])],
        periodic=True,
        count=count,
    )
    elevations = angle_samples(
        constraints.get("elevation_deg"), [el, *sampling["elevation_deg"]], count=count
    )
    for azimuth in azimuths:
        for elevation in elevations:
            base = camera_rotation(azimuth, elevation)
            close_roll = np.degrees(
                np.arctan2(current_pose[:3, 0] @ base[:, 1], current_pose[:3, 0] @ base[:, 0])
            )
            for roll in angle_samples(
                constraints.get("roll_deg"),
                [*sampling["roll_deg"], close_roll],
                periodic=True,
                count=count,
            ):
                yield (
                    camera_rotation(azimuth, elevation, roll),
                    [float(azimuth), float(elevation), float(roll)],
                )


def view_candidates(
    root_pose,
    center,
    eef_camera,
    screen,
    *,
    distance_range,
    angle_constraints,
    pose_sampling,
):
    """Sample camera poses and apply depth, field-of-view and occlusion screens."""
    poses = []
    distances = []
    coverage = []
    rejected = {}
    near, far = distance_range
    pose_sampling = pose_sampling or {}
    offsets = np.unique(
        np.r_[
            np.clip(
                near + np.asarray(pose_sampling.get("distance_offsets_m", [0.0, 0.1, 0.2])),
                near,
                far,
            ),
            (near + far) / 2,
            far,
        ]
    )
    samples = []
    for rotation, orientation in view_rotations(
        root_pose, center, angle_constraints, pose_sampling
    ):
        for offset in offsets:
            pose = np.eye(4)
            pose[:3, 3] = center - rotation[:, 2] * offset
            pose[:3, :3] = rotation
            samples.append((pose, orientation, float(offset)))

    camera_poses = []
    angles = []
    camera_to_eef = None
    evaluations = screen.evaluate(pose for pose, _, _ in samples)
    for (pose, orientation, offset), (why, fraction) in zip(samples, evaluations, strict=True):
        if why != "eligible":
            rejected[why] = rejected.get(why, 0) + 1
            continue
        if camera_to_eef is None:
            camera_to_eef = np.linalg.inv(eef_camera)
        poses.append(pose @ camera_to_eef)
        distances.append(offset)
        camera_poses.append(pose)
        angles.append(orientation)
        coverage.append(fraction)
    return poses, distances, camera_poses, angles, np.asarray(coverage), rejected
