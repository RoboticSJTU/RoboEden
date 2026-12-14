"""Construct gravity-fed end-first release poses over a measured round opening."""
import numpy as np
from scipy.spatial.transform import Rotation


def insertion_candidates(points, eef, center, radius, up, *, held_center=None):
    """Keep the free end below the rim and the full falling footprint within it."""
    local = (np.asarray(points) - eef[:3, 3]) @ eef[:3, :3]
    middle = local.mean(axis=0)
    if held_center is not None:
        middle = (held_center - eef[:3, 3]) @ eef[:3, :3]
    axis = np.linalg.svd(local - middle, full_matrices=False)[2][0]
    # With the tool center at the fingertips, the farther end is usually free.
    along = local @ axis
    if abs(along.min()) > abs(along.max()):
        axis = -axis
    tangent = np.eye(3)[np.argmin(np.abs(up))]
    tangent -= up * (up @ tangent)
    tangent /= np.linalg.norm(tangent)
    sideways = np.cross(up, tangent)
    axis2 = np.eye(3)[np.argmin(np.abs(axis))]
    axis2 -= axis * (axis @ axis2)
    axis2 /= np.linalg.norm(axis2)
    local_basis = np.column_stack([axis, axis2, np.cross(axis, axis2)])
    poses, samples = [], []
    # A compact payload can fall directly through the opening in its measured
    # orientation. Keep the fingers clear of the rim while releasing it.
    hand = eef[:3, :3]
    alignment = -hand[:, 2] @ up
    # A tilted observation can still yield a downward release. Use the
    # shortest tilt correction without introducing twist about the tool.
    if .5 < alignment < .995:
        axis_to_down = np.cross(hand[:, 2], -up)
        axis_to_down /= np.linalg.norm(axis_to_down)
        hand = Rotation.from_rotvec(np.arccos(alignment) * axis_to_down).as_matrix() @ hand
    measured = (local - middle) @ hand.T
    height = measured @ up
    footprint = measured - height[:, None] * up
    if (hand[:, 2] @ up < -.85 and
            np.max(np.linalg.norm(footprint, axis=1)) < radius * .84 - .001):
        for clearance in (.008, .016, min(radius, .035)):
            target = center + (clearance - height.min()) * up
            for yaw in np.arange(0, 360, 15):
                turn = Rotation.from_rotvec(np.radians(yaw) * up).as_matrix()
                rotation = turn @ hand
                pose = np.eye(4)
                pose[:3, :3] = rotation
                pose[:3, 3] = target - rotation @ middle
                poses.append(pose)
                samples.append(dict(site_index=-int(clearance * 1000), yaw_deg=int(yaw),
                                    orientation="downward", clearance_m=clearance))
    for angle in (0, 20, 40, 55):
        tilt = np.radians(angle)
        down = -up * np.cos(tilt) + tangent * np.sin(tilt)
        basis = np.column_stack([down, sideways, np.cross(down, sideways)])
        for spin in np.arange(0, 360, 45):
            roll = Rotation.from_rotvec(np.radians(spin) * down).as_matrix()
            base = roll @ basis @ local_basis.T
            offset = (local - middle) @ base.T
            height = offset @ up
            footprint = offset - height[:, None] * up
            if np.max(np.linalg.norm(footprint, axis=1)) >= radius * .84 - .001:
                continue
            # With enough engagement for gravity to carry the payload through, the hand
            # can stay outside. A shallow release also works for a centered grasp.
            depth = min(.012, np.ptp(height) * .24)
            for yaw in np.arange(0, 360, 30):
                turn = Rotation.from_rotvec(np.radians(yaw) * up).as_matrix()
                rotation = turn @ base
                # Without engagement a lower finger can kick the object
                # sideways. Only release above the rim from a downward hand.
                engagements = (depth, -.008, -.016) if rotation[:, 2] @ up < -.85 else (depth,)
                for engagement in engagements:
                    target = center - (engagement + height.min()) * up
                    pose = np.eye(4)
                    pose[:3, :3] = rotation
                    pose[:3, 3] = target - rotation @ middle
                    poses.append(pose)
                    samples.append(dict(site_index=angle, tilt_deg=angle, spin_deg=int(spin),
                                        yaw_deg=int(yaw), engagement_m=float(engagement)))
    if not poses:
        raise ValueError("held_footprint_exceeds_observed_opening")
    return np.asarray(poses), np.full(len(poses), .055), dict(samples=samples, radius_m=float(radius))
