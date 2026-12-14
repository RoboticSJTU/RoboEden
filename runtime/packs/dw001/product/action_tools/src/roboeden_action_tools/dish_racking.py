"""Generate rim-held plate release poses between adjacent rack dividers."""

import numpy as np
from scipy.spatial.transform import Rotation


def rack_candidates(slot):
    """Configure a placement generator from a measured rail midpoint and clear gap."""
    site = np.asarray(slot["center_root"], float)
    along = np.asarray(slot["axis_root"], float)
    gap = float(slot["gap_m"])

    def candidates(environment, object_points, T_root_eef, attachment, up, point_radius, *,
                   support_normal, target_points, pose_sampling, center_on_support,
                   gripper_vertices=None):
        points = np.asarray(object_points)
        if len(points) < 12 or gap <= 0:
            raise ValueError("support_geometry_degenerate")
        _, spread, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
        if spread[1] <= 1e-6 or spread[2] > .55 * spread[1]:
            raise ValueError("support_geometry_degenerate")
        center = ((np.quantile(points @ axes.T, .005, axis=0)
                   + np.quantile(points @ axes.T, .995, axis=0)) / 2) @ axes
        face = axes[2]
        radial = T_root_eef[:3, 3] - center
        radial -= (radial @ face) * face
        if np.linalg.norm(radial) < .003:
            radial = axes[0]
        radial /= np.linalg.norm(radial)
        frame = np.column_stack((radial, np.cross(face, radial), face))
        across = np.cross(along, up)
        if np.linalg.norm(across) < 1e-6:
            raise ValueError("support_geometry_degenerate")
        across /= np.linalg.norm(across)
        tangent = np.cross(up, across)
        site_height = site @ up
        # Insertion begins clear of the divider tops. Use their observed height where available.
        near = environment - site
        divider_rows = (np.abs(near @ across) < gap * 1.4) & (
            np.abs(near @ tangent) < np.ptp(points @ radial))
        divider_height = float(np.max(near[divider_rows] @ up, initial=.035))
        hover_gap = max(.04, divider_height + .012)
        poses, gaps, samples = [], [], []
        centered = points - center
        clearance = np.clip(slot["divider_height_m"] * .28, .012, .030)
        for sign in (1, -1):
            for lean in (0, -7, 7):
                normal = Rotation.from_rotvec(tangent * np.deg2rad(lean)).apply(sign * across)
                vertical = up - (up @ normal) * normal
                vertical /= np.linalg.norm(vertical)
                # Keep the center below the rim pinch during insertion. Large
                # shoulder offsets let gravity pivot the disk onto a divider.
                for roll in (0, -8, 8, -16, 16):
                    grip = Rotation.from_rotvec(normal * np.deg2rad(roll)).apply(vertical)
                    rotation = np.column_stack((grip, np.cross(normal, grip), normal)) @ frame.T
                    disk = centered @ rotation.T
                    low, high = np.min(disk @ across), np.max(disk @ across)
                    margin = gap - (high - low)
                    if margin <= 2 * point_radius:
                        continue
                    eef_rotation = rotation @ T_root_eef[:3, :3]
                    # Release inside the guide before forcing the rim against a support.
                    terminal_center = site + up * (clearance - np.min(disk @ up))
                    terminal_center -= across * ((low + high) / 2)
                    eef_offset = rotation @ (T_root_eef[:3, 3] - center)
                    pose = np.eye(4)
                    pose[:3, :3] = eef_rotation
                    pose[:3, 3] = terminal_center + eef_offset
                    if gripper_vertices is not None:
                        finger_low = np.min(gripper_vertices @ (up @ eef_rotation))
                        if pose[:3, 3] @ up + finger_low < site_height + point_radius:
                            continue
                    poses.append(pose)
                    gaps.append(hover_gap)
                    samples.append(dict(site_index=0, face_sign=sign, lean_deg=lean, roll_deg=roll,
                                        plate_width_m=float(high-low), slot_margin_m=float(margin)))
        if not poses:
            raise ValueError("no_observed_table_site")
        return np.asarray(poses), np.asarray(gaps), dict(
            samples=samples, table_plane=[*up, -site_height], sites=[site.tolist()],
            plate_center_root=center.tolist(), plate_normal_root=face.tolist(),
            slot_gap_m=gap, divider_height_m=divider_height, release_clearance_m=float(clearance),
        )

    return candidates


def rank_rim_carries(mp, snapshot, diagnostics, trajectories, lengths, up):
    """Screen whole transit paths for gravity torque and changes in dish inclination."""
    tcp = snapshot.T_root_eef
    local_center = (np.asarray(diagnostics["plate_center_root"]) - tcp[:3, 3]) @ tcp[:3, :3]
    local_normal = np.asarray(diagnostics["plate_normal_root"]) @ tcp[:3, :3]
    grip_radius = np.linalg.norm(local_center)
    if grip_radius < .001:
        return [], dict(reason="unresolved_rim_grip")
    samples = []
    for path in trajectories:
        # The execution compiler interpolates each joint segment. Include its interior
        # even when the motion planner stores the transit with just two endpoints.
        pieces = [path[:1]]
        for start, end in zip(path[:-1], path[1:]):
            steps = max(1, int(np.ceil(np.max(abs(end - start)) / .06)))
            pieces.append(np.linspace(start, end, steps + 1)[1:])
        samples.append(np.vstack(pieces))
    transforms = mp.eefk(np.vstack(samples))
    rotations = np.split(transforms[:, :3, :3], np.cumsum([len(q) for q in samples])[:-1])
    costs, metrics = {}, []
    for i, rotation in enumerate(rotations):
        arm = rotation @ local_center
        vertical = arm @ up
        lateral = np.linalg.norm(arm - vertical[:, None] * up, axis=1) / grip_radius
        pinch = rotation @ np.asarray(diagnostics["pinch_axis_eef"])
        pivot_arm = abs(np.einsum("ij,ij->i", np.cross(arm, up), pinch)) / grip_radius
        tilt = np.arcsin(np.clip(abs((rotation @ local_normal) @ up), 0, 1))
        max_arm = max(.45, float(lateral[0])) + .045
        max_tilt = max(np.deg2rad(32), float(tilt[0]) + np.deg2rad(6))
        valid = (np.max(lateral) <= max_arm and np.max(tilt) <= max_tilt
                 and np.max(vertical) <= max(0., float(vertical[0])) + .003)
        metrics.append(dict(index=i, admissible=bool(valid),
                            peak_lateral_m=float(np.max(lateral) * grip_radius),
                            peak_pivot_arm_m=float(np.max(pivot_arm) * grip_radius),
                            peak_tilt_degrees=float(np.rad2deg(np.max(tilt)))))
        if valid:
            costs[i] = (float(np.max(pivot_arm)) + float(np.max(lateral)) + float(np.mean(lateral))
                        + float(np.max(tilt)) + .18 * lengths[i])
    return sorted(costs, key=costs.get), dict(trajectories=metrics, feasible=len(costs))

def direct_rim_carries(mp, snapshot, diagnostics, contact, hover, context, up, spacing):
    """Carry the rim-held disk along Cartesian arcs with controlled gravity loading.

    Swing its pinch-to-center direction directly between the two hanging poses.
    Apply the remaining twist about that direction, keeping wrist rotation from
    tipping the center up during yaw. The track solver checks the complete arm,
    carried disk and intervening motion, including the guided descent.
    """
    tcp = snapshot.T_root_eef
    arm_start = np.asarray(diagnostics["plate_center_root"]) - tcp[:3, 3]
    radius = np.linalg.norm(arm_start)
    if radius < .001:
        return [], [], [], dict(reason="unresolved_rim_grip")
    start_dir = arm_start / radius
    steps = max(8, int(np.ceil(np.max(np.linalg.norm(hover[:, :3, 3] - tcp[:3, 3], axis=1))
                               / spacing)), 32)
    descend_steps = max(1, int(np.ceil(np.max(np.linalg.norm(
        hover[:, :3, 3] - contact[:, :3, 3], axis=1)) / spacing)))
    t = np.linspace(0., 1., steps + 1)[1:]
    lower = np.linspace(0., 1., descend_steps + 1)[1:]
    transits, descents, indices = [], [], []
    info = []
    for arc_height in (0., min(.075, radius)):
        grids = []
        for pose, end in zip(hover, contact):
            total = pose[:3, :3] @ tcp[:3, :3].T
            end_dir = total @ start_dir
            axis = np.cross(start_dir, end_dir)
            swing = axis * (np.arccos(np.clip(start_dir @ end_dir, -1., 1.))
                            / max(1e-9, np.linalg.norm(axis)))
            align = Rotation.from_rotvec(swing)
            twist = Rotation.from_matrix(total @ align.as_matrix().T).as_rotvec() @ end_dir
            align_path = Rotation.from_rotvec(t[:, None] * swing)
            directions = align_path.apply(start_dir)
            twist_path = Rotation.from_rotvec(directions * (twist * t)[:, None])
            grid = np.tile(pose, (steps + descend_steps, 1, 1))
            grid[:steps, :3, :3] = (twist_path * align_path).as_matrix() @ tcp[:3, :3]
            grid[:steps, :3, 3] = (tcp[:3, 3] + t[:, None] * (pose[:3, 3] - tcp[:3, 3])
                                    + (arc_height * np.sin(np.pi * t))[:, None] * up)
            grid[steps:, :3, 3] += lower[:, None] * (end[:3, 3] - pose[:3, 3])
            grids.append(grid)
        track = mp.ik_track(np.stack(grids), snapshot.configuration.configuration,
                            num_retries=2, context=context)
        reasons, counts = np.unique(track.failure_reasons, return_counts=True)
        info.append(dict(arc_m=float(arc_height), valid=len(track.valid_indices),
                         track_outcomes=dict(zip(reasons.tolist(), counts.tolist()))))
        for group, retry in track.valid_indices:
            path = track.trajectories[group, retry]
            transits.append(path[:steps + 1])
            descents.append(path[steps:])
            indices.append(int(group))
        if transits:
            break
    return transits, descents, indices, dict(profiles=info)
