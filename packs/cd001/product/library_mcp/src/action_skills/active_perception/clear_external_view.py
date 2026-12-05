"""Translate a held payload away from a fixed camera's view of a selected region."""
import numpy as np
from scipy.spatial import cKDTree

from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.held_geometry import refine_payload
from roboeden_action_tools.motion import command_trajectory
from ..manipulation._motion import planning_snapshot


def occlusion_fraction(balls, camera_from_root, frame, box, depth):
    """Fraction of target rays intersecting the arm/payload before the landmark."""
    centers = balls[:, :3] @ camera_from_root[:3, :3].T + camera_from_root[:3, 3]
    front = (centers[:, 2] + balls[:, 3] > 0) & (centers[:, 2] - balls[:, 3] < depth)
    if not front.any():
        return 0.
    centers, radii = centers[front], balls[front, 3]
    xx, yy = np.meshgrid(np.linspace(box[0], box[2], 23), np.linspace(box[1], box[3], 23))
    rays = np.column_stack((xx.ravel(), yy.ravel(), np.ones(xx.size))) @ np.linalg.inv(frame.K).T
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    along = rays @ centers.T
    distances = np.sum(centers**2, axis=1) - along**2
    return float(np.any((distances < radii**2) & (along > 0), axis=1).mean())


def clear_external_view(controller, request):
    controller.set_phase("fixed_camera_view")
    if not (controller.memory.state or {}).get("held"):
        return dict(status="not_executed", reason="held_payload_required")
    snapshot = controller.capture_views()
    camera_id = request.target_hint.camera_id
    cameras = controller.robot.get_parameters()["cameras"]
    if camera_id not in cameras or cameras[camera_id]["parent_link"] != "world":
        return dict(status="not_executed", reason="world_fixed_camera_required")
    frame = snapshot.images[camera_id]
    h, w = frame.depth.shape
    box = np.asarray(request.target_hint.bbox_xyxy) * [w, h, w, h]
    x0, y0 = np.floor(box[:2]).astype(int)
    x1, y1 = np.ceil(box[2:]).astype(int)
    region = frame.depth[y0:y1, x0:x1]
    valid = region[np.isfinite(region) & (region > 0)]
    if len(valid) < 8:
        return dict(status="not_executed", reason="target_depth_insufficient")
    depth = float(np.quantile(valid, .9))
    robot = controller.robot
    payload = controller.memory.payload(snapshot.T_root_eef)
    base = controller.environment(snapshot, payload["attachment"])
    payload, refinement = refine_payload(robot, snapshot, base, payload,
        config_path=controller.config_path, directory=controller.diagnostic_directory)
    controller.log.record("refinement", refinement)
    if not len(payload["cluster_points"]):
        return dict(status="not_executed", reason="held_payload_association_unverified")
    return _clear_with_payload(controller, snapshot, frame, box, depth, payload, base)


def _clear_with_payload(controller, snapshot, frame, box, depth, payload, base):
    robot = controller.robot
    state = planning_snapshot(robot, snapshot, "close")
    attachment = payload["attachment"]
    environment = PlanningGeometry(robot, state, without(base.pointcloud, payload["cluster_points"]),
        [], point_radius=base.point_radius, attachment=attachment).derive(attachment)
    camera_from_root = np.linalg.inv(frame.T_world_camera) @ snapshot.T_world_root
    q = state.configuration.configuration
    mp = robot.motion_planning
    eef = mp.eefk(q[None])[0]
    object_pose = eef @ attachment["T_eef_object"]
    balls = attachment["spheres"].copy()
    balls[:, :3] = balls[:, :3] @ object_pose[:3, :3].T + object_pose[:3, 3]
    def coverage(arm_balls, load):
        return occlusion_fraction(np.vstack((arm_balls, load)), camera_from_root, frame, box, depth)
    initial = coverage(mp.fk(q[None])[0], balls)
    if initial <= .02:
        return dict(status="not_executed", reason="fixed_camera_region_already_clear")
    # Keep gravity-relative height constant on lateral shifts, with slightly
    # elevated alternatives when the current support or a lip blocks the track.
    up = snapshot.T_world_root[2, :3]
    lateral = camera_from_root[0, :3].copy()
    lateral -= up * (lateral @ up)
    if np.linalg.norm(lateral) < .05:
        lateral = np.cross(up, camera_from_root[2, :3])
    lateral /= np.linalg.norm(lateral)
    width_m = (box[2] - box[0]) * depth / frame.K[0, 0]
    directions = []
    for sign in (-1, 1):
        for lift in (0., .35, .75):
            directions.append(sign*lateral + lift*up)
    directions.append(up)
    directions = np.asarray(directions)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    distances = np.unique(np.clip(width_m*np.array([.45, .75, 1., 1.35, 1.75]), .045, .30))
    offsets = (distances[:, None, None] * directions[None]).reshape(-1, 3)
    steps = int(np.ceil(distances.max() / controller.motion_settings["track_spacing_m"]))
    goals = np.tile(eef, (len(offsets), steps, 1, 1))
    goals[:, :, :3, 3] += offsets[:, None, :] * np.linspace(1/steps, 1., steps)[None, :, None]
    result = mp.ik_track(goals, np.repeat(q[None], len(goals), axis=0),
                         context=environment.context, num_retries=1)
    candidates = []
    for (index, _), path in zip(result.valid_indices, result.valid_trajectories):
        end = mp.eefk(path[-1:])[0]
        shift = end[:3, 3] - eef[:3, 3]
        moved = balls.copy()
        moved[:, :3] += shift
        fraction = coverage(mp.fk(path[-1:])[0], moved)
        if fraction <= .02:
            candidates.append((np.linalg.norm(shift), fraction, int(index), path, end))
    diagnostics = dict(source_observation_id=snapshot.observation_id, target_box=box.tolist(),
        target_depth_m=depth, initial_occlusion=initial, tested_offsets=len(offsets),
        valid_tracks=len(result.valid_indices), clear_endpoints=len(candidates))
    if not candidates:
        controller.log.record("planning", diagnostics)
        return dict(status="not_executed", reason="no_clear_fixed_camera_track")
    length, fraction, index, path, end = min(candidates, key=lambda item: item[:3])
    track_rotations = mp.eefk(path)[:, :3, :3]
    cosine = (np.einsum("nij,ij->n", track_rotations, eef[:3, :3]) - 1) / 2
    drift_deg = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).max())
    if drift_deg > 2.:
        return dict(status="not_executed", reason="fixed_attitude_track_unverified")
    diagnostics.update(max_angular_error_deg=drift_deg, translation_m=length, shift_root=offsets[index].tolist(), final_occlusion=fraction)
    controller.log.record("planning", diagnostics)
    commands, phases = command_trajectory(robot, controller.observation, [("clear_view", path, 0., 0)],
        speed=min(.28, controller.motion_settings["joint_speed_rad_s"]), control_dt=controller.control_dt)
    outcome = controller.execute_trajectory(commands, phases, final_joints=path[-1], final_eef=end)
    if outcome["status"] == "completed":
        final = controller.capture_views()
        scene = controller.environment(final).pointcloud
        relative = (payload["cluster_points"] - eef[:3, 3]) @ eef[:3, :3]
        predicted = relative @ final.T_root_eef[:3, :3].T + final.T_root_eef[:3, 3]
        median = float(np.median(cKDTree(scene).query(predicted)[0]))
        controller.log.record("payload_after_motion", dict(median_depth_residual_m=median,
                              observation_id=final.observation_id))
        if median > .025:
            return dict(status="partial", reason="payload_unconfirmed_after_view")
    return outcome
