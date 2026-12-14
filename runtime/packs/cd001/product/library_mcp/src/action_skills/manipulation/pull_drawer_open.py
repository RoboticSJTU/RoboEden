"""Pull a straight, horizontally sliding drawer by its protruding knob."""

import numpy as np
from roboeden_action_tools.box_perception import box_points, geometry_masks
from roboeden_action_tools.geometry import PlanningGeometry
from roboeden_action_tools.grasp_planning import plan_grasp
from roboeden_action_tools.motion import translation_tracks
from ._motion import compile_segments, planning_snapshot
from .grasp_with_vertical_lift import _grasp_settings


def drawer_geometry(snapshot, environment, request):
    """Infer a vertical front plane from the knob's measured neighborhood."""
    cloud = environment.pointcloud
    hints = {hint.camera_id: hint.bbox_xyxy for hint in request.target_hints}
    rows, eligible = box_points(snapshot, cloud, hints)
    if len(rows) < 8:
        raise ValueError("insufficient_knob_depth")
    origin = np.median(cloud[rows], axis=0)
    up = snapshot.T_world_root[2, :3]
    local = cloud[np.linalg.norm(cloud - origin, axis=1) < .095] - origin
    if len(local) < 30:
        raise ValueError("insufficient_drawer_front_depth")
    # Horizontal normal candidates fit both rotated and axis-aligned fronts.
    seed = np.eye(3)[np.argmin(abs(up))]
    first = np.cross(up, seed)
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    angles = np.linspace(0., np.pi, 180, endpoint=False)
    candidates = np.cos(angles[:, None]) * first + np.sin(angles[:, None]) * second
    best = None
    for direction in candidates:
        projection = local @ direction
        counts, edges = np.histogram(projection, bins=np.arange(-.1, .104, .004))
        idx = counts.argmax()
        center = (edges[idx] + edges[idx + 1]) / 2
        inliers = np.abs(projection - center) < .0035
        if best is None or np.count_nonzero(inliers) > best[0]:
            best = (np.count_nonzero(inliers), direction, inliers)
    _, normal, inliers = best
    front = np.mean(local[inliers], axis=0) + origin
    if (origin - front) @ normal < 0:
        normal = -normal
    distance = (cloud - front) @ normal
    knob = rows[distance[rows] > .005]
    if len(knob) < 8:
        raise ValueError("no_protruding_knob_depth")
    knob_center = np.median(cloud[knob], axis=0)
    lateral = np.cross(normal, up)
    return dict(center=knob_center, normal=normal, up=up, lateral=lateral, distance=distance,
                knob=knob, masks=geometry_masks(snapshot, cloud, knob, eligible), front=front)


def straight_track(mp, start, direction, distance, spacing, context):
    start_pose = mp.eefk(start[None])[0]
    targets = translation_tracks(start_pose, direction[None], distance, int(np.ceil(distance / spacing)))
    result = mp.ik_track(targets, start[None], context=context, num_retries=4)
    return result.valid_trajectories[0] if len(result.valid_indices) else None


def closing_tracks(mp, approaches, normal, spacing, approach_m, moving_context, released_context):
    """Filter whole connected branches before committing to a knob grasp."""
    contacts = np.stack([path[-1] for path in approaches])
    poses = mp.eefk(contacts)
    steps = int(np.ceil(.118 / spacing))
    targets = np.stack([translation_tracks(p, -normal[None], .118, steps)[0] for p in poses])
    pushed = mp.ik_track(targets, contacts, context=moving_context,
                         num_retries=1)
    pushes = {int(index): path for (index, _), path in zip(pushed.valid_indices, pushed.valid_trajectories)}
    report = dict(branches=len(contacts), pushes=len(pushes))
    report["push_failures"] = dict(zip(*np.unique(pushed.failure_reasons, return_counts=True)))
    report["push_failures"] = {str(k): int(v) for k, v in report["push_failures"].items()}
    if not pushes:
        return {}, report
    indices = list(pushes)
    ends = np.stack([pushes[i][-1] for i in indices])
    pregrasps = mp.eefk(np.stack([approaches[i][0] for i in indices]))
    outward = pregrasps[:, :3, 3] - poses[indices, :3, 3]
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    steps = int(np.ceil(approach_m / spacing))
    targets = np.stack([translation_tracks(pose, ray[None], approach_m, steps)[0]
                        for pose, ray in zip(mp.eefk(ends), outward)])
    retreated = mp.ik_track(targets, ends, context=released_context,
                            num_retries=1)
    connected = {indices[j]: (pushes[indices[j]], path) for (j, _), path in
                 zip(retreated.valid_indices, retreated.valid_trajectories)}
    report["retreats"] = len(connected)
    return connected, report


def closing_grasps(geometry, gripper):
    """Present the fingers from outside the drawer throughout inward travel."""
    normal, lateral, up = (geometry[key] for key in ("normal", "lateral", "up"))
    sweep = gripper["sweep"]
    pad_center = np.array(sweep["offset_open"], dtype=float)
    pad_center[2] += (sweep["extents_open"][2] - sweep["extents_open"][1]) / 2
    poses, scores, sources = [], [], []
    for pitch in np.deg2rad([0., 15., 30., -15.]):
        z = -normal * np.cos(pitch) - up * np.sin(pitch)
        for roll in np.arange(8) * np.pi / 4:
            x = lateral * np.cos(roll) + np.cross(z, lateral) * np.sin(roll)
            rotation = np.column_stack((x, np.cross(z, x), z))
            for inset in (0., .004, -.004):
                pose = np.eye(4)
                pose[:3, :3] = rotation
                pose[:3, 3] = geometry["center"] - normal * inset - rotation @ pad_center
                poses.append(pose)
                scores.append(1. - abs(pitch) * .1 - abs(inset) * 4)
                sources.append(dict(camera_id="knob_front", index=len(sources)))
    return np.stack(poses), np.array(scores), sources


def pull_drawer_open(controller, request):
    """Plan transit, pinch, rail travel, release and withdrawal in one primary call."""
    return _slide_drawer(controller, request, closing=False)


def push_drawer_closed(controller, request):
    """Push the protruding knob inward along its rail and withdraw outside the front."""
    return _slide_drawer(controller, request, closing=True)


def _slide_drawer(controller, request, *, closing):
    controller.set_phase("drawer_geometry")
    robot = controller.robot
    snapshot = controller.capture_views()
    environment = controller.environment(snapshot)
    cloud = environment.pointcloud
    geometry = drawer_geometry(snapshot, environment, request)
    knob = cloud[geometry["knob"]]
    normal = geometry["normal"]
    offset = cloud - geometry["center"]
    along = geometry["distance"]
    # Local dimensional prior for small tabletop drawers, in the observed front frame.
    # Points in the moving face and knob leave their original locations upon pull.
    moving = ((abs(offset @ geometry["lateral"]) < .102)
              & (abs(offset @ geometry["up"]) < .044) & (along > -.006) & (along < .05))
    if closing:
        # While closing, the open tray and its contents translate with the front.
        # Remove the protruding section up to the housing mouth; the housing
        # sides, top, other drawers, and exterior obstacles remain stationary.
        within_tray = ((abs(offset @ geometry["lateral"]) < .102)
                       & ((offset @ geometry["up"]) > -.049)
                       & ((offset @ geometry["up"]) < .040)
                       & (along < .006) & (along > -.118))
        moving |= within_tray
    # The rail confines the drawer to a straight extrusion. Check exterior obstacles
    # in the swept central face area while allowing the sliding shell's edge contacts.
    sweep = ((abs(offset @ geometry["lateral"]) < .095)
             & (abs(offset @ geometry["up"]) < .038)
             & (along > .005) & (along < .118) & ~moving)
    if not closing and sweep.any():
        return dict(status="not_executed", reason="drawer_sweep_obstructed",
                    point_count=int(sweep.sum()))
    controller.log.record("drawer_geometry", dict(
        source_observation_id=snapshot.observation_id, knob_points=len(knob),
        knob_center=geometry["center"].tolist(), front_normal=normal.tolist(),
        moving_points=int(moving.sum()), blocked_points=int(sweep.sum())))
    state = planning_snapshot(robot, snapshot, "open")
    opened = state.configuration.configuration
    mp = robot.motion_planning
    if not mp.validate_observed_motion(snapshot.joints, opened, context=environment.context):
        return dict(status="not_executed", reason="no_opening_connection")
    settings = _grasp_settings(controller, request)
    settings.update(lift_m=0., grasp_orientation_weight=0.)
    controller.set_phase("knob_grasp_planning")
    spacing = controller.motion_settings["track_spacing_m"]
    moving_scene = PlanningGeometry(robot, snapshot, cloud[~moving], [],
                                    point_radius=environment.point_radius)
    travel = -normal if closing else normal
    shifted_cloud = np.vstack((cloud[~moving], cloud[moving] + travel * .118))
    released_scene = PlanningGeometry(robot, snapshot, shifted_cloud, [],
                                      point_radius=environment.point_radius)
    continuation = None
    if closing:
        def continuation(approaches):
            return closing_tracks(mp, approaches, normal, spacing, settings["approach_m"],
                                  moving_scene.context, released_scene.context)
    solution, details = plan_grasp(robot, controller.generator, snapshot, geometry["masks"],
        settings=settings, environment=environment, planning_state=state, object_points=knob,
        continuation=continuation,
        geometric_candidates=closing_grasps(geometry, robot.get_parameters()["gripper"]) if closing else None,
        timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning", details)
    if solution is None:
        return dict(status="not_executed", reason="no_connected_knob_grasp")
    approach = solution["approach"]
    if closing:
        pull, retreat = solution["continuation"]
    else:
        pull = straight_track(mp, approach[-1], travel, .118, spacing, moving_scene.context)
        if pull is None:
            return dict(status="not_executed", reason="no_connected_pull_track")
        start_eef, contact_eef = mp.eefk(approach[[0, -1]])
        outward = start_eef[:3, 3] - contact_eef[:3, 3]
        outward /= np.linalg.norm(outward)
        retreat = straight_track(mp, pull[-1], outward, settings["approach_m"], spacing,
                                 released_scene.context)
        if retreat is None:
            return dict(status="not_executed", reason="no_open_finger_retreat")
    commands, phases = compile_segments(controller, [
        ("open", opened[None], 1., 10), ("transit", solution["transit"], 1., 0),
        ("approach", approach, 1., 0), ("close", [], 0., 30),
        ("push" if closing else "pull", pull, 0., 10), ("release", [], 1., 20), ("withdraw", retreat, 1., 0),
    ])
    return controller.execute_trajectory(commands, phases, gripper_phase="release",
        final_joints=retreat[-1], final_eef=mp.eefk(retreat[-1:])[0])
