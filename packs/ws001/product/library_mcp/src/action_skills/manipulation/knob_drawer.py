"""Plan an integrated pinch, guided drawer pull, release and straight withdrawal."""

import numpy as np

from ._drawer import plan_drawer
from ._motion import compile_segments, planning_snapshot
from .slide_geometry import _face_axis, _hint_points


def drawer_geometry(snapshot, cloud, request):
    up = snapshot.T_world_root[:3, :3].T @ [0., 0., 1.]
    front = _hint_points(snapshot, cloud, request.front_hints)
    knob = _hint_points(snapshot, cloud, request.knob_hints)
    side = _face_axis(front, up)
    out = np.cross(side, up)
    origin = np.median(front, axis=0)
    if np.median((knob - origin) @ out) < 0:
        out = -out
    # Use only the protruding material. The middle of its silhouette estimates
    # the closed-finger contact center; front depth approximates the near cap.
    depth = (knob - origin) @ out
    knob = knob[(depth > .007) & (depth < .05)]
    if len(knob) < 8:
        raise ValueError("insufficient_protruding_knob_depth")
    basis = np.stack((out, side, up))
    low, high = np.quantile(knob @ basis.T, [.02, .98], axis=0)
    center = (low + high) / 2
    center[0] = high[0] - .009
    center = center @ basis
    return center, out, side, up, origin


def poses(pose, offset, spacing):
    n = max(1, int(np.ceil(np.linalg.norm(offset) / spacing)))
    targets = np.tile(pose, (n, 1, 1))
    targets[:, :3, 3] += np.linspace(0., 1., n + 1)[1:, None] * offset
    return targets


def finger_dict(robot, q):
    profile = robot.get_parameters()
    names = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    return {name: float(q[robot.joint_names.index(name)]) for name in names}


def open_knob_drawer(controller, request):
    if controller.memory.state.get("held"):
        return dict(status="not_executed", reason="empty_hand_required")
    return plan_drawer(controller, request, _plan_knob, "no_connected_knob_pull")


def _plan_knob(controller, request, snapshot, env, mp):
    robot = controller.robot
    cloud = env.pointcloud
    try:
        center, out, side, up, front = drawer_geometry(snapshot, cloud, request)
    except ValueError as error:
        return dict(status="not_executed", reason=str(error))
    controller.log.record("drawer_geometry", dict(center=center.tolist(), out=out.tolist(),
                          side=side.tolist(), up=up.tolist(), source=snapshot.observation_id))
    relative = cloud - center
    # Associate the connected protrusion in the fused collision cloud. A current
    # RGB silhouette can cover only the near half of a rounded handle, while
    # the remaining cameras and the voxel grid contribute its other side.
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components

    neighborhood = (np.linalg.norm(relative, axis=1) < .050) & ((cloud - front) @ out > .006)
    rows = np.flatnonzero(neighborhood)
    if not len(rows):
        return dict(status="not_executed", reason="no_fused_knob_geometry")
    tree = cKDTree(cloud[rows])
    graph = tree.sparse_distance_matrix(tree, .012, output_type="coo_matrix")
    _, labels = connected_components(graph, directed=False)
    seed_distance, seed = tree.query(center)
    component = rows[labels == labels[seed]]
    if seed_distance > .016 or np.max(np.ptp(cloud[component], axis=0)) > .055:
        return dict(status="not_executed", reason="ambiguous_protruding_knob")
    exposed = np.zeros(len(cloud), dtype=bool)
    exposed[component] = True
    controller.log.record("knob_component", dict(point_count=len(component),
                          limits_relative_root_m=[relative[component].min(axis=0).tolist(),
                                                  relative[component].max(axis=0).tolist()]))
    contact = mp.prepare_context(pointcloud=cloud[~exposed], point_radius=env.point_radius)
    # The moving panel stays behind the fingertips throughout the straight pull.
    # Include its observed front surface at full extension during withdrawal.
    panel = ((abs((cloud - front) @ out) < .004) & (abs(relative @ side) < .100)
             & (relative @ up > -.045) & (relative @ up < .031))
    travel = .112
    front_open = cloud[panel] + travel * out
    after = mp.prepare_context(pointcloud=np.vstack((cloud[~exposed], front_open)),
                               point_radius=env.point_radius)
    q = planning_snapshot(robot, snapshot, "open").configuration.configuration
    if not mp.validate_observed_motion(snapshot.joints, q, context=env.context):
        return dict(status="not_executed", reason="no_initial_finger_connection")
    fingers = finger_dict(robot, q)
    indices = [robot.joint_names.index(name) for name in fingers]
    candidates = []
    for pitch in (15, 0, 30, 45):
        theta = np.deg2rad(pitch)
        approach = -out * np.cos(theta) - up * np.sin(theta)
        for flip in (1, -1):
            jaw = flip * side
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack((np.cross(jaw, approach), jaw, approach))
            pose[:3, 3] = center
            candidates.append(pose)
    controller.set_phase("knob_contact_planning")
    ik = mp.ik(np.asarray(candidates), gripper=fingers, reference_joints=q, num_retries=24,
               context=contact)
    spacing = controller.motion_settings["track_spacing_m"]
    failures = {}
    def reject(phase):
        failures[phase] = failures.get(phase, 0) + 1

    order = np.argsort(np.linalg.norm(ik.valid_solutions - q, axis=1))
    for i in order:
        grasp = ik.valid_solutions[i]
        pose = candidates[ik.valid_indices[i, 0]]
        pre = mp.ik_track(poses(pose, -.070 * pose[:3, 2], spacing)[None], grasp,
                          num_retries=1, context=contact)
        if not len(pre.valid_indices):
            reject("approach")
            continue
        approach = pre.valid_trajectories[0][::-1]
        pinched = grasp.copy()
        pinched[indices] = .010
        if not mp.validate_observed_motion(grasp, pinched, context=contact):
            if "pinch" not in failures:
                from scipy.spatial import cKDTree
                balls = mp.fk(pinched[None])[0]
                remaining = cloud[~exposed]
                dist, idx = cKDTree(remaining).query(balls[:, :3])
                margin = dist - balls[:, 3] - env.point_radius
                k = np.argsort(margin)[:6]
                controller.log.record("pinch_rejection", dict(
                    pose=pose.tolist(), self_valid=bool(mp.validate(pinched)),
                    point_radius=float(env.point_radius), removed_points=int(exposed.sum()),
                    spheres=balls[k].tolist(), nearest_points=remaining[idx[k]].tolist(),
                    signed_clearance=margin[k].tolist(), front=front.tolist(),
                    open_configuration=grasp.tolist(), pinched_configuration=pinched.tolist()))
            reject("pinch")
            continue
        stroke = poses(pose, travel * out, spacing)
        pull = mp.ik_track(stroke[None], pinched, num_retries=1, context=contact)
        if not len(pull.valid_indices):
            reject("pull")
            continue
        pulled = pull.valid_trajectories[0]
        opened = pulled[-1].copy()
        opened[indices] = q[indices]
        if not mp.validate_observed_motion(pulled[-1], opened, context=after):
            reject("release")
            continue
        retreat = mp.ik_track(poses(stroke[-1], .060 * out + .035 * up, spacing)[None],
                              opened, num_retries=1, context=after)
        if not len(retreat.valid_indices):
            reject("withdraw")
            continue
        path = mp.plan_trajectory(q, approach[:1], context=env.context, lock_joints=tuple(fingers),
                                  time_limit=1.5, config_path=controller.config_path)
        if not len(path.trajectories):
            reject("transit")
            continue
        withdraw = retreat.valid_trajectories[0]
        segments = [("approach", path.trajectories[0], 1., 0),
                    ("align", approach, 1., 4), ("pinch", pinched[None], 0., 18),
                    ("pull", pulled, 0., 5), ("release", opened[None], 1., 15),
                    ("withdraw", withdraw, 1., 0)]
        commands, phases = compile_segments(controller, segments, speed_scale=.65)
        final = withdraw[-1]
        return controller.execute_trajectory(commands, phases, final_joints=final,
                     final_eef=mp.eefk(final[None])[0], gripper_phase="release")
    return dict(status="not_executed", reason="no_connected_knob_pull", contact_solutions=len(order),
                rejected=failures)
