"""Pinch a protruding knob, pull along its front normal, release and withdraw."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation

from ._motion import compile_segments, planning_snapshot
from .slide_geometry import _face_axis, _hint_points


def _geometry(snapshot, cloud, request):
    up = snapshot.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
    face = _hint_points(snapshot, cloud, request.face_hints)
    knob = _hint_points(snapshot, cloud, request.knob_hints)
    side = _face_axis(face, up)
    out = np.cross(up, side)
    if np.median(knob @ out) < np.median(face @ out):
        out = -out
    plane = np.median(face @ out)
    knob = knob[knob @ out > plane + .004]
    if len(knob) < 8:
        raise ValueError('insufficient_projecting_knob_depth')
    basis = np.stack((out, side, up))
    low, high = np.quantile(knob @ basis.T, [.03, .97], axis=0)
    center = ((high + low) / 2) @ basis
    return up, out, side, center, knob, high-low, plane


def _poses(center, up, out, side):
    # Knob with a rear shoulder: pinch transverse to front normal. Free-object
    # lifting candidates need not seat the pads behind the head for axial pull.
    for elevation in (0, 20, 40, 60):
        for yaw in (0, -20, 20, -40, 40):
            inward = Rotation.from_rotvec(up * np.radians(yaw)).apply(-out)
            z = inward * np.cos(np.radians(elevation)) - up * np.sin(np.radians(elevation))
            x = np.cross(inward, up)
            basis = np.column_stack((x, np.cross(z, x), z))
            for roll in (0, 180, 30, -30, 150, 210, 90, 270):
                pose = np.eye(4)
                pose[:3, :3] = basis @ Rotation.from_rotvec([0., 0., np.radians(roll)]).as_matrix()
                pose[:3, 3] = center
                yield pose


def _track(mp, start, pose, delta, spacing, context, rejected, phase):
    count = max(2, int(np.ceil(np.linalg.norm(delta) / spacing)))
    poses = np.repeat(pose[None], count, axis=0)
    poses[:, :3, 3] += np.linspace(0, 1, count + 1)[1:, None] * delta
    answer = mp.ik_track(poses[None], start, num_retries=1, context=context)
    if len(answer.valid_indices):
        return answer.trajectories[tuple(answer.valid_indices[0])]
    rejected[phase + ":" + str(answer.failure_reasons.flat[0])] += 1
    return None


def pull_drawer_by_knob(controller, request):
    if controller.memory.state.get("held"):
        return dict(status="not_executed", reason="empty_gripper_required")
    snap = controller.capture_views()
    env = controller.environment(snap)
    cloud = env.pointcloud
    up, out, side, center, knob, size, plane = _geometry(snap, cloud, request)
    offset = cloud - center
    # The contact exception covers only the small projecting knob, in front
    # of its panel. The cabinet and tabletop remain in the approach context.
    is_knob = ((cloud @ out > plane+.002) & (abs(offset@side) < size[1]/2+.005)
               & (abs(offset@up) < size[2]/2+.005) & (abs(offset@out) < size[0]/2+.007))
    robot = controller.robot
    mp = robot.motion_planning
    static = mp.prepare_context(pointcloud=cloud[~is_knob], point_radius=env.point_radius)
    q = planning_snapshot(robot, snap, "open").joints
    profile = robot.get_parameters()
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    finger_indices = [robot.joint_names.index(name) for name in fingers]
    opened = {name: float(q[idx]) for name, idx in zip(fingers, finger_indices)}
    spacing = controller.motion_settings['track_spacing_m']
    # Vary seating depth across the observed head: a front-biased pinch
    # keeps fingertips clear of the panel even on short-stemmed knobs.
    poses = np.array([pose for bias in (0., .25, .42)
                      for pose in _poses(center + bias*size[0]*out, up, out, side)])
    solutions = mp.ik(poses, gripper=opened, reference_joints=q, num_retries=4, context=static)
    diag = dict(center_root_m=center.tolist(), outward_root=out.tolist(), knob_extent_m=size.tolist(),
                knob_points=len(knob), contact_ik=len(solutions.valid_indices))
    controller.log.record('drawer_geometry', diag)
    if not mp.validate_observed_motion(snap.joints, q, context=env.context):
        return dict(status="not_executed", reason="initial_opening_blocked", **diag)
    # Prefer straight frontal grips with a short connection from the current arm posture.
    order = sorted(range(len(solutions.valid_indices)), key=lambda i:
        (1 + np.dot(poses[solutions.valid_indices[i,0], :3, 2], out)) * 4
        + .25 * np.linalg.norm(solutions.valid_solutions[i] - q))
    rejected = Counter()
    for i in order:
        index = solutions.valid_indices[i,0]
        pose = poses[index]
        contact = solutions.valid_solutions[i]
        approach_delta = -.065 * pose[:3,2]
        back = _track(mp, contact, pose, approach_delta, spacing, static, rejected, "approach")
        if back is None:
            rejected['approach'] += 1
            continue
        # Modest stroke for a compact drawer. Further travel can be requested
        # from a freshly observed front when the first stroke exposes too little.
        delta = .105 * out
        held = contact.copy()
        measured_width = np.ptp((knob-center) @ pose[:3,0])
        held[finger_indices] = np.minimum(contact[finger_indices], measured_width/2)
        pull = _track(mp, held, pose, delta, spacing, static, rejected, "pull")
        if pull is None:
            rejected['pull'] += 1
            continue
        released = pull[-1].copy()
        released[finger_indices] = contact[finger_indices]
        end_pose = pose.copy()
        end_pose[:3,3] += delta
        retreat = _track(mp, released, end_pose, .060*out+.035*up, spacing, static, rejected, "retreat")
        if retreat is None:
            rejected['retreat'] += 1
            continue
        transit = mp.plan_trajectory(q, back[-1:], context=env.context, lock_joints=fingers,
                                     time_limit=1, config_path=controller.config_path)
        if not len(transit.trajectories):
            rejected['transit'] += 1
            continue
        segments = [('open', q[None], 1., 8), ('transit', transit.trajectories[0], 1., 0),
                    ('approach', back[::-1], 1., 2), ('grip', [], 0., 22),
                    ('axial_pull', pull, 0., 6), ('release', [], 1., 18),
                    ('withdraw', retreat, 1., 0)]
        controller.log.record('drawer_plan', dict(**diag, approach=pose[:3,2].tolist(),
                              pull_m=float(np.linalg.norm(delta)), rejected=dict(rejected)))
        commands, phases = compile_segments(controller, segments, speed_scale=.75)
        return controller.execute_trajectory(commands, phases, final_joints=retreat[-1],
                                              final_eef=mp.eefk(retreat[-1:])[0])
    return dict(status="not_executed", reason="no_connected_knob_pull", **diag, rejected=dict(rejected))
