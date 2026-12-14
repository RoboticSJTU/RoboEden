"""Contact, rotate and release a depth-localized protruding round panel control."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from roboeden_action_tools.geometry import PlanningGeometry, without

from ._motion import compile_segments, planning_snapshot
from .place_in_open_container import _boxed_depth
from .pull_sliding_handle import _locate, _track


def _dial_geometry(snapshot, environment, request):
    hints = SimpleNamespace(handle_hint=request.dial_hint, front_hint=request.panel_hint)
    axis, up, _, _, _ = _locate(snapshot, environment, hints)
    tangent = np.cross(axis, up)
    points = _boxed_depth(snapshot, request.dial_hint)
    front = np.quantile(points @ axis, .98)
    face = points[points @ axis >= front - .002]
    if len(face) < 12:
        raise ValueError("dial_face_depth_insufficient")
    projections = np.column_stack((face @ tangent, face @ up))
    lo, hi = np.quantile(projections, [.002, .998], axis=0)
    diameter = hi - lo
    if diameter.min() < .012 or diameter.max() / diameter.min() > 1.4:
        raise ValueError("dial_face_not_circular")
    face_center = front * axis + ((hi + lo) / 2) @ np.stack((tangent, up))
    panel = _boxed_depth(snapshot, request.panel_hint)
    protrusion = front - np.median(panel @ axis)
    if protrusion < .009:
        raise ValueError("dial_has_insufficient_pinch_depth")
    center = face_center - min(.010, protrusion * .45) * axis
    relative = environment.pointcloud - face_center
    axial = relative @ axis
    radial = np.linalg.norm(relative - axial[:, None] * axis, axis=1)
    dial = environment.pointcloud[(radial <= diameter.max()/2 + .005)
                                 & (axial >= -protrusion + .003) & (axial < .004)]
    return axis, up, center, float(diameter.mean()), dial


def turn_rotary_dial(controller, request):
    if controller.memory.state.get("held"):
        return dict(status="not_executed", reason="empty_gripper_required")
    if abs(request.angle_deg) < 3:
        return dict(status="not_executed", reason="dial_rotation_too_small")
    controller.set_phase("dial_localization")
    snapshot = controller.capture_views()
    env = controller.environment(snapshot)
    axis, up, center, diameter, dial = _dial_geometry(snapshot, env, request)
    robot = controller.robot
    mp = robot.motion_planning
    profile = robot.get_parameters()
    sweep = profile["gripper"]["sweep"]
    jaw_travel = sweep["extents_open"][0]
    if not len(dial) or diameter >= jaw_travel - .003:
        return dict(status="not_executed", reason="dial_grip_outside_aperture")
    controller.log.record("dial", dict(center=center.tolist(), axis=axis.tolist(),
        diameter_m=diameter, observed_points=len(dial), angle_deg=request.angle_deg))
    controller.set_phase("dial_planning")
    opened = planning_snapshot(robot, snapshot, "open").configuration.configuration
    if not mp.validate_observed_motion(snapshot.joints, opened, context=env.context):
        return dict(status="not_executed", reason="no_empty_gripper_opening_connection")
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    ids = [robot.joint_names.index(name) for name in fingers]
    open_values = {name: float(opened[i]) for name, i in zip(fingers, ids)}
    closed = np.array([profile["gripper"]["close"][name] for name in fingers])
    contact_values = closed + diameter / jaw_travel * (opened[ids] - closed)
    grip_world = robot.gripper_root_poses(opened[None], T_world_root=snapshot.T_world_root)[0]
    grip_to_eef = np.linalg.inv(grip_world) @ snapshot.T_world_root @ snapshot.T_root_eef
    static = without(env.pointcloud, dial)
    turning = PlanningGeometry(robot, snapshot, static, dial, point_radius=env.point_radius).context
    tangent = np.cross(axis, up)
    spacing = controller.motion_settings["track_spacing_m"]
    poses = []
    # Sample jaw positions around the dial's circular face. Parallel jaws must
    # reach behind its lip without bringing the palm into the fixed panel.
    for roll in np.deg2rad(np.arange(0, 360, 15)):
        jaw_axis = np.cos(roll)*tangent + np.sin(roll)*up
        approach = -axis
        grip = np.eye(4)
        grip[:3,:3] = np.column_stack((jaw_axis, np.cross(approach, jaw_axis), approach))
        grip[:3,3] = center - approach * (sweep["fingertip_depth"] - .007)
        poses.append(grip @ grip_to_eef)
    poses = np.array(poses)
    ik = mp.ik(poses, gripper=open_values, reference_joints=opened, num_retries=16,
               num_solutions=None, context=env.context)
    rejects = dict(contact=len(poses)-len(np.unique(ik.valid_indices[:,0])),
                   approach=0, pinch=0, turn=0, release=0, withdraw=0, transit=0)
    angles = np.linspace(0, np.deg2rad(request.angle_deg),
                         int(np.ceil(abs(request.angle_deg)/4))+1)[1:]
    rotations = Rotation.from_rotvec(angles[:,None] * axis).as_matrix()
    for branch in np.argsort(np.linalg.norm(ik.valid_solutions-opened,axis=1)):
        contact = ik.valid_solutions[branch]
        pose = mp.eefk(contact[None])[0]
        approach = _track(mp, contact, pose, axis, .07, spacing, env.context, [])
        if approach is None:
            rejects["approach"] += 1
            continue
        held = contact.copy()
        held[ids] = contact_values
        if not mp.validate_observed_motion(contact, held, context=turning):
            rejects["pinch"] += 1
            continue
        targets = np.repeat(pose[None], len(angles), axis=0)
        targets[:,:3,:3] = rotations @ pose[:3,:3]
        targets[:,:3,3] = center + rotations @ (pose[:3,3]-center)
        tracked = mp.ik_track(targets[None], held[None], num_retries=3, context=turning)
        if not len(tracked.valid_indices):
            rejects["turn"] += 1
            continue
        turn = tracked.valid_trajectories[0]
        released = turn[-1].copy()
        released[ids] = opened[ids]
        if not mp.validate_observed_motion(turn[-1],released,context=turning):
            rejects["release"] += 1
            continue
        withdraw = _track(mp, released, mp.eefk(released[None])[0],axis,.09,spacing,env.context,[])
        if withdraw is None:
            rejects["withdraw"] += 1
            continue
        transit = mp.plan_trajectory(opened,approach[-1:],context=env.context,lock_joints=fingers,
                                     time_limit=1.,config_path=controller.config_path)
        if not len(transit.trajectories):
            rejects["transit"] += 1
            continue
        commands, phases = compile_segments(controller, [
            ("open",opened[None],1.,10), ("transit",transit.trajectories[0],1.,0),
            ("approach",approach[::-1],1.,0), ("pinch",[],0.,30), ("rotate",turn,0.,12),
            ("release",[],1.,22), ("withdraw",withdraw,1.,0),
        ])
        controller.log.record("planning",dict(rejections=rejects,angle_deg=request.angle_deg))
        return controller.execute_trajectory(commands,phases,gripper_phase="release",
            final_joints=withdraw[-1],final_eef=mp.eefk(withdraw[-1:])[0])
    return dict(status="not_executed", reason="no_connected_dial_turn",rejections=rejects)
