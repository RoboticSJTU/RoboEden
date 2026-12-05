"""Validated public robot metadata; no native backend or GPU initialization."""
import hashlib
import json
from pathlib import Path

from .cameras import load_cameras
from .config import default_configs, local_path


def load_parameters(robot_configs=None, robot_id=None, *, camera_config=None):
    if robot_id is None:
        from .selection import load_selection
        selected=load_selection()
        robot_id=selected.robot_id
        if robot_configs is None:robot_configs=selected.robot_configs
    root = Path(robot_configs if robot_configs is not None else default_configs()).expanduser().resolve()
    if not isinstance(robot_id, str) or not robot_id or Path(robot_id).name != robot_id or robot_id in ('.', '..'):
        raise ValueError('robot_id must be a directory name')
    directory = root / robot_id
    profile_path = directory / 'robot_config.json'
    profile = json.loads(profile_path.read_bytes())
    if profile.get('robot_id') != robot_id:
        raise ValueError('Robot profile identity mismatch')
    if camera_config is not None:
        profile['cameras'] = str(camera_config)
    cameras, initial, fingers = load_cameras(profile, directory, robot_id)
    camera_path = local_path(profile['cameras'], directory)
    calibration = json.loads(camera_path.read_bytes())
    gripper_path = local_path(profile['graspgenx_config'], directory)
    gripper = json.loads(gripper_path.read_bytes())
    for key in ('open', 'close'):
        if set(gripper[key]) != set(fingers):
            raise ValueError('Gripper endpoints must cover all gripper joints')
    from .joint_coupling import JointCoupling
    coupling=JointCoupling(local_path(profile['source_urdf'],directory))
    planning_fingers=[n for n in fingers if n in coupling.independent_names]
    sources = [profile_path, camera_path, gripper_path]
    fingerprint = hashlib.sha256(b''.join(hashlib.sha256(p.read_bytes()).digest() for p in sources)).hexdigest()
    return dict(schema_version=1, robot_id=robot_id, root_link=profile['root_link'],
        end_effector=profile['end_effector'], gripper_root_link=profile['gripper_root_link'],
        arm_joint_names=list(calibration['arm_joint_names']), gripper_joint_names=list(fingers),
        planning_gripper_joint_names=planning_fingers,
        reference_joint_positions=calibration['reference_joint_positions'],
        initial_robot_base_pose_world=initial.tolist(),
        gripper={key: gripper[key] for key in ('open', 'close', 'sweep')},
        cameras={name: dict(parent_link=c.parent_link, width=c.width, height=c.height,
            K=c.K.tolist(), T_parent_camera=c.T_parent_camera.tolist(),
            pixel_center_offset=c.pixel_center_offset, depth_range_m=c.depth_range_m,
            depth_kind='optical_z', invalid_depth=0.0) for name, c in cameras.items()},
        configuration_fingerprint=fingerprint)
