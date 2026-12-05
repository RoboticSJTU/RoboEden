"""Shared robot, camera and scene declarations for all bridge backends."""
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from robot_interface.control import GripperPositionMap
from roboeden_sapien import ArticulationConfig, CameraConfig, ObjectConfig, SceneConfig, SceneDefinition


@dataclass
class RobotSetup:
    data: dict
    arm_names: tuple
    finger_names: tuple
    gripper_map: GripperPositionMap
    joint_names: tuple
    limits: np.ndarray
    initial_positions: np.ndarray
    efforts: dict
    definition: SceneDefinition


def prepare_scene(config, extra_definition=None):
    """Parse/validate once and construct identical declarations for each backend."""
    root = Path(config.robot_dir).expanduser().resolve()
    profile_path = root / 'robot_config.json'
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
    camera_path = (root / (config.camera_config if config.camera_config is not None else profile.get('cameras', 'cameras.json'))).resolve()
    if not camera_path.is_relative_to(root):
        raise ValueError('Camera configuration must be inside robot_dir')
    data = json.loads(camera_path.read_text())
    from roboeden_robot.cameras import depth_ranges
    data['camera_depth_ranges_m'] = depth_ranges(profile, [entry['name'] for entry in data['cameras']])
    tree = ET.parse(root / 'robot.urdf')
    for mesh in tree.iter('mesh'):
        path = (root / mesh.get('filename')).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('All robot meshes must exist inside robot_dir: ' + str(path))
    arm = tuple(data['arm_joint_names'])
    fingers = tuple(data['gripper_joint_names'])
    if not arm or not fingers or len(set(arm + fingers)) != len(arm + fingers):
        raise ValueError('Arm and gripper joints must be nonempty, disjoint and unique')
    if 'gripper_closed_positions' in data and 'gripper_open_positions' in data:
        closed, opened = data['gripper_closed_positions'], data['gripper_open_positions']
    elif 'gripper_closed_positions' in data or 'gripper_open_positions' in data:
        raise ValueError('Camera configuration must provide both gripper endpoints or neither')
    else:
        profile = json.loads((root / 'robot_config.json').read_text())
        descriptor = json.loads((root / profile['graspgenx_config']).read_text())
        if set(descriptor['open']) != set(fingers) or set(descriptor['close']) != set(fingers):
            raise ValueError('Published gripper endpoints must cover the configured finger joints')
        closed = [descriptor['close'][name] for name in fingers]
        opened = [descriptor['open'][name] for name in fingers]
    gripper_map = GripperPositionMap(closed, opened)
    if len(gripper_map.closed) != len(fingers):
        raise ValueError('Gripper endpoints must match gripper_joint_names')
    joints = [j for j in tree.getroot().findall('joint') if j.get('type') != 'fixed']
    if config.gripper_close_force_n is not None and any(
            j.get('type') != 'prismatic' for j in joints if j.get('name') in fingers):
        raise ValueError('Constant gripper force in newtons requires prismatic finger joints')
    from roboeden_robot.joint_coupling import JointCoupling
    coupling=JointCoupling(tree.getroot())
    coupling.expand(data['reference_joint_positions'])
    for endpoint in (gripper_map.closed,gripper_map.opened):
        state=dict(data['reference_joint_positions']);state.update(zip(fingers,endpoint));coupling.expand(state)
    names = tuple(j.get('name') for j in joints)
    if len(set(names)) != len(names) or set(names) != set(arm + fingers):
        raise ValueError('Configured joint names must cover all movable URDF joints exactly')
    limits = np.asarray([[float(j.find('limit').get('lower')), float(j.find('limit').get('upper'))] for j in joints])
    if set(data['reference_joint_positions']) != set(names):
        raise ValueError('Reference positions must specify every movable joint exactly')
    q0 = np.asarray([data['reference_joint_positions'][n] for n in names], dtype=float)
    if not np.isfinite(limits).all() or not np.isfinite(q0).all() or np.any(limits[:, 0] > limits[:, 1]) or np.any(q0 < limits[:, 0]) or np.any(q0 > limits[:, 1]):
        raise ValueError('Initial joint positions exceed limits')
    finger_limits = limits[[names.index(name) for name in fingers]]
    for endpoint in (gripper_map.closed, gripper_map.opened):
        if np.any(endpoint < finger_limits[:, 0] - 1e-7) or np.any(endpoint > finger_limits[:, 1] + 1e-7):
            raise ValueError('Calibrated gripper endpoints exceed joint limits')
    links = {entry.get('name') for entry in tree.getroot().findall('link')}
    if data['base_link'] not in links:
        raise ValueError('Configured base link does not exist')
    efforts = {j.get('name'): float(j.find('limit').get('effort')) for j in joints}
    if any(not np.isfinite(v) or v <= 0 for v in efforts.values()):
        raise ValueError('Movable joints require positive URDF effort')
    entries = data['cameras']
    cameras = {entry['name']: entry for entry in entries}
    if not entries or len(cameras) != len(entries):
        raise ValueError('Camera configuration requires unique names')
    selection = config.cameras if config.cameras is not None else tuple(cameras)
    camera_configs = []
    for name in selection:
        if name not in cameras:
            raise ValueError('Unknown camera: ' + name)
        entry = cameras[name]
        intr = entry['intrinsics']
        if intr.get('distortion_model', 'none') != 'none':
            raise ValueError('Only undistorted pinhole cameras are supported')
        width, height = config.image_width or intr['width'], config.image_height or intr['height']
        k = np.asarray(intr['K'], dtype=float).copy()
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError('Invalid camera intrinsic matrix')
        k[0] *= width / intr['width']
        k[1] *= height / intr['height']
        offset=float(intr.get('pixel_center_offset',.5))
        if not np.isfinite(offset) or not 0<=offset<=1:raise ValueError('Invalid pixel center offset')
        # SAPIEN samples raster pixel centres at +0.5. Preserve the selected
        # optical image convention by translating only renderer principal points.
        k[0,2]+=.5-offset;k[1,2]+=.5-offset
        parent = None if entry['parent_link'] == 'world' else ('robot', entry['parent_link'])
        if parent is not None and parent[1] not in links:
            raise ValueError('Configured camera parent link does not exist')
        camera_configs.append(CameraConfig(name=name, width=width, height=height, K=k.tolist(),
            parent=parent, T_parent_camera=entry['extrinsics']['T_parent_camera'], near=config.near, far=config.far))
    scene_config = extra_definition.config if extra_definition is not None else SceneConfig()
    scene_config = scene_config.model_copy(update={'physics_hz': config.physics_freq})
    collision_meshes = {}
    for link, paths in profile.get('simulation_collision_meshes', {}).items():
        collision_meshes[link] = []
        for value in paths:
            path = Path(value)
            resolved = (root / path).resolve(strict=True)
            if path.is_absolute() or not resolved.is_relative_to(root):
                raise ValueError('Simulation collision meshes must be robot-package-relative files')
            collision_meshes[link].append(str(resolved))
    definition = SceneDefinition(config=scene_config,
        articulations=[ArticulationConfig(name='robot', urdf_path=str(root / 'robot.urdf'),
            T_world_root=data['initial_robot_base_pose_world'], initial_joints=data['reference_joint_positions'],
            collision_meshes=collision_meshes)],
        cameras=camera_configs)
    if config.default_scene:
        base=np.asarray(data['initial_robot_base_pose_world'],float)
        table=base.copy();table[:3,3]=(base@np.array([.4,0,-.025,1]))[:3]
        definition.objects.append(ObjectConfig(name='table', body_type='static', half_size=(.45,.45,.025),
            T_world_object=table.tolist(), color=(.45,.38,.3)))
        for index, color in enumerate(((.8,.1,.1),(.1,.7,.2),(.1,.3,.9))):
            pose=base.copy();pose[:3,3]=(base@np.array([.3+index*.13,0,.03,1]))[:3]
            definition.objects.append(ObjectConfig(name='cube_'+str(index), half_size=(.03,)*3,
                density=1000, T_world_object=pose.tolist(), color=color))
    if extra_definition is not None:
        definition.objects.extend(extra_definition.objects)
        definition.articulations.extend(extra_definition.articulations)
        definition.cameras.extend(extra_definition.cameras)
    definition = SceneDefinition.model_validate(definition.model_dump())
    return RobotSetup(data, arm, fingers, gripper_map, names, limits, q0, efforts, definition)
