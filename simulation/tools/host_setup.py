"""Explicit deployment inputs for the private host; no scene/robot defaults."""
import importlib.util
import json
import shutil
from pathlib import Path


def load_scene(config_path, output, builder=None):
    """Load SceneDefinition JSON or a trusted private create_scene(config, output) plugin."""
    from roboeden_sapien import SceneDefinition
    config_path = Path(config_path).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if builder is None:
        data = json.loads(config_path.read_text())
        # Resolve before schema validation, which requires existing absolute assets.
        for obj in data.get('objects', []):
            if obj.get('visual_mesh'):
                obj['visual_mesh'] = str((config_path.parent / obj['visual_mesh']).resolve())
            if 'collision_meshes' in obj:
                obj['collision_meshes'] = [str((config_path.parent / p).resolve()) for p in obj['collision_meshes']]
        for art in data.get('articulations', []):
            art['urdf_path'] = str((config_path.parent / art['urdf_path']).resolve())
        result = SceneDefinition.model_validate(data)
    else:
        path = Path(builder).resolve(strict=True)
        spec = importlib.util.spec_from_file_location('private_scene_builder', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.create_scene(config_path, output)
    if not isinstance(result, SceneDefinition):
        raise TypeError('Scene builder must return SceneDefinition')
    if any(item.name == 'robot' for item in [*result.objects, *result.articulations]):
        raise ValueError("'robot' is reserved for the independently supplied robot")
    if result.cameras:
        raise ValueError('Supply observation cameras through --camera-config, not the private scene')
    return result


def prepare_robot(robot_config, camera_config, camera_name, public, initial_joints=None):
    """Copy a self-contained published robot; never mutate the source package."""
    robot_config = Path(robot_config).resolve(strict=True)
    if robot_config.name != 'robot_config.json':
        raise ValueError('--robot-config must identify a published robot_config.json')
    source = robot_config.parent
    profile = json.loads(robot_config.read_text())
    robot_id = profile['robot_id']
    if not isinstance(robot_id, str) or not robot_id or Path(robot_id).name != robot_id or robot_id in ('.', '..'):
        raise ValueError('robot_id must be a single directory name')
    camera = json.loads(Path(camera_config).read_text())
    if camera.get('robot') != robot_id:
        raise ValueError('Camera calibration robot does not match robot_config.json')
    if camera_name not in [entry['name'] for entry in camera['cameras']]:
        raise ValueError('Capture camera is absent from --camera-config')
    if initial_joints is not None:
        camera['reference_joint_positions'] = json.loads(Path(initial_joints).read_text())
    public = Path(public)
    robot_copy = public / 'robots' / robot_id
    if public.resolve().is_relative_to(source):
        raise ValueError('Public output cannot be inside the robot source package')
    # Fail closed rather than exporting an escaping symlink as public robot data.
    for path in source.rglob('*'):
        if path.is_symlink() and not path.resolve().is_relative_to(source):
            raise ValueError('Robot package contains an external symlink: ' + str(path))
    shutil.copytree(source, robot_copy)
    camera_file = robot_copy / 'capture_cameras.json'
    camera_file.write_text(json.dumps(camera, indent=2) + '\n')
    (public / 'robot_cameras.json').write_bytes(camera_file.read_bytes())
    return robot_id, robot_copy


def movable_articulations(scene):
    return [name for name, entry in scene._robots.items()
            if name != 'robot' and entry['robot'].get_active_joints()]


def joint_travel_at_reset(scene, names):
    """Private configuration facts for answering scoped questions, not a clearance test."""
    import math
    import numpy as np

    def configured_bound(x):
        # PhysX can represent an unbounded end with a float32 infinity or FLT_MAX.
        return float(x) if math.isfinite(x) and abs(x) != np.finfo(np.float32).max else None

    facts = {}
    for name in names:
        robot = scene._robots[name]['robot']
        rows = []
        qpos = robot.get_qpos()
        start = 0
        for joint in robot.get_active_joints():
            # Read per joint: do not silently misalign limits on multi-DOF articulations.
            kind = joint.type
            unit = 'm' if kind == 'prismatic' else 'rad' if kind.startswith('revolute') else None
            limits = joint.get_limits()
            row = dict(joint=joint.name, type=kind, unit=unit)
            if unit and joint.dof == 1 and len(limits) == 1:
                row['position_at_reset'] = float(qpos[start])
                # SAPIEN prismatic and revolute joint axes are local +X.
                row['positive_axis_world_at_reset'] = joint.get_global_pose().to_transformation_matrix()[:3, 0].tolist()
                row['configured_limits'] = [configured_bound(x) for x in limits[0]]
            rows.append(row)
            start += joint.dof
        facts[name] = rows
    return facts


def resolve_robot_inputs(*, robot_selection=None, robot_config=None, camera_config=None,
                         camera_name=None, initial_joints=None):
    """Select one profile pointer; derive identity and the primary camera from its data."""
    from roboeden_robot import load_selection
    if (robot_selection is None) == (robot_config is None):
        raise ValueError('Pass exactly one of robot-selection or robot-config')
    selected=load_selection(robot_selection or robot_config)
    camera_config=Path(camera_config).resolve(strict=True) if camera_config else selected.robot_dir/selected.camera_config
    calibration=json.loads(camera_config.read_text())
    if calibration.get('robot')!=selected.robot_id:
        raise ValueError('Camera calibration does not match the selected robot')
    if camera_name is None:
        moving=[c['name'] for c in calibration['cameras'] if c['parent_link']!='world']
        if len(moving)!=1:
            raise ValueError('Pass camera-name when the primary robot camera is ambiguous')
        camera_name=moving[0]
    if camera_name not in {c['name'] for c in calibration['cameras']}:
        raise ValueError('Primary camera is absent from the selected calibration')
    return dict(robot_config=selected.robot_config,camera_config=camera_config,
                camera_name=camera_name,initial_joints=initial_joints)
