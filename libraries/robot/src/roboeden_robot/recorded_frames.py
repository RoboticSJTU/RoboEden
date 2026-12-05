"""Bind public RGB-D measurements to the capture deployment, never a replay runtime."""
import json
from pathlib import Path
import tomllib

import numpy as np

from .cameras import load_cameras, rigid
from .config import sha256

BINDING = 'frame_binding.json'


def _file(root, name):
    path = Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected a recording-relative path: {name}')
    target = (root / path).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f'Recording resource outside package: {name}')
    return target


def capture_binding(directory):
    """Recompute every camera from measured joints, source URDF and published mounts on CPU.

    FrameJournal stores ObservationContext.joints (Robot.spec.joint_names, i.e.
    kernel order, not necessarily simulator order). No executable from the package
    is loaded. T_A_B maps column vectors in B into A, with translations in metres.
    """
    from yourdfpy import URDF

    root = Path(directory).resolve()
    sources = {}

    def source(base, name):
        path = _file(base, name)
        sources[path.relative_to(root).as_posix()] = sha256(path)
        return path

    def read(base, name):
        return json.loads(source(base, name).read_bytes())

    deployment = _file(root, 'deployment/deployment.json').parent
    desc = read(deployment, 'deployment.json')
    selection = desc['robot']
    if tomllib.loads(source(deployment, 'robot.toml').read_text())['robot'] != selection:
        raise ValueError('Conflicting capture deployment selectors')
    profile_path = source(deployment, selection['selection'])
    package = profile_path.parent
    profile = json.loads(profile_path.read_bytes())
    robot_id = profile['robot_id']
    if profile_path.relative_to(deployment).parts != ('robots', robot_id, 'robot_config.json'):
        raise ValueError('Invalid capture robot selection')
    camera_config = selection['camera_config']
    camera_file = source(package, camera_config)
    if sha256(camera_file) != sha256(source(deployment, desc['camera_calibration'])):
        raise ValueError('Selected capture camera profile differs from calibration copy')
    urdf = source(package, profile['source_urdf'])
    cameras, nominal_base, _ = load_cameras(dict(profile, cameras=camera_config), package, robot_id)
    for entry in json.loads(camera_file.read_bytes())['cameras']:
        if entry['extrinsics'].get('reference_frame', entry['parent_link']) != entry['parent_link']:
            raise ValueError(f"Conflicting camera parent: {entry['name']}")
    model = URDF.load(str(urdf), load_meshes=False)
    order = read(package, 'robot_vamp.json')['joint_order']['kernel_joint_order']
    settings = json.loads(_file(root, 'recording.json').read_bytes())
    if 'capture_setup' in settings or 'frame_binding' in settings:
        source(root, 'recording.json')
        selected = dict(robot_id=robot_id, camera_config=camera_config,
                        camera_sha256=sha256(camera_file), profile_sha256=sha256(profile_path),
                        urdf_sha256=sha256(urdf), joint_order=order)
        if settings.get('capture_setup') != selected or settings.get('frame_binding') != BINDING:
            raise ValueError('Capture deployment changed since acquisition')
    root_link = profile['root_link']
    if model.base_link != root_link or len(order) != len(set(order)) or set(order) != set(model.actuated_joint_names):
        raise ValueError('Capture robot root or measured joint mapping differs from URDF')
    frames = read(root, 'frames.json')
    cals = read(root, 'camera_calibrations.json')
    primary = read(root, 'calibration.json')
    wrist = cals[primary['camera_name']]
    if any(primary[k] != wrist[k] for k in ('width', 'height', 'K', 'pixel_center_offset')):
        raise ValueError('Reconstruction camera intrinsics differ from recording')
    if not frames or not cals or not set(cals) <= set(cameras):
        raise ValueError('Incomplete capture camera binding')
    for name, cal in cals.items():
        camera = cameras[name]
        k = camera.K.copy()
        k[0] *= cal['width'] / camera.width
        k[1] *= cal['height'] / camera.height
        if np.shape(cal['K']) != (3, 3) or not np.allclose(k, cal['K'], atol=1e-5, rtol=0):
            raise ValueError(f'Recorded K differs from capture profile: {name}')
    errors = dict.fromkeys(cals, 0.)
    for i, frame in enumerate(frames):
        if (frame['frame_id'] != i or frame['robot_base_link'] != root_link or
                any(set(frame[k]) != set(cals) for k in ('T_world_camera', 'rgb_paths', 'depth_paths'))):
            raise ValueError(f'Incomplete frame/root/camera correspondence at {i}')
        base = rigid(frame['T_world_root'], 'T_recording_world_root')
        if i == 0 and not np.allclose(base, nominal_base, atol=1e-5, rtol=0):
            raise ValueError('Initial recorded base pose differs from capture calibration')
        q = np.asarray(frame['joints'], dtype=float)
        if q.shape != (len(order),) or not np.isfinite(q).all():
            raise ValueError(f'Invalid measured joints at frame {i}')
        model.update_cfg(dict(zip(order, q)))
        for name in cals:
            camera = cameras[name]
            expected = camera.T_parent_camera
            if camera.parent_link != 'world':
                expected = base @ model.get_transform(camera.parent_link, root_link) @ expected
            measured = rigid(frame['T_world_camera'][name], 'T_recording_world_camera')
            error = float(np.max(np.abs(expected - measured)))
            if not np.isfinite(error) or error > 1e-5:
                raise ValueError(f'Capture FK mismatch: frame {i}, camera {name}, max abs {error:g}')
            errors[name] = max(errors[name], error)
    binding = dict(schema='roboeden-capture-frame-binding-v1', world_frame='recording_world',
                   convention='T_A_B maps B into A; metres, OpenCV optical cameras',
                   deployment='deployment/deployment.json', robot_id=robot_id, camera_config=camera_config,
                   root_link=root_link, joint_order=order, frames='frames.json',
                   root_pose='Per-frame T_world_root maps robot base into recording_world',
                   camera_pose='Per-frame T_world_camera maps optical camera into recording_world',
                   base_from_camera='inverse(T_world_root) @ T_world_camera',
                   frame_count=len(frames), sha256=sources)
    return binding, errors


def checked_capture_binding(directory):
    """Refuse stale declarations; old recordings require the same verifiable deployment."""
    binding, _ = capture_binding(directory)
    path = Path(directory) / BINDING
    if not path.exists() and 'recording.json' in binding['sha256']:
        raise ValueError('Missing frame binding declared by the capture journal')
    if path.exists() and json.loads(_file(Path(directory).resolve(), BINDING).read_bytes()) != binding:
        raise ValueError('Stale capture frame binding')
    return binding
