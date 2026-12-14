"""RGB-D modeling-run bootstrap and immutable per-run retry configuration."""
import hashlib
import json
import math
import re
import uuid
from pathlib import Path
from . import jobs


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_config(root):
    manifest = root / 'run.json'
    data = json.loads(manifest.read_text()) if manifest.exists() else {}
    if data.get('mode') not in ('board_rgbd', 'recorded_rgbd'):
        return None
    path = root / 'runtime_config.json'
    if digest(path) != data['runtime_config_sha256']:
        raise ValueError('Frozen RGB-D configuration changed; do not reset attempt budgets')
    return json.loads(path.read_text())


def limits(run_id):
    config = read_config(jobs.folder('runs', run_id))
    return config['retries'] if config else {'sam3d_generation_attempts': 4, 'backup_revision_attempts': 3}


def create_run(input_directory, runtime_config, inventory_json):
    """Create a modeling run without geometry inference or GPU initialization.

    runtime_config is resolved JSON; inventory is {objects:[{id,...}]}.
    Validates optical-Z metadata and either board configuration or recorded poses.
    Does not infer identities, segment, generate, or certify sensor accuracy.
    """
    source = Path(jobs.directory(input_directory))
    config = json.loads(Path(jobs.file(runtime_config)).read_text())
    inventory = json.loads(Path(jobs.file(inventory_json)).read_text())
    ids = [o['id'] for o in inventory['objects']]
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', s) for s in ids):
        raise ValueError('Inventory requires unique valid object IDs')
    retries = config['retries']
    for key, value in retries.items():
        if type(value) is not int or value < 0:
            raise ValueError('Retry limits must be nonnegative integers: ' + key)
    if retries['sam3d_generation_attempts'] < 1:
        raise ValueError('At least one SAM 3D attempt is required')
    localization_source = config.get('localization', {}).get('source', 'board')
    if localization_source not in ('board', 'recorded_camera'):
        raise ValueError('Unknown localization source')
    mode = 'recorded_rgbd' if localization_source == 'recorded_camera' else 'board_rgbd'
    if localization_source == 'board':
        board = config['board']
        if not (0 < board['marker_length_m'] < board['square_length_m'] and board['margin_m'] >= 0):
            raise ValueError('Invalid metric board dimensions')
        if any(type(board[k]) is not int or board[k] < 3 for k in ('squares_x', 'squares_y')):
            raise ValueError('Board needs at least three squares in both axes')
        board_path=source/config['inputs'].get('board_file','board.json')
        if board_path.exists():
            physical = json.loads(board_path.read_text())
            for key in ('dictionary', 'squares_x', 'squares_y', 'square_length_m', 'marker_length_m', 'margin_m'):
                if board[key] != physical[key]:
                    raise ValueError('Resolved config disagrees with physical board: ' + key)
    video = source / config['inputs']['video']
    calibration = source / config['inputs']['calibration']
    depth_path = source / config['inputs']['depth_manifest']
    paths = [video, calibration, depth_path]
    if mode == 'recorded_rgbd':
        paths.extend(source / config['inputs'][key] for key in ('camera_poses', 'recording_segments', 'initial_objects', 'recording_provenance'))
    for path in paths:
        if not path.resolve().is_relative_to(source.resolve()):
            raise ValueError('Input must stay inside authorized directory')
        if not path.is_file():
            raise FileNotFoundError(path)
    cal = json.loads(calibration.read_text()); depth = json.loads(depth_path.read_text())
    import numpy as np
    k = np.asarray(cal['K'], dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError('Invalid camera intrinsics')
    if any(cal.get('distortion', [0])):
        raise ValueError('Rectify RGB and aligned depth together and update K first')
    if depth.get('rgb_sha256') != digest(video):
        raise ValueError('Depth manifest RGB checksum mismatch')
    if not np.allclose(depth['K'], k) or [depth['width'], depth['height']] != [cal['width'], cal['height']]:
        raise ValueError('Depth/RGB intrinsics or image dimensions mismatch')
    if depth.get('pixel_center_offset') != cal.get('pixel_center_offset'):
        raise ValueError('Depth/RGB pixel-center conventions mismatch')
    if depth['sensor']['units'] != 'metre' or 'optical' not in depth['sensor']['depth_quantity'].lower():
        raise ValueError('Expected aligned optical-axis Z depth in metres')
    if not math.isfinite(depth['fps']) or depth['fps']<=0:raise ValueError('Invalid depth fps')
    frame_ids = [f['frame_id'] for f in depth['frames']]
    if any(type(i) is not int or i<0 for i in frame_ids):raise ValueError('Invalid depth frame index')
    if not frame_ids or len(frame_ids) != len(set(frame_ids)):
        raise ValueError('Depth frames must be nonempty and unique')
    for row in depth['frames']:
        if not math.isfinite(row['timestamp_s']) or abs(row['timestamp_s'] - row['frame_id']/depth['fps']) > 1e-6:
            raise ValueError('Depth/RGB frame time mismatch')
        path = (depth_path.parent / row['depth_path']).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError('Depth file must exist inside authorized input directory')
    if mode == 'recorded_rgbd':
        poses = json.loads((source/config['inputs']['camera_poses']).read_text())
        if poses.get('localization_source') != 'recorded_camera':
            raise ValueError('Expected normalized recorded camera poses')
        kk = k.copy(); kk[:2, 2] -= cal['pixel_center_offset']
        if not np.allclose(poses['K_integer_center'], kk):
            raise ValueError('Pose intrinsics mismatch')
        rows = poses['frames']; pose_ids = [r['frame_index'] for r in rows]
        if not rows or pose_ids != list(range(len(rows))) or not set(frame_ids).issubset(pose_ids):
            raise ValueError('Recorded poses must cover every original frame and all depth frames')
        for row in rows:
            t = np.asarray(row['T_world_camera'], float)
            if (t.shape != (4,4) or not np.isfinite(t).all()
                or not np.allclose(t[3], [0,0,0,1], atol=1e-6)
                or not np.allclose(t[:3,:3].T@t[:3,:3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(t[:3,:3]), 1, atol=1e-5)
                or row.get('reliable') is not True
                or abs(row['timestamp_s']-row['frame_index']/depth['fps']) > 1e-6):
                raise ValueError('Invalid recorded pose/time')
            if row['frame_index'] in frame_ids:
                image = (source/row['rgb_path']).resolve()
                if not image.is_relative_to(source) or not image.is_file():
                    raise ValueError('Depth pose needs extracted RGB inside input')
        if not np.allclose(rows[0]['T_world_camera'], np.eye(4), atol=1e-6):
            raise ValueError('Reconstruction world must be first camera')
    identity = uuid.uuid4().hex
    root = jobs.home() / 'runs' / identity
    jobs.save(root / 'runtime_config.json', config)
    jobs.save(root / 'pipeline/objects/objects.json', inventory)
    manifest = dict(run_id=identity, mode=mode, input_directory=str(source),
                    video=str(video), calibration=str(calibration), depth_manifest=str(depth_path),
                    runtime_config_sha256=digest(root/'runtime_config.json'),
                    input_sha256={str(p):digest(p) for p in paths})
    jobs.save(root / 'run.json', manifest)
    return dict(run_id=identity, directory=str(root), pipeline_directory=str(root/'pipeline'),
                runtime_config=str(root/'runtime_config.json'), mode=mode)
