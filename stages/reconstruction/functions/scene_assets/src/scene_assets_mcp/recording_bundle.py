"""Portable public reconstruction observations; never export source-scene truth."""
from pathlib import Path
import hashlib
import json
import shutil


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resource(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('Recording resources must use relative paths')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Recording resource escapes its root: ' + relative)
    return path


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def export_recording(recording, destination, *, robot_id, source_hashes):
    """Copy synchronized public inputs into a new directory, with a closed hash manifest.

    Preserve recorded bytes/timestamps. Deployment files are calibration/model inputs,
    not imported code. Missing inputs fail; RGB-only data cannot masquerade as RGB-D.
    """
    import numpy as np
    recording, destination = Path(recording).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    frames = read(resource(recording, 'frames.json'))
    segments = read(resource(recording, 'segments.json'))
    if not frames or not segments.get('segments'):
        raise ValueError('Recording requires frames and segment annotations')
    from roboeden_robot.recorded_frames import BINDING, checked_capture_binding
    binding = checked_capture_binding(recording)
    if binding['robot_id'] != robot_id:
        raise ValueError('Capture and runtime robot identities differ')
    profile_path = f'deployment/robots/{robot_id}/robot_config.json'
    if Path(robot_id).name != robot_id:
        raise ValueError('Invalid robot identity')
    camera_config = binding['camera_config']
    order = binding['joint_order']
    required = {'frames.json', 'camera_calibrations.json', 'calibration.json',
                'recording.json', 'segments.json', 'rgbd_manifest.json',
                'depth_manifest.json', 'scene_rgb.mp4', profile_path}
    required.update(binding['sha256'])
    # Keep recorded companion videos and edit/cut annotations, not source scenes or logs.
    required.update(p.name for p in recording.glob('*.mp4'))
    required.update(name for name in ('clip_selection.json',) if (recording / name).is_file())
    if (recording / BINDING).exists():
        required.add(BINDING)
    deployment = recording / 'deployment/robots' / robot_id
    required.update(p.relative_to(recording).as_posix() for p in deployment.rglob('*') if p.is_file())
    resource(deployment, camera_config)
    # The shared binding gate already checked every row's measured state and FK.
    for frame in frames:
        for key in ('time_s', 'video_time_s', 'step_index'):
            if not np.isfinite(frame[key]):
                raise ValueError('Missing recorded timing')
        required.update(frame['rgb_paths'].values())
        required.update(frame['depth_paths'].values())
    # Bind to the video/frames used by reconstruction, not a similarly named capture.
    for name in ('frames.json', 'scene_rgb.mp4', 'segments.json', 'calibration.json'):
        if source_hashes.get(name) != digest(resource(recording, name)):
            raise ValueError('Reconstruction recording hash mismatch: ' + name)
    paths = {name: resource(recording, name) for name in sorted(required)}
    destination.mkdir(parents=True)
    try:
        hashes = {}
        for name, source in paths.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)  # independent files, no mutable hardlinks
            hashes[name] = digest(target)
            if hashes[name] != digest(source):
                raise ValueError('Recording changed during export: ' + name)
        if BINDING not in hashes:  # Legacy capture, derived from its retained deployment.
            write(destination / BINDING, binding)
            hashes[BINDING] = digest(destination / BINDING)
        elif read(destination / BINDING) != binding:
            raise ValueError('Capture frame binding changed during export')
        for name, expected in binding['sha256'].items():
            if hashes[name] != expected:
                raise ValueError('Capture binding changed during export: ' + name)
        manifest = dict(frame_binding=BINDING, schema='roboeden-recording-validation-v1', frames='frames.json',
            calibrations='camera_calibrations.json', segments='segments.json',
            videos=sorted(n for n in required if n.endswith('.mp4')),
            robot_configs='deployment/robots', robot_id=robot_id, camera_config=camera_config,
            joint_order=order, frame_count=len(frames), sha256=hashes,
            depth_convention='Optical Z in metres; zero/invalid samples remain unknown.',
            boundary='Recorded RGB-D, measured robot state, calibration and segment annotations only. '
                     'Not a simulator checkpoint, object ground truth, task answer or execution replay.',
            reconstruction_source_sha256={n: source_hashes[n] for n in
                ('frames.json', 'scene_rgb.mp4', 'segments.json', 'calibration.json')})
        for name, expected in source_hashes.items():
            if name in hashes and hashes[name] != expected:
                raise ValueError('Frozen reconstruction input changed: ' + name)
        write(destination / 'manifest.json', manifest)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return manifest


def verify_recording(directory):
    """Check a published recording without modifying it."""
    directory = Path(directory)
    manifest = read(resource(directory, 'manifest.json'))
    if manifest['schema'] != 'roboeden-recording-validation-v1':
        raise ValueError('Unsupported recording manifest')
    required = {'frames.json', 'camera_calibrations.json', 'segments.json',
                'calibration.json', 'recording.json', 'rgbd_manifest.json',
                'depth_manifest.json', 'scene_rgb.mp4'}
    required.update(manifest['videos'])
    required.update(manifest[key] for key in ('frames', 'calibrations', 'segments'))
    if not required <= manifest['sha256'].keys():
        raise ValueError('Incomplete recording integrity manifest')
    frames = read(resource(directory, manifest['frames']))
    if len(frames) != manifest['frame_count'] or not frames:
        raise ValueError('Incomplete recorded frames')
    for frame in frames:
        paths = set(frame['rgb_paths'].values()) | set(frame['depth_paths'].values())
        if not paths <= manifest['sha256'].keys():
            raise ValueError('Unhashed RGB-D dependency')
    for name, expected in manifest['sha256'].items():
        if digest(resource(directory, name)) != expected:
            raise ValueError('Recording integrity mismatch: ' + name)
    from roboeden_robot.recorded_frames import BINDING, checked_capture_binding
    if manifest.get('frame_binding') != BINDING or BINDING not in manifest['sha256']:
        raise ValueError('Legacy recording lacks a verified frame binding; migrate from the capture')
    binding = checked_capture_binding(directory)
    if (any(manifest[k] != binding[k] for k in ('camera_config', 'robot_id', 'joint_order', 'frames', 'frame_count'))
            or manifest['robot_configs'] != 'deployment/robots'
            or any(manifest['sha256'].get(k) != v for k, v in binding['sha256'].items())):
        raise ValueError('Recording manifest differs from capture binding')
    return manifest


def backfill_recording(bundle, reconstruction_run):
    """Explicit maintenance only: add missing recording data; leave complete bundles alone."""
    import os
    import tempfile
    bundle, reconstruction_run = Path(bundle).resolve(), Path(reconstruction_run).resolve()
    entry = read(bundle / 'bundle.json')
    if entry.get('recording'):
        manifest_path = resource(bundle, entry['recording'])
        verify_recording(manifest_path.parent)
        return dict(status='unchanged', reason='recording_already_present')
    if (bundle / 'recording').exists():
        raise FileExistsError('Unreferenced recording exists; inspect rather than overwrite')
    before = read(bundle / 'sha256.json')
    for name, expected in before.items():
        if digest(resource(bundle, name)) != expected:
            raise ValueError('Existing bundle integrity mismatch: ' + name)
    run = read(reconstruction_run / 'run.json')
    provenance_path = Path(run['input_directory']) / 'recording_provenance.json'
    if run['input_sha256'].get(str(provenance_path)) != digest(provenance_path):
        raise ValueError('Frozen recording provenance mismatch')
    provenance = read(provenance_path)
    original = {name: (bundle / name).read_bytes() for name in ('bundle.json', 'sha256.json', 'README.md')}
    staging = Path(tempfile.mkdtemp(prefix='.recording-', dir=bundle.parent))
    installed = False
    try:
        manifest = export_recording(provenance['recording_directory'], staging / 'recording',
            robot_id=entry['robot']['robot_id'],
            source_hashes=provenance['source_sha256'])
        os.rename(staging / 'recording', bundle / 'recording')
        installed = True
        entry['recording'] = 'recording/manifest.json'
        write(bundle / 'bundle.json', entry)
        with (bundle / 'README.md').open('a') as stream:
            stream.write('\n## Recorded validation inputs\n\n'
                '`recording/manifest.json` indexes source videos, synchronized RGB-D/robot state, '
                'calibration and segment annotations. Use these for offline planning only; '
                'they are not simulator checkpoints or object ground truth.\n')
        hashes = dict(before)
        for name in ('bundle.json', 'README.md'):
            hashes[name] = digest(bundle / name)
        hashes.update({'recording/' + n: h for n, h in manifest['sha256'].items()})
        hashes['recording/manifest.json'] = digest(bundle / 'recording/manifest.json')
        write(bundle / 'sha256.json', hashes)
        return dict(status='added', frame_count=manifest['frame_count'], files=len(manifest['sha256']))
    except BaseException:
        for name, content in original.items():
            (bundle / name).write_bytes(content)
        if installed:
            shutil.rmtree(bundle / 'recording')
        raise
    finally:
        shutil.rmtree(staging)
