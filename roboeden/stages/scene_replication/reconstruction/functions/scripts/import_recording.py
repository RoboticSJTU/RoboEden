"""Validate and normalize robot-video-capture output; no inference or run creation."""
import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from replication_runtime import read_config, save, sha, DEFAULT



def load(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Input outside recording or missing: {name}')
    return json.loads(path.read_text())


def rigid(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
        raise ValueError('Invalid rigid camera transform')
    return t


def counted(phase, rows, progress):
    if not progress:
        yield from rows
        return
    total = len(rows)
    start = last = time.monotonic()
    print(f'[preprocess] {phase}: 0/{total} frames', file=sys.stderr, flush=True)
    for done, row in enumerate(rows, 1):
        yield row
        now = time.monotonic()
        if done == total or now - last >= 10:
            print(f'[preprocess] {phase}: {done}/{total} frames ({now-start:.1f}s)', file=sys.stderr, flush=True)
            last = now


def model_image_hints(source, camera, frames, ids, size):
    """Read optional capture suggestions, never treating them as measured poses or masks."""
    if not (source / 'model_images.json').exists():
        return {}, []
    try:
        hints = load(source, 'model_images.json')
        if not isinstance(hints, dict):
            raise ValueError('expected an object-to-image mapping')
    except (ValueError, OSError) as error:
        return {}, [f'Ignoring model image hints: {error}']

    selected, warnings, checked = {}, [], set()
    for oid, hint in hints.items():
        try:
            idx = hint['frame_id']
            if oid not in ids or type(idx) is not int or not 0 <= idx < len(frames):
                raise ValueError('unknown object or delivered frame')
            row = frames[idx]
            rgb = hint['rgb_path']
            if (hint['camera'] != camera or hint['source_frame_id'] != row.get('source_frame_id', idx)
                    or not isinstance(rgb, str) or Path(rgb).is_absolute()
                    or rgb != row.get('rgb_paths', {}).get(camera)):
                raise ValueError('camera, frame or RGB path does not match recording')
            path = (source / rgb).resolve()
            if not path.is_relative_to(source) or not path.is_file():
                raise ValueError('image missing or outside recording')
            if path not in checked:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None or list(image.shape[1::-1]) != size:
                    raise ValueError('unreadable image or wrong wrist resolution')
                checked.add(path)
            selected[oid] = dict(frame_id=idx, source_frame_id=hint['source_frame_id'], camera=camera,
                                 rgb_path=rgb)
        except (KeyError, TypeError, ValueError, OSError) as error:
            warnings.append(f'{oid}: ignoring model image hint ({error})')
    return selected, warnings


def inspect(source, check_depth=True, *, progress=False):
    source = Path(source).resolve()
    from roboeden_robot.recorded_frames import BINDING, checked_capture_binding
    # Historical video-only imports have no robot deployment; do not invent one.
    settings = load(source, 'recording.json') if (source/'recording.json').exists() else {}
    has_deployment = ('capture_setup' in settings or 'frame_binding' in settings or
                      (source/'deployment').exists() or (source/BINDING).exists())
    binding = checked_capture_binding(source) if has_deployment else None
    cal = load(source, 'calibration.json')
    camera = cal.get('camera_name') or load(source,'initial_objects.json')['camera']
    frames = load(source, 'frames.json')
    segments = load(source, 'segments.json')
    initial = load(source, 'initial_objects.json')
    depth = load(source, 'depth_manifest.json')
    video = source / 'scene_rgb.mp4'
    if not video.resolve().is_relative_to(source):
        raise ValueError('Video outside authorized recording')
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    ok, _ = cap.read(); cap.release()
    if not ok or fps <= 0 or count < 1 or size != [cal['width'], cal['height']]:
        raise ValueError('Invalid video or calibration dimensions')
    if not np.isclose(cal['fps'], fps) or not np.isclose(segments['fps'], fps):
        raise ValueError('FPS mismatch')
    if 'OpenCV' not in cal['axes'] or 'optical' not in depth['quantity'].lower() or 'metre' not in depth['quantity'].lower():
        raise ValueError('Expected OpenCV camera axes and optical-Z metres')
    k = np.asarray(cal['K'], float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError('Invalid K')
    intr = cal.get('cameras', {}).get(camera, {})
    # Capture deployments may wrap intrinsics alongside parent-link/extrinsic data.
    intr = intr.get('intrinsics', intr)
    distortion = cal.get('distortion', intr.get('distortion_coefficients'))
    if distortion is None or np.any(distortion):
        raise ValueError('Explicit rectified distortion required; rectify RGB/depth/K together')
    if cal['pixel_center_offset'] not in (0, .5):
        raise ValueError('Unknown pixel center convention')
    if len(frames) != count:
        raise ValueError('Video/FK frame count mismatch')
    t0 = rigid(frames[0]['T_world_camera'][camera]); inv0 = np.linalg.inv(t0)
    time_origin = float(frames[0]['time_s'])
    if not np.isfinite(time_origin):
        raise ValueError('Invalid recording time origin')
    poses = []
    for i, row in enumerate(frames):
        video_time = row.get('video_time_s', row['time_s'] - time_origin)
        if (row['frame_id'] != i or not np.isfinite(row['time_s']) or not np.isfinite(video_time)
                or abs(video_time - i / fps) > 1e-6
                or (i and row['time_s'] <= frames[i-1]['time_s'])):
            raise ValueError('Frame IDs/timestamps must match original video')
        poses.append(dict(frame_index=i, timestamp_s=i/fps, reliable=True,
                          recording_timestamp_s=row['time_s'],
                          source_frame_index=row.get('source_frame_id', i),
                          T_world_camera=(inv0 @ rigid(row['T_world_camera'][camera])).tolist(),
                          source='Recorded measured-joint FK and calibrated camera mount'))
    end = 0
    for row in segments['segments']:
        start, stop = row['start_frame'], row['end_frame_exclusive']
        if type(start) is not int or type(stop) is not int or start != end or not start < stop <= count:
            raise ValueError('Segment ranges must continuously cover the original video')
        if abs(row['start_s'] - start/fps) > 1e-6 or abs(row['end_s'] - stop/fps) > 1e-6:
            raise ValueError('Segment timestamp mismatch')
        end = stop
    if end != count:
        raise ValueError('Incomplete segment coverage')
    if initial['frame_id'] != 0 or initial['camera'] != camera or [initial['width'], initial['height']] != size:
        raise ValueError('Initial inventory camera/frame mismatch')
    ids = set(); objects = []
    for row in initial['objects']:
        oid = row['object_id']; box = np.asarray(row['bbox_xyxy'], float)
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', oid) or oid in ids:
            raise ValueError('Invalid or duplicate initial object ID')
        if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
            raise ValueError('Invalid initial bounding box')
        ids.add(oid)
        objects.append(dict(id=oid, description=row['name'], initial_bbox_xyxy=row['bbox_xyxy'],
                            source='Recording agent first-frame RGB/SAM3 inventory',
                            articulated=None, requires_visual_review=True))
    if not ids:
        raise ValueError('Empty initial inventory')
    depths = []; seen = set()
    for row in counted('validate depth', depth['frames'], progress):
        idx = row['frame_id']; path = (source / row['path']).resolve()
        if (type(idx) is not int or idx in seen or not 0 <= idx < count
                or not np.isfinite(row['time_s']) or abs(row['time_s'] - frames[idx]['time_s']) > 1e-6
                or abs(row.get('video_time_s', idx/fps)-idx/fps) > 1e-6):
            raise ValueError('Invalid depth frame/timestamp')
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError('Depth path outside authorized recording or missing')
        if frames[idx].get('depth_path') != row['path']:
            raise ValueError('Depth index disagrees with per-frame record')
        zero_count = 0
        if check_depth:
            with np.load(path, allow_pickle=False) as data:
                z = data['depth']
                if z.dtype != np.float32 or z.shape != (size[1], size[0]) or np.isinf(z).any() or np.any(z[np.isfinite(z)] < 0):
                    raise ValueError('Depth must be float32 optical Z, nonnegative or NaN')
                zero_count = int(np.count_nonzero(z == 0))
        seen.add(idx)
        depths.append(dict(frame_id=idx, timestamp_s=idx/fps, depth_path=f'depth/{idx:06d}.npz', source_path=str(path), zero_invalid_pixels=zero_count))
    if not depths:
        raise ValueError('No aligned depth frames')
    dense = source/'rgbd_manifest.json'
    if dense.exists() and load(source, 'rgbd_manifest.json').get('dense') is True:
        if seen != set(range(count)):
            raise ValueError('Dense segmented delivery must have depth for every video frame')
    hints, warnings = model_image_hints(source, camera, frames, ids, size)
    return dict(capture_binding=binding, model_images=hints, warnings=warnings, edited=any('video_time_s' in row for row in frames),
                source=source, cal=cal, distortion=distortion, fps=fps, count=count, poses=poses, time_origin=time_origin,
                T_recording_world_camera0=t0.tolist(), depths=depths, objects=objects,
                segments=segments, initial=initial, video=video)


def link_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def prepare(source, output, config=DEFAULT, check_only=False, *, progress=False):
    data = inspect(source, progress=progress)
    summary = dict(video_frames=data['count'], depth_frames=len(data['depths']),
                   objects=len(data['objects']), fps=data['fps'], valid=True, warnings=data['warnings'],
                   zero_invalid_pixels=sum(r['zero_invalid_pixels'] for r in data['depths']))
    if check_only:
        return summary
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Use a new output directory; imported inputs are immutable')
    cfg = read_config(config)
    cfg['localization']['source'] = 'recorded_camera'
    cfg['inputs'].update(camera_poses='camera_poses.json', recording_segments='recording_segments.json',
                         initial_objects='initial_objects.json', recording_provenance='recording_provenance.json')
    out.mkdir(parents=True)
    # Hard links retain original immutable sensor bytes without copying gigabytes.
    link_file(data['video'], out/'scene_rgb.mp4')
    for row in counted('normalize depth', data['depths'], progress):
        target=out/row['depth_path']
        if row['zero_invalid_pixels']:
            target.parent.mkdir(parents=True,exist_ok=True)
            with np.load(row['source_path'], allow_pickle=False) as source_depth:
                z=source_depth['depth'].copy()
            z[z==0]=np.nan
            np.savez_compressed(target,depth=z)
        else:
            link_file(row['source_path'], target)
    cal = dict(data['cal']); cal['distortion'] = data['distortion']
    cal['world'] = 'First video frame OpenCV camera; metres'
    save(out/'calibration.json', cal)
    save(out/'depth_manifest.json', dict(rgb_sha256=sha(data['video']), fps=data['fps'],
         width=cal['width'], height=cal['height'], K=cal['K'], pixel_center_offset=cal['pixel_center_offset'],
         sensor=dict(units='metre', depth_quantity='optical-axis Z',
                     limitation='Authorized ideal simulated RGB-aligned depth; not hardware noise validation'),
         frames=[{k:v for k,v in r.items() if k != 'source_path'} for r in data['depths']]))
    # Keep the exact selected wrist RGB. Several objects may share one frame.
    images = {}
    for obj in data['objects']:
        hint = data['model_images'].get(obj['id'])
        if hint is None:
            continue
        source_rgb = data['source'] / hint['rgb_path']
        if hint['frame_id'] not in images:
            relative = f"model_images/{hint['frame_id']:06d}{source_rgb.suffix}"
            link_file(source_rgb, out/relative)
            images[hint['frame_id']] = {**hint, 'rgb_path': relative, 'rgb_sha256': sha(out/relative)}
        obj['model_image'] = images[hint['frame_id']]
    save(out/'inventory_seed.json', dict(objects=data['objects'], main_reviewed=False))
    save(out/'initial_objects.json', data['initial'])
    save(out/'recording_segments.json', data['segments'])
    # Extract only frames with actual depth. Other RGB frames remain available in the video for modeling.
    wanted = {r['frame_id'] for r in data['depths']}
    cap = cv2.VideoCapture(str(data['video'])); (out/'rgb').mkdir()
    try:
        for i in counted('extract RGB', range(data['count']), progress):
            ok, image = cap.read()
            if not ok: raise ValueError(f'Cannot decode video frame {i}')
            if i in wanted:
                path = out/'rgb'/f'{i:06d}.jpg'
                if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise IOError(path)
                data['poses'][i]['rgb_path'] = str(path)
    finally:
        cap.release()
    k = np.asarray(cal['K'], float).copy(); k[:2, 2] -= cal['pixel_center_offset']
    save(out/'camera_poses.json', dict(method='Recorded camera FK; rebased to camera0',
         localization_source='recorded_camera', world_frame=cal['world'], K_integer_center=k.tolist(),
         fps=data['fps'], T_recording_world_camera0=data['T_recording_world_camera0'],
         uses_sfm=False, uses_vggt=False, frames=data['poses']))
    files = ['scene_rgb.mp4', 'calibration.json', 'frames.json', 'depth_manifest.json', 'segments.json', 'initial_objects.json']
    if data['capture_binding']:
        from roboeden_robot.recorded_frames import BINDING
        files.extend(data['capture_binding']['sha256'])
        if (data['source']/BINDING).is_file():
            files.append(BINDING)
    if data['model_images']:
        files.append('model_images.json')
    hashes = {name:sha(data['source']/name) for name in dict.fromkeys(files)}
    if data['capture_binding'] and any(hashes[k] != v for k,v in data['capture_binding']['sha256'].items()):
        raise ValueError('Capture geometry changed during normalization')
    edited = data['edited']
    save(out/'recording_provenance.json', dict(recording_directory=str(data['source']),
         recording_time_origin_s=data['time_origin'],
         timestamp_equation=('video_time_s = edited frame_index / fps; measured recording_timestamp_s and source_frame_index retain cuts'
                             if edited else 'video_time_s = recording_time_s - recording_time_origin_s'),
         source_sha256=hashes,
         transform_equation='T_C0_Ci = inverse(T_recording_world_C0) @ T_recording_world_Ci',
         source_boundary='Recorded video, calibration, per-frame FK, depth, segments, initial inventory and selected wrist images',
         **summary))
    save(out/'runtime_config.json', cfg)
    return dict(**summary, input_directory=str(out), config=str(out/'runtime_config.json'),
                inventory_seed=str(out/'inventory_seed.json'), next='Start with inventory_seed.json and its model_image hints; verify identities, then init once')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--input', required=True); p.add_argument('--output')
    p.add_argument('--config', default=str(DEFAULT)); p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not a.check_only and not a.output: p.error('--output required unless --check-only')
    print(json.dumps(prepare(a.input, a.output, a.config, a.check_only, progress=True), ensure_ascii=False))


if __name__ == '__main__': main()
