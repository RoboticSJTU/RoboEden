"""Export reviewed useful clips with dense RGB-D and honest source-time mappings."""
import json
import os
from pathlib import Path
import shutil

import cv2

from .segments import segment_purposes
from .recording import read_frames, save_json, atomic_write, json_default, export_videos


def capture_robot_selection(config):
    """Resolve the same public robot and camera for acquisition and export."""
    from roboeden_runtime.paths import repository_root
    from roboeden_robot.selection import configured_robot
    settings={'selection':config['robot_selection']} if 'robot_selection' in config else dict(config)
    if 'camera_config' in config:settings['camera_config']=config['camera_config']
    return configured_robot(settings,repository_root())


def copy_public_robot(config, destination):
    """Preserve the existing self-contained Stage 1 robot-deployment handoff."""
    selected=capture_robot_selection(config)
    identity=selected.robot_id
    source=selected.robot_dir
    camera=source/selected.camera_config
    for path in source.rglob('*'):
        if path.is_symlink() and not path.resolve().is_relative_to(source):
            raise ValueError('Public robot resource escapes the selected package')
    out = Path(destination)/'deployment'
    target = out/'robots'/identity
    shutil.copytree(source,target)
    shutil.copyfile(camera,out/'robot_cameras.json')
    camera_name = camera.relative_to(source).as_posix()
    save_json(out/'deployment.json',dict(schema_version=1,path_base='Directory containing this file',
              robot=dict(selection=f'robots/{identity}/robot_config.json',camera_config=camera_name),
              camera_calibration='robot_cameras.json',scope='Public robot geometry/runtime and calibration only'))
    text = 'schema_version = 1\n[robot]\nselection = '+json.dumps(f'robots/{identity}/robot_config.json')+'\ncamera_config = '+json.dumps(camera_name)+'\n'
    atomic_write(out/'robot.toml',lambda stream:stream.write(text.encode()))


def sync_delivery(directory):
    """Commit copied files and directory links before deleting temporary sensor media."""
    directory=Path(directory)
    entries=list(directory.rglob('*'))
    for path in entries:
        if path.is_file():
            with path.open('rb') as stream:os.fsync(stream.fileno())
    folders=sorted([p for p in entries if p.is_dir()],key=lambda p:len(p.parts),reverse=True)
    for path in [*folders,directory,directory.parent]:
        fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)


def work_directory(delivery):
    path = Path(delivery)
    return path.with_name(path.name + '.work')


def split_recording_ranges(source, ranges):
    """Keep omitted transit ticks explicit as cuts rather than apparent continuity."""
    result=[]
    for start,end in ranges:
        first=start
        for index in range(start+1,end):
            if source[index]['step_index'] != source[index-1]['step_index']+1:
                result.append([first,index])
                first=index
        result.append([first,end])
    return result


def export_delivery(work, destination, selections, *, status='complete', error=None, robot_config=None, model_frames=None):
    work, out = Path(work), Path(destination)
    settings = json.loads((work / 'recording.json').read_text())
    if 'capture_setup' in settings and robot_config is None:
        raise ValueError('A sealed robot capture requires its acquisition deployment')
    source = read_frames(work)
    if not selections or not source:
        raise ValueError('No reviewed useful segments to deliver')
    if any((out / name).exists() for name in ('frames.jsonl', 'frames.json', 'rgb', 'depth')):
        raise FileExistsError('Delivery already contains sensor evidence')
    out.mkdir(parents=True, exist_ok=True)
    if status == 'complete' and not any(end - start > 1 for s in selections for start, end in s['keep_ranges']):
        raise ValueError('A completed delivery requires continuous video, not isolated frames')
    frames, segments = [], []
    last = 0
    for selection in selections:
        for start,end in selection['keep_ranges']:
            if not 0 <= start < end <= len(source):
                raise ValueError('Selected range exceeds committed frames')
        ranges=split_recording_ranges(source,selection['keep_ranges'])
        for cut, (start, end) in enumerate(ranges):
            if (status == 'complete' and end - start == 1 and
                    not (selection['segment_id'] == 'initial' and start == 0)):
                raise ValueError('A delivered video interval cannot be a single frame')
            if not last <= start < end <= len(source):
                raise ValueError('Selected ranges overlap, are reordered or exceed committed frames')
            first = len(frames)
            for raw in source[start:end]:
                row = dict(raw, frame_id=len(frames), source_frame_id=raw['frame_id'],
                           source_time_s=raw['time_s'], video_time_s=len(frames)/settings['fps'],
                           rgb_paths={}, depth_paths={})
                for camera in raw['rgb_paths']:
                    rgb = f"rgb/{camera}/{row['frame_id']:06d}.png"
                    depth = (f"depth/{row['frame_id']:06d}.npz" if camera == settings['wrist']
                             else f"depth/{camera}/{row['frame_id']:06d}.npz")
                    for old, new in ((raw['rgb_paths'][camera], rgb), (raw['depth_paths'][camera], depth)):
                        origin = (work / old).resolve(strict=True)
                        if not origin.is_relative_to(work.resolve()):
                            raise ValueError('Source sensor path escapes work directory')
                        target = out / new
                        target.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            os.link(origin, target)
                        except OSError:
                            shutil.copyfile(origin, target)
                    row['rgb_paths'][camera], row['depth_paths'][camera] = rgb, depth
                row['depth_path'] = row['depth_paths'][settings['wrist']]
                frames.append(row)
            name = selection['segment_id'] + (f'_part{cut+1}' if len(ranges) > 1 else '')
            kind = {'overview': 'static_overview', 'object': 'static_closeup'}.get(selection['kind'], selection['kind'])
            segments.append(dict(name=name, kind=kind, object_ids=selection['object_ids'],
                                 objective=selection['objective'], purposes=segment_purposes(selection), start_frame=first,
                                 end_frame_exclusive=len(frames), start_s=first/settings['fps'],
                                 end_s=len(frames)/settings['fps'], source_start_frame=start,
                                 source_end_frame_exclusive=end, review_reason=selection['reason']))
            for target, views in selection.get('reconstruction_evidence', {}).items():
                kept = [dict(v, frame_id=first + v['source_frame_id'] - start)
                        for v in views if start <= v['source_frame_id'] < end]
                if kept:
                    segments[-1].setdefault('reconstruction_evidence', {})[target] = kept
            if 'completion' in selection:
                segments[-1]['completion'] = selection['completion']
            if 'part_ids' in selection:
                segments[-1]['part_ids'] = selection['part_ids']
            last = end
    if frames[0]['source_frame_id'] != 0:
        raise ValueError('Initial inventory and camera/base calibration frame must remain first')
    for filename in ('calibration.json', 'camera_calibrations.json', 'initial_objects.json',
                     'initial_rgb.jpg', 'initial_objects.jpg', 'objects.json', 'observation_plan.json',
                     'articulation_candidates.json', 'articulation_review.json', 'trajectory_receipts.json'):
        if (work / filename).is_file():
            shutil.copyfile(work / filename, out / filename)
    ledger = work / 'capture_control/clarifications.json'
    if ledger.is_file():
        # Preserve the actual exchange, not a claim about demonstrated motion.
        fields = ('question', 'status', 'source_message', 'withdrawal_reason')
        save_json(out / 'articulation_dialogue.json', [
            {k: row[k] for k in fields if k in row} for row in json.loads(ledger.read_text())])
    if robot_config is not None:copy_public_robot(robot_config,out)
    save_json(out / 'recording.json', dict(settings, timeline='Edited useful clips; measured source times retained'))
    data = b''.join((json.dumps(row, default=json_default)+'\n').encode() for row in frames)
    atomic_write(out / 'frames.jsonl', lambda stream: stream.write(data))
    save_json(out / 'frames.json', frames)
    if robot_config is not None:
        from roboeden_robot.recorded_frames import BINDING, capture_binding
        binding, _ = capture_binding(out)
        save_json(out / BINDING, binding)
    save_json(out / 'depth_manifest.json', dict(stride=1, quantity='optical Z metres', storage='float32 NPZ key depth',
              frames=[dict(frame_id=r['frame_id'], time_s=r['time_s'], video_time_s=r['video_time_s'],
                           path=r['depth_path'], depth_paths=r['depth_paths']) for r in frames]))
    save_json(out / 'rgbd_manifest.json', dict(schema_version=1, dense=True, frames=[{k: r[k] for k in
              ('frame_id', 'source_frame_id', 'time_s', 'video_time_s', 'step_index', 'rgb_paths', 'depth_paths')}
              for r in frames]))
    save_json(out / 'segments.json', dict(fps=settings['fps'], ranges='start inclusive, end exclusive', segments=segments))
    save_json(out / 'clip_selection.json', dict(source_frames=len(source), delivered_frames=len(frames), selections=selections,
              mapping='frame_id indexes edited videos; source_frame_id/time_s/step_index are measured source provenance; cuts are not continuous execution'))
    result = dict(status='finalizing', frames=len(frames), duration_s=len(frames)/settings['fps'], segments=segments,
                  error=error, dense_rgbd=True, reconstruction_ready=False,
                  workflow_acceptance='Agent-selected clips; dense delivery export pending')
    if model_frames is not None:
        by_source = {row['source_frame_id']: row for row in frames}
        model_images = {}
        for name, frame in model_frames.items():
            row = by_source[frame]
            model_images[name] = dict(source_frame_id=frame, frame_id=row['frame_id'],
                                      camera=settings['wrist'], rgb_path=row['rgb_paths'][settings['wrist']])
        save_json(out / 'model_images.json', model_images)
        result['model_images'] = 'model_images.json'
    save_json(out / 'result.json', result)
    export_videos(out, frames, settings)
    for camera in frames[0]['rgb_paths']:
        path = out / (('scene_rgb' if camera == settings['wrist'] else camera) + '.mp4')
        video = cv2.VideoCapture(str(path))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.release()
        if count != len(frames):
            raise ValueError('Dense RGB-D/video count mismatch')
    (out / 'evidence').mkdir(exist_ok=True)
    for segment in segments:
        last_row = frames[segment['end_frame_exclusive']-1]
        shutil.copyfile(out / last_row['rgb_paths'][settings['wrist']], out / 'evidence' / (segment['name']+'_end.png'))
    sync_delivery(out)
    result['status'] = status
    result['reconstruction_ready'] = status == 'complete' and error is None
    result['workflow_acceptance'] = ('Agent-selected clips; dense export committed; no second visual review required'
                                     if result['reconstruction_ready'] else 'Incomplete workflow; preserve evidence only')
    save_json(out / 'result.json', result)
    return result


def clean_work_media(work):
    """Only after verified export: useful sensor bytes now exist inside delivery."""
    work = Path(work)
    reviews = []
    for path in (work / 'reviews').glob('*/review.json'):
        reviews.append(json.loads(path.read_text()))
    if reviews:
        save_json(work / 'review_history.json', dict(reviews=reviews, previews='Removed after reviewed delivery export'))
    removed = []
    for name in ('rgb', 'depth', 'reviews'):
        folder = work / name
        if folder.is_dir() and not folder.is_symlink():
            removed.append(dict(directory=name, files=sum(p.is_file() for p in folder.rglob('*'))))
            shutil.rmtree(folder)
    save_json(work / 'media_cleanup.json', dict(removed=removed, source='Reviewed work media only; committed useful samples retained in delivery'))
