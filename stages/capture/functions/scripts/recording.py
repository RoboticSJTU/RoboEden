"""Durable sensor journal and offline recovery. Never controls the robot."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np


def json_default(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_json(path, value):
    data = (json.dumps(value, default=json_default, ensure_ascii=False, indent=2) + '\n').encode()
    atomic_write(path, lambda stream: stream.write(data))


def read_frames(directory):
    """Accept complete records only; ignore a torn final append, never a bad interior row."""
    path = Path(directory) / 'frames.jsonl'
    rows = []
    with path.open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):
                break
            row = json.loads(line)
            if row['frame_id'] != len(rows):
                raise ValueError('Non-contiguous sensor journal')
            rows.append(row)
    return rows


class FrameJournal:
    def __init__(self, directory, *, wrist, fps, capture_setup=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.wrist = wrist
        self.count = 0
        self._lock = (self.directory / 'recording.lock').open('ab')
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Existing evidence cannot be appended to or silently replayed.
            with (self.directory / 'frames.jsonl').open('xb'):
                pass
        except BaseException:
            self._lock.close()
            raise
        settings = dict(schema_version=1, wrist=wrist, fps=fps)
        if capture_setup is not None:
            settings.update(capture_setup=capture_setup, frame_binding='frame_binding.json')
        save_json(self.directory / 'recording.json', settings)

    def close(self):
        self._lock.close()

    def append(self, row, images):
        row = dict(row, frame_id=self.count, rgb_paths={}, depth_paths={})
        for name, frame in images.items():
            if not name or Path(name).name != name or name in ('.', '..'):
                raise ValueError('Camera name must be a single path component')
            rgb = f'rgb/{name}/{self.count:06d}.png'
            depth = (f'depth/{self.count:06d}.npz' if name == self.wrist
                     else f'depth/{name}/{self.count:06d}.npz')
            ok, encoded = cv2.imencode('.png', cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise OSError('RGB encoding failed')
            atomic_write(self.directory / rgb, lambda stream: stream.write(encoded.tobytes()))
            atomic_write(self.directory / depth, lambda stream: np.savez_compressed(stream, depth=frame.depth))
            row['rgb_paths'][name] = rgb
            row['depth_paths'][name] = depth
        row['depth_path'] = row['depth_paths'][self.wrist]
        data = (json.dumps(row, default=json_default) + '\n').encode()
        with (self.directory / 'frames.jsonl').open('ab') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self.count += 1
        return row


def export_videos(directory, frames, settings):
    """Build replaceable viewing copies only after sensor data and indices are safe."""
    out = Path(directory)
    if not frames:
        return
    for name in frames[0]['rgb_paths']:
        target = out / (('scene_rgb' if name == settings['wrist'] else name) + '.mp4')
        temporary = target.with_suffix('.partial.mp4')
        try:
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-threads', '2', '-framerate',
                            str(settings['fps']), '-i', str(out / 'rgb' / name / '%06d.png'),
                            '-frames:v', str(len(frames)), '-an', '-c:v', 'libx264',
                            '-threads', '2', '-preset', 'fast', '-crf', '18', '-pix_fmt',
                            'yuv420p', '-movflags', '+faststart', str(temporary)], check=True)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def recover(directory, *, status='incomplete', error='Offline recovery after interruption', videos=False):
    """Index committed measurements only. Recovery is not resume or workflow acceptance."""
    out = Path(directory)
    frames = read_frames(out)
    settings = json.loads((out / 'recording.json').read_text())
    segments_path = out / 'segments.json'
    segments = json.loads(segments_path.read_text())['segments'] if segments_path.exists() else []
    active = out / 'active_segment.json'
    if active.exists():
        segment = json.loads(active.read_text())
        start = segment['start_frame']
        if not any(s['name'] == segment['name'] and s['start_frame'] == start for s in segments):
            segments.append(dict(segment, kind=segment['kind'] + '_incomplete',
                                 end_frame_exclusive=len(frames), start_s=start/settings['fps'],
                                 end_s=len(frames)/settings['fps'], completion='No completed trajectory receipt'))
    save_json(out / 'frames.json', frames)
    save_json(out / 'depth_manifest.json', dict(stride=1, quantity='optical Z metres',
              storage='float32 NPZ key depth', frames=[dict(path=f['depth_path'], **{k: f[k] for k in
              ('frame_id', 'time_s', 'depth_path', 'depth_paths')}) for f in frames]))
    save_json(out / 'rgbd_manifest.json', dict(schema_version=1, frames=[{k: f[k] for k in
              ('frame_id', 'time_s', 'step_index', 'rgb_paths', 'depth_paths')} for f in frames]))
    save_json(segments_path, dict(fps=settings['fps'], ranges='start inclusive, end exclusive', segments=segments))
    result = dict(status=status, error=error, frames=len(frames), duration_s=len(frames)/settings['fps'],
                  segments=segments, metadata_source='Committed measured sensor journal; no interpolation',
                  reconstruction_ready=False, workflow_acceptance='Separate visual and delivery review required')
    save_json(out / 'result.json', result)
    if videos:
        export_videos(out, frames, settings)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--videos', action='store_true', help='Also regenerate viewing videos from committed RGB')
    args = parser.parse_args()
    with (args.directory / 'recording.lock').open('ab') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Recording is still owned by a live process; stop it and wait before recovery')
        result_path = args.directory / 'result.json'
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            if previous.get('status') in ('complete', 'inventory_only'):
                parser.error('Refusing to downgrade a finished recording; recovery is for interrupted output')
        print(json.dumps(recover(args.directory, videos=args.videos)))


if __name__ == '__main__':
    main()
