"""Calibrated RGB recording for native SAPIEN scenes.

Recording only observes a scene; callers choose when to advance it.  The MP4
plays at ``fps`` while the manifest retains each capture's simulation time.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import zlib

import numpy as np

from .scene import CameraFrame


def _camera_names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)):
        raise TypeError('cameras must be a sequence of camera names, not a string')
    selected = tuple(names)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Select at least one unique camera name')
    if any(not isinstance(name, str) or
           not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) for name in selected):
        raise ValueError('Camera names must start with an ASCII letter or digit and use only letters, digits, _, -, .')
    return selected


def _ffmpeg() -> str:
    executable = shutil.which('ffmpeg')
    if executable is not None:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            'Video recording requires a local ffmpeg executable with libx264, '
            'or install roboeden-sapien[video]. No binary is downloaded at runtime.'
        ) from exc


def _png(path: Path, rgb: np.ndarray) -> None:
    """Write a lossless RGB thumbnail without an imaging dependency."""
    height, width, _ = rgb.shape

    def chunk(kind, payload):
        return struct.pack('!I', len(payload)) + kind + payload + struct.pack('!I', zlib.crc32(kind + payload) & 0xffffffff)

    scanlines = b''.join(b'\0' + row.tobytes() for row in rgb)
    data = (b'\x89PNG\r\n\x1a\n' +
            chunk(b'IHDR', struct.pack('!IIBBBBB', width, height, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(scanlines)) + chunk(b'IEND', b''))
    with path.open('xb') as stream:
        stream.write(data)


class _Encoder:
    def __init__(self, executable: str, path: Path, size: tuple[int, int], fps: float):
        self.errors = tempfile.TemporaryFile()
        width, height = size
        try:
            self.process = subprocess.Popen(
                [executable, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                 '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
                 '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                 '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
                 '-threads', '1', '-movflags', '+faststart', str(path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.errors)
        except BaseException:
            self.errors.close()
            raise

    def write(self, rgb: np.ndarray) -> None:
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self) -> None:
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise RuntimeError('ffmpeg did not finalize the recording within 60 seconds')
            if code:
                self.errors.seek(0)
                detail = self.errors.read().decode('utf-8', errors='replace').strip()
                raise RuntimeError(f'ffmpeg encoding failed (exit {code}): {detail}')
        finally:
            self.errors.close()


class SceneVideoRecorder:
    """Stream selected cameras to browser-playable MP4 files and calibration JSON.

    ``directory`` must be absent or empty. ``cameras=None`` freezes all cameras
    from the first write; an explicit sequence selects a subset of input frames.
    Camera names must match ``[A-Za-z0-9][A-Za-z0-9_.-]*``. RGB is uint8 H×W×3,
    with positive even dimensions, which remain fixed per camera. ``K`` is 3×3
    and ``T_world_camera`` is 4×4, both finite and recorded for every frame.

    Equal timestamps can represent a pause. Simulation times must otherwise be
    nondecreasing; omitted times are null. Playback always uses the fixed fps
    without interpolation or automatic resampling. Recording never steps a
    scene and does not save depth/segmentation. A local ffmpeg with libx264 or
    the optional ``video`` extra is required; no runtime downloads occur.

    Input errors raise TypeError/ValueError before appending a frame. Existing
    output raises FileExistsError. Encoding errors raise RuntimeError and retain
    an incomplete manifest for diagnosis. Always close or use a context manager.
    """

    def __init__(self, directory: str | Path, *, cameras: Sequence[str] | None = None,
                 fps: float = 12):
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError('fps must be a finite positive number')
        self.fps = float(fps)
        self.directory = Path(directory)
        self.cameras = None if cameras is None else _camera_names(cameras)
        self._executable = _ffmpeg()
        self._writers: dict[str, _Encoder] = {}
        self._frames: list[dict] = []
        self._camera_info: dict[str, dict] = {}
        self._closed = False
        self._failure: str | None = None
        self._last_sim_time: float | None = None
        if self.directory.exists():
            if not self.directory.is_dir() or any(self.directory.iterdir()):
                raise FileExistsError(f'Recording directory must be absent or empty: {self.directory}')
        else:
            self.directory.mkdir(parents=True)

    @property
    def manifest(self) -> dict:
        """Return a detached snapshot; ``complete`` becomes true after clean close."""
        result = dict(schema_version=1, format='mp4', codec='h264', pixel_format='yuv420p',
                      complete=self._closed and self._failure is None, fps=self.fps,
                      frame_count=len(self._frames), duration_s=len(self._frames) / self.fps,
                      timestamp_unit='seconds', camera_coordinates='OpenCV: x right, y down, z forward',
                      playback='fixed fps; simulation timestamps are metadata, no resampling',
                      cameras=self._camera_info, frames=self._frames)
        if self._failure is not None:
            result['error'] = self._failure
        return deepcopy(result)

    def capture(self, scene) -> dict[str, CameraFrame]:
        """Observe selected scene cameras once and append RGB with scene sim_time."""
        self._check_open()
        frames = scene.capture_observation(self.cameras)
        self.write(frames, sim_time=scene.get_scene_state()['sim_time'])
        return frames

    def _check_open(self) -> None:
        if self._closed or self._failure is not None:
            raise RuntimeError('Recorder is closed or failed')

    def write(self, frames: Mapping[str, CameraFrame], *, sim_time: float | None = None) -> None:
        """Append already captured frames, avoiding a second scene render.

        ``sim_time`` is nonnegative seconds or None. An explicit camera selection
        ignores other input cameras; otherwise the camera set must stay fixed.
        """
        self._check_open()
        if not isinstance(frames, Mapping):
            raise TypeError('frames must be a mapping of camera names to CameraFrame')
        selected = self.cameras or _camera_names(tuple(frames))
        if any(name not in frames for name in selected):
            raise ValueError('Input is missing a selected camera')
        if self._writers and self.cameras is None and set(frames) != set(self._camera_info):
            raise ValueError('Input camera set must remain unchanged')
        if sim_time is not None:
            if isinstance(sim_time, bool) or not isinstance(sim_time, (int, float)) or not math.isfinite(sim_time) or sim_time < 0:
                raise ValueError('sim_time must be finite nonnegative seconds or None')
            sim_time = float(sim_time)
            if self._last_sim_time is not None and sim_time < self._last_sim_time:
                raise ValueError('sim_time must not decrease')
        checked = {}
        for name in selected:
            frame = frames[name]
            if not isinstance(frame, CameraFrame):
                raise TypeError('Each frame must be a shared roboeden_sapien.CameraFrame')
            rgb = np.asarray(frame.rgb)
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError('RGB must be a uint8 array with shape (height, width, 3)')
            height, width, _ = rgb.shape
            if min(width, height) <= 0 or width % 2 or height % 2:
                raise ValueError('MP4 yuv420p requires positive even width and height')
            if name in self._camera_info and (width, height) != (self._camera_info[name]['width'], self._camera_info[name]['height']):
                raise ValueError(f'Camera {name} dimensions changed during recording')
            K, T = np.asarray(frame.K, dtype=float), np.asarray(frame.T_world_camera, dtype=float)
            if K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all():
                raise ValueError('Camera calibration must contain finite K (3,3) and T_world_camera (4,4)')
            checked[name] = (rgb, K.tolist(), T.tolist())
        try:
            for name, (rgb, K, T) in checked.items():
                if name not in self._writers:
                    height, width, _ = rgb.shape
                    video, thumbnail = name + '.mp4', name + '.png'
                    self._writers[name] = _Encoder(self._executable, self.directory / video, (width, height), self.fps)
                    _png(self.directory / thumbnail, rgb)
                    self._camera_info[name] = dict(video=video, thumbnail=thumbnail, width=width, height=height,
                                                   K=K, T_world_camera=T)
                self._writers[name].write(rgb)
        except (OSError, RuntimeError) as exc:
            self._failure = f'{type(exc).__name__}: {exc}'
            try:
                self.close()
            except RuntimeError:
                pass
            raise RuntimeError(f'Failed to record camera frames: {exc}') from exc
        self._frames.append(dict(frame_index=len(self._frames), video_time=len(self._frames) / self.fps,
                                 sim_time=sim_time, cameras={name: dict(K=K, T_world_camera=T)
                                                          for name, (_, K, T) in checked.items()}))
        if sim_time is not None:
            self._last_sim_time = sim_time

    def close(self) -> dict:
        """Finalize all MP4s, write manifest.json, and return a detached manifest.

        Repeated calls return the same result. No frames produces only an empty
        manifest. Encoding failures preserve an incomplete manifest then raise.
        """
        if self._closed:
            return self.manifest
        failures = []
        for name, writer in self._writers.items():
            try:
                writer.close()
            except (OSError, RuntimeError) as exc:
                failures.append(f'{name}: {exc}')
        if failures:
            detail = '; '.join(failures)
            self._failure = f'{self._failure}; {detail}' if self._failure else detail
        self._closed = True
        manifest = self.manifest
        with (self.directory / 'manifest.json').open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write('\n')
        if failures:
            raise RuntimeError(self._failure)
        return manifest

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is not None:
            self._failure = f'{exc_type.__name__}: {exc}'
        try:
            self.close()
        except (OSError, RuntimeError) as close_error:
            if exc is None:
                raise
            exc.add_note(f'Video finalization also failed: {close_error}')
        return False
