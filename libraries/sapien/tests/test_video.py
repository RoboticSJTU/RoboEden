"""Small real-encoder checks; scene recordings belong in validation examples."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from roboeden_sapien import CameraFrame, SceneVideoRecorder
from roboeden_sapien import video


def frame(color=(180, 50, 20), *, width=64, height=48, x=0):
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = color
    K = np.array([[40., 0., width / 2], [0., 40., height / 2], [0., 0., 1.]])
    T = np.eye(4)
    T[0, 3] = x
    return CameraFrame(rgb, np.ones((height, width), dtype=np.float32), K, T)


@pytest.fixture
def ffmpeg():
    try:
        return video._ffmpeg()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def test_multiview_video_contains_all_frames_and_calibration(tmp_path, ffmpeg):
    directory = tmp_path / 'views'
    with SceneVideoRecorder(directory, fps=6) as recorder:
        for index in range(4):
            recorder.write({'front': frame(x=index / 10), 'side': frame((10, 170, 70))}, sim_time=index / 12)
    result = json.loads((directory / 'manifest.json').read_text())
    assert result['complete'] and result['codec'] == 'h264' and result['pixel_format'] == 'yuv420p'
    assert result['frame_count'] == 4 and result['duration_s'] == pytest.approx(4 / 6)
    assert [entry['sim_time'] for entry in result['frames']] == [index / 12 for index in range(4)]
    assert result['frames'][-1]['cameras']['front']['T_world_camera'][0][3] == pytest.approx(.3)
    for name, expected in [('front', (180, 50, 20)), ('side', (10, 170, 70))]:
        camera = result['cameras'][name]
        assert (camera['width'], camera['height']) == (64, 48)
        assert (directory / camera['thumbnail']).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        decoded = subprocess.run([ffmpeg, '-v', 'error', '-i', str(directory / camera['video']),
                                  '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1'],
                                 check=True, capture_output=True).stdout
        images = np.frombuffer(decoded, dtype=np.uint8).reshape((-1, 48, 64, 3))
        assert len(images) == 4
        assert np.abs(images.astype(float) - expected).mean() < 5
    snapshot = recorder.manifest
    snapshot['cameras'].clear()
    assert set(recorder.close()['cameras']) == {'front', 'side'}
    with pytest.raises(RuntimeError, match='closed'):
        recorder.write({'front': frame()})


def test_capture_uses_selected_cameras_without_stepping(tmp_path, ffmpeg):
    class Scene:
        def capture_observation(self, cameras):
            assert cameras == ('side',)
            return {'side': frame()}

        def get_scene_state(self):
            return {'sim_time': 2.5}

    with SceneVideoRecorder(tmp_path / 'selected', cameras=['side']) as recorder:
        observed = recorder.capture(Scene())
        assert isinstance(observed['side'], CameraFrame)
        recorder.write({'side': frame(), 'unused': frame()}, sim_time=2.5)
    assert recorder.manifest['frames'][0]['sim_time'] == 2.5
    assert set(recorder.manifest['cameras']) == {'side'}


def test_validation_preserves_previous_frames(tmp_path, ffmpeg):
    with SceneVideoRecorder(tmp_path / 'invalid') as recorder:
        recorder.write({'front': frame()}, sim_time=1)
        for frames, timestamp in [({'front': frame(width=32)}, 2),
                                  ({'other': frame()}, 2),
                                  ({'front': frame()}, .5),
                                  ({'front': frame()}, float('nan'))]:
            with pytest.raises(ValueError):
                recorder.write(frames, sim_time=timestamp)
        recorder.write({'front': frame()}, sim_time=1)
    assert recorder.manifest['frame_count'] == 2
    assert recorder.manifest['complete']


@pytest.mark.parametrize('cameras', [['../escape'], ['front', 'front'], [], ['left/right']])
def test_unsafe_camera_names_rejected(tmp_path, cameras):
    with pytest.raises(ValueError):
        SceneVideoRecorder(tmp_path / 'bad', cameras=cameras)
    assert not (tmp_path / 'bad').exists()


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf'), True])
def test_invalid_fps_rejected_before_output(tmp_path, fps):
    with pytest.raises(ValueError):
        SceneVideoRecorder(tmp_path / 'bad', fps=fps)
    assert not (tmp_path / 'bad').exists()


def test_existing_output_is_not_overwritten(tmp_path, ffmpeg):
    (tmp_path / 'keep.txt').write_text('original')
    with pytest.raises(FileExistsError):
        SceneVideoRecorder(tmp_path)
    assert (tmp_path / 'keep.txt').read_text() == 'original'


def test_invalid_frame_and_empty_recording(tmp_path, ffmpeg):
    with SceneVideoRecorder(tmp_path / 'empty') as recorder:
        with pytest.raises(ValueError, match='even'):
            recorder.write({'front': frame(width=31)})
        bad = frame()
        bad.K[0, 0] = np.nan
        with pytest.raises(ValueError, match='calibration'):
            recorder.write({'front': bad})
    assert recorder.manifest['frame_count'] == 0
    assert list((tmp_path / 'empty').iterdir()) == [tmp_path / 'empty' / 'manifest.json']


def test_failed_encoder_leaves_incomplete_manifest(tmp_path, monkeypatch):
    executable = shutil.which('false')
    if executable is None:
        pytest.skip('requires a local executable that exits with failure')
    monkeypatch.setattr(video, '_ffmpeg', lambda: executable)
    with pytest.raises(RuntimeError):
        with SceneVideoRecorder(tmp_path / 'failed') as recorder:
            recorder.write({'front': frame()})
    result = json.loads((tmp_path / 'failed' / 'manifest.json').read_text())
    assert not result['complete'] and result['error']


def test_public_recorder_import_does_not_load_native_engines():
    script = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'sapien', 'torch', 'imageio_ffmpeg'}:
        raise AssertionError('unexpected optional import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from roboeden_sapien import SceneVideoRecorder
assert callable(SceneVideoRecorder)
'''
    subprocess.run([sys.executable, '-c', script], check=True, capture_output=True, text=True)
