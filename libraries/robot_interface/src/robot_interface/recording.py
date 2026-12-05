"""Optional simulator-independent, per-step disk recording."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any
import numpy as np


@dataclass(frozen=True)
class OutputConfig:
    enabled: bool = False
    directory: str = 'bridge_records'
    depth_min_m: float = 0.0
    depth_max_m: float = 3.0

    def __post_init__(self):
        if not (np.isfinite(self.depth_min_m) and np.isfinite(self.depth_max_m)
                and 0 <= self.depth_min_m < self.depth_max_m):
            raise ValueError('Depth display range must satisfy 0 <= min < max, in metres')


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError('Recording extras must be JSON-compatible, got ' + type(value).__name__)


def _write_json(path, value):
    path.write_text(json.dumps(value, default=_json_default, ensure_ascii=False,
                               indent=2, allow_nan=False) + '\n', encoding='utf-8')


class StepRecorder:
    def __init__(self, config):
        # Resolve the optional dependency before any simulation step is executed.
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Recording requires: pip install 'robot-interface[recording]'") from exc
        self._image = Image
        self.config = config
        root = Path(config.directory).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        self.run_directory = Path(tempfile.mkdtemp(prefix='run_', dir=str(root)))
        self._episode = -1
        self._sequence = 0

    def _observation(self, directory, obs):
        images = []
        for index, image in enumerate(obs.images):
            # Numeric paths avoid collisions and path traversal through camera names.
            camera_dir = directory / ('camera_{:03d}'.format(index))
            camera_dir.mkdir()
            self._image.fromarray(image.rgb).save(camera_dir / 'rgb.png')
            depth = np.asarray(image.depth)
            valid = np.isfinite(depth) & (depth > 0)
            gray = np.zeros(depth.shape, dtype=np.uint8)
            normalized = np.clip((depth[valid] - self.config.depth_min_m) /
                                 (self.config.depth_max_m - self.config.depth_min_m), 0, 1)
            gray[valid] = (1 + np.rint(254 * (1 - normalized))).astype(np.uint8)
            self._image.fromarray(gray).save(camera_dir / 'depth.png')
            np.save(camera_dir / 'depth_m.npy', depth, allow_pickle=False)
            images.append({'name': image.name, 'rgb': camera_dir.name + '/rgb.png',
                           'depth': camera_dir.name + '/depth.png',
                           'depth_m': camera_dir.name + '/depth_m.npy', 'extras': image.extras})
        return {'images': images, 'robot_state': asdict(obs.robot_state),
                'robot_base_pose_world': obs.robot_base_pose_world,
                'robot_base_link': obs.robot_base_link,
                'step_index': obs.step_index, 'sim_time': obs.sim_time, 'extras': obs.extras}

    def reset(self, obs, robot_info, seed):
        self._episode += 1
        self._sequence = 0
        self._episode_dir = self.run_directory / ('episode_{:06d}'.format(self._episode))
        self._episode_dir.mkdir()
        _write_json(self._episode_dir / 'metadata.json', {
            'schema_version': 3, 'action_layout': 'arm_positions_then_normalized_gripper', 'gripper_range': [0.0, 1.0], 'seed': seed, 'robot_info': asdict(robot_info),
            'depth_visualization': {'min_m': self.config.depth_min_m,
                'max_m': self.config.depth_max_m, 'near_gray': 255,
                'far_gray': 1, 'invalid_gray': 0},
        })
        initial = self._episode_dir / 'reset'
        initial.mkdir()
        _write_json(initial / 'output.json', self._observation(initial, obs))

    def step(self, command, result):
        self._sequence += 1
        destination = self._episode_dir / ('step_{:06d}'.format(self._sequence))
        pending = Path(tempfile.mkdtemp(prefix='.pending_', dir=str(self._episode_dir)))
        try:
            _write_json(pending / 'input.json', asdict(command))
            observation = self._observation(pending, result.observation)
            _write_json(pending / 'output.json', {
                'observation': observation, 'reward': result.reward,
                'terminated': result.terminated, 'truncated': result.truncated,
                'success': result.success, 'done': result.done, 'extras': result.extras,
            })
            pending.rename(destination)
        except Exception:
            shutil.rmtree(pending, ignore_errors=True)
            raise
