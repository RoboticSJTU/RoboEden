"""Lazy GraspGenX proposals; native confidence never selects or ranks grasps."""
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

import numpy as np

_NETWORK_LOCK = threading.RLock()


class NetworkProposals:
    def __init__(self, gripper_directory, source, checkpoints):
        self.directory = Path(gripper_directory)
        self.source = Path(source).resolve()
        self.checkpoints = Path(checkpoints).resolve()
        self.sampler = None
        self.sampler_class = None

    @property
    def initialized(self):
        return self.sampler is not None

    def _initialize(self):
        if self.initialized:
            return
        if not (self.source/'graspgenx/grasp_server.py').is_file():
            raise FileNotFoundError(f'Missing GraspGenX source: {self.source}')
        for directory in ('gen', 'dis'):
            if not (self.checkpoints/directory).is_dir():
                raise FileNotFoundError(f'Missing GraspGenX checkpoint directory: {self.checkpoints/directory}')
        from roboeden_robot.config import local_path
        profile = json.loads((self.directory/'robot_config.json').read_text())
        descriptor = json.loads(local_path(profile['graspgenx_config'], self.directory).read_text())
        for filename, expected in descriptor['source_sha256'].items():
            path = local_path(filename, self.directory)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Stale GraspGenX gripper descriptor: {path}')
        if str(self.source) not in sys.path:
            sys.path.insert(0, str(self.source))
        # Upstream's import hook downloads default resources unless explicitly
        # pointed at existing directories. The sampler uses our own sweep.
        environment = {'GRASPGENX_GRIPPER_CFG_DIR': str(self.directory),
                       'GRASPGENX_CHECKPOINT_DIR': str(self.checkpoints.parent)}
        previous = {key: os.environ.get(key) for key in environment}
        try:
            os.environ.update(environment)
            from graspgenx.grasp_server import GraspGenXSampler
            from graspgenx.utils.checkpoint_io import load_model_cfg
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        module_path = Path(sys.modules[GraspGenXSampler.__module__].__file__).resolve()
        if not module_path.is_relative_to(self.source):
            raise RuntimeError(f'GraspGenX already imported from a different checkout: {module_path}')
        sampler = GraspGenXSampler.from_sweep_volume(
            load_model_cfg(self.checkpoints/'gen', self.checkpoints/'dis'), descriptor['sweep'])
        self.sampler_class, self.sampler = GraspGenXSampler, sampler

    def generate(self, points, seed, count, chunk):
        import torch
        with _NETWORK_LOCK, torch.random.fork_rng(devices=[0]):
            state = np.random.get_state()
            try:
                self._initialize()
                torch.manual_seed(seed)
                np.random.seed(seed)
                return self._sample(points, count, chunk)
            finally:
                np.random.set_state(state)

    def _sample(self, points, count, chunk):
        import torch
        poses, scores = [], []
        with torch.inference_mode():
            for start in range(0, count, chunk):
                n = min(chunk, count-start)
                generated, confidence = self.sampler_class.run_inference(points, self.sampler,
                    grasp_threshold=-1., num_grasps=n, topk_num_grasps=n, min_grasps=1, max_tries=1)
                generated = generated.detach().cpu().numpy().reshape(-1, 4, 4)
                confidence = confidence.detach().float().cpu().numpy().reshape(-1)
                if len(generated) != len(confidence) or len(generated) > n:
                    raise RuntimeError('Native proposal output does not match requested budget')
                poses.append(generated)
                scores.append(confidence)
        poses = np.concatenate(poses).astype(np.float32)
        scores = np.concatenate(scores).astype(np.float32)
        order = np.lexsort(poses.reshape(len(poses), 16).T[::-1]) if len(poses) else np.empty(0, np.int64)
        return poses[order], scores[order]
