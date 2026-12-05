"""Load synchronized public observations without connecting to a simulator."""
from pathlib import Path
import hashlib
import json
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Recording:
    def __init__(self, bundle):
        bundle = Path(bundle).resolve()
        self.bundle = bundle
        entry = read(bundle / 'bundle.json')
        relative = entry.get('recording')
        if not relative or Path(relative).is_absolute():
            raise ValueError('Bundle lacks a portable recording entry')
        manifest_path = (bundle / relative).resolve(strict=True)
        if not manifest_path.is_relative_to(bundle):
            raise ValueError('Recording escapes bundle')
        self.root = manifest_path.parent
        self.manifest = read(manifest_path)
        if self.manifest['schema'] != 'roboeden-recording-validation-v1':
            raise ValueError('Unsupported recording schema')
        self.identity = digest(manifest_path)
        self.frames = read(self.file(self.manifest['frames']))
        self.by_id = {f['frame_id']: f for f in self.frames}
        if not self.frames or len(self.by_id) != len(self.frames):
            raise ValueError('Empty or duplicate frame identities')
        self.calibrations = read(self.file(self.manifest['calibrations']))
        self.segments = read(self.file(self.manifest['segments']))['segments']

    def file(self, name):
        if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Recording resources must be relative')
        path = (self.root / name).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError('Recording resource escapes root')
        expected = self.manifest['sha256'].get(name)
        if expected is None or digest(path) != expected:
            raise ValueError('Missing or changed recording resource: ' + name)
        return path

    def frame(self, frame_id):
        if frame_id not in self.by_id:
            raise ValueError('Unknown recorded frame: ' + str(frame_id))
        return self.by_id[frame_id]

    def describe(self, frame_id):
        frame = self.frame(frame_id)
        return dict(frame_id=frame_id, source_frame_id=frame.get('source_frame_id'),
            source_time_s=frame['time_s'], video_time_s=frame['video_time_s'],
            step_index=frame['step_index'], robot_base_link=frame['robot_base_link'],
            joints=frame['joints'], joint_order=self.manifest['joint_order'],
            T_world_root=frame['T_world_root'], T_world_camera=frame['T_world_camera'],
            rgb_paths=frame['rgb_paths'], depth_paths=frame['depth_paths'],
            segments=[s for s in self.segments if s['start_frame'] <= frame_id < s['end_frame_exclusive']],
            recording_manifest_sha256=self.identity)

    def robot(self):
        from roboeden_robot import RobotRegistry
        root = self.root / self.manifest['robot_configs']
        # Verify deployment before allowing its native model binding to load.
        for name in self.manifest['sha256']:
            if name.startswith(self.manifest['robot_configs'] + '/'):
                self.file(name)
        return RobotRegistry(root, robot_id=self.manifest['robot_id']).robot(
            self.manifest['robot_id'], camera_config=self.manifest['camera_config'])

    def observation(self, frame_id, robot):
        from PIL import Image
        from robot_interface.types import RGBDImage, RobotState, Observation
        frame = self.frame(frame_id)
        params = robot.get_parameters()
        q = np.asarray(frame['joints'], dtype=float)
        names = self.manifest['joint_order']
        if q.shape != (len(names),) or len(set(names)) != len(names) or not np.isfinite(q).all():
            raise ValueError('Invalid measured joint correspondence')
        positions = dict(zip(names, q))
        arm_names = tuple(params['arm_joint_names'])
        fingers = params['gripper_joint_names']
        openings = [(positions[n] - params['gripper']['close'][n]) /
                    (params['gripper']['open'][n] - params['gripper']['close'][n])
                    for n in fingers if params['gripper']['open'][n] != params['gripper']['close'][n]]
        if not openings or min(openings) < -0.05 or max(openings) > 1.05:
            raise ValueError('Gripper state does not match calibrated endpoints')
        images = []
        if set(frame['rgb_paths']) != set(frame['depth_paths']):
            raise ValueError('Missing synchronized depth')
        for camera, rgb_path in frame['rgb_paths'].items():
            rgb = np.array(Image.open(self.file(rgb_path)).convert('RGB'))
            with np.load(self.file(frame['depth_paths'][camera]), allow_pickle=False) as data:
                depth = np.asarray(data['depth'], dtype=np.float32)
            cal = self.calibrations[camera]
            if rgb.shape != (cal['height'], cal['width'], 3) or depth.shape != rgb.shape[:2]:
                raise ValueError('Recorded image/calibration dimensions differ')
            images.append(RGBDImage(camera, rgb, depth,
                {'pixel_center_offset': cal['pixel_center_offset']}))
        state = RobotState(arm_names, np.array([positions[n] for n in arm_names]),
            np.zeros(len(arm_names)), np.array([positions[n] for n in fingers]),
            float(np.clip(np.mean(openings), 0, 1)),
            {'velocity_source': 'unavailable; zero placeholder, not a dynamic replay'})
        if frame['robot_base_link'] != params['root_link']:
            raise ValueError('Robot root identity mismatch')
        return Observation(images, state, frame['step_index'], frame['time_s'],
            np.array(frame['T_world_root']), frame['robot_base_link'],
            {'observation_id': f'recording:{self.identity}:{frame_id}', 'source': 'recorded_measured_state'})

    def context(self, frame_id, robot):
        observation = self.observation(frame_id, robot)
        context = robot.capture_context(observation, observation_id=observation.extras['observation_id'])
        frame = self.frame(frame_id)
        for name, image in context.images.items():
            if not np.allclose(image.T_world_camera, frame['T_world_camera'][name], atol=1e-5, rtol=0):
                raise ValueError('Recorded camera pose and calibrated FK disagree: ' + name)
            if not np.allclose(image.K, self.calibrations[name]['K'], atol=1e-5, rtol=0):
                raise ValueError('Recorded camera intrinsics and deployment disagree: ' + name)
        return observation, context


def select_diverse(recording, candidates, limit=4):
    """Farthest-first among visually approved candidates, not semantic recognition.

    User tags represent observed target/initial-state differences. Camera translation,
    rotation and measured arm state break ties; time separation alone is not diversity.
    """
    if not 1 <= limit <= 4:
        raise ValueError('Select between one and four frames')
    if any(c.get('suitable') is not True or not c.get('reason') for c in candidates):
        raise ValueError('Review candidate suitability and record its reason first')
    if len({c['frame_id'] for c in candidates}) != len(candidates):
        raise ValueError('Duplicate candidate frames')
    if not candidates:
        return []
    def distance(a, b):
        fa, fb = recording.frame(a['frame_id']), recording.frame(b['frame_id'])
        common = set(fa['T_world_camera']) & set(fb['T_world_camera'])
        if not common:
            raise ValueError('No common calibrated view for diversity comparison')
        view = 0.0
        for name in common:
            ta, tb = np.array(fa['T_world_camera'][name]), np.array(fb['T_world_camera'][name])
            view = max(view, np.linalg.norm(ta[:3,3] - tb[:3,3]) / .15 +
                       np.linalg.norm(ta[:3,:3] - tb[:3,:3], ord='fro'))
        joint = np.linalg.norm(np.array(fa['joints']) - np.array(fb['joints'])) / np.sqrt(len(fa['joints']))
        tags = float(a.get('variation') != b.get('variation'))
        return view + joint + tags
    # Start with an extreme pair rather than the first adjacent video frames.
    if len(candidates) == 1:
        return candidates[:1]
    pairs = [(distance(a,b),i,j) for i,a in enumerate(candidates) for j,b in enumerate(candidates) if j > i]
    _, i, j = max(pairs)
    selected = [candidates[i]]
    while len(selected) < min(limit, len(candidates)):
        remaining = [c for c in candidates if c not in selected]
        best = max(remaining, key=lambda c: min(distance(c,s) for s in selected))
        if min(distance(best,s) for s in selected) < 1e-6:
            break
        selected.append(best)
    return selected
