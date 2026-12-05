"""Native SAPIEN loading, unloaded settling and visual evidence for the rack."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from roboeden_sapien import CameraConfig, ObjectConfig, Scene, SceneConfig

ROOT = Path(__file__).resolve().parent


def camera(eye, target):
    eye, target = np.array(eye, float), np.array(target, float)
    forward = target-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, down, forward])
    pose[:3, 3] = eye
    return pose.tolist()


def validate(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    info = json.loads((ROOT/'manifest.json').read_text())
    config = ObjectConfig(name='rack', shape='mesh', body_type='static',
        visual_mesh=str(ROOT/info['visual_mesh']),
        collision_meshes=[str(ROOT/p) for p in info['collision_meshes']], density=750, friction=.7)
    with Scene(SceneConfig()) as scene:
        scene.add_object(config)
        for name, eye in [('front', [-.65, .28, .32]), ('side', [.6, -.25, .34])]:
            scene.add_camera(CameraConfig(name=name, width=960, height=960,
                K=[[1950, 0, 480], [0, 1950, 480], [0, 0, 1]],
                T_parent_camera=camera(eye, [0, 0, .14])))
        for name, frame in scene.capture_observation().items():
            Image.fromarray(frame.rgb).save(output/f'{name}.png')
    with Scene(SceneConfig()) as scene:
        pose = np.eye(4)
        pose[2, 3] = .01
        scene.add_object(config.model_copy(update={'body_type': 'dynamic', 'T_world_object': pose.tolist()}))
        scene.step_simulation(1200)
        final = scene.get_object_pose('rack')
    result = dict(native_load_pass=True, collision_components=len(info['collision_meshes']),
        unloaded_settle_pass=bool(abs(final[2, 3]) < .002 and final[2, 2] > .999),
        final_bottom_height_m=float(final[2, 3]), upright_axis_z=float(final[2, 2]),
        boundary='Unloaded settling only. No robot manipulation or loaded hanging validation.')
    (output/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    assert result['unloaded_settle_pass']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    validate(parser.parse_args().output.resolve())
