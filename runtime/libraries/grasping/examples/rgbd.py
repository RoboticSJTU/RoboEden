"""Run the public API on a recorded RGB-D fixture and export all candidates."""
import argparse
from pathlib import Path

import numpy as np

from roboeden_grasping import GraspGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-selection',type=Path,default=Path('runtime/robot.toml'))
    parser.add_argument('--fixture', type=Path, default=Path(__file__).resolve().parent/'fixtures/fr3_red_block.npz')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from roboeden_robot import load_selection
    selected=load_selection(args.robot_selection)
    with np.load(args.fixture) as data:
        if str(data['robot_id'])!=selected.robot_id:
            raise ValueError('Fixture robot does not match the selection; supply a matching capture')
        camera_name=str(data['camera_name'])
        generator = GraspGenerator(selected.robot_id,robot_configs=selected.robot_configs)
        poses, scores = generator.generate(data['rgb'], data['mask'], camera_name, depth=data['depth'],
            T_world_camera=data['T_world_camera'],
            T_world_root=data['T_world_root'],
            joints=data['observed_joints'])
        figure = generator.visualize(poses, scores, depth=data['depth'], camera_name=camera_name)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(args.output, include_plotlyjs=True)
        print(f'{len(poses)} camera-frame grasps; visualization: {args.output.resolve()}')
        if not len(poses):
            print(generator.diagnostics.get('reason', 'No candidate passed geometric and collision checks'))


if __name__ == '__main__':
    main()
