"""Verify installed RoboEden wheels, external resources and the cross-package RGB-D pipeline."""
import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site-dir', type=Path, required=True, help='Directory containing installed wheels')
    parser.add_argument('--repository', type=Path, required=True, help='External robot/model/fixture resources')
    parser.add_argument('--output', type=Path, required=True, help='JSON result path; parent is also the scratch directory')
    args = parser.parse_args()
    site, root, output = args.site_dir.resolve(), args.repository.resolve(), args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(output.parent)
    os.environ["ROBOEDEN_ROOT"] = str(root)
    sys.path.insert(0, str(site))
    modules = {}
    for name in ('robot_interface', 'roboeden_sapien', 'roboeden_simulator_bridge', 'roboeden_pointcloud',
                 'roboeden_robot', 'roboeden_grasping',
                 'roboeden_inference_runtime'):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(site), (name, path)
        modules[name] = str(path.relative_to(site))
    assert not {'torch', 'sapien', 'mcp', 'basic_manipulation_mcp'} & sys.modules.keys()
    from roboeden_simulator_bridge import PhysicsConfig, PhysicsBackend, SimulatorBridge, JointPositionCommand, OutputConfig
    import robot_interface
    import numpy as np
    from roboeden_robot import RobotRegistry
    from roboeden_pointcloud import voxelize, to_pointcloud, visualize_voxels, visualize_pointcloud
    from roboeden_grasping import GraspGenerator

    assert JointPositionCommand is robot_interface.JointPositionCommand
    from roboeden_simulator_bridge.backend import DEFAULT_ROBOT_DIR
    asset_root = Path(DEFAULT_ROBOT_DIR)
    assert asset_root.is_relative_to(site)
    for mesh in ET.parse(asset_root / 'robot.urdf').iter('mesh'):
        assert (asset_root / mesh.get('filename')).is_file()
    for name in modules:
        if name in ('robot_interface', 'roboeden_sapien', 'roboeden_simulator_bridge',
                    'roboeden_inference_runtime'):
            continue
        config = site / name / 'package_config.toml'
        assert config.read_bytes() == (root / 'runtime/libraries/config.toml').read_bytes()
    from roboeden_robot import load_selection
    selected=load_selection(root/'runtime/robot.toml')
    robot = RobotRegistry(selected.robot_configs).robot(selected.robot_id)
    with SimulatorBridge(PhysicsBackend(PhysicsConfig(image_width=64, image_height=48)),
                         OutputConfig(enabled=True, directory=str(output.parent / 'records'))) as bridge:
        obs = bridge.reset(seed=0)
        assert all('T_world_camera' not in image.extras for image in obs.images)
        frames = robot.observation_to_rgbd(obs)
        grid = voxelize(frames)
        cloud = to_pointcloud(grid, T_target_world=np.linalg.inv(obs.robot_base_pose_world))
        assert len(grid) > 0 and cloud.shape[1] == 3
        assert visualize_voxels(grid).data and visualize_pointcloud(cloud).data
        roots = robot.gripper_root_poses()
        assert roots.shape == (1, 4, 4)
        joint_map = dict(zip(obs.robot_state.joint_names, obs.robot_state.joint_positions))
        camera_config = json.loads((selected.robot_dir / selected.camera_config).read_text())
        joint_map.update(zip(camera_config['gripper_joint_names'], obs.robot_state.gripper_joint_positions))
        q = robot.configuration(joint_map)
        planning = robot.motion_planning
        filtered = planning.filter_self_from_pointcloud(cloud, q)
        assert planning.eefk([q]).shape == (1, 4, 4)
        collision = planning.validate([q], pointcloud=filtered)
        assert collision.shape == (1,)
        result = bridge.step(JointPositionCommand(np.r_[obs.robot_state.joint_positions, 1.]))
        assert result.observation.step_index == 1
        from roboeden_robot import CommandState
        np.testing.assert_array_equal(CommandState.from_feedback(result.extras).command(),
                                      np.r_[obs.robot_state.joint_positions, 1.])
        context = planning.prepare_context(pointcloud=filtered)
        np.testing.assert_array_equal(planning.validate([q], context=context), collision)
        recording = bridge.output_directory
        assert len(list(recording.rglob('input.json'))) == 1
    started = time.monotonic()
    from roboeden_pointcloud import filter_outliers, OutlierOptions
    kept = filter_outliers([[0,0,0],[.01,0,0],[1,0,0]], options=OutlierOptions(max_isolated_fraction=.4))
    assert kept.keep_indices.tolist() == [0,1]
    np.testing.assert_allclose(robot.gripper_root_poses(), roots, atol=1e-6, rtol=0)
    generator = GraspGenerator(selected.robot_id, robot_configs=selected.robot_configs)
    with np.load(root / 'runtime/libraries/grasping/examples/fixtures/fr3_red_block.npz') as data:
        poses, scores = generator.generate(data['rgb'], data['mask'], 'wrist',
            depth=data['depth'], T_world_camera=data['T_world_camera'],
            T_world_root=data['T_world_root'], joints=data['observed_joints'])
        assert len(poses) and poses.shape == (len(scores), 4, 4)
        assert generator.visualize(poses, scores, depth=data['depth'], camera_name='wrist').data
    report = dict(modules=modules, package_resources=True, outside_repository_execution=True,
                  observation_voxel_filter_collision=True, recording=True, grasp_candidates=len(poses),
                  model_and_grasp_seconds=time.monotonic() - started,
                  foundation_api_checks=True)
    report['public_signatures'] = {name: str(inspect.signature(getattr(importlib.import_module('roboeden_simulator_bridge'), name)))
                                   for name in ('PhysicsConfig', 'PhysicsBackend', 'SimulatorBridge', 'OutputConfig')}
    report['wheels'] = [{'name': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                        for p in sorted((site.parent / 'wheels').glob('*.whl'))]
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
