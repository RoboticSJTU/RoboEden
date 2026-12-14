#!/usr/bin/env python3
"""Exercise shipped FR3 binaries and a simple scene without invoking a compiler."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--perception', action='store_true', help='also validate the local SAM 3 checkpoint')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.repository.resolve()
    compilers = {'cc','c++','gcc','g++','clang','clang++','cmake','ninja'}
    def prohibit_compilation(event, values):
        if event == 'subprocess.Popen' and Path(str(values[0])).name in compilers:
            raise RuntimeError('Installation verification must not compile: '+str(values[0]))
    sys.addaudithook(prohibit_compilation)
    import numpy as np
    from roboeden_robot import RobotRegistry
    from roboeden_grasping import GraspGenerator
    from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge, JointPositionCommand
    from roboeden_pointcloud import voxelize, to_pointcloud
    import torch
    from importlib.metadata import version
    from roboeden_grasping import geometry_cuda
    from roboeden_grasping._sphere_cloud import Cloud, tensor
    from roboeden_pointcloud import _roi, fused
    from roboeden_robot import cover

    # Exercise the actual CUDA query, including a point exactly on the sphere.
    cloud = Cloud(np.zeros((1, 3), dtype=np.float32), 0.0)
    spheres = tensor([[[0.125, 0, 0, 0.125]], [[1, 0, 0, 0.125]]])
    if cloud.free(spheres).tolist() != [False, True]:
        raise RuntimeError("Unexpected Warp gripper collision result")
    kernels = {
        "warp": version("warp-lang"),
        "coverage": cover._load() is not None,
        "projection": _roi._load() is not None,
        "geometry_sm89": geometry_cuda.enabled(torch),
        "fusion_sm89": torch.cuda.get_device_capability(0) == (8, 9) and fused._load() is not None,
    }
    registry = RobotRegistry(root/'runtime/resources/robots')
    from roboeden_robot import load_selection
    selected=load_selection(root/'runtime/robot.toml')
    robot = RobotRegistry(selected.robot_configs).robot(selected.robot_id)
    for spec in registry.models.values():
        model = registry.robot(spec.robot_id,spec.kind).motion_planning
        q = model.limits.mean(axis=1).astype(np.float32)
        assert model.fk(q[None]).shape[0] == 1
        assert model.validate(q)
        assert model.validate(np.repeat(q[None],9,axis=0)).all()
        target = model.eefk(q[None])
        assert target.shape == (1,4,4)
    mp = robot.motion_planning
    q = mp.limits.mean(axis=1).astype(np.float32)
    plan = mp.plan_trajectory(q,q[None],time_limit=.2,filtered_pointcloud=np.empty((0,3),np.float32))
    assert plan.success.shape == (1,) and plan.success.all()
    with SimulatorBridge(PhysicsBackend(PhysicsConfig(image_width=64,image_height=48))) as bridge:
        observation = bridge.reset(seed=0)
        images = robot.observation_to_rgbd(observation)
        points = to_pointcloud(voxelize(images))
        assert len(points) > 0
        bridge.step(JointPositionCommand(np.r_[observation.robot_state.joint_positions,1.]))
    generator = GraspGenerator(selected.robot_id,robot_configs=selected.robot_configs)
    with np.load(root/'runtime/libraries/grasping/examples/fixtures/fr3_red_block.npz') as data:
        if str(data['robot_id'])!=selected.robot_id:raise ValueError('Installation fixture belongs to another robot; provide a matching fixture')
        poses,scores = generator.generate(data['rgb'],data['mask'],'wrist',
            depth=data['depth'],T_world_camera=data['T_world_camera'],
            T_world_root=data['T_world_root'],joints=data['observed_joints'])
    assert len(poses) == len(scores) > 0
    report={'planning_kernels':kernels,'no_compilation':True,'robot_models':list(registry.models),'native_directories':{name:str(registry.robot(name).registry.native_dir) for name in sorted({spec.robot_id for spec in registry.models.values()})},'default_robot':robot.robot_id,'cameras':list(robot.cameras),
            'rgbd_points':len(points),'grasp_candidates':len(poses),'sam3_checked':False}
    if args.perception:
        from PIL import Image
        from roboeden_segmentation import initialize,segment
        initialize(checkpoint_path=root/'runtime/resources/models/sam3/sam3.pt',config_path=root/'roboeden/stages/scene_replication/reconstruction/libraries/config.toml')
        mask=segment(np.asarray(Image.open(root/'roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests/fixtures/blue_cube.png')),'blue cube')
        assert mask.any()
        report['sam3_checked']=True
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
