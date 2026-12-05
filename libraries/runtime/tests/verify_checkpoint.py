"""Opt-in real SAPIEN fixture test. No inference models or task campaign are started.

Use a new --output directory. Explicit state perturbations are facility tests, not
robot task evidence. --resume-checkpoint tests exact-build recovery in a new process.
"""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import sapien
from roboeden_simulator_bridge import SimulatorBridge, PhysicsBackend, PhysicsConfig
from roboeden_runtime._io import atomic_json
from roboeden_runtime.bridge import ObservationBridgeHost
from roboeden_runtime.configuration import load_runtime_configuration
from roboeden_runtime.hosting.checkpoint import Checkpoints, compare_state, resource_binding
from roboeden_runtime.hosting.scene import setup
from roboeden_runtime.observation import observation_payload
from roboeden_runtime.robot_session import RobotSession


def verify(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = load_runtime_configuration(args.agent_config)
    definition, configure, metadata = setup(args.scene_package, runtime)
    binding = resource_binding(runtime, metadata['scene_package'])
    backend = PhysicsBackend(PhysicsConfig(robot_dir=str(runtime.robot_dir),
        camera_config=runtime.camera_config, cameras=tuple(metadata['robot_camera_names']),
        physics_freq=definition.config.physics_hz, default_scene=False, max_episode_steps=None),
        scene_definition=definition, scene_setup=configure)
    report = dict(kind='checkpoint_facility_test', success=False, not_task_evidence=True,
        gaps=['No real grasp/contact continuation validated',
              'No bitwise determinism or contact solver warm-start guarantee',
              'External constraints and changed topology are unsupported'])
    with SimulatorBridge(backend) as bridge, ExitStack() as stack:
        observation = bridge.reset(seed=0)
        session = RobotSession(bridge, initial_observation=observation)
        ipc = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='re-verify-')))
        host = ObservationBridgeHost(session, ipc / 'bridge.sock', token='fixture',
            camera_names=metadata['robot_camera_names'],
            project_observation=partial(observation_payload, binary=True))
        stack.callback(host.close)
        manager = Checkpoints(backend, session, host, output, binding=binding)

        def capture(label):
            paths = {}
            for camera in session.get_observation().images:
                path = output / f'{label}_{camera.name}.png'
                Image.fromarray(camera.rgb).save(path)
                paths[camera.name] = str(path)
            return paths

        def refresh():
            backend._observation = backend._capture()
            session._observation = backend.get_observation()
            host.applied_steps = backend._step_index
            host._cached_snapshot = host._cached_wire = None

        def perturb(offset):
            for actor in backend._world._actors.values():
                body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                if body is not None:
                    pose = actor.pose
                    pose.p = pose.p + [offset, 0, offset]
                    actor.set_pose(pose)
                    body.set_linear_velocity([offset, 0, 0])
                    body.set_angular_velocity([0, offset, 0])
            for entry in backend._world._robots.values():
                art = entry['robot']
                art.set_qpos(art.get_qpos() + offset)
                art.set_qvel(np.full(len(art.get_qvel()), offset))
                art.set_qf(np.full(len(art.get_qf()), offset))
                root = art.get_root_pose()
                root.p = root.p + [0, offset, 0]
                art.set_root_pose(root)
                for joint in art.get_active_joints():
                    joint.set_drive_target(offset)
                    joint.set_drive_velocity_target(offset)
            backend._arm_target += offset
            refresh()

        try:
            if args.resume_checkpoint:
                source = args.resume_checkpoint.resolve()
                expected = json.loads((source / 'checkpoint.json').read_text())
                report['restored'] = manager.import_snapshot(source)
                compare_state(expected['state'], manager.state())
                report['images'] = capture('resumed')
                report['cross_process_readback_verified'] = True
                report['source'] = str(source)
            else:
                initial = manager.state()
                initial_checkpoint = manager.save('C0')
                report['initial_images'] = capture('initial')
                # Real control steps change time, robot and contact state.
                q = observation.robot_state.joint_positions.copy()
                positions = [[*q, .55] for _ in range(4)]
                receipt = session.execute_trajectory(positions)
                if receipt['status'] != 'completed':
                    raise AssertionError('fixture execution interrupted')
                perturb(.01)
                memory = output / 'control/memory'
                atomic_json(memory / 'scene_memory.json', dict(schema_version=2, scope='fixture',
                    held='fixture_not_real_grasp', holding_estimate='fixture_only', valid=True,
                    last_step=backend._step_index, last_id=host._snapshot()['observation_id'],
                    T_world_root=session.get_observation().robot_base_pose_world.tolist(),
                    planned_eef=[1], planned_joints=[2]))
                np.savez(memory / 'held.npz', spheres=np.array([[0, 0, 0, .01]]),
                         points_eef=np.zeros((1, 3)), T_eef_object=np.eye(4))
                held = (memory / 'held.npz').read_bytes()
                parent = manager.save('parent')
                expected = manager.state()
                report['parent_images'] = capture('parent')
                perturb(.07)
                (memory / 'held.npz').unlink()
                report['changed_images'] = capture('changed')
                report['world_changed'] = expected != manager.state()
                if not report['world_changed']:
                    raise AssertionError('fixture did not change the world')
                restored = manager.restore('parent')
                compare_state(expected, manager.state())
                software = json.loads((memory / 'scene_memory.json').read_text())
                assert (memory / 'held.npz').read_bytes() == held
                assert software['last_id'] == restored['observation_id']
                assert software['valid'] is False and software['planned_joints'] is None
                from roboeden_action_tools.scene_memory import SceneMemory
                reconnected = SceneMemory(memory, scope='fixture')
                reconnected.synchronize(restored['observation_id'], backend._step_index,
                                         session.get_observation().robot_base_pose_world)
                assert reconnected.state['held'] == 'fixture_not_real_grasp'
                rejection = host.handle(dict(token='fixture', operation='execute_trajectory',
                    expected_observation_id=parent['observation_id'], positions=positions))
                assert rejection['error'] == 'stale_observation_action_not_executed'
                report.update(restored=restored, state_readback_verified=True,
                    memory_reconnected=True, held_geometry_identical=True, stale_plan_rejected=True,
                    restored_images=capture('restored'))
                result = manager.restore('C0')
                compare_state(initial, manager.state())
                assert not memory.exists()
                assert initial_checkpoint['observation_id'] != result['observation_id']
                report['returned_C0'] = result
                report['C0_images'] = capture('returned_C0')
            report['success'] = True
        except BaseException as error:
            report['error'] = repr(error)
            raise
        finally:
            atomic_json(output / 'verification.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent-config', type=Path, required=True)
    parser.add_argument('--scene-package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume-checkpoint', type=Path)
    verify(parser.parse_args())
