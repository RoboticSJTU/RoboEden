"""Private setup-only FR3 initial-view verification; never an agent observation source."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from roboeden_robot import RobotRegistry
from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge
from simulation_human.functions.host_setup import load_scene, prepare_robot


def verify(scene_config, scene_builder, deployment, output, *, fixture=None):
    """Render measured wrist RGB after settling, without altering fixed cameras."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    deployment = Path(deployment).resolve()
    settings = json.loads(deployment.read_text())
    base = deployment.parent
    from roboeden_robot import load_selection
    selected=load_selection(base/settings['robot_selection'])
    robot_config=selected.robot_config
    camera_config=base/settings['camera_config']
    joints=base/settings['initial_joints']
    configure = None
    document = json.loads(Path(scene_config).read_text())
    if scene_builder is None and document.get('world_frame') == 'robot_base':
        from roboeden_runtime.configuration import load_runtime_configuration
        from roboeden_runtime.hosting.scene import setup
        bundle_path = Path(scene_config).resolve().parent
        bundle = json.loads((bundle_path/'bundle.json').read_text())
        runtime = load_runtime_configuration(bundle_path/bundle['robot']['runtime_config'])
        definition, configure, _ = setup(bundle_path, runtime)
    else:
        definition = load_scene(scene_config, output, scene_builder)
    names = [o.name for o in definition.objects if o.name != 'table']
    names += [a.name for a in definition.articulations]
    with tempfile.TemporaryDirectory(prefix='robot-', dir=output) as temporary:
        public = Path(temporary)
        robot_id, directory = prepare_robot(robot_config, camera_config,
            settings['primary_camera'], public, joints)
        robot = RobotRegistry(public / 'robots', robot_id=robot_id).robot(
            robot_id, camera_config='capture_cameras.json')
        backend = PhysicsBackend(PhysicsConfig(robot_dir=str(directory),
            camera_config='capture_cameras.json', image_width=960, image_height=540,
            default_scene=False, max_episode_steps=None), scene_definition=definition, scene_setup=configure)
        with SimulatorBridge(backend) as bridge:
            bridge.reset(seed=83)
            backend.scene.step_simulation(backend.config.physics_freq * 2)
            from roboeden_runtime.observation import configured_camera_observation
            observation = configured_camera_observation(backend._capture(), robot.cameras)
            frames = robot.observation_to_rgbd(observation)
            frame = backend.scene.capture_observation(
                [settings['primary_camera']], include_segmentation=True)[settings['primary_camera']]
            visibility = {}
            for name in names:
                if name in backend.scene._actors:
                    ids = [backend.scene._actors[name].per_scene_id]
                else:
                    ids = [link.entity.per_scene_id for link in
                           backend.scene._robots[name]['robot'].get_links()]
                yy, xx = np.where(np.isin(frame.segmentation, ids))
                box = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)] if len(xx) else None
                visibility[name] = dict(pixels=len(xx), bbox_xyxy=box,
                    not_cropped=bool(len(xx) and box[0]>12 and box[1]>12 and
                                     box[2]<frame.rgb.shape[1]-12 and box[3]<frame.rgb.shape[0]-12))
            owners = {actor.per_scene_id: (name, name) for name, actor in backend.scene._actors.items()}
            for name, entry in backend.scene._robots.items():
                for link in entry['robot'].get_links():
                    owners[link.entity.per_scene_id] = (name, link.name)
            collisions = []
            for contact in backend.scene.native.get_contacts():
                a, b = [owners.get(body.entity.per_scene_id, ('unknown', body.entity.name))
                        for body in contact.bodies]
                if a[0] != 'robot' and b[0] != 'robot':
                    continue
                if b[0] == 'robot':
                    a, b = b, a
                if b[0] == 'robot':
                    continue  # Independently checked against the published self-collision model.
                if b[0] == 'table' and a[1] in ('base', 'fr3v2_1_link0'):
                    continue  # Fixed base/support contact, not a moving-arm exception.
                separation = min((float(p.separation) for p in contact.points), default=0.)
                if separation < -.001:
                    collisions.append(dict(robot_link=a[1], obstacle=b[0], separation_m=separation))
            q = robot.capture_context(observation).configuration.configuration
            self_clear = bool(robot.motion_planning.validate(q))
            expected = json.loads(joints.read_text())
            actual = dict(zip(observation.robot_state.joint_names, observation.robot_state.joint_positions))
            actual.update(zip(robot.get_parameters()['gripper_joint_names'], observation.robot_state.gripper_joint_positions))
            joint_error = max(abs(float(actual[name])-value) for name,value in expected.items())
            Image.fromarray(frame.rgb).save(output/'wrist.png')
            report = dict(robot_id=robot_id, camera=settings['primary_camera'],
                visibility_private_setup_only=visibility, native_penetrations=collisions,
                self_collision_free=self_clear, max_joint_error_rad_or_m=joint_error,
                pass_initial_view=bool(visibility) and all(v['pixels']>150 and v['not_cropped'] for v in visibility.values())
                    and not collisions and self_clear and joint_error<.002,
                boundary='Initial measured view and discrete endpoint checks only; not task execution, continuous path or full-surface coverage. Fixed camera transforms are unchanged.')
            if fixture:
                image = robot.capture_context(observation).images[settings['primary_camera']]
                target = backend.scene._actors['red_block']
                mask = frame.segmentation == target.per_scene_id
                fixture = Path(fixture)
                fixture.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(fixture, rgb=frame.rgb, depth=frame.depth, mask=mask,
                    T_world_camera=image.T_world_camera, T_world_root=robot.gripper_root_poses()[0],
                    observed_joints=observation.robot_state.gripper_joint_positions,
                    robot_id=robot_id, camera_name=settings['primary_camera'])
            (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
            if not report['pass_initial_view']:
                raise RuntimeError('Initial view failed: '+str(output/'verification.json'))
            return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('scene-config','deployment','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--scene-builder',type=Path)
    parser.add_argument('--fixture',type=Path,help='Optional private red-block RGB-D example fixture')
    print(json.dumps(verify(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':
    main()
