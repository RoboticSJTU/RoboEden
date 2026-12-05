"""Capture initial robot RGB and measured joints without issuing any action.

Run from the repository root with its local libraries installed/on PYTHONPATH.
Scene declaration remains private provenance and is never a planner input.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw
from simulation_human.functions.host_setup import load_scene, prepare_robot, resolve_robot_inputs


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def export_robot_status(observation, robot_id, arm_groups, *, grippers=None):
    """Export only measured proprioception, with explicit exhaustive arm ownership.

    The single arm ID maps to its ordered measured joint names.
    Observation extras, object poses, segmentation and private state are ignored.
    """
    state = observation.robot_state
    names = list(state.joint_names)
    if not isinstance(arm_groups, dict) or len(arm_groups) != 1:
        raise ValueError('Supply one explicit arm joint group')
    grouped = [name for group in arm_groups.values() for name in group]
    if (len(names) != len(set(names)) or len(grouped) != len(set(grouped))
            or set(grouped) != set(names) or any(not key or not group for key, group in arm_groups.items())):
        raise ValueError('Arm groups must partition all measured arm joints exactly')
    if len(state.joint_positions) != len(names) or len(state.joint_velocities) != len(names):
        raise ValueError('Measured joint arrays do not match joint names')
    if grippers is not None and set(grippers) != set(arm_groups):
        raise ValueError('Measured gripper mapping must match arm IDs exactly')
    arms = []
    for identifier, joints in arm_groups.items():
        indices = [names.index(name) for name in joints]
        arm = dict(id=identifier, joint_names=list(joints),
            joint_positions_rad=[float(state.joint_positions[i]) for i in indices],
            joint_velocities_rad_s=[float(state.joint_velocities[i]) for i in indices])
        if grippers is not None:
            reading = grippers[identifier]
            arm.update(gripper_joint_positions=[float(x) for x in reading['joint_positions']],
                gripper_opening_normalized=float(reading['opening_normalized']))
        else:
            arm.update(gripper_joint_positions=[float(x) for x in state.gripper_joint_positions],
                gripper_opening_normalized=float(state.gripper_position))
        arms.append(arm)
    return dict(schema_version=1, source='SimulatorBridge.get_observation().robot_state',
        robot_id=robot_id, arm_count=len(arms), arms=arms)


def capture(args):
    from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = resolve_robot_inputs(robot_selection=args.robot_selection,
        camera_config=args.camera_config, initial_joints=args.initial_joints)
    private = output / 'private_provenance'
    definition = load_scene(args.scene_config, private, args.scene_builder)
    write_json(private / 'scene_definition.json', definition.model_dump(mode='json'))
    references = {}
    for key in ('scene_config', 'scene_builder', 'robot_selection', 'camera_config', 'initial_joints'):
        path = getattr(args, key)
        if path is not None:
            path = path.resolve()
            references[key] = dict(path=str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory(prefix='robot-', dir=output) as temporary:
        robot_id, directory = prepare_robot(selected['robot_config'], selected['camera_config'],
            selected['camera_name'], Path(temporary), args.initial_joints)
        backend = PhysicsBackend(PhysicsConfig(robot_dir=str(directory),
            camera_config='capture_cameras.json', physics_freq=definition.config.physics_hz,
            default_scene=False, max_episode_steps=None), scene_definition=definition)
        with SimulatorBridge(backend) as bridge:
            observation = bridge.reset(seed=args.seed)
            measured = bridge.get_observation()
            state = measured.robot_state
            cameras = []
            images = []
            for image in measured.images:
                target = output / (image.name + '.png')
                Image.fromarray(image.rgb).save(target)
                images.append((image.name, Image.fromarray(image.rgb)))
                cameras.append(dict(name=image.name, rgb=target.name, width=image.rgb.shape[1], height=image.rgb.shape[0]))
            sheet = Image.new('RGB', (sum(im.width for _, im in images), max(im.height for _, im in images) + 28), 'white')
            draw = ImageDraw.Draw(sheet)
            x = 0
            for name, image in images:
                draw.text((x+8, 7), name, fill='black')
                sheet.paste(image, (x, 28))
                x += image.width
            sheet.save(output / 'agentview.png')
            # Only the inspected published FR3 profile has an implicit group.
            profile = json.loads(Path(selected['robot_config']).read_text())
            if robot_id != 'fr3_real' or list(state.joint_names) != profile['controllable_joint_order'] or len(state.joint_names) != 7:
                raise ValueError('Capture backend requires the verified single-arm FR3 profile; use explicit groups with export_robot_status for other observations')
            status = export_robot_status(measured, robot_id, {'arm_0': list(state.joint_names)})
            write_json(output / 'robot_status.json', status)
            write_json(output / 'observation.json', dict(schema_version=1,
                captured_at_utc=datetime.now(timezone.utc).isoformat(), seed=args.seed,
                source='SimulatorBridge.reset and get_observation', fresh_simulator_reset=True,
                action_commands_issued=0, physics_settling_steps=0,
                step_index=observation.step_index, sim_time_s=observation.sim_time,
                cameras=cameras, agentview='agentview.png', robot_status='robot_status.json',
                model_input_allowlist=['agentview.png', 'robot_status.json'],
                private_provenance_excluded_from_model=True, references=references))
    print(str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene-config', 'scene-builder', 'robot-selection', 'camera-config', 'initial-joints', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=83)
    capture(parser.parse_args())


if __name__ == '__main__':
    main()
