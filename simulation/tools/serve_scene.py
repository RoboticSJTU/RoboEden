"""Private simulation host. All scene/robot deployment inputs are explicit."""
import argparse
from pathlib import Path
from host import serve


def add_deployment_arguments(parser):
    parser.add_argument('--scene-config', type=Path, required=True,
                        help='SceneDefinition JSON, or private builder input JSON')
    parser.add_argument('--scene-builder', type=Path,
                        help='Trusted Python file exporting create_scene(config_path, output)')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--robot-selection',type=Path,help='Project robot.toml pointer or a run-local profile')
    group.add_argument('--robot-config', type=Path,
                        help='Published robot package robot_config.json')
    parser.add_argument('--camera-config', type=Path,
                        help='Robot calibration including base pose and reference joints')
    parser.add_argument('--camera-name', help='Primary capture camera in calibration')
    parser.add_argument('--initial-joints', type=Path, help='Optional joint-name → position JSON override')
    parser.add_argument('--capture-config', type=Path, required=True, help='Capture policy settings template')
    parser.add_argument('--demo-config', type=Path, help='Optional private joint demonstration settings JSON')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--control-freq', type=int, default=20)
    parser.add_argument('--physics-freq', type=int, default=2000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New private run directory')
    parser.add_argument('--managed', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--public-output', type=Path, required=True, help='New public endpoint directory')
    add_deployment_arguments(parser)
    args=vars(parser.parse_args())
    managed = args.pop('managed')

    def run(**kwargs):
        from host_setup import resolve_robot_inputs
        inputs = ('robot_selection','robot_config','camera_config','camera_name','initial_joints')
        resolved = resolve_robot_inputs(**{key: args.pop(key) for key in inputs})
        return serve(**args, **resolved, **kwargs)

    if not managed:
        run()
    else:
        from scene_instance import managed_instance
        with managed_instance(args['output'], args['public_output']) as (directory, instance, restarted):
            args['output'] = directory
            raise SystemExit(run(host_instance=instance, restarted=restarted))


if __name__ == '__main__':
    main()
