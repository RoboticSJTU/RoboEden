"""Generate NEW reconstruction collision resources; never edit existing assets in place."""
import argparse
import fcntl
import json
from pathlib import Path

from scene_assets_mcp.collision import generate_mesh_collisions, generate_urdf_collisions
from scene_assets_mcp import jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--mesh', type=Path)
    source.add_argument('--urdf', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--mesh-units', choices=['metres', 'native'], default='metres')
    args = parser.parse_args()
    if args.urdf and args.mesh_units != 'metres':
        parser.error('URDF geometry must be metric')
    lock = jobs.home()/'worker.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if args.urdf:
            result = generate_urdf_collisions(args.urdf, args.output)
        else:
            result = generate_mesh_collisions(args.mesh, args.output, args.mesh_units)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
