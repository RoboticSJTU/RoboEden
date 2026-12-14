"""Explicit build of the small VAMP posed-sphere adapter; never built on import."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def build(robot_configs, robot_id=None, *, output=None, eigen_include=None):
    if robot_id is None:
        from roboeden_robot import load_selection
        robot_id=load_selection().robot_id
    directory = Path(robot_configs).resolve() / robot_id
    source = Path(__file__).parent / 'native/posed_collision.cpp'
    from roboeden_robot.config import repository_root
    project = repository_root()
    candidates = [Path(eigen_include)] if eigen_include else []
    if os.environ.get('NATIVE_PREFIX'):
        candidates.append(Path(os.environ['NATIVE_PREFIX'])/'include/eigen3')
    candidates.extend([Path(sys.prefix)/'include/eigen3', Path('/usr/include/eigen3')])
    eigen = next((path for path in candidates if (path/'Eigen/Core').is_file()), None)
    if eigen is None:
        raise FileNotFoundError('Provide --eigen-include or NATIVE_PREFIX with Eigen headers')
    folders = [project/'runtime/third_party/vamp/src/impl', project/'runtime/third_party/robot_spheres/vendor/pdqsort', eigen]
    if not (folders[1]/'pdqsort.h').is_file():
        folders[1] = project/'runtime/resources/robots/fr3_real/drawer_native'
    scene = folders[0]/'vamp/collision/scene.cc'
    for path in [scene, folders[0]/'vamp/collision/capt.hh', folders[1]/'pdqsort.h']:
        if not path.is_file():
            raise FileNotFoundError(path)
    includes = [value for folder in folders for value in ('-I', str(folder))]
    output = Path(output) if output else directory / 'grasping_native'
    output.mkdir(parents=True, exist_ok=True)
    binary = output / 'posed_collision.so'
    with tempfile.TemporaryDirectory(prefix='grasping-build-', dir=output) as temp:
        pending = Path(temp) / binary.name
        args = ['g++', '-shared', '-fPIC', '-O3', '-std=c++17', '-mavx2', '-mfma', '-mbmi2', '-pthread',
                f'-ffile-prefix-map={project}=.', '-Wno-ignored-attributes', *includes, str(scene), str(source), '-o', str(pending)]
        subprocess.run(args, check=True)
        pending.replace(binary)
    receipt = {'schema_version': 1, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'scene_sha256': hashlib.sha256(scene.read_bytes()).hexdigest(),
               'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(), 'command': [*args[:-1], str(binary)],
               'backend': 'VAMP CAPT / AVX2 eight independent query lanes'}
    (output / 'build.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return binary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-configs', type=Path, required=True)
    parser.add_argument('--robot-id', default=None)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--eigen-include', type=Path)
    args = parser.parse_args()
    print(build(args.robot_configs, args.robot_id, output=args.output, eigen_include=args.eigen_include))
