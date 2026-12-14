#!/usr/bin/env python3
"""Build all maintained distributions and check imports/resources outside source paths.

Uses the active, already provisioned main environment for third-party dependencies.
This verifies packaging, not a clean-machine installation or model inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[3]
MODULES = [
    'robot_interface', 'roboeden_sapien', 'roboeden_simulator_bridge',
    'roboeden_pointcloud', 'roboeden_robot', 'roboeden_segmentation',
    'roboeden_grasping', 'roboeden_inference_runtime', 'roboeden_runtime',
    'roboeden_capture', 'roboeden_capture_mcp', 'scene_assets_mcp',
    'roboeden_scene_assets_mcp', 'roboeden_action_tools', 'action_skills',
    'asset_conversion_mcp', 'robot_spheres_mcp',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = tomllib.loads((ROOT / 'roboeden/services/config/install.toml').read_text())
    packages = [str(ROOT / p.split('[')[0]) for p in config['main']['packages']]
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.pop('LD_LIBRARY_PATH', None)
    env['ROBOEDEN_ROOT'] = str(ROOT)
    with tempfile.TemporaryDirectory(prefix='build-', dir=output) as temporary:
        work = Path(temporary)
        wheels, site = work / 'wheels', work / 'site'
        subprocess.run([sys.executable, '-I', '-m', 'pip', 'wheel', '--no-deps',
                        '--no-build-isolation', '-w', str(wheels), *packages], check=True, env=env)
        files = sorted(wheels.glob('*.whl'))
        assert len(files) == len(packages), (len(files), len(packages))
        subprocess.run([sys.executable, '-I', '-m', 'pip', 'install', '--no-deps',
                        '--no-index', '--target', str(site), *map(str, files)], check=True, env=env)
        code = '''import importlib,json,sys,tomllib
from pathlib import Path
site=Path(sys.argv[1]);sys.path.insert(0,str(site))
modules=json.loads(sys.argv[2]);origins={}
for name in modules:
    module=importlib.import_module(name)
    assert Path(module.__file__).is_relative_to(site),(name,module.__file__)
    origins[name]=str(Path(module.__file__).relative_to(site))
bundle=site/'scene_assets_mcp/bundle.toml'
assert tomllib.loads(bundle.read_text())['physics']['joint_damping']==0.2
assets=site/'roboeden_simulator_bridge/assets/fr3_real'
assert any(assets.rglob('*.urdf'))
print(json.dumps(dict(imports=origins,bundle_config=True,simulator_assets=True)))
'''
        result = subprocess.run([sys.executable, '-I', '-c', code, str(site), json.dumps(MODULES)],
                                env=env, cwd=work, text=True, capture_output=True, check=True)
        report = json.loads(result.stdout.strip().splitlines()[-1])
        report.update(scope=__doc__.strip(), wheels={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
