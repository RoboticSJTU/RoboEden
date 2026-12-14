"""Build and verify native Python bindings as part of robot publication."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .config import PROJECT, VAMP
from .model import digest, save


def verify(configs, native_dir):
    # Isolate native loading from a long-lived server and verify every exported model.
    code = '''
import sys, numpy as np
from roboeden_robot import RobotRegistry
r = RobotRegistry(sys.argv[1], native_dir=sys.argv[2])
for spec in r.models.values():
    m = r.robot(spec.robot_id, spec.kind).motion_planning
    q = m.configuration(m.limits.mean(axis=1))
    assert len(m.native.fk(q)) == m.native.n_spheres()
    assert np.asarray(m.native.eefk(q)).shape == (4, 4)
    assert isinstance(m.validate(q), bool)
    batch = m.validate(np.stack([q, q]))
    assert batch.dtype == bool and batch.shape == (2,)
    assert np.array_equal(batch, [m.validate(q), m.validate(q)])
    planned = m.plan_trajectory(q, np.empty((0, len(q))), time_limit=0.1,
                                      filtered_pointcloud=np.empty((0, 3)))
    assert planned.statuses == () and planned.goal_indices.shape == (0,)
'''
    subprocess.run([sys.executable, '-I', '-c', code, str(configs), str(native_dir)], check=True)


def receipt(folder, native_dir):
    native_dir, folder = Path(native_dir).resolve(), Path(folder).resolve()
    data = json.loads((native_dir/'build.json').read_text())
    return dict(schema_version=1, directory=str(native_dir.relative_to(folder)),
                build_manifest_sha256=digest(native_dir/'build.json'),
                module_name=data['module_name'], extension_sha256=data['extension_sha256'],
                optimization=data['optimization'],
                scope='Native VAMP Python bindings verified against published robot_configs; no runtime compilation.')


def prepare(folder, staged, profile, *, optimization='1'):
    """Compile staged publication before replacing any live model/config files.

    Only this robot is staged, so unrelated robot headers are never rebuilt.
    Existing cache entries are content addressed and can be reused.
    """
    from roboeden_robot.motion_planning.build import build
    from roboeden_robot.config import local_path
    folder, staged = Path(folder).resolve(), Path(staged).resolve()
    with tempfile.TemporaryDirectory(prefix='python-input-', dir=staged) as temporary:
        configs = Path(temporary)/'runtime/resources/robots'
        target = configs/folder.name
        target.mkdir(parents=True)
        save(target/'robot_config.json', profile)
        for key in ('source_urdf', 'cameras', 'graspgenx_config'):
            original = local_path(profile[key], folder)
            relative = original.relative_to(folder)
            source = staged/relative if (staged/relative).exists() else original
            destination = target/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        for stem in profile['models']:
            name = f'{stem}_vamp.json'
            manifest = staged/name if (staged/name).exists() else folder/name
            if not manifest.exists():
                continue
            shutil.copy2(manifest, target/name)
            data = json.loads(manifest.read_text())
            for key in ('source_urdf','header','sphere_urdf','spheres_json'):
                original = local_path(data[key], folder)
                relative = original.relative_to(folder)
                source = staged/relative if (staged/relative).exists() else original
                destination = target/relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        native_dir = build(configs, vamp_source=VAMP,
                           vendor_dir=PROJECT/'runtime/third_party/robot_spheres/vendor',
                           cache_dir=folder/'vamp_python', optimization=optimization,
                           workspace_root=folder.parent)
        verify(configs, native_dir)
    return receipt(folder, native_dir)


def refresh(folder, *, optimization='1', native_dir=None):
    """Build bindings for existing publications, or install an already verified build."""
    folder = Path(folder).resolve()
    profile = json.loads((folder/'robot_config.json').read_text())
    if native_dir is None:
        with tempfile.TemporaryDirectory(prefix='.python-bindings-', dir=folder) as stage:
            result = prepare(folder, stage, profile, optimization=optimization)
    else:
        # Verification checks geometry hashes and compiled joint partition before installation.
        # Make an isolated configuration root so this robot is independently publishable.
        with tempfile.TemporaryDirectory(prefix='.python-check-', dir=folder) as stage:
            configs = Path(stage)/'runtime/resources/robots'
            configs.mkdir(parents=True)
            (configs/folder.name).symlink_to(folder, target_is_directory=True)
            verify(configs, native_dir)
        source = Path(native_dir).resolve()
        destination = folder/'vamp_python'/source.name
        if destination != source:
            destination.parent.mkdir(exist_ok=True)
            if destination.exists():
                if digest(destination/'build.json') != digest(source/'build.json'):
                    raise ValueError('Existing binding cache entry differs from provided build')
                metadata = json.loads((source/'build.json').read_text())
                if digest(destination/metadata['extension']) != metadata['extension_sha256']:
                    raise ValueError('Existing binding cache binary is corrupted')
            else:
                with tempfile.TemporaryDirectory(prefix='install-', dir=destination.parent) as temporary:
                    ready = Path(temporary)/'ready'
                    shutil.copytree(source, ready)
                    ready.rename(destination)
        result = receipt(folder, destination)
    profile['python_bindings'] = result
    save(folder/'robot_config.json', profile)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--optimization', choices=['0','1','2','3'], default='1')
    parser.add_argument('--native-dir', type=Path, help='Install and verify an existing build instead of recompiling')
    args = parser.parse_args()
    print(json.dumps(refresh(args.folder, optimization=args.optimization, native_dir=args.native_dir), indent=2))


if __name__ == '__main__':
    main()
