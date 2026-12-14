"""Explicitly regenerate FR3 link5 convex pieces; never run at robot startup."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil


def main():
    import coacd
    import trimesh

    robot = Path(__file__).resolve().parents[1]
    root = robot.parents[3]
    source = robot / 'assets/franka_description/meshes/robots/fr3v2_1/collision/link5.stl'
    mesh = trimesh.load(source, force='mesh', process=True)
    settings = dict(threshold=.02, preprocess_mode='off', resolution=2000,
                    mcts_iterations=100, mcts_max_depth=3, seed=0)
    coacd.set_log_level('warn')
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **settings)
    output = robot / 'assets/simulation/link5'
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    hashes = {}
    for index, (vertices, faces) in enumerate(parts):
        path = output / f'part_{index:02d}.stl'
        trimesh.Trimesh(vertices=vertices, faces=faces).export(path)
        paths.append(str(path.relative_to(robot)))
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    profile = json.loads((robot / 'robot_config.json').read_text())
    if profile['simulation_collision_meshes']['fr3v2_1_link5'] != paths:
        raise RuntimeError('Generated piece count differs; review before updating the profile')
    record = dict(schema_version=1, source_collision_mesh=str(source.relative_to(robot)),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  source_urdf_sha256=hashlib.sha256((robot / 'robot.urdf').read_bytes()).hexdigest(),
                  link='fr3v2_1_link5', coordinate_frame='Original link5 frame; metres',
                  generator='coacd', generator_version=importlib.metadata.version('coacd'),
                  settings=settings, piece_sha256=hashes,
                  source_volume_m3=float(mesh.volume),
                  sum_piece_volumes_m3=float(sum(trimesh.Trimesh(vertices=v, faces=f).volume
                                                for v, f in parts)))
    (output / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n')
    fixture = root / 'runtime/libraries/simulator_bridge/src/roboeden_simulator_bridge/assets/fr3_real/assets/simulation/link5'
    fixture.mkdir(parents=True, exist_ok=True)
    for name in [*hashes, 'provenance.json', 'README.md']:
        shutil.copyfile(output / name, fixture / name)
    print(f'Generated {len(parts)} convex collision pieces. Validate native physics in a separate process.')


if __name__ == '__main__':
    main()
