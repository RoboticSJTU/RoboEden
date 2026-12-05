"""Export goal-free RoboEden metadata for pyrmdp's existing simulator prompt schema.

Use a captured scene definition, verify capture source hashes, and resolve URDF
joint declarations and collision geometry. No model or simulator is executed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def export_scene(source, output, root):
    source, output, root = Path(source), Path(output), Path(root).resolve()
    observation = json.loads((source / 'observation.json').read_text())
    verified = {}
    for key, reference in observation['references'].items():
        path = root / reference['path']
        if digest(path) != reference['sha256']:
            raise ValueError(f'Capture source hash changed: {key}')
        verified[key] = reference
    definition_path = source / 'private_provenance' / 'scene_definition.json'
    definition = json.loads(definition_path.read_text())
    authored = json.loads((root / verified['scene_config']['path']).read_text())
    declarations = {item['name']: item for key in ('objects', 'furniture') for item in authored.get(key, [])}
    assets = {}

    def asset_path(path):
        path = Path(path).resolve()
        name = str(path.relative_to(root))
        assets[name] = digest(path)
        return name

    def mesh_bounds(path):
        asset_path(path)
        mesh = trimesh.load(path, process=False)
        return np.asarray(mesh.bounds)

    entities = []
    for obj in definition['objects']:
        entity = dict(name=obj['name'], type=declarations.get(obj['name'], {}).get('asset', obj['shape']).split('/')[-1],
                      natural_language_name=obj['name'].replace('_', ' '),
                      role='fixture' if obj['body_type'] == 'static' else 'object',
                      root_mobility='fixed_root' if obj['body_type'] == 'static' else 'free_body',
                      body_type=obj['body_type'], T_world_object=obj['T_world_object'], joints=[], asset_regions=[])
        if 'support' in declarations.get(obj['name'], {}):
            entity['declared_support'] = declarations[obj['name']]['support']
        if obj['shape'] == 'box':
            size = np.asarray(obj['half_size'])
            entity['collision_bounds_local_m'] = [-size, size]
            entity['collision_bounds_local_m'] = np.asarray(entity['collision_bounds_local_m']).tolist()
        elif obj['collision_meshes']:
            points = []
            transform = np.eye(4)
            for mesh_path in obj['collision_meshes']:
                bounds = mesh_bounds(mesh_path) * np.asarray(obj['scale'])
                corners = trimesh.bounds.corners(bounds)
                points.extend(trimesh.transform_points(corners, transform))
            entity['collision_bounds_local_m'] = [np.min(points, axis=0).tolist(), np.max(points, axis=0).tolist()]
        entities.append(entity)
    for art in definition['articulations']:
        path = Path(art['urdf_path'])
        xml = ET.parse(path).getroot()
        entity = dict(name=art['name'], type=xml.get('name'), role='fixture',
                      natural_language_name=art['name'].replace('_', ' '),
                      root_mobility='fixed_root' if art['fixed_root'] else 'free_body',
                      T_world_root=art['T_world_root'], urdf=asset_path(path),
                      initial_joints={art['name'] + '__' + key: value for key, value in art['initial_joints'].items()},
                      urdf_initial_joints=art['initial_joints'], joints=[], links=[], asset_regions=[])
        for joint in xml.findall('joint'):
            item = dict(joint.attrib)
            item['urdf_name'] = item['name']
            item['name'] = art['name'] + '__' + item['name']
            item['body'] = art['name'] + '__' + joint.find('child').get('link')
            for tag in ('parent', 'child', 'origin', 'axis', 'limit', 'dynamics', 'mimic'):
                node = joint.find(tag)
                if node is not None:
                    item[tag] = dict(node.attrib)
                    if tag in ('parent', 'child'):
                        item[tag]['urdf_link'] = item[tag]['link']
                        item[tag]['link'] = art['name'] + '__' + item[tag]['link']
                    if tag == 'mimic':
                        item[tag]['urdf_joint'] = item[tag]['joint']
                        item[tag]['joint'] = art['name'] + '__' + item[tag]['joint']
            entity['joints'].append(item)
        for link in xml.findall('link'):
            item = {'name': art['name'] + '__' + link.get('name'), 'urdf_name': link.get('name')}
            points = []
            for collision in link.findall('collision'):
                geometry = collision.find('geometry')
                if geometry is None:
                    continue
                mesh = geometry.find('mesh')
                box = geometry.find('box')
                if mesh is not None:
                    bounds = mesh_bounds(path.parent / mesh.get('filename')) * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                elif box is not None:
                    size = np.fromstring(box.get('size'), sep=' ') / 2
                    bounds = np.array([-size, size])
                else:
                    continue
                origin = collision.find('origin')
                tf = np.eye(4)
                if origin is not None:
                    tf[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                    tf[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                points.extend(trimesh.transform_points(trimesh.bounds.corners(bounds), tf))
            if points:
                item['collision_bounds_link_local_m'] = [np.min(points, axis=0).tolist(), np.max(points, axis=0).tolist()]
            entity['links'].append(item)
        entities.append(entity)
    config = dict(source='RoboEden captured scene definition, verified authoring configuration, and asset URDF/collision meshes',
        geometry_conventions=dict(units='meters; URDF joint angles radians', asset_region_frame='local to owning link',
            bounds='Collision axis-aligned bounding boxes; NOT certified interior free volume or robot reachability.',
            initial_state='Reset-time declarations matching the captured scene definition, not separately measured object poses.',
            identifiers='Joint and link IDs use instance__urdf_name; raw URDF names are retained separately. Initial joint values are keyed by canonical joint ID.',
            limitations='Asset files are hashed at export time; original RGB capture did not record asset hashes. No named receptacle annotations exist in these assets.'),
        entities=entities, configured_regions=[],
        declared_initial_conditions=[dict(name=name, support=item['support']) for name,item in declarations.items() if 'support' in item])
    output.mkdir(parents=True, exist_ok=False)
    filenames = {'agentview.png', 'robot_status.json'} | {item['rgb'] for item in observation['cameras']}
    for filename in filenames:
        shutil.copy2(source / filename, output / filename)
    write_json(output / 'scene_config.json', config)
    observation['model_input_allowlist'] = ['agentview.png', 'robot_status.json', 'scene_config.json']
    observation['scene_metadata'] = 'scene_config.json'
    observation['scene_metadata_sha256'] = digest(output / 'scene_config.json')
    write_json(output / 'observation.json', observation)
    write_json(output / 'config_provenance.json', dict(verified_capture_sources=verified,
        captured_scene_definition_sha256=digest(definition_path), asset_files_sha256=assets,
        asset_hashes_recorded_at='metadata export, not historical image capture',
        excluded_fields=['task goals', 'language instructions'],
        exporter_schema_reference='pyrmdp pipeline_output/libero_task_imagination_v5/extract_configs.py'))
    return config


def validate_export(source, output, root):
    """Reject stale metadata and source snapshots before cached model reuse."""
    source, output, root = Path(source), Path(output), Path(root)
    observation = json.loads((source / 'observation.json').read_text())
    exported = json.loads((output / 'observation.json').read_text())
    provenance = json.loads((output / 'config_provenance.json').read_text())
    if provenance['verified_capture_sources'] != observation['references']:
        raise ValueError('Metadata source references changed')
    for reference in observation['references'].values():
        if digest(root / reference['path']) != reference['sha256']:
            raise ValueError('Metadata capture source hash changed')
    for name, expected in provenance['asset_files_sha256'].items():
        if digest(root / name) != expected:
            raise ValueError('Metadata asset hash changed: ' + name)
    if digest(source / 'private_provenance/scene_definition.json') != provenance['captured_scene_definition_sha256']:
        raise ValueError('Captured scene definition changed')
    if digest(output / 'scene_config.json') != exported['scene_metadata_sha256']:
        raise ValueError('Exported metadata changed')
    for name in {'agentview.png', 'robot_status.json'} | {item['rgb'] for item in observation['cameras']}:
        if digest(source / name) != digest(output / name):
            raise ValueError('Exported observation differs from capture: ' + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--scene', action='append')
    args = parser.parse_args()
    for scene in args.scene or sorted(p.name for p in args.observations.iterdir() if (p / 'observation.json').is_file()):
        config = export_scene(args.observations / scene, args.output / scene, args.repo_root)
        print(scene, len(config['entities']), 'entities', flush=True)


if __name__ == '__main__':
    main()
