"""Prepare a portable, robot-base scene from a recorded-RGBD delivery.

No source code, hidden simulator object poses, inference or simulation is used.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import math
import tomllib
from importlib.resources import files
import xml.etree.ElementTree as ET

import numpy as np


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def _absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError('Require absolute path: '+str(value))
    return path.resolve(strict=True)


def _inside(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('Resource must be a relative path')
    path = (root/relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Resource escapes bundle: '+relative)
    return path


def _rigid(value):
    T = np.asarray(value, dtype=np.float64)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
        or not np.allclose(T[:3,:3].T@T[:3,:3], np.eye(3), atol=2e-6, rtol=0)
        or not np.isclose(np.linalg.det(T[:3,:3]), 1, atol=2e-6, rtol=0)):
        raise ValueError('Expected finite rigid T_A_B (m), mapping B into A')
    return T


def normalize_render_settings(settings):
    """Complete a directional-light override without changing supplied values."""
    if not isinstance(settings, dict):
        raise ValueError('render_settings must be an object')
    if not settings:
        return {}
    # Match the native scene defaults for intensities, without guessing a source-frame direction.
    lighting = {'ambient': [.4] * 3, 'color': [2] * 3, **settings}
    for key in ('direction', 'ambient', 'color'):
        vector = lighting.get(key)
        if (not isinstance(vector, list) or len(vector) != 3
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)):
            raise ValueError(f'render_settings.{key} must be a finite numeric triple')
        if key == 'direction' and not any(vector):
            raise ValueError('render_settings.direction must be nonzero')
        if key != 'direction' and any(value < 0 for value in vector):
            raise ValueError(f'render_settings.{key} must be nonnegative')
    return lighting


def _binding(run, source):
    """Verify the frozen reconstruction inputs before deriving base <- C0."""
    if run.get('mode') != 'recorded_rgbd' or source['world_frame'] != 'First recorded OpenCV camera: X right, Y down, Z forward; metres':
        raise ValueError('Requires recorded_rgbd delivery in first OpenCV camera frame')
    inputs = _absolute(run['input_directory'])
    files = {name: inputs/name for name in ('camera_poses.json','recording_provenance.json')}
    for path in files.values():
        if run['input_sha256'].get(str(path)) != _hash(path):
            raise ValueError('Frozen input hash mismatch: '+str(path))
    poses = _read(files['camera_poses.json'])
    provenance = _read(files['recording_provenance.json'])
    recording = _absolute(provenance['recording_directory'])
    frames_path = recording/'frames.json'
    if _hash(frames_path) != provenance['source_sha256']['frames.json']:
        raise ValueError('Recording frame hash mismatch')
    frames = _read(frames_path)
    first = frames[0]
    if first['frame_id'] != 0 or poses['frames'][0]['frame_index'] != 0:
        raise ValueError('Missing initial frame')
    if not np.allclose(_rigid(poses['frames'][0]['T_world_camera']),np.eye(4),atol=2e-6,rtol=0):
        raise ValueError('Reconstruction camera0 is not identity')
    world_camera = _rigid(poses['T_recording_world_camera0'])
    matches = [name for name, T in first['T_world_camera'].items()
               if np.allclose(_rigid(T),world_camera,atol=2e-6,rtol=0)]
    if len(matches) != 1:
        raise ValueError('Cannot uniquely match reconstruction camera0 to recorded camera')
    root_link=first.get('robot_base_link')
    if not isinstance(root_link,str) or not root_link.strip():raise ValueError('Recording lacks explicit robot_base_link identity')
    world_base = _rigid(first['T_world_root'])
    T = np.linalg.inv(world_base) @ world_camera
    return T, dict(schema_version=1,root_link=root_link,source_frame=source['world_frame'],target_frame='robot_base',
        units='m',transform_convention='T_A_B maps B into A',frame_index=0,camera_id=matches[0],
        T_recording_world_camera0=world_camera.tolist(),T_recording_world_base=world_base.tolist(),
        T_base_source=T.tolist(),equation='T_base_source = inverse(T_recording_world_base) @ T_recording_world_camera0',
        source_hashes={**{name:_hash(p) for name,p in files.items()},'frames.json':_hash(frames_path)},
        evidence='Recorded measured robot root and calibrated camera FK; no source object poses')


class _Resources:
    def __init__(self, source, destination, hashes):
        self.source, self.destination, self.hashes = source,destination,hashes
        self.copied = set()

    def copy(self, relative):
        path = _inside(self.source,relative)
        relative = path.relative_to(self.source).as_posix()
        if relative in self.copied:
            return relative
        if self.hashes.get(relative) != _hash(path):
            raise ValueError('Missing or incorrect dependency hash: '+relative)
        suffix = path.suffix.lower()
        if suffix not in {'.glb','.gltf','.obj','.mtl','.stl','.ply','.bin','.png','.jpg','.jpeg','.urdf'}:
            raise ValueError('Unsupported asset resource: '+relative)
        target = self.destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        self.copied.add(relative)
        deps = []
        if suffix == '.urdf':
            root = ET.parse(path).getroot()
            deps = [node.attrib['filename'] for tag in ('mesh','texture') for node in root.iter(tag)]
            for mesh in root.iter('mesh'):
                scale = np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                if scale.shape != (3,) or not np.allclose(scale,1,atol=0,rtol=0):
                    raise ValueError('Require baked unit mesh scale')
        elif suffix in {'.glb','.gltf'}:
            if suffix == '.glb':
                raw = path.read_bytes()
                magic,version,length = struct.unpack_from('<4sII',raw)
                count,kind = struct.unpack_from('<II',raw,12)
                if magic != b'glTF' or version != 2 or length != len(raw) or kind != 0x4E4F534A:
                    raise ValueError('Invalid GLB header')
                doc = json.loads(raw[20:20+count])
            else:
                doc = _read(path)
            deps = [row['uri'] for key in ('buffers','images') for row in doc.get(key,[])
                    if 'uri' in row and not row['uri'].startswith('data:')]
        elif suffix == '.obj':
            for line in path.read_text().splitlines():
                if line.strip().startswith('mtllib '):
                    deps.extend(line.strip().split()[1:])
        elif suffix == '.mtl':
            for line in path.read_text().splitlines():
                words=line.strip().split()
                if words and (words[0].startswith('map_') or words[0] in {'bump','disp','decal','norm'}):
                    if len(words)!=2:
                        raise ValueError('MTL texture options or whitespace paths unsupported')
                    deps.append(words[1])
        for dep in deps:
            if '://' in dep or Path(dep).is_absolute():
                raise ValueError('External asset dependency not supported: '+dep)
            self.copy((Path(relative).parent/dep).as_posix())
        return relative


def _bundle_physics(config=None):
    source = Path(config).resolve(strict=True) if config else files('scene_assets_mcp').joinpath('bundle.toml')
    data = tomllib.loads(source.read_text())
    value = data['physics']['joint_damping']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('physics.joint_damping must be finite and nonnegative')
    return dict(joint_damping=float(value), configuration=str(source))


def _set_joint_damping(document, root, damping):
    """Change copied movable furniture joints only; preserve all other physics."""
    for art in document['definition']['articulations']:
        art['damping'] = damping
        path = _inside(root, art['urdf_path'])
        tree = ET.parse(path)
        for joint in tree.getroot().findall('joint'):
            if joint.get('type') == 'fixed':
                continue
            dynamics = joint.find('dynamics')
            if dynamics is None:
                dynamics = ET.SubElement(joint, 'dynamics')
            dynamics.set('damping', str(damping))
        tree.write(path, encoding='utf-8', xml_declaration=True)


def _priors(document, resource_hashes, root):
    import trimesh
    result = dict(schema_version=1,kind='model_local_parameters',length_unit='m',angle_unit='rad',
        convention='Local model coordinates only; current association requires current-image boxes and valid RGB-D',
        objects={},articulations={})
    for obj in document['definition']['objects']:
        row=dict(shape=obj['shape'],T_object_visual=obj['T_object_visual'])
        if obj['visual_mesh']:
            mesh=trimesh.load(str(root/obj['visual_mesh']),force='scene',process=False)
            bounds=np.asarray(mesh.bounds)
            if bounds.shape!=(2,3) or not np.isfinite(bounds).all():
                raise ValueError('Invalid mesh bounds')
            row.update(frame='visual local',bounds_m=bounds.tolist(),resource=obj['visual_mesh'],sha256=resource_hashes[obj['visual_mesh']])
        else:
            row.update(frame='object local',half_size_m=obj['half_size'],radius_m=obj['radius'])
        result['objects'][obj['name']]=row
    for art in document['definition']['articulations']:
        tree=ET.parse(root/art['urdf_path']).getroot()
        joints=[]
        for joint in tree.findall('joint'):
            origin=joint.find('origin'); axis=joint.find('axis'); limit=joint.find('limit'); dynamics=joint.find('dynamics')
            joints.append(dict(name=joint.attrib['name'],type=joint.attrib['type'],parent=joint.find('parent').get('link'),
                child=joint.find('child').get('link'),origin_parent_xyz_m=np.fromstring(origin.get('xyz','0 0 0') if origin is not None else '0 0 0',sep=' ').tolist(),
                origin_parent_rpy_rad=np.fromstring(origin.get('rpy','0 0 0') if origin is not None else '0 0 0',sep=' ').tolist(),
                axis_joint=np.fromstring(axis.get('xyz') if axis is not None else '1 0 0',sep=' ').tolist(),
                limits={} if limit is None else {k:float(v) for k,v in limit.attrib.items()},
                dynamics={} if dynamics is None else {k:float(v) for k,v in dynamics.attrib.items()}))
        result['articulations'][art['name']]=dict(resource=art['urdf_path'],sha256=resource_hashes[art['urdf_path']],joints=joints,
            stiffness=art['stiffness'],damping=art['damping'],
            joint_friction=document['shape_estimates'][art['name']]['joint_friction'])
    return result


def prepare_agent_bundle(run_directory: str, output_directory: str, agent_config: str, bundle_config: str | None = None) -> dict:
    """Copy a declared delivery into a new directory in recorded robot-base axes.

    All paths absolute. Existing output is rejected; failure removes only this
    call's private staging directory. External robot runtime remains referenced,
    while every scene resource is copied. This does not run a campaign.
    """
    physics=_bundle_physics(bundle_config)
    run_root=_absolute(run_directory)
    destination=Path(output_directory)
    if not destination.is_absolute():
        raise ValueError('Output must be absolute')
    destination=destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if destination.is_relative_to(run_root) or run_root.is_relative_to(destination):
        raise ValueError('Output must be separate from the reconstruction run')
    run=_read(run_root/'run.json')
    delivery=_read(run_root/'delivery/delivery_manifest.json')
    if delivery.get('approved_for_delivery') is not True or delivery['run_id']!=run['run_id']:
        raise ValueError('Require an explicitly selected delivery from the same run')
    source=_absolute(delivery['runtime_directory'])
    if not source.is_relative_to(run_root):
        raise ValueError('Selected runtime directory must be within run')
    if _hash(source/'sha256.json')!=delivery['runtime_sha256_manifest']:
        raise ValueError('Delivery manifest hash mismatch')
    hashes=_read(source/'sha256.json')
    for rel,expected in hashes.items():
        if _hash(_inside(source,rel))!=expected:
            raise ValueError('Source bundle hash mismatch: '+rel)
    for required in ('scene.json','assets.json'):
        if required not in hashes:
            raise ValueError('Source manifest lacks '+required)
    original=_read(source/'scene.json')
    if original['schema']!='roboeden-relative-scene-v1':
        raise ValueError('Unsupported source schema')
    T,_alignment=_binding(run,original)
    from roboeden_runtime.configuration import load_robot_configuration
    from roboeden_robot import Robot
    from roboeden_sapien import SceneDefinition
    runtime=load_robot_configuration(_absolute(agent_config))
    params=Robot.load_parameters(runtime.robot_configs,runtime.robot_id,camera_config=runtime.camera_config)
    if params['root_link'] != _alignment['root_link']:
        raise ValueError('Recorded and configured robot root identities differ')
    scene=deepcopy(original)
    # Explicit whitelist: do not carry historical tests, scripts or world-frame annotations.
    scene={key:scene[key] for key in ('schema','definition','shape_estimates')}
    scene['render_settings']=normalize_render_settings(original.get('render_settings', {}))
    scene['world_frame']='robot_base'
    scene['frame_binding']=dict(root_link=params['root_link'],
        semantics='Initial asset layout in robot base; not a future episode localization answer')
    if scene['definition'].get('robots'):
        raise ValueError('Source delivery must contain assets, not a source robot')
    for group,field in (('objects','T_world_object'),('articulations','T_world_root')):
        for obj in scene['definition'][group]:
            obj[field]=(T@_rigid(obj[field])).tolist()
            if group=='objects':
                _rigid(obj['T_object_visual'])
                if obj['scale']!=[1.,1.,1.]:
                    raise ValueError('Require metric baked scale')
    scene['definition']['config']['gravity']=(T[:3,:3]@np.asarray(original['definition']['config']['gravity'])).tolist()
    scene['definition']['cameras']=[]
    if scene['render_settings']:
        scene['render_settings']['direction']=(T[:3,:3]@np.asarray(scene['render_settings']['direction'])).tolist()
    assets=_read(source/'assets.json')
    entries={a['name']:a for a in assets['objects']}
    all_objects=scene['definition']['objects']+scene['definition']['articulations']
    names=[a['name'] for a in all_objects]
    if len(set(names))!=len(names) or any(not re.fullmatch(r'[A-Za-z0-9_-]+',name) for name in names):
        raise ValueError('Entity names must be unique plain identifiers')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.'+destination.name+'-',dir=destination.parent))
    try:
        copier=_Resources(source,staging,hashes)
        catalog=[]
        for obj in all_objects:
            paths=[obj['urdf_path']] if 'urdf_path' in obj else [obj['visual_mesh'],*obj['collision_meshes']]
            for path in paths:
                if path:
                    copier.copy(path)
        geometry_dependencies=set(copier.copied)
        preview_sources=set()
        preview_destinations=set()
        for obj in all_objects:
            name=obj['name']; is_art='urdf_path' in obj
            category='furnitures' if is_art or obj.get('body_type')=='static' else 'objects'
            folder=f'{category}/{name}'
            if is_art:
                resources=[obj['urdf_path']]
            else:
                resources=[p for p in [obj['visual_mesh'],*obj['collision_meshes']] if p]
            for path in resources:
                if not Path(path).is_relative_to(folder):
                    raise ValueError('Asset resources must be organized under '+folder)
                copier.copy(path)
            entry=entries.get(name)
            if entry is not None:
                if entry.get('units')!='metre' or entry.get('scale_baked') is not True:
                    raise ValueError('Metric baked assets required')
                preview=entry['preview']
            elif obj.get('shape')!='mesh' and not is_art:
                preview='previews/scene.jpg'
            else:
                raise ValueError('Missing asset catalog/preview: '+name)
            copier.copy(preview)
            preview_sources.add(preview)
            local_preview=f'{folder}/preview{Path(preview).suffix}'
            preview_destinations.add(local_preview)
            (staging/local_preview).parent.mkdir(parents=True,exist_ok=True)
            if preview != local_preview:
                shutil.copyfile(staging/preview,staging/local_preview)
            row=dict(name=name,type='articulation' if is_art else 'rigid',category=category,
                resource_directory=folder,preview=local_preview,resources=resources,units='metre',scale_baked=True,
                metadata=f'{folder}/asset.json')
            _write(staging/row['metadata'],row)
            catalog.append(row)
        # Per-asset previews replace scattered preview copies; no dangling references.
        for relative in preview_sources-geometry_dependencies-preview_destinations:
            path=staging/relative
            path.unlink()
            parent=path.parent
            while parent!=staging and not any(parent.iterdir()):
                parent.rmdir()
                parent=parent.parent
        _set_joint_damping(scene, staging, physics['joint_damping'])
        _write(staging/'physics_config.json', physics)
        resolved=deepcopy(scene['definition'])
        for obj in resolved['objects']:
            if obj['visual_mesh']:
                obj['visual_mesh']=str(_inside(staging,obj['visual_mesh']))
            obj['collision_meshes']=[str(_inside(staging,p)) for p in obj['collision_meshes']]
        for art in resolved['articulations']:
            art['urdf_path']=str(_inside(staging,art['urdf_path']))
        SceneDefinition.model_validate(resolved)
        _write(staging/'scene.json',scene)
        _write(staging/'assets.json',dict(schema_version=1,objects=catalog,source='Fixed scene model set'))
        resource_hashes={str(p.relative_to(staging)):_hash(p) for p in staging.rglob('*') if p.is_file()}
        _write(staging/'model_parameters.json',_priors(scene,resource_hashes,staging))
        runtime_binding=dict(runtime_config=str(runtime.path),runtime_config_sha256=_hash(runtime.path),
            robot_id=runtime.robot_id,robot_configs=str(runtime.robot_configs),camera_config=runtime.camera_config,
            root_link=params['root_link'],configuration_fingerprint=params['configuration_fingerprint'],
            T_runtime_world_base=_rigid(params['initial_robot_base_pose_world']).tolist(),
            camera_depth_ranges_m={k:v['depth_range_m'] for k,v in params['cameras'].items()})
        manifest=dict(schema='roboeden-agent-assets-v1',created_at=datetime.now(timezone.utc).isoformat(),
            world_frame='robot_base',scene='scene.json',catalog='assets.json',model_parameters='model_parameters.json',
            robot=runtime_binding,entity_count=len(catalog),
            physics=dict(parameters='scene.json definition/shape_estimates and asset URDFs',
                furniture_joint_physics=physics,
                consumption='Use packaged physical and joint parameters directly; vary layout and legal joint state only.'),
            information_boundary='Scene poses and initial joints are management-only. Control uses model-local priors and new agent-provided current-image boxes and public RGB-D.',
            validation=dict(resource_closure=True,coordinate_conversion='recorded_robot_base',simulation='not_run',reachability='not_evaluated'))
        from .recording_bundle import export_recording
        provenance = _read(_absolute(run['input_directory']) / 'recording_provenance.json')
        export_recording(_absolute(provenance['recording_directory']), staging / 'recording',
            robot_id=runtime.robot_id,
            source_hashes=provenance['source_sha256'])
        manifest['recording'] = 'recording/manifest.json'
        _write(staging/'bundle.json',manifest)
        (staging/'README.md').write_text('# Skill Development Assets\n\n'
            'Use only the fixed model set in this directory for task, planner, and action-skill development.\n\n'
            '- `bundle.json`: entry points and robot/camera configuration bindings.\n'
            '- `recording/manifest.json`: source videos, synchronized RGB-D/robot states, calibration and segment annotations for offline planning checks.\n'
            '- `assets.json`: look up models, URDFs, collision resources, and previews by name.\n'
            '- `model_parameters.json`: model-local dimensions, visual offsets, and joint origins/axes/limits.\n'
            '- `scene.json`: initial placement in robot-base coordinates for scene-management loading.\n'
            '- `objects/<name>/`, `furnitures/<name>/`: complete per-asset runtime dependencies and preview.\n\n'
            'Lengths are in m and angles in rad; T_A_B maps B to A. Scene poses use robot_base coordinates. '
            'Management left-multiplies rigid-body and furniture-root poses by the Robot parameter '
            'initial_robot_base_pose_world and applies only its rotation to direction vectors, '
            'without additional recording-camera transforms or default tabletop placement. '
            'Robots and cameras come from the unified runtime config referenced by bundle.json.\n\n'
            f'Movable scene-joint damping is {physics["joint_damping"]}; other physical parameters retain source declarations. '
            'Use physical and joint parameters directly from `scene.json` definition/shape_estimates and each URDF. '
            'Do not independently estimate, reset, or replace them with loader defaults. '
            'The host applies contact materials and joint friction declared in shape_estimates when loading.\n\n'
            'Tests may vary positions, orientations, object combinations, and legal joint states. Initial scene poses '
            'and joint states are management-side information, not localization answers for unknown layouts. '
            'Runtime planners/actions establish current associations through current-image boxes and public RGB-D.\n')
        final_hashes={str(p.relative_to(staging)):_hash(p) for p in sorted(staging.rglob('*')) if p.is_file()}
        _write(staging/'sha256.json',final_hashes)
        # Reserve the destination atomically: no concurrent caller can replace it.
        destination.mkdir(exist_ok=False)
        try:
            for path in staging.iterdir():
                os.rename(path,destination/path.name)
        except BaseException:
            shutil.rmtree(destination)
            raise
    finally:
        shutil.rmtree(staging)
    return dict(status='completed',directory=str(destination),scene=str(destination/'scene.json'),
        catalog=str(destination/'assets.json'),manifest=str(destination/'bundle.json'),
        world_frame='robot_base',entity_count=len(catalog),file_count=len(final_hashes)+1,
        bytes=sum(p.stat().st_size for p in destination.rglob('*') if p.is_file()),
        simulation='not_run',campaign_started=False)
