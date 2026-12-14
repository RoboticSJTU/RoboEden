"""Explicit, non-destructive reconstruction collision generation with CuACD default.

Imports do not initialize CUDA. Generation belongs in the serialized job worker,
not in scene loading. Receipts use their containing directory as the path base.
"""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .jobs import save

DEFAULT_PARAMETERS = dict(threshold=0.05, width=30, width2=5, depth=2,
    max_iters=100, n_concave_edges=16, decompose_components=True, merge_hulls=True)
PREPROCESS_RESOLUTION = 64
POOL_GIB = (2, 8)
RUNTIME_FILE_LIMIT = 300


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _load(path):
    return trimesh.load(path, force='scene', process=False).to_mesh()


def _valid(mesh):
    if (len(mesh.vertices) < 3 or not len(mesh.faces) or
            not np.isfinite(mesh.vertices).all() or
            np.min(mesh.faces) < 0 or np.max(mesh.faces) >= len(mesh.vertices)):
        raise ValueError('Expected nonempty finite triangle geometry with valid indices')
    if not np.isfinite(mesh.extents).all() or float(mesh.extents.max()) <= 0:
        raise ValueError('Expected geometry with nonzero finite extent')


def _decompose(mesh, output, provenance, mesh_units):
    if mesh_units not in ('metres', 'native'):
        raise ValueError('mesh_units must be metres or native')
    _valid(mesh)
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError('Collision output must be a new directory; existing assets are never overwritten')
    # Package/import failures do not leave an apparently generated resource tree.
    import cuacd
    version = importlib.metadata.version('cuacd')
    if version != '0.1.0':
        raise RuntimeError('Reconstruction collision generation requires cuacd==0.1.0')
    output.mkdir(parents=True)
    started = time.perf_counter()
    result = dict(schema_version=1, backend='cuacd', version=version, profile='default',
        status='running', path_base='receipt_directory', mesh_units=mesh_units,
        source=provenance, parameters=dict(DEFAULT_PARAMETERS),
        preprocessing=dict(mode='auto', resolution=PREPROCESS_RESOLUTION,
            seam_weld_digits=8, input_float32=True), attempts=[],
        limitations=['Generation success is not collision-quality or manipulation acceptance.',
            'Thin walls, cavities and handle openings may be approximated.',
            'Existing source scenes and robot collision resources are never modified.'])
    try:
        mesh = mesh.copy()
        # Fixed collision-copy conversion, preserving scene-graph placement.
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32).astype(np.float64)
        before = len(mesh.vertices)
        mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=8)
        _valid(mesh)
        center = mesh.bounds.mean(axis=0)
        scale = float(mesh.extents.max()) / 2
        vertices = np.ascontiguousarray((mesh.vertices-center)/scale, dtype=np.float32)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
        result['normalization'] = dict(center=center.tolist(), half_max_extent=scale,
            output_frame='Unchanged input-local coordinates; normalization is inverted exactly once')
        result['vertices_before_weld'] = before
        result['vertices_after_weld'] = len(mesh.vertices)
        for index, pool in enumerate(POOL_GIB):
            attempt = dict(pool_gib=pool)
            result['attempts'].append(attempt)
            attempt_start = time.perf_counter()
            try:
                with cuacd.Context(pool_bytes=pool*1024**3) as context:
                    attempt['context_s'] = time.perf_counter()-attempt_start
                    audit = context.check_mesh(vertices, faces)
                    tick = time.perf_counter()
                    if audit['needs_remesh']:
                        vv, ff = context.preprocess(vertices, faces, resolution=PREPROCESS_RESOLUTION)
                    else:
                        vv, ff = vertices, faces
                    attempt['preprocess_s'] = time.perf_counter()-tick
                    result['audit_after_weld'] = audit
                    result['audit_after_preprocess'] = context.check_mesh(vv, ff)
                    tick = time.perf_counter()
                    parts = context.lookahead_decompose(vv, ff, **DEFAULT_PARAMETERS)
                    attempt['decompose_s'] = time.perf_counter()-tick
                    attempt['pool_high_water_bytes'] = int(context.pool_usage())
                attempt['status'] = 'succeeded'
                break
            except RuntimeError as error:
                attempt.update(status='failed', error=str(error))
                if index == len(POOL_GIB)-1 or not any(x in str(error) for x in ('pool_oom', 'scratch_oom')):
                    raise
            finally:
                attempt['total_s'] = time.perf_counter()-attempt_start
        if not parts:
            raise RuntimeError('CuACD returned no collision pieces')
        processed = trimesh.Trimesh(vv*scale+center, ff, process=False)
        _valid(processed)
        processed.export(output/'preprocessed.ply')
        records = []
        preview = trimesh.Scene()
        for number, (_, _, hull_vertices, hull_faces) in enumerate(parts):
            piece = trimesh.Trimesh(hull_vertices*scale+center, hull_faces, process=False)
            _valid(piece)
            path = output/f'part_{number:03d}.obj'
            piece.export(path)
            records.append(dict(path=path.name, sha256=_sha(path),
                vertices=len(piece.vertices), faces=len(piece.faces)))
            preview.add_geometry(piece)
        preview.export(output/'hulls.glb')
        result.update(status='generated_requires_review', collision_meshes=[x['path'] for x in records],
            pieces=records, piece_count=len(records), preview_mesh='hulls.glb',
            runtime_file_limit=RUNTIME_FILE_LIMIT,
            runtime_file_limit_compatible=len(records) <= RUNTIME_FILE_LIMIT)
        if len(records) > RUNTIME_FILE_LIMIT:
            result['limitations'].append(f'Rigid-object limit: {RUNTIME_FILE_LIMIT} files. All pieces are retained. Merge or reshape a collision-only copy for delivery; preserve openings and review the result.')
    except Exception as error:
        result.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result['total_s'] = time.perf_counter()-started
        save(output/'generation.json', result)
    return dict(result, output_directory=str(output), receipt_path=str(output/'generation.json'),
        resolved_collision_meshes=[str(output/x['path']) for x in result['pieces']])


def generate_mesh_collisions(mesh_path, output_directory, mesh_units='metres'):
    """Generate all convex pieces in a NEW directory, preserving input coordinates.

    Native units remain native. Consumers apply the selected visual's metric
    scale and rigid pose to collision pieces as well, without double baking.
    """
    source = Path(mesh_path).expanduser().resolve(strict=True)
    output = Path(output_directory).expanduser().resolve()
    return _decompose(_load(source), output,
        dict(path=os.path.relpath(source, output), sha256=_sha(source)), mesh_units)


def _origin(visual):
    matrix = np.eye(4)
    origin = visual.find('origin')
    if origin is not None:
        xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
        if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite(np.r_[xyz, rpy]).all():
            raise ValueError('URDF visual origin must contain finite XYZ/RPY triples')
        matrix[:3, 3] = xyz
        matrix[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    return matrix


def generate_urdf_collisions(urdf_path, output_directory):
    """Generate metric link-local colliders from complete URDF visuals.

    The source URDF, its collisions, joints, inertials and visual resources are
    read-only. Return a link-to-files mapping for the caller's NEW URDF export;
    no global hull across moving links and no implicit source-asset replacement.
    """
    source = Path(urdf_path).expanduser().resolve(strict=True)
    output = Path(output_directory).expanduser().resolve()
    if output.exists():
        raise FileExistsError('Collision output must be a new directory')
    root = ET.parse(source).getroot()
    inputs = []
    names = set()
    for link in root.findall('link'):
        name = link.get('name')
        if not name or name in names:
            raise ValueError('URDF link names must be nonempty and unique')
        names.add(name)
        geometries = []
        resources = []
        for visual in link.findall('visual'):
            geometry = visual.find('geometry')
            if geometry is None or len(geometry) != 1:
                raise ValueError('Expected one URDF visual geometry')
            shape = geometry[0]
            if shape.tag == 'mesh':
                filename = shape.get('filename', '')
                if not filename or Path(filename).is_absolute() or '://' in filename:
                    raise ValueError('URDF mesh references must be local relative paths')
                path = (source.parent/filename).resolve(strict=True)
                mesh = _load(path)
                scale = np.fromstring(shape.get('scale', '1 1 1'), sep=' ')
                if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                    raise ValueError('URDF mesh scale must be a positive finite triple')
                mesh.apply_scale(scale)
                resources.append(dict(path=filename, sha256=_sha(path)))
            elif shape.tag == 'box':
                size = np.fromstring(shape.get('size', ''), sep=' ')
                if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
                    raise ValueError('URDF box size must be a positive finite triple')
                mesh = trimesh.creation.box(extents=size)
            elif shape.tag in ('sphere', 'cylinder'):
                radius = float(shape.get('radius', 'nan'))
                length = float(shape.get('length', '1'))
                if not np.isfinite([radius, length]).all() or min(radius, length) <= 0:
                    raise ValueError('URDF primitive dimensions must be positive and finite')
                mesh = (trimesh.creation.icosphere(subdivisions=3, radius=radius) if shape.tag == 'sphere'
                        else trimesh.creation.cylinder(radius=radius, height=length, sections=32))
            else:
                raise ValueError('Unsupported URDF visual geometry: '+shape.tag)
            mesh.apply_transform(_origin(visual))
            _valid(mesh)
            geometries.append(mesh)
        if geometries:
            inputs.append((name, trimesh.util.concatenate(geometries), resources))
    if not inputs:
        raise ValueError('URDF has no visual geometry to decompose')
    output.mkdir(parents=True)
    result = dict(schema_version=1, backend='cuacd', profile='default', status='running',
        path_base='receipt_directory', mesh_units='metres',
        source=dict(path=os.path.relpath(source, output), sha256=_sha(source)), links={})
    try:
        for index, (name, mesh, resources) in enumerate(inputs):
            directory = output/f'link_{index:03d}'
            record = _decompose(mesh, directory,
                dict(urdf_path=os.path.relpath(source, directory), urdf_sha256=_sha(source),
                     link=name, resources=resources, resource_path_base='source_urdf_directory'), 'metres')
            result['links'][name] = dict(receipt=f'{directory.name}/generation.json',
                collision_meshes=[f'{directory.name}/{p}' for p in record['collision_meshes']],
                piece_count=record['piece_count'])
        result['status'] = 'generated_requires_review'
    except Exception as error:
        result.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(output/'generation.json', result)
    return dict(result, output_directory=str(output), receipt_path=str(output/'generation.json'),
        resolved_collision_meshes={name:[str(output/p) for p in row['collision_meshes']]
                                  for name, row in result['links'].items()})
