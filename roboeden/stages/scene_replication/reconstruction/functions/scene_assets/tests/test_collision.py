"""CuACD defaults, frame preservation and non-destructive dispatch without CUDA."""
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from scene_assets_mcp import collision, operations


@pytest.fixture
def backend(monkeypatch):
    state = SimpleNamespace(pools=[], closed=[], remesh=False, oom=False, fail=False, count=1, calls=[])

    class Context:
        def __init__(self, pool_bytes):
            self.pool = pool_bytes
            state.pools.append(pool_bytes)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            state.closed.append(self.pool)

        def check_mesh(self, vertices, faces):
            return dict(needs_remesh=state.remesh)

        def preprocess(self, vertices, faces, resolution):
            assert resolution == 64
            state.calls.append('preprocess')
            return vertices, faces

        def lookahead_decompose(self, vertices, faces, **parameters):
            assert parameters == collision.DEFAULT_PARAMETERS
            if state.fail:
                raise RuntimeError('unrelated device error')
            if state.oom and len(state.pools) == 1:
                raise RuntimeError('plane_cut:scratch_oom, plane_cut:pool_oom')
            return [(vertices, faces, vertices, faces)]*state.count

        def pool_usage(self):
            return 1024

    monkeypatch.setitem(sys.modules, 'cuacd', SimpleNamespace(Context=Context))
    original = collision.importlib.metadata.version
    monkeypatch.setattr(collision.importlib.metadata, 'version',
                        lambda name: '0.1.0' if name == 'cuacd' else original(name))
    return state


def box_file(tmp_path):
    shape = trimesh.creation.box(extents=[.1, .2, .3])
    shape.apply_translation([.7, -.4, .8])
    path = tmp_path/'visual.glb'
    shape.export(path)
    return path


def test_default_preserves_source_and_frame(tmp_path, backend):
    source = box_file(tmp_path)
    before = source.read_bytes()
    out = tmp_path/'collision'
    result = collision.generate_mesh_collisions(source, out, 'native')
    assert source.read_bytes() == before
    assert result['status'] == 'generated_requires_review'
    assert result['mesh_units'] == 'native'
    assert result['piece_count'] == 1 and result['runtime_file_limit_compatible']
    np.testing.assert_allclose(collision._load(out/'part_000.obj').bounds, collision._load(source).bounds, atol=1e-7)
    receipt = json.loads((out/'generation.json').read_text())
    assert receipt['source']['path'] == '../visual.glb'
    assert 'resolved_collision_meshes' not in receipt
    assert hashlib.sha256((out/'part_000.obj').read_bytes()).hexdigest() == receipt['pieces'][0]['sha256']
    assert backend.pools == backend.closed == [2*1024**3]
    with pytest.raises(FileExistsError):
        collision.generate_mesh_collisions(source, out)
    assert backend.pools == [2*1024**3]


def test_auto_preprocessing_and_bounded_memory_retry(tmp_path, backend):
    backend.remesh = backend.oom = True
    result = collision.generate_mesh_collisions(box_file(tmp_path), tmp_path/'output')
    assert backend.pools == backend.closed == [2*1024**3, 8*1024**3]
    assert backend.calls == ['preprocess', 'preprocess']
    assert [x['status'] for x in result['attempts']] == ['failed', 'succeeded']


def test_unrelated_failure_is_not_retried_or_accepted(tmp_path, backend):
    backend.fail = True
    with pytest.raises(RuntimeError, match='unrelated device'):
        collision.generate_mesh_collisions(box_file(tmp_path), tmp_path/'output')
    receipt = json.loads((tmp_path/'output/generation.json').read_text())
    assert receipt['status'] == 'failed'
    assert len(backend.pools) == 1
    assert not list((tmp_path/'output').glob('part_*.obj'))


@pytest.mark.parametrize('count, compatible', [(300, True), (301, False)])
def test_rigid_collision_file_boundary(tmp_path, backend, count, compatible):
    from roboeden_sapien import ObjectConfig
    from roboeden_scene_assets_mcp import server

    source = box_file(tmp_path)
    backend.count = count
    result = collision.generate_mesh_collisions(source, tmp_path/'output')
    paths = result['resolved_collision_meshes']
    assert result['runtime_file_limit'] == 300
    assert result['runtime_file_limit_compatible'] is compatible
    assert len(paths) == result['piece_count'] == count
    args = dict(name='test', shape='mesh', visual_mesh=str(source), collision_meshes=paths)
    if compatible:
        assert len(ObjectConfig(**args).collision_meshes) == count
        assert server.check_clearance(paths, [[.7,-.4,0]], [[0,0,1]], 2)['blocked'] == [True]
    else:
        with pytest.raises(ValueError, match='at most 300'):
            ObjectConfig(**args)
        with pytest.raises(ValueError, match='1..300 meshes'):
            server.check_clearance(paths, [[.7,-.4,0]], [[0,0,1]], 2)


def test_urdf_frames_and_no_source_collision_replacement(tmp_path, backend):
    urdf = tmp_path/'model.urdf'
    urdf.write_text('''<robot name="test"><link name="base"/>
      <link name="drawer"><visual><origin xyz=".1 .2 .3" rpy="0 0 1.5707963267948966"/>
      <geometry><box size=".1 .2 .3"/></geometry></visual>
      <collision><geometry><box size="9 9 9"/></geometry></collision></link></robot>''')
    original = urdf.read_bytes()
    result = collision.generate_urdf_collisions(urdf, tmp_path/'collisions')
    assert urdf.read_bytes() == original
    assert set(result['links']) == {'drawer'}
    generated = collision._load(result['resolved_collision_meshes']['drawer'][0])
    np.testing.assert_allclose(generated.extents, [.2, .1, .3], atol=1e-7)
    np.testing.assert_allclose(generated.bounds.mean(0), [.1, .2, .3], atol=1e-7)
    assert not (tmp_path/'collisions/model.urdf').exists()


def test_urdf_mesh_scale_and_unsafe_references(tmp_path, backend):
    shape = trimesh.creation.box(extents=[.1,.1,.1])
    shape.export(tmp_path/'box.obj')
    urdf = tmp_path/'model.urdf'
    text = '<robot><link name="body"><visual><geometry><mesh filename="{}" scale="2 3 4"/></geometry></visual></link></robot>'
    urdf.write_text(text.format('box.obj'))
    result = collision.generate_urdf_collisions(urdf, tmp_path/'good')
    np.testing.assert_allclose(collision._load(result['resolved_collision_meshes']['body'][0]).extents,[.2,.3,.4],atol=1e-7)
    urdf.write_text(text.format('package://private/box.obj'))
    with pytest.raises(ValueError, match='local relative'):
        collision.generate_urdf_collisions(urdf, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_collision_worker_dispatch(tmp_path, backend):
    source = box_file(tmp_path)
    result = operations.execute_operation('collision_generation', dict(mesh=str(source),mesh_units='metres'),tmp_path/'output')
    assert result['backend'] == 'cuacd'
    with pytest.raises(ValueError, match='exactly one'):
        operations.execute_operation('collision_generation', dict(mesh=str(source),urdf=str(source)),tmp_path/'bad')


def test_mcp_enqueues_serial_worker_and_validates_inputs(tmp_path,monkeypatch):
    from roboeden_scene_assets_mcp import server
    source = box_file(tmp_path)
    calls = []
    monkeypatch.setattr(server.jobs,'start',lambda operation,args,timeout: calls.append((operation,args,timeout)) or {'job_id':'test'})
    assert server.start_collision_generation(mesh_path=str(source)) == {'job_id':'test'}
    assert calls[0][0] == 'collision_generation' and calls[0][1]['mesh'] == str(source)
    with pytest.raises(ValueError,match='exactly one'):
        server.start_collision_generation()
    with pytest.raises(ValueError,match='metric'):
        server.start_collision_generation(urdf_path=str(source),mesh_units='native')
