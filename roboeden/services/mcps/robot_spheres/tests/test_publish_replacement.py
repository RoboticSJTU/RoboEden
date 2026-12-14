import importlib
import json
from pathlib import Path
import pytest
from robot_spheres_mcp.model import Model,save,digest
from robot_spheres_mcp.pipeline import certify,finish_bundle
from robot_spheres_mcp.server import Options

publication = importlib.import_module('robot_spheres_mcp.publish')


@pytest.fixture
def bundle(tmp_path,monkeypatch):
    monkeypatch.setattr(publication,'PROJECT',tmp_path)
    monkeypatch.setattr(publication,'VAMP',tmp_path/'vamp')
    # Publication transaction tests use a synthetic C++ header; real binding
    # compilation/FK is covered by motion_planning's published-model suite.
    monkeypatch.setattr(publication,'prepare_python_bindings',lambda *args,**kwargs: {'fixture':True})
    destination = tmp_path/'runtime/resources/robots'/'fixture'
    destination.mkdir(parents=True)
    (tmp_path/'vamp/src/impl/vamp/robots').mkdir(parents=True)
    source = destination/'source.urdf'
    source.write_text('<robot name="fixture"><link name="jaw"><collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision></link></robot>')
    model = Model(source)
    records = [dict(link='jaw',spheres=[[0,0,0,.00999]])]
    save(destination/'robot_config.json',dict(schema_version=1,robot_id='fixture',models={'robot':{'source_urdf':'source.urdf'}}))
    candidate = tmp_path/'candidate'
    candidate.mkdir()
    finish_bundle(model,records,candidate,Options(inner_links=['jaw'],evaluation_samples=1000).model_dump(),
                  certify(model,records,inner_links=['jaw']))
    build = tmp_path/'build'
    build.mkdir()
    for name in ('robot.hh','robot.srdf','cricket.json','collision_check.cpp','collision_check','joint_order.json','compile_command.json'):
        (build/name).write_text('fixture')
    save(build/'cricket.json',dict(urdf=str(build/'robot_spheres.urdf'),srdf=str(build/'robot.srdf'),output=str(build/'robot.hh')))
    save(build/'compile_command.json',['g++',str(build/'collision_check.cpp'),'-o',str(build/'collision_check')])
    manifest = json.loads((candidate/'manifest.json').read_text())
    save(build/'build_report.json',dict(source_urdf_sha256=manifest['source']['urdf_sha256'],source_assets=manifest['source']['assets'],
         source_spheres_sha256=manifest['spheres_sha256'],header_sha256=digest(build/'robot.hh'),module_name='fixture',class_name='Fixture',joint_order={},header=str(build/'robot.hh'),executable=str(build/'collision_check')))
    save(build/'request.json',dict(arguments={}))
    return candidate,build,destination


def test_replacement_requires_explicit_flag_and_preserves_identity(bundle):
    candidate,build,destination = bundle
    publication.publish(candidate,build,'robot',True)
    with pytest.raises(ValueError,match='No clobber'):
        publication.publish(candidate,build,'robot',True)
    metadata = json.loads((destination/'robot_vamp.json').read_text())
    metadata['class_name'] = 'DifferentRobot'
    save(destination/'robot_vamp.json',metadata)
    with pytest.raises(ValueError,match='identity'):
        publication.publish(candidate,build,'robot',True,True)


def test_replacement_rolls_back_every_file_on_install_failure(bundle,monkeypatch):
    candidate,build,destination = bundle
    publication.publish(candidate,build,'robot',True)
    before = {path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}
    synchronized = publication.VAMP/'src/impl/vamp/robots/fixture.hh'
    old_header = synchronized.read_bytes()
    original_link = publication.os.link
    calls = 0
    def failing_link(source,target):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError('Injected install failure')
        return original_link(source,target)
    monkeypatch.setattr(publication.os,'link',failing_link)
    with pytest.raises(OSError,match='Injected'):
        publication.publish(candidate,build,'robot',True,True)
    after = {path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}
    assert after == before
    assert synchronized.read_bytes() == old_header
    monkeypatch.setattr(publication.os,'link',original_link)
    result = publication.publish(candidate,build,'robot',True,True)
    assert digest(result['header']) == result['header_sha256'] == digest(synchronized)


def test_published_snapshot_survives_deleting_source_jobs(bundle):
    import shutil
    candidate, build, destination = bundle
    result = publication.publish(candidate, build, 'robot', True)
    profile=json.loads((destination/'robot_config.json').read_text())
    reserve=profile['pointcloud_self_filter']
    assert 0 < reserve['global_extra_margin_m'] <= .015
    assert reserve['models']['robot']['spheres_sha256'] == result['spheres_sha256']
    shutil.rmtree(candidate)
    shutil.rmtree(build)
    final = Path(result['build_dir'])
    assert Path(result['validation']['header']).read_text() == 'fixture'
    assert Path(result['validation']['executable']).is_file()
    config = json.loads((final/'cricket.json').read_text())
    assert all(Path(config[key]).is_file() for key in ('urdf', 'srdf', 'output'))
    command = json.loads((final/'compile_command.json').read_text())
    assert Path(command[1]).is_file() and Path(command[-1]).is_file()
    assert Path(result['build_arguments']['model_dir']).is_dir()
    assert json.loads((final/'build_report.json').read_text()) == result['validation']


def test_profile_install_failure_rolls_back_model_and_filter_configuration(bundle,monkeypatch):
    candidate,build,destination=bundle
    publication.publish(candidate,build,'robot',True)
    before={path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}
    original_link=publication.os.link
    def failing_profile(source,target):
        if Path(target)==destination/'robot_config.json':
            raise OSError('Injected profile install failure')
        return original_link(source,target)
    monkeypatch.setattr(publication.os,'link',failing_profile)
    with pytest.raises(OSError,match='profile install'):
        publication.publish(candidate,build,'robot',True,True)
    assert {path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}==before


def test_binding_compile_failure_does_not_replace_publication(bundle,monkeypatch):
    candidate,build,destination=bundle
    publication.publish(candidate,build,'robot',True)
    before={path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}
    def failed(*args,**kwargs):raise RuntimeError('binding compilation failed')
    monkeypatch.setattr(publication,'prepare_python_bindings',failed)
    with pytest.raises(RuntimeError,match='binding compilation'):
        publication.publish(candidate,build,'robot',True,True)
    assert {path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}==before


def test_rebuild_binding_failure_preserves_previous_header_snapshot_and_profile(bundle,monkeypatch):
    from robot_spheres_mcp import rebuild
    candidate,build,destination=bundle
    publication.publish(candidate,build,'robot',True)
    before={path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}
    monkeypatch.setattr(rebuild.sys,'argv',['rebuild',str(destination/'robot_vamp.json')])
    monkeypatch.setattr(rebuild,'start',lambda *args: {'job_id':'fixture','directory':str(build)})
    monkeypatch.setattr(rebuild,'get_job',lambda *args: {'status':'succeeded'})
    def failed(*args,**kwargs):raise RuntimeError('rebuild binding compilation failed')
    monkeypatch.setattr(publication,'prepare_python_bindings',failed)
    with pytest.raises(RuntimeError,match='rebuild binding compilation'):
        rebuild.main()
    assert {path.relative_to(destination):path.read_bytes() for path in destination.rglob('*') if path.is_file()}==before


def test_binding_preparation_stages_camera_config_for_robot_loading(tmp_path, monkeypatch):
    from roboeden_robot.motion_planning import build as builder
    from robot_spheres_mcp.python_bindings import prepare
    folder = Path(__file__).resolve().parents[5] / 'runtime/resources/robots/fr3_real'
    profile = json.loads((folder/'robot_config.json').read_text())
    native = folder/profile['python_bindings']['directory']
    calls = []
    def reuse_verified_build(configs, **kwargs):
        robot = Path(configs)/folder.name
        assert (robot/'cameras.json').read_bytes() == (folder/'cameras.json').read_bytes()
        assert (robot/'robot.urdf').is_file()
        calls.append(robot)
        return native
    monkeypatch.setattr(builder, 'build', reuse_verified_build)
    receipt = prepare(folder, tmp_path, profile)
    assert len(calls) == 1 and receipt['module_name'] == profile['python_bindings']['module_name']


def test_relocated_snapshot_uses_local_source_and_preserves_hash_checks(bundle, tmp_path):
    import shutil
    from robot_spheres_mcp.pipeline import load_bundle
    candidate, build, destination = bundle
    publication.publish(candidate, build, 'robot', False)
    relocated = tmp_path/'clone/robot_configs'/destination.name
    shutil.copytree(destination, relocated)
    snapshot = relocated/'robot_vamp_build/model'
    recorded = (snapshot/'manifest.json').read_bytes()
    model, _, _ = load_bundle(snapshot)
    assert model.path == relocated/'source.urdf'
    assert (snapshot/'manifest.json').read_bytes() == recorded
    # The untouched old checkout must not hide a changed or missing local source.
    source = relocated/'source.urdf'
    source.write_text(source.read_text()+'\n')
    with pytest.raises(ValueError, match='Source URDF changed'):
        load_bundle(snapshot)
    source.unlink()
    with pytest.raises(ValueError, match='existing absolute'):
        load_bundle(snapshot)
    assert (destination/'source.urdf').is_file()


def test_relocated_rebuild_passes_local_snapshot_and_replacement_identity(bundle, tmp_path, monkeypatch):
    import shutil
    from robot_spheres_mcp import rebuild
    candidate, build, destination = bundle
    publication.publish(candidate, build, 'robot', False)
    clone = tmp_path/'clone'
    relocated = clone/'runtime/resources/robots'/destination.name
    shutil.copytree(destination, relocated)
    monkeypatch.setattr(publication, 'PROJECT', clone)
    monkeypatch.setattr(rebuild.sys, 'argv', ['rebuild', str(relocated/'robot_vamp.json')])
    def start(kind, arguments, timeout):
        assert arguments['model_dir'] == str(relocated/'robot_vamp_build/model')
        assert arguments['srdf'] == str(relocated/'robot_vamp_build/robot.srdf')
        return {'job_id': 'fixture', 'directory': str(build)}
    monkeypatch.setattr(rebuild, 'start', start)
    monkeypatch.setattr(rebuild, 'get_job', lambda *args: {'status': 'succeeded', 'directory': str(build)})
    before = (destination/'robot_vamp.json').read_bytes()
    rebuild.main()
    assert (destination/'robot_vamp.json').read_bytes() == before
    assert json.loads((relocated/'robot_vamp.json').read_text())['source_urdf'] == str(relocated/'source.urdf')


def test_rebuild_script_selects_its_own_checkout(bundle, tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    candidate, build, destination = bundle
    publication.publish(candidate, build, 'robot', False)
    clone = tmp_path/'clone with spaces'
    relocated = clone/'runtime/resources/robots'/destination.name
    shutil.copytree(destination, relocated)
    activation = clone/'roboeden/tools/installation/activate.sh'
    activation.parent.mkdir(parents=True)
    (clone/'AGENTS.md').write_text('fixture')
    activation.write_text(':\n')
    (clone/'bin').mkdir()
    interpreter = clone/'bin/python'
    interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$ROBOT_SPHERES_PROJECT" "$@"\n')
    interpreter.chmod(0o755)
    monkeypatch.setenv('PATH', str(clone/'bin')+os.pathsep+os.environ['PATH'])
    monkeypatch.setenv('ROBOT_SPHERES_PROJECT', str(tmp_path/'old-checkout'))
    result = subprocess.run(['bash', str(relocated/'robot_rebuild.sh')], check=True,
                            text=True, capture_output=True)
    assert result.stdout.splitlines() == [str(clone), '-m', 'robot_spheres_mcp.rebuild',
                                         str(relocated/'robot_vamp.json')]
