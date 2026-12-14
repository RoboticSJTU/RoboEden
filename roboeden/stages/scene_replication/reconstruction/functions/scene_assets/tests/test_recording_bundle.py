"""Recording closure, no-op maintenance and rejection of incomplete/escaped inputs."""
import json
import pytest
from roboeden.stages.scene_replication.reconstruction.functions.scene_assets.tests.test_agent_bundle import reconstruction
from scene_assets_mcp.agent_bundle import prepare_agent_bundle
from scene_assets_mcp.recording_bundle import read, write, digest, export_recording, verify_recording, backfill_recording


def source(reconstruction):
    run, _, _, run_doc, _ = reconstruction
    from pathlib import Path
    p=read(Path(run_doc['input_directory'])/'recording_provenance.json')
    return Path(p['recording_directory']),p['source_sha256']


def test_preserve_complete_bundle(reconstruction,tmp_path):
    run,_,config,_,_=reconstruction
    out=tmp_path/'bundle'
    prepare_agent_bundle(str(run),str(out),str(config))
    before={str(p):digest(p) for p in out.rglob('*') if p.is_file()}
    assert backfill_recording(out,run)['status']=='unchanged'
    assert before=={str(p):digest(p) for p in out.rglob('*') if p.is_file()}
    manifest = verify_recording(out/'recording')
    assert manifest['camera_config'] == 'measured.json'
    assert read(out/'bundle.json')['robot']['camera_config'] == 'camera.json'


@pytest.mark.parametrize('case',['missing_depth','escape','wrong_hash','wrong_joint_state'])
def test_reject_bad_recording(reconstruction,tmp_path,case):
    src,hashes=source(reconstruction)
    frames=read(src/'frames.json')
    if case=='missing_depth': (src/'depth/0.npz').unlink()
    if case=='escape': frames[0]['rgb_paths']['wrist']='../outside.png';(src.parent/'outside.png').write_bytes(b'x')
    if case=='wrong_joint_state':frames[0]['joints']=[0.0]
    write(src/'frames.json',frames)
    hashes['frames.json']=digest(src/'frames.json')
    if case=='wrong_hash':hashes['frames.json']='bad'
    out=tmp_path/'new'
    with pytest.raises((ValueError,FileNotFoundError)):
        export_recording(src,out,robot_id='fixture',source_hashes=hashes)
    assert not out.exists()


def test_backfill_preserves_scene(reconstruction,tmp_path):
    import shutil
    run,_,config,_,_=reconstruction
    out=tmp_path/'bundle';prepare_agent_bundle(str(run),str(out),str(config))
    shutil.rmtree(out/'recording')
    b=read(out/'bundle.json');b.pop('recording');write(out/'bundle.json',b)
    write(out/'sha256.json',{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file() and p.name!='sha256.json'})
    before=digest(out/'scene.json')
    assert backfill_recording(out,run)['status']=='added'
    assert digest(out/'scene.json')==before


def test_damaged_existing_recording_is_not_overwritten(reconstruction,tmp_path):
    run,_,config,_,_=reconstruction
    out=tmp_path/'bundle';prepare_agent_bundle(str(run),str(out),str(config))
    target=out/'recording/scene_rgb.mp4';target.write_bytes(b'damaged')
    before={str(p):digest(p) for p in out.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='integrity'):
        backfill_recording(out,run)
    assert before=={str(p):digest(p) for p in out.rglob('*') if p.is_file()}


@pytest.mark.parametrize('fault', ['measured_joint', 'root', 'external', 'missing_camera', 'selector'])
def test_reject_inconsistent_capture_binding(reconstruction,tmp_path,fault):
    from roboeden_robot.recorded_frames import capture_binding
    src,_ = source(reconstruction)
    package = src/'deployment/robots/fixture'
    frames = read(src/'frames.json')
    rig = read(package/'measured.json')
    from copy import deepcopy
    fixed = deepcopy(rig['cameras'][0])
    fixed.update(name='external', parent_link='world')
    fixed['extrinsics']['T_parent_camera'] = frames[0]['T_world_camera']['wrist']
    rig['cameras'].append(fixed)
    for path in (package/'measured.json',src/'deployment/robot_cameras.json'):
        write(path,rig)
    cals = read(src/'camera_calibrations.json');cals['external'] = cals['wrist']
    write(src/'camera_calibrations.json',cals)
    for key in ('T_world_camera','rgb_paths','depth_paths'):
        frames[0][key]['external'] = deepcopy(frames[0][key]['wrist'])
    frames.append(deepcopy(frames[0])); frames[1]['frame_id'] = 1
    write(src/'frames.json',frames)
    capture_binding(src)
    if fault=='measured_joint': frames[1]['joints'][0] += .1
    if fault=='root': frames[1]['T_world_root'][0][3] += .1
    if fault=='external': frames[1]['T_world_camera']['external'][1][3] -= .25
    if fault=='missing_camera': del frames[1]['rgb_paths']['external']
    if fault=='selector': (src/'deployment/robot.toml').write_text('[robot]\ncamera_config="default.json"')
    write(src/'frames.json',frames)
    with pytest.raises(ValueError):
        capture_binding(src)


def test_acquisition_seal_and_stage1_to_stage2_export(reconstruction,tmp_path):
    """Run the capture writer, source seal and reconstruction export with different runtime cameras."""
    from roboeden_capture.recording import FrameJournal, save_json
    from roboeden_robot.recorded_frames import BINDING, capture_binding, checked_capture_binding

    src, hashes = source(reconstruction)
    package = src/'deployment/robots/fixture'
    setup = dict(robot_id='fixture',camera_config='measured.json',
        camera_sha256=digest(package/'measured.json'),profile_sha256=digest(package/'robot_config.json'),
        urdf_sha256=digest(package/'robot.urdf'),joint_order=['arm','finger'])
    journal = FrameJournal(tmp_path/'work',wrist='wrist',fps=20,capture_setup=setup)
    journal.close()
    save_json(src/'recording.json',read(tmp_path/'work/recording.json'))
    with pytest.raises(ValueError,match='Missing frame binding'):
        checked_capture_binding(src)
    binding,_ = capture_binding(src)
    save_json(src/BINDING,binding)
    hashes[BINDING] = digest(src/BINDING)
    out=tmp_path/'export'
    manifest=export_recording(src,out,robot_id='fixture',source_hashes=hashes)
    assert verify_recording(out)==manifest
    assert digest(out/BINDING)==hashes[BINDING]
    # Even a geometry-equivalent edit cannot be relabelled as the acquired profile.
    for p in [package/'measured.json',src/'deployment/robot_cameras.json']:
        p.write_text(p.read_text()+'\n')
    with pytest.raises(ValueError,match='since acquisition'):
        checked_capture_binding(src)


def test_moving_measured_root_and_wrist_joint_compose_in_order(reconstruction):
    import numpy as np
    from roboeden_robot.recorded_frames import capture_binding
    from copy import deepcopy
    src,_=source(reconstruction)
    rows=read(src/'frames.json')
    # The bridge root can move after the initial frame. Its rotation does not
    # commute with the measured hand rotation or the nonzero mount translation.
    row=deepcopy(rows[0]);row.update(frame_id=1,joints=[np.pi/2,.04])
    base=np.array([[1,0,0,3],[0,0,-1,-2],[0,1,0,1],[0,0,0,1.]])
    hand=np.array([[0,-1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1.]])
    mount=np.linalg.inv(rows[0]['T_world_root']) @ rows[0]['T_world_camera']['wrist']
    row['T_world_root']=base.tolist()
    row['T_world_camera']['wrist']=(base @ hand @ mount).tolist()
    rows.append(row);write(src/'frames.json',rows)
    binding, errors=capture_binding(src)
    assert binding['frame_count']==2 and errors['wrist'] < 1e-12
    row['T_world_camera']['wrist']=(hand @ base @ mount).tolist()
    write(src/'frames.json',rows)
    with pytest.raises(ValueError,match='frame 1, camera wrist'):
        capture_binding(src)


def test_capture_delivery_is_directly_exportable(reconstruction,tmp_path):
    """A new dense capture delivery must carry its binding without a maintenance step."""
    import numpy as np
    from types import SimpleNamespace
    from roboeden_capture.recording import FrameJournal
    from roboeden_capture.delivery import export_delivery

    fixture,_=source(reconstruction)
    package=fixture/'deployment/robots/fixture'
    work=tmp_path/'acquisition';delivery=tmp_path/'delivery'
    setup=dict(robot_id='fixture',camera_config='measured.json',
               camera_sha256=digest(package/'measured.json'),profile_sha256=digest(package/'robot_config.json'),
               urdf_sha256=digest(package/'robot.urdf'),joint_order=['arm','finger'])
    journal=FrameJournal(work,wrist='wrist',fps=20,capture_setup=setup)
    frame=read(fixture/'frames.json')[0]
    image=SimpleNamespace(rgb=np.zeros((2,2,3),np.uint8),depth=np.ones((2,2),np.float32))
    try:
        for i in range(3):
            journal.append(dict(frame,time_s=i/20,step_index=i),{'wrist':image})
    finally:
        journal.close()
    for name in ('camera_calibrations.json','calibration.json'):
        write(work/name,read(fixture/name))
    selection=[dict(segment_id='views',keep_ranges=[[0,3]],kind='overview',object_ids=['item'],
                    objective='Fixture overview',reason='Synchronized frames')]
    with pytest.raises(ValueError,match='acquisition deployment'):
        export_delivery(work,delivery,selection)
    result=export_delivery(work,delivery,selection,robot_config=dict(robot_configs=str(package.parent),
                           robot_id='fixture',camera_config='measured.json'))
    assert result['reconstruction_ready']
    hashes={k:digest(delivery/k) for k in ('scene_rgb.mp4','calibration.json','frames.json','segments.json','frame_binding.json')}
    out=tmp_path/'downstream'
    export_recording(delivery,out,robot_id='fixture',source_hashes=hashes)
    assert verify_recording(out)['camera_config']=='measured.json'
