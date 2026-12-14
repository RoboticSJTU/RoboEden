"""Planned segment reviews, useful dense clips and pre-demonstration readiness."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from roboeden_capture import capture as policy
from roboeden_capture.delivery import export_delivery,clean_work_media
from roboeden_capture.recording import FrameJournal,read_frames,save_json


def raw_capture(path,count=12):
    path.mkdir(exist_ok=True)
    journal=FrameJournal(path,wrist='wrist',fps=20)
    for step in range(count):
        frame=SimpleNamespace(rgb=np.full((8,10,3),step,np.uint8),depth=np.full((8,10),1.+step*.01,np.float32))
        journal.append(dict(time_s=7.+step*.05,step_index=100+step,joints=[step*.123],
            command=[step*.4],robot_base_link='base',T_world_root=np.eye(4),
            T_world_camera={'wrist':np.eye(4),'overview':np.array([[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1.]])}),{'wrist':frame,'overview':frame})
    save_json(path/'calibration.json',dict(camera_name='wrist',width=10,height=8,K=np.eye(3),
        distortion=[0.]*5,pixel_center_offset=.5,axes='OpenCV right/down/forward',fps=20))
    save_json(path/'initial_objects.json',dict(frame_id=0,camera='wrist',width=10,height=8,
        objects=[dict(object_id='item',name='Visible item',bbox_xyxy=[1,1,4,4])]))
    journal.close()
    return read_frames(path)


def test_trim_preserves_dense_samples_measured_times_and_edited_mapping(tmp_path):
    work=tmp_path/'work';out=tmp_path/'recording';source=raw_capture(work)
    selections=[dict(segment_id='overview',kind='overview',object_ids=['item'],objective='Identity and layout',reason='Useful views',keep_ranges=[[0,2],[4,6]],
                     reconstruction_evidence={'item':[{'source_frame_id':1},{'source_frame_id':5}]}),
                dict(segment_id='detail',kind='object',object_ids=['item'],objective='Key structure',reason='Clear feature',keep_ranges=[[8,12]])]
    result=export_delivery(work,out,selections)
    assert result['frames']==8 and result['dense_rgbd']
    assert result['reconstruction_ready'] and 'no second visual review' in result['workflow_acceptance']
    rows=json.loads((out/'frames.json').read_text())
    indices=[0,1,4,5,8,9,10,11]
    assert [r['source_frame_id'] for r in rows]==indices
    assert [r['time_s'] for r in rows]==[source[i]['time_s'] for i in indices]
    assert [r['video_time_s'] for r in rows]==[i/20 for i in range(8)]
    assert [r['joints'] for r in rows]==[source[i]['joints'] for i in indices]
    assert rows[2]['step_index']==104
    for row in rows:
        for camera in ('wrist','overview'):
            depth=np.load(out/row['depth_paths'][camera])['depth']
            np.testing.assert_array_equal(depth,np.load(work/source[row['source_frame_id']]['depth_paths'][camera])['depth'])
            assert (out/row['rgb_paths'][camera]).is_file()
    segments=json.loads((out/'segments.json').read_text())['segments']
    assert [(s['start_frame'],s['end_frame_exclusive']) for s in segments]==[(0,2),(2,4),(4,8)]
    assert [s['reconstruction_evidence']['item'][0]['frame_id'] for s in segments[:2]]==[1,3]
    assert segments[-1]['kind']=='static_closeup'
    clean_work_media(work)
    assert not (work/'rgb').exists() and not (work/'depth').exists()
    assert all((out/r['depth_path']).is_file() for r in rows)


def test_calibration_alone_is_inventory_not_a_complete_export(tmp_path):
    work=tmp_path/'work'; raw_capture(work,1)
    reference=[dict(segment_id='initial',kind='overview',object_ids=['item'],objective='Calibration',
                    reason='Inventory reference',keep_ranges=[[0,1]])]
    with pytest.raises(ValueError,match='continuous video'):
        export_delivery(work,tmp_path/'full',reference)
    assert not export_delivery(work,tmp_path/'inventory',reference,status='inventory_only')['reconstruction_ready']


def test_camera_trajectory_has_no_added_settling_frames_or_tracking_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(policy,'OUT',tmp_path)
    cap=policy.Capture.__new__(policy.Capture)
    cap.frames=[{}];cap.arm_count=1;cap.speed=1.;cap.dt=.1
    cap.context=SimpleNamespace(configuration=SimpleNamespace(configuration=np.array([0.])),joints=np.array([0.]))
    cap.last_command=np.array([0.,1.]);cap.planning_context=object()
    cap.mp=SimpleNamespace(validate_observed_motion=lambda *a,**k:True)
    submitted=[]
    cap._execute_commands=lambda commands:(submitted.extend(commands) or .2)
    cap.mark=lambda *a,**k:None;cap.event=lambda *a,**k:None;cap.environment=lambda:None
    cap.execute(np.array([[0.],[.2]]),'view','transition')
    # One start sample and two interpolated motion samples, with no padded dwell.
    np.testing.assert_allclose(np.asarray(submitted),[[0.,1.],[.1,1.],[.2,1.]])
    assert not (tmp_path/'active_segment.json').exists()


def test_edited_dense_delivery_imports_into_stage2_without_changing_measured_source_times(tmp_path):
    import importlib.util,sys
    root=Path(__file__).resolve().parents[6]
    scripts=root/'roboeden/stages/scene_replication/reconstruction/functions/scripts';sys.path.insert(0,str(scripts))
    try:
        spec=importlib.util.spec_from_file_location('segmented_handoff',scripts/'import_recording.py')
        ingest=importlib.util.module_from_spec(spec);spec.loader.exec_module(ingest)
        work=tmp_path/'work';out=tmp_path/'recording';raw_capture(work)
        export_delivery(work,out,[dict(segment_id='useful',kind='overview',object_ids=['item'],objective='Reference views',reason='Useful dense clips',keep_ranges=[[0,3],[8,12]])])
        normalized=tmp_path/'normalized';summary=ingest.prepare(out,normalized)
        assert summary['video_frames']==7 and summary['depth_frames']==7
        poses=json.loads((normalized/'camera_poses.json').read_text())['frames']
        assert poses[3]['timestamp_s']==.15
        assert poses[3]['recording_timestamp_s']==pytest.approx(7.4)
        assert poses[3]['source_frame_index']==8
        provenance=json.loads((normalized/'recording_provenance.json').read_text())
        assert 'edited frame_index' in provenance['timestamp_equation']
        # The existing bundle binder consumes the clipped recording unchanged.
        from scene_assets_mcp.agent_bundle import _binding,_hash
        config=dict(mode='recorded_rgbd',input_directory=str(normalized),input_sha256={
            str(normalized/name):_hash(normalized/name) for name in ('camera_poses.json','recording_provenance.json')})
        transform,binding=_binding(config,dict(world_frame='First recorded OpenCV camera: X right, Y down, Z forward; metres'))
        np.testing.assert_allclose(transform,np.eye(4))
        assert binding['root_link']=='base' and binding['camera_id']=='wrist'
        # Missing a single retained depth sample invalidates a declared-dense handoff.
        manifest=json.loads((out/'depth_manifest.json').read_text());manifest['frames'].pop()
        save_json(out/'depth_manifest.json',manifest)
        with pytest.raises(ValueError,match='Dense'):ingest.inspect(out)
    finally:sys.path.remove(str(scripts))


def test_public_robot_deployment_remains_relative_and_rejects_resource_escape(tmp_path):
    from roboeden_capture.delivery import copy_public_robot
    import tomllib
    package=tmp_path/'public/robots/test_arm';package.mkdir(parents=True)
    save_json(package/'robot_config.json',dict(robot_id='test_arm'))
    save_json(package/'camera.json',dict(robot='test_arm'))
    config=dict(robot_configs=str(package.parent),robot_id='test_arm',camera_config='camera.json')
    output=tmp_path/'delivery';copy_public_robot(config,output)
    exported=tomllib.loads((output/'deployment/robot.toml').read_text())
    assert exported['robot']['selection']=='robots/test_arm/robot_config.json' and exported['robot']['camera_config']=='camera.json'
    assert (output/'deployment/robots/test_arm/robot_config.json').exists()
    secret=tmp_path/'unrelated';secret.write_text('outside')
    (package/'escape').symlink_to(secret)
    with pytest.raises(ValueError,match='escapes'):copy_public_robot(config,tmp_path/'bad')


def test_annotated_box_uses_public_depth_without_model_inference():
    frame=SimpleNamespace(depth=np.ones((8,10)),K=np.eye(3),
                          T_world_camera=np.eye(4),pixel_center_offset=.5)
    frame.depth[2,2]=np.nan
    result=policy.localize_box(frame,[2,2,6,6],depth_limit=2.5)
    assert result['bbox_xyxy']==[2,2,6,6]
    np.testing.assert_allclose(result['center'],[4,4,1])
    with pytest.raises(ValueError,match='inside'):
        policy.localize_box(frame,[-1,0,2,2],depth_limit=2.5)
    frame.depth[:]=0
    with pytest.raises(ValueError,match='No measured depth'):
        policy.localize_box(frame,[2,2,6,6],depth_limit=2.5)


def test_export_labels_unrecorded_transfer_as_a_cut(tmp_path):
    work=tmp_path/'work';out=tmp_path/'recording';rows=raw_capture(work,5)
    for row in rows[2:]:
        row['step_index']+=20
        row['time_s']+=1
    (work/'frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result=export_delivery(work,out,[dict(segment_id='views',kind='object',object_ids=['item'],
        objective='Features',reason='Useful views',keep_ranges=[[0,5]])])
    assert result['frames']==5
    assert [(s['source_start_frame'],s['source_end_frame_exclusive']) for s in result['segments']]==[(0,2),(2,5)]
    delivered=json.loads((out/'frames.json').read_text())
    assert delivered[2]['step_index']==122 and delivered[2]['time_s']==pytest.approx(8.1)


def test_delivered_articulation_clip_identifies_recorded_parts(tmp_path):
    work=tmp_path/'work';output=tmp_path/'recording';raw_capture(work,5)
    selections=[
        dict(segment_id='overview',kind='overview',object_ids=['fryer'],objective='Layout',
             reason='Useful view',keep_ranges=[[0,2]]),
        dict(segment_id='basket_motion',kind='articulation',object_ids=['fryer'],part_ids=['basket'],
             objective='Full basket travel',reason='Complete motion',keep_ranges=[[2,5]]),
    ]
    segments=export_delivery(work,output,selections)['segments']
    assert 'part_ids' not in segments[0]
    assert segments[1]['part_ids']==['basket']


def test_multi_purpose_clip_is_exported_once(tmp_path):
    work=tmp_path/'work';out=tmp_path/'recording';raw_capture(work,5)
    purposes=['global_localization','object_observation']
    plan=dict(segments=[dict(segment_id='shared',kind='overview',object_ids=['a','b'],
                            objective='Layout and object features',purposes=purposes)])
    result=export_delivery(work,out,[dict(plan['segments'][0],keep_ranges=[[0,2],[2,5]],reason='Useful shared evidence')])
    assert result['frames']==5
    segments=json.loads((out/'segments.json').read_text())['segments']
    assert len(segments)==2
    assert all(s['purposes']==purposes and s['object_ids']==['a','b'] for s in segments)
    assert result['segments']==segments
    assert [r['source_frame_id'] for r in read_frames(out)]==list(range(5))


def test_legacy_segment_purposes_and_explicit_labels():
    from roboeden_capture.segments import segment_purposes
    assert segment_purposes({'kind':'overview'})==['global_localization']
    assert segment_purposes({'kind':'object'})==['object_observation']
    assert segment_purposes({'kind':'articulation'})==['articulation_motion']
    assert segment_purposes({'kind':'articulation','purposes':['articulation_motion','object_observation']})==['articulation_motion','object_observation']
