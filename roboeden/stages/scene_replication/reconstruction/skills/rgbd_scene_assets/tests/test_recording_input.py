"""Recording import, first-camera geometry, sparse depth and downstream compatibility."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[3]/'functions/scripts'
sys.path.insert(0, str(SCRIPTS))
import import_recording as ingest
import replication_runtime as runtime
import fuse_observations


@pytest.fixture
def recording(tmp_path):
    root=tmp_path/'recording';root.mkdir()
    writer=cv2.VideoWriter(str(root/'scene_rgb.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(64,64))
    for i in range(5):writer.write(np.full((64,64,3),90+i,np.uint8))
    writer.release()
    k=[[80,0,32],[0,80,32],[0,0,1]]
    runtime.save(root/'calibration.json',dict(width=64,height=64,K=k,pixel_center_offset=.5,
        distortion=[0]*5,axes='OpenCV right/down/forward',fps=20))
    t0=np.array([[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]],float)
    frames=[];depths=[]
    (root/'depth').mkdir()
    for i in range(5):
        delta=np.eye(4);delta[0,3]=.01*i
        row=dict(frame_id=i,time_s=i/20,T_world_camera={'fixture_wrist':(t0@delta).tolist()})
        if i%2==0:
            row['depth_path']=f'depth/{i:06d}.npz'
            z=np.full((64,64),2,np.float32);z[24:40,24:40]=1.8;z[0,0]=0
            np.savez_compressed(root/row['depth_path'],depth=z)
            depths.append(dict(frame_id=i,time_s=i/20,path=row['depth_path']))
        frames.append(row)
    runtime.save(root/'frames.json',frames)
    runtime.save(root/'depth_manifest.json',dict(quantity='optical Z metres',frames=depths))
    runtime.save(root/'segments.json',dict(fps=20,segments=[dict(name='overview',kind='static_overview',start_frame=0,end_frame_exclusive=5,start_s=0,end_s=.25)]))
    runtime.save(root/'initial_objects.json',dict(frame_id=0,camera='fixture_wrist',width=64,height=64,
        objects=[dict(object_id='visible_item',name='visible object',bbox_xyxy=[24,24,40,40])]))
    return root


def test_import_preserves_indices_rebases_camera_and_normalizes_depth(recording,tmp_path,monkeypatch):
    from scene_assets_mcp import rgbd_runs
    out=tmp_path/'input';ingest.prepare(recording,out)
    poses=json.loads((out/'camera_poses.json').read_text())
    assert np.allclose(poses['frames'][0]['T_world_camera'],np.eye(4))
    assert np.allclose(np.array(poses['frames'][4]['T_world_camera'])[:3,3],[.04,0,0])
    assert poses['K_integer_center'][0][2]==31.5
    assert 'rgb_path' not in poses['frames'][1] # No fabricated depth for intervening RGB.
    assert np.isnan(np.load(out/'depth/000000.npz')['depth'][0,0])
    assert np.load(recording/'depth/000000.npz')['depth'][0,0]==0
    assert [r['frame_id'] for r in json.loads((out/'depth_manifest.json').read_text())['frames']]==[0,2,4]
    assert json.loads((out/'inventory_seed.json').read_text())['objects'][0]['id']=='visible_item'
    monkeypatch.setenv('SCENE_ASSETS_HOME',str(tmp_path/'runs_home'))
    result=rgbd_runs.create_run(str(out),str(out/'runtime_config.json'),str(out/'inventory_seed.json'))
    assert result['mode']=='recorded_rgbd'
    assert rgbd_runs.limits(result['run_id'])['sam3d_generation_attempts']==4
    manifest=json.loads((Path(result['directory'])/'run.json').read_text())
    assert str(out/'camera_poses.json') in manifest['input_sha256']
    poses['frames'][0]['T_world_camera'][0][3]=1
    runtime.save(out/'camera_poses.json',poses)
    with pytest.raises(ValueError,match='first camera'):
        rgbd_runs.create_run(str(out),str(out/'runtime_config.json'),str(out/'inventory_seed.json'))


def test_nested_intrinsics_and_absolute_sensor_time(recording, tmp_path):
    cal=json.loads((recording/'calibration.json').read_text())
    distortion=cal.pop('distortion')
    cal['cameras']={'fixture_wrist':{'intrinsics':{'distortion_coefficients':distortion}}}
    runtime.save(recording/'calibration.json',cal)
    for name in ('frames.json','depth_manifest.json'):
        doc=json.loads((recording/name).read_text())
        rows=doc if isinstance(doc,list) else doc['frames']
        for row in rows:row['time_s']+=22.7
        runtime.save(recording/name,doc)
    out=tmp_path/'absolute_time_input';ingest.prepare(recording,out)
    poses=json.loads((out/'camera_poses.json').read_text())
    assert poses['frames'][0]['timestamp_s']==0
    assert poses['frames'][0]['recording_timestamp_s']==22.7
    assert json.loads((out/'recording_provenance.json').read_text())['recording_time_origin_s']==22.7
    assert json.loads((out/'calibration.json').read_text())['distortion']==[0]*5


@pytest.mark.parametrize('fault',['time','rotation','depth_escape','segments'])
def test_invalid_recording_rejected(recording,fault,tmp_path):
    if fault in ('time','rotation'):
        rows=json.loads((recording/'frames.json').read_text())
        if fault=='time':rows[2]['time_s']=.5
        else:rows[2]['T_world_camera']['fixture_wrist'][0][0]=3
        runtime.save(recording/'frames.json',rows)
    elif fault=='depth_escape':
        rows=json.loads((recording/'depth_manifest.json').read_text());rows['frames'][0]['path']='../escape.npz'
        np.savez(tmp_path/'escape.npz',depth=np.ones((64,64),np.float32));runtime.save(recording/'depth_manifest.json',rows)
    else:
        rows=json.loads((recording/'segments.json').read_text());rows['segments'][0]['start_frame']=1;runtime.save(recording/'segments.json',rows)
    with pytest.raises(ValueError):ingest.inspect(recording)


def test_recorded_depth_fuses_support_without_external_scene_geometry(recording,tmp_path,monkeypatch):
    out=tmp_path/'input';ingest.prepare(recording,out)
    mask=np.zeros((64,64),np.uint8);mask[24:40,24:40]=255
    cv2.imwrite(str(tmp_path/'mask.png'),mask)
    runtime.save(tmp_path/'masks.json',dict(frames=[dict(frame_index=i,static_approved=True,split='validation' if i==4 else 'train',
        objects=[dict(object_id='visible_item',mask_path=str(tmp_path/'mask.png'))]) for i in [0,2,4]]))
    cfg=runtime.read_config(out/'runtime_config.json');cfg['fusion']['background_stride']=10
    runtime.save(out/'runtime_config.json',cfg)
    dest=tmp_path/'observations'
    monkeypatch.setattr(sys,'argv',['fuse','--poses',str(out/'camera_poses.json'),'--depth-manifest',str(out/'depth_manifest.json'),
        '--masks',str(tmp_path/'masks.json'),'--config',str(out/'runtime_config.json'),'--output',str(dest)])
    fuse_observations.main()
    doc=json.loads((dest/'observations.json').read_text());table=doc['table_plane_world']
    assert np.allclose(table['normal'],[0,0,-1],atol=1e-5)
    assert np.isclose(table['offset_m'],-2,atol=1e-5)
    assert table['requires_visual_support_review'] is True
    assert doc['objects']['visible_item']['all']['points']>0
    assert doc['split']['validation_frames']==[4]


def test_import_preserves_shared_clip_purposes(recording,tmp_path):
    segments=json.loads((recording/'segments.json').read_text())
    segments['segments'][0].update(purposes=['global_localization','object_observation'],
                                   object_ids=['visible_item'],objective='Layout and object features')
    runtime.save(recording/'segments.json',segments)
    out=tmp_path/'multi_purpose_input'
    ingest.prepare(recording,out)
    assert json.loads((out/'recording_segments.json').read_text())==segments
    cap=cv2.VideoCapture(str(out/'scene_rgb.mp4'))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==5
    cap.release()

def test_cli_progress_does_not_change_json_stdout(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['import_recording', '--input', str(recording), '--output', str(tmp_path/'normalized')])
    ingest.main()
    captured = capsys.readouterr()
    assert json.loads(captured.out)['video_frames'] == 5
    for phase, total in [('validate depth', 3), ('normalize depth', 3), ('extract RGB', 5)]:
        assert f'{phase}: {total}/{total} frames (' in captured.err


def test_reuse_exact_capture_image_after_a_cut_and_ignore_stale_hint(recording, tmp_path):
    frames=json.loads((recording/'frames.json').read_text())
    frame=frames[2]
    frame.update(source_frame_id=42, rgb_paths={'fixture_wrist':'selected.png'})
    cv2.imwrite(str(recording/'selected.png'),np.full((64,64,3),48,np.uint8))
    runtime.save(recording/'frames.json',frames)
    hint=dict(frame_id=2,source_frame_id=42,camera='fixture_wrist',rgb_path='selected.png')
    for name, entry in [('valid',hint),('bad-camera',{**hint,'camera':'external'}),
                        ('bad-frame',{**hint,'source_frame_id':2}),('escape',{**hint,'rgb_path':'../other.png'})]:
        runtime.save(recording/'model_images.json',{'visible_item':entry})
        output=tmp_path/name
        receipt=ingest.prepare(recording,output)
        item=json.loads((output/'inventory_seed.json').read_text())['objects'][0]
        if name=='valid':
            chosen=item['model_image']
            assert chosen['source_frame_id']==42 and chosen['frame_id']==2
            assert (output/chosen['rgb_path']).read_bytes()==(recording/'selected.png').read_bytes()
            assert chosen['rgb_sha256']==runtime.sha(recording/'selected.png')
        else:
            assert 'model_image' not in item and receipt['warnings']


def test_partial_views_keep_object_geometry_without_table_or_holdout(recording,tmp_path,monkeypatch):
    out=tmp_path/'input';ingest.prepare(recording,out)
    mask=np.full((64,64),255,np.uint8)
    cv2.imwrite(str(tmp_path/'full.png'),mask)
    # The same frame can fit one object and diagnose another, with no global frame quota.
    rows=[dict(frame_index=0,static_approved=True,objects=[dict(object_id='item',mask_path='full.png')]),
          dict(frame_index=2,static_approved=True,objects=[
              dict(object_id='item',mask_path='full.png',split='validation'),
              dict(object_id='other',mask_path='full.png')])]
    runtime.save(tmp_path/'masks.json',{'frames':rows})
    dest=tmp_path/'clouds'
    monkeypatch.setattr(sys,'argv',['fuse','--poses',str(out/'camera_poses.json'),
        '--depth-manifest',str(out/'depth_manifest.json'),'--masks',str(tmp_path/'masks.json'),
        '--config',str(out/'runtime_config.json'),'--output',str(dest)])
    fuse_observations.main()
    doc=json.loads((dest/'observations.json').read_text())
    assert doc['table_plane_world'] is None and doc['support_status']
    assert doc['objects']['item']['validation']['source_frames']==[2]
    assert doc['objects']['item']['train']['source_frames']==[0]
    assert doc['objects']['other']['train']['source_frames']==[2]
    assert 'validation' not in doc['objects']['other']
    assert not (dest/'index.html').exists()
    monkeypatch.setattr(sys,'argv',['fuse','--plot-existing',str(dest)])
    fuse_observations.main()
    assert all((dest/name).is_file() for name in ('index.html','interactive_pointclouds.html','observed_pointclouds.png'))


def test_small_valid_patch_survives_without_accepting_its_dimensions(recording,tmp_path,monkeypatch):
    out=tmp_path/'input';ingest.prepare(recording,out)
    mask=np.zeros((64,64),np.uint8);mask[27:35,27:35]=255
    cv2.imwrite(str(tmp_path/'patch.png'),mask)
    runtime.save(tmp_path/'masks.json',dict(frames=[dict(frame_index=0,static_approved=True,
        objects=[dict(object_id='item',mask_path='patch.png')])]))
    dest=tmp_path/'result'
    monkeypatch.setattr(sys,'argv',['fuse','--poses',str(out/'camera_poses.json'),'--depth-manifest',str(out/'depth_manifest.json'),
        '--masks',str(tmp_path/'masks.json'),'--config',str(out/'runtime_config.json'),'--output',str(dest)])
    fuse_observations.main()
    doc=json.loads((dest/'observations.json').read_text())
    assert 0<doc['objects']['item']['train']['points']<40
    assert doc['objects']['item']['train']['observed_extent_world_xyz_m'][2]==0
    assert doc['table_plane_world'] is None
