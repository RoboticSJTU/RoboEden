"""Direct camera geometry, provenance and owner interlocks, independent of GPU availability."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from roboeden_capture.shots import box_pose, track_targets, select_clips
from roboeden_capture.recording import save_json
from roboeden_capture_mcp import server


def test_box_pose_uses_optical_direction_and_metric_distance_including_vertical():
    start = np.eye(4)
    center = np.array([.4,.1,.7])
    for z in ([0,0,-1], [1,2,3], [0,0,1]):
        goal = box_pose(start, center, z, .31)
        np.testing.assert_allclose(goal[:3,3]+.31*goal[:3,2], center, atol=1e-10)
        np.testing.assert_allclose(goal[:3,2], z/np.linalg.norm(z), atol=1e-10)
        assert np.linalg.det(goal[:3,:3])==pytest.approx(1)
    np.testing.assert_allclose(box_pose(start,center,None,None)[:3,3], start[:3,3], atol=1e-10)
    for invalid in (0,-.2,np.nan):
        with pytest.raises(ValueError):box_pose(start,center,None,invalid)


def test_piecewise_straight_camera_track_has_no_return_or_forced_rotation():
    poses=track_targets(np.eye(4),[dict(offset_world_m=[.02,0,0]),
        dict(direction_world=[0,5,0], distance_m=.03),dict(offset_world_m=[0,0,0],look_direction_world=[1,0,0])],.01)
    np.testing.assert_allclose(poses[:2,:3,3],[[.01,0,0],[.02,0,0]])
    np.testing.assert_allclose(poses[2:5,:3,3],[[.02,.01,0],[.02,.02,0],[.02,.03,0]])
    np.testing.assert_allclose(poses[4,:3,:3],np.eye(3))
    np.testing.assert_allclose(poses[-1,:3,3],[.02,.03,0])
    np.testing.assert_allclose(poses[-1,:3,2],[1,0,0],atol=1e-10)
    for waypoint in ({},dict(offset_world_m=[0,0]),dict(direction_world=[0,0,0],distance_m=.2),
                     dict(offset_world_m=[0,0,0],distance_m=.1),dict(direction_world=[1,0,0],distance_m=-1)):
        with pytest.raises(ValueError):track_targets(np.eye(4),[waypoint],.01)


def test_upright_view_keeps_image_horizontal_parallel_to_table():
    pose=box_pose(np.eye(4),np.array([.5,0.,0.]),[1,.5,-.2],.3)
    assert pose[2,0]==pytest.approx(0) and pose[2,1]<0
    with pytest.raises(ValueError,match='stationary hold'):
        track_targets(np.eye(4),[dict(offset_world_m=[0,0,0])],.01)


@pytest.mark.parametrize('look', [[-.2,1,2], [-1,-.3,-2], [0,0,-1], [0,0,1]])
def test_track_reaim_changes_pitch_and_side_without_rolling_the_image(look):
    start = box_pose(np.eye(4),np.zeros(3),[1,.4,-.6],.3)
    poses = track_targets(start,[dict(offset_world_m=[.02,0,0],look_direction_world=look)],.01)
    np.testing.assert_allclose(poses[:,2,0],0,atol=1e-9)  # Every image-right axis is horizontal.
    assert np.all(poses[:,2,1] <= 1e-9)
    np.testing.assert_allclose(poses[-1,:3,2],look / np.linalg.norm(look),atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(poses[:,:3,:3]),1,atol=1e-9)


def test_reaim_starts_at_measured_roll_and_levels_without_changing_aim():
    from scipy.spatial.transform import Rotation
    start = box_pose(np.eye(4),np.zeros(3),[1,0,.5],.3)
    start[:3,:3] = start[:3,:3] @ Rotation.from_euler('z',30,degrees=True).as_matrix()
    look = start[:3,2].copy()
    path = track_targets(start,[dict(offset_world_m=[0,.06,0],look_direction_world=look)],.01)
    np.testing.assert_allclose(path[:,:3,2],np.broadcast_to(look,(len(path),3)),atol=1e-9)
    tilt = np.abs(np.r_[start[2,0],path[:,2,0]])
    assert np.all(np.diff(tilt)<0) and tilt[-1]<1e-9


def test_only_retained_moving_tracks_supply_layout_and_modeling_video():
    def clip(key, kind, bounds, labels):
        return dict(segment_id=key,kind=kind,keep_ranges=[bounds],purposes=['global_localization'],object_ids=labels)
    shots=[clip('initial','overview',[0,1],['a','b']),clip('preview','object',[1,2],['a']),
           clip('layout','overview',[2,6],['a']),clip('near','object',[6,10],['a','b']),
           clip('motion','articulation',[10,14],['b'])]
    frames=[{'T_world_camera':{'wrist':np.eye(4)}} for i in range(14)]
    for i,row in enumerate(frames):
        row['T_world_camera']['wrist'][0,3]=min(i,8)
    def select(models,trims):
        return select_clips(shots,models,trims,['a','b'],tracks={'layout','near'},frames=frames,wrist='wrist')
    models={'a':6,'b':6}
    clips=select(models,{'near':[[6,8]]})
    assert [s['segment_id'] for s in clips]==['initial','layout','near','motion']
    assert clips[2]['reconstruction_evidence']=={k:[dict(source_frame_id=6)] for k in models}
    assert select({'a':3,'b':7},{})
    for refs,trims,message in [
        ({'a':3},{},'Missing modeling video'),({'other':0},{},'unknown inventory'),
        (models,{'layout':[]},'overview video'),(models,{'layout':[[2,3],[4,5]]},'isolated frame'),
        (models,{'near':[[8,10]]},'no measured camera movement'),(models,{'motion':[[10,11]]},'isolated frame'),
        (models,{'initial':[]},'calibration'),(models,{'preview':[[1,2]]},'positioning footage'),
        ({'a':0,'b':6},{},'retained track_camera'),({'a':1,'b':6},{},'retained track_camera'),
        ({'a':3,'b':3},{},'labeled'),({'a':3,'b':10},{},'retained track_camera'),
        (models,{'near':[[7,9]]},'retained track_camera')]:
        with pytest.raises(ValueError,match=message):
            select(refs,trims)


def test_owner_motion_commands_are_single_use_and_blocked_during_a_demo(tmp_path,monkeypatch):
    output=tmp_path/'recording'; ctl=tmp_path/'recording.work/capture_control'
    monkeypatch.setattr(server,'_output',output)
    monkeypatch.setattr(server,'_process',SimpleNamespace(poll=lambda:None))
    save_json(ctl/'state.json',dict(state='ready',token='first'))
    assert server.observe_box('first','cup',[5,6,12,16],'cup',distance_m=.3)['status']=='queued'
    queued=json.loads((ctl/'commands/first.json').read_text())
    assert queued['record']=='endpoint' and queued['distance_m']==.3
    with pytest.raises(ValueError,match='Already submitted'):
        server.track_camera('first','next',[dict(offset_world_m=[0,0,.02])],['cup'])
    save_json(ctl/'state.json',dict(state='busy',token='second',op='record_demonstration'))
    for token in ('first','second'):
        with pytest.raises(ValueError,match='Busy or stale'):server.track_camera(token,'move',[],[])
    assert not (ctl/'commands/second.json').exists()
