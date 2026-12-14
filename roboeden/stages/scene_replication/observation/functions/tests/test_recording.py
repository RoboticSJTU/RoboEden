"""Committed measured samples survive recorder failure without replay or interpolation."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from roboeden_capture import capture as policy
from roboeden_capture.recording import FrameJournal, read_frames, recover, save_json


def sample(step=0):
    frame = SimpleNamespace(rgb=np.full((8,10,3),step,np.uint8),
                            depth=np.full((8,10),.7+step*.01,np.float32),
                            K=np.eye(3),pixel_center_offset=.5,T_world_camera=np.eye(4))
    row = dict(time_s=step*.05,step_index=step,joints=[step*.123],command=[step*.5,1.],
               robot_base_link='base',T_world_root=np.eye(4),
               T_world_camera={'wrist':np.eye(4),'overview':np.eye(4)})
    return row, {'wrist':frame,'overview':frame}


def journal(tmp_path, count=2):
    recorder=FrameJournal(tmp_path,wrist='wrist',fps=20)
    for step in range(count):
        recorder.append(*sample(step))
    return recorder


def test_every_camera_sample_and_measured_pose_committed_together(tmp_path):
    journal(tmp_path)
    rows=read_frames(tmp_path)
    assert [r['frame_id'] for r in rows]==[0,1]
    assert rows[1]['joints']!=rows[1]['command'][:1]
    for row in rows:
        for name in ('wrist','overview'):
            rgb=cv2.imread(str(tmp_path/row['rgb_paths'][name]))
            depth=np.load(tmp_path/row['depth_paths'][name])['depth']
            np.testing.assert_array_equal(rgb,sample(row['frame_id'])[1][name].rgb)
            np.testing.assert_array_equal(depth,sample(row['frame_id'])[1][name].depth)
    with pytest.raises(FileExistsError):FrameJournal(tmp_path,wrist='wrist',fps=20)


def test_torn_final_row_recovers_only_committed_samples_and_unknown_segment(tmp_path):
    journal(tmp_path)
    save_json(tmp_path/'active_segment.json',dict(name='sweep',kind='static_closeup',start_frame=1))
    with (tmp_path/'frames.jsonl').open('ab') as stream:stream.write(b'{"frame_id": 2')
    result=recover(tmp_path,videos=True)
    assert result['status']=='incomplete' and result['frames']==2
    assert result['segments'][0]['kind']=='static_closeup_incomplete'
    rows=json.loads((tmp_path/'frames.json').read_text())
    assert rows[1]['joints']==sample(1)[0]['joints']
    video=cv2.VideoCapture(str(tmp_path/'scene_rgb.mp4'))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT))==2
    video.release()
    # Repeated recovery is stable, not a second trajectory or segment.
    assert len(recover(tmp_path)['segments'])==1


def test_disk_failure_does_not_commit_or_ack_an_incomplete_pair(tmp_path,monkeypatch):
    import roboeden_capture.recording as recording
    recorder=journal(tmp_path,1)
    write=recording.atomic_write
    def fail(path,writer):
        if 'overview' in str(path):raise OSError('disk full')
        return write(path,writer)
    monkeypatch.setattr(recording,'atomic_write',fail)
    with pytest.raises(OSError,match='disk full'):recorder.append(*sample(1))
    assert len(read_frames(tmp_path))==1
    assert recover(tmp_path)['frames']==1


def test_interior_corruption_is_not_silently_skipped(tmp_path):
    journal(tmp_path)
    (tmp_path/'frames.jsonl').write_bytes(b'not-json\n'+(tmp_path/'frames.jsonl').read_bytes())
    with pytest.raises(json.JSONDecodeError):read_frames(tmp_path)


def bare_capture(tmp_path,monkeypatch):
    monkeypatch.setattr(policy,'OUT',tmp_path)
    monkeypatch.setattr(policy,'WRIST','wrist')
    cap=policy.Capture.__new__(policy.Capture)
    cap.frames=[];cap.receipts=[];cap.segments=[];cap._finished=False
    cap.journal=FrameJournal(tmp_path,wrist='wrist',fps=20)
    cap.speed=.4;cap.spacing=.01;cap.fps=20
    cap.obs=SimpleNamespace(robot_base_link='base',sim_time=.05,step_index=1)
    cap.context=SimpleNamespace(joints=np.array([.123]),T_world_root=np.eye(4),images=sample(1)[1])
    cap.last_command=np.array([.5,1.])
    return cap


def test_record_is_durable_before_callback_returns(tmp_path,monkeypatch):
    cap=bare_capture(tmp_path,monkeypatch);cap.record()
    row=read_frames(tmp_path)[0]
    assert row['joints']==[.123] and row['command']==[.5,1.]


def test_unknown_attempt_persisted_before_dispatch_and_never_retried(tmp_path,monkeypatch):
    cap=bare_capture(tmp_path,monkeypatch);cap.record();calls=[]
    def fail(commands):
        rows=json.loads((tmp_path/'trajectory_receipts.json').read_text())
        assert rows[-1]['status']=='submitted_unknown'
        calls.append(commands)
        raise ConnectionError('lost receipt')
    cap.bridge=SimpleNamespace(execute_trajectory=fail)
    with pytest.raises(ConnectionError):cap._execute_commands([[.5,1.]])
    assert len(calls)==1
    assert json.loads((tmp_path/'trajectory_receipts.json').read_text())[0]['command_outcome_unknown']


def test_video_failure_cannot_prevent_measured_metadata_finalization(tmp_path,monkeypatch):
    cap=bare_capture(tmp_path,monkeypatch);cap.record()
    def fail(*args):raise OSError('encoder failed')
    monkeypatch.setattr(policy,'export_videos',fail)
    with pytest.raises(OSError):cap.finish('complete')
    assert json.loads((tmp_path/'frames.json').read_text())[0]['joints']==[.123]
    assert json.loads((tmp_path/'result.json').read_text())['status']=='incomplete'


@pytest.mark.parametrize('stop_signal',[signal.SIGTERM,signal.SIGKILL])
def test_actual_process_termination_keeps_committed_measured_journal(tmp_path,stop_signal):
    # Independent process, production journal and signal handler; no fake pose recovery.
    program='''import os,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from roboeden_capture.capture import stop_signals,CaptureInterrupted
from roboeden_capture.recording import FrameJournal,recover
out=Path(sys.argv[1])
try:
 with stop_signals():
  j=FrameJournal(out,wrist='wrist',fps=20)
  f=SimpleNamespace(rgb=np.zeros((8,10,3),np.uint8),depth=np.ones((8,10),np.float32))
  for i in range(3):j.append(dict(time_s=i*.05,step_index=i,joints=[i*.123],command=[i*.5],T_world_root=np.eye(4),T_world_camera={'wrist':np.eye(4)}),{'wrist':f})
  print('committed',flush=True)
  while True:time.sleep(1)
except CaptureInterrupted as e:
 recover(out,error=str(e));sys.exit(128+e.signum)
'''
    child=subprocess.Popen([sys.executable,'-B','-c',program,str(tmp_path)],stdout=subprocess.PIPE,text=True)
    try:
        assert child.stdout.readline().strip()=='committed'
        child.send_signal(stop_signal);child.wait(timeout=20)
        assert child.returncode==(143 if stop_signal==signal.SIGTERM else -signal.SIGKILL)
        if stop_signal==signal.SIGKILL:assert not (tmp_path/'result.json').exists()
        result=recover(tmp_path)
        assert result['status']=='incomplete' and result['frames']==3
        assert [r['joints'] for r in read_frames(tmp_path)]==[[0.],[.123],[.246]]
    finally:
        if child.poll() is None:child.kill();child.wait()
        child.stdout.close()


def test_track_uses_defined_solver_iteration_budget(tmp_path,monkeypatch):
    cap=bare_capture(tmp_path,monkeypatch);calls=[]
    def track(*args,**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(valid_trajectories=[],failure_reasons=np.array([],dtype=str))
    cap.mp=SimpleNamespace(ik_track=track)
    cap.planning_context=object()
    cap.to_eef=lambda poses:poses
    cap.log_call=lambda *args,**kwargs:None
    cap.environment=lambda:None
    cap.context.configuration=SimpleNamespace(configuration=np.zeros(1))
    with pytest.raises(ValueError,match='No complete'):
        cap.plan_camera('track_camera',dict(waypoints=[{'offset_world_m':[.01,0,0]}]))
    assert calls[0]['solver_options']=={'max_iterations':80}


def test_offline_cli_refuses_live_recorder(tmp_path):
    recorder=journal(tmp_path)
    try:
        done=subprocess.run([sys.executable,'-B','-m','roboeden_capture.recording',str(tmp_path)],capture_output=True,text=True)
        assert done.returncode!=0 and 'live process' in done.stderr
        assert not (tmp_path/'result.json').exists()
    finally:recorder.close()
    done=subprocess.run([sys.executable,'-B','-m','roboeden_capture.recording',str(tmp_path)],capture_output=True,text=True)
    assert done.returncode==0,done.stderr
    assert json.loads(done.stdout)['status']=='incomplete'


def test_journal_export_remains_compatible_with_recorded_input_contract(tmp_path):
    import importlib.util
    root=Path(__file__).resolve().parents[6]
    scripts=root/'roboeden/stages/scene_replication/reconstruction/functions/scripts'
    sys.path.insert(0,str(scripts))
    try:
        spec=importlib.util.spec_from_file_location('capture_handoff_check',scripts/'import_recording.py')
        ingest=importlib.util.module_from_spec(spec);spec.loader.exec_module(ingest)
        journal(tmp_path,3)
        save_json(tmp_path/'calibration.json',dict(camera_name='wrist',width=10,height=8,K=np.eye(3),
                  distortion=[0.]*5,pixel_center_offset=.5,axes='OpenCV right/down/forward',fps=20))
        save_json(tmp_path/'initial_objects.json',dict(frame_id=0,camera='wrist',width=10,height=8,
                  objects=[dict(object_id='fixture',name='Visible fixture',bbox_xyxy=[1,1,4,4])]))
        save_json(tmp_path/'segments.json',dict(fps=20,segments=[dict(name='overview',kind='static_overview',
                  start_frame=0,end_frame_exclusive=3,start_s=0.,end_s=.15)]))
        recover(tmp_path,videos=True)
        checked=ingest.inspect(tmp_path)
        assert checked['count']==3 and len(checked['depths'])==3
    finally:sys.path.remove(str(scripts))


def test_cleanup_failure_does_not_invalidate_verified_delivery(tmp_path,monkeypatch):
    cap=bare_capture(tmp_path,monkeypatch);cap.record();cap.selections=[{}]
    destination=tmp_path/'delivery';destination.mkdir()
    monkeypatch.setattr(policy,'DELIVERY',destination)
    monkeypatch.setattr(policy,'export_delivery',lambda *a,**k:dict(status='complete',frames=1))
    def fail(*args):raise OSError('Temporary media cleanup blocked')
    monkeypatch.setattr(policy,'clean_work_media',fail)
    cap.finish('complete')
    result=json.loads((destination/'result.json').read_text())
    assert result['status']=='complete' and result['frames']==1 and result['cleanup_warning']


def test_transit_updates_measured_state_without_recording_then_sweep_records(tmp_path,monkeypatch):
    cap=bare_capture(tmp_path,monkeypatch)
    cap.arm_count=1;cap.dt=.1;cap.initial_joints=np.zeros(1)
    cap.context.configuration=SimpleNamespace(configuration=np.zeros(1))
    cap.planning_context=object()
    cap.mp=SimpleNamespace(validate_observed_motion=lambda *a,**kw:True)
    cap.robot=SimpleNamespace(capture_context=lambda obs,**kw:SimpleNamespace(
        joints=np.array([obs.position]),configuration=SimpleNamespace(configuration=np.array([obs.position])),
        T_world_root=np.eye(4),images=sample(1)[1]))
    step=[1]
    def execute(commands):
        for command in commands:
            step[0]+=1
            cap._received(SimpleNamespace(position=command[0],robot_base_link='base',
                                          sim_time=step[0]*.1,step_index=step[0]))
        return dict(status='completed',truncated=False,recording_errors=[],command_outcome_unknown=False)
    cap.bridge=SimpleNamespace(execute_trajectory=execute)
    cap.environment=lambda:None
    cap.event=lambda *a,**kw:None
    marks=[];cap.mark=lambda *a,**kw:marks.append(a)
    cap.execute(np.array([[0.],[.2]]),'transfer','transition')
    assert not cap.frames and not read_frames(tmp_path) and not marks
    assert cap.obs.step_index>1 and cap.context.joints[0]==pytest.approx(.2)
    assert cap.receipts[-1]['recorded'] is False
    cap.execute(np.array([[.2],[.3]]),'observe','static_closeup')
    assert cap.frames and len(read_frames(tmp_path))==len(cap.frames)
    assert marks[0][1]=='static_closeup' and cap.receipts[-1]['recorded'] is True
    cap.journal.close()
