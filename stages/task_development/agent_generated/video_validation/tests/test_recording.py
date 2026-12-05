"""Small public recording fixtures; no GPU, runtime or model inference."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from PIL import Image
from stages.task_development.agent_generated.video_validation.recording import Recording, select_diverse, digest
from stages.task_development.agent_generated.video_validation.planning import run_plan, NoRuntime


def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))


@pytest.fixture
def recording(tmp_path):
    bundle=tmp_path/'bundle';root=bundle/'recording';root.mkdir(parents=True)
    Image.new('RGB',(3,2)).save(root/'rgb.png');np.savez(root/'depth.npz',depth=np.ones((2,3),dtype=np.float32))
    frames=[]
    for i in range(5):
        t=np.eye(4);t[0,3]=i*.1
        frames.append(dict(frame_id=i,source_frame_id=10+i,time_s=i+.5,video_time_s=i/20,
            step_index=i,robot_base_link='base',joints=[i*.1,.02,.02],T_world_root=np.eye(4).tolist(),
            T_world_camera={'wrist':t.tolist()},rgb_paths={'wrist':'rgb.png'},depth_paths={'wrist':'depth.npz'}))
    write(root/'frames.json',frames)
    write(root/'cal.json',{'wrist':dict(K=np.eye(3).tolist(),width=3,height=2,pixel_center_offset=0)})
    write(root/'segments.json',{'segments':[{'start_frame':0,'end_frame_exclusive':5,'name':'review'}]})
    write(root/'manifest.json',dict(schema='roboeden-recording-validation-v1',frames='frames.json',
        calibrations='cal.json',segments='segments.json',joint_order=['arm','left','right'],
        robot_configs='robots',robot_id='fixture',camera_config='cameras.json',
        sha256={p.name:digest(p) for p in root.iterdir() if p.is_file()}))
    write(bundle/'bundle.json',{'recording':'recording/manifest.json'})
    return Recording(bundle)


class FakeRobot:
    def get_parameters(self):
        return dict(arm_joint_names=['arm'],gripper_joint_names=['left','right'],root_link='base',
                    configuration_fingerprint='fixture',gripper={'open':{'left':.04,'right':.04},'close':{'left':0,'right':0}})
    def capture_context(self,obs,**kwargs):
        t=np.eye(4);t[0,3]=obs.robot_state.joint_positions[0]
        return SimpleNamespace(images={'wrist':SimpleNamespace(T_world_camera=t,K=np.eye(3))})


def test_observation_and_calibration(recording):
    obs,ctx=recording.context(3,FakeRobot())
    assert obs.robot_state.gripper_position==pytest.approx(.5)
    assert list(obs.robot_state.joint_positions)==pytest.approx([.3])
    assert obs.extras['source']=='recorded_measured_state'
    assert recording.describe(3)['source_frame_id']==13
    recording.calibrations['wrist']['K'][0][0]=2
    with pytest.raises(ValueError,match='intrinsics'):recording.context(3,FakeRobot())


def test_select_diverse_and_limit(recording):
    candidates=[dict(frame_id=i,suitable=True,reason='reviewed',variation='same') for i in range(5)]
    selected=select_diverse(recording,candidates)
    assert len(selected)==4
    assert {selected[0]['frame_id'],selected[1]['frame_id']}=={0,4}
    assert select_diverse(recording,[])==[]
    with pytest.raises(ValueError):select_diverse(recording,candidates,5)
    with pytest.raises(ValueError):select_diverse(recording,[{'frame_id':0}])


def test_missing_depth_and_changed_input(recording):
    (recording.root/'depth.npz').unlink()
    with pytest.raises(FileNotFoundError):recording.observation(0,FakeRobot())
    with pytest.raises(ValueError):recording.file('../escape')


def complete_skill(ctrl,request):
    ctrl.execute_trajectory(np.ones((2,2))*.5,[{'name':'whole_primary'}],final_joints=[0],final_eef=np.eye(4))
    raise AssertionError('Must not continue after primary capture')


def invalid_runtime_skill(ctrl,request):
    ctrl.client.execute_trajectory([[0,0]])


class Request:
    @classmethod
    def model_validate(cls,value):return value


class Settings:pass


@pytest.mark.parametrize('function,status',[(complete_skill,'primary_plan_found'),(invalid_runtime_skill,'input_or_planning_error')])
def test_offline_boundary(recording,tmp_path,monkeypatch,function,status):
    import action_skills.settings as settings
    from action_skills.controller import SkillController
    monkeypatch.setattr(recording,'robot',lambda:FakeRobot())
    monkeypatch.setattr(SkillController,'parameters',property(lambda self:FakeRobot().get_parameters()))
    monkeypatch.setattr(settings,'load_settings',lambda *a:Settings())
    config=tmp_path/'config.toml';config.write_text('')
    result=run_plan(recording,0,action='fixture',function=function,request_model=Request,
        settings_model=Settings,request={},output=tmp_path/'out',config_path=config,skill_config=config)
    assert result['status']==status,result
    assert result['execution_submissions']==0
    assert result['production_non_execution_30s_status']=='unknown'
    assert (tmp_path/'out/result.json').is_file()
    with pytest.raises(FileExistsError):
        run_plan(recording,0,action='fixture',function=function,request_model=Request,
            settings_model=Settings,request={},output=tmp_path/'out',config_path=config,skill_config=config)


def test_output_cannot_modify_bundle(recording):
    with pytest.raises(ValueError,match='immutable'):
        run_plan(recording,0,action='fixture',function=complete_skill,request_model=Request,
            settings_model=Settings,request={},output=recording.bundle/'bad',config_path='unused')
    assert not (recording.bundle/'bad').exists()


def test_memory_needs_provenance(recording,tmp_path):
    result=run_plan(recording,0,action='fixture',function=complete_skill,request_model=Request,
        settings_model=Settings,request={},output=tmp_path/'memory-test',config_path='unused',
        prepare_memory=lambda *a:None)
    assert result['status']=='input_or_planning_error'
    assert 'provenance' in result['reason']
