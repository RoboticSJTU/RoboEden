"""Whole-trajectory acquisition, measured intermediate frames and closed boundary."""
import socket
import threading
from types import SimpleNamespace
import numpy as np
import pytest
from robot_interface import Observation,RobotState,RobotInfo,RGBDImage,StepResult
from roboeden_runtime.capture_transport import CaptureSessionHost,CaptureSessionClient
from roboeden_runtime.wire import send_message,receive_message


def observation(step=0):
    return Observation([RGBDImage('wrist',np.full((4,5,3),step,dtype=np.uint8),np.ones((4,5),np.float32),{'secret_mask':'hidden'}),RGBDImage('private',np.zeros((4,5,3),np.uint8),np.ones((4,5),np.float32))],RobotState(('a','b'),np.array([step*.1,0.]),np.zeros(2),np.zeros(2),1.,{'object_pose':'hidden'}),step,step*.05,np.eye(4),'base',{'source_scene':'hidden'})

class Backend:
    def __init__(self):self.commands=[]
    def step(self,command):
        self.commands.append(command.positions.copy())
        return StepResult(observation(len(self.commands)),0.,False,False,False,{'truth':True})

@pytest.fixture
def endpoint(tmp_path):
    backend=Backend();host=CaptureSessionHost(backend,observation(),RobotInfo(('a','b'),np.array([[-1,1],[-1,1]]),.05),['wrist'])
    path=tmp_path/'bridge.sock';listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);listener.bind(str(path));listener.listen();listener.settimeout(.1)
    stop=threading.Event()
    def serve():
        while not stop.is_set():
            try:connection,_=listener.accept()
            except socket.timeout:continue
            with connection:host.handle(connection)
    thread=threading.Thread(target=serve);thread.start()
    yield path,backend,host
    stop.set();thread.join(2);listener.close()

def test_streams_every_measured_frame_and_final_snapshot(endpoint):
    path,backend,host=endpoint;frames=[];client=CaptureSessionClient(path,on_step=frames.append)
    first,info=client.get_observation();assert not first.extras and not first.robot_state.extras
    assert [f.name for f in first.images]==['wrist']
    assert 'secret_mask' not in first.images[0].extras
    receipt=client.execute_trajectory([[.2,0,1],[.4,0,1],[.6,0,1]])
    assert receipt['completed_steps']==3 and receipt['status']=='completed'
    assert [o.step_index for o in frames]==[1,2,3]
    assert receipt['observation'].robot_state.joint_positions[0]==pytest.approx(.3) # measured, not command .6
    assert len(backend.commands)==3

def test_private_operations_are_rejected(endpoint):
    path,backend,_=endpoint
    for operation in ('reset','step','scene','human_help_apple_to_table'):
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as c:
            c.connect(str(path));send_message(c,{'operation':operation});reply=receive_message(c)
        assert reply=={'ok':False,'error':'ValueError'}
    assert not backend.commands

def test_recording_failure_stops_dispatch_without_replay(endpoint):
    path,backend,_=endpoint
    def fail(obs):raise OSError('disk full')
    client=CaptureSessionClient(path,on_step=fail);client.get_observation()
    with pytest.raises(OSError):client.execute_trajectory([[.1,0,1]]*4)
    current,_=CaptureSessionClient(path).get_observation()
    assert len(backend.commands)==1 and current.step_index==1

def test_all_commands_validated_before_motion_and_stale_rejected(endpoint):
    path,backend,_=endpoint;a=CaptureSessionClient(path);b=CaptureSessionClient(path)
    a.get_observation();b.get_observation()
    with pytest.raises(RuntimeError):a.execute_trajectory([[0,0,1],[0,0,2]])
    assert not backend.commands
    a.execute_trajectory([[.1,0,1]])
    with pytest.raises(RuntimeError):b.execute_trajectory([[.2,0,1]])
    assert len(backend.commands)==1


def test_direct_host_dispatches_without_stale_observation_gate(endpoint):
    path,backend,host=endpoint
    host.check_expected_step=False
    a=CaptureSessionClient(path);b=CaptureSessionClient(path)
    a.get_observation();b.get_observation()
    a.execute_trajectory([[.1,0,1]])
    receipt=b.execute_trajectory([[.2,0,1]])
    assert receipt['status']=='completed' and len(backend.commands)==2
