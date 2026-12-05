import os
from pathlib import Path
import subprocess
import sys
import json
import tempfile
import numpy as np
import pytest
from roboeden_inference_runtime import connect_or_start, RemoteError, InferenceGateway, InferenceSession
ROOT=Path(__file__).resolve().parents[3]


def test_invalid_model_does_not_launch(tmp_path):
    with pytest.raises(ValueError):connect_or_start('arbitrary',directory=tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()


@pytest.mark.skipif(os.environ.get('ROBOEDEN_TEST_GRASPGENX')!='1',reason='real CUDA integration')
def test_camera_variant_diagnostics_cross_shared_gateway(tmp_path):
    profile='variants/reconstructed_scene_gemini335/cameras.json'
    client=connect_or_start('grasping',directory=tmp_path/'worker',options={
        'robot_id':'libero_panda','robot_configs':str(ROOT/'resources/robots'),
        'config_path':str(ROOT/'libraries/config.toml'),'camera_config':profile})
    try:
        with np.load(ROOT/'libraries/grasping/tests/fixtures/candy_box_gso_seed2.npz') as d:
            with InferenceGateway(tmp_path/'gateway',grasping=client) as gateway:
                session=InferenceSession(gateway.path,gateway.token)
                poses,_=session.generate(d['rgb'],np.zeros_like(d['mask']),'robot0_eye_in_hand',
                    depth=d['depth'],T_world_camera=d['T_world_camera'],
                    T_world_root=d['T_world_camera']@d['T_camera_gripper'],joints=d['observed_joints'])
                assert len(poses)==0
                assert session.diagnostics['camera_name']=='robot0_eye_in_hand'
                calibration=json.loads((ROOT/'resources/robots/libero_panda'/profile).read_text())
                entry=next(c for c in calibration['cameras'] if c['name']=='robot0_eye_in_hand')['intrinsics']
                expected=np.array(entry['K']);expected[0]*=d['depth'].shape[1]/1920;expected[1]*=d['depth'].shape[0]/1080
                np.testing.assert_allclose(session.diagnostics['camera_K'],expected)
    finally:
        # This test owns its dedicated worker directory; no shared model is stopped.
        client.stop();client.close_client()




@pytest.mark.skipif(os.environ.get('ROBOEDEN_TEST_GRASPGENX')!='1',reason='real CUDA integration')
def test_real_persistent_grasping():
    options={'robot_id':'libero_panda','robot_configs':str(ROOT/'resources/robots'),
             'config_path':str(ROOT/'libraries/config.toml')}
    client=connect_or_start('grasping',options=options)
    client.warmup();initial=client.status()
    with np.load(ROOT/'libraries/grasping/tests/fixtures/candy_box_gso_seed2.npz') as d:
        kwargs=dict(camera_name='robot0_eye_in_hand',depth=d['depth'],T_world_camera=d['T_world_camera'],
                    T_world_root=d['T_world_camera']@d['T_camera_gripper'],joints=d['observed_joints'],seed=2)
        a=client.call('generate',d['rgb'],d['mask'],**kwargs)
        client.close_client()
        other=connect_or_start('grasping',options=options)
        with tempfile.TemporaryDirectory(prefix='inference-test-') as ipc:
            with InferenceGateway(Path(ipc)/'socket', grasping=other) as gateway:
                session = InferenceSession(gateway.path, gateway.token)
                b = session.generate(d['rgb'], d['mask'], **kwargs)
                assert session.diagnostics['returned'] == len(b[0])
                assert session.diagnostics['network_initialized']
                assert session.collision_vertices().shape[0::2] == (2, 3)
    assert len(a[0])>0 and initial['network_initialized']
    np.testing.assert_allclose(a[0],b[0],atol=2e-6)
    np.testing.assert_allclose(a[1],b[1],atol=2e-6)
    assert other.status()['pid']==initial['pid'] and other.status()['loads']==1
    other.close_client()
