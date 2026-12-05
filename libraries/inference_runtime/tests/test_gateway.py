"""Restricted boundary behavior without GPU/model dependencies."""
import json
import socket
import struct

import numpy as np
import pytest

from roboeden_inference_runtime import InferenceGateway, InferenceSession, RemoteError


class Backend:
    def __init__(self):
        self.calls = []

    def call(self, method, *args, **kwargs):
        self.calls.append((method, args, kwargs))
        if method == 'collision_vertices':
            assert not args and not kwargs
            return np.ones((2,8,3),dtype=np.float32)
        assert method == 'generate_with_diagnostics'
        return dict(result=(np.eye(4)[None], np.array([kwargs['seed']], dtype=np.float32)),
                    diagnostics={'backend': 'fake', 'seed': kwargs['seed']},
                    collision_vertices=np.ones((2, 8, 3), dtype=np.float32))


def test_two_sessions_reuse_backend_but_keep_diagnostics_and_tokens_separate(tmp_path):
    backend = Backend()
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    image[1, 2] = 7
    depth = np.ones((3, 4), dtype=np.float32)
    with InferenceGateway(tmp_path/'first', grasping=backend) as first:
        a = InferenceSession(first.path, first.token)
        mask = image[..., 0] > 0
        assert a.collision_vertices().shape == (2, 8, 3)
        assert mask.dtype == bool and mask.sum() == 1 and mask[1, 2]
        with InferenceGateway(tmp_path/'second', grasping=backend) as second:
            b = InferenceSession(second.path, second.token)
            kwargs = dict(depth=depth, T_world_camera=np.eye(4), T_world_root=np.eye(4), joints={'j': .2})
            for client, seed in [(a, 7), (b, 9)]:
                poses, scores = client.generate(image, mask, 'camera', seed=seed, **kwargs)
                np.testing.assert_array_equal(poses, np.eye(4)[None])
                assert scores[0] == seed and client.diagnostics['seed'] == seed
            assert a.diagnostics['seed'] == 7
            vertices = a.collision_vertices()
            vertices[:] = 99
            assert a.collision_vertices().shape == (2, 8, 3)
            assert a.collision_vertices().max() == 1
            wrong = InferenceSession(second.path, first.token)
            with pytest.raises(RemoteError, match='Invalid session token'):
                wrong.collision_vertices()
        assert a.collision_vertices().shape == (2, 8, 3)
    assert not first.path.exists() and not second.path.exists()
    assert [call[0] for call in backend.calls] == ['collision_vertices', 'generate_with_diagnostics', 'generate_with_diagnostics']


@pytest.mark.parametrize('method', ['stop', 'status', 'warmup', 'prepare_image', 'segment_prepared', 'release_image'])
def test_management_and_image_handles_rejected(tmp_path, method):
    backend = Backend()
    with InferenceGateway(tmp_path/'gateway', grasping=backend) as gateway:
        client = InferenceSession(gateway.path, gateway.token)
        with pytest.raises(RemoteError, match='Unsupported inference operation'):
            client._call(method)
    assert backend.calls == []


def test_bad_arguments_and_object_arrays_do_not_reach_backend(tmp_path):
    backend = Backend()
    with InferenceGateway(tmp_path/'gateway', grasping=backend) as gateway:
        client = InferenceSession(gateway.path, gateway.token)
        with pytest.raises(RemoteError, match='Unsupported inference arguments'):
            client._call('generate', None, None, 'camera', config_path='/private/config')
        # Craft bytes independently from the client's encoder to exercise server validation.
        request = {'token': gateway.token, 'method': 'generate', 'args': [
            {'__array__': 'AAAAAAAAAAA=', 'dtype': '|O', 'shape': [1]}, None, 'camera'], 'kwargs': {}}
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(str(gateway.path))
            data = json.dumps(request).encode()
            sock.sendall(struct.pack('!I', len(data)) + data)
            size = struct.unpack('!I', sock.recv(4))[0]
            response = json.loads(sock.recv(size))
        assert response['ok'] is False and 'Invalid numeric array' in response['error']
    assert backend.calls == []




def test_fresh_session_can_read_gripper_geometry_without_generating_grasps(tmp_path):
    backend=Backend()
    with InferenceGateway(tmp_path/'gateway',grasping=backend) as gateway:
        session=InferenceSession(gateway.path,gateway.token)
        vertices=session.collision_vertices()
        vertices[:]=99
        assert session.collision_vertices().shape==(2,8,3)
        assert session.collision_vertices().max()==1
        assert session.diagnostics=={}
        assert [c[0] for c in backend.calls]==['collision_vertices']
        with pytest.raises(RemoteError,match='positional arguments'):
            session._call('collision_vertices',1)
        with pytest.raises(RemoteError,match='Unsupported inference arguments'):
            session._call('collision_vertices',config_path='/private')


def test_grasp_budget_override_is_forwarded_per_request(tmp_path):
    backend = Backend()
    with InferenceGateway(tmp_path/'gateway', grasping=backend) as gateway:
        client = InferenceSession(gateway.path, gateway.token)
        inputs = dict(depth=np.ones((3, 4), np.float32), T_world_camera=np.eye(4),
                      T_world_root=np.eye(4), joints={'j': .2})
        for override in ({'max_candidates': 6144, 'max_anchors': 384, 'roll_samples': 16}, {},
                         {'max_candidates': None, 'max_anchors': None, 'roll_samples': None}):
            client.generate(np.zeros((3, 4, 3), np.uint8), np.ones((3, 4), bool),
                            'camera', **inputs, **override)
    assert [call[2]['max_candidates'] for call in backend.calls] == [6144, None, None]
    assert [call[2]['max_anchors'] for call in backend.calls] == [384, None, None]
    assert [call[2]['roll_samples'] for call in backend.calls] == [16, None, None]


def test_full_resolution_candidate_masks_lossless_and_bounded():
    """1080p candidate arrays exceed the raw message limit, without dropping candidates."""
    import base64
    import zlib
    from roboeden_inference_runtime.gateway import _encode, _decode, MAX_MESSAGE
    masks = np.zeros((40,1080,1920), dtype=bool)
    masks[:, 81:109, 211:239] = True
    masks[17, 900, 1700] = True
    wire = _encode(masks)
    assert masks.nbytes > MAX_MESSAGE and len(json.dumps(wire)) < MAX_MESSAGE
    restored = _decode(wire)
    np.testing.assert_array_equal(restored, masks)
    with pytest.raises(ValueError, match='Packed mask size'):
        _decode({**wire, 'shape': [1]})
    with pytest.raises(ValueError, match='Invalid numeric array'):
        _decode({**wire, 'dtype': '<f4'})
    with pytest.raises(ValueError, match='Invalid numeric array'):
        _decode({**wire, 'shape': [2**31]})
    with pytest.raises(ValueError, match='Packed mask size'):
        _decode({**wire, '__array__': base64.b64encode(zlib.compress(b'') + b'junk').decode()})


def test_proposal_strategy_forwarded_without_changing_default(tmp_path):
    backend = Backend()
    with InferenceGateway(tmp_path/'gateway', grasping=backend) as gateway:
        client = InferenceSession(gateway.path, gateway.token)
        inputs = dict(depth=np.ones((3, 4), np.float32), T_world_camera=np.eye(4),
                      T_world_root=np.eye(4), joints={'j': .2})
        for overrides in ({}, {'proposal_strategy': 'all'}, {}):
            client.generate(np.zeros((3, 4, 3), np.uint8), np.ones((3, 4), bool),
                            'camera', **inputs, **overrides)
    assert [call[2].get('proposal_strategy', 'lazy') for call in backend.calls] == ['lazy', 'all', 'lazy']
