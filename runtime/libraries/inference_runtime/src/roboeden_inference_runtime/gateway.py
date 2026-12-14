"""Per-session, data-only inference access for isolated local consumers."""
import base64
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import socket
import socketserver
import struct
import threading
import zlib

import numpy as np

from .client import RemoteError

MAX_MESSAGE = 64 * 1024 * 1024
MAX_MASK_ELEMENTS = 512 * 1024 * 1024


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in 'buif':
            raise ValueError('Only numeric arrays are supported')
        if value.dtype.kind == 'b':
            if value.size > MAX_MASK_ELEMENTS:
                raise ValueError('Boolean mask exceeds decoded size limit')
            packed = np.packbits(value, bitorder='little').tobytes()
            return {'__array__': base64.b64encode(zlib.compress(packed, 1)).decode(),
                    'dtype': value.dtype.str, 'shape': list(value.shape), 'codec': 'packbits-zlib'}
        return {'__array__': base64.b64encode(value.tobytes()).decode(),
                'dtype': value.dtype.str, 'shape': list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported wire value: {type(value).__name__}')


def _decode(value):
    if '__array__' not in value:
        return value
    packed = value.get('codec') == 'packbits-zlib'
    expected = {'__array__', 'dtype', 'shape'} | ({'codec'} if packed else set())
    if set(value) != expected:
        raise ValueError('Invalid array fields')
    dtype, shape = np.dtype(value['dtype']), value['shape']
    if (dtype.kind not in 'buif' or not isinstance(shape, list) or len(shape) > 8
            or any(type(n) is not int or n < 0 for n in shape)
            or (packed and dtype.kind != 'b')
            or math.prod(shape) * dtype.itemsize > (MAX_MASK_ELEMENTS if packed else MAX_MESSAGE)):
        raise ValueError('Invalid numeric array')
    data = base64.b64decode(value['__array__'], validate=True)
    if packed:
        count = math.prod(shape)
        length = (count + 7) // 8
        decoder = zlib.decompressobj()
        data = decoder.decompress(data, length + 1)
        if len(data) != length or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('Packed mask size mismatch')
        return np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=count,
                             bitorder='little').astype(bool).reshape(shape)
    if len(data) != math.prod(shape) * dtype.itemsize:
        raise ValueError('Array size mismatch')
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def _read(sock, count):
    parts = bytearray()
    while len(parts) < count:
        chunk = sock.recv(count-len(parts))
        if not chunk:
            raise EOFError('Incomplete inference message')
        parts.extend(chunk)
    return parts


def _receive(sock):
    size = struct.unpack('!I', _read(sock, 4))[0]
    if size > MAX_MESSAGE:
        raise ValueError('Inference message exceeds 64 MiB')
    return json.loads(_read(sock, size), object_hook=_decode)


def _send(sock, value):
    data = json.dumps(value, default=_encode, allow_nan=False, separators=(',', ':')).encode()
    if len(data) > MAX_MESSAGE:
        raise ValueError('Inference message exceeds 64 MiB')
    sock.sendall(struct.pack('!I', len(data)) + data)


class InferenceGateway:
    """A context-managed private socket, forwarding grasp generation and static gripper geometry.

    grasping is a trusted RuntimeClient owned by the manager.
    Closing this gateway never stops their workers or closes those clients.
    No model configuration, image handles or lifecycle operations cross it.
    """
    def __init__(self, path, *, grasping):
        self.path = Path(path)
        self.token = secrets.token_urlsafe(32)
        self.backends = {'generate': grasping, 'collision_vertices': grasping}
        self._server = self._thread = None

    def _dispatch(self, request):
        if not isinstance(request, dict) or set(request) != {'token', 'method', 'args', 'kwargs'}:
            raise ValueError('Invalid inference request')
        if not isinstance(request['token'], str) or not hmac.compare_digest(request['token'], self.token):
            raise PermissionError('Invalid session token')
        method, args, kwargs = request['method'], request['args'], request['kwargs']
        allowed = {'generate': {'depth', 'T_world_camera', 'T_world_root', 'joints', 'seed',
                                'max_candidates', 'max_anchors', 'roll_samples', 'proposal_strategy'},
                   'collision_vertices': set()}
        if not isinstance(method, str) or method not in allowed:
            raise ValueError('Unsupported inference operation')
        arity = {'generate': 3, 'collision_vertices': 0}
        if not isinstance(args, list) or len(args) != arity[method]:
            raise ValueError('Invalid inference positional arguments')
        if not isinstance(kwargs, dict) or not set(kwargs) <= allowed[method]:
            raise ValueError('Unsupported inference arguments')
        # Backend public APIs validate image alignment, poses and calibration.
        if self.backends[method] is None:
            raise ValueError("Requested inference backend is disabled")
        target = 'generate_with_diagnostics' if method == 'generate' else method
        value = self.backends[method].call(target, *args, **kwargs)
        # Only public numeric result fields cross the untrusted boundary.
        return value

    def __enter__(self):
        gateway = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.settimeout(10)
                try:
                    value = gateway._dispatch(_receive(self.request))
                    response = {'ok': True, 'value': value}
                except Exception as error:
                    response = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
                try:
                    _send(self.request, response)
                except (TypeError, ValueError) as error:
                    _send(self.request, {'ok': False, 'error': f'Invalid backend response: {error}'})
                except OSError:
                    pass

        self._server = socketserver.UnixStreamServer(str(self.path), Handler)
        os.chmod(self.path, 0o600)
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        kwargs={'poll_interval': .05}, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        self.path.unlink(missing_ok=True)


class InferenceSession:
    """Data-only client; generate returns (camera poses, scores), plus diagnostics.

    Request units/axes are those of GraspGenerator.generate.
    Errors raise RemoteError; timeouts propagate without automatic retry.
    Each controller owns a session so diagnostics belong to its last generate.
    """
    def __init__(self, path, token, *, timeout_s=300):
        if timeout_s <= 0:
            raise ValueError('timeout_s must be positive')
        self.path, self.token, self.timeout_s = str(path), token, timeout_s
        self.diagnostics = {}
        self._collision_vertices = None

    def _call(self, method, *args, **kwargs):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(self.path)
            _send(sock, dict(token=self.token, method=method, args=args, kwargs=kwargs))
            response = _receive(sock)
        if not response['ok']:
            raise RemoteError(response['error'])
        return response['value']

    def generate(self, image, mask, camera_name, *, depth, T_world_camera,
                 T_world_root, joints, seed=0, proposal_strategy="lazy", max_candidates=None, max_anchors=None, roll_samples=None):
        self.diagnostics = {}
        strategy_options = {} if proposal_strategy == 'lazy' else {'proposal_strategy': proposal_strategy}
        result = self._call('generate', image, mask, camera_name, depth=depth,
                            T_world_camera=T_world_camera, T_world_root=T_world_root,
                            joints=joints, seed=seed, max_candidates=max_candidates,
                            max_anchors=max_anchors, roll_samples=roll_samples, **strategy_options)
        self.diagnostics = result['diagnostics']
        self._collision_vertices = result['collision_vertices']
        return tuple(result['result'])

    def collision_vertices(self):
        if self._collision_vertices is None:
            self._collision_vertices = self._call('collision_vertices')
        return self._collision_vertices.copy()
