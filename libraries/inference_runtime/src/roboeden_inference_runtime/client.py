"""User-private Unix socket client. Closing clients never stops shared models."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client


class RemoteError(RuntimeError): pass


class RuntimeClient:
    def __init__(self, directory, *, timeout_s=300):
        self.directory = Path(directory)
        if timeout_s <= 0: raise ValueError('timeout_s must be positive')
        self.timeout_s = timeout_s
        self.closed = False

    def call(self, method, *args, **kwargs):
        if self.closed: raise RuntimeError('Client is closed')
        start = time.perf_counter()
        with Client(str(self.directory/'worker.sock'), family='AF_UNIX', authkey=(self.directory/'key').read_bytes()) as connection:
            connection.send((method, args, kwargs))
            if not connection.poll(self.timeout_s):
                raise TimeoutError('Worker still may be executing; a timed out request is not automatically retried')
            response = connection.recv()
        self.last_call_s = time.perf_counter()-start
        if not response['ok']: raise RemoteError(response['error'])
        return response['value']

    def status(self): return self.call('status')
    def warmup(self): return self.call('warmup')
    def close_client(self): self.closed = True
    def stop(self): return self.call('stop')


def connect_or_start(model, *, options=None, directory=None, timeout_s=300):
    """Reuse one local worker for a model/options identity in this Python environment.

    model: grasping. options: package constructor
    arguments. Resource paths become absolute before dispatch; camera_config
    retains GraspGenerator's robot-directory-relative semantics.
    directory is an optional dedicated private worker directory, not a socket.
    """
    if model != 'grasping': raise ValueError('Unsupported model')
    return connect_worker(model, worker_module='roboeden_inference_runtime.worker',
                          options=options, directory=directory, timeout_s=timeout_s)


def connect_worker(model, *, worker_module, options=None, directory=None, timeout_s=300):
    """Start a trusted host-selected worker module in a private lifecycle namespace.

    This management API is not exposed through the skill inference gateway.
    """

    options = dict(options or {})
    path_keys = {'checkpoint_path','config_path','robot_configs','native_dir','network_source','network_checkpoints'}
    for key in path_keys & options.keys():
        if options[key] is not None: options[key] = str(Path(options[key]).expanduser().resolve())
    spec = dict(model=model, options=options, executable=sys.executable, worker_module=worker_module)
    encoded = json.dumps(spec, sort_keys=True).encode()
    identity = hashlib.sha256(encoded).hexdigest()[:20]
    if directory is None:
        directory = Path.home()/'.cache/roboeden/inference'/identity
        if len(str(directory/'worker.sock').encode()) >= 104:
            # A stage-private HOME can be deeply nested. Its namespace-private
            # temporary directory supports short sockets without widening mounts.
            root = Path(tempfile.gettempdir())/f'roboeden-inference-{os.getuid()}'
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            if root.is_symlink() or root.stat().st_uid != os.getuid():
                raise PermissionError('Private worker root must belong to caller and not be a symlink')
            root.chmod(0o700)
            directory = root/identity
    directory = Path(directory)
    if len(str(directory/'worker.sock').encode()) >= 104:
        raise ValueError('Unix socket path too long; supply a shorter directory')
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid(): raise PermissionError('Worker directory must belong to caller and not be a symlink')
    directory.chmod(0o700)
    if len(str(directory/'worker.sock').encode()) >= 104: raise ValueError('Unix socket path too long; supply a shorter directory')
    client = RuntimeClient(directory, timeout_s=timeout_s)
    with (directory/'start.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        spec_path = directory/'spec.json'
        if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
            raise ValueError('Worker directory belongs to another model configuration')
        if (directory/'key').exists():
            try:
                client.status()
                return client
            except (ConnectionRefusedError, FileNotFoundError, EOFError): pass
        (directory/'worker.sock').unlink(missing_ok=True)
        spec_path.write_text(json.dumps(spec));spec_path.chmod(0o600)
        key = directory/'key'
        if not key.exists(): key.write_bytes(secrets.token_bytes(32));key.chmod(0o600)
        with (directory/'worker.log').open('ab') as log:
            process = subprocess.Popen([sys.executable, '-m', worker_module, str(directory)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        deadline = time.monotonic()+min(timeout_s,30)
        while time.monotonic() < deadline:
            if process.poll() is not None: raise RuntimeError(f'Worker startup failed; see {directory / "worker.log"}')
            if (directory/'worker.sock').exists():
                try: client.status();return client
                except (ConnectionRefusedError, FileNotFoundError): pass
            time.sleep(.05)
        raise TimeoutError(f'Worker startup timeout; inspect {directory / "worker.log"}')
