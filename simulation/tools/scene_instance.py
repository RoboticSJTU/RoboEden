"""Generation isolation and public deployment for supervised Stage 0 hosts."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from uuid import uuid4

from roboeden_runtime._io import atomic_json
from scene_service import READY, deployment, remove_stale_socket


@contextmanager
def managed_instance(private, public):
    private, public = Path(private).resolve(), Path(public).resolve()
    if Path(deployment(private)['public']) != public or not (private / '.host-claimed').is_file():
        raise ValueError('Public endpoint does not belong to the claimed host service')
    with (private / '.host-instance.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        instance = uuid4().hex
        directory = private / 'instances' / instance
        # A restart retains prior control files as evidence, but never reads them.
        restarted = directory.parent.exists()
        directory.mkdir(parents=True)
        marker = public / READY
        atomic_json(marker, dict(state='starting', host_instance=instance, restarted=restarted))
        remove_stale_socket(public)
        print(f'Stage 0 host instance {instance}; restarted={restarted}', flush=True)

        def terminate(signum, _frame):
            print(f'Stage 0 host instance {instance} received signal {signum}', flush=True)
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            yield directory, instance, restarted
        finally:
            signal.signal(signal.SIGTERM, previous)
            atomic_json(marker, dict(state='closed', host_instance=instance, restarted=restarted))


def managed_robot(prepare_robot, robot_config, camera_config, camera_name, public, initial_joints):
    """Publish the robot/calibration once; a worker restart reuses the deployment."""
    robot_id = json.loads(Path(robot_config).read_text())['robot_id']
    if not isinstance(robot_id, str) or Path(robot_id).name != robot_id or robot_id in ('', '.', '..'):
        raise ValueError('robot_id must be a single directory name')
    published = public / 'robots'
    if not published.exists():
        with TemporaryDirectory(prefix='.robot-deployment-', dir=public) as directory:
            staged = Path(directory)
            prepare_robot(robot_config, camera_config, camera_name, staged, initial_joints)
            os.replace(staged / 'robots', published)
    robot_copy = published / robot_id
    atomic_json(public / 'robot_cameras.json', json.loads((robot_copy / 'capture_cameras.json').read_text()))
    return robot_id, robot_copy
