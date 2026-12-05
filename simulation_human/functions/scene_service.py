"""Operate a run-scoped Stage 0 service independently of the desktop chat."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
from uuid import UUID

from roboeden_runtime._io import atomic_json
from roboeden_runtime.capture_release import announce_end, RELEASE_EXIT
from roboeden_runtime.capture_transport import probe_capture_endpoint
from roboeden_runtime.experiment_trace import claim_fresh_host

ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENT = 'host_service.json'
READY = 'bridge_ready.json'
SYSTEMCTL = ('systemctl', '--user')
GRAPHICS_ENV = ('DISPLAY', 'WAYLAND_DISPLAY', 'XAUTHORITY', 'CUDA_VISIBLE_DEVICES',
                'NVIDIA_VISIBLE_DEVICES', 'VK_ICD_FILENAMES', 'VK_DRIVER_FILES',
                'VK_LAYER_PATH', 'SAPIEN_RENDER_SYSTEM')


def service_name(private):
    digest = hashlib.sha256(os.fsencode(private)).hexdigest()[:24]
    return f'roboeden-demo-{digest}.service'


def deployment(private):
    record = json.loads((private / DEPLOYMENT).read_text())
    if record['unit'] != service_name(private):
        raise ValueError('Invalid run service record')
    return record


def remove_stale_socket(public):
    path = public / 'bridge.sock'
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise ValueError('Unexpected file at the owned socket path')
    path.unlink()


def start(private, public, host_args):
    if private.is_relative_to(public) or public.is_relative_to(private):
        raise ValueError('Private and public output directories must be disjoint')
    if len(os.fsencode(public / 'bridge.sock')) >= 108:
        raise ValueError('Public socket path is too long; choose a shorter run name')
    if public.exists() or public.is_symlink():
        raise FileExistsError('Use a fresh public endpoint directory')
    # Fail before claiming either directory if the required service manager is unavailable.
    subprocess.run([*SYSTEMCTL, 'show-environment'], check=True, stdout=subprocess.DEVNULL)
    claim_fresh_host(private)
    public.mkdir(parents=True)
    unit = service_name(private)
    atomic_json(private / DEPLOYMENT, {'unit': unit, 'public': str(public)})
    properties = ('Restart=always', f'SuccessExitStatus={RELEASE_EXIT}', f'RestartPreventExitStatus={RELEASE_EXIT}',
                  'RestartSec=2s', 'StartLimitIntervalSec=60s',
                  'StartLimitBurst=4', 'KillMode=control-group', 'TimeoutStopSec=15s',
                  'StandardOutput=journal', 'StandardError=journal',
                  'UnsetEnvironment=PYTHONPATH LD_LIBRARY_PATH PYTHONHOME')
    subprocess.run(['systemd-run', '--user', '--collect', '--service-type=exec',
                    f'--unit={unit}', f'--working-directory={ROOT}',
                    *(f'--property={p}' for p in properties), '--setenv=PYTHONNOUSERSITE=1',
                    *(f'--setenv={k}={os.environ[k]}' for k in GRAPHICS_ENV if k in os.environ),
                    '--', sys.executable, '-B', str(ROOT / 'simulation_human/functions/serve_scene.py'),
                    str(private), '--public-output', str(public), '--managed', *host_args], check=True)
    print(f'Stage 0 service: {unit}', flush=True)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        result = status(private)
        if result['listening']:
            result['watch_dialogue'] = [sys.executable, '-m', 'roboeden_runtime.dialogue',
                                        str(public/'coordination/dialogue.md'), '--after', '0','--until-release']
            print(json.dumps(result), flush=True)
            return
        if result['service_state'] in ('failed', 'inactive', 'unknown'):
            break
        time.sleep(.25)
    raise SystemExit(f'Host not ready; inspect journalctl --user -u {unit} and query status before taking action.')


def status(private):
    record = deployment(private)
    unit = record['unit']
    public = Path(record['public'])
    service = subprocess.run([*SYSTEMCTL, 'show', unit, '-p', 'ActiveState', '-p', 'SubState',
                              '-p', 'NRestarts', '-p', 'Result'], capture_output=True, text=True)
    state = dict(row.split('=', 1) for row in service.stdout.splitlines() if '=' in row)
    try:
        ready = json.loads((public / READY).read_text())
    except (OSError, ValueError):
        ready = {}
    if not isinstance(ready, dict):
        ready = {}
    instance = ready.get('host_instance')
    listening = False
    if ready.get('state') == 'ready' and isinstance(instance, str):
        try:
            listening = (UUID(instance).hex == instance
                         and probe_capture_endpoint(public / 'bridge.sock', timeout=.25) == instance)
        except (OSError, ValueError, RuntimeError):
            pass
    return dict(unit=unit, service_state=state.get('ActiveState', 'unknown'),
                service_substate=state.get('SubState'), restarts=state.get('NRestarts'),
                service_result=state.get('Result'), host_instance=instance, listening=listening,
                scene_control=str(private / 'instances' / instance / 'scene_control') if listening else None)


def stop(private):
    record = deployment(private)
    public = Path(record['public'])
    # systemd stops the service, including any pending restart. Keep generation for listeners.
    subprocess.run([*SYSTEMCTL, 'stop', record['unit']], check=True)
    remove_stale_socket(public)
    try:
        instance = json.loads((public / READY).read_text()).get('host_instance')
    except FileNotFoundError:
        instance = None
    atomic_json(public / READY, {'state': 'closed','host_instance':instance})
    announce_end(public,instance,'operator_stop')
    print(f"Stopped {record['unit']}; automatic restart cancelled.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('action', choices=['start', 'status', 'stop'])
    parser.add_argument('private', type=Path)
    parser.add_argument('--public', type=Path)
    args, host_args = parser.parse_known_args()
    private = args.private.resolve()
    if args.action == 'start' and args.public is not None and '--managed' not in host_args:
        start(private, args.public.resolve(), host_args)
    elif args.action == 'status' and args.public is None and not host_args:
        print(json.dumps(status(private)))
    elif args.action == 'stop' and args.public is None and not host_args:
        stop(private)
    else:
        parser.error('Supply --public and deployment arguments only for start')


if __name__ == '__main__':
    main()
