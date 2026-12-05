#!/usr/bin/env python3
"""Start one durable Stage 1 owner, or make one reconnectable client request."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from launch_stage import ROOT, stage_command


def main():
    # The long-lived recorder does not call a model. Never pass a model lease to systemd.
    for name in ("ROBOEDEN_PROVIDER_MODE", "ROBOEDEN_PROVIDER_URL", "ROBOEDEN_PROVIDER_KEY_NAME", "EDEN_STAGE_LEASE"):
        os.environ.pop(name, None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start','call','release'])
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--public', type=Path)
    parser.add_argument('tool', nargs='?')
    parser.add_argument('arguments', nargs='?', default='{}')
    args = parser.parse_intermixed_args()
    run = args.run.absolute()
    public = args.public or ROOT/'runs/capture_public'/run.relative_to(ROOT/'runs/capture')
    module = [sys.executable, '-m', 'roboeden_capture_mcp.owner']
    if args.action == 'start':
        if (run/'.capture-owner-used').exists():
            parser.error('This run already had an owner. Reconnect with call capture_status; do not restart it.')
        argv = stage_command('capture', run, module+['serve'], public=public)
        unit = 'roboeden-capture-'+hashlib.sha256(os.fsencode(run)).hexdigest()[:24]
        if not (public/'bridge.sock').is_socket():
            parser.error('Public capture host is not ready')
        # A transient service, NOT a scope: the manager owns the sandbox, not
        # this launcher. No automatic restart after ambiguous motion.
        subprocess.run(['systemd-run','--user','--collect','--service-type=exec',
                        '--property=Restart=no','--unit='+unit,'--',*argv], check=True)
        for _ in range(150):
            if (run/'.capture-owner.sock').is_socket():
                print(f'Capture owner ready: {unit}')
                return
            if subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode:
                break
            time.sleep(.2)
        raise SystemExit(f'Owner not ready; inspect journalctl --user -u {unit}. Do not start a replacement recorder.')
    tool = 'release' if args.action == 'release' else args.tool
    if not tool:
        parser.error('call requires a tool name')
    if not run.is_dir():
        parser.error('No such capture run')
    argv = stage_command('capture', run, module+['call',tool,args.arguments], public=public)
    raise SystemExit(subprocess.call(argv))


if __name__ == '__main__':
    main()
