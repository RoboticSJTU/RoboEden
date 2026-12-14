#!/usr/bin/env python3
"""Dedicated Blender MCP, inside the reconstruction sandbox and a private network."""
import argparse
import json
import os
from pathlib import Path
import shutil
import select
import socket
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deployment',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--port',type=int,default=9876)
    p.add_argument('--headless',action='store_true')
    p.add_argument('--isolated',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if os.environ.get('ROBOEDEN_STAGE')!='reconstruction':
        raise RuntimeError('Launch through the reconstruction stage sandbox, not a full-host editor')
    if not a.isolated:
        if not a.headless:
            raise RuntimeError('Stage launcher uses headless Blender MCP; no host display attachment')
        bwrap=shutil.which('bwrap')
        if not bwrap:raise RuntimeError('bubblewrap required; no unrestricted fallback')
        # Inherit only the outer stage filesystem. Editor TCP and /tmp are private;
        # MCP remains reachable solely through stdio, not a host-wide socket.
        cmd=[bwrap,'--die-with-parent','--unshare-net','--unshare-ipc',
             '--bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs','/tmp','--',sys.executable,'-I','-B',
             str(Path(__file__).resolve()),*sys.argv[1:],'--isolated']
        raise SystemExit(subprocess.call(cmd))
    Path('/tmp/.X11-unix').mkdir(mode=0o1777,exist_ok=True)
    Path('/tmp/xdg').mkdir(mode=0o700,exist_ok=True)
    config=json.loads(a.deployment.read_text());a.run.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,BLENDER_USER_SCRIPTS=str(a.deployment.parent/'scripts'),
             XDG_RUNTIME_DIR='/tmp/xdg',DISABLE_TELEMETRY='true',BLENDER_HOST='127.0.0.1',BLENDER_PORT=str(a.port))
    env.pop('DISPLAY',None);env.pop('PYTHONPATH',None);env.pop('LD_LIBRARY_PATH',None)
    argv=[config['blender'],'--factory-startup','--python',str(Path(__file__).with_name('start_blender.py'))]
    with (a.run/'blender.log').open('ab') as log:
        xvfb=Path(config['xvfb'])
        display_read,display_write=os.pipe()
        xenv=dict(env)
        private_lib=xvfb.parent.parent/'lib/x86_64-linux-gnu'
        if private_lib.is_dir():xenv['LD_LIBRARY_PATH']=str(private_lib)
        display=subprocess.Popen([str(xvfb),'-displayfd',str(display_write),'-screen','0','1280x720x24','-nolisten','tcp','-ac'],pass_fds=(display_write,),stdout=log,stderr=log,env=xenv)
        os.close(display_write)
        child=None
        try:
            if not select.select([display_read],[],[],15)[0]:raise TimeoutError('Private Xvfb startup timeout')
            number=os.read(display_read,32).decode().strip()
            if not number.isdigit():raise RuntimeError('Private Xvfb failed; inspect Blender log')
            env['DISPLAY']=':'+number
            child=subprocess.Popen(argv,stdout=log,stderr=log,env=env)
            for _ in range(120):
                if child.poll() is not None:raise RuntimeError('Blender exited; inspect its run log')
                with socket.socket() as test:
                    if test.connect_ex(('127.0.0.1',a.port))==0:break
                time.sleep(.5)
            else:raise TimeoutError('Blender startup timeout')
            raise SystemExit(subprocess.call([config['mcp']],env=env))
        finally:
            os.close(display_read)
            for process in (child,display):
                if process is not None:
                    process.terminate()
                    try:process.wait(10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()

if __name__=='__main__':main()
