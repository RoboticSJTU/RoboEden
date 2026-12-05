"""One process group per job; timeout/cancellation also kills native descendants."""
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from .config import LAB,NATIVE
from .model import save


def main():
    folder=Path(sys.argv[1]).resolve();request=json.loads((folder/'request.json').read_text());state=json.loads((folder/'job.json').read_text())
    if state['status']=='cancelled':return
    state.update(status='running',started_at=time.time(),pid=os.getpid());save(folder/'job.json',state)
    def expired(*_):
        state.update(status='failed',error='Job timeout; killed worker and native descendants',finished_at=time.time());save(folder/'job.json',state);os.killpg(os.getpgrp(),signal.SIGKILL)
    signal.signal(signal.SIGALRM,expired);signal.alarm(request['timeout_seconds'])
    try:
        op=request['operation'];args=request['arguments']
        if op=='generate':
            from .pipeline import generate
            result=generate(args,folder,LAB)
        elif op=='refine':
            from .pipeline import refine
            result=refine(args,folder)
        elif op=='build':
            from .build import build
            result=build(args,folder,LAB,NATIVE)
        elif op=='workspace':
            from .workspace import evaluate
            result=evaluate(args,folder,LAB)
        elif op=='publish':
            from .publish import publish
            result=publish(**args)
        else:raise ValueError('Unknown operation')
        signal.alarm(0);state.update(status='succeeded',result=result,finished_at=time.time());save(folder/'job.json',state)
    except BaseException as e:
        signal.alarm(0);traceback.print_exc();state.update(status='failed',error=f'{type(e).__name__}: {e}',finished_at=time.time());save(folder/'job.json',state)
        # A Python exception may leave a native subprocess alive in this group.
        # All ordinary native calls wait synchronously; timeout uses expired above.
        sys.exit(1)
if __name__=='__main__':main()
