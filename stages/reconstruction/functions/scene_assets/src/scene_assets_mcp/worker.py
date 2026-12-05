"""Supervisor enforces a wall-clock deadline and serializes local heavy jobs."""
import fcntl,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
from .jobs import home,save

def supervise(path):
    request=json.loads((path/'request.json').read_text());state=json.loads((path/'job.json').read_text())
    deadline=time.monotonic()+request['timeout_seconds']
    def finish(status,**extra):
        state.update(status=status,finished=time.time(),**extra);save(path/'job.json',state)
    with (home()/'worker.lock').open('a') as lease:
        while True:
            try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if time.monotonic()>=deadline:finish('failed',error='Timed out waiting for local worker');return
                time.sleep(.25)
        state.update(status='running',started=time.time());save(path/'job.json',state)
        child=subprocess.Popen([sys.executable,'-I','-m','scene_assets_mcp.worker','--execute',str(path)])
        try:code=child.wait(timeout=max(.1,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            finish('failed',error='Wall-clock timeout; partial output is not accepted')
            os.killpg(os.getpgrp(),signal.SIGKILL);return
        if code==0 and (path/'result.json').is_file():finish('succeeded')
        else:
            error=json.loads((path/'error.json').read_text()) if (path/'error.json').exists() else {'error':f'Worker exited {code}'}
            finish('failed',**error)

def execute(path):
    from .operations import execute_operation
    request=json.loads((path/'request.json').read_text())
    try:save(path/'result.json',execute_operation(request['operation'],request['arguments'],path/'output'))
    except Exception as error:
        # API adapters redact response text; never capture environment or credentials.
        save(path/'error.json',{'error_type':type(error).__name__,'error':str(error)});traceback.print_exc();raise SystemExit(1)

if __name__=='__main__':
    if sys.argv[1]=='--execute':execute(Path(sys.argv[2]))
    else:supervise(Path(sys.argv[1]))
