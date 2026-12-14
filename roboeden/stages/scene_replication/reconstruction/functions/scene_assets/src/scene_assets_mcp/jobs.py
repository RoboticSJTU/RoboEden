"""Durable local jobs. Linux process identities protect cancellation from PID reuse."""
import json,os,re,signal,subprocess,sys,threading,time,uuid
from pathlib import Path

def home():
    return Path(os.environ.get('SCENE_ASSETS_HOME',str(Path.home()/'.local/share/scene-assets-mcp'))).expanduser().resolve()

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def file(path):
    p=Path(path).expanduser()
    if not p.is_absolute() or not p.is_file():raise ValueError('Expected existing absolute file')
    return str(p.resolve())

def directory(path):
    p=Path(path).expanduser()
    if not p.is_absolute() or not p.is_dir():raise ValueError('Expected existing absolute directory')
    return str(p.resolve())

def folder(kind,identity):
    if not re.fullmatch('[a-f0-9]{32}',identity):raise ValueError('Invalid ID')
    p=home()/kind/identity
    if not p.is_dir():raise ValueError('Unknown ID')
    return p

def process_identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()
        if fields[0]=='Z':return None
        return fields[19]
    except FileNotFoundError:return None

def alive(folder):
    try:
        p=json.loads((folder/'process.json').read_text())
        return p['ticks'] is not None and process_identity(p['pid'])==p['ticks']
    except FileNotFoundError:return False

def start(operation,arguments,timeout_seconds=3600):
    if not 10<=timeout_seconds<=14400:raise ValueError('timeout_seconds must be 10..14400')
    identity=uuid.uuid4().hex;p=home()/'jobs'/identity;p.mkdir(parents=True)
    save(p/'request.json',dict(operation=operation,arguments=arguments,timeout_seconds=timeout_seconds))
    save(p/'job.json',dict(job_id=identity,operation=operation,status='queued',created=time.time()))
    env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None);env.pop('LD_LIBRARY_PATH',None)
    env.update(PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (p/'worker.log').open('wb') as log:
        child=subprocess.Popen([sys.executable,'-I','-m','scene_assets_mcp.worker',str(p)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    save(p/'process.json',dict(pid=child.pid,ticks=process_identity(child.pid)))
    threading.Thread(target=child.wait,daemon=True).start()
    return dict(job_id=identity,status='queued',directory=str(p),log_path=str(p/'worker.log'),next='Poll get_job; succeeded means operation completed, not quality accepted.')

def get(identity):
    p=folder('jobs',identity);state=json.loads((p/'job.json').read_text())
    if state['status'] in ('queued','running') and not alive(p):
        state.update(status='interrupted',error='Worker exited without a final result; outputs are not accepted.');save(p/'job.json',state)
    if (p/'result.json').exists():state['result']=json.loads((p/'result.json').read_text())
    state.update(directory=str(p),log_path=str(p/'worker.log'))
    return state

def cancel(identity):
    p=folder('jobs',identity);state=get(identity)
    if state['status'] not in ('queued','running'):return state
    if alive(p):
        proc=json.loads((p/'process.json').read_text());state.update(status='cancelled',finished=time.time())
        save(p/'job.json',{k:v for k,v in state.items() if k not in ('result','directory','log_path')})
        try:os.killpg(proc['pid'],signal.SIGKILL)
        except ProcessLookupError:pass
    return get(identity)
