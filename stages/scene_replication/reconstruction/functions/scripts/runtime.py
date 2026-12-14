"""Resolved run config, durable feedback reservations and input bootstrap."""
import argparse
import fcntl
import hashlib
import json
import math
import re
import tomllib
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / 'config/reconstruction.toml'

def read_config(path):
    path=Path(path)
    data=tomllib.loads(path.read_text()) if path.suffix=='.toml' else json.loads(path.read_text())
    if data.get('schema_version')!=1:raise ValueError('Unsupported config schema')
    for k,v in data['retries'].items():
        if type(v) is not int or v<0:raise ValueError(f'Invalid retry budget {k}')
    if data['localization']['source']!='recorded_camera':raise ValueError('Expected recorded camera input')
    if data['generation']['reduction_factor']!=10 or data['generation']['texture_resolution']!=2048:
        raise ValueError('Installed SAM 3D backend requires reduction_factor=10 and texture_resolution=2048')
    collision=data.get('collision',{'backend':'cuacd','profile':'default'})
    if collision!={'backend':'cuacd','profile':'default'}:
        raise ValueError('Reconstruction collision generation requires the CuACD default profile')
    if data.get('fitting',{}).get('scale_mode','anisotropic') not in ('uniform','anisotropic'):
        raise ValueError('Unsupported fitting scale mode')
    fitting = data.get('fitting', {})
    if fitting.get('method') == 'semantic_first':
        for key in ('yaw_candidates', 'model_surface_samples', 'observed_samples', 'max_nfev'):
            if type(fitting.get(key)) is not int or fitting[key] <= 0:
                raise ValueError('Invalid semantic-first fitting budget: ' + key)
        for key in ('distance_tolerance_m', 'relative_distance_tolerance', 'scale_adjustment_fraction',
                    'translation_fraction', 'min_translation_m', 'max_translation_m', 'coverage_quantile'):
            value = fitting.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid semantic-first fitting tolerance: ' + key)
        if not 0 < fitting['scale_adjustment_fraction'] < 1 or not 0 < fitting['coverage_quantile'] < 1:
            raise ValueError('Scale adjustment and coverage quantile must be between zero and one')
        if fitting['min_translation_m'] > fitting['max_translation_m']:
            raise ValueError('Translation range is inverted')
        if type(fitting.get('seed')) is not int:
            raise ValueError('Fitting seed must be an integer')
    confidence=data.get('quality',{}).get('sam_confidence_threshold',.2)
    if not isinstance(confidence,(int,float)) or not 0<=confidence<=1:
        raise ValueError('SAM3 validation confidence must be between zero and one')
    return data

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temp.replace(path)

def reserve(run,stage,object_id,feedback):
    from scene_assets_mcp.rgbd_runs import read_config as frozen_config
    root=Path(run);cfg=frozen_config(root)
    if cfg is None:raise ValueError('Expected an RGB-D run')
    if stage in ('sam3d_generation_attempts','backup_revision_attempts'):
        raise ValueError('Use MCP generation/backup ledger for this stage')
    if stage not in cfg['retries'] or not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',object_id):raise ValueError('Invalid stage/object')
    with (root/'agent_attempts.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=root/'agent_attempts.json';data=json.loads(p.read_text()) if p.exists() else {}
        key=object_id+':'+stage;rows=data.setdefault(key,[])
        if len(rows)>=cfg['retries'][stage]:raise ValueError('Agent retry budget exhausted: '+key)
        if (rows or 'revision' in stage) and not feedback.strip():raise ValueError('Feedback required for retry/revision')
        item=dict(stage=stage,object_id=object_id,attempt=len(rows)+1,feedback=feedback,status='reserved')
        rows.append(item);save(p,data);return item

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='command',required=True)
    init=sp.add_parser('init');init.add_argument('--input',required=True);init.add_argument('--inventory',required=True)
    init.add_argument('--config',default=str(DEFAULT));init.add_argument('--receipt',required=True)
    res=sp.add_parser('reserve');res.add_argument('--run',required=True);res.add_argument('--stage',required=True)
    res.add_argument('--object-id',default='scene');res.add_argument('--feedback',default='')
    a=p.parse_args()
    if a.command=='reserve':result=reserve(a.run,a.stage,a.object_id,a.feedback)
    else:
        cfg=read_config(a.config);source=Path(a.input).resolve()
        cfg['provenance']=dict(config_path=str(Path(a.config).resolve()),config_sha256=sha(a.config))
        # A sibling staging JSON is temporary; the service freezes its own copy.
        stage=Path(a.receipt).with_suffix('.config.tmp.json');save(stage,cfg)
        try:
            from scene_assets_mcp.rgbd_runs import create_run
            result=create_run(str(source),str(stage.resolve()),str(Path(a.inventory).resolve()))
        finally:stage.unlink(missing_ok=True)
        save(a.receipt,result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
