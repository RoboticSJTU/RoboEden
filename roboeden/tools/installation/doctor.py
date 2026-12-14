#!/usr/bin/env python3
"""Read-only installation checks, separated from GPU/robot behavior acceptance."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
ROOT=Path(__file__).resolve().parents[3]

CHECKS={
 'main':['warp','roboeden_grasping','roboeden_pointcloud','roboeden_action_tools','numpy','scipy','torch','sapien','cv2','mcp','coacd','cuacd','manifold3d','pycocotools','xmltodict','msgpack','msgpack_numpy','zmq','robot_interface','roboeden_runtime','roboeden_robot','roboeden_capture','roboeden_capture_mcp','scene_assets_mcp','roboeden_scene_assets_mcp','action_skills','robot_spheres_mcp','asset_conversion_mcp'],
 'sam3d':['torch','pytorch3d','kaolin','spconv','xformers','gsplat','moge','utils3d','scene_assets_mcp','open3d','xatlas','pymeshfix'],
 'blender':['bpy','blender_mcp'],
}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--env-root',type=Path,default=Path(os.environ.get('ROBOEDEN_ENV_ROOT', Path.home()/'.local/share/roboeden/envs')).expanduser());p.add_argument('--main-python',type=Path);p.add_argument('--sam3d-python',type=Path);p.add_argument('--blender-python',type=Path);p.add_argument('--blender-deployment',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    rows=[]
    for name,imports in CHECKS.items():
        python=getattr(a,name+'_python') or a.env_root/('roboeden-'+name)/'bin/python'
        if not python.is_file():rows.append(dict(component=name,ok=False,missing=str(python)));continue
        code='import importlib.util,json,sys; names='+repr(imports)+'; print(json.dumps(dict(python=sys.executable,available={n:importlib.util.find_spec(n) is not None for n in names})))'
        env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('LD_LIBRARY_PATH',None)
        result=subprocess.run([str(python),'-I','-c',code],capture_output=True,text=True,env=env)
        try:data=json.loads(result.stdout.strip().splitlines()[-1]);ok=all(data['available'].values())
        except (ValueError,IndexError):data=dict(error=result.stderr[-2000:]);ok=False
        rows.append(dict(component=name,ok=ok,**data))
        check=subprocess.run([str(python),'-I','-m','pip','check'],capture_output=True,text=True,env=env)
        rows.append(dict(component=name+'_metadata',ok=check.returncode==0,detail=check.stdout+check.stderr))
    for exe in ('ffmpeg','git','cmake','g++','bwrap'):
        rows.append(dict(component=exe,ok=shutil.which(exe) is not None,path=shutil.which(exe)))
    try:
        from roboeden_runtime.codex_runtime import HELPERS, checked_command, executable, stage_binaries
        cli = executable()
        paths = stage_binaries(cli)
        version = checked_command([str(cli), '--version'], label='Codex CLI').strip()
        for path in paths:
            if path.name in HELPERS:
                checked_command([str(path), '--help'], label=path.name)
        rows.append(dict(component='codex',ok=True,version=version,paths=list(map(str,paths))))
    except (ImportError,OSError,ValueError) as error:
        rows.append(dict(component='codex',ok=False,error=str(error)))
    for rel in ('runtime/resources/models/sam3/sam3.pt','runtime/resources/models/graspgenx/release/gen/epoch_736.pth','runtime/resources/models/graspgenx/release/dis/epoch_1056.pth','runtime/resources/models/sam3d/hf/pipeline.yaml','runtime/resources/models/moge/model.pt','runtime/third_party/dinov2/hubconf.py','runtime/third_party/dinov2/dinov2/models/vision_transformer.py','runtime/third_party/meshoptimizer/build/libmeshoptimizer.so','runtime/third_party/robot_spheres/output/mesh_self_oracle'):
        path=ROOT/rel;rows.append(dict(component=rel,ok=path.is_file() and path.stat().st_size>0))
    deployment=a.blender_deployment or a.env_root.parent/'blender/deployment.json'
    try:
        data=json.loads(deployment.read_text())
        for key in ('blender','mcp','xvfb'):
            exe=Path(data[key]);rows.append(dict(component='blender_'+key,ok=exe.is_file() and os.access(exe,os.X_OK),path=str(exe)))
        addon=deployment.parent/'scripts/addons/blender_mcp.py'
        rows.append(dict(component='blender_addon',ok=hashlib.sha256(addon.read_bytes()).hexdigest()==data['addon_sha256'],path=str(addon)))
        xvfb=Path(data['xvfb']);env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
        private_lib=xvfb.parent.parent/'lib/x86_64-linux-gnu'
        if private_lib.is_dir():env['LD_LIBRARY_PATH']=str(private_lib)
        linked=subprocess.run(['ldd',str(xvfb)],env=env,capture_output=True,text=True)
        rows.append(dict(component='xvfb_libraries',ok=linked.returncode==0 and 'not found' not in linked.stdout,detail=linked.stdout+linked.stderr))
    except (OSError,ValueError,KeyError) as error:
        rows.append(dict(component='blender_deployment',ok=False,error=str(error)))
    report=dict(ok=all(x['ok'] for x in rows),checks=rows,scope='Import discovery, dependency metadata, executables and resource presence only',not_verified=['CUDA inference','native robot FK/planning','SAPIEN RGB-D','Blender GUI/addon roundtrip','real robot backend'])
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));raise SystemExit(int(not report['ok']))
if __name__=='__main__':main()
