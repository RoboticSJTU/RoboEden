#!/usr/bin/env python3
"""Explicit, resumable installation plan. No downloads or mutation for `plan`.

System drivers/Conda and licensed model access are prerequisites documented in
roboeden_install. Each failed command stops installation. Never claims success
without the corresponding doctor/runtime tests.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tomllib
import uuid

ROOT=Path(__file__).resolve().parents[3]
CONFIG=tomllib.loads((ROOT/'roboeden/services/config/install.toml').read_text())
PROFILES=('main','sam3d','blender','native')

def installation_plan(profiles,env_root,conda='conda'):
    env_root=Path(env_root).expanduser().absolute()
    commands=[]
    def add(label,argv,env=None):commands.append(dict(label=label,argv=list(map(str,argv)),env=env or {}))
    def environment(name,version):
        prefix=env_root/('roboeden-'+name)
        if not (prefix/'bin/python').exists():add('create '+name,[conda,'create','--prefix',prefix,'python='+version,'pip','-y'])
        return prefix, prefix/'bin/python'
    def pip(py,*args):return [py,'-m','pip',*args]
    main=env_root/'roboeden-main';mainpy=main/'bin/python'
    if 'main' in profiles or 'planning' in profiles:
        main,py=environment('main',CONFIG['main']['python'])
        add('fixed source checkouts',[py,ROOT/'roboeden/tools/installation/bootstrap_sources.py','--only','sam3','graspgenx','vamp','dinov2'])
        add('main build tools',pip(py,'install','setuptools==77.0.3','wheel','setuptools-scm','build','ninja'))
        c=CONFIG['main']
        add('main CUDA torch',pip(py,'install','torch=='+c['torch'],'torchvision=='+c['torchvision'],'--index-url',c['torch_index']))
        command=pip(py,'install','--no-build-isolation','-c',ROOT/'roboeden/services/config/runtime-constraints.txt')
        selected=c["packages"] if "main" in profiles else [x for x in c["packages"] if x.startswith("runtime/libraries/") or "roboeden/stages/scene_replication/reconstruction/libraries/segmentation" in x]
        for p in ['runtime/third_party/sam3','runtime/third_party/GraspGenX',*selected, "."]:command+=['-e',ROOT/p]
        command+=c['extras'];add('all runtime and stage distributions',command)
        add('main dependency consistency',pip(py,'check'))
    if 'sam3d' in profiles:
        prefix,py=environment('sam3d',CONFIG['sam3d']['python']);c=CONFIG['sam3d']
        add('SAM3D sources',[py,ROOT/'roboeden/tools/installation/bootstrap_sources.py','--only','sam3d','dinov2','meshoptimizer'])
        add('SAM3D CUDA compiler',[conda,'install','--prefix',prefix,'-c','nvidia','cuda-toolkit=12.6','-y'])
        add('SAM3D torch',pip(py,'install','torch=='+c['torch'],'torchvision=='+c['torchvision'],'torchaudio=='+c['torchaudio'],'--index-url',c['torch_index']))
        add('SAM3D backend and native mesh processing',['bash',ROOT/'roboeden/stages/scene_replication/reconstruction/functions/scene_assets/scripts/install_sam3d_runtime.sh'],dict(CONDA_PREFIX=str(prefix),PATH=str(prefix/'bin')+':'+os.environ['PATH'],CUDA_HOME=str(prefix)))
        add('SAM3D dependencies',pip(py,'check'))
    if 'blender' in profiles:
        prefix,py=environment('blender',CONFIG['blender']['python'])
        add('Blender conversion and interactive MCP',pip(py,'install',*CONFIG['blender']['packages']))
        add('bpy metadata repair',[py,ROOT/'roboeden/tools/installation/repair_bpy_metadata.py'])
        add('Blender dependency check',pip(py,'check'))
        add('Install Blender binary, MCP addon, private Xvfb and deployment',[py,ROOT/'roboeden/services/mcps/blender/install.py','--directory',env_root.parent/'blender'])
    if 'native' in profiles:
        prefix=env_root/'roboeden-native'
        if not (prefix/'bin/python').exists():add('native onboarding environment',[conda,'env','create','--prefix',prefix,'-f',ROOT/CONFIG['native']['environment']])
        add('Foam, Cricket, Coal onboarding toolchain',['bash',ROOT/'runtime/third_party/robot_spheres/scripts/build.sh'],dict(NATIVE_PREFIX=str(prefix),PYTHON=str(prefix/'bin/python'),PATH=str(prefix/'bin')+':'+os.environ['PATH']))
    return commands

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','install'])
    parser.add_argument('--profile',nargs='+',choices=['all','planning',*PROFILES],default=['all'])
    parser.add_argument('--env-root',type=Path,default=Path(os.environ.get('ROBOEDEN_ENV_ROOT', Path.home()/'.local/share/roboeden/envs')).expanduser())
    parser.add_argument('--conda',default='conda')
    parser.add_argument('--output',type=Path,help='New task-owned installation evidence directory')
    args=parser.parse_args();profiles=PROFILES if 'all' in args.profile else args.profile
    plan=installation_plan(profiles,args.env_root,args.conda)
    if args.action=='plan':print(json.dumps(plan,indent=2));return
    if not shutil.which(args.conda):parser.error('Install/initialize Conda first; see installation skill')
    log=(args.output or ROOT/'runs/install'/uuid.uuid4().hex).expanduser().resolve()
    log.mkdir(parents=True,exist_ok=False)
    (log/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Installation evidence:',log,flush=True)
    for index,item in enumerate(plan):
        print(f'[{index+1}/{len(plan)}] {item["label"]}',flush=True)
        env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('LD_LIBRARY_PATH',None);env.update(PYTHONNOUSERSITE='1',**item['env'])
        subprocess.run(item['argv'],cwd=ROOT,env=env,check=True)
    print('Software installation finished. Models, model authorization, Codex login and runtime acceptance are separate required steps; run doctor.py.')
if __name__=='__main__':main()
