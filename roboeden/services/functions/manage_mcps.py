#!/usr/bin/env python3
"""Generate/check one stage's MCP profile; never globally register all services."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import tomllib
ROOT=Path(__file__).resolve().parents[3]

MODULES={'capture':'roboeden_capture_mcp.server','scene-assets':'roboeden_scene_assets_mcp.server','asset-conversion':'asset_conversion_mcp.server','robot-spheres':'robot_spheres_mcp.server','roboeden-skills':'roboeden_runtime.hosting.launch'}
EXPECTED={'capture':{'get_observation','start_capture','capture_status','stop_capture','get_capture_review','observe_box','track_camera','record_demonstration','finish_capture'},'scene-assets':{'prepare_agent_bundle','start_object_segmentation','start_sam3d_generation','get_model_attempts','reserve_backup_revision','capabilities','create_rgbd_run','import_generated_model','inspect_mesh','check_clearance','start_mesh_review','start_collision_generation','get_job','cancel_job'},'asset-conversion':{'supported_formats','convert_model','inspect_glb'},'robot-spheres':{'capabilities','inspect_robot','start_spherization','start_refinement','start_workspace_evaluation','start_vamp_build','get_job','cancel_job','extract_subrobot','publish_robot'}}

# Run directory names are persisted independently of the source layout.
PROFILES = {
    'capture': 'scene_replication/observation',
    'reconstruction': 'scene_replication/reconstruction',
    'task_development': 'skill_learning',
}


def stage_manifest(root, stage, supervised):
    profile = 'skill_learning/practice' if supervised else PROFILES[stage]
    return root / 'roboeden/stages' / profile / 'stage.toml'


def configuration(stage,*,run,python=sys.executable,blender_python=None,sam3d_python=None,capture_socket=None,blender_deployment=None):
    run=Path(run).resolve()
    supervised = stage == 'task_development' and (run/'SUPERVISED-LEAD.md').is_file()
    names=['robot-spheres','asset-conversion'] if stage=='support' else tomllib.loads(stage_manifest(ROOT, stage, supervised).read_text())['mcps']
    envroot=Path(python).parent.parent.parent
    native=envroot/'roboeden-native'
    if not (native/'include/eigen3/Eigen/Core').is_file() and Path('/usr/include/eigen3/Eigen/Core').is_file():
        native=Path('/usr')
    common=dict(ROBOEDEN_ROOT=str(ROOT),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1',LD_LIBRARY_PATH='')
    # A canonical capture run pairs with the same relative ID in the public tree.
    capture_root = ROOT/'runs/capture'
    public = (ROOT/'runs/capture_public'/run.relative_to(capture_root)
              if run.is_relative_to(capture_root) else run/'public')
    per={
     'capture':dict(ROBOEDEN_CAPTURE_SOCKET=str(Path(capture_socket).resolve() if capture_socket else public/'bridge.sock'),ROBOEDEN_CAPTURE_OUTPUT=str(run/'observations')),
     'scene-assets':dict(SCENE_ASSETS_PROJECT=str(ROOT),SCENE_ASSETS_HOME=str(Path(run)/'scene_assets'),SCENE_ASSETS_SAM3D_PYTHON=str(sam3d_python or envroot/'roboeden-sam3d/bin/python')),
     'asset-conversion':dict(ASSET_CONVERTER_PYTHON=str(blender_python or envroot/'roboeden-blender/bin/python'),ASSET_CONVERTER_OUTPUT_DIR=str(Path(run)/'converted')),
     'robot-spheres':dict(ROBOT_SPHERES_PROJECT=str(ROOT),ROBOT_SPHERES_JOBS=str(Path(run)/'robot_spheres'),ROBOT_SPHERES_NATIVE=str(native)),
     'roboeden-skills':{},
    }
    entries = {name:dict(command=str(python),args=['-I','-B','-m',MODULES[name]],env={**common,**per[name]},startup_timeout_sec=60,tool_timeout_sec=1800) for name in names}
    if 'roboeden-skills' in entries:
        entries['roboeden-skills']['args'].extend(['--session-file', str(run/'session.json')])
    if stage=='reconstruction':
        if blender_deployment is None:
            raise ValueError('Reconstruction requires --blender-deployment: model edits must use Blender MCP')
        deployment=Path(blender_deployment).expanduser().resolve(strict=True)
        entries['blender']=dict(command=str(python),args=['-I','-B',str(ROOT/'roboeden/services/mcps/blender/launch.py'),'--deployment',str(deployment),'--run',str(run/'blender'),'--headless'],env=common,startup_timeout_sec=120,tool_timeout_sec=1800)
    return entries

def write_config(entries,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    (directory/'mcp.json').write_text(json.dumps({'mcpServers':entries},indent=2)+'\n')
    lines=['# Stage-scoped; use only inside this stage sandbox. No global auto-registration.']
    for name,e in entries.items():
        lines += [f'\n[mcp_servers.{name}]',f'command = {json.dumps(e["command"])}',f'args = {json.dumps(e["args"])}',f'startup_timeout_sec = {e.get("startup_timeout_sec",60)}','tool_timeout_sec = 1800',f'\n[mcp_servers.{name}.env]']
        lines += [f'{k} = {json.dumps(v)}' for k,v in e['env'].items()]
    (directory/'codex.toml').write_text('\n'.join(lines)+'\n')

async def check(entries):
    from mcp import ClientSession,StdioServerParameters
    from mcp.client.stdio import stdio_client
    rows=[]
    for name,e in entries.items():
        if name=='roboeden-skills':
            rows.append(dict(server=name,skipped='Requires an explicitly started simulation session; discovery must not start a scene'))
            continue
        env=dict(os.environ);env.pop('PYTHONPATH',None);env.update(e['env'])
        try:
            async with asyncio.timeout(60):
                async with stdio_client(StdioServerParameters(command=e['command'],args=e['args'],env=env)) as (read,write):
                    async with ClientSession(read,write) as c:
                        await c.initialize();names={t.name for t in (await c.list_tools()).tools}
                        assert ({'execute_blender_code','get_scene_info'} <= names if name=='blender' else names==EXPECTED[name]),(name,sorted(names))
                        rows.append(dict(server=name,protocol_ok=True,tools=sorted(names)))
        except Exception as error:rows.append(dict(server=name,protocol_ok=False,error=str(error)))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['config','check']);p.add_argument('--stage',required=True,choices=['support','capture','reconstruction','task_development']);p.add_argument('--run',type=Path,required=True);p.add_argument('--blender-python',type=Path);p.add_argument('--blender-deployment',type=Path);p.add_argument('--sam3d-python',type=Path);p.add_argument('--capture-socket',type=Path)
    p.add_argument('--profile-output',type=Path,help='Destination for generated profile files (default: <run>/mcp_profile)')
    a=p.parse_args()
    entries=configuration(a.stage,run=a.run,blender_python=a.blender_python,sam3d_python=a.sam3d_python,capture_socket=a.capture_socket,blender_deployment=a.blender_deployment)
    if a.action=='config':
        destination=a.profile_output or a.run/'mcp_profile';write_config(entries,destination);print(destination);return
    rows=asyncio.run(check(entries));a.run.mkdir(parents=True,exist_ok=True);(a.run/'mcp-check.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2));raise SystemExit(int(any(r.get('protocol_ok') is False for r in rows)))
if __name__=='__main__':main()
