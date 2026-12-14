"""Local stdio MCP with durable job artifacts and bounded isolated native workers."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Literal,Any
from pydantic import BaseModel,ConfigDict,Field
from mcp.server.fastmcp import FastMCP
from .config import PROJECT,LAB,VAMP,NATIVE,JOBS
from .model import Model,save

mcp=FastMCP('robot-spheres',instructions=Path(__file__).with_name('instructions.md').read_text(encoding='utf-8').strip())
READ={'readOnlyHint':True,'openWorldHint':False}
WRITE={'readOnlyHint':False,'destructiveHint':False,'openWorldHint':False}

class Options(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    spheres_per_collision:int=Field(16,ge=2,le=64)
    certificate_edge_m:float=Field(.001,ge=.0001,le=.01)
    repair_margin_m:float=Field(.0001,gt=0,le=.01)
    evaluation_samples:int=Field(10000,ge=1000,le=100000)
    evaluation_seed:int=Field(20261009,ge=0,le=2**31-1)
    prune_fixed:bool=False
    repair:bool=True
    inner_links:list[str]=Field(default_factory=list)
    inner_margin_m:float=Field(.00001,gt=0,le=.001)

class Plane(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    normal:list[float]=Field(min_length=3,max_length=3)
    offset:float
    ignored_links:list[str]=Field(default_factory=list)

class Scene(BaseModel):
    model_config=ConfigDict(extra='forbid')
    name:str=Field(min_length=1,max_length=80)
    planes:list[Plane]=Field(default_factory=list,max_length=20)


def file_path(path):
    p=Path(path).expanduser()
    if not p.is_absolute() or not p.is_file():raise ValueError('Expected an existing absolute local file path')
    return str(p.resolve())


def directory_path(path):
    p=Path(path).expanduser()
    if not p.is_absolute() or not p.is_dir():raise ValueError('Expected an existing absolute directory')
    return str(p.resolve())


def start(operation,arguments,timeout_seconds):
    if not 10<=timeout_seconds<=7200:raise ValueError('timeout_seconds must be 10..7200')
    JOBS.mkdir(parents=True,exist_ok=True);job_id=uuid.uuid4().hex;folder=JOBS/job_id;folder.mkdir()
    save(folder/'request.json',dict(operation=operation,arguments=arguments,timeout_seconds=timeout_seconds))
    save(folder/'job.json',dict(job_id=job_id,status='queued',operation=operation,created_at=time.time()))
    env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None);env['PYTHONNOUSERSITE']='1'
    env.pop('LD_LIBRARY_PATH',None) # Do not inherit ROS/Python-3.10 libraries into this Python-3.11 worker.
    env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
    with (folder/'worker.log').open('wb') as log:
        process=subprocess.Popen([sys.executable,'-I','-X','faulthandler','-m','robot_spheres_mcp.worker',str(folder)],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    try:start_ticks=Path(f'/proc/{process.pid}/stat').read_text().split(') ',1)[1].split()[19]
    except FileNotFoundError:start_ticks=None
    save(folder/'process.json',dict(pid=process.pid,start_ticks=start_ticks))
    threading.Thread(target=process.wait,daemon=True).start()
    return dict(job_id=job_id,status='queued',directory=str(folder),log_path=str(folder/'worker.log'),next='Call get_job(job_id); only status=succeeded means complete.')


def folder_for(job_id):
    if not re.fullmatch('[a-f0-9]{32}',job_id):raise ValueError('Invalid job_id')
    p=JOBS/job_id
    if not (p/'job.json').is_file():raise ValueError('Unknown job_id')
    return p


def process_alive(folder):
    try:
        p=json.loads((folder/'process.json').read_text());fields=Path(f'/proc/{p["pid"]}/stat').read_text().split(') ',1)[1].split()
        return fields[0]!='Z' and fields[19]==p['start_ticks']
    except (FileNotFoundError,KeyError):return False


@mcp.tool(annotations=READ)
def capabilities()->dict[str,Any]:
    """Inspect local executables, supported geometry/joints, paths and workflow constraints."""
    return dict(project=str(PROJECT),jobs=str(JOBS),vamp_source=str(VAMP),python=sys.executable,
                availability={'foam':(LAB/'vendor/foam-src/foam/external/makeTreeMedial').exists(),'cricket':(LAB/'vendor/cricket-src/build/fkcc_gen').exists(),'vamp':(VAMP/'src/impl/vamp/vector.hh').exists(),'coal_oracle':(LAB/'output/mesh_self_oracle').exists(),'eigen':(NATIVE/'include/eigen3/Eigen/Core').exists()},
                collision_geometry=['mesh','box','cylinder','sphere'],mesh_uris=['relative','absolute','file://','package:// with explicit package_map'],
                build_joint_scope='Fixed-base finite revolute/prismatic joints, including verified affine same-type URDF mimic dependencies. Cricket uses independent coordinates; observations/FK expand exact couplings. Narrowed dependent limits and unsupported couplings are rejected.',
                optimization='Minimize exposed coverage misses first, then collision/workspace false positives, then spheres/compile/runtime. Fixed-neighbor coverage may justify local gaps; moving-neighbor coverage is not assumed.',
                publish_layout='runtime/resources/robots/<robot>/<stem>_spheres.urdf, <stem>_spheres.json, <stem>_vamp.hh, <stem>_vamp.json, <stem>_vamp_build/; VAMP source runtime/third_party/vamp.',
                build_scope='start_vamp_build validates a standalone C++ FK/collision harness; publish_robot additionally compiles/verifies native Python bindings before committing artifacts. No planner benchmarking.')


@mcp.tool(annotations=READ)
def inspect_robot(urdf:str,package_map:dict[str,str]|None=None)->dict[str,Any]:
    """Resolve all collision geometries and report topology, source joint order, unsupported build joints and missing assets. Does not replace collision with visuals."""
    model=Model(file_path(urdf),package_map);result=model.metadata()
    try:model.require_scalar_joints();result['scalar_build_supported']=True
    except ValueError as e:result.update(scalar_build_supported=False,build_limitation=str(e))
    return result


@mcp.tool(annotations=WRITE)
def start_spherization(urdf:str,package_map:dict[str,str]|None=None,options:Options|None=None,initial_spheres_json:str|None=None,timeout_seconds:int=3600)->dict[str,Any]:
    """Start Foam per collision geometry, aggregate spheres per link, repair/certify surface, independently sample and render sections. Optionally import existing link-local [x,y,z,r] JSON instead of fitting. Outputs a new immutable candidate bundle; does not overwrite source URDF. All distances in metres."""
    if options and not options.repair and not initial_spheres_json:raise ValueError('Generation uses coverage repair; use start_refinement(repair=false) to evaluate edits without repair')
    return start('generate',dict(urdf=file_path(urdf),package_map=package_map or {},options=(options or Options()).model_dump(),initial_spheres_json=file_path(initial_spheres_json) if initial_spheres_json else None),timeout_seconds)


@mcp.tool(annotations=WRITE)
def start_refinement(model_dir:str,override_json:str|None=None,options:Options|None=None,timeout_seconds:int=3600)->dict[str,Any]:
    """Create a new candidate from a bundle. override_json is the COMPLETE link/spheres list; change centers/radii, add/delete balls, keeping at least one per original collision link. repair=false reports failure without hiding deficits by enlargement; prune_fixed removes only fixed-assembly-redundant balls after checks. Source bundle remains untouched."""
    return start('refine',dict(model_dir=directory_path(model_dir),override_json=file_path(override_json) if override_json else None,options=(options or Options()).model_dump()),timeout_seconds)


@mcp.tool(annotations=WRITE)
def start_workspace_evaluation(model_dir:str,end_effector:str,scenes:list[Scene],srdf:str|None=None,exclusion_policy:Literal['rigid_only','adjacent']='rigid_only',samples:int=8192,seed:int=48123,voxel_m:float=.05,fixed_joints:dict[str,float]|None=None,open_mesh_reference:Literal['reject','convex_hull']='reject',timeout_seconds:int=3600)->dict[str,Any]:
    """Compare mesh and spheres on shared joint samples: self-collision + allowed halfspaces normal·point >= offset, all in root frame. Reports configuration loss, sampled position-voxel loss and unsafe accepts. Use identical scenes/seed/samples/SRDF to compare candidates; optionally fix gripper joints. ROI is not restricted. Not a path-connected/SE(3) workspace proof."""
    if samples<256 or samples>131072:raise ValueError('samples must be 256..131072')
    if not .001<=voxel_m<=1:raise ValueError('voxel_m must be .001..1')
    if not scenes or len(scenes)>20 or len({s.name for s in scenes})!=len(scenes):raise ValueError('Need 1..20 uniquely named scenes')
    return start('workspace',dict(model_dir=directory_path(model_dir),end_effector=end_effector,scenes=[s.model_dump() for s in scenes],srdf=file_path(srdf) if srdf else None,exclusion_policy=exclusion_policy,samples=samples,seed=seed,voxel_m=voxel_m,fixed_joints=fixed_joints or {},open_mesh_reference=open_mesh_reference),timeout_seconds)


@mcp.tool(annotations=WRITE)
def start_vamp_build(model_dir:str,end_effector:str,class_name:str,srdf:str|None=None,exclusion_policy:Literal['rigid_only','adjacent']='rigid_only',simulator_joint_order:list[str]|None=None,resolution:int=32,optimization:Literal['O1','O2','O3']='O1',validation_states:int=100,timeout_seconds:int=3600)->dict[str,Any]:
    """Generate Cricket robot.hh and compile/run VAMP FK/collision validation. Requires certified outer coverage, or explicit inner-link containment with certified coverage elsewhere. Inner misses remain reported. Records actual joint order; does not replace installed Python modules. Adjacent exclusions are opt-in."""
    if not 1<=resolution<=1024 or not 10<=validation_states<=1000:raise ValueError('Invalid resolution/validation_states')
    return start('build',dict(model_dir=directory_path(model_dir),end_effector=end_effector,class_name=class_name,srdf=file_path(srdf) if srdf else None,exclusion_policy=exclusion_policy,simulator_joint_order=simulator_joint_order,resolution=resolution,optimization=optimization,validation_states=validation_states),timeout_seconds)


@mcp.tool(annotations=READ)
def get_job(job_id:str,log_tail_chars:int=3000)->dict[str,Any]:
    """Poll durable status, progress log and final result/error; works after MCP server restart."""
    folder=folder_for(job_id);status=json.loads((folder/'job.json').read_text())
    if status['status'] in ('queued','running') and (folder/'process.json').exists() and not process_alive(folder):
        status.update(status='failed',error='Worker exited without publishing a final result; inspect worker.log');save(folder/'job.json',status)
    status['log_path']=str(folder/'worker.log');status['log_tail']=(folder/'worker.log').read_text(errors='replace')[-max(0,min(log_tail_chars,12000)):] if log_tail_chars>0 else ''
    return status


@mcp.tool(annotations={'readOnlyHint':False,'destructiveHint':False,'openWorldHint':False})
def cancel_job(job_id:str)->dict[str,Any]:
    """Cancel only this server's running worker/process group; preserve logs and partial artifacts."""
    folder=folder_for(job_id);status=json.loads((folder/'job.json').read_text())
    if status['status'] in ('queued','running') and process_alive(folder):
        info=json.loads((folder/'process.json').read_text());os.killpg(info['pid'],signal.SIGKILL);status.update(status='cancelled',finished_at=time.time());save(folder/'job.json',status)
    return status


@mcp.tool(annotations=WRITE)
def publish_robot(model_dir:str,build_job_id:str,output_stem:str='robot',sync_vamp_header:bool=True,replace_existing:bool=False,binding_optimization:Literal['0','1','2','3']='1',timeout_seconds:int=7200)->dict[str,Any]:
    """Start publication including native VAMP Python binding compilation/verification. Requires robot_config.json. Returns job_id: poll get_job before using final artifacts. Compilation happens before replacing live files; failure preserves previous publication. Default no-clobber; explicit replacement preserves source/module/class identity. Other legacy C ABI adapters are not rebuilt."""
    folder=folder_for(build_job_id);status=json.loads((folder/'job.json').read_text())
    if status['status']!='succeeded' or status['operation']!='build':raise ValueError('A succeeded build job is required')
    return start('publish',dict(model_dir=directory_path(model_dir),build_dir=str(folder),stem=output_stem,sync=sync_vamp_header,replace_existing=replace_existing,binding_optimization=binding_optimization),timeout_seconds)


@mcp.tool(annotations=WRITE)
def extract_subrobot(model_dir:str,root_link:str,output_stem:str='gripper')->dict[str,Any]:
    """Extract a kinematic subtree (e.g. standalone gripper) into the same robot_configs folder. Preserve descendant joints, visuals/collisions, and seed spheres in their link frames. New root is identity; record original attachment transform. No arm, and no silent fixed-joint baking. Then generate/build/publish this URDF separately."""
    from .publish import extract
    return extract(directory_path(model_dir),root_link,output_stem)


def main():mcp.run(transport='stdio')
if __name__=='__main__':main()
