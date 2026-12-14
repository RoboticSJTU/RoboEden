"""Stage 4: original-world host for the unchanged product planner/MCP path."""
import argparse
from argparse import Namespace
import json
import os
from pathlib import Path
import time

from roboeden_runtime._io import atomic_json
from roboeden_runtime.agent_workspace import WORKSPACE, bound_settings, copy_workspace, write_runtime_config
from roboeden_runtime.codex_runtime import check_evaluation_runtime
from roboeden_runtime.experiment_trace import claim_fresh_host, fresh_host_path
from roboeden_runtime.configuration import load_runtime_configuration
from roboeden_runtime.hosting.host import serve
from roboeden_runtime.hosting.session import exclusive, file_lock
from roboeden_runtime.paths import repository_root


def occupied():
    """Conservative same-user check; no signalling/reset of another simulator."""
    found=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if int(p.name)==os.getpid() or p.stat().st_uid!=os.getuid():continue
            command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            if 'python' not in command:continue
            if '/sapien/' in (p/'maps').read_text():found.append(dict(pid=int(p.name),command=command[:220]))
        except (OSError,UnicodeError):pass
    return found


def prepare(args):
    from roboeden.simulation.tools.host_setup import load_scene,prepare_robot
    from roboeden_robot import Robot
    from roboeden_sapien import CameraConfig
    from roboeden_runtime.hosting.scene import _camera_pose
    root=args.output
    source=args.agent_generated.resolve(strict=True)
    if not source.is_dir() or root.resolve().is_relative_to(source):
        raise ValueError('Select a product source directory outside the evaluation output')
    claim_fresh_host(root)
    workspace = copy_workspace(source, root / WORKSPACE)
    private=root/'private';private.mkdir()
    public=root/'public';public.mkdir()
    config=public/'runtime.toml'
    data=bound_settings(workspace, config, args.agent_config)
    _,robot_dir=prepare_robot(args.robot_config,args.camera_config,args.camera_name,public,args.initial_joints)
    data['robot']={'selection':os.path.relpath(robot_dir/'robot_config.json', public),
                   'camera_config':'capture_cameras.json',
                   'package_config':data['robot']['package_config']}
    if not args.allow_simulated_assistance:data['application'].pop('assistance_factory',None)
    data.pop('simulation',None) # Original scene only; no silent reconstructed/default fallback.
    write_runtime_config(config, data, exclusive=True)
    runtime=load_runtime_configuration(config)
    definition=load_scene(args.scene_config,private,args.scene_builder)
    robot=Robot.load_parameters(runtime.robot_configs,runtime.robot_id,camera_config=runtime.camera_config)
    # This camera is host evidence only, never included in the product input.
    definition.cameras.append(CameraConfig(name='evaluation',width=960,height=720,
        K=[[780,0,480],[0,780,360],[0,0,1]],T_parent_camera=_camera_pose(args.video_eye,args.video_target),near=.01,far=5))
    (private/'scene.json').write_text(definition.model_dump_json(indent=2))
    metadata=dict(scene_package=str(private),source_frame='original_scene_world',
        robot_camera_names=list(robot['cameras']),robot_id=runtime.robot_id,
        scene_config=str(args.scene_config),scene_builder=str(args.scene_builder) if args.scene_builder else None)
    atomic_json(private/'deployment.json',dict(scene=metadata,agent_generated_source=str(source),
        agent_generated_snapshot=WORKSPACE,agent_config=str(args.agent_config) if args.agent_config else None,
        robot_config=str(args.robot_config),camera_config=str(args.camera_config),seed=args.seed,allow_simulated_assistance=args.allow_simulated_assistance,
        online_skill_repair=getattr(args, "online_skill_repair", False)))
    return runtime,(definition,None,metadata)


def report(root):
    from roboeden.evaluation.report import write_report
    write_report(root)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--agent-generated',type=Path,required=True,help='Source agent_generated directory to snapshot')
    p.add_argument('--agent-config',type=Path,help='Optional runtime settings; application comes from --agent-generated')
    p.add_argument('--scene-config',type=Path,required=True);p.add_argument('--scene-builder',type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--robot-selection',type=Path,help='Project robot.toml pointer or run-local profile')
    group.add_argument('--robot-config',type=Path)
    p.add_argument('--camera-config',type=Path)
    p.add_argument('--camera-name');p.add_argument('--initial-joints',type=Path)
    # Accept legacy launcher flags without applying them.
    p.add_argument('--max-actions', type=int, help=argparse.SUPPRESS)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--settle-seconds',type=float,default=2.5)
    p.add_argument('--allow-simulated-assistance',action='store_true')
    p.add_argument('--online-skill-repair', action=argparse.BooleanOptionalAction, default=False,
                   help='Enable the run-local online skill repair agent')
    p.add_argument('--video-eye',type=float,nargs=3,required=True);p.add_argument('--video-target',type=float,nargs=3,required=True)
    p.add_argument('--live-preview', action='store_true', help='Publish the host-only live review camera')
    p.add_argument('--wait-for-simulator',action='store_true',
                   help='Opt into serial evaluation: wait for other evaluations and observed simulators.')
    args=p.parse_args()
    if args.online_skill_repair and args.allow_simulated_assistance:
        p.error("Online skill repair is physical-only; choose --no-online-skill-repair for simulated assistance")
    if not 0<=args.settle_seconds<=60:p.error('Invalid settle duration')
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.expanduser().resolve())
    from roboeden.simulation.tools.host_setup import resolve_robot_inputs
    selected=resolve_robot_inputs(**{key:getattr(args,key) for key in
        ('robot_selection','robot_config','camera_config','camera_name','initial_joints')})
    for key,value in selected.items():setattr(args,key,value)
    if not fresh_host_path(args.output):raise FileExistsError('Use a new evaluation directory')
    try:
        check_evaluation_runtime()
    except ValueError as error:
        p.error(str(error))
    # Default evaluations share admission; serial evaluations retain exclusive admission.
    state=Path(os.environ.get('XDG_STATE_HOME',Path.home()/'.local/state'))/'roboeden'
    with file_lock(state/'evaluation.lock', 'An exclusive evaluation is active',
                   shared=not args.wait_for_simulator, wait=args.wait_for_simulator):
        last=None
        while args.wait_for_simulator:
            busy=occupied()
            if not busy:break
            signature=[x['pid'] for x in busy]
            if signature!=last:print('Waiting for simulator: '+json.dumps(busy),flush=True);last=signature
            time.sleep(10)
        runtime,prepared=prepare(args)
        root=args.output;hostdir=root/'host';stop=root/'STOP';task=root/'task'
        # Policy lives in host control output, already inside the worker's scoped mount.
        gate=hostdir/'control/action_gate.json'
        control=dict(stop_file=str(stop),output=str(task))
        if args.online_skill_repair:
            control['online_skill_repair'] = 1
        started=None
        def stopping():
            return stop.exists()
        def finished():
            nonlocal started
            if (task/'result.json').exists():return True
            if stopping():
                if not (task/'session.json').exists():return True
                if started is None:started=time.monotonic()
                return time.monotonic()-started>30
            return False
        # serve creates host/control; prepare the gate via setup callback after reset.
        def configure(scene,rng):
            atomic_json(gate,dict(used=0,stop_file=str(hostdir/'control/STOP'),selected_skills=[]))
        prepared=(prepared[0],configure,prepared[2])
        # Mirror external stop into the worker-visible control scope (no source access).
        def sync_stop():
            if stop.exists():
                (hostdir/'control/STOP').touch()
                return True
            return False
        def poll_finished():
            sync_stop()
            return finished()
        hostargs=Namespace(output=hostdir,log_dir=None,agent_config=runtime.path,scene_package=None,
            agent_generated=root/WORKSPACE,repository=repository_root(),session_file=root/'session.json',resume_checkpoint=None,
            task_control=control,action_gate=gate,seed=args.seed,settle_seconds=args.settle_seconds,
            private_grasping=True,live_preview=args.live_preview)
        try:
            with exclusive((root/'session.lock'),'Host already active'):
                serve(hostargs,prepared_scene=prepared,should_finish=poll_finished,stop_requested=sync_stop)
        finally:
            report(root)
            print('Report: '+str(root/'report.html'),flush=True)

if __name__=='__main__':main()
