#!/usr/bin/env python3
"""Launch an entire agent/tool process tree under a stage filesystem allowlist.

Do not attach a full-host filesystem MCP to this process. Existing desktop chats
are NOT retroactively sandboxed. Stage tools inherit this boundary; external MCPs
must be separately constrained. No fallback to an unrestricted launch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

if __package__:
    from .manage_mcps import stage_manifest
else:
    from manage_mcps import stage_manifest

ROOT=Path(__file__).resolve().parents[3]

def within(path, roots):
    return any(path.is_relative_to(root) for root in roots)

def model_mounts(names):
    """Mount only registered model files, not arbitrary symlinked model folders."""
    if not names:
        return []
    main=json.loads((ROOT/'runtime/resources/models/provenance.json').read_text())
    reconstruction=json.loads((ROOT/'roboeden/services/config/reconstruction-models.json').read_text())
    entries={
        'sam3':{'sam3/sam3.pt':main['sam3_checkpoint']['sha256']},
        'graspgenx':{'graspgenx/release/'+name:r['sha256'] for name,r in main['files'].items()},
        'sam3d':{'sam3d/hf/'+name:h for name,h in reconstruction['sam3d']['files'].items()},
        'moge':{'moge/model.pt':reconstruction['moge']['files']['model.pt']},
    }
    def verify(item):
        relative, digest = item
        path = ROOT/'runtime/resources/models'/relative
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream,'sha256').hexdigest()
        if actual != digest:
            raise ValueError('Untrusted model link/content: '+relative)
        return path

    selected = [item for name in names for item in entries[name].items()]
    # Check independent files concurrently, without skipping hashes on a warm launch.
    with ThreadPoolExecutor(max_workers=3) as workers:
        return list(workers.map(verify, selected))


def development_binding(run, workspace, deployment, inputs):
    """Use an unambiguous, explicitly mounted delivery; never select a default scene."""
    from roboeden_runtime.agent_workspace import bind_runtime_config, validate_binding

    if not deployment or len(inputs) != 1 or not (inputs[0]/'bundle.json').is_file():
        return {}
    bundle = inputs[0]
    local = run/'agent_config.toml'
    if local.is_symlink():
        raise ValueError('The run runtime configuration must not be a symlink')
    if not local.exists():
        try:
            bind_runtime_config(workspace, local, deployment[0], bundle)
        except FileExistsError:
            pass  # Another launch may have published it; validate instead of replacing it.
    validate_binding(local, workspace)
    simulation = tomllib.loads(local.read_text()).get('simulation', {})
    configured = simulation.get('scene_package')
    if configured is not None and (local.parent/configured).resolve() != bundle:
        raise ValueError('The existing run config belongs to a different scene bundle; use the original delivery or a fresh run')
    return dict(ROBOEDEN_RUN_CONFIG=str(local), ROBOEDEN_SCENE_BUNDLE=str(bundle))

def deployment_mounts(stage, agent_config, run):
    """Explicit Stage 3 exception: one config and one public robot package, read-only."""
    if agent_config is None:
        return []
    if stage != 'task_development':
        raise ValueError('--agent-config is only supported for task_development')
    path = Path(agent_config).expanduser().resolve(strict=True)
    if not path.is_file() or not within(path, [ROOT/'runs/reconstruction', Path(run).resolve()]):
        raise ValueError('Agent config must be a selected reconstruction delivery or current-run file')
    data = tomllib.loads(path.read_text())
    if data.get('schema_version') != 1:
        raise ValueError('Unsupported runtime configuration schema')
    from roboeden_robot.selection import configured_robot
    try:
        selected=configured_robot(data['robot'],path.parent)
    except FileNotFoundError as error:
        raise ValueError('Expected a selected published robot package') from error
    identity=selected.robot_id
    directory=selected.robot_dir
    if selected.path.suffix!='.json':
        pointer_allowed=(selected.path==(ROOT/'runtime/robot.toml').resolve() or
            (selected.path.name=='robot.toml' and within(selected.path,[path.parent,Path(run).resolve()])))
        if not pointer_allowed:
            raise ValueError('Robot selector must be the project robot.toml or a scoped run-local robot.toml')
    allowed = within(directory, [ROOT/'runtime/resources/robots', ROOT/'runs/reconstruction'])
    capture = ROOT/'runs/capture'
    if directory.is_relative_to(capture):
        parts = directory.relative_to(capture).parts
        allowed = len(parts) == 5 and parts[1:4] == ('recording', 'deployment', 'robots') and parts[4] == identity
    if not directory.is_dir() or directory.name != identity or not allowed:
        raise ValueError('Expected a selected published robot package, not a recording or private-world directory')
    for child in directory.rglob('*'):
        if child.is_symlink() and not child.resolve().is_relative_to(directory):
            raise ValueError('Robot package symlink escapes deployment')
    manifest = json.loads((directory/'robot_config.json').read_text())
    if manifest.get('robot_id') != identity:
        raise ValueError('Robot package identity does not match agent config')
    camera = (directory / selected.camera_config).resolve(strict=True)
    if not camera.is_relative_to(directory) or not camera.is_file():
        raise ValueError('Camera configuration must remain inside the selected robot package')
    if json.loads(camera.read_text()).get('robot') != identity:
        raise ValueError('Camera calibration robot does not match agent config')
    return list(dict.fromkeys([path, selected.path, directory]))

def blender_mounts(stage, deployment):
    """Only the selected editor binary resources and addon; no host scene access."""
    if deployment is None:
        return []
    if stage != 'reconstruction':
        raise ValueError('--blender-deployment is only supported for reconstruction')
    path=Path(deployment).expanduser().resolve(strict=True)
    data=json.loads(path.read_text())
    binary=Path(data['blender']).resolve(strict=True)
    mcp=Path(data['mcp']).absolute() # Preserve interpreter-prefix aliases used by the entrypoint shebang.
    if not mcp.is_file():raise FileNotFoundError(mcp)
    addon=path.parent/'scripts/addons/blender_mcp.py'
    version='.'.join(data['gui_version'].split('.')[:2])
    if binary.name!='blender' or not (binary.parent/version).is_dir():
        raise ValueError('Expected a standalone Blender distribution')
    if mcp.name!='mcp-for-blender' or not (mcp.parent/'python').is_file():
        raise ValueError('Expected the installed Blender MCP environment')
    if hashlib.sha256(addon.read_bytes()).hexdigest()!=data['addon_sha256']:
        raise ValueError('Blender addon hash mismatch')
    xvfb=Path(data['xvfb']).resolve(strict=True)
    if xvfb.name!='Xvfb':raise ValueError('Expected Xvfb for the private display')
    roots=[binary.parent,mcp.parent.parent]
    if not xvfb.is_relative_to(Path('/usr')):roots.append(xvfb.parent.parent)
    if any(x in (Path('/'),Path.home(),ROOT) for x in roots):
        raise ValueError('Refusing broad Blender dependency mount')
    return [path,addon,*roots]

def stage_command(stage, run, argv, *, inputs=(), public=None, environments=(), network=False, agent_config=None, blender_deployment=None, codex_binaries=()):
    from roboeden_runtime.isolation import isolated_command
    run=Path(run).absolute()
    supervised = stage == 'task_development' and (run/'SUPERVISED-LEAD.md').is_file()
    manifest = stage_manifest(ROOT, stage, supervised)
    config=tomllib.loads(manifest.read_text())
    allowed_run=ROOT/'runs'/stage
    if not run.is_relative_to(allowed_run) or run==allowed_run:
        raise ValueError(f'Use a dedicated run under {allowed_run}')
    deployment = deployment_mounts(stage, agent_config, run)
    if run.resolve()!=run:raise ValueError('Run directory must not traverse symlinks')
    run.mkdir(parents=True,exist_ok=True)
    if stage == 'task_development':
        from roboeden_runtime.agent_workspace import WORKSPACE, copy_workspace, validate_binding
        workspace = run / WORKSPACE
        if workspace.is_symlink():
            raise ValueError('The run workspace must not be a symlink')
        if supervised and not workspace.is_dir():
            raise ValueError("Supervisor must initialize the assigned product before launch")
        if not workspace.exists():
            copy_workspace(ROOT / config['agent_generated_seed'], workspace)

    reads=[ROOT/'AGENTS.md',ROOT/'roboeden/services/functions/manage_mcps.py',manifest,Path(sys.prefix)]
    reads += [ROOT/p for p in config['read']]
    reads += deployment
    reads += blender_mounts(stage, blender_deployment)
    reads += model_mounts(config.get('models',[]))
    codex=str(codex_binaries[0]) if codex_binaries else shutil.which('codex')
    if codex:
        reads.extend(codex_binaries or (Path(codex),))
    writes=[run]+[ROOT/p for p in config['write']]
    predecessor={'capture':[], 'reconstruction':[ROOT/'runs/capture'], 'task_development':[ROOT/'runs/reconstruction']}[stage]
    selected_inputs=[]
    for item in inputs:
        path=Path(item).resolve(strict=True)
        if not within(path,predecessor):raise ValueError('Input must be a selected preceding-stage delivery')
        # No input tree may escape via links into a mounted source or other run.
        for child in [path,*path.rglob('*')]:
            if child.is_symlink() and not child.resolve().is_relative_to(path):raise ValueError('Input symlink escapes delivery')
        reads.append(path)
        selected_inputs.append(path)
    if public is not None:
        public=Path(public).absolute()
        if stage!='capture' or not public.is_relative_to(ROOT/'runs/capture_public') or public.resolve()!=public:
            raise ValueError('Only capture may mount a dedicated public capture endpoint directory')
        if public==ROOT/'runs/capture_public':raise ValueError('Select one public endpoint, not all runs')
        writes.append(public)
    # Extra environments are interpreter installations, never arbitrary data roots.
    for item in environments:
        env=Path(item).resolve(strict=True)
        if env in (Path('/'),Path.home(),ROOT) or not (env/'bin/python').is_file():raise ValueError('Expected an isolated Python environment prefix')
        reads.append(env)
    for path in reads+writes:
        if not path.exists():raise FileNotFoundError(path)
        if path.resolve().is_relative_to(ROOT/'roboeden/simulation') or path.resolve()==ROOT:
            raise ValueError('Private world/full repository mounts are prohibited')
    pyroots=[]
    for directory in reads:
        if directory.is_dir():
            pyroots += [p for p in directory.rglob('src') if p.is_dir() and (p.parent/'pyproject.toml').exists()
                        and not (stage == 'task_development' and p.is_relative_to(ROOT / config['agent_generated_seed']))]
    # Stage capture's package-dir intentionally retains its scripts layout.
    environment=dict(ROBOEDEN_ROOT=str(ROOT),PATH=str(Path(sys.executable).parent)+':/usr/local/bin:/usr/bin:/bin',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=os.pathsep.join(map(str,pyroots)),ROBOEDEN_STAGE=stage)
    if codex:environment['PATH']=str(Path(codex).parent)+':'+environment['PATH']
    for name in ('.home','.codex'):(run/name).mkdir(exist_ok=True)
    environment.update(HOME=str(run/'.home'),CODEX_HOME=str(run/'.codex'))
    public_keys=("ROBOEDEN_PUBLIC_JOB","ROBOEDEN_PROVIDER_MODE","ROBOEDEN_PROVIDER_URL","ROBOEDEN_PROVIDER_KEY_NAME",
                 "ROBOEDEN_CODEX_BASE_URL","ROBOEDEN_PUBLIC_MODEL","ROBOEDEN_PUBLIC_EFFORT")
    environment.update({k:os.environ[k] for k in public_keys if k in os.environ})
    if os.getenv("ROBOEDEN_PROVIDER_MODE")=="api" and os.getenv("EDEN_STAGE_LEASE"):
        environment["EDEN_STAGE_LEASE"]=os.environ["EDEN_STAGE_LEASE"]
    if stage == 'capture':
        environment['ROBOEDEN_CAPTURE_OUTPUT'] = str(run/'observations')
    if stage == 'reconstruction':
        # Scripts and MCP jobs must use the same run-local worker lock and ledger.
        environment['SCENE_ASSETS_HOME'] = str(run/'scene_assets')
    if stage == 'task_development':
        if (workspace / 'config.toml').is_symlink():
            raise ValueError('The run workspace configuration must not be a symlink')
        roots, _ = validate_binding(workspace / 'config.toml', workspace)
        environment.update(
            ROBOEDEN_SKILLS_SESSION_FILE=str(run/'session.json'),
            ROBOEDEN_AGENT_GENERATED=str(workspace),
            PYTHONPATH=os.pathsep.join(map(str, [run, *roots, *pyroots])),
        )
        scene_models = run/'scene-models'
        if supervised and scene_models.exists():
            current = scene_models/'current'
            if scene_models.resolve() != scene_models or current.resolve() != current or not selected_inputs:
                raise ValueError("Invalid supervised reconstruction checkout")
            selected_inputs = [current]
        environment.update(development_binding(run, workspace, deployment, selected_inputs))
    if deployment:environment['ROBOEDEN_AGENT_CONFIG']=str(deployment[0])
    if public is not None:environment['ROBOEDEN_CAPTURE_SOCKET']=str(public/'bridge.sock')
    if argv and Path(argv[0]).name == 'codex' and argv[1:2] not in (['login'], ['logout']):
        if '--ephemeral' in argv:
            raise ValueError('Stage experiments require persisted Codex sessions')
        from roboeden_runtime.experiment_trace import checkout_revision
        trace = ROOT/'runtime/libraries/runtime/src/roboeden_runtime/experiment_trace.py'
        if revision := checkout_revision():environment['ROBOEDEN_TRACE_REVISION'] = revision
        if supervised:
            argv = [sys.executable, str(ROOT/'roboeden/stages/skill_learning/practice/guard.py'), *argv]
        argv = [sys.executable, str(trace), 'wrap', str(run), '--', *argv]
    command=isolated_command(argv,reads=reads,writes=writes,cwd=run,environment=environment,network=network)
    # Hide nested Git histories in explicitly allowed third-party sources.
    insertion=command.index('--chdir')
    # Rebind after writable run mounts: an explicitly selected in-run config is
    # still a read-only deployment snapshot, not implicitly writable via its parent.
    masks=[arg for path in deployment for arg in ('--ro-bind',str(path),str(path))]
    if supervised and (run/'scene-models').exists():
        models_root = str(run/'scene-models')
        masks.extend(['--ro-bind', models_root, models_root])
    hidden_paths=set()
    for path in reads:
        if path.is_dir():
            for parent in (path,path.resolve()):
                hidden=parent/'.git'
                if hidden.exists() and hidden not in hidden_paths:
                    hidden_paths.add(hidden)
                    masks += (['--tmpfs',str(hidden)] if hidden.is_dir()
                              else ['--ro-bind','/dev/null',str(hidden)])
    locator = run/"runtime-pin.json"
    pin = os.environ.get("ROBOEDEN_SUPERVISOR_RUNTIME") if supervised else None
    if supervised and locator.exists():
        if locator.is_symlink():
            raise ValueError("Invalid supervised dependency locator")
        recorded = str(ROOT/json.loads(locator.read_bytes())["source"])
        if pin and Path(pin) != Path(recorded):
            raise ValueError("Supervisor and lane dependency locators disagree")
        pin = recorded
        masks.extend(["--ro-bind",str(locator),str(locator)])
    if supervised and pin:
        # ROOT is not importable in the isolated launcher's Python -I mode.
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location("supervised_runtime_pin", ROOT/"roboeden/stages/skill_learning/practice/runtime_pin.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        source = module.mount_source(ROOT, run, pin)
        masks.extend(["--ro-bind", str(source), str(ROOT/"runtime/libraries")])
    command[insertion:insertion]=masks
    return command

def supervised_lead_command(stage, run, argv):
    """Apply the isolated Lead profile to exec and exec resume, not to its relay or planner."""
    if (stage != 'task_development' or not (run/'SUPERVISED-LEAD.md').is_file()
            or argv[1:2] != ['exec']):
        return argv
    if os.getenv('ROBOEDEN_PUBLIC_JOB'):
        return argv  # The public job configuration selects this role's backend and model.
    role = tomllib.loads((ROOT/'roboeden/stages/skill_learning/practice/team/agent_models.toml').read_text())['agents']['lead']
    cut = 3 if argv[2:3] == ['resume'] else 2
    model_flags = [] if role['model'] == 'inherit' else ['-m', role['model']]
    effort_flags = [] if role['reasoning_effort'] == 'inherit' else ['-c', 'model_reasoning_effort=' + json.dumps(role['reasoning_effort'])]
    return [*argv[:cut], *model_flags, *effort_flags, *argv[cut:]]


def wants_host_login(stage, argv, codex):
    # Stage 3 also runs independent planners from scripts. Capture and
    # reconstruction only need credentials for the installed Codex CLI itself.
    direct = (argv[0] == 'codex' or
              (codex is not None and Path(argv[0]).is_absolute() and
               Path(argv[0]).resolve() == Path(codex).resolve()))
    if direct and argv[1:2] in (['login'], ['logout']):
        # Status inspects the same delegated view as the agent. A deliberate
        # login/logout must use the writable run-local store, never the mount.
        return argv[1:] == ['login', 'status']
    return direct or stage == 'task_development'


def main():
    from roboeden_runtime.codex_runtime import (HOST_OVERRIDE, check_stage_command,
        config_options, executable, stage_binaries)

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['capture','reconstruction','task_development'])
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--input',type=Path,action='append',default=[])
    parser.add_argument('--public',type=Path)
    parser.add_argument('--agent-config',type=Path,help='Stage 3 runtime TOML; read-only mount of this file and its selected public robot package')
    parser.add_argument('--blender-deployment',type=Path,help='reconstruction Blender MCP deployment; editor resources mounted read-only')
    parser.add_argument('--environment',type=Path,action='append',default=[])
    parser.add_argument('--network',action='store_true',help='Allow network for model/API access; filesystem boundary stays in place')
    parser.add_argument('--no-codex-bootstrap',action='store_true',help='Use separate authentication instead of the trusted host login for networked Codex')
    parser.add_argument('--print-command',action='store_true')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    argv=args.command
    if argv[:1]==['--']:argv=argv[1:]
    if not argv:parser.error('Provide -- command [args]')
    direct = Path(argv[0]).name == 'codex'
    session = direct and argv[1:2] not in (['login'], ['logout'], ['--help'], ['--version'], ['-h'], ['-V'])
    binaries = ()
    codex = shutil.which('codex')
    try:
        if not args.print_command:
            print(f'[{args.stage}] Preparing run and verifying selected resources...', file=sys.stderr, flush=True)
        if direct or (args.stage == 'task_development' and args.network):
            cli = executable(argv[0] if direct and argv[0] != 'codex' else codex)
            binaries = stage_binaries(cli) if session or not direct else (cli,)
            codex = str(cli)
        if session:
            argv = supervised_lead_command(args.stage, args.run, argv)
            argv = [codex, '-c', HOST_OVERRIDE, *argv[1:]]
        elif direct:
            argv = [codex, *argv[1:]]
        if session and os.getenv("ROBOEDEN_PUBLIC_JOB"):
            from roboeden_runtime.provider import flags
            argv = [argv[0], *flags(), "-m",os.environ["ROBOEDEN_PUBLIC_MODEL"],"-c",
                    "model_reasoning_effort="+json.dumps(os.environ["ROBOEDEN_PUBLIC_EFFORT"]),*argv[1:]]
        cmd=stage_command(args.stage,args.run,argv,inputs=args.input,public=args.public,environments=args.environment,network=args.network,agent_config=args.agent_config,blender_deployment=args.blender_deployment,codex_binaries=binaries)
        if not args.print_command and (session or (not direct and binaries)):
            print(f'[{args.stage}] Checking Codex runtime in the stage sandbox...', file=sys.stderr, flush=True)
            end = cmd.index('--chdir') + 3  # Include sandbox cwd and the command separator.
            options = config_options(argv[1:]) if session else ['-c', HOST_OVERRIDE]
            probe=[("" if os.getenv("EDEN_STAGE_LEASE") and x==os.environ["EDEN_STAGE_LEASE"] else x) for x in cmd[:end]]
            check_stage_command(probe, binaries, options)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.print_command:print(json.dumps(["[REDACTED]" if os.getenv("EDEN_STAGE_LEASE") and x==os.environ["EDEN_STAGE_LEASE"] else x for x in cmd],indent=2));return
    if os.getenv("ROBOEDEN_PROVIDER_MODE")=="api":
        with os.fdopen(os.memfd_create("roboeden-bwrap"),"w+b") as fd:
            end=cmd.index("--chdir"); fd.write(b"\0".join(os.fsencode(x) for x in cmd[1:end])+b"\0");fd.flush();fd.seek(0)
            raise SystemExit(subprocess.call([cmd[0],"--args",str(fd.fileno()),*cmd[end:]],pass_fds=(fd.fileno(),)))
    if args.network and not args.no_codex_bootstrap and wants_host_login(args.stage, argv, codex):
        from stage_codex import codex_bootstrap
        try:
            print(f'[{args.stage}] Preparing the run-local login and model catalog...', file=sys.stderr, flush=True)
            with codex_bootstrap(cmd,args.run.absolute(),Path(os.environ.get('CODEX_HOME',Path.home()/'.codex')),
                                 codex or 'codex') as (command,fds):
                print(f'[{args.stage}] Starting the stage command.', file=sys.stderr, flush=True)
                raise SystemExit(subprocess.call(command,pass_fds=fds))
        except (OSError,ValueError) as error:
            parser.error(str(error))
    print(f'[{args.stage}] Starting the stage command.', file=sys.stderr, flush=True)
    raise SystemExit(subprocess.call(cmd))
if __name__=='__main__':main()
