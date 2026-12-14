#!/usr/bin/env python3
"""Start one role from its trusted desktop experiment chat (repository-relative paths)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / 'roboeden/services/functions'
TRACE = ROOT / 'runtime/libraries/runtime/src/roboeden_runtime/experiment_trace.py'
RECIPIENT = {'capture': 'capture-agent', 'reconstruction': 'reconstruction-agent',
             'task_development': 'stage3-lead'}
STAGE = {**{key: key for key in RECIPIENT}, 'demo': 'simulation_human',
         'evaluation': 'evaluation', 'planner': 'evaluation'}


def scoped(path, stage):
    path = (ROOT / path).absolute()
    if path.parent != ROOT / 'runs' / stage or path.resolve() != path:
        raise ValueError(f'Select exactly one runs/{stage}/<id> directory without symlinks')
    return path


def environment(env, name, default):
    return Path(env.get(name) or default).expanduser().absolute()


def auxiliary(env, env_root):
    deployment = environment(env, 'ROBOEDEN_BLENDER_DEPLOYMENT', env_root.parent / 'blender/deployment.json')
    # Keep the deployed MCP prefix spelling: its entry point can use a symlinked prefix.
    blender = Path(json.loads(deployment.read_text())['mcp']).parent.parent
    sam = env_root / 'roboeden-sam3d'
    if not (sam / 'bin/python').is_file():
        sam = blender.parent / 'roboeden-sam3d'
    sam = environment(env, 'ROBOEDEN_SAM3D_ENV', sam)
    for prefix in (blender, sam):
        if not (prefix / 'bin/python').is_file():
            raise ValueError(f'Missing auxiliary interpreter: {prefix}/bin/python; check deployment and ROBOEDEN_SAM3D_ENV')
    return deployment, blender, sam


def install_profile(py, stage, run, options, env):
    home = run / '.codex'
    if home.is_symlink() or (home / 'config.toml').is_symlink():
        raise ValueError('Refusing a linked run-local Codex profile')
    home.mkdir(exist_ok=True)
    target = home / 'config.toml'
    if target.is_file():
        return  # Never rewrite a running or customized profile.
    # Publish a complete profile without replacing another writer.
    with tempfile.TemporaryDirectory(dir=home) as temp:
        flags = [value for key, path in options.items() for value in ('--' + key.replace('_', '-'), path)]
        subprocess.run([py, '-I', '-B', TOOLS / 'manage_mcps.py', 'config', '--stage', stage,
                        '--run', run, '--profile-output', temp, *flags], env=env, check=True)
        try:
            os.link(Path(temp) / 'codex.toml', target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file():
                raise


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    roles = p.add_subparsers(dest='role', required=True)
    for name in STAGE:
        sub = roles.add_parser(name, allow_abbrev=False)
        sub.add_argument('run', type=Path, help='Stage output root, not a planner subdirectory')
        if name == 'demo':
            sub.add_argument('--extract-demo-from', type=Path, help='Legacy preset: publish only the demonstration object as runs/scene_launch/<id>/demo.json')
        if name in ('demo', 'capture'):
            sub.add_argument('--public', required=True, type=Path)
        if name in ('reconstruction', 'task_development'):
            sub.add_argument('--input', required=True, type=Path)
        if name == 'task_development':
            sub.add_argument('--agent-config', required=True, type=Path)
        if name in RECIPIENT:
            sub.add_argument('--resume', type=uuid.UUID, help='Resume this exact isolated chat in this run')
    head, sep, tail = argv, False, []
    if '--' in argv:
        index = argv.index('--')
        head, sep, tail = argv[:index], True, argv[index + 1:]
    args = p.parse_args(head)
    if sep and args.role not in ('demo', 'evaluation'):
        p.error('Only trusted hosts accept native deployment arguments after --')
    if args.role in ('demo', 'evaluation') and not tail:
        p.error('Supply the explicit host deployment arguments after --')
    owned_flag = {'evaluation': '--output', 'demo': '--public-output'}.get(args.role)
    if any(value.split('=')[0] == owned_flag for value in tail):
        p.error(f'{owned_flag} is already set by the desktop entry')
    if args.role == 'demo' and any(value.split('=')[0] in ('--public', '--managed') for value in tail):
        p.error('Public output and supervision are set by the desktop entry')
    return args, tail


def demo_command(args, run, public, tail, py):
    if args.extract_demo_from:
        if any(arg.split('=')[0] == '--demo-config' for arg in tail):
            raise ValueError('Select either --extract-demo-from or --demo-config')
        target = scoped(ROOT / 'runs/scene_launch' / run.name, 'scene_launch') / 'demo.json'
        settings = json.loads(args.extract_demo_from.read_text())['demonstration']
        if not isinstance(settings, dict):
            raise ValueError('Expected a demonstration settings object')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError('Refusing a linked demo configuration')
        if target.exists():
            if json.loads(target.read_text()) != settings:
                raise ValueError('Existing demo settings differ; use a fresh run')
        else:
            with target.open('x') as stream:
                json.dump(settings, stream, indent=2)
        tail = [*tail, '--demo-config', target]
    return [py, '-B', ROOT / 'roboeden/simulation/tools/scene_service.py',
            'start', run, '--public', public, *tail]


def production_command(args, run, public, message, env_root, py, env):
    role = args.role
    sessions = run / '.codex/sessions'
    if args.resume:
        if not any(sessions.glob(f'*/*/*/rollout-*-{args.resume}.jsonl')):
            raise ValueError('The selected isolated chat does not belong to this run')
    elif any(sessions.glob('*/*/*/rollout-*.jsonl')):
        raise ValueError('This run already has an isolated chat; continue it with --resume or use a fresh run')
    options, mounts = {}, []
    if role == 'capture':
        owner = [py, '-B', TOOLS / 'capture_session.py']
        endpoint = ['--run', run, '--public', public]
        if (run / '.capture-owner.sock').is_socket():
            subprocess.run([*owner, 'call', *endpoint, 'capture_status'], check=True, env=env)
        else:
            subprocess.run([*owner, 'start', *endpoint], check=True, env=env)
        options['capture_socket'] = str(public / 'bridge.sock')
        mounts = ['--public', public]
    else:
        source_stage, name = ('capture', 'recording') if role == 'reconstruction' else ('reconstruction', 'agent_bundle')
        source = (ROOT / args.input).absolute()
        scoped(source.parent, source_stage)
        if source.name != name or source.resolve() != source:
            raise ValueError(f'Select a runs/{source_stage}/<id>/{name} delivery')
        mounts = ['--input', source]
    if role == 'reconstruction':
        deployment, blender, sam = auxiliary(env, env_root)
        options.update(blender_deployment=str(deployment), blender_python=str(blender / 'bin/python'),
                       sam3d_python=str(sam / 'bin/python'))
        mounts += ['--environment', sam, '--environment', blender, '--blender-deployment', deployment]
    if role == 'task_development':
        if (run / 'SUPERVISED-LEAD.md').is_file():
            message += (
                '\n\nYour shell starts in the run directory. Read the Lead prompt at '
                '"$ROBOEDEN_ROOT/roboeden/stages/skill_learning/practice/prompts/lead.md" using the repository-root '
                'environment variable. Keep run outputs in the current directory. '
                'This single assignment is your entire scope.'
            )
            if (run / 'review-policy.json').exists():
                seconds = int(json.loads((run / 'review-policy.json').read_text())['interval_seconds'])
                message += f' Review this Lead and its specialists every {seconds} seconds; record verified outcomes, problems and waiting.'
        mounts += ['--agent-config', args.agent_config]
        message += (
            '\n\nFollow the repository Development Progress Review protocol for this Stage 3 task. '
            'Check verified task or edge outcomes at the user cadence (ten minutes by default), '
            'investigate blockers, try a scoped recovery, and confirm its effect in the original evidence. '
            'Continue eligible work while a dependency is investigated. Read any run-local development-reviews '
            'follow-up and record your action and its result in work.md.'
        )
    install_profile(py, role, run, options, env)
    if env.get("ROBOEDEN_PUBLIC_JOB") == "1" and role != "task_development":
        # The isolated launcher's trace wrapper records the real worker thread.
        packet = run / ("assignment-prompt-" + uuid.uuid4().hex + ".txt")
        packet.write_text(message, encoding="utf-8")
        ref = packet.name
    else:
        ref = subprocess.run([sys.executable, '-B', TRACE, 'handoff', run, RECIPIENT[role]],
                         input=message, text=True, stdout=subprocess.PIPE, check=True).stdout.strip()
    cli = ['codex', 'exec', *(['resume'] if args.resume else []), '--skip-git-repo-check',
           '--dangerously-bypass-approvals-and-sandbox', *([str(args.resume)] if args.resume else []),
           '--', message + '\n\nHandoff reference: ' + ref]
    return [py, '-B', TOOLS / 'launch_stage.py', '--run', run, *mounts, '--network', role, '--', *cli]


def start(args, tail):
    role = args.role
    run = scoped(args.run, STAGE[role])
    if os.environ.get('ROBOEDEN_STAGE') or os.environ.get('ROBOEDEN_TRACE_RUN'):
        raise ValueError('Desktop entry only; do not nest a stage launcher')
    # Binding is the first operational step, including for the trusted roles.
    if not os.getenv('ROBOEDEN_PUBLIC_JOB') or role == 'task_development':
        subprocess.run([sys.executable, '-B', TRACE, 'bind', run], check=True)
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'LD_LIBRARY_PATH', 'PYTHONHOME'):
        env.pop(key, None)
    env['PYTHONNOUSERSITE'] = '1'
    if env.get('ROBOEDEN_PUBLIC_JOB'):
        # Only the trusted preflight uses this checkout; stage_command builds its own allowlist.
        env['PYTHONPATH'] = os.pathsep.join(map(str, [ROOT, *sorted(ROOT.glob('runtime/libraries/*/src'))]))
    env_root = environment(env, 'ROBOEDEN_ENV_ROOT', Path.home() / '.local/share/roboeden/envs')
    py = environment(env, 'ROBOEDEN_ENV', env_root / 'roboeden-main') / 'bin/python'
    if not py.is_file():
        raise ValueError(f'Missing main interpreter: {py}; configure ROBOEDEN_ENV')
    public = scoped(args.public, 'capture_public') if hasattr(args, 'public') else None
    if role == 'demo':
        command = demo_command(args, run, public, tail, py)
    elif role == 'evaluation':
        command = [py, '-B', '-m', 'roboeden.stages.deployment.host',
                   '--online-skill-repair', *tail, '--output', run]
    else:
        message = sys.stdin.read()
        if not message.strip():
            raise ValueError('Pass the original prompt (planner: user task only) on stdin')
        if role == 'planner':
            command = [py, '-B', '-m', 'roboeden_runtime.hosting.planner', '--agent-generated',
                       run / 'agent_generated', '--host-info', run / 'host/host.json',
                       '--output', run / 'task', '--instruction', message.rstrip('\n')]
        else:
            command = production_command(args, run, public, message, env_root, py, env)
    print(f'[{role}] Starting {run.name}', file=sys.stderr, flush=True)
    os.execve(py, list(map(str, command)), env)


if __name__ == '__main__':
    os.chdir(ROOT)
    try:
        start(*arguments(sys.argv[1:]))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        # A launch command can contain a prompt; do not dump argv on failure.
        sys.exit(f'Startup failed: {exc}' if not isinstance(exc, subprocess.CalledProcessError)
                 else f'Startup prerequisite exited with status {exc.returncode}; see its diagnostic above.')
