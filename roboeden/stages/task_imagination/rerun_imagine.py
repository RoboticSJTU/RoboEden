"""Run fresh Imagine experiments into independent, hash-verifiable version directories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from roboeden.stages.task_imagination.infra.model_config import CONFIG
from roboeden.stages.task_imagination.infra.run_record import save
from roboeden.stages.task_imagination.infra.transcript import utc_now

ROOT = Path(__file__).resolve().parents[3]


def checksums(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file() and p != folder / 'sha256.json'}


def verify_transcript(folder, sid):
    request = folder / 'imagination' / sid
    load = lambda name: json.loads((request / name).read_text())
    events = [json.loads(line) for line in (request / 'conversation.jsonl').read_text().splitlines()]
    if events[0]['event'] != 'request_started' or events[-1]['event'] != 'request_completed':
        raise ValueError('Incomplete request journal')
    prompt, response = load('prompt.json'), load('response.json')
    system, = [r['text'] for r in events if r['event'] == 'system']
    content, = [r['content'] for r in events if r['event'] == 'user']
    if system != prompt['system'] or content[-1]['text'] != prompt['user']:
        raise ValueError('Transcript input differs from rendered prompt')
    for part in content:
        if 'file' in part and hashlib.sha256((request / part['file']).read_bytes()).hexdigest() != part['sha256']:
            raise ValueError('Transcript image mismatch')
    final = [r['text'] for r in events if r['event'] == 'assistant'][-1]
    if final != (request / 'response.raw.txt').read_text() or json.loads(final) != response['result']:
        raise ValueError('Transcript differs from raw response')
    calls = [r for r in events if r['event'] == 'tool_call']
    results = [r for r in events if r['event'] == 'tool_result']
    if (not calls or sorted(r['id'] for r in calls) != sorted(r['id'] for r in results)
            or not all('arguments' in r for r in calls)
            or not all(r.get('result') is not None or r.get('error') for r in results)):
        raise ValueError('Incomplete MCP exchange')
    return dict(model_seconds=response['elapsed_seconds'], tool_calls=len(calls), transcript_verified=True)


def snapshot(path):
    seeds = ('roboeden/stages/task_imagination', 'roboeden/services/prompts', 'roboeden/services/mcps/imagine_inventory', 'roboeden/services/mcps/sequence_check',
             'roboeden/stages/skill_learning/seed/task_planner', 'runtime/libraries/runtime/src/roboeden_runtime')
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as archive:
        for seed in seeds:
            for p in sorted((ROOT / seed).rglob('*')):
                if p.is_file() and p.suffix in {'.py', '.md', '.j2', '.html', '.toml', '.in', '.js', '.css'}:
                    archive.write(p, p.relative_to(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', nargs='+')
    parser.add_argument('--reconstruction-root', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path, default=Path('runs/task_design/experiments'))
    parser.add_argument('--model-config', type=Path, default=CONFIG)
    parser.add_argument('--packets-from', type=Path, help='Prior batch: copy only observations, verify against reconstruction')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    if (len(set(args.scenes)) != len(args.scenes) or not 1 <= args.workers <= 5
            or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', s) for s in args.scenes)):
        parser.error('Expected unique scene IDs and 1-5 workers')
    key = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:10]
    batch = args.archive_root.resolve() / key
    batch.mkdir(parents=True, exist_ok=False)
    print('EXPERIMENT', batch, flush=True)
    started = time.monotonic()
    batch_info = dict(version=key, status='running', started_utc=utc_now(), scenes=args.scenes, workers=args.workers,
                      python=sys.version, interpreter=sys.executable, reconstruction_root=str(args.reconstruction_root.resolve()),
                      packets_from=str(args.packets_from.resolve()) if args.packets_from else None)
    save(batch / 'experiment.json', batch_info)
    try:
        batch_info['git_head'] = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
        snapshot(batch / 'source.zip')
        shutil.copyfile(args.model_config, batch / 'model-policy.toml')

        def scene(sid):
            folder = batch / sid
            folder.mkdir()
            start = time.monotonic()
            delivery = (args.reconstruction_root / sid).resolve()
            cmd = [sys.executable, '-m', 'roboeden.stages.task_imagination.run_roboeden_task_design', '--stage', 'imagine',
                   '--scene', sid, '--input', str(delivery / 'agent_bundle'), '--agent-config', str(delivery / 'agent_config.toml'),
                   '--model-config', str(batch / 'model-policy.toml'), '--output', str(folder)]
            row = dict(scene_id=sid, started_utc=utc_now(), command=cmd, cwd=str(ROOT))
            try:
                if args.packets_from:
                    shutil.copytree(args.packets_from / sid / 'observations' / sid, folder / 'observations' / sid)
                with (batch / (sid + '.log')).open('x') as log:
                    result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                                            stdout=log, stderr=subprocess.STDOUT)
                row['exit_code'] = result.returncode
                if result.returncode:
                    raise ValueError('Generation failed; see retained scene log and errors')
                from roboeden.stages.task_imagination.reporting.imagination import render
                row.update(verify_transcript(folder, sid))
                render(folder)
                rows = json.loads((folder / 'tasks.json').read_text())[0]['tasks']
                row.update(status='completed', tasks=len(rows))
            except Exception as exc:
                row.update(status='failed', error=str(exc))
            finally:
                row.update(ended_utc=utc_now(), elapsed_seconds=round(time.monotonic()-start, 6))
                save(folder / 'scene_record.json', row)
            print(sid, row['status'], row.get('tasks'), flush=True)
            return row

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(scene, args.scenes))
        batch_info.update(status='completed' if all(r['status']=='completed' for r in results) else 'failed',
                          results=results)
    except BaseException as exc:
        batch_info.update(status='failed', error_type=type(exc).__name__)
        raise
    finally:
        batch_info.update(ended_utc=utc_now(), elapsed_seconds=round(time.monotonic()-started, 6))
        save(batch / 'experiment.json', batch_info)
        save(batch / 'sha256.json', checksums(batch))
    return int(batch_info['status'] != 'completed')


if __name__ == '__main__':
    raise SystemExit(main())
