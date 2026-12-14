"""Scene reconstruction -> named RGB views and grounded task design."""
import argparse
import re
import shutil
from tempfile import TemporaryDirectory
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from types import SimpleNamespace

from .imagination import imagined_scene
from .requests import build_imagination_prompt, build_joint_prompt
from roboeden.stages.task_imagination.reporting.design_index import render_index
from roboeden.stages.task_imagination.infra.artifacts import digest, write_json
from roboeden.stages.task_imagination.infra.run_record import invocation
from roboeden.stages.task_imagination.reporting.graphs import render_graphs
from roboeden.stages.task_imagination.infra.model_config import add_model_options, load_models
from roboeden.stages.task_imagination.infra.model_request import read_visuals, recorded_settings, request_json, visual_identity
from .observation import read_packet
from .reconstruction import file_hash, prepare
from .validation import adapt_joint_response, validate_joint_records


def cached_request(role, prompt, image, folder, args, tokens):
    if args.reuse_only and not (folder / 'response.json').exists():
        raise ValueError('Missing cached response under --reuse-only')
    return request_json(prompt, image, folder, max_tokens=tokens, timeout=args.timeout, **args.models[role])


def validate_questions(response):
    if (not isinstance(response, dict) or set(response) != {'questions'}
            or not isinstance(response['questions'], list)):
        raise ValueError('Clarification must return a questions array and no task list')
    seen = set()
    for question in response['questions']:
        if not isinstance(question, dict) or set(question) != {'id', 'question', 'affected_tasks'}:
            raise ValueError('Each feasibility question requires id, question and affected_tasks')
        identifier, text, affected = question['id'], question['question'], question['affected_tasks']
        if not isinstance(identifier, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', identifier) or identifier in seen:
            raise ValueError('Feasibility question IDs must be unique snake_case')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Feasibility question must contain text')
        if not isinstance(affected, list) or not affected or any(
            not isinstance(task, str) or not task.strip() for task in affected
        ):
            raise ValueError('Feasibility question must identify affected candidate goals')
        seen.add(identifier)
    return response['questions']


def prepare_imagination(folders, args):
    def clarify(folder):
        views, status, config = read_packet(folder)
        prompt = build_imagination_prompt(status, config, clarify=True)
        response = cached_request('clarification', prompt, views, args.output / 'clarification' / folder.name,
                                  args, args.imagination_tokens)
        return folder.name, validate_questions(response)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        questions = dict(pool.map(clarify, folders))
    write_json(args.output / 'clarification_questions.json', questions)
    requested = {scene: {item['id'] for item in items} for scene, items in questions.items() if items}
    if requested and args.imagination_answers is None:
        write_json(args.output / 'clarification_status.json', {'status': 'awaiting_answers'})
        return None
    answers = json.loads(args.imagination_answers.read_text()) if args.imagination_answers else {}
    if not isinstance(answers, dict) or set(answers) != requested.keys():
        raise ValueError('Answers must match exactly the scenes with feasibility questions')
    for scene, identifiers in requested.items():
        values = answers[scene]
        if not isinstance(values, dict) or set(values) != identifiers or any(
            not isinstance(answer, str) or not answer.strip() for answer in values.values()
        ):
            raise ValueError(f'Answer every question ID for {scene}; use "unknown" if needed')
    write_json(args.output / 'clarification_status.json', {'status': 'ready'})
    return {
        scene: [{**item, 'answer': answers[scene][item['id']]} for item in items]
        for scene, items in questions.items()
    }


def summarize(records, validation, errors, scenes):
    valid = {(sid, t['task']) for sid, report in validation.items()
             if not any(not i.get('task') for i in report.get('issues', []))
             for t in report['tasks'] if t['valid']}
    complete = [r for r in records if (r['scene_id'], r['task']['name']) in valid
                and r['decomposition']['feasible'] is True
                and any(p.get('complete', 'required_initial_facts' in r['decomposition']) is True for p in r['decomposition']['paths'])]
    return {'scenes_requested': len(scenes), 'tasks_imagined': sum(len(s['tasks']) for s in scenes),
            'tasks_generated': len(records), 'tasks_valid_complete': len(complete),
            'tasks_without_generated_sequences': sum(len(s['tasks']) for s in scenes) - len(records),
            'tasks_blocked_by_scene_issues': sum(len(r['tasks']) for r in validation.values()
                if any(not i.get('task') for i in r.get('issues', []))),
            'tasks_invalid': sum(not t['valid'] for report in validation.values() for t in report['tasks']),
            'tasks_infeasible': sum(r['decomposition']['feasible'] is False for r in records),
            'errors': errors, 'complete': not errors and bool(validation) and all(r['valid'] for r in validation.values()),
            'physical_execution_verified': False, 'outcome_expansion': False, 'graph_completion': False,
            'derived_receptacles': sum(1 for scene in scenes for entity in scene.get('entities', [])
                for region in entity.get('asset_regions', []) if region.get('source') == 'image_and_config_inference')}


def main(argv=None, *, operator_report=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', '--bundle', dest='bundle', required=True, type=Path, help='reconstruction agent bundle directory')
    p.add_argument('--agent-config', required=True, type=Path, help='Matching Stage 3 runtime configuration')
    p.add_argument('--prepare-only', action='store_true', help='Prepare the exact initial inputs without a model call')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--scene', help='Output label; defaults to the reconstruction delivery name')
    add_model_options(p)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--max-tokens', type=int, default=49152)
    p.add_argument('--imagination-tokens', type=int, default=16384)
    p.add_argument('--timeout', type=float, default=900)
    p.add_argument('--stage', choices=('imagine', 'all'), default='all')
    p.add_argument('--clarify-imagination', action='store_true',
                   help='Collect all feasibility questions before generating the task list')
    p.add_argument('--imagination-answers', type=Path, help='JSON answers keyed by scene and question ID')
    p.add_argument('--reuse-only', action='store_true')
    p.add_argument('--planning-mode', choices=('evidence', 'development'), default='evidence')
    p.add_argument('--prompt-mode', choices=('simulator',), default='simulator', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.models = load_models(args.model_config, model=args.model, reasoning_effort=args.reasoning_effort)
    args.closed_entity_registry = False
    if args.imagination_answers and not args.clarify_imagination:
        p.error('--imagination-answers requires --clarify-imagination')
    if not 1 <= args.workers <= 5:
        p.error('--workers must be between 1 and 5')
    bundle = args.bundle.resolve(strict=True)
    sid = args.scene or (bundle.parent.name if bundle.name == 'agent_bundle' else bundle.name)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', sid):
        p.error('Choose a simple --scene output label')
    if (args.output / 'scene_record.json').exists():
        p.error('Archived experiment version; choose a new output directory')
    if (args.output / 'tasks.json').exists():
        if not args.reuse_only or args.prepare_only:
            p.error('Prior task catalog retained; rerun in a new output directory')
        # An offline replay must not replace even a failed or incompatible source catalog.
        with TemporaryDirectory(prefix='roboeden-replay-') as tmp:
            destination = Path(tmp) / 'design'
            shutil.copytree(args.output, destination)
            args.output = destination
            return _run(args, p, bundle, sid, operator_report)
    # Preflight before creating any files in an unrelated existing directory.
    if args.output.exists() and any(p.name != "invocations" for p in args.output.iterdir()) and not (args.output / 'observations' / sid).is_dir():
        p.error('Choose a new design directory or resume the same prepared scene')
    with invocation(args.output / 'invocations', scene_id=sid, stage=args.stage, prepare_only=args.prepare_only,
                    reuse_only=args.reuse_only, bundle=str(bundle), agent_config=str(args.agent_config.resolve()),
                    models=args.models) as record:
        code = _run(args, p, bundle, sid, operator_report)
        record.update(exit_code=code, status='failed' if code else 'completed')
        return code


def _run(args, p, bundle, sid, operator_report):
    args.observations = args.output / 'observations'
    folders = [args.observations / sid]
    manifest = args.output / "manifest.json"
    if (args.output / "grounding").exists() or (manifest.is_file() and
            "task_grounding" in json.loads(manifest.read_text()).get("workflow", [])):
        p.error("Archived two-pass run; choose a new output directory")
    source = prepare(bundle, args.agent_config, folders[0], reuse_only=args.reuse_only)
    if args.prepare_only:
        print('PREPARED', folders[0], flush=True)
        return 0
    active_roles = ["imagination"]
    if args.clarify_imagination:
        active_roles.append("clarification")
    if args.stage == "all":
        active_roles.append("joint_generation")
    # Refuse before replacing a prior catalog or manifest, including a partial run.
    for role in active_roles:
        receipt = args.output / role / sid / "response.json"
        if receipt.is_file() and recorded_settings(json.loads(receipt.read_text())) != args.models[role]:
            p.error(f"Model settings for {role} changed; choose a new output directory")
    confirmations = {}
    if args.clarify_imagination:
        confirmations = prepare_imagination(folders, args)
        if confirmations is None:
            print('AWAITING_FEASIBILITY_ANSWERS', args.output / 'clarification_questions.json', flush=True)
            return 0
    scenes, records, responses, validation, errors, inputs = [], [], {}, {}, [], []
    def process(folder):
        sid = folder.name
        views, status, config = read_packet(folder)
        input_record = {'scene_id': sid, **visual_identity(read_visuals(views)),
                        'image_sha256': file_hash(folder / 'agentview.png'),
                        'robot_status_sha256': digest(status), 'scene_config_sha256': digest(config)}
        write_json(args.output / 'inputs' / sid / 'scene_config.json', config)
        prompt = build_imagination_prompt(status, config, confirmations=confirmations.get(sid))
        tasks = cached_request('imagination', prompt, views, args.output / 'imagination' / sid,
                               args, args.imagination_tokens)
        imagined = imagined_scene(tasks, config)
        scene = {'scene_id': sid, **imagined, 'robot_status': status}
        write_json(args.output / 'imagination' / sid / 'tasks.json', scene)
        print('IMAGINED', sid, len(scene['tasks']), flush=True)
        if args.stage == 'imagine' or not scene['tasks']:
            return scene, input_record, [], None, None, None
        try:
            prompt = build_joint_prompt(sid, scene['tasks'], config, status,
                                        planning_mode=args.planning_mode)
            response = cached_request('joint_generation', prompt, views, args.output / 'joint_generation' / sid,
                                      args, args.max_tokens)
            current = adapt_joint_response(sid, scene['tasks'], scene['entities'], response)
            report = validate_joint_records(current, response, scene['entities'])
            print('VALIDATED', sid, report['valid'], flush=True)
            return scene, input_record, current, response, report, None
        except Exception as exc:
            return scene, input_record, [], None, None, error_detail(exc)

    def error_detail(exc):
        return str(exc) if isinstance(exc, (ValueError, KeyError, TypeError, FileNotFoundError)) else type(exc).__name__

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(process, folder): folder.name for folder in folders}
        for future in as_completed(jobs):
            sid = jobs[future]
            try:
                scene, input_record, current, response, report, error = future.result()
                scenes.append(scene)
                inputs.append(input_record)
                records.extend(current)
                if report is not None:
                    validation[sid] = report
                    responses[sid] = response
                if error:
                    errors.append({'scene_id': sid, 'error': error})
                    print('ERROR', sid, error, flush=True)
            except Exception as exc:
                errors.append({'scene_id': sid, 'error': error_detail(exc)})
                print('ERROR', sid, error_detail(exc), flush=True)
            write_json(args.output / 'tasks.json', sorted(scenes, key=lambda s: s['scene_id']))
            write_json(args.output / 'decompositions.json', records)
            write_json(args.output / 'validation.json', validation)
            write_json(args.output / 'errors.json', errors)
    scenes.sort(key=lambda s: s['scene_id'])
    workflow = ['reconstruction_projection', 'instruction_generation', 'joint_sequence', 'validation', 'region_graph']
    if args.stage == 'imagine':
        workflow = workflow[:workflow.index('joint_sequence')]
    if args.clarify_imagination:
        workflow.insert(1, 'feasibility_clarification')
    write_json(args.output / 'manifest.json', {'sequence_observation': 'imagine_packet', 'models': {r: args.models[r] for r in active_roles}, 'scene_sha256': source['scene_sha256'], 'agent_config_sha256': source['agent_config_sha256'], 'inputs': inputs, 'max_tokens': args.max_tokens, 'imagination_tokens': args.imagination_tokens, 'workers': args.workers, 'workflow': workflow, 'prompt_mode': args.prompt_mode, 'planning_mode': args.planning_mode, 'allow_derived_receptacles': False, 'simulator_asset_info_used': args.prompt_mode == 'simulator', 'semantic_repair': False, 'closed_entity_registry': args.closed_entity_registry})
    summary = summarize(records, validation, errors, scenes)
    summary['scenes_requested'] = len(folders)
    summary['requested_stage'] = args.stage
    if args.stage == 'imagine':
        summary['complete'] = not errors and len(scenes) == len(folders)
    write_json(args.output / 'summary.json', summary)
    if args.stage == 'all':
        render_validation = deepcopy(validation)
        # Global shared-model/alignment failures also block graph acceptance.
        for report in render_validation.values():
            if any(not issue.get('task') for issue in report.get('issues', [])):
                for task in report['tasks']:
                    task['valid'] = False
        graphs = render_graphs(records, [s for s in scenes if s['scene_id'] in validation], responses, render_validation, SimpleNamespace(output=args.output, images=args.observations), report_kind="design")
        if operator_report and not errors:
            from roboeden.stages.task_imagination.reporting.operator_report import write_report
            write_report(graphs, args.output, development=args.planning_mode == 'development')
        summary['graphs'] = [{'scene_id': g['scene_id'], **g['region_graph']['stats']} for g in graphs]
        write_json(args.output / 'summary.json', summary)
    render_index(summary, scenes, records, validation, args)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
