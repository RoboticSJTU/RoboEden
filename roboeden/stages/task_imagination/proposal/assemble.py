"""Assemble whole-scene task-design results without model calls or generation caches.

Repeated --run arguments are ordered: the last run requesting a scene wins,
including failures. Task paths are never spliced across runs. Selected scenes
are revalidated against their retained response and current observation hashes.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from .entities import allowed_ids
from .observation import names, read_packet, sequence_entities
from roboeden.stages.task_imagination.infra.model_request import check_tool_receipt, materialize_response, matches_request, read_visuals, recorded_settings, visual_identity
from .imagination import imagined_scene
from .generate import summarize
from roboeden.stages.task_imagination.reporting.design_index import render_index
from .derived_receptacles import augment_entities_with_derived_receptacles
from .assumptions import attach_development_assumptions
from roboeden.stages.task_imagination.infra.artifacts import digest, write_json
from roboeden.stages.task_imagination.reporting.graphs import render_graphs
from .validation import adapt_joint_response, validate_joint_records
from roboeden.stages.task_imagination.reporting.operator_report import write_report


def validate_legacy_imagination(value, scene_config=None):
    """Read a historical single-pass response for offline assembly only."""
    if scene_config is not None:
        if not isinstance(value, list):
            raise ValueError("Historical simulator imagination requires a task array")
        # Old retained runs have a full entity registry; newly generated runs never do.
        entities = sequence_entities(scene_config) if "objects" in scene_config else deepcopy(scene_config["entities"])
        value = {"entities": entities, "tasks": value}
    if not isinstance(value, dict) or not isinstance(value.get('entities'), list) or not isinstance(value.get('tasks'), list):
        raise ValueError('Imagination requires entities and tasks arrays')
    names = [e['name'] for e in value['entities']]
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError('Invalid or duplicated visual entity IDs')
    valid_refs = ({obj['name'] for obj in scene_config['objects']}
                  if scene_config is not None and 'objects' in scene_config else allowed_ids(value['entities']))
    seen = set()
    for task in value['tasks']:
        if not isinstance(task.get('name'), str) or not task['name'] or task['name'] in seen:
            raise ValueError('Invalid or duplicated task identity')
        seen.add(task['name'])
        if not isinstance(task.get('description'), str) or not task['description'].strip():
            raise ValueError('Task requires a description')
        if not isinstance(task.get('relevant_objects'), list) or not set(task['relevant_objects']) <= valid_refs:
            raise ValueError('Task references unknown visual entity IDs')
    return value


def archived_two_pass_scene(instructions, annotations, config):
    """Replay immutable historical evidence only; never issue an annotation request."""
    if not isinstance(annotations, list) or not isinstance(instructions, list):
        raise ValueError("Expected archived task arrays")
    by_name = {}
    for row in annotations:
        if not isinstance(row, dict) or set(row) != {"name", "relevant_objects", "relevant_predicates"}:
            raise ValueError("Invalid archived annotation")
        names(row["relevant_predicates"], allow_empty=True)
        by_name[row["name"]] = row
    if len(by_name) != len(annotations) or len(instructions) != len(annotations):
        raise ValueError("Archived annotation count mismatch")
    tasks = []
    for row in instructions:
        if not isinstance(row, dict) or set(row) != {"name", "instruction"} or row["name"] not in by_name:
            raise ValueError("Invalid archived instruction")
        tasks.append({**row, "relevant_objects": by_name[row["name"]]["relevant_objects"]})
    scene = imagined_scene(tasks, config)
    scene["tasks"] = [{**task, **by_name[task["name"]]} for task in tasks]
    return scene


def load(path, fallback):
    """Read an optional run artifact, retaining unavailable stages as failures."""
    return json.loads(path.read_text()) if path.exists() else fallback


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_raw_adaptation(scene, records, imagined, response, planning_mode="evidence"):
    """Reject source data drift from raw imagination and joint model outputs."""
    for field in ('tasks', 'entities'):
        if scene.get(field) != imagined.get(field):
            raise ValueError(f'Retained scene {field} differ from raw imagination response')
    expected = adapt_joint_response(scene['scene_id'], scene['tasks'], scene['entities'], response)
    if planning_mode == 'development' and 'initial_state' not in response:
        expected = attach_development_assumptions(expected, response)
    if records != expected:
        raise ValueError('Retained decompositions differ from deterministic raw joint response adaptation')


def assemble(runs, observations, output):
    """Assemble latest requested whole scenes; return their summary."""
    output, observations = Path(output).resolve(), Path(observations).resolve()
    if output.exists():
        raise ValueError('Assembly output must be a new directory')
    selected, source_runs = {}, []
    for run in map(lambda p: Path(p).resolve(), runs):
        manifest = load(run / 'manifest.json', {})
        tasks = load(run / 'tasks.json', [])
        records = load(run / 'decompositions.json', [])
        validation = load(run / 'validation.json', {})
        errors = load(run / 'errors.json', [])
        identifiers = {s['scene_id'] for s in tasks} | {i['scene_id'] for i in manifest.get('inputs', [])} | {e['scene_id'] for e in errors}
        if not identifiers:
            raise ValueError(f'Run has no requested scene evidence: {run}')
        hashes = {name: sha(run / name) for name in ('manifest.json', 'tasks.json', 'decompositions.json', 'validation.json', 'errors.json') if (run / name).exists()}
        source_runs.append({'path': str(run), 'artifact_sha256': hashes, 'scenes': sorted(identifiers)})
        for sid in identifiers:
            if Path(sid).name != sid or sid in ('.', '..'):
                raise ValueError('Unsafe scene identifier')
            selected[sid] = {'run': run, 'scene': next((s for s in tasks if s['scene_id'] == sid), None),
                             'records': [r for r in records if r['scene_id'] == sid],
                             'validation': validation.get(sid), 'manifest': manifest,
                             'errors': [e for e in errors if e['scene_id'] == sid],
                             'input': next((i for i in manifest.get('inputs', []) if i['scene_id'] == sid), None)}
    output.mkdir(parents=True)
    scenes, records, reports, responses, errors, sources = [], [], {}, {}, [], []
    for sid, entry in sorted(selected.items()):
        run = entry['run']
        scene = entry['scene'] or {'scene_id': sid, 'tasks': [], 'entities': []}
        scenes.append(scene)
        records.extend(entry['records'])
        errors.extend(entry['errors'])
        artifact_hashes = {}
        two_pass = "task_grounding" in entry["manifest"].get("workflow", [])
        stages = ("imagination", "grounding", "joint_generation") if two_pass else ("imagination", "joint_generation")
        for stage in stages:
            source = run / stage / sid
            if source.exists():
                destination = output / stage / sid
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, destination)
                artifact_hashes.update({str(p.relative_to(run)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()})
        provenance = {'scene_id': sid, 'source_run': str(run), 'input': entry['input'],
                      'request_artifact_sha256': artifact_hashes,
                      'original_validation': entry['validation'], 'selection': 'latest requesting run; entire scene retained'}
        sources.append(provenance)
        try:
            image, status_path = observations / sid / 'agentview.png', observations / sid / 'robot_status.json'
            actual = {'scene_id': sid, 'image_sha256': sha(image), 'robot_status_sha256': digest(json.loads(status_path.read_text()))}
            visual_key = {'image_sha256': actual['image_sha256']}
            sequence_key = visual_key
            if 'views' in (entry['input'] or {}):
                views, _, _ = read_packet(observations / sid, allow_legacy=True)
                visual_key = visual_identity(read_visuals(views))
                actual.update(visual_key)
                # Archived sequence requests used only the initial views.
                sequence_key = (visual_key if entry['manifest'].get('sequence_observation') == 'imagine_packet'
                                else visual_identity(read_visuals([v for v in views if v.state == "initial"])))
            config = None
            if entry['manifest'].get('prompt_mode') == 'simulator':
                config = load(observations / sid / 'scene_config.json', {})
                actual['scene_config_sha256'] = digest(config)
                if config != load(run / 'inputs' / sid / 'scene_config.json', None):
                    raise ValueError('Retained simulator input differs from observations')
                write_json(output / 'inputs' / sid / 'scene_config.json', config)
            provenance['observed_input'] = actual
            if entry['input'] != actual:
                raise ValueError('Observation hashes do not match selected run manifest (or manifest input missing)')
            if not entry['scene']:
                raise ValueError('Selected run did not produce scene imagination')
            for stage in stages:
                for name in ('prompt.json', 'response.raw.txt', 'response.json', 'response_metadata.json'):
                    if not (output / stage / sid / name).is_file():
                        raise ValueError(f'Missing retained model evidence: {stage}/{sid}/{name}')
            response = None
            imagined = None
            for stage in stages:
                folder = output / stage / sid
                saved = load(folder / 'response.json', {})
                raw = json.loads((folder / 'response.raw.txt').read_text())
                prompt = load(folder / 'prompt.json', {})
                if saved.get('result') != materialize_response(prompt, raw, saved):
                    raise ValueError(f'{stage} parsed response differs from retained raw output')
                prompt = load(folder / 'prompt.json', {})
                tokens = entry['manifest'].get('imagination_tokens' if stage != 'joint_generation' else 'max_tokens')
                if 'models' in entry['manifest']:
                    settings = entry['manifest']['models'][stage]
                    matches = matches_request(saved, prompt, sequence_key if stage == "joint_generation" else visual_key, max_tokens=tokens, **settings)
                    if recorded_settings(saved) != settings:
                        raise ValueError(f'{stage} model settings differ from manifest')
                else:
                    # Historical requests did not bind an explicit reasoning effort.
                    fingerprint = digest({'prompt': prompt, **visual_key, 'model': entry['manifest'].get('model'),
                                          'max_tokens': tokens, 'temperature': 0.2})
                    matches = saved.get('input_sha256') == fingerprint
                if not matches:
                    raise ValueError(f'{stage} request fingerprint differs from manifest and observation')
                check_tool_receipt(prompt, saved["result"], saved)
                if stage == 'joint_generation':
                    response = saved['result']
                elif stage == 'grounding':
                    if prompt.get('instructions_sha256') != digest(instructions):
                        raise ValueError('Grounding was requested for different instructions')
                    imagined = archived_two_pass_scene(instructions, saved['result'], config)
                elif two_pass:
                    instructions = saved['result']
                elif 'instruction_generation' in entry['manifest'].get('workflow', []):
                    imagined = imagined_scene(saved['result'], config)
                else:
                    imagined = validate_legacy_imagination(saved['result'], config)
            if entry['manifest'].get('allow_derived_receptacles'):
                imagined['entities'] = augment_entities_with_derived_receptacles(imagined['entities'], response)
            verify_raw_adaptation(scene, entry['records'], imagined, response, entry['manifest'].get('planning_mode', 'evidence'))
            report = validate_joint_records(entry['records'], response, scene['entities'])
            reports[sid], responses[sid] = report, response
            provenance['revalidated'] = True
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            errors.append({'scene_id': sid, 'error': str(exc), 'stage': 'assembly_validation'})
            reports[sid] = {'scene_id': sid, 'valid': False, 'issues': [{'error': str(exc)}], 'tasks': []}
            provenance['revalidated'] = False
    modes = {e['manifest'].get('prompt_mode', 'image_only') for e in selected.values()}
    prompt_mode = next(iter(modes)) if len(modes) == 1 else 'mixed'
    planning_modes = {e['manifest'].get('planning_mode', 'evidence') for e in selected.values()}
    planning_mode = next(iter(planning_modes)) if len(planning_modes) == 1 else 'mixed'
    manifest = {'prompt_mode': prompt_mode, 'planning_mode': planning_mode, 'created_at': datetime.now(timezone.utc).isoformat(), 'workflow': ['whole_scene_assembly', 'revalidation', 'region_graph', 'operator_priority'],
                'model_calls': 0, 'generation_cache_writes': False,
                'note': 'Request artifacts are exact retained copies, not new generation caches. Later runs override entire scenes, including failures.',
                'source_runs': source_runs, 'selected_scenes': sources,
                'inputs': [s['input'] for s in sources if s['input'] is not None]}
    for name, value in [('tasks', scenes), ('decompositions', records), ('validation', reports), ('errors', errors), ('assembly_manifest', manifest), ('manifest', manifest)]:
        write_json(output / f'{name}.json', value)
    render_validation = deepcopy(reports)
    for report in render_validation.values():
        if any(not issue.get('task') for issue in report.get('issues', [])):
            for task in report['tasks']:
                task['valid'] = False
    graphs = render_graphs(records, [s for s in scenes if s['scene_id'] in responses], responses, render_validation,
                           SimpleNamespace(output=output, images=observations), report_kind="assembly",
                           development=planning_mode == "development")
    priorities = write_report(graphs, output, development=planning_mode == "development")
    if planning_mode == 'development':
        assumptions = [{'scene_id': r['scene_id'], 'task': r['task']['name'],
            'execution_assumptions': r['decomposition'].get('execution_assumptions', []),
            'known_conflicts': r['decomposition'].get('known_conflicts', [])} for r in records]
        write_json(output / 'execution_assumptions.json', assumptions)
    summary = summarize(records, reports, errors, scenes)
    summary['planning_mode'] = planning_mode
    summary['graphs'] = [{'scene_id': g['scene_id'], **g['region_graph']['stats']} for g in graphs]
    summary['operator_priority'] = priorities['stats']
    summary['assembly'] = True
    write_json(output / 'summary.json', summary)
    render_index(summary, scenes, records, reports, SimpleNamespace(output=output, observations=observations, prompt_mode=prompt_mode, planning_mode=planning_mode))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True, type=Path)
    parser.add_argument('--observations', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summary = assemble(args.run, args.observations, args.output)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
