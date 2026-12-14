"""Build and render scene state graphs from verified task paths."""

import base64
import json
from .views import render_view

from roboeden.stages.task_imagination.task_graph.build import build_region_graph, build_scene_graph
from roboeden.stages.task_imagination.proposal.handoff import write_handoff
from roboeden.stages.task_imagination.proposal.sequence_contract import structurally_matching_paths
from roboeden.stages.task_imagination.infra.artifacts import write_json
from roboeden.stages.task_imagination.task_graph.verify_paths import verify_records


def render_graphs(records, scenes, responses, final_validation, args, *, report_kind="review", development=False):
    reports = {(r['scene_id'], r['task']): r for r in verify_records(records)}
    audit_path = args.output / 'semantic_audit' / 'outcome_sample.json'
    semantic_issues = json.loads(audit_path.read_text()).get('actual_issues', []) if audit_path.exists() else []
    payload = []
    for source in scenes:
        scene_id = source['scene_id']
        candidates = [r for r in records if r['scene_id'] == scene_id]
        # A failed path is evidence to inspect, never an executable graph prefix
        # silently presented as a verified complete task.
        accepted_tasks = {task['task'] for task in final_validation[scene_id]['tasks'] if task['valid']}
        usable = [r for r in candidates if r['task']['name'] in accepted_tasks]
        if not usable:
            continue
        graph = build_scene_graph(usable, {r['task']['name']: reports[(scene_id, r['task']['name'])] for r in usable})
        if 'initial_state' in responses[scene_id]:
            graph['structurally_matching_paths'] = structurally_matching_paths(responses[scene_id])
            graph['initial_state'] = responses[scene_id]['initial_state']
            graph['equivalent_task_groups'] = responses[scene_id]['equivalent_task_groups']
        graph['region_graph'] = build_region_graph(graph)
        graph['merged_graph'] = graph['region_graph']
        graph['image'] = 'data:image/png;base64,' + base64.b64encode(
            (args.images / scene_id / 'agentview.png').read_bytes()).decode()
        graph['unification'] = {'canonical_predicates': responses[scene_id]['predicates'],
                                'mappings': [], 'notes': ['Joint generation declares a shared vocabulary; no post-hoc predicate mapping was applied.']}
        graph['prompt'] = json.loads((args.output / 'joint_generation' / scene_id / 'prompt.json').read_text())
        review_ids = [step['outcome_review']['shared_job_fingerprint'] for record in usable
                      for path in record['decomposition']['paths'] for step in path['atomic_steps']
                      if step.get('outcome_review')]
        if review_ids:
            graph['outcome_prompt'] = json.loads((args.output / 'outcome_reviews' / review_ids[0] / 'prompt.json').read_text())
            graph['outcome_prompt_example'] = review_ids[0]
        graph['joint_generation'] = {'validation': final_validation[scene_id],
                                    'excluded_invalid_tasks': [r['task']['name'] for r in candidates if r not in usable]}
        for task in graph['tasks']:
            steps = [step for path in task['paths'] for step in path['atomic_steps']]
            errors = sum(bool(step.get('outcome_review_error')) for step in steps)
            limited = sum(bool(step.get('outcome_review', {}).get('vocabulary_limited')) for step in steps)
            if errors or limited:
                task['assessment'] += f' [Outcome review: {errors} errors, {limited} vocabulary-limited items. See the index.]'
            found = [item for item in semantic_issues if item['scene'] == scene_id and item['task'] == task['name']]
            if found:
                task['assessment'] += f' [Offline semantic review: {len(found)} verbal negatives not expressed by the formula. Original result retained; see the index.]'
        payload.append(graph)
    failed_scenes = sum(not report['valid'] for report in final_validation.values())
    failed_reviews = sum(bool(step.get('outcome_review_error')) for record in records
                         for path in record['decomposition']['paths'] for step in path['atomic_steps'])
    limited_reviews = sum(bool(step.get('outcome_review', {}).get('vocabulary_limited')) for record in records
                          for path in record['decomposition']['paths'] for step in path['atomic_steps'])
    excluded_count = sum(len(scene['joint_generation']['excluded_invalid_tasks']) for scene in payload)
    page = render_view("unified_states.html", scenes=payload, report_kind=report_kind, development=development,
                       failed_scenes=failed_scenes, excluded_count=excluded_count, failed_reviews=failed_reviews,
                       limited_reviews=limited_reviews, semantic_count=len(semantic_issues))
    (args.output / 'report.html').write_text(page)
    graphs = [{k: v for k, v in scene.items() if k not in ('image', 'prompt')} for scene in payload]
    write_json(args.output / 'state_graphs.json', graphs)
    write_handoff(args.output / 'handoff', graphs, scenes, records)
    return graphs
