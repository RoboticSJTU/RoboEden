"""Inventory exact operator groups in stable scene and group order."""

from copy import deepcopy
import json


def _key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def build_operator_priorities(scenes):
    """Return exact operator occurrences for the existing inventory report."""
    priorities = []
    seen_scenes = set()
    for scene in sorted(scenes, key=lambda item: _key(item['scene_id'])):
        scene_id = scene['scene_id']
        scene_key = _key(scene_id)
        if scene_key in seen_scenes:
            raise ValueError(f'Duplicate scene_id: {scene_id!r}')
        seen_scenes.add(scene_key)
        graph = scene.get('region_graph', scene.get('merged_graph'))
        if graph is None:
            raise ValueError(f'Scene {scene_id!r} has no region_graph')
        node_ids = {node['id'] for node in graph['nodes']}
        groups = sorted(graph.get('edge_groups', []), key=lambda group: _key(group['id']))
        if len({_key(group['id']) for group in groups}) != len(groups):
            raise ValueError('Duplicate operator group ID within a scene')
        records = []
        for group in groups:
            if group['source'] not in node_ids or group['target'] not in node_ids:
                raise ValueError('Operator group references an unknown region')
            occurrences = group.get('occurrences', [])
            # Edge identity distinguishes repeated task/path occurrences while
            # removing accidental duplicate copies of the same edge record.
            provenance = {}
            for occurrence in occurrences:
                identity = ('edge', _key(occurrence['edge_id'])) if 'edge_id' in occurrence else ('record', _key(occurrence))
                provenance.setdefault(identity, deepcopy(occurrence))
            if not occurrences:
                provenance = {('edge', _key(edge_id)): {'edge_id': edge_id}
                              for edge_id in group.get('edge_ids', [])}
            identifier = _key([scene_id, group['id']])
            records.append({'id': identifier, 'scene_id': scene_id, 'group_id': group['id'],
                            'source': group['source'], 'target': group['target'],
                            'instruction': group.get('instruction', ''),
                            'outcome_category': group.get('outcome_category', 'expected'),
                            'task_ids': sorted(group.get('task_ids', []), key=_key),
                            'occurrences': sorted(provenance.values(), key=_key),
                            'occurrence_count': len(provenance)})
        for candidate in records:
            candidate['covered_operator_ids'] = [candidate['id']]
            candidate['covered_group_count'] = 1
            covered_tasks = set(map(_key, candidate['task_ids']))
            covered_tasks.update(_key(occurrence['task_id']) for occurrence in candidate['occurrences']
                                 if 'task_id' in occurrence)
            candidate['covered_task_count'] = len(covered_tasks)
            candidate['covered_occurrence_count'] = candidate['occurrence_count']
            priorities.append(candidate)
    for rank, priority in enumerate(priorities, 1):
        priority['rank'] = rank
    return {'semantics': 'Exact operator inventory in stable scene and group order.',
            'priorities': priorities, 'coverage_edges': [],
            'stats': {'scenes': len(seen_scenes), 'operator_groups': len(priorities),
                      'occurrences': sum(item['occurrence_count'] for item in priorities),
                      'coverage_edges': 0}}
