"""Set cover of action groups by original, verified complete task paths.

The two MILP objectives
are lexicographic: path count first, then the number of original atomic steps.
This is edge coverage, not coverage of every possible branch combination.
"""

from copy import deepcopy
import json
from roboeden.stages.task_imagination.proposal.handoff import satisfied_paths
from roboeden.stages.task_imagination.proposal.task_text import instruction


def _key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _index(records, label):
    result = {}
    for record in records:
        key = _key(record['id'])
        if key in result:
            raise ValueError(f'Duplicate {label} ID: {record["id"]!r}')
        result[key] = record
    return result


def build_task_path_cover(scenes, decompositions=None, coverage_mode="exact"):
    """Return a nonmutating, JSON-serializable exact task-path selection.

    Malformed graph identities raise ValueError. Valid graph edges lacking any
    eligible complete path remain in the universe and yield ``infeasible``.
    Symbolic verification is required; this does not certify physical execution.
    ``decompositions`` optionally supplies task execution assumptions.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix, vstack

    if coverage_mode != "exact":
        raise ValueError("Development path planning requires exact operator groups")
    scenes = list(scenes)
    candidates, universe, excluded = [], [], []
    seen_scenes = set()
    details = {}
    for item in decompositions or []:
        key = _key([item['scene_id'], item['task']['name']])
        if key in details:
            raise ValueError('Duplicate decomposition scene/task name')
        details[key] = item.get('decomposition', {})
    for scene in sorted(scenes, key=lambda s: _key(s['scene_id'])):
        sid = scene['scene_id']
        if _key(sid) in seen_scenes:
            raise ValueError('Duplicate scene_id')
        seen_scenes.add(_key(sid))
        graph = scene.get('region_graph', scene.get('merged_graph'))
        if graph is None:
            raise ValueError('Scene has no region_graph')
        nodes = _index(graph['nodes'], 'region')
        edges = _index(graph.get('edges', []), 'edge')
        groups = _index(graph.get('edge_groups', []), 'group')
        edge_groups = {}
        local_group_ids = {}
        satisfied = {t['id'] for t in scene.get('tasks', []) if satisfied_paths(t)}
        for gid, group in sorted(groups.items()):
            if _key(group['source']) not in nodes or _key(group['target']) not in nodes:
                raise ValueError('Group references unknown region')
            uid = _key([sid, group['id']])
            active = []
            for eid in group.get('edge_ids', []):
                ek = _key(eid)
                if ek not in edges or ek in edge_groups:
                    raise ValueError('Unknown or multiply assigned group edge')
                edge = edges[ek]
                if (edge['source'], edge['target']) != (group['source'], group['target']):
                    raise ValueError('Group/edge endpoints disagree')
                edge_groups[ek] = uid
                local_group_ids[ek] = group['id']
                if edge['task_id'] not in satisfied:
                    active.append(edge)
            if active or not group.get('edge_ids'):
                universe.append({'id': uid, 'scene_id': sid, 'group_id': group['id'],
                                 'source': group['source'], 'target': group['target'],
                                 'instruction': active[0]['step']['instruction'] if active and satisfied else group.get('instruction', '')})
        if set(edges) != set(edge_groups):
            raise ValueError('Every graph edge must belong to exactly one action group')
        path_edges = {}
        for ek, edge in edges.items():
            if edge.get('outcome_id', 'expected') != 'expected':
                continue
            pk = _key([edge['task_id'], edge['path_id']])
            idx = edge['step']['index']
            if idx in path_edges.setdefault(pk, {}):
                raise ValueError('Duplicate expected edge for task/path/step')
            path_edges[pk][idx] = edge
        tasks = _index(scene.get('tasks', []), 'task')
        for task in sorted(tasks.values(), key=lambda t: _key(t['id'])):
            verification = task.get('verification', {})
            verified_paths = {}
            for value in verification.get('paths', []):
                vk = _key(value['path_id'])
                if vk in verified_paths:
                    raise ValueError('Duplicate path verification')
                verified_paths[vk] = value
            seen_paths = set()
            for path in task.get('paths', []):
                pid = path['path_id']
                candidate_id = _key([sid, task['id'], pid])
                if _key(pid) in seen_paths:
                    raise ValueError('Duplicate task path_id')
                seen_paths.add(_key(pid))
                if task['id'] in satisfied:
                    excluded.append({'id': candidate_id, 'reason': 'task already satisfied in initial state'})
                    continue
                pv = verified_paths.get(_key(pid), {})
                if (path.get('complete', 'required_initial_facts' in task and task.get('feasible')) is not True or verification.get('valid') is not True
                        or pv.get('valid') is not True or pv.get('connected') is False
                        or pv.get('provenance_valid') is False or task.get('feasible') is False):
                    excluded.append({'id': candidate_id, 'reason': 'not a verified complete path'})
                    continue
                steps = path.get('atomic_steps', [])
                indices = [step['index'] for step in steps]
                if len(set(indices)) != len(indices):
                    raise ValueError('Duplicate atomic step index')
                mapped = path_edges.get(_key([task['id'], pid]), {})
                if set(indices) != set(mapped):
                    excluded.append({'id': candidate_id, 'reason': 'incomplete graph step mapping'})
                    continue
                enriched, covered = [], set()
                for step in steps:
                    edge = mapped[step['index']]
                    if edge.get('issues') or edge['step'] != step:
                        raise ValueError('Verified path step disagrees with graph edge')
                    uid = edge_groups[_key(edge['id'])]
                    covered.add(uid)
                    enriched.append({**deepcopy(step), 'source_region': edge['source'],
                                     'target_region': edge['target'],
                                     'group_id': local_group_ids[_key(edge['id'])],
                                     'group_key': uid,
                                     'edge_id': edge['id']})
                if not covered:
                    excluded.append({'id': candidate_id, 'reason': 'path has no actions'})
                    continue
                detail = details.get(_key([sid, task.get('name')]), {})
                candidates.append({'id': candidate_id, 'scene_id': sid, 'task_id': task['id'],
                                   'task_name': task.get('name', ''), 'path_id': pid,
                                   'instruction': instruction(task),
                                   'method': path.get('method', ''), 'step_count': len(steps),
                                   'direct_edge_ids': sorted(covered),
                                   'edge_ids': sorted(covered), 'steps': enriched,
                                   'execution_assumptions': deepcopy(detail.get('execution_assumptions', task.get('execution_assumptions', []))),
                                   'initial_state': deepcopy(task.get('initial_state', detail.get('initial_state'))),
                                   'final_completion': deepcopy(path.get('final_completion', ''))})
    candidates.sort(key=lambda p: p['id'])
    universe.sort(key=lambda e: e['id'])
    operator_coverage = {e['id']: {e['id']} for e in universe}
    reachable = {e for p in candidates for e in p['edge_ids']}
    unavailable = [e['id'] for e in universe if e['id'] not in reachable]
    selected, status = [], 'optimal'
    solver = {'name': 'scipy.optimize.milp / HiGHS',
              'objective_order': ['minimum path count', 'minimum total atomic steps'],
              'phases': []}
    if unavailable:
        status = 'infeasible'
        solver['reason'] = 'Some action groups have no verified complete candidate path'
    elif universe:
        rows = {e['id']: i for i, e in enumerate(universe)}
        ri, ci = [], []
        for col, candidate in enumerate(candidates):
            for eid in candidate['edge_ids']:
                ri.append(rows[eid]); ci.append(col)
        matrix = csc_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(universe), len(candidates)))
        lower = np.ones(len(universe)); upper = np.full(len(universe), np.inf)
        bounds = Bounds(np.zeros(len(candidates)), np.ones(len(candidates)))
        costs = [np.ones(len(candidates)), np.array([p['step_count'] for p in candidates], dtype=float)]
        fixed_count = None
        for phase, cost in enumerate(costs):
            result = milp(cost, integrality=np.ones(len(candidates)), bounds=bounds,
                          constraints=LinearConstraint(matrix, lower, upper),
                          options={'mip_rel_gap': 0.0})
            solver['phases'].append({'objective': solver['objective_order'][phase],
                                     'status': int(result.status), 'message': str(result.message),
                                     'objective_value': float(result.fun) if result.fun is not None else None})
            valid_incumbent = False
            if result.x is not None:
                values = np.asarray(result.x)
                integer_binary = (values.shape == (len(candidates),)
                                  and np.all(np.isfinite(values))
                                  and np.all(values >= -1e-6) and np.all(values <= 1 + 1e-6)
                                  and np.all(np.abs(values - np.rint(values)) <= 1e-6))
                if integer_binary:
                    proposed = [i for i, x in enumerate(values) if x > 0.5]
                    union = {e for i in proposed for e in candidates[i]['edge_ids']}
                    valid_incumbent = (len(union) == len(universe)
                                       and (fixed_count is None or len(proposed) == fixed_count))
                    if valid_incumbent:
                        selected = proposed
            if result.status != 0:
                status = 'infeasible' if result.status == 2 else 'not_proven'
                break
            if not valid_incumbent:
                status = 'not_proven'
                solver['reason'] = 'Solver returned no valid integer covering solution'
                break
            if phase == 0:
                count = len(selected)
                fixed_count = count
                matrix = vstack([matrix, csc_matrix(np.ones((1, len(candidates))))], format='csc')
                lower = np.append(lower, count); upper = np.append(upper, count)
    selected_ids = [candidates[i]['id'] for i in selected]
    coverage = [{'edge_id': e['id'], 'path_ids': [candidates[i]['id'] for i in selected
                                                if e['id'] in candidates[i]['edge_ids']]}
                for e in universe]
    for entry in coverage:
        entry['witnesses'] = [
            {'path_id': candidates[i]['id'], 'operator_id': operator,
             'kind': 'direct'}
            for i in selected for operator in candidates[i]['direct_edge_ids']
            if entry['edge_id'] in operator_coverage[operator]]
    uncovered = [entry['edge_id'] for entry in coverage if not entry['path_ids']]
    available_operators = sorted({operator for i in selected
                                  for operator in candidates[i]['direct_edge_ids']})
    development_plan = _build_development_plan(
        available_operators, [e['id'] for e in universe], operator_coverage)
    return {'status': status, 'optimal': status == 'optimal',
            'coverage_mode': coverage_mode, 'development_plan': development_plan,
            'semantics': ('Original verified complete paths cover action groups using ' + coverage_mode
                          + ' coverage; not all branch combinations or physical execution certification.'),
            'stats': {'scenes': len(seen_scenes), 'candidate_paths': len(candidates),
                      'selected_paths': len(selected), 'total_steps': sum(candidates[i]['step_count'] for i in selected),
                      'action_edges': len(universe), 'covered_edges': len(universe) - len(uncovered)},
            'candidates': candidates, 'selected_path_ids': selected_ids, 'universe': universe,
            'coverage': coverage, 'uncovered_edge_ids': uncovered,
            'uncoverable_edge_ids': unavailable, 'excluded_paths': excluded, 'solver': solver}


def _build_development_plan(operators, universe, coverage):
    """Minimum operator subset within selected paths, not a joint optimum."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    selected, status = [], 'optimal'
    solver = {'name': 'scipy.optimize.milp / HiGHS',
              'objective': 'minimum operator count within selected paths'}
    reachable = {edge for operator in operators for edge in coverage[operator]}
    if not set(universe) <= reachable:
        status = 'infeasible'
        solver['reason'] = 'Selected paths do not supply operators covering the universe'
    elif universe:
        rows = {edge: i for i, edge in enumerate(universe)}
        ri, ci = [], []
        for col, operator in enumerate(operators):
            for edge in coverage[operator]:
                ri.append(rows[edge]); ci.append(col)
        matrix = csc_matrix((np.ones(len(ri)), (ri, ci)),
                            shape=(len(universe), len(operators)))
        result = milp(np.ones(len(operators)), integrality=np.ones(len(operators)),
                      bounds=Bounds(np.zeros(len(operators)), np.ones(len(operators))),
                      constraints=LinearConstraint(matrix, np.ones(len(universe)),
                                                   np.full(len(universe), np.inf)),
                      options={'mip_rel_gap': 0.0})
        solver.update({'status': int(result.status), 'message': str(result.message),
                       'objective_value': float(result.fun) if result.fun is not None else None})
        valid = False
        if result.x is not None:
            values = np.asarray(result.x)
            binary = (values.shape == (len(operators),) and np.all(np.isfinite(values))
                      and np.all(values >= -1e-6) and np.all(values <= 1 + 1e-6)
                      and np.all(np.abs(values - np.rint(values)) <= 1e-6))
            if binary:
                proposal = [operator for operator, value in zip(operators, values) if value > 0.5]
                valid = set(universe) <= {edge for operator in proposal for edge in coverage[operator]}
                if valid:
                    selected = proposal
        if result.status != 0:
            status = 'infeasible' if result.status == 2 else 'not_proven'
        elif not valid:
            status = 'not_proven'
            solver['reason'] = 'Solver returned no valid integer covering solution'
    assignments = []
    for edge in universe:
        witnesses = [operator for operator in selected if edge in coverage[operator]]
        if witnesses:
            operator = edge if edge in witnesses else witnesses[0]
            assignments.append({'edge_id': edge, 'operator_id': operator,
                                'kind': 'direct' if edge == operator else 'scope'})
    return {'status': status, 'optimal': status == 'optimal',
            'semantics': 'Minimum operator subset available on selected paths only; not a globally joint path/operator optimum. Coverage uses exact operator groups.',
            'selected_operator_ids': selected, 'assignments': assignments, 'solver': solver,
            'stats': {'available_operator_groups': len(operators),
                      'selected_operator_groups': len(selected), 'covered_edges': len(assignments)}}
