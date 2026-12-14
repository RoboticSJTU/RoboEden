"""Immutable scene-specification refinement with native full-dataset rebuilding.

Model callbacks are explicit; this module never opens a model connection. V1 is
conservative: preserve path topology and initial facts, and only add literals.
"""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil
from types import SimpleNamespace


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _response(path):
    data = _read(path)
    return data.get('result', data)


def bind_revision_evidence(evidence):
    mime_types = {'.png': 'image/png', '.jpg': 'image/jpeg',
                  '.jpeg': 'image/jpeg', '.webp': 'image/webp'}
    records = []
    for item in evidence:
        path = Path(item['path'])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('Evidence hash mismatch: ' + item['id'])
        mime_type = mime_types.get(path.suffix.lower())
        if mime_type:
            records.append({**item, 'content_type': mime_type})
        else:
            try:
                text = data.decode('utf-8')
            except UnicodeDecodeError:
                records.append({**item, 'content_type': 'application/octet-stream'})
                continue
            if len(text) > 16000:
                text = text[:8000] + '\n[Middle omitted. Full evidence is retained by hash.]\n' + text[-8000:]
            records.append({**item, 'content_type': 'text/plain', 'content': text})
    return records


def _facts(expression):
    from roboeden.stages.task_imagination.task_graph.predicates import parse_expression
    def freeze(x):
        return tuple(map(freeze, x)) if isinstance(x, list) else x
    parsed = parse_expression(expression)
    if not isinstance(parsed, list) or parsed[0] != 'and':
        raise ValueError('Full conjunction required')
    return {freeze(x) for x in parsed[1:]}


def enforce_additive(original, revised):
    """Fail closed on weakening, new initial claims, topology or inventory drift."""
    if revised['objects'] != original['objects']:
        raise ValueError('Object inventory changed')
    if revised.get('derived_receptacles') != original.get('derived_receptacles'):
        raise ValueError('Entity regions changed')
    old_defs = {p['declaration']: p for p in original['predicates']}
    new_defs = {p['declaration']: p for p in revised['predicates']}
    if len(new_defs) != len(revised['predicates']) or any(new_defs.get(k) != v for k,v in old_defs.items()):
        raise ValueError('Existing predicate definition changed')
    old_tasks = {t['task_name']:t for t in original['tasks']}
    new_tasks = {t['task_name']:t for t in revised['tasks']}
    if set(old_tasks) != set(new_tasks) or len(new_tasks) != len(revised['tasks']):
        raise ValueError('Task coverage changed')
    for name, old in old_tasks.items():
        new = new_tasks[name]
        if old['feasible'] != new['feasible'] or _facts(old['initial_state']) != _facts(new['initial_state']):
            raise ValueError('Feasibility or initial state changed: ' + name)
        paths = {p['path_id']:p for p in new['paths']}
        if len(paths) != len(new['paths']) or set(paths) != {p['path_id'] for p in old['paths']}:
            raise ValueError('Path topology changed')
        for path in old['paths']:
            fresh = paths[path['path_id']]
            if fresh.get('complete') != path.get('complete') or len(fresh['atomic_steps']) != len(path['atomic_steps']):
                raise ValueError('Path topology/completeness changed')
            for before, after in zip(path['atomic_steps'], fresh['atomic_steps']):
                for field in ('precondition', 'effect', 'state_after'):
                    if not _facts(before[field]) <= _facts(after[field]):
                        raise ValueError('Removed original ' + field + ' in ' + name)


def native_rebuild(records, scenes, responses, validation, output, parent):
    """Use existing graph renderer and native priority/path-cover algorithms."""
    from roboeden.stages.task_imagination.reporting.graphs import render_graphs
    from roboeden.stages.task_imagination.reporting.operator_report import write_report as priorities
    from roboeden.stages.task_imagination.reporting.path_report import write_report as path_report
    from roboeden.stages.task_imagination.task_graph.path_cover import build_task_path_cover
    text = (parent/'report.html').read_text()
    match = re.search(r'<script id="scene-data" type="application/json">(.*?)</script>', text, re.S)
    if not match:
        raise ValueError('Parent report has no retained scene RGB payload')
    images = {g['scene_id']:g['image'] for g in json.loads(match.group(1))}
    for scene in scenes:
        sid = scene['scene_id']
        image = images[sid]
        if not image.startswith('data:image/png;base64,'):
            raise ValueError('Expected retained PNG scene image')
        folder = output/'images'/sid
        folder.mkdir(parents=True)
        (folder/'agentview.png').write_bytes(base64.b64decode(image.split(',',1)[1], validate=True))
    graphs = render_graphs(records, scenes, responses, validation,
                          SimpleNamespace(output=output, images=output/'images'))
    priorities(graphs, output)
    cover = build_task_path_cover(graphs, records)
    path_report(cover, output)
    return graphs


def node_mapping(old_graphs, new_graphs, parent_version, version_id):
    """Match occurrences, never numeric node IDs across independently built graphs."""
    old_scenes = {g['scene_id']:g for g in old_graphs}
    mappings = []
    for graph in new_graphs:
        old = old_scenes[graph['scene_id']]
        def identities(g, node):
            names = {t['id']:t['name'] for t in g['tasks']}
            return {(names[o['task_id']], o['path_id'], o['position'], o.get('outcome_id','expected'))
                    for o in node['occurrences']}
        for before in old['nodes']:
            occurrences = identities(old, before)
            for after in graph['nodes']:
                shared = occurrences & identities(graph, after)
                if not shared:
                    continue
                a = before.get('verification_state', before['state'])
                b = after.get('verification_state', after['state'])
                changed = _facts(a) != _facts(b)
                mappings.append({'scene_id':graph['scene_id'],
                    'old_node':f'{parent_version}:{graph["scene_id"]}:S{before["id"]}',
                    'new_node':f'{version_id}:{graph["scene_id"]}:S{after["id"]}',
                    'old_state':a,'new_state':b,'changed':changed,
                    'occurrences':[list(x) for x in sorted(shared)],
                    'revalidation_required':changed,'old_pass_transferred':False,
                    'acceptance_status':'pending_actual_validation' if changed else 'unchanged_spec_no_evidence_transfer'})
    return mappings


def validate_feedback(feedback, parent, scene_id, version_id, parent_version):
    """Bind coordinator request and additive proposal to the retained graph."""
    request, proposal = feedback['request'], feedback.get('proposal')
    contract = request['original_contract']
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != request['original_contract_sha256']:
        raise ValueError('Original contract hash mismatch')
    graph_hash = sha(parent/'state_graphs.json')
    accepted_versions = {parent_version, graph_hash, 'sha256:'+graph_hash}
    if request['original_graph_version'] not in accepted_versions:
        raise ValueError('Stale original graph version')
    if proposal is not None and proposal['base_graph_version'] != request['original_graph_version'] or (proposal is not None and proposal['proposed_graph_version'] != version_id):
        raise ValueError('Proposal version mismatch')
    if proposal is not None and proposal['proposed_graph_version'] == proposal['base_graph_version']:
        raise ValueError('Revision must have a new version')
    if request.get('constraints', {}).get('allow_target_weakening') is not False:
        raise ValueError('Explicit no-weakening constraint required')
    graph = next(g for g in _read(parent/'state_graphs.json') if g['scene_id']==scene_id)
    nodes = {n['id']:n for n in graph['nodes']}
    if contract['scene_id'] != scene_id:
        raise ValueError('Contract scene mismatch')
    for node_key,state_key in [('source_node','precondition'),('target_node','target_state')]:
        n = nodes[contract[node_key]]
        if _facts(contract[state_key]) != _facts(n.get('verification_state', n['state'])):
            raise ValueError('Contract state differs from original graph')
    operator_id = str(contract['operator_id']).removeprefix('E')
    if not any(str(e['id'])==operator_id and e['source']==contract['source_node'] and e['target']==contract['target_node'] for e in graph['edges']):
        raise ValueError('Original contract edge missing')
    changes = proposal['changes'] if proposal is not None else []
    if proposal is not None and not changes:
        raise ValueError('Empty additive proposal')
    for change in changes:
        if set(change) != {'node_id','added_predicates','reason'} or not change['reason']:
            raise ValueError('Invalid additive change')
        node = change['node_id']
        if isinstance(node,str) and node.startswith('S'):node=int(node[1:])
        if node not in nodes or not change['added_predicates']:
            raise ValueError('Unknown node or missing additions')
        for fact in change['added_predicates']:
            parsed = _facts('(and '+fact+')')
            if len(parsed)!=1:
                raise ValueError('One literal required per proposed predicate')
    return graph_hash


def dependency_mapping(old_graphs, new_graphs, mappings, parent_version, version_id):
    edges = []
    for graph in new_graphs:
        sid = graph['scene_id']; old = next(g for g in old_graphs if g['scene_id']==sid)
        changed = {int(m['new_node'].rsplit('S',1)[1]) for m in mappings if m['scene_id']==sid and m['changed']}
        descendants = set(changed)
        while True:
            expanded = descendants | {e['target'] for e in graph['edges'] if e['source'] in descendants}
            if expanded==descendants:break
            descendants=expanded
        for m in mappings:
            if m['scene_id']==sid and int(m['new_node'].rsplit('S',1)[1]) in descendants:
                m['revalidation_required']=True
                m['acceptance_status']='pending_actual_validation'
                m['dependency_revalidation']=not m['changed']
        def key(g,e):
            names={t['id']:t['name'] for t in g['tasks']}
            return names[e['task_id']],e['path_id'],e['step']['index'],e.get('outcome_id','expected')
        before={key(old,e):e for e in old['edges']}
        for after in graph['edges']:
            prior=before.get(key(graph,after))
            if prior is None:continue
            changed_edge=any(_facts(prior[k])!=_facts(after[k]) for k in ('precondition','effect'))
            edges.append({'scene_id':sid,'old_edge':f'{parent_version}:{sid}:E{prior["id"]}',
                'new_edge':f'{version_id}:{sid}:E{after["id"]}','occurrence':list(key(graph,after)),
                'changed':changed_edge,'revalidation_required':changed_edge or after['source'] in descendants or after['target'] in descendants,
                'old_pass_transferred':False,'original_precondition':prior['precondition'],
                'revised_precondition':after['precondition'],'original_effect':prior['effect'],'revised_effect':after['effect']})
    return edges


def proposal_from_mapping(mappings, request, version_id, scene_id):
    def pddl(value):
        return '('+' '.join(pddl(x) if isinstance(x,tuple) else str(x) for x in value)+')'
    additions = {}
    for m in mappings:
        if m['scene_id'] != scene_id:
            continue
        old_id = int(m['old_node'].rsplit('S',1)[1])
        delta = _facts(m['new_state']) - _facts(m['old_state'])
        if old_id in additions:
            additions[old_id] &= delta
        else:
            additions[old_id] = delta
    changes = [{'node_id':n,'added_predicates':sorted(map(pddl,facts)),
                'reason':'Additive full-state refinement generated by joint decomposition.'}
               for n,facts in sorted(additions.items()) if facts]
    if not changes:
        raise ValueError('Model produced no consistent additive node refinement')
    return {'revision_id':version_id,'base_graph_version':request['original_graph_version'],
            'proposed_graph_version':version_id,'changes':changes}


def revise_specification(parent_dir, versions_dir, version_id, scene_id, feedback,
                         evidence, model_callback, *, rebuild_callback=None, synthetic=False):
    """Generate one complete scene response, validate all scenes, publish new version.

    callback(prompt)->full joint response. evidence entries require id,path,sha256;
    their verified text and RGB references are included in the joint prompt.
    Rebuild callback takes (records,scenes,responses,validation,output,parent).
    Never modifies an existing version. Rejected revisions retain error evidence.
    """
    from .validation import adapt_joint_response, validate_joint_records
    from .assumptions import attach_development_assumptions
    from .requests import build_revision_prompt
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', version_id):
        raise ValueError('Unsafe version ID')
    parent = Path(parent_dir).resolve()
    output = Path(versions_dir).resolve()/version_id
    if output == parent or parent in output.parents:
        raise ValueError('Versions must be outside immutable parent')
    output.mkdir(parents=True, exist_ok=False)
    inputs = ['tasks.json','decompositions.json','state_graphs.json','manifest.json','report.html']
    parent_hashes = {name:sha(parent/name) for name in inputs}
    parent_version = _read(parent/'manifest.json').get('version_id', parent.name)
    manifest = {'version_id':version_id,'parent_version':parent_version,'parent_dir':str(parent),
        'parent_sha256':hashlib.sha256(json.dumps(parent_hashes,sort_keys=True).encode()).hexdigest(),
        'parent_artifact_sha256':parent_hashes,'scene_id':scene_id,'status':'generating',
        'synthetic':synthetic,'physical_execution_verified':False,'old_passes_transferred':False}
    _write(output/'manifest.json', manifest)
    try:
        manifest['bound_graph_sha256'] = validate_feedback(feedback,parent,scene_id,version_id,parent_version)
        if feedback['request'].get('evidence') != evidence:
            raise ValueError('Request evidence differs from supplied evidence')
        bound = bind_revision_evidence(evidence)
        if not bound:
            raise ValueError('Revision requires actual or explicitly synthetic evidence')
        scenes = _read(parent/'tasks.json')
        scene = next(s for s in scenes if s['scene_id']==scene_id)
        responses = {s['scene_id']:_response(parent/'joint_generation'/s['scene_id']/'response.json') for s in scenes}
        original = deepcopy(responses[scene_id])
        prompt = build_revision_prompt(scene, original, feedback, bound)
        _write(output/'revision_request.json', feedback)
        _write(output/'revision_prompt.json', prompt)
        revised = model_callback(deepcopy(prompt))
        _write(output/'original_response.json', original)
        _write(output/'revised_response.json', revised)
        enforce_additive(original, revised)
        responses[scene_id] = revised
        records = []
        validation = {}
        for s in scenes:
            sid = s['scene_id']
            adapted = adapt_joint_response(sid,s['tasks'],s['entities'],responses[sid])
            adapted = attach_development_assumptions(adapted,responses[sid])
            validation[sid] = validate_joint_records(adapted,responses[sid],s['entities'])
            records.extend(adapted)
            source = parent/'joint_generation'/sid/'prompt.json'
            _write(output/'joint_generation'/sid/'prompt.json', prompt if sid==scene_id else _read(source))
            _write(output/'joint_generation'/sid/'response.json', responses[sid])
        _write(output/'validation.json',validation)
        if not all(v['valid'] for v in validation.values()):
            raise ValueError('Full-path native validation rejected revision')
        _write(output/'tasks.json',scenes)
        _write(output/'decompositions.json',records)
        rebuild = rebuild_callback or native_rebuild
        graphs = rebuild(records,scenes,responses,validation,output,parent)
        mappings = node_mapping(_read(parent/'state_graphs.json'),graphs,parent_version,version_id)
        if 'proposal' not in feedback:
            feedback = deepcopy(feedback)
            feedback['proposal'] = proposal_from_mapping(mappings, feedback['request'], version_id, scene_id)
            _write(output/'revision_request.json', feedback)
        for change in feedback['proposal']['changes']:
            node = str(change['node_id']).removeprefix('S')
            matched = [m for m in mappings if m['old_node']==f'{parent_version}:{scene_id}:S{node}']
            expected = _facts('(and '+' '.join(change['added_predicates'])+')')
            if not matched or any(not expected <= _facts(m['new_state']) for m in matched):
                raise ValueError('Proposed refinement missing from rebuilt full state')
        edges = dependency_mapping(_read(parent/'state_graphs.json'),graphs,mappings,parent_version,version_id)
        _write(output/'node_mapping.json',mappings)
        _write(output/'edge_mapping.json',edges)
        _write(output/'predicate_changes.json',{'scene_id':scene_id,'original':original['predicates'],
            'revised':revised['predicates'],'added':[p for p in revised['predicates'] if p not in original['predicates']]})
        if any(sha(item['path']) != item['sha256'] for item in evidence):
            raise ValueError('Evidence mutated during revision')
        if any(sha(parent/name)!=digest for name,digest in parent_hashes.items()):
            raise ValueError('Parent mutated during revision')
        manifest.update(status='symbolically_valid_pending_physical_validation',task_count=len(records),
                        rebuilt_scenes=[s['scene_id'] for s in scenes])
    except Exception as error:
        manifest.update(status='rejected',error=str(error))
        raise
    finally:
        _write(output/'manifest.json',manifest)
    return output
