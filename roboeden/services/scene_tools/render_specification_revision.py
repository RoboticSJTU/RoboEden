"""Render revision manifests as a portable, script-safe human review page."""
import argparse
import json
from pathlib import Path


def load_manifest(path, _seen=None):
    """Adapt the pyrmdp immutable revision directory without transferring passes."""
    path = Path(path)
    if path.is_dir():
        path = path / 'manifest.json'
    seen = set() if _seen is None else set(_seen)
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError('Revision ancestry cycle')
    seen.add(resolved)
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError('Manifest must be an object')
    if 'revisions' in raw or 'versions' in raw or 'version_id' not in raw:
        return raw
    folder = path.parent
    def read(name, default):
        artifact = folder / name
        return json.loads(artifact.read_text()) if artifact.is_file() else default
    scene = raw.get('scene_id')
    version = raw['version_id']
    changes = read('predicate_changes.json', {})
    mapping = read('node_mapping.json', [])
    edges = read('edge_mapping.json', [])
    mapping = [m for m in mapping if m.get('scene_id', scene) == scene]
    edges = [e for e in edges if e.get('scene_id', scene) == scene]
    rejected = raw.get('status') == 'rejected'
    graphs = read('state_graphs.json', [])
    graph = next((g for g in graphs if g.get('scene_id') == scene), {})
    changed = {m['new_node'] for m in mapping if m.get('changed')}
    for node in graph.get('nodes', []):
        qualified = f"{version}:{scene}:{node.get('label', 'S'+str(node['id']))}"
        node['changed'] = qualified in changed
        node['revalidation_required'] = any(m['new_node']==qualified and m.get('revalidation_required') for m in mapping)
        node['version_qualified_id'] = qualified
    grouped = {}
    for m in mapping:
        grouped.setdefault(m['old_node'], []).append(m['new_node'])
    priorities = read('priorities.json', {}).get('priorities', [])
    cover = read('path_cover.json', {})
    selected = set(cover.get('selected_path_ids', []))
    paths = [dict(id=p['id'], task_name=p.get('task_name'),
                  operators=['E'+str(s.get('edge_id', s.get('group_id'))) for s in p.get('steps', [])])
             for p in cover.get('candidates', []) if p.get('id') in selected and p.get('scene_id') == scene]
    revision = dict(revision_id=version, version=version, parent_version=raw.get('parent_version'),
        status=raw.get('status', 'unknown'), error=raw.get('error'), rebuilt_scenes=raw.get('rebuilt_scenes', []),
        reason=raw.get('reason', raw.get('status')), test_fixture=bool(raw.get('synthetic')),
        before=changes.get('original', []), after=changes.get('revised', []),
        changes=dict(predicates=changes, nodes=mapping, edges=edges),
        mappings=[dict(from_id=k, **{'from': k, 'to': sorted(set(v))}, relation='one-to-many' if len(set(v))>1 else 'one-to-one') for k,v in grouped.items()],
        edge_mappings=[dict(**{'from': e['old_edge'], 'to': e['new_edge']}, changed=e.get('changed'),
            revalidation_required=e.get('revalidation_required'), old_pass_transferred=False,
            before={'precondition':e.get('original_precondition'), 'effect':e.get('original_effect')},
            after={'precondition':e.get('revised_precondition'), 'effect':e.get('revised_effect')}) for e in edges],
        evidence_revalidation=[dict(node_id=m['new_node'], status=m.get('acceptance_status', 'pending_revalidation'),
            reason='Changed full state; old pass not transferred.' if m.get('changed') else ('Downstream dependency changed; fresh actual validation required.' if m.get('dependency_revalidation') else 'Unchanged specification; no new physical acceptance asserted.'),
            revalidation_required=m.get('revalidation_required'), dependency_revalidation=m.get('dependency_revalidation', False), old_pass_transferred=False) for m in mapping],
        graph={} if rejected else graph, paths=[] if rejected else paths, priorities=[] if rejected else [p for p in priorities if p.get('scene_id') == scene],
        raw_manifest=raw, recomputation_status=cover.get('status'))
    history = []
    if raw.get('parent_dir'):
        parent = Path(raw['parent_dir'])
        if not parent.is_absolute():
            parent = folder / parent
        if (parent / 'manifest.json').is_file():
            history = load_manifest(parent, seen).get('revisions', [])
    return dict(scene_id=scene, test_fixture=bool(raw.get('synthetic')), revisions=history+[revision])


def render(manifest, output, *, template=None):
    """Embed a manifest without interpreting specification changes as acceptance."""
    if not isinstance(manifest, dict):
        raise ValueError('Manifest must be an object')
    template = Path(template) if template else Path(__file__).resolve().parents[1] / 'templates/specification_revision.html'
    payload = json.dumps(manifest, ensure_ascii=False).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    source = template.read_text()
    if source.count('__REVISION_MANIFEST_JSON__') != 1:
        raise ValueError('Expected exactly one manifest placeholder')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source.replace('__REVISION_MANIFEST_JSON__', payload))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='Revision manifest; omit for honest empty state')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest) if args.manifest else {'schema_version': 1, 'revisions': []}
    print(render(manifest, args.output))


if __name__ == '__main__':
    main()
