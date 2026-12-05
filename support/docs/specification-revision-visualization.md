# Specification revision review

The renderer produces one portable HTML file with embedded JSON and no external dependencies. It never calls a model or simulator and does not calculate acceptance.

```bash
python support/functions/render_specification_revision.py --manifest PATH_TO_MANIFEST --output OUTPUT_HTML
```

Omit `--manifest` to render the honest empty state. A normalized manifest contains `scene_id`, `revisions`, and optionally `test_fixture: true`. Each revision can contain:

- `revision_id`, `parent_version`, `version`, `created_at`, `reason`.
- `before`, `after`, `changes`: complete snapshots or predicate/node/edge differences.
- `mappings`: records with version-qualified `from`, `to` (including lists), and `relation`.
- `evidence_revalidation`: records with `node_id`, `status`, and `reason`. Changed specifications require fresh actual acceptance; old evidence cannot certify the new state.
- `graph`: `nodes` and `edges`, with optional native `x`/`y` layout. Node hover exposes the full state. Edges use `source` and `target` node IDs.
- `paths` and `priorities`: newly recomputed development results, not copied historical plans.

Python API: `render(manifest: dict, output: Path, template=None) -> Path`.

The HTML uses text nodes for untrusted strings and escapes embedded JSON delimiters. Synthetic fixtures must carry `test_fixture: true`; displaying a fixture does not create a real revision or acceptance record.

Revision directories from the task design pipeline retain compatibility with historical PyRMDP artifacts. Pass their `manifest.json` or directory directly. `load_manifest(path) -> dict` reads sibling `predicate_changes.json`, `node_mapping.json`, `state_graphs.json`, `priorities.json`, and `path_cover.json`, selects the revised scene, and groups mappings by the old version-qualified ID. It follows available parent manifests to display version history and rejects ancestry cycles. A missing recomputation artifact remains visibly empty. `synthetic: true` in the native manifest becomes the explicit TEST banner.

`edge_mapping.json` supplies version-qualified operator mappings and changed preconditions/effects. Downstream `dependency_revalidation` is displayed separately from direct state changes. The graph uses amber for directly changed nodes and purple for unchanged nodes requiring dependency revalidation. The page shows native version status and rebuilt scene IDs. A rejected revision retains its reason and mappings for review but suppresses partial graph, path, and priority artifacts from the executable-plan display.

Focused CPU-only checks:

```bash
python -m unittest discover -s support/tests -p test_render_specification_revision.py -v
```
