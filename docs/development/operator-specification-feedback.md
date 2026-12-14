# Operator failure and specification feedback

The coordinator distinguishes five bounded repair choices:

| Choice | Repair scope |
| --- | --- |
| `observe` | Acquire a discriminating view or repair perception. |
| `repair_current` | Improve the current operator implementation or parameters. |
| `revise_predecessor` | Preserve the accepted checkpoint, rerun the predecessor from its verified source, verify the new intermediate state, and compare current-operator outcomes. |
| `diagnose` | Gather evidence that distinguishes competing explanations. |
| `revise_specification` | Return missing task details to joint task decomposition and create a new immutable specification version. |

A missing predicate is a hypothesis supported by diagnostic evidence, not proof that the physical state satisfies the proposed predicate. For example, a handle-threading failure may suggest that the original held-object condition omitted a handle-clear grasp constraint. Perception failure must be ruled out before presenting that hypothesis as established. A task assumption already mentioning the grasp restriction does not mean the corresponding state predicate or physical evidence exists.

## Revision lifecycle

1. Bind the diagnosis to the original operator contract, graph version, and hashed evidence.
2. Invoke a separate decomposition callback with the original scene tasks, object inventory, predicate definitions, and diagnostic evidence.
3. Preserve original goals and initial facts. The current implementation supports additive refinements with unchanged path topology; unsupported rewrites fail closed.
4. Validate the complete revised scene decomposition and all original scenes through the native joint/path validators.
5. Rebuild every scene graph, operator priority calculation, scope comparison, and minimum path cover. Store them under a new version directory, preserving the parent artifacts.
6. Store version-qualified node and edge mappings. Mark changed states and downstream dependencies for new validation. Never transfer old acceptance automatically.
7. Render the revision history, predicate differences, mapping, revalidation requirements, and recomputed development plans.
8. Before executing the new version, create new version-bound contracts and obtain actual source and target acceptance plus verified checkpoints. A successful symbolic rebuild only means the specification is internally valid; it does not complete the physical operator.

The coordinator's revision result is `pending_new_graph_acceptance`, with advancement disabled. Old runs remain readable in their original version. The module does not restart a paused campaign or reinterpret historical receipts against a new graph.

The supplied model callback owns provider configuration. No key, model endpoint, simulator host, or GPU service is started by the revision or visualization modules. Offline deterministic fixtures must be labeled synthetic and cannot be presented as actual revised-task acceptance.

See [revision visualization](specification-revision-visualization.md) for rendering the resulting manifest or an honest empty state.

## Wiring the coordinator

The rebuild uses RoboEden's local validators and renderers in `roboeden/stages/task_imagination`.
Install NumPy and SciPy with `scipy.optimize.milp` in the development Python
environment for the minimum path cover.

```python
from roboeden.services.scene_tools.revise_operator_specification import create_revision_callback

revision_callback = create_revision_callback(
    parent_dir=original_graph_directory,
    versions_dir=immutable_versions_directory,
    scene_id=current_scene_id,
    decomposition_callback=generate_complete_joint_response,
    version_id_factory=allocate_unique_version_id,
    review_output=served_revision_dashboard,  # Optional live review HTML destination.
)
# Pass revision_callback as run_development(..., revise_specification=revision_callback).
# The selected experiment must have choice="revise_specification" and graph_version
# equal to the parent version or SHA-256 of its state_graphs.json.
# On success revision_callback.last_result identifies the new manifest and review HTML.
```

`generate_complete_joint_response(prompt)` receives the system/user decomposition prompt and returns the complete joint JSON response. Credentials remain with the caller's configured provider. Each successful callback writes a version-local `specification_revision.html` automatically and refreshes `review_output` when configured. This updates the review visualization, not the active execution contract. The original graph directory remains immutable; publishing a new active graph is a separate version switch after its acceptance requirements are satisfied.

An in-process callback uses the coordinator's Python environment. It can use a
dedicated model interpreter through the caller's decomposition callback.
