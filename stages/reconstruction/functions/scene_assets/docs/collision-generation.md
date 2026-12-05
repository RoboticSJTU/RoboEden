# Stage 2 Collision Generation

New reconstruction assets use **CuACD 0.1.0, default profile**. The implementation
is `scene_assets_mcp.collision`, shipped in the scene-assets wheel. It is not a
run-directory experiment or a scene-loader side effect. Existing source-scene,
historical reconstruction and robot collision resources are unchanged.

## Fixed profile

- Largest input extent is normalized to 2; threshold is **0.05 in normalized
  coordinates**, not a metre-based contact margin.
- Geometry-only float32 conversion and positional seam welding to 8 decimal
  places affect only the collision copy, not the selected visual model.
- Automatic CuACD audit selects whether to use preprocessing at resolution **64**.
- Search uses `width=30`, `width2=5`, `depth=2`, `max_iters=100`,
  `n_concave_edges=16`, connected-component decomposition and hull merging.
- A 2 GiB allocator pool retries once with 8 GiB **only** on the backend's pool
  or scratch OOM. It does not change geometry parameters or fall back to CoACD.
- No forced convex-piece cap, truncation, object-category templates or fine
  profile. All returned pieces are exported in unchanged input-local coordinates.

Generation can approximate thin walls, cavities and handles. Review relevant
surfaces in existing asset/assembly previews; success is not automatic quality
acceptance. Do not add a separate settling, cavity-probe or repeated approval stage.

## Mesh entry point

From the repository root in the main environment:

```bash
python stages/reconstruction/functions/scripts/generate_collisions.py \
  --mesh <selected-metric-local.glb> --mesh-units metres \
  --output <new-run-collision-directory>
```

The CLI takes the same worker lock as modeling jobs. Prefer the durable MCP
`start_collision_generation(mesh_path=<absolute-path>, mesh_units="metres")`,
then poll `get_job`. It runs through the existing serialized worker with a wall
deadline and writes into a new job output. Neither entry point changes a source.

`generation.json` records input hashes, version, fixed parameters, normalization,
preprocessing audit, memory attempts/timing, exported pieces and hashes. Paths
inside the receipt are relative to the receipt directory. API responses also
include `resolved_collision_meshes` for immediate loader/assembly configuration.
`hulls.glb` is an aggregate preview; `preprocessed.ply` records the actual input to
decomposition after any required remeshing. Partial failures retain a failed
receipt and must not be selected for delivery.

Prefer generation after registration and metric-local export. For an explicitly
native model, pass `mesh_units="native"`: output stays native, and both visual and
collision resources need the **same** registration scale and rigid pose. Do not
scale twice. World-baked exports must not receive the object placement again.

The rigid-object loader accepts up to 300 convex collision files per object.
`runtime_file_limit_compatible` describes the raw output, which is never truncated.
If over budget, merge or reshape adjacent collision pieces in a separate delivery
copy. Keep the accepted visual unless it has an independent defect. Review the
final colliders against the visual: container mouths, interiors and handle gaps
must stay open. Do not bridge empty space to meet the file count.

## Articulated entry point

```bash
python stages/reconstruction/functions/scripts/generate_collisions.py \
  --urdf <new-metric-model.urdf> --output <new-run-collision-directory>
```

Or call `start_collision_generation(urdf_path=<absolute-path>)`. Input URDF mesh
resources must use local relative paths. Mesh, box, sphere and cylinder visuals
are supported; visual scale and origin are baked once into each link's own frame.
All complete visuals of one link are processed together, never across joints.
Geometry-free anchor links are skipped. This is automatic coordinate conversion,
not authored geometry repair or semantic part redesign.

The response maps link names to generated files. It deliberately does **not**
rewrite the input URDF, joints, inertials or original collision declarations.
Reference the returned per-link files with relative paths in the new delivery
URDF's `<collision>` elements; because they are link-local, do not reapply the
visual origins or mesh scales. Keep each visual's original declaration unchanged.
Preserve resource closure when packaging the new asset. This operation is not
an instruction to migrate source-scene or robot assets.

## Installation and acceptance

The Stage 2 `simulation` extra pins `cuacd==0.1.0`; the main installation includes
that extra. An NVIDIA GPU/driver is required. Official wheels include kernels;
CuACD does not require PyTorch, a separate CUDA toolkit, OptiX or model weights.
Package discovery does not prove GPU execution. See the
[installation manual](../../../../../docs/installation.md#stage-2-cuacd-collision-generation)
for an additive install and a synthetic GPU/PhysX smoke. No existing assets are
used or replaced by installation acceptance.

Unit tests are `tests/test_collision.py`; actual GPU/cooking acceptance is
`tests/smoke_collision.py --output <new-run-directory>`. The smoke uses a box and
an annulus, checks actual convex cooking and the synthetic bore, and makes no
claim of robot manipulation or complete real-object clearance.
