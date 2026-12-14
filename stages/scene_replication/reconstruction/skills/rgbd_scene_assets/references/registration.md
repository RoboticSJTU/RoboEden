# Orientation Review and Bounded Placement

`fit_model.py` locks a visually reviewed rotation and adjusts only scale and translation. Nearest-point distances do not establish direction.

## Review Input

Record the decision once: pass its JSON via `--orientation-review`, or store the same fields in the selected object’s `orientation_review` entry (evidence paths then resolve relative to the selection manifest).

| Field | Meaning |
| --- | --- |
| `object_id`, `mesh_sha256`, `observations_sha256` | Bind the selected asset and observations. |
| `reviewed=true`, `orientation_status`, `reason` | Use the modeling or registration agent's visual decision; no second approval. Legacy `main_reviewed=true` is equivalent. Status is `confirmed` or `symmetry_equivalent`; explain equivalence if used. |
| `R_world_model` **or** `directions` | Supply one proper 3×3 native-to-world rotation, or four 3-vectors `{model_up,model_front,world_up,world_front}`. Front is a signed observed feature. The tool projects front perpendicular to up and builds a right-handed frame. No parallel axes or reflections. |
| Optional `source_frames`, `same_state_confirmed`, `critical_features` | Delivered frame IDs used for orientation, state agreement and relevant feature notes. Do not fuse incompatible states. |
| Optional `evidence` | Actual reference and render paths, review-relative or absolute. Hashes identify files; existence does not prove correctness. |
| Optional `xyz_scale`, `translation_world` | Three positive native-axis factors and model origin in world metres. A default equal-scale estimate from partial depth is not a full dimension measurement. Check proportions and reuse candidate values when suitable. |
| Optional `support_plane_world` | `{normal,offset_m,supporter,source}`; observed unit normal and evidence with `normal dot point = offset_m`. Contact translates the lowest vertex without stretching. Excessive correction needs review. Omit for nonplanar or unconfirmed support. |

Use an empty output directory. Without the review, preview mode writes `orientation_candidates.json`, candidate GLBs when observed support is available, and `orientation_review.template.json`, but no fit. Candidate IDs are unranked and the template is unapproved. Inspect only enough views to resolve relevant features.

## Adjustment and Stopping

- Default `scale_mode="anisotropic"` adjusts each native-axis scale within `scale_adjustment_fraction` of its initial value. `uniform` is available. This bound applies to fitting, not the agent's reviewed initial `xyz_scale`. Translation is size-relative and capped; rotation never changes without a new visual review.
- Distance tolerance is the larger of `distance_tolerance_m` and `relative_distance_tolerance × initial model diagonal`. There is no surface-distance incentive within it. If the configured coverage quantile already meets it, skip optimization; otherwise use at most `max_nfev` evaluations without automatic restarts.
- Use observed-to-model distances only; do not shrink hidden surfaces onto partial depth. Residuals and convergence are diagnostic. Inspect a numeric miss instead of refitting automatically. A small residual cannot excuse wrong direction or structure.
- Correct overall aspect ratio here; use Blender MCP for component proportions and local geometry.

## Outputs and Review

`fit.json` uses schema `semantic-first-rgbd-fit-v1` and status `needs_preview_review`. It includes orientation/support provenance, solver effort, fitting distances and optional validation distances. `validation_status` is `not_available`, `held_out_from_fit`, or `used_for_orientation`. A view used for a decision or repair is not independent evidence.

| Field | Convention |
| --- | --- |
| `xyz_scale[3]` | Positive scale along each native axis. |
| `T_world_model_rigid` | Rotation and translation only. |
| `model_to_world` | Includes scale. |
| `placed_model_path` | Mesh already in observation-world coordinates. |

Inspect full-triangle known-camera renders for direction/features, approximate size/layout and support. Reuse the assembled review. Bake all three factors once into metric-local geometry, not `xyz_scale[0]` alone. Prefer splitting parts and generating collisions after scale baking. Preserve the Stage 3 bundle and robot-base conventions.
