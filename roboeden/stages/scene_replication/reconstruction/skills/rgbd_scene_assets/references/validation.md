# Scene Preview Interface

`validate_scene.py` renders exported assets in a few reference/result views and an overview. It can show an open articulation by direct joint positioning, but does not step simulation. Verify [physical mobility](../subskills/articulated-object-urdf/references/mobility.md) separately within the same export review.

## Assembly

| Field | Value |
| --- | --- |
| `phase` | `registration` for whole-model previews (optional), or `final` for assembly. |
| `video,poses,observations,depth_manifest,image_selection` | Resolved paths to authorized inputs. |
| `objects` | `name,visual_mesh,xyz_scale,T_world_model_rigid`; include `collision_meshes` for final runtime objects. Use `resolved_collision_meshes` from [CuACD](collisions.md) and check file-limit compatibility. |
| `articulations` | `name,urdf_path,T_world_root,initial_joints,drive_stiffness,drive_damping,joint_friction`; existing optional loader parameters still apply. URDF assets use local relative paths. |
| `table_thickness_estimate_m` | Thickness estimate when rendering observed support. |
| Optional `inspection_eye_world,inspection_target_world` | Supply both for a custom overview. Otherwise reuse a measured camera. |
| Optional `preview_frame_ids` | Any reliable delivered camera frames in the intended state; segmentation is not required. Otherwise `validation.preview_views` chooses distributed frames, two by default. |
| Optional `frozen_sha256` | Known resource hashes to verify. Current input hashes are recorded automatically. |

A registration preview may show only ready objects. The final assembly must cover the reviewed inventory. A registration preview without a support estimate shows the object only, not a physics result. For final assembly use a verified support plane from this recording; a support-only fusion is sufficient. Transform and loader checks catch unusable inputs; they do not judge model quality. Optional contact/material estimates are runtime settings. No separate entry approval is needed.

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scripts/validate_scene.py \
  --assembly "${ASSEMBLY_JSON:?}" --config "${RUNTIME_CONFIG_JSON:?}" --output "${NEW_PREVIEW_DIR:?}"
```

Use `--check-inputs` only to debug inputs. Rendering uses the shared worker lock. `scene_definition.json` retains initial poses/settings even when previews reposition joints. Outputs: `scene.jpg`, reference comparisons, articulation previews, `validation.json` and an image index. `completed_requires_main_visual_review` means previews are ready, not approved. The preview tool runs no settling, connectivity, cavity or driven-motion tests. Keep mobility evidence with the review, outside the bundle. Do not alter historical evidence.

## Tabletop Stability

Verify each asset intended to rest on the tabletop using its final visuals, collisions, transforms and initial joint positions. Use the observed tabletop and gravity direction. Identify the intended load-bearing base, feet or rim; do not treat the mesh's lowest vertex as the support or place an intentionally stacked object directly on the table.

1. **Inspect the underside and tabletop contact at the delivered pose.** Compare the visual and collision geometry from an underside or low side view. In an articulated asset, inspect all links together: a drawer, door, fastener or generated hull that protrudes below the intended support can hit the table first, prop up one side or penetrate the table. Preserve real support features and reject defects that cause unintended point contact, floating feet, tilt or interference.
2. **Confirm stable rest in physics.** Using the exported resources, intended loading and runtime contact settings, let movable objects settle briefly under gravity without robot contact. Check that they come to rest on the intended support without visible rocking, tipping, persistent drift or significant penetration. A fixed root or a still render does not prove stability. For an asset meant to stand without anchoring but fixed in the runtime, verify the same support in a diagnostic copy with the root free; keep delivered settings unchanged if the support passes.
3. **Repair the cause before delivery.** Correct the offending geometry, link transform, collider or placement. Regenerate only affected collision pieces and recheck affected support and motion. Do not hide a protrusion by lifting the whole object, flattening intended feet, pinning the object or disabling collisions. Judge the defect by its effect at the asset's scale; do not impose a scene-wide clearance threshold.

Reuse valid support evidence from the assembled review or mobility check. Record the intended contact, a useful view and the settling outcome in the existing review, not a separate report. If relevant support remains unstable or unverified, report the gap and do not deliver the affected asset as ready.

## Skill-Development Usability Gate

Review direction, manipulation-critical dimensions, approximate scene layout and applicable tabletop stability. Check the delivered visuals and colliders against the available metric evidence where a change in grip, fit, clearance or support would affect the learned skill. Treat unverified critical geometry as a limitation, not a match. Accept harmless differences and reuse adequate evidence. One decision per object is enough.

For each visible feature that determines how the robot grasps an object, how a part fits into an opening, or where a load rests, compare its shape, attachment points and contact surfaces in the final export with the recorded RGB-D view. Reject the affected asset if its visual or effective collision geometry contradicts an observed feature; repair it and recheck the changed export before approval. Label only details the recording cannot resolve as estimates. Stable rest or successful joint travel does not establish that the structure matches.

Bind the decision to `validation_sha256`. When one assembled review covers every loaded asset, use `scene_review={approved:true,reason,evidence:[<preview-path>]}` and add exceptions in `objects`. Alternatively provide one entry per loaded ID in `objects`. Evidence paths are absolute or review-relative. Record physical outcomes in the review; the helper checks declared approval, coverage and evidence paths, not physics or visual quality:

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scripts/usage_checks.py \
  --validation "${VALIDATION_JSON:?}" --review "${REVIEW_JSON:?}" --output "${REVIEW_RESULT_JSON:?}"
```

Use `quality.require_rendered_sam3=true` only to clarify uncertain recognition. It is off by default and is not an automatic approval gate.

## Packaging

Run mobility checks with the joint damping destined for the bundle (`bundle_config.physics.joint_damping`), so packaging does not invalidate the evidence. Use the existing `prepare_agent_bundle` schema, resource layout, robot-base mapping and robot config. Keep reviews outside the bundle. Check closure and portable loading once; do not review identical copied assets again. At final delivery, report relevant source/result previews, approximations and reproduction steps.

If overriding simulator lighting, include the reviewed `render_settings.direction`, `render_settings.ambient`, and `render_settings.color` in the runtime scene. Otherwise omit the override or use an empty object. Package through [`prepare_agent_bundle`](../../../functions/scene_assets/docs/agent-bundle.md#coordinates-and-input-boundaries), which completes legacy RGB fields and rejects invalid lighting before publication.
