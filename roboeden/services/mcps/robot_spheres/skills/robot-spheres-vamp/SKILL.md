---
name: robot-spheres-vamp
description: Prepare sphere-collision URDFs and validated Cricket/VAMP headers when adding a robot or explicitly regenerating its collision model, including its standalone gripper. Do not use for routine collision detection, grasp filtering or motion planning.
---

# Robot sphere collision and VAMP

Use this skill for a new robot or an explicitly requested collision-model regeneration. Routine collision, grasp filtering and planning use existing verified `runtime/resources/robots` artifacts.

## Essential invariants

- Read `capabilities` and `inspect_robot` first; use their runtime and paths. Preserve the expanded URDF's collision elements, mesh scales/origins, names and joint semantics. Resolve `package://` explicitly; do not substitute visual meshes or add a mount without a task requirement.
- Spheres are `[x,y,z,r]`, in metres, in the owning link frame. Transform world geometry by `inverse(T_world_root)` for fixed-base environment queries; standalone gripper queries use its actual root pose from full-robot FK. Map states through the generated `kernel_joint_order`, not XML order.
- Protect grasping space: hand/palm, fingers and pads use contained spheres; other links retain conservative outer coverage. Never enlarge inner spheres to fill corners. Report intentional inner misses; this is not whole-robot conservative collision safety. Read [mixed-policy checks](references/optimization.md#choose-the-objective-before-tuning) before fitting or editing.
- Keep successful bundles immutable; edits create new candidates outside them. Job IDs, generated files and sampled 100% coverage alone do not establish success. Inspect terminal status, original-collision geometry checks and actual section images.

## Workflow

1. **Inspect and prepare.** Check missing resources and supported joints. Copy external source packages into `runtime/resources/robots/<robot>/` before publication, preserving originals. See [input and generation](references/tools.md#inspect-and-generate).
2. **Generate a candidate.** Call `start_spherization`, poll `get_job`, then inspect `quality.json`, `certificate.json` and `sections*.png`. Correct failed jobs before retrying; cancel obsolete ones. The sphere budget is per collision element, not per link.
3. **Optimize and verify.** Follow [optimization and validation](references/optimization.md): enforce inner/outer constraints, then reduce false rejection/workspace loss, then count and cost. Use paired scenes, image-guided edits and fresh final samples. Stop at task tolerances or when useful local improvements cease; report limits.
4. **Extract the gripper if required.** Use its actual root, filtered SRDF and independent coverage/build checks; removed arm links cannot supply coverage. See [standalone gripper](references/tools.md#standalone-gripper).
5. **Prepare carried-object policy when needed.** Before binding publication, configure the verified gripper subtree and read the required [attachment checks](references/tools.md#carried-object-collision-policy). Do not implement exemptions by shrinking geometry or disabling physics contacts; test the compiled policy before delivery.
6. **Build and publish.** Use explicit EEF/class/exclusions and require a successful FK/collision report. Register the output stem in `robot_config.json`, then publish using the matching build job and await success. Read [build](references/tools.md#generate-and-compile) and [publication](references/tools.md#publish-and-rebuild) first; do not silently replace installed modules. Explicitly requested replacement permits `replace_existing=true` without another approval step.

## Delivery

Final artifacts live beside the source URDF; exact files are listed in [layout](references/tools.md#output-layout). Deliver paths, joint/frame conventions, sphere counts, geometry/workspace evidence, images, limitations and rebuild commands. Distinguish C++ header validation from Python bindings, planning and physical execution.

Use `<stem>_rebuild.sh` only for unchanged spheres. Geometry changes require refinement, evaluation, build and publication again. Intermediate candidates and logs stay in MCP job directories.
