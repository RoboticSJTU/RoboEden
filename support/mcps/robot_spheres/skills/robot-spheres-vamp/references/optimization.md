# Optimization objectives, image edits and evidence

## Choose the objective before tuning

Identify hand/palm, fingers and contact pads from actual geometry, not Panda names. Their spheres must be completely inside original collision solids. The adapter applies `inner_links` to whole links: protect the entire hand when its lower region matters. Use a positive `inner_margin_m` (normally 10 µm), and check the whole assembly opening across joint limits. Other links require conservative outer coverage.

For grasping links, containment takes precedence over the outer-coverage objective below. Declare `inner_links` and `inner_margin_m` in generation/refinement options, import an explicitly inscribed seed, and preserve that policy on every refinement and rebuild. The tool never repairs inner radii outward. It checks a ball's center inside a closed source mesh and its radius against the nearest triangle distance; each ball must fit in one original collision element. Analytic spheres and boxes are supported; open meshes and cylinders without an analytic inner adapter are rejected.

A mixed candidate has `certificate.certified=false` (no full outer-surface certificate) and `policy_certified=true` only when outer coverage and inner containment pass. The build independently rechecks containment and rejects observed misses on outer links. `quality.json` keeps all intentional inner misses visible; they must not be relabeled as full coverage. Inner containment is preserved under every joint transform, while whole-assembly aperture/object tests must also include neighboring outer balls. Record original/baseline/new apertures, palm approach clearance, and representative objects over open/intermediate/closed poses. Inscribed spheres guarantee no extra obstruction from those links, not exact collision detection or identical contact boundaries.

Finite inscribed balls cannot exactly cover flat faces or corners; use original geometry for exact contact checks when required. Treat coverage and containment as constraints, not weighted objectives that can be traded away by a high IoU. Rank feasible candidates by the intended collision task:

1. Exposed original-mesh surface and interior misses; collision false negatives against independent reference geometry.
2. Collision false positives, configuration-space loss, sampled Cartesian workspace loss, and functional clearances such as gripper aperture.
3. Sphere count, native query latency, header size and compile cost.

Use a Pareto comparison if one candidate improves broad workspace but worsens the actual task clearance. Do not assume that lower per-link union volume guarantees a larger useful workspace, or that more spheres guarantee a tighter outer model.

The generic tool certifies triangle surfaces using convex-ball containment of all three vertices of subdivided triangles. Own-link and **fixed-connected** balls may cover a triangle. It uses float64, a small tolerance and a bounded subdivision budget; it is not an interval-arithmetic proof. It does not certify complete solid interiors or swept trajectories. Check independent interior samples and actual collision behavior as separate evidence.

The tool uses conservative circumscribed meshes for cylinder/sphere primitive mesh metrics; boxes and loaded mesh geometry retain their exact mesh geometry. Exact containment of an analytic sphere by a single model sphere is checked directly. This distinction matters for submillimetre tolerance claims.

## What to look for in images

Open every relevant section image at useful resolution. Focus on geometry that contacts the scene: base mounting footprint, elbow bulges, wrist/palm flat faces, finger contact faces and fingertips. Slice at additional locations or render in SAPIEN if the default centroid planes hide the suspected defect. Preserve a before/after image with a fixed view/scale.

- A large ball protruding past a flat face: move its center inward; try several smaller overlapping balls along the face or long axis instead of uniformly shrinking all radii.
- A local exposed corner: add a small ball or move a nearby center, then grow only the necessary radius. A global padding increase often discards useful clearance elsewhere.
- Many small balls inside a larger component's union: try removing them. For fixed finger/pad assemblies, local missing pad points can be harmless if the finger balls continuously cover them.
- A ball near a joint seam: do not accept another moving link's coverage based on one pose. Either retain own-link coverage or implement a conservative joint-interval support proof and separately recheck self-collision filtering. The MCP does not automatically prove moving-neighbor support; random poses alone are insufficient.
- A narrow gripper opening: include the entire opposing finger/pad assemblies. Measuring pads alone can falsely show a large improvement while finger-body balls still block the opening.

Try a small set of purposeful variants rather than an uncontrolled parameter sweep. Record center shifts in metres, radius changes, additions/deletions, and the geometric reason. Use the [refinement procedure](tools.md#manual-edits-and-pruning), evaluating without repair first and preserving the inner policy. Keep each candidate’s parent, rationale, sphere count and geometry/workspace images; inspect every outer-radius repair. A larger budget may backfire when a changed point-to-sphere assignment forces other balls to grow.

## Paired workspace protocol

Use identical input collision geometry, root transform convention, joint bounds, fixed finger positions, scene planes, self-collision masks, samples and voxel sizes for baseline and candidate. Use `comparison_fingerprint` as the mechanical check. Keep robot-to-table mounting contact exceptions explicit and local.

The original-mesh reference uses Coal BVH triangle self-intersections plus complete-containment checks for connected closed components. Environment constraints are support tests against allowed halfspaces. Current MCP scenes are planes/cells, not arbitrary object meshes; for a manipulation task also evaluate its actual objects or add a validated obstacle backend. Do not claim arbitrary-scene collision validation from a plane-only experiment.

For sampled configurations, let `R` be original-mesh-free states and `S` sphere-model-free states:

- **Configuration loss** = `|R \ S| / |R|`.
- **Unsafe accepts / false negatives** = `|S \ R|`.
- **Position workspace loss** = `1 − occupied_voxels(eef(R ∩ S)) / occupied_voxels(eef(R))`.

Unsafe accepts are never credited as recovered workspace. If `R` is empty the metric is undefined (`null`), not 0% or 100%. Check why the entire reference is rejected before optimizing. Report counts alongside percentages.

This is a static finite-sample feasible position domain with free orientation/redundancy, not fixed-orientation IK, continuous volume or path-connected reachability. Sample uniformly in joint space only as a practical paired protocol; it is not uniform Cartesian sampling. Start around 8k states for feedback, then increase to 32k–131k as useful; compare at 2.5/5/10 cm or sizes appropriate to the robot/task. Small robots/grippers need smaller voxels and may have a fixed EEF frame, making position-workspace loss uninformative. For such grippers use full-assembly aperture and approach-pose/object-clearance metrics instead.

Investigate scene-specific catastrophes separately: a sphere crossing a wall by 0.5 mm at a fixed base can invalidate every pose. Fixing that installation threshold can restore almost the entire sampled domain, but this is not evidence of a universal near-100% improvement. Do not average incompatible scene failures into one opaque score.

## Holdout and final acceptance

During tuning, use development seeds and images to choose edits. For final selection, evaluate both baseline and candidate with fresh surface/interior seeds and fresh joint samples; preserve failed holdout results if they motivate another repair. Once that set influenced tuning it is development data, not an untouched holdout. Repeat with a new seed for the revised final candidate.

Use a final checklist tied to actual risks:

- All original collision elements accounted for; root frame, scale, origin, and joint/coupling semantics correct.
- No observed exposed surface/interior misses on outer links; every inner ball contained with its declared inset. Report inner misses and non-watertight/primitive limitations separately.
- Report scene/self-collision false negatives, including intentional inner-approximation misses. Do not hide them with broad collision exclusions or claim conservative safety for an inscribed model.
- Workspace/clearance loss improved under the same protocol, or a documented task-specific tradeoff justifies the chosen candidate.
- The extracted gripper passes independently; removed arm links cannot supply coverage. Whole-finger aperture measured if tight grasp clearance is relevant.
- Generated kernel order mapped by names; native FK/self/environment checks pass on the exact final JSON/hash. Different robot topology should not reuse Panda masks or pose values.
- Final artifact paths and reproducible rebuild command provided; distinguish standalone C++ validation from Python binding installation, full planning, simulation or physical execution.

If further edits stop producing a clear improvement, preserve the best feasible candidate and report the bottleneck. “Zero observed misses” is not a promise of all possible contacts or numerical margins; report sample counts and measured worst errors.
