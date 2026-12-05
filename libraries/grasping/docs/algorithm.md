# Grasp Candidate Generation and Filtering

Applies to `roboeden-grasping` 0.2.2. This document explains how geometry, backing-plane inference, and network candidates enter the same scoring/collision pipeline. See the [API](api.md) for parameter types and returns, and the [Development Guide](development.md) for configuration locations.

Navigation: [Pipeline](#processing-pipeline) · [Support and center of mass](#support-and-center-of-mass-estimation) · [Backing-plane inference](#visible-backing-plane-and-opposing-contact-inference) · [Depth](#grasp-depth) · [Collision](#collision-semantics).

## Processing Pipeline

1. Read K from the named camera configuration and construct an RGB-D observation using input extrinsics.
2. Voxelize the scene and target, convert to collision PCDs, apply native self-filtering using capture-time gripper pose/joints, and exclude gripper pixels from the target.
3. Estimate a local support plane using valid depth outside the mask but near the target projection; gravity is fixed to world -Z.
4. Geometry constructs 3D closing axes and discrete roll candidates spanning a full revolution. With lateral position and orientation fixed, first derive the +Z insertion-depth upper bound from the configured three-segment outline, then solve the full sphere model's continuous first-collision boundary and take the shallower bound. After depth sampling, perform one batched VAMP open-pose check and restrict approach to the camera-visible side.
5. Reuse depth-stage bounds and VAMP results to check contact geometry, non-pad body/background collision during closing, score both first-contact patches, and deduplicate. Do not recheck open poses or the entire approach path.
6. If geometry returns no candidates, automatically try the free-space fallback: fit a visible backing plane immediately outside the mask and propose opposing-contact hypotheses from its local height sections. The plane may be vertical, tilted, or horizontal, without a fixed world orientation, but must lie behind the target and satisfy the depth-evidence conditions below. Hypotheses still pass approach/closing collision filtering and scoring against actual target/scene point clouds. If no reliable backing plane, verifiable side surface, or final candidate exists, and at least 30 filtered target points remain, call GraspGenX. Network confidence does not contribute to final scores.
7. Transform accepted poses to the camera frame and return them.

## Local contact directions and seating

The runtime uses only the observed target/scene and, where available, shallow section
hypotheses. It does not identify object classes or consult collision meshes of target
assets. The same RGB-D contact evaluator scores geometric, backing-plane and external
network proposals after depth adjustment. +X is jaw-to-jaw, +Z is approach.

* At each closing extremum, estimate a representative outward surface normal, preferring
  measured samples. Take the line between the two contact centroids as the preload
  direction, with opposite signs for the two fingers. For each side, compute the
  signed cosine between preload and inward normal. Its normalized friction reserve
  is `mu*cos(theta) - sin(theta)`. Use the worse reserve; never average away a bad side.
* Veto a contradictory pair only when both sides have at least three observed samples,
  coherent normals, and even their angular spreads leave the two opposing friction
  cones disjoint. This tests the feasibility of an opposing preload, not full force closure.
  Fit from an inferred or hidden face alone is not evidence of impossibility.
* Count occupied pad cells, not raw sample density. Use the weaker side's average
  distance behind the usable fingertip as seating depth. A fully observed pair with
  one side entirely confined to the last configured surface cell is rejected. A
  narrow, well-seated strap is not rejected just for being thin.
* The RGB-D score combines local contact quality (0.25), the worse friction reserve
  mapped to [0,1] (0.25), weaker-side seating (0.20), depth of the observed local
  surface inside the jaws (0.20), and relative bilateral patch overlap (0.10).
  An additional soft penalty applies only to the combination of measured bilateral
  evidence, shallow seating and a negative friction reserve. Zero projected overlap
  or a single occluded side alone is not a rejection. The fully observed point-cloud
  path retains its stricter admission checks. Runtime scores are not measurements
  of contact pressure, material friction or dynamic slip.

## Support and Center-of-Mass Estimation

Search nearby background outward from the observed target's XY extent, excluding mask-boundary mixing, points above the observed target-bottom range, and distant background.
Batch-test candidate support points with RANSAC planes, requiring upward normals, bounded tilt, enough inliers, and angular coverage; refine using inlier fitting. These constraints estimate support in the primary geometry stage, not backing-plane orientation in the free-space fallback.
Bottom height is the fitted plane's height at the target XY center. No object assets, mass, ground-truth bottom surface, or configured reference world pose are used.
Center of mass is estimated by weighting equal-density height columns between observed surfaces and the estimated bottom. This is a visible-geometry proxy; hidden cavities and real material distributions are not recovered.

If support estimation fails, primary geometry still uses visible surface points and normals directly, without constructing height columns, a hidden bottom, or sectional sidewalls. The diagnostic center is then the spatially downsampled visible-surface center. It is not used for ranking. Empty results may still enter the independent backing-plane stage below. GraspGenX fallback candidates undergo the same visible-surface scoring and collision filtering.

These planes do not create infinite-halfspace collision constraints; the environment always comes from actual PCDs. Geometry, free-space, and network candidates solve depth along their own +Z approach axes, without moving laterally along support normals. The historical lever-arm diagnostics use world −Z; they never alter admission or rank.

## Visible Backing Plane and Opposing-Contact Inference

With default `proposal_strategy="lazy"`, `generate()` uses `geometry → free_space_backup → graspgenx_ranked`, returning as soon as a stage has candidates without mixing rankings with later stages. Optional `proposal_strategy="all"` collects verified results from each branch, then jointly ranks and deduplicates. Resource errors still propagate; only valid empty results trigger fallback.

The backing plane is one dominant plane fitted in a 3–16-pixel ring outside the mask, not the object's true rear surface. RANSAC uses 256 deterministic samples, a 1.5 mm inlier threshold, at least 50 inliers, and at least 60% inlier fraction. Its normal faces the camera; target points must have a median signed distance of at least 4 mm from the plane. Targets behind or flush with it fail this condition.

Construct an observed height field and shallow sectional sidewalls in the backing-plane frame. A contact hypothesis's own projection cannot lie more than 1 mm in front of measured depth. After offsetting 6 mm along the sidewall outward normal, the depth ray must show at least 2 mm of visible free space. Invalid depth, out-of-image projection, or foreground occlusion is not free-space evidence. Only hypotheses passing these checks enter candidate construction.

Inferred sidewalls participate in contact scoring; collision checking still uses actual observed target and scene clouds, never substituting hypotheses for observations. The fallback's center-of-mass proxy comes from the visible-surface center, not backing-plane-filled volume. All candidates still undergo camera-side approach constraints, open-approach-segment checks, and closing non-pad body/background collision checks. Any stage may return empty. Fitting a plane of arbitrary orientation does not guarantee a feasible grasp in that direction or recover a complete hidden shape or multiple backing planes.

## Grasp Depth

`[grasping].depth_relaxation_m` is a finite nonnegative real in meters, default `0.0`.
First construct three line segments from existing sweep configuration and analytically solve their first-intersection upper bound against target/scene point spheres.
Point-sphere radius is shared `point_radius_m`. Then solve the first-intersection boundary of the full gripper sphere model at maximum opening.
Depth cannot exceed the shallower bound. Both layers share root-frame point transforms; sphere/point narrow phase uses XY-grid pruning,
not per-depth sampling or binary collision search. Retain a 0.01 mm numerical gap before each finite boundary, without adding `clearance_m`.
The deepest pose is immediately before first collision, constrained jointly by the outline and published sphere model, reachable from outside along a straight line. It cannot pass through a collision region to select a gap behind it.
A layer with no intersection adds no constraint; reject the candidate if neither layer has a finite boundary.

The configured outline may limit depth before the sphere model; do not describe that shallower boundary as the deepest pose allowed by the sphere model alone.
Target and scene clouds are merged/deduplicated only once; geometry, free-space, and network ranking branches share the depth entry point.

When the infinite ray first intersects geometry upstream of an observed contact, the finite-contact branch instead keeps a collision-free original endpoint, or resolves a local collision with the configured bounded lift and clearance. The caller must still check its finite motion. For this branch the zero-offset reference is the collision-cleared local endpoint, not the unpadded sphere boundary.

By default only the zero-offset depth is used. With a positive relaxation value, each retained orientation gets its zero-offset depth, one uniformly random shallower offset determined by `seed`, and the relaxation endpoint. Samples retreat only along -Z within `[0, depth_relaxation_m]`. Each branch's total depth candidates remain within `max_candidates`, so relaxation reduces the number of original orientations retained. Budgets of 1/2 use only the deepest / both endpoints, respectively. Each depth independently passes contact, closing checks, and deduplication. Endpoints may lose contact and be discarded; not every orientation is guaranteed all three depths. The geometric-surface path centers contacts before depth solving, performs no later lateral movement, and rejects candidates losing symmetric contact.

## Collision Semantics

Open states use the profile's maximum opening. Depth samples are queried in one native VAMP SIMD batch,
directly transforming a fixed sphere model without building large per-pose sphere arrays. The analytic first-intersection boundary constrains the entire +Z approach ray;
thereafter depth-stage batch results are reused without repeated open-pose checks or pointwise approach replay.
`approach_m` and `collision_spacing_m` configure the independent approach-validation tool. Closing to predicted first-contact width uses 5 discrete states.
Closing checks against the target include only non-pad spheres, without obstacle-radius inflation of original target observations; background checks include all spheres and retain obstacle radius.

Closing is a discrete sphere-model check, not a guarantee of continuous closing sweep safety, unseen-backside safety, whole-robot reachability, or actual grasp stability.
Depth applies to input point spheres, the configured three-segment outline, and the published gripper sphere model. Three segments are not the full gripper volume,
and do not promise coverage of arbitrary differences between source meshes and the sphere model. `proposal_strategy="all"` merges verified poses and geometric scores across branches and jointly ranks/deduplicates without repeating depth, contact, or closing checks.
