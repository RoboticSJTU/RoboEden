# Modeling Complete Parts

## Preserve the Accepted Model

Keep usable SAM3D exterior geometry in the final link visuals. Split parts and add handles, cavities, joint boundaries and interior walls only where missing. Preserve unaffected corners, silhouettes, panel contours, proportions and appearance. A source hash, matching bounds or support plane is not proof.

For a cabinet, retain the shell and panel contour while opening the required region; rebuild a bad rear panel locally. Replace the whole object only if broadly unusable and local edits cannot recover it. Record why; simpler authoring or collision generation is not sufficient.

## Cuts and Completion

Infer membership from observed motion, geometry and appearance. One link may contain disconnected surfaces; connected triangles may cross a joint. Use current geometry, not historical face indices. Keep a traceable initial split and record additions, removals and replacements after edits.

Use plane cuts, booleans or local reconstruction; face-centroid classification alone leaves stair steps. Remove slivers and faces spanning parts. Complete wall thickness and boundary surfaces without closing the intended cavity. Inspect geometry, not just shading. A separate closed wall with a deliberate attachment is acceptable if documented; overlapping sheets are not a continuous wall.

## Appearance and Coordinates

Preserve UVs, materials, sharp edges and node transforms. Reopen and render exports to catch axis, normal and material changes. Do not smooth structural edges or use shading to hide geometry. Use new paths to avoid stale previews.

Use one metric object frame and record `T_urdf_input` and `T_world_root`. Apply each scale/conversion once. Axes are joint-local; prismatic limits use metres and revolute limits radians. Bind zero states to observed references.

## Collision and Physics

Generate [CuACD default](../../../references/collisions.md) collisions from complete metric link visuals. No category shells or single hulls that fill functional cavities. The URDF route bakes visual origins/scales once, returns link-local pieces and leaves the source unchanged. Inspect openings and pass [physical mobility](mobility.md); fix overlap, protruding hulls or obstructions at Reconstruction, not with disabled collisions or more robot force.

After part splitting, inspect the assembled underside in the delivered rest configuration and at any relevant joint pose that approaches the table. A non-supporting link or its collision hull must not hang below the intended feet or base and become the first tabletop contact. A fixed root can mask this defect; follow the [tabletop stability check](../../../references/validation.md#tabletop-stability).

Infer joint type, direction and travel from recorded motion. Document estimated thickness, support, mass, inertia, friction and effort. Compute geometry-based inertia in the correct frame and retain loader settings URDF cannot express. An ideal joint does not establish real support capacity, friction or robot operability. Follow the [delivered-dynamics rule](mobility.md#deliver-the-mechanism-not-the-test-drive): initial joint position is not evidence of a restoring spring, and holding or closing under demonstration control does not establish passive behavior. Do not claim an ordinary constrained joint models removal or derailment.
