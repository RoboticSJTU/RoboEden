# Kitchen Counter (`dw001`)

[Task instructions](test_tasks.txt) · [Scene configuration](config.json) · [Cameras](cameras.json) · [Initial joints](initial_joints.json)

Select `--scene dw001` with the [planning CLI](../../../README.md#quickstart).
The host uses [the scene builder](build.py) for the original simulation.
The [comparison protocol](../../../stages/evaluation/README.md) covers the five
instructions in this directory. Keep the scene description and private
state outside the planner and the offline workers.

## Scene layout

The air fryer stands to the left of the dish rack; their fronts angle inward by 13 degrees. The rack is 25 mm farther right than the original narrow stand to clear the fryer. The pink plate starts upright in the leftmost upper bay. The two loose tabletop plates form a staggered stack: lagoon at the bottom and pale yellow on top. Each plate is 160.8 mm across and 25.5 mm high. Its flat central well blends into a broad, gently rising shoulder and a rounded lip; concentric bands of convex collision pieces preserve the hollow profile. Their different exposed rim arcs remain visible from the calibrated external and wrist cameras. The blue bowl sits front-left on the fryer lid and the lagoon bowl sits back-right, each resting directly on the lid; the pink bowl remains on the lower tray. The two egg tarts remain on the worktop outside the tray path.

- **Upper tier:** five vertical eucalyptus-green dividers form four bays at 92.5 mm pitch. The outer dividers sit directly above the side frame posts; the top fascia and both wave strips finish flush with the outer divider edges (379.9 mm overall). Each U-shaped divider sits on the two cradle crests, with 84 mm between front and rear foot centres. Its 9.9 mm round section matches the width of each wave strip. Paired wells centre each plate between neighbouring dividers.
- **Lower tier:** shallow 348 × 254 mm tray with room for four 91.8 mm bowls in a 2 × 2 layout. A single prismatic joint guides it toward the robot by 300 mm; the rear edge then clears the front posts. Two side-mounted channels guide the moving tongues, with 54 mm of longitudinal overlap at full extension. The tray underside clears the worktop by 43 mm; only the fixed stand has feet. The central wooden pull has a 20 × 20 mm section, 126 mm between posts and about 50 mm of finger clearance behind it.
- **Air fryer:** independently moving 151 mm basket and front timer. A 20 × 27 mm arrow in the handle bracket’s charcoal grey on the rotating dial and a matching stripe around its edge indicate rotation in oblique views. The fixed scale, collision geometry and joint are unchanged. Nothing moves on startup.
