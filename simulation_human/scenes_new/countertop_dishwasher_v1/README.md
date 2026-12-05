# Countertop dish stand and air fryer (dw001)

The air fryer stands to the left of the dish rack; their fronts angle inward by 13 degrees. The rack is 25 mm farther right than the original narrow stand to clear the fryer. The pink plate starts upright in the leftmost upper bay. The two loose tabletop plates form a staggered stack: lagoon at the bottom and pale yellow on top. Each plate is 160.8 mm across and 25.5 mm high. Its flat central well blends into a broad, gently rising shoulder and a rounded lip; concentric bands of convex collision pieces preserve the hollow profile. Their different exposed rim arcs remain visible from the calibrated external and wrist cameras. The blue bowl sits front-left on the fryer lid and the lagoon bowl sits back-right, each resting directly on the lid; the pink bowl remains on the lower tray. The two egg tarts remain on the worktop outside the tray path.

[Initial scene](initial.png) · [Staggered plate stack](plate_stack.png) · [Rack detail](rack_detail.png) · [Lower tray fully open](loaded.png) · [Air fryer basket open](basket_open.png)

- **Upper tier:** five vertical eucalyptus-green dividers form four bays at 92.5 mm pitch. The outer dividers sit directly above the side frame posts; the top fascia and both wave strips finish flush with the outer divider edges (379.9 mm overall). Each U-shaped divider sits on the two cradle crests, with 84 mm between front and rear foot centres. Its 9.9 mm round section matches the width of each wave strip. Paired wells centre each plate between neighbouring dividers.
- **Lower tier:** shallow 348 × 254 mm tray with room for four 91.8 mm bowls in a 2 × 2 layout. A single prismatic joint guides it toward the robot by 300 mm; the rear edge then clears the front posts. Two side-mounted channels guide the moving tongues, with 54 mm of longitudinal overlap at full extension. The tray underside clears the worktop by 43 mm; only the fixed stand has feet. The central wooden pull has a 20 × 20 mm section, 126 mm between posts and about 50 mm of finger clearance behind it.
- **Air fryer:** independently moving 151 mm basket and front timer. A 20 × 27 mm arrow in the handle bracket’s charcoal grey on the rotating dial and a matching stripe around its edge indicate rotation in oblique views. The fixed scale, collision geometry and joint are unchanged. Nothing moves on startup.

## Position variant

[Scene configuration](config_01_relayout.json) · [Settled overview](preview_01_relayout.png)
· [Variant tasks](variants/relayout/test_tasks.txt).

The dish stand and air fryer exchange stations. The beige plate starts upright
in the rack; the pink plate rests on the green plate on the fryer lid. The two
former lid bowls and both tarts rest on the worktop, outside the projected
full-travel envelopes of the lower tray and fryer basket. The pink bowl stays
in its original lower-tray seat. Only the plate-transfer instruction changes.

Verify the initial supports, camera visibility and complete joint sweeps with
the robot parked at its deployed home pose:

```bash
python simulation_human/scenes_new/countertop_dishwasher_v1/check_relayout.py --output runs/scene_layout/dw001-relayout
```

## Recolor variant

[Scene configuration](config_02_recolor.json) · [Overview](preview_02_recolor.png)
· [Variant tasks](variants/recolor/test_tasks.txt).

The recolor uses the original layout and slightly warm directional light with
neutral fill. On the rack, deep navy dividers contrast with ochre cradles and a
powder-blue frame. The seafoam lower tray, walnut-colored timber grip, steel
brackets and charcoal feet retain distinct finishes. The terracotta plate
starts upright; its stacking target is blue. Appearance changes only: meshes,
contact geometry, joint limits, camera calibration and placements are unchanged.

```bash
S=simulation_human/scenes_new/countertop_dishwasher_v1
python "$S/check_recolor.py" --output runs/scene_layout/dw001-recolor
python "$S/check_timer_index.py" --config "$S/config_02_recolor.json" --output runs/scene_layout/dw001-recolor-dial
```

## Shape variant

[Scene configuration](config_03_shapes.json) · [Overview](preview_03_shapes.png)

The macaron fryer has a tiered, rounded strawberry shell and a flat peach lid.
The basket face is planar; its 30 mm vertical grip, hollow interior and dial
axis are unchanged. The charcoal arrow and rim stripe turn against fixed ticks.
On the rack, each mint divider has parallel vertical lower legs with a 42 mm
semicircular crown. The legs sit on apricot waves with a 25 mm crest-to-trough
height (original: 16.5 mm). A plum tubular pull provides a straight 90 mm grasp
span. The bay pitch, lower tray floor and both slider strokes are unchanged.
Plates are 154.4 mm across and bowls are 95.9 mm across. The original five
instructions apply: the pink plate and pale yellow target retain their colors.

Regenerate only the variant furniture, then check initial support and travel,
timer readability and a separate loaded fixture. The last test releases all
three plates, three bowls and both tarts onto their task supports before
cycling the sliders with joint drives, not with an autonomous grasp.

```bash
S=simulation_human/scenes_new/countertop_dishwasher_v1
O=runs/scene_layout/dw001-shapes
python "$S/prepare_shapes.py"
python "$S/validate.py" --config "$S/config_03_shapes.json" --hz 2000 --initial-only --output "$O"
python "$S/check_timer_index.py" --config "$S/config_03_shapes.json" --output "$O/dial"
python "$S/check_shapes_load.py" --output "$O/load"
```

## Run the experiment

From the repository root, in the RoboEden SAPIEN environment, use the canonical run ID below on a clean start (choose a new ID if its output already exists):

```bash
S=simulation_human/scenes_new/countertop_dishwasher_v1
ID=dw001
python simulation_human/functions/serve_scene.py "runs/simulation_human/$ID" \
  --public-output "runs/capture_public/$ID" \
  --scene-config "$S/config.json" --scene-builder "$S/build.py" \
  --robot-selection robot.toml --camera-config "$S/cameras.json" \
  --initial-joints "$S/initial_joints.json" --camera-name wrist \
  --capture-config stages/capture/config/capture.json \
  --demo-config "$S/demo.json"
```

On request, `dish_stand / rack_slide` demonstrates full extension and return. The air fryer still demonstrates `basket_slide` and `timer_turn` independently. See the [startup prompts](../../../docs/scene-runs/scenes-new/README.md#dw001).

## Render the initial camera views

In the same environment, render the configured external and wrist cameras at reset without starting an experiment:

```bash
S=simulation_human/scenes_new/countertop_dishwasher_v1
python "$S/preview.py" --output runs/scene_layout/dw001-initial-views
# Drive only the timer and compare its index at 0, 30, 60 and 90 degrees.
python "$S/check_timer_index.py" --output runs/scene_layout/dw001-dial-index
```

## Reproduce the physical checks

```bash
python "$S/validate.py" --output runs/scene_layout/dw001-rack-review --hz 2000 --initial-only
```

With the FR3 parked at its initial pose, the fixture settles the tabletop and checks the full 300 mm tray demonstration out and back, inspecting native contacts at every physics tick. A small validation-only force seats the tray at each hard stop. The tray's guide contact with the stand and its support contact with the pink bowl are expected; contacts between the moving tray or pink bowl and other bodies fail the check. The fryer is closed during the sweep, then the fryer basket extends and returns with external contacts checked at every physics tick. The timer is exercised independently. Omit `--initial-only` to also run the separate full-capacity FR3 grasp fixture, which adds a fourth loose plate and a fourth bowl, then attempts to extend and return the loaded tray through finger contact alone. That separate fixture has not passed at the current rack position. The tray sweep is a simulation check, not an autonomous grasp or real-hardware test.

## Rebuild assets

`python "$S/appliance/prepare.py"` regenerates the collision URDF and the two GLB render skins (enamel tube bends, pressed pan, stainless side slides and procedurally grained wood). Use `python "$S/prepare_countertop.py" --only plates` to rebuild just the four plate finishes and their shared collision shell without rewriting other assets. No external cabinet assets are required.
