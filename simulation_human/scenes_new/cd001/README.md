# Cabinet, drawers and tabletop objects

Two closed, fixed-root articulations on the PB002 table with its width increased from 1.08 to 1.38 m. Depth, height and thickness are unchanged. Eleven independent dynamic props are distributed across the cabinet shelves, furniture tops and tabletop. The empty four-hook rack stands freely toward the back of the fixed drawer-stack top, outside the cabinet and drawer openings. Left and right are as seen from the robot looking over the table (+X forward, +Y left). The calibrated FR3 base, wrist/fixed cameras and initial joints are unchanged.

| Furniture | Source | Bottom-center (x, y, z), m | Yaw | Scale |
|---|---|---|---:|---:|
| Sliding cabinet | PB002 | (0.755, +0.390, 0.800) | −75° | 1.0 |
| Two-drawer stack | Lower two PB003 tiers | (0.780, −0.190, 0.800) | −73° | 1.0 |
| Four-hook rack | PB005 wooden rack with CD001 curved hooks | (0.7972, −0.1847, 1.000) | −50° | 1.0 |

The cabinet and drawer-stack centers are 580 mm apart laterally and only 25 mm apart in depth. The cabinet front turns 10° toward the base relative to PB002. The drawer front turns 17° from straight-on toward the fixed external camera. The two-tier case at the original PB003 scale is 210 × 180 × 200 mm, excluding protruding knobs. The original meshes are shared read-only. The builder writes a run-local URDF retaining the source dimensions, masses and 120 mm travel for each drawer. Only the bottom rose and middle lavender tiers are retained; the yellow tier is removed from the derived articulation. The original two presets are unchanged.

| Location | Contents |
|---|---|
| Cabinet top | Green-wheeled bunny racer, steel analog watch and blue tape roll. The tape sits at the robot-facing edge, with its outer rim 6 mm inside the front lip. |
| Cabinet right shelves | PB002 herb jar on the upper shelf; lower shelf empty |
| Drawer-stack top | Empty rack only; its 130 mm base bears on the fixed top, not on a moving tray |
| Tabletop in front of the drawers | Yellow toy school bus and sleeved eraser |
| Front tabletop | Mint smartwatch in front of the graphite tape roll, amber tape roll and upright wine bottle on the robot-view front left of the cabinet, away from the door pull |

The two [closed-loop watch packages](assets/watches/README.md) replace the mugs. The analog watch uses the former green mug's cabinet-top slot; the smartwatch sits on the table with its aperture center 115 mm closer to the robot than the graphite tape center, at the same Y. Both rest on a case flank and bracelet edge. In the config, `T_slot_object` is a rigid transform in the yawed slot frame: it centers the aperture at the requested XY and places the lowest collider on the surface before the normal 1 mm release clearance. The rack starts empty. For the previous layout, use the [runnable mug backup](../cabinet_drawers_v1_mugs_backup/README.md).

Each [tape roll](../../scenes/assets/mini_tape_v1/README.md) is 46 mm across and 10 mm high. Stacking all three uses 30 mm of the 66 mm clear height in either 180 × 155 mm tray. Both loaded trays close and reopen in independent physics fixtures; [see the upper tray after reopening](tape_stack.png). Either toy or the eraser also fits individually. The 209.1 mm wine bottle fits upright in the 251 mm left bay, not in either 121.5 mm right tier. The toy, eraser and bottle fits are dimensional checks.

The cabinet door and both drawers move only horizontally. The preset does not continually apply redundant zero gravity efforts to these fixed-root articulations while idle, allowing their supported props to sleep. The actuated joint limits, source visual meshes and drawer trajectories are unchanged.

Initial views with the two watches and curved hooks: [external](preview_external.png) · [wrist](preview_wrist.png) · [overview](preview_overview.png). The rack starts empty and is fully visible from the external and overview cameras. The wine bottle is fully visible in all three views, with at least 74 px to the nearest image edge. Both drawers start empty and closed.

The four hooks retain the PB005 mounting points and azimuths. Each 8 mm rod runs horizontally for 62.4 mm (upper pair) or 48 mm (lower pair) from its mount, then turns upward through a 16 mm radius bend and ends in a 10 mm vertical lip. The tips are flat with a small bevel and no ball. Separate convex collision slices follow the curve so a watch band can pass over the tip and slide onto the shelf. [Gripper threading the steel watch onto a hook in an isolated fixture](preview_hooks.png).

The rack's existing 130 mm × 12 mm base collider keeps its steel-equivalent density of 7800 kg/m³. In SAPIEN the rack weighs about 1.26 kg with a center of mass about 19 mm above the base underside. The empty rack recovers from 45° release tilts about both horizontal axes in an isolated 2000 Hz test; the unweighted control falls over. Run `python -m pytest tests/test_stand_ballast.py -k cup_rack` from the repository root.

## Position variant

[Stage 4 third-person preview](preview_01_relayout.png) · [Scene config](config_01_relayout.json).
From the robot, the two closed drawers and the rack are on the left, and the cabinet
is on the right. The door starts at its right joint limit (0.25 m), exposing the tall
left bay. The bottle stands on the tabletop in front of and to the right of the cabinet.
The bunny racer, blue tape and analog watch moved from the cabinet top to the table;
the bus, eraser, graphite tape, amber tape and smartwatch moved to the cabinet top.
The herb jar remains inside the right upper shelf, behind the door.
The original scene and camera calibration are unchanged.

Check the settled initial camera frames, stability and joint travel from the repository root:

```bash
python simulation_human/scenes_new/cd001/check_relayout.py --output runs/scene_layout/cd001-relayout
```

## Color variant

[Stage 4 preview](preview_02_recolor.png) · [Config](config_02_recolor.json) ·
[Variant instructions](variants/recolor/test_tasks.txt). All placements, joint starts,
collision shapes and cameras follow the original, not the position variant.
The cabinet uses sage-green paint, the rack uses honey maple, and the tabletop is
warm walnut. Instructions identify the lower teal drawer and upper terracotta
drawer. A warm, slightly dimmer key light comes from the front left of the robot;
neutral ambient fill keeps the cabinet interior legible. Object identifiers refer to the original objects, not their new colors.

To render both layouts from the same viewpoints and check that the furniture and
every prop changed visibly, use
`python simulation_human/scenes_new/cd001/check_recolor.py --output runs/scene_layout/cd001-recolor`.

## Shape variant

[Third-person preview](preview_03_shapes.png) · [Config](config_03_shapes.json) ·
[Variant tasks](variants/shapes/test_tasks.txt). The cabinet is shifted laterally 120 mm toward the drawers
relative to the original preset, with its original fore-aft coordinate; its supported props
move with it. The camera calibration is unchanged. A variant-specific initial arm pose gives the
wrist camera more distance so the taller rack still fits in the image; use
`variants/shapes/initial_joints.json` instead of the original joint file.
The drawer footprint retains its 1.06 scale. Each tier is 129.32 mm tall (22%
taller than the earlier shape variant); the rack rests on the 258.64 mm top.
Each T-pull has a single central 12 mm diameter stem supporting a 48 mm
round-ended crossbar. The bar axis remains 14 mm below the top of the front
panel, with 22.5 mm clearance behind either free end. The layout check projects
the full pull into both initial robot views and rejects table pixels in its box.
The sliding door has a 28 mm round ivory knob and a horizontal slide-direction
mark. It starts 30 mm left of the right stop, leaving a visible opening at the
right edge. The left shelf and spice jar remain visible. Only the right bay
accepts the upright bottle.
The rack retains its curved hook design (8.5 mm instead of 8 mm diameter).

The racer uses the packaged TS001 alternate model. A 63 mm berry-hooded figurine
lies face up on open tabletop near the middle of the robot workspace, outside
the travel of both drawers. The jar
uses the golden spice jar with a slightly oval body. The other derivatives
retain original textures and matched contact geometry: wider tape cores, a
chisel-ended eraser, a sloping-shoulder bottle, and reshaped watch cases with
open wristbands. No external assets are fetched during startup.

Verify all three initial views, settled poses, door and drawer pull geometry, and
joint travel: `python simulation_human/scenes_new/cd001/check_relayout.py --variant shapes --output runs/scene_layout/cd001-shapes`.

Check a physical two-finger pickup from the deployed home pose:
`python simulation_human/scenes_new/check_tape_pinch.py cd001 hooded_figurine --output runs/scene_layout/cd001-shapes-figurine-pinch`.

## Run the experiment

From the repository root in the RoboEden environment, use `cd001` if the output directories are unused. For a fresh experiment alongside existing outputs, choose a different run ID without changing the preset path:

```bash
S=simulation_human/scenes_new/cd001
ID=cd001
python simulation_human/functions/serve_scene.py "runs/simulation_human/$ID" \
  --public-output "runs/capture_public/$ID" \
  --scene-config "$S/config.json" --scene-builder "$S/build.py" \
  --robot-selection robot.toml --camera-config "$S/cameras.json" \
  --initial-joints "$S/initial_joints.json" --camera-name wrist \
  --capture-config stages/capture/config/capture.json \
  --demo-config "$S/demo.json"
```

[`demo.json`](demo.json) enables demonstrations only on request. Select `cabinet / door_slide` for the sliding door, `drawers / rose_drawer_slide` for the lower drawer, or `drawers / lavender_drawer_slide` for the upper drawer. The rack is a free rigid body without a driven joint. See the [copyable startup prompts](../../../docs/scene-runs/scenes-new/README.md#cd001).

## Reproduce the stability and travel checks

Use the RoboEden SAPIEN environment from the repository root:

```bash
python simulation_human/scenes_new/validate_layout.py cd001 --output runs/scene_layout/cabinet-drawers-review
```

The check records 15 s at 20 RGB frames/s after 5 s of settling at 2000 Hz. It measures rigid-body and joint drift, verifies the full rack silhouette in both fixed review cameras, probes the rack footprint against the fixed drawer top, and checks independent full open–close cycles for the door and both drawers after recording. The independent loaded-tray fixtures write `stack_fit.json` with measured endpoints and stack clearance. Use `--seconds 0` for startup pictures and travel checks without a video. Paths in `deployment.json` are relative to this preset.

For the contact-driven FR3 gripper test on one upper and one lower hook, see the [watch fixture](assets/watches/README.md). It is separate from the scene's initial placements and does not certify arm reachability.

## Reproduce a tape pinch

The tabletop tape placements are unchanged; only the blue roll on the cabinet top moved. The [original pinch evidence](../cabinet_drawers_v1_mugs_backup/tape_pinch.png) is from the mug layout, not a new test of a watch grasp. To rerun the known-pose tape check in the watch layout:

```bash
python simulation_human/scenes_new/check_tape_pinch.py cd001 amber_tape_roll --output runs/scene_layout/cd001-pinch
```

Use `graphite_tape_roll` to check the other tabletop placement.
