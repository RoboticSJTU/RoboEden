# Cabinet & Drawers (`cd001`)

[Task instructions](test_tasks.txt) · [Scene configuration](config.json) · [Cameras](cameras.json) · [Initial joints](initial_joints.json)

Select `--scene cd001` with the [planning CLI](../../../README.md#quickstart).
The host uses [the scene builder](build.py) for the original simulation.
The [comparison protocol](../../../stages/evaluation/README.md) covers the five
instructions in this directory. Keep the scene description and private
state outside the planner and the offline workers.

## Scene layout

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

The two [closed-loop watch packages](assets/watches/README.md) replace the mugs. The analog watch uses the former green mug's cabinet-top slot; the smartwatch sits on the table with its aperture center 115 mm closer to the robot than the graphite tape center, at the same Y. Both rest on a case flank and bracelet edge. In the config, `T_slot_object` is a rigid transform in the yawed slot frame: it centers the aperture at the requested XY and places the lowest collider on the surface before the normal 1 mm release clearance. The rack starts empty.

Each [tape roll](../../scenes/assets/mini_tape_v1/README.md) is 46 mm across and 10 mm high. Stacking all three uses 30 mm of the 66 mm clear height in either 180 × 155 mm tray. Either toy or the eraser also fits individually. The 209.1 mm wine bottle fits upright in the 251 mm left bay, not in either 121.5 mm right tier. The toy, eraser and bottle fits are dimensional checks.

The cabinet door and both drawers move only horizontally. The preset does not continually apply redundant zero gravity efforts to these fixed-root articulations while idle, allowing their supported props to sleep. The actuated joint limits, source visual meshes and drawer trajectories are unchanged.

The four hooks retain the PB005 mounting points and azimuths. Each 8 mm rod runs horizontally for 62.4 mm (upper pair) or 48 mm (lower pair) from its mount, then turns upward through a 16 mm radius bend and ends in a 10 mm vertical lip. The tips are flat with a small bevel and no ball. Separate convex collision slices follow the curve so a watch band can pass over the tip and slide onto the shelf.
