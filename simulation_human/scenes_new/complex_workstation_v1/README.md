# Complex workstation experiment

A private SAPIEN preset viewed from the front of the desk (+X away from the robot, +Y to its left). The landscape monitor sits behind a closed, empty lavender drawer. The keyboard center is on the screen centerline, 465 mm forward of the robot base, with the original 35° skew. The wireless mouse rests on the fixed 100 mm-high drawer housing, not the sliding tray.

Nine dynamic props include the freestanding headphone stand, separate headphones, a mug, an eraser, three [miniature paper tape rolls](../../scenes/assets/mini_tape_v1/README.md) and the two wireless peripherals. The blue, graphite and amber rolls have a 46 mm outer diameter, a 25 mm open core and a 10 mm flat profile. The stand keeps its 120 mm base. The post and horizontal crossbar are both 21 mm round stock. The bar spans 230 mm along local Y: a 172 mm straight bearing with a short upward bend at each end. The tips finish 23 mm above the top of the bearing.

Only the base disk collider uses a steel-equivalent density of 7800 kg/m³. In SAPIEN the ballasted stand weighs 2.37 kg with its center of mass 32 mm above the feet, versus 0.52 kg and 90 mm without ballast. In an isolated 2000 Hz test on a level surface, the unloaded ballasted stand recovered from a 35° release tilt about each horizontal axis; the unweighted control fell over. Run `python -m pytest tests/test_stand_ballast.py -k headphone_stand` from the repository root.

| Settled initial layout | Empty crossbar | Free headset resting on the bar (independent fixture) |
|---|---|---|
| ![Workstation with three tape rolls and an angled keyboard](overview.png) | ![Straight bearing with two short upturned ends](headphone_stand.png) | ![Headband supported on the crossbar](headphone_support.png) |

[Three tape rolls stacked beside the eraser after reopening](drawer_fit.png)

The original and recolor drawer centers are at world (0.740, −0.392) m. All three knob-drawer layouts place the mouse on the fixed case and keep the eraser and headphones outside the 120 mm tray sweep.

## Position variant

[Configuration](config_01_relayout.json) · [Overview](preview_01_relayout.png).
The drawer is on the robot's left, 100 mm toward the robot from the original stand location. The stand
moves to the original drawer area on the right, 57 mm toward the desk centerline
and 14 mm toward the robot from the former drawer center, so its entire crossbar
fits both calibrated cameras. The mouse stays centered on the fixed drawer housing
and turns 40°. The keyboard skew reverses from −35° to +33° relative to straight;
the loose headset sits toward the front and turns 63° to leave the drawer sweep clear. The mug, eraser and three tape
rolls are redistributed. Models, robot home, camera calibrations and tasks are unchanged.

Verify the settled layout, stand silhouettes, mouse support and drawer travel:
`python simulation_human/scenes_new/complex_workstation_v1/check_relayout.py --output runs/scene_layout/ws001-relayout`.

## Recolor variant

[Configuration](config_02_recolor.json) · [Overview](preview_02_recolor.png).
This variant starts from the original layout, not the relayout. A walnut-toned
grain, eucalyptus drawer, blue keycaps with light legends and ochre accents,
a vivid coral mouse, and a cooler version of the original ridgeline wallpaper retain the office
setting. The three tapes have distinct teal, clay and olive wraps; their winding
detail and cardboard cores are preserved. All five original tasks still apply.
The slightly cool, angled key light runs at 86% of the original intensity;
neutral ambient fill is retained. Object poses, contacts, robot home, cameras
and material roughness are unchanged. To compare settled object masks and colors in both robot cameras:

`python simulation_human/scenes_new/complex_workstation_v1/check_recolor.py --output runs/scene_layout/ws001-recolor`.

## Shape variant

[Configuration](config_03_shapes.json) · [Overview](preview_03_shapes.png).
The drawer is the **single blue tier** of the CD001 shape kit, with its raised
T-pull, white trim and 129.32 mm housing. It has one working slider; the mouse
starts on the fixed housing. The native WS001 task list and drawer command
remain unchanged. The desk has a beveled skirt, the display has splayed feet,
and the keyboard has rounded keycaps and a shallow wrist ledge. A new mouse,
mug, angled eraser and three differently profiled tape rolls complete the set.

The terracotta rack keeps a ballasted base and a straight post. The center of
the crossbar is 263 mm above the desk, matching the original; its
centerline rises smoothly by 13 mm toward each end. The new headset has rounded-square honey-colored cups with 16 mm opposed
gripping flats, single-sided sliders and a separate cream suspension strap
below a thin outer arch. The crown is only 12 mm wide. In a continuous known-pose
FR3 test from home, the robot pinches one cup, lifts, carries the free headset,
opens the fingers and retreats. For ten seconds after release the stand alone
supports the headset. This verifies mechanical feasibility, not visual planning.

```bash
S=simulation_human/scenes_new/complex_workstation_v1
python "$S/check_relayout.py" --variant shapes --output runs/scene_layout/ws001-shapes
python "$S/check_hang.py" --output runs/scene_layout/ws001-shapes-hang
```

## Run the experiment

From the repository root in the RoboEden SAPIEN environment:

```bash
S=simulation_human/scenes_new/complex_workstation_v1
# Use a fresh run ID; ws002 is an example.
python "$S/start.py" ws002 --demo-config "$S/demo.json"
```

This runs the standard private host in the foreground. Each fresh run ID starts the same fixed clutter layout, FR3 home pose and closed, empty drawer; the host refuses to overwrite existing runs. Wait for the ready message, then connect capture to `runs/capture_public/ws002`. Private source geometry and control files stay in `runs/simulation_human/ws002`. Stop the host with Ctrl+C.

Passing [`demo.json`](demo.json) enables request-driven demonstrations, not startup motion. The pink knob is attached to the lavender drawer front, so an open–hold–close request selects only `desk_drawer / drawer_slide`. The opening and closing commands each take 2.5 s, with a 0.8 s hold in simulation time. If the previous host omitted the flag, use a fresh run ID rather than trying to enable it on the old endpoint. See the [copyable startup prompts](../../../docs/scene-runs/scenes-new/README.md#ws001).

Use a fresh run for each independent trial. Two example operator-defined trials are:

| Instruction | Observable success |
|---|---|
| Pick up the amber tape roll. | The roll clears the desk and remains between the fingers for at least one second, without displacing neighboring items. |
| Stack the three tape rolls in the drawer and close it. | All three rolls remain stacked inside; the drawer closes fully. |

Pass only the desired natural-language instruction to the product planner, not these private source assets or the fixture scripts. The separate drawer-fit fixture establishes capacity, not autonomous trial success.

## Reproduce the physical checks

From the repository root, with the RoboEden SAPIEN environment active:

```bash
S=simulation_human/scenes_new/complex_workstation_v1
python "$S/preview.py" --output runs/scene_layout/complex-workstation-review
python "$S/keyboard_reach.py" --output runs/scene_layout/complex-workstation-review/reach
```

For the private host use `config.json` with `build.py` as the scene builder. The builder generates the original desk, monitor and keyboard in the private output. Every fresh workstation load uses the [slim on-ear mesh and all 24 collision hulls](../../scenes/assets/slim_on_ear_v1/spec.json) directly. The stand is loaded from the shared [accessory package](../../scenes/assets/desk_markers_saddle_v1/README.md). Camera paths in `deployment.json` remain relative to this preset.

- The edge-reach fixture moves the FR3 from home and follows the keyboard collision outline, including its rounded corners, with closed fingertips nominally 2 mm above key height. It checks tracking and unintended contacts, not a keyboard grasp.
- The preview checks gravity settling, full 120 mm drawer travel and closure, and displacement of neighboring props. The calibrated wrist and external frames are taken at the deployed arm pose.
- At 2000 Hz, a free stand released from 15° settles upright. In a second fixture the loose headset rests on the center of the crossbar for ten seconds without attachment.
- The loaded drawer fixture closes and reopens the 180 × 155 × 66 mm tray with all three rolls stacked beside a 65 mm eraser. It checks the roll order, alignment and clearance in the moving tray frame; see `stack_fit.json`. The nominal headroom above the stack is 36 mm. This is not an autonomous insertion trial.

For a 15-second stability recording at the deployed 2000 Hz physics rate (20 RGB frames/s after 3 s of settling), run from the repository root:

```bash
python simulation_human/scenes_new/validate_layout.py complex_workstation_v1 --output runs/scene_layout/workstation-stability
```

This writes startup stills, a 15 s overview MP4, sampled rigid-body and joint drift, and an independent drawer cycle after recording.

## Grasp either earcup from the initial layout

The default headset is a single loose rigid body with 15.08 mm-thick earpieces (pad to outer shell). Its footprint remains centered at the original location beside the keyboard; the mesh origin is between the cups. Each cushion faces inward toward the other cup, rather than lying face-down on the desk. The FR3 can approach from above and close across the cushion and outer shell.

| Initial wearing orientation | Lift by one earcup |
|---|---|
| ![Inward-facing cushions on the desk](earcups_at_rest.png) | ![FR3 holding the headset by one cup](earcup_grasp.png) |

From the repository root, test each side in a separate reset:

```bash
for side in -1 1; do
  python simulation_human/scenes_new/check_tape_pinch.py complex_workstation_v1 headphones \
    --ear-side "$side" --output "runs/scene_layout/workstation-earcup-$side"
done
```

Both trials start the full FR3 at its deployed home pose. Both fingers held the selected cup for one second under gravity; the lowest headset point stayed at least 148 mm above the desk in both trials. The fixture uses the settled object pose for targeting, not visual recognition.

## Reproduce a tape pinch

The full FR3 lifted each of the three loose rolls from its delivered placement and held it between both fingers for one second under gravity. The [blue-roll pinch](tape_pinch.png) shows the final hold. These checks start from a known pregrasp; they do not test perception, planning from home or autonomous stacking.

```bash
python simulation_human/scenes_new/check_tape_pinch.py complex_workstation_v1 blue_tape_roll --output runs/scene_layout/complex_workstation_v1-pinch
```

Use `amber_tape_roll` or `graphite_tape_roll` to check the other placements.
