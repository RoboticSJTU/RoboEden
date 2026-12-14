# Workstation Desk (`ws001`)

[Task instructions](test_tasks.txt) · [Scene configuration](config.json) · [Cameras](cameras.json) · [Initial joints](initial_joints.json)

Select `--scene ws001` with the [planning CLI](../../../README.md#quickstart).
The host uses [the scene builder](build.py) for the original simulation.
The [comparison protocol](../../../stages/evaluation/README.md) covers the five
instructions in this directory. Keep the scene description and private
state outside the planner and the offline workers.

## Scene layout

A private SAPIEN preset viewed from the front of the desk (+X away from the robot, +Y to its left). The landscape monitor sits behind a closed, empty lavender drawer. The keyboard center is on the screen centerline, 465 mm forward of the robot base, with the original 35° skew. The wireless mouse rests on the fixed 100 mm-high drawer housing, not the sliding tray.

Nine dynamic props include the freestanding headphone stand, separate headphones, a mug, an eraser, three [miniature paper tape rolls](../../scenes/assets/mini_tape_v1/README.md) and the two wireless peripherals. The blue, graphite and amber rolls have a 46 mm outer diameter, a 25 mm open core and a 10 mm flat profile. The stand keeps its 120 mm base. The post and horizontal crossbar are both 21 mm round stock. The bar spans 230 mm along local Y: a 172 mm straight bearing with a short upward bend at each end. The tips finish 23 mm above the top of the bearing.

The ballasted headphone stand uses a 120 mm base. See [the headset model](headset_model.py)
and [mouse scan attribution](../../scenes/assets/objects/white_wireless_mouse_scan_derived/README.md).
