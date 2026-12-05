# Closed-loop watches for CD001

Both manifests are registered in the active CD001 cabinet preset. Each package has a Z-up GLB in metres and separate convex collision pieces. The steel bracelet links and the sport band are modeled as closed, rigid loops for manipulation, not as wearable articulated straps.

| Watch | Opening through center (Y × Z) | Case width at grasp |
| --- | --- | --- |
| Aster, steel bracelet / round analog dial | 87.7 × 71.9 mm | 43 mm |
| Pulse, sea-glass band / rectangular digital face | 90.5 × 76.0 mm | 41 mm |

The quoted dimensions are unobstructed axis spans through the aperture center, taking the smaller of the visual and collision measurements. The case back reduces the horizontal clearance relative to the nominal strap ellipse. Neither pair of dimensions describes a rectangular through-hole.

From the repository root, using Blender 4.5 and then the RoboEden SAPIEN environment:

```sh
assets=simulation_human/scenes_new/cd001/assets/watches
out=runs/scene_layout/cd001-watch-review
blender -b --python-exit-code 1 -P "$assets/model.py" -- --preview "$out"
python "$assets/check_fit.py" --output "$out/fit.json"
```

The fixture uses the selected FR3 gripper, contact-driven fingers, a prescribed wrist path and the free-standing CD001 rack. Each watch is pinched on the case, lifted, threaded past the tip and released onto an upper and a lower hook in separate trials. The test checks loaded finger and shelf contacts, rack uprightness and 12 seconds of unsupported-by-gripper hanging, not complete arm reachability or a motion plan for a populated scene.
