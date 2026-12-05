# Four-branch wooden mug rack

Original procedural rack modeled from the user-supplied product photograph in
`reference.webp`. The reference annotations specify **280 mm overall height** and
**130 mm base diameter**. Other dimensions are proportional estimates from a single
perspective image, not recovered manufacturer CAD.

- Brown satin finish, round flat-topped post, shallow circular tray base.
- Four upward branches: an upper opposite pair and a lower perpendicular pair.
- Stem diameter: 25 mm. Branch diameter: 10 mm. Upper/lower branch lengths:
  78/60 mm, with 25/40 degree upward inclinations.
- Bottom-center origin, metres, +Z up. All geometry is authored at real scale.
- `model.glb`: seven visual components with embedded PBR materials.
- `*_collision.obj`: 54 watertight convex components: base, stem, four branches,
  and 48 sectors forming the raised rim without filling its recess. The visual
  rim is continuous to avoid seams between adjacent collision sectors.
- `manifest.json`: portable asset paths, dimensions and branch centerline endpoints.
- `preview.png`: actual native SAPIEN rendering, not an image-generation result.

## Scene integration

`../../storage_tests_v1/04_rack_two_mugs/config.json` (pb005) uses this asset as the
fixed `rack` at its existing pose. The two mugs, robot, camera calibration and
initial joints are unchanged. The old `../reference_storage_v1/empty_tree_rack/`
asset remains available to its other consumers. Private rack access targets are
read from this asset's four-branch manifest rather than the old six-branch layout.

## Reproduction

From the repository root, in the installed RoboEden main Python environment:

```bash
python simulation_human/scenes/assets/wooden_tree_rack_v1/build.py
python -m unittest discover -s simulation_human/scenes/assets/wooden_tree_rack_v1 -p 'test_*.py' -v
python -m unittest discover -s simulation_human/scenes/storage_tests_v1 -p 'test_*.py' -v
python simulation_human/scenes/assets/wooden_tree_rack_v1/validate.py \
  --output runs/wooden-rack-check/asset
python simulation_human/scenes/storage_tests_v1/validate.py \
  --output runs/wooden-rack-check/scene --scenes 04_rack_two_mugs --mode preview
python -m simulation_human.functions.verify_initial_views \
  --scene-config simulation_human/scenes/storage_tests_v1/04_rack_two_mugs/config.json \
  --scene-builder simulation_human/scenes/storage_tests_v1/build.py \
  --deployment simulation_human/scenes/storage_tests_v1/04_rack_two_mugs/deployment.json \
  --output runs/wooden-rack-check/initial-view
```

Choose unused validation output directories. `build.py --output DIR` can reproduce
asset files without modifying the retained source asset.

## Validation boundary

Validated on 2026-11-16: deterministic rebuild, dimensions, watertight convex
collision meshes, native loading, five-second unloaded settling, scene settling,
and the production-bridge initial wrist view. Rack and both mugs were uncropped;
no initial robot/environment penetrations or robot self-collision were detected.
Updated scene previews show the actual settled scene.

This is an asset replacement, not a demonstrated autonomous hanging task. Loaded
rack stability, handle clearance, approach trajectories and robot hanging execution
have not been validated. The scene intentionally retains the original static rack.
