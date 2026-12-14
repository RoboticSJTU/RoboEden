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

The [CD001 configuration](../../scenes/cd001/config.json) places the dynamic
`cup_rack` on the drawer top. The [builder](../../scenes/cd001/build.py)
applies the scene's curved hook profile and base ballast to the asset.

## Reproduction

From the repository root in the installed main environment, use a new
directory under `runs/` to keep the packaged asset unchanged.

```bash
RUN="$(mktemp -d runs/wooden-rack.XXXXXX)"
python roboeden/simulation/assets/wooden_tree_rack_v1/build.py --output "$RUN/model"
python -m unittest discover -s roboeden/simulation/assets/wooden_tree_rack_v1 -p 'test_*.py' -v
python roboeden/simulation/assets/wooden_tree_rack_v1/validate.py --output "$RUN/asset"
```

The tests check mesh geometry, deterministic rebuilding and the CD001 asset
binding. The standalone validator renders the base model and checks unloaded
settling. Loaded stability, handle clearance and robot execution require
separate scene-level trials.
