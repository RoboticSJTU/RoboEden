# Toy spill and nesting tableware

Private original-world preset. In the original layout, all 23 props start **separately** as dynamic rigid bodies. A toy spill, a tighter mixed group near the rear-right tableware, and isolated pieces leave distinct open approach corridors. The prop layout is translated 0.15 m along world +X (away from the robot) relative to its first layout. The enlarged basket is offset a further 15 mm along +X and 35 mm along +Y to clear its neighbors; the table, base and cameras are unchanged. The positions and yaws are fixed for repeatable comparisons, not resampled on reset. Do not feed this inventory, the bench poses or the source scene to a production planner.

| Family | Styles | Instances |
|---|---|---:|
| Building blocks | Rounded wooden alphabet cube; wooden roof prism | 2 per style |
| Figurines | Hooded child; grandfather doll | 2 per style |
| Toy vehicles | School bus; bunny racer | 2 per style |
| Handleless cups | Tall rolled-lip tumbler; short fluted beaker | 2 per style |
| Bowls | Cereal bowl; deep footed bowl; shallow coupe | 2 per style |
| Basket | Open, fabric-lined woven basket | 1 |

Within a style the two instances share dimensions, collision pieces and appearance geometry; only the finish changes. The six toy styles have a short horizontal dimension of 16–41 mm, compared with the selected FR3's 79.96 mm published open sweep width. Pinch the toy body or the block's parallel faces; use a rim pinch on the larger bowls. The basket measures 256.5 × 173.9 × 158.2 mm (length × width × height). Its visual mesh and five collision pieces share the same scale, leaving the top open. No parts of the toy vehicles or figures are articulated.

**Nesting:** each vessel family has a floor and twelve continuous convex wall sectors, with no cap across the lip. The two cup scans are tapered toward the base. The five same-style pairs can nest in either color order. Cross-style mixing, stacks higher than two, and autonomous robot stacking sequences are not acceptance conditions.

[Initial scene](preview_overview.png) · [Initial wrist image](preview_wrist.png) · [Five passive stacks, tall cup to shallow bowl](preview_nesting.png)

## TS001 test variant 01: placement only

Use [config_01_relayout.json](config_01_relayout.json) instead of `config.json` in the load command below; use a separate run ID (e.g. `ts001-v01`). The builder, inventory, finishes, yaws, cameras, and initial joints are shared with the original. The basket has moved 51 mm farther back and 23 mm to the robot's right, remaining in the back-left. The jade alphabet block starts in the slate shallow coupe; the other coupe, deeper bowls, cups, and basket are empty. The block's `z_offset_m` is its spawn height above its usual tabletop placement, not an attachment; it settles under gravity.

[Initial wrist and external views](preview_01_relayout.jpg). With all 23 object centers included, the tabletop convex hull is 0.229 m² (original: 0.235 m²), and mean nearest-neighbor center distance is 9.41 cm (original: 10.02 cm). These measure overall and local crowding respectively.

To repeat the private check from the repository root:

```bash
S=simulation_human/scenes_new/toy_sorting_v1
python "$S/validate.py" --scene-config "$S/config_01_relayout.json" \
  --check-dual-view --output runs/scene_layout/ts001-v01-check
```

All 23 props were stable and in frame in both calibrated initial views. The check compares each settled mask to a render of that object alone. Only the bowl and its contents may obscure one another; each must still show at least 60% of its own silhouette. Unrelated occlusion is limited to 0.5%, with at least 150 visible pixels and more than 12 pixels of frame margin per object per camera. The cube and coupe were the only touching pair of props. In independent known-pose grasps, all twelve toys lifted; the jade block cleared its starting height by 80 mm. This is not an end-to-end sorting test or evidence of lifting the loaded bowl.

## TS001 test variant 02: recolored with softer lighting

Use [config_02_recolor.json](config_02_recolor.json) in the load command below with a fresh run ID such as `ts001-v02`. This preset uses the **original** placements (not variant 01), cameras, labels, physical models and tasks. The directional key uses a 0.72 intensity multiplier and warm linear RGB gains of (1.00, 0.86, 0.65); neutral ambient fill is unchanged to preserve shadow detail. This setting applies only to variant 02. The table is warm walnut brown; the basket has honey-stained wicker and an oatmeal cloth liner. All 23 props have distinct edits: glazes on the tableware, body paint on the vehicles, clothes on the figurines and print or pigment on the blocks. Private object IDs still contain the historical color names; the config's `color` selects the actual finish.

[Original and recolored views from both initial cameras](preview_02_recolor.jpg). All 23 props are in frame in both views; the private per-entity segmentation matches the original pixel for pixel. The comparison also checks that the table and each prop have an appreciably changed region, that each prop contrasts with the surrounding tabletop, and that close neighbors do not blend on their facing edges. These are image checks under the fixed deployment lighting, not perception or manipulation success rates.

The derived visual GLBs are ready to load. The optional offline rebuild reads only shipped original assets, retains UVs and mesh buffers, and replaces the base-color image without changing material roughness or collision geometry. The original asset licenses and attributions below apply.

```bash
S=simulation_human/scenes_new/toy_sorting_v1
# Optional: regenerate the recolored assets and preset.
python "$S/prepare_recolor.py"
# Check the shipped preset and write paired renders plus per-object metrics.
python "$S/check_recolor.py" --output runs/scene_layout/ts001-v02-check
```

## TS001 test variant 03: replacement toys and pastel containers

Use [config_03_shapes.json](config_03_shapes.json) with the same builder, camera rig, and home pose as the original. For example, use `ts001-v03` as a fresh run ID. The preset is self-contained: asset-baking scripts and candidate directories are not required to load it.

[Initial wrist and external cameras](preview_03_shapes.jpg) · [Close view of the two molded bricks](preview_03_bricks.jpg) · [Model credits and approved input digests](assets/shapes_03/sources.json)

The twelve toys comprise two instances each of an orange-shirt child design, grandmother, school bus, chicken racer, embossed D block, and generic straight-sided 2-by-3 brick. Colors vary within each pair. The six-stud bricks measure 45 × 30 × 21.4 mm. Flat sides, a slightly rounded rim and explicit surface normals give the solid-colored plastic a consistent finish. They are modeled for grasping, not snap-fit assembly. Historical actor IDs remain stable; use the variant catalog for the actual model and finish.

The taller cups, short fluted cups, cereal bowls, footed bowls, shallow coupes and basket use uniform factors of **1.06, 0.94, 0.95, 1.045, 1.07 and 0.97**, respectively. Each vessel pair shares exact geometry, collision assets and scale but has two different macaron colors with a cream rim. The basket has a pale mint liner. Vessel color is not the sorting key.

The basket remains at the back-left. All centers moved at least 60 mm from their original XY positions. The occupied center hull is 0.232 m² (original: 0.235 m²); mean nearest-neighbor spacing is 9.40 cm (original: 10.02 cm). Only the periwinkle shallow coupe starts with an object: a single alphabet block. No deep bowl, cup or basket is prefilled.

```bash
S=simulation_human/scenes_new/toy_sorting_v1
OUT=runs/scene_layout/ts001-v03-check
python "$S/validate.py" --scene-config "$S/config_03_shapes.json" \
  --check-dual-view --accessible-grasps --output "$OUT/scene"
for hz in 240 2000; do
  python "$S/check_stacks.py" --scene-config "$S/config_03_shapes.json" \
    --physics-hz "$hz" --output "$OUT/stacks-$hz"
done
```

Both initial views passed the per-object visibility check. All twelve toys lifted in independent known-pose tests, including the block taken from the shallow coupe; this is not a complete autonomous sorting trial. Passive two-piece nesting passed for all five vessel styles in both color orders at 240 and 2000 Hz. To regenerate the packaged assets, pass the directory of the five approved review GLBs to `prepare_shapes.py --approved`.

## Evaluation tasks

See [the TS001 task list](test_tasks.txt) for five English instructions, one per line. Pass only the selected line as the task instruction.

## Load

Run from the repository root in the installed RoboEden environment. No asset fetching, mesh conversion, or change of the project robot is needed. This preset has no movable scene articulations, so omit `--demo-config`. Use fresh output directories or follow the [copyable startup prompts](../../../docs/scene-runs/scenes-new/README.md#ts001):

```bash
S=simulation_human/scenes_new/toy_sorting_v1
ID=ts001
python simulation_human/functions/serve_scene.py "runs/simulation_human/$ID" \
  --public-output "runs/capture_public/$ID" \
  --scene-config "$S/config.json" --scene-builder "$S/build.py" \
  --robot-selection robot.toml --camera-config "$S/cameras.json" \
  --initial-joints "$S/initial_joints.json" --camera-name wrist \
  --capture-config stages/capture/config/capture.json
```

The scene-local camera and joint paths link to the existing calibrated rig for the table-height base frame and shared FR3 home pose. All model paths in `models.json` are relative to this preset. The aqua cereal bowl references a retained mesh in the adjacent original-scene assets. New meshes and derived collisions live in `assets/`.

## Reproduce the checks

```bash
S=simulation_human/scenes_new/toy_sorting_v1
OUT=runs/scene_layout/ts-check-01
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q "$S/test_toy_sorting.py"
python "$S/validate.py" --output "$OUT/scene"
for hz in 240 2000; do
  python "$S/check_stacks.py" --physics-hz "$hz" --output "$OUT/stacks-$hz"
done
python -m simulation_human.functions.verify_initial_views \
  --scene-config "$S/config.json" --scene-builder "$S/build.py" \
  --deployment "$S/deployment.json" --output "$OUT/host"
```

- **Initial condition:** four seconds of native settling, displacement, tilt and final-second drift checks; segmentation from the fixed and wrist cameras. Host verification separately initializes the actual simulator bridge and calibrated wrist camera.
- **Local manipulation:** from an independent known pregrasp for each object, full-arm self-screened IK, driven approach, physical finger closure, 83 mm upward command and a 0.4 s hold. The physics check uses bilateral finger contact, measured object rise, target tracking and sampled unintended robot contacts. It does not teleport or attach the object during the lift. It does not validate a planner from home, perception-based grasps or a complete sorting episode.
- **Nesting:** on a separate bench with the *same* dynamic models, drop the upper part from 4 mm above the lower rim with a slight lateral offset and yaw mismatch. Reverse the colors and change the yaw. Check relative height, upright axes, centering and final-second drift after three seconds. Both orders of all five pairs settled at both 240 Hz and the 2000 Hz host rate. The upper piece entered by about 41–61% of its height. These are passive release tests, not robot-executed stacking.

## Models, licenses and optional asset rebuild

Ten styles derive from real [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/) meshes and textures, Copyright 2020 Google LLC, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MuJoCo source conversion by Kevin Zakka, [pinned source tree](https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models); see [conversion license](LICENSE_CONVERSION.txt). The alphabet and roof blocks are original models with rounded edges and generated printed/painted wood finishes.

| Style | Source scan ID |
|---|---|
| Hooded child / grandfather | `3D_Dollhouse_Happy_Brother` / `GRANDFATHER_DOLL` |
| Bus / racer | `SCHOOL_BUS` / `BUNNY_RACER` |
| Basket | `Threshold_Basket_Natural_Finish_Fabric_Liner_Small` |
| Tall tumbler | `BIA_Cordon_Bleu_White_Porcelain_Utensil_Holder_900028` (resized and tapered) |
| Fluted beaker | `BIA_Porcelain_Ramekin_With_Glazed_Rim_35_45_oz_cup` (heightened and tapered) |
| Cereal / footed / coupe bowls | `Room_Essentials_Bowl_Turquiose` / `Footed_Bowl_Sand` / `Threshold_Porcelain_Serving_Bowl_Coupe_White` |

Modifications: bottom centering, resizing, cup profile adaptation, selective texture recoloring, GLB repacking and task-scale compound collision geometry. Walls, masses and friction are simulation approximations, not manufacturer measurements. Nine raw scan pairs are SHA-256 pinned in [sources.json](sources.json); the cereal bowl reuses the retained conversion. To regenerate the finished local files, supply a cache (download on cache miss):

```bash
python simulation_human/scenes_new/toy_sorting_v1/prepare_assets.py \
  --source-cache runs/scene_layout/ts-sources/models
```
