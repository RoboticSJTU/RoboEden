# Cluttered Tabletop (`ts001`)

[Task instructions](test_tasks.txt) · [Scene configuration](config.json) · [Cameras](cameras.json) · [Initial joints](initial_joints.json)

Select `--scene ts001` with the [planning CLI](../../../README.md#quickstart).
The host uses [the scene builder](build.py) for the original simulation.
The [comparison protocol](../../../stages/evaluation/README.md) covers the five
instructions in this directory. Keep the scene description and private
state outside the planner and the offline workers.

## Scene layout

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

## Models, licenses

Ten styles derive from real [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/) meshes and textures, Copyright 2020 Google LLC, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MuJoCo source conversion by Kevin Zakka, [pinned source tree](https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models); see [conversion license](LICENSE_CONVERSION.txt). The alphabet and roof blocks are original models with rounded edges and generated printed/painted wood finishes.

| Style | Source scan ID |
|---|---|
| Hooded child / grandfather | `3D_Dollhouse_Happy_Brother` / `GRANDFATHER_DOLL` |
| Bus / racer | `SCHOOL_BUS` / `BUNNY_RACER` |
| Basket | `Threshold_Basket_Natural_Finish_Fabric_Liner_Small` |
| Tall tumbler | `BIA_Cordon_Bleu_White_Porcelain_Utensil_Holder_900028` (resized and tapered) |
| Fluted beaker | `BIA_Porcelain_Ramekin_With_Glazed_Rim_35_45_oz_cup` (heightened and tapered) |
| Cereal / footed / coupe bowls | `Room_Essentials_Bowl_Turquiose` / `Footed_Bowl_Sand` / `Threshold_Porcelain_Serving_Bowl_Coupe_White` |

Modifications: bottom centering, resizing, cup profile adaptation, selective texture recoloring, GLB repacking and task-scale compound collision geometry. Walls, masses and friction are simulation approximations, not manufacturer measurements. Nine raw scan pairs are SHA-256 pinned in [sources.json](sources.json); the cereal bowl reuses the retained conversion.
