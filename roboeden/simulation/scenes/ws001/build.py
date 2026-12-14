"""Private workstation preset: construct movable props and one sliding drawer."""

import json
import math
import runpy
from pathlib import Path

from roboeden_sapien import (
    ArticulationConfig,
    ObjectConfig,
    SceneConfig,
    SceneDefinition,
)


def pose(xy, z, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0, xy[0]], [s, c, 0, xy[1]], [0, 0, 1, z], [0, 0, 0, 1]]


def create_scene(config_path, output):
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text())
    out = Path(output).resolve()
    geometry = runpy.run_path(str(Path(__file__).with_name("geometry.py")))
    models = geometry["MODELS"]
    shapes = (
        runpy.run_path(str(Path(__file__).with_name("shape_models.py")))
        if cfg.get("shape_models")
        else {}
    )

    finishes = (
        runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "material_finishes.py")
        )
        if cfg.get("finishes")
        else {}
    )
    palette = cfg.get("finishes", {})
    assets = config_path.parent / cfg["asset_root"]
    z = cfg["surface_z_m"]
    objects = []
    for row in cfg["objects"]:
        kind = row.get("body_type", "dynamic")
        density_overrides = {}
        if row.get("shape_model") in {
            "tabletop",
            "monitor",
            "keyboard",
            "mouse",
            "eraser",
        }:
            visual, hulls = shapes[row["shape_model"]](geometry).save(
                out / "geometry" / row["name"]
            )
            density, friction = row.get("density", 500), row.get("friction", 0.75)
        elif row.get("shape_model") == "suspension_headset":
            make_headset = runpy.run_path(
                str(Path(__file__).with_name("headset_model.py"))
            )["build"]
            visual, hulls = make_headset(geometry, out / "geometry" / row["name"])
            density, friction = row["density"], 0.75
        elif row.get("shape_model") == "curved_crossbar_stand":
            visual, hulls = shapes["curved_crossbar_stand"](geometry).save(
                out / "geometry" / row["name"]
            )
            density, friction = 1100, 0.75
            density_overrides[4] = row["ballast"]["density_kg_m3"]
        elif "model" in row:
            visual, hulls = models[row["model"]](**palette.get(row["name"], {})).save(
                out / "geometry" / row["model"]
            )
            density, friction = row.get("density", 500), 0.75
        else:
            manifest = assets / row["manifest"]
            info = json.loads(manifest.read_text())
            visual = str(
                (manifest.parent / (info.get("visual_mesh") or info["model"])).resolve(
                    strict=True
                )
            )
            hulls = [
                str((manifest.parent / h).resolve(strict=True))
                for h in info["collision_meshes"]
            ]
            density = row["density"] if "density" in row else info["density_kg_m3"]
            friction = info.get("friction", 0.75)
            if ballast := row.get("ballast"):
                index = info["collision_meshes"].index(ballast["collision_mesh"])
                density_overrides[index] = ballast["density_kg_m3"]
            if profile := row.get("shape_model"):
                visual, hulls = shapes["transformed"](
                    visual, hulls, profile, out / "geometry" / row["name"]
                )
            if colors := palette.get(row["name"]):
                visual = str(
                    finishes["finish_glb"](
                        Path(visual),
                        out / "finishes" / (row["name"] + ".glb"),
                        colors,
                        exclude_black_padding=True,
                    )
                )
        objects.append(
            ObjectConfig(
                name=row["name"],
                shape="mesh",
                body_type=kind,
                density=density,
                collision_density_overrides=density_overrides,
                friction=friction,
                scale=(row.get("scale", 1),) * 3,
                visual_mesh=visual,
                collision_meshes=hulls,
                T_world_object=pose(
                    row["xy_m"],
                    z
                    + row.get("support_height_m", 0)
                    + (0.001 if kind == "dynamic" else 0),
                    row["yaw_deg"],
                ),
            )
        )
    d = cfg["drawer"]
    if "source_variant" in d:
        urdf, joints = shapes["drawer"](out, d["source_variant"], d["tiers"])
    else:
        urdf, joints = (assets / d["urdf"]).resolve(strict=True), {"drawer_slide": 0.0}
    if colors := palette.get("desk_drawer"):
        urdf = finishes["finish_furniture"](urdf, out / "drawer_finish.urdf", colors)
    return SceneDefinition(
        config=SceneConfig(**cfg.get("lighting", {})),
        objects=objects,
        articulations=[
            ArticulationConfig(
                name="desk_drawer",
                urdf_path=str(urdf),
                fixed_root=True,
                initial_joints=joints,
                stiffness=0,
                damping=10,
                T_world_root=pose(d["xy_m"], z, d["yaw_deg"]),
            )
        ],
    )
