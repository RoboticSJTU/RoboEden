"""Build the private toy-sorting world; all maintained paths are package-relative."""

import json
import math
from pathlib import Path

from roboeden_sapien import ObjectConfig, SceneConfig, SceneDefinition


def read(path):
    return json.loads(Path(path).read_text())


def pose(x, y, z, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def create_scene(config_path, output):
    root = Path(config_path).resolve().parent
    cfg = read(config_path)
    models = read(root / cfg["catalog"])
    table = cfg["table"]
    objects = [
        ObjectConfig(
            name="table",
            shape="box",
            body_type="static",
            T_world_object=pose(*table["center_m"], 0),
            half_size=table["half_size_m"],
            color=table["color"],
        )
    ]
    surface = table["center_m"][2] + table["half_size_m"][2]
    for row in cfg["objects"]:
        model = models[row["model"]]
        visual = model["variants"][row["color"]]
        objects.append(
            ObjectConfig(
                name=row["name"],
                shape="mesh",
                body_type="dynamic",
                visual_mesh=str((root / visual).resolve()),
                collision_meshes=[
                    str((root / p).resolve()) for p in model["collisions"]
                ],
                scale=[model["scale"]] * 3,
                density=model["density_kg_m3"],
                friction=0.8,
                T_world_object=pose(
                    *row["xy_m"],
                    surface + 0.001 + row.get("z_offset_m", 0),
                    row["yaw_deg"],
                ),
            )
        )
    lighting = cfg.get("directional_light_scale", 1.0)
    result = SceneDefinition(
        config=SceneConfig(
            physics_hz=240,
            directional_light_scale=lighting,
            directional_light_tint=cfg.get("directional_light_tint", (1, 1, 1)),
        ),
        objects=objects,
    )
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene_definition.json").write_text(result.model_dump_json(indent=2) + "\n")
    return result
