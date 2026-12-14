"""Grip and hang the dynamic watches in a separate bare-rack fixture; no scene edits or arm IK."""

import argparse
import json
import runpy
import tempfile
from pathlib import Path

import numpy as np
import sapien
import trimesh
from PIL import Image
from roboeden_robot import load_selection
from roboeden_sapien import (
    ArticulationConfig,
    CameraConfig,
    ObjectConfig,
    Scene,
    SceneConfig,
)

HERE = Path(__file__).resolve().parent
PRESET = HERE.parent.parent
HZ = 2000


def read(path):
    return json.loads(path.read_text())


def frame(translation, rotation=None):
    out = np.eye(4)
    out[:3, 3] = translation
    if rotation is not None:
        out[:3, :3] = rotation
    return out


def centerlines(folder, m):
    parts = [trimesh.load_mesh(folder / p) for p in m["collision_meshes"]]
    assert all(p.is_convex for p in parts)
    meshes = [
        trimesh.util.concatenate(parts),
        trimesh.load_scene(folder / m["visual_mesh"]).to_mesh(),
    ]
    center = np.array([0, 0, m["pinch_center_m"][2]])

    def distance(mesh, v):
        hit = mesh.ray.intersects_location([center], [v])[0]
        return np.min(np.linalg.norm(hit - center, axis=1))

    return [
        round(1000 * min(distance(mesh, v) + distance(mesh, -v) for mesh in meshes), 1)
        for v in np.eye(3)[1:]
    ]


def trial(name, peg, source, robot, selected, output):
    m = read(HERE / name / "manifest.json")
    direction = np.array(peg["direction"]) * [1, 1, 0]
    ex = direction / np.linalg.norm(direction)
    ez = np.array([0, 0, 1])
    rot = np.column_stack([ex, np.cross(ez, ex), ez])
    # Work in the peg-aligned frame: +X out of the post, +Y into the watch face.
    foot = np.array(peg["start_m"])
    world = frame(foot, rot)
    pin = np.array(m["pinch_center_m"])
    p0 = np.array([0.188, 0, -pin[2] - 0.027])
    wrist_rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])

    def wrist(p):
        return world @ frame(p + pin - [0, 0.1034, 0], wrist_rotation)

    with Scene(SceneConfig(physics_hz=HZ)) as scene:
        rack = source.model_copy(update={"T_world_object": frame([0, 0, 0]).tolist()})
        scene.add_object(rack)
        scene.add_object(
            ObjectConfig(
                name="launch_pad",
                body_type="static",
                half_size=[0.031, 0.085, 0.008],
                T_world_object=(world @ frame(p0 - [0, 0, 0.0082])).tolist(),
            )
        )
        scene.add_object(
            ObjectConfig(
                name=name,
                shape="mesh",
                body_type="dynamic",
                T_world_object=(world @ frame(p0)).tolist(),
                visual_mesh=str(HERE / name / m["visual_mesh"]),
                collision_meshes=[str(HERE / name / f) for f in m["collision_meshes"]],
                density=m["density_kg_m3"],
                friction=m["friction"],
            )
        )
        hand = scene.load_articulation(
            ArticulationConfig(
                name="gripper",
                urdf_path=str(
                    selected.robot_dir / robot["models"]["gripper"]["source_urdf"]
                ),
                fixed_root=False,
                T_world_root=wrist(p0).tolist(),
                initial_joints=robot["grasping"]["open"],
                stiffness=1200,
                damping=45,
            )
        )
        for j in hand.get_active_joints():
            j.set_drive_property(1200, 45, 15)
        guide = scene.native.create_drive(None, sapien.Pose(), hand.root, sapien.Pose())
        for ax in "xyz":
            getattr(guide, "set_drive_property_" + ax)(30000, 450, 250)
        guide.set_drive_property_slerp(1400, 100, 120)
        links = {l.name for l in hand.get_links()}

        def photo(tag):
            if peg["name"] != "peg_1":
                return
            if tag == "held":
                target = np.array([0.050, -0.025, 0.002])
                eye = target + [0.27, -0.14, 0.10]
                f = target - eye
                f /= np.linalg.norm(f)
                right = np.cross(f, ez)
                right /= np.linalg.norm(right)
                camera = frame(eye, np.column_stack([right, np.cross(f, right), f]))
                scene.add_camera(
                    CameraConfig(
                        name="fixture",
                        width=800,
                        height=640,
                        K=[[1100, 0, 400], [0, 1100, 320], [0, 0, 1]],
                        T_parent_camera=(world @ camera).tolist(),
                    )
                )
            snap = scene.capture_observation(["fixture"])["fixture"]
            Image.fromarray(snap.rgb).save(output / f"{name}_{tag}.png")

        def advance(p, dt, check_free=False):
            guide.set_drive_target(sapien.Pose(wrist(p)))
            scene.step_simulation(dt)
            loaded = []
            for c in scene.native.get_contacts():
                names = {body.entity.name for body in c.bodies}
                if any(np.linalg.norm(q.impulse) > 1e-8 for q in c.points):
                    loaded.append((names, c))
                    assert not (
                        names & links and names & {"cup_rack", "launch_pad", "ground"}
                    ), names
                    if check_free:
                        assert names != {name, "cup_rack"}, names
            return loaded

        def move(start, end, sec, free=False):
            steps = int(sec * 200)
            for t in np.linspace(0, np.pi, steps):
                advance(
                    start + (end - start) * (0.5 - 0.5 * np.cos(t)), HZ // 200, free
                )

        scene.set_joint_targets("gripper", robot["grasping"]["close"])
        advance(p0, HZ // 3)
        high = p0 + [0, 0, 0.04]
        move(p0, high, 0.8, True)
        lift = scene.get_object_pose(name)[2, 3] - (world @ frame(p0))[2, 3]
        gap = hand.get_qpos().sum()
        inset = high.copy()
        inset[0] = 0.055 if peg["length_m"] > 0.07 else 0.039
        move(high, inset, 1.6, True)
        contacts = advance(inset, HZ // 4, True)
        fingers = {
            n for pair, _ in contacts if name in pair for n in pair if "finger" in n
        }
        assert len(fingers) == 2 and lift > 0.036, (fingers, lift)
        photo("held")
        down = inset.copy()
        down[2] = 0.010 - pin[2] - m["strap_ellipse_mm"][1] * 0.0005
        move(inset, down, 0.95)
        scene.set_joint_targets(
            "gripper",
            {
                j: (m["case_pinch_width_mm"] * 0.001 + 0.010) / 2
                for j in robot["grasping"]["open"]
            },
        )
        advance(down, HZ // 3)
        away = down + [0, -0.1, 0]
        move(down, away, 0.75)
        # Sustained loaded contact must be on the specified straight shelf, not just any rack part.
        samples = []
        for _ in range(24):
            contacts = advance(away, HZ // 2)
            inv = np.linalg.inv(scene.get_object_pose("cup_rack"))
            loaded = [
                (inv @ np.r_[p.position, 1])[:3] - foot
                for pair, c in contacts
                if pair == {name, "cup_rack"}
                for p in c.points
                if np.linalg.norm(p.impulse) > 1e-8
            ]
            assert any(
                0.015 < q @ ex < peg["length_m"]
                and np.linalg.norm(q - (q @ ex) * ex) < 0.006
                for q in loaded
            ), (name, peg["name"], loaded)
            assert not any(
                name in pair
                and (pair & links or "ground" in pair or "launch_pad" in pair)
                for pair, _ in contacts
            )
            assert scene.get_object_pose("cup_rack")[2, 2] > 0.999
            samples.append(scene.get_object_pose(name)[:3, 3])
        photo("released")
        return {
            "watch": name,
            "hook": peg["name"],
            "lift_mm": round(float(lift) * 1000, 1),
            "held_gap_mm": round(float(gap) * 1000, 1),
            "loaded_fingers_at_insertion": len(fingers),
            "released_hold_s": 12,
            "final_half_second_drift_mm": round(
                np.linalg.norm(samples[-1] - samples[-2]) * 1000, 3
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    selected = load_selection(
        PRESET / read(PRESET / "deployment.json")["robot_selection"]
    )
    robot = read(selected.robot_config)
    row = next(
        r for r in read(PRESET / "config.json")["props"] if r["name"] == "cup_rack"
    )
    pegs = read(PRESET / row["manifest"])["pegs"]
    results = []
    dims = {
        n: centerlines(HERE / n, read(HERE / n / "manifest.json"))
        for n in ["analog", "smart"]
    }
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        build = runpy.run_path(str(PRESET / "build.py"))
        rack = build["prop_config"](
            PRESET,
            row,
            np.eye(4),
            Path(tmp).resolve(),
            runpy.run_path(str(PRESET / "geometry.py")),
        )
        for name in dims:
            for peg in (pegs[0], pegs[2]):
                result = trial(name, peg, rack, robot, selected, args.output.parent)
                print(result, flush=True)
                results.append(result)
    args.output.write_text(
        json.dumps({"centerline_clear_mm": dims, "trials": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
