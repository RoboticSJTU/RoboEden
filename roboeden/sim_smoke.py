"""Short bridge contract check in a table-and-block scene; never controls hardware."""

from pathlib import Path
import numpy as np
from roboeden_sapien import SceneDefinition, ObjectConfig, SceneConfig
from roboeden_simulator_bridge import (
    PhysicsBackend,
    PhysicsConfig,
    SimulatorBridge,
    JointPositionCommand,
)
from .core import ROOT, atomic


def run(destination):
    def box(name, xyz, size, body):
        pose = np.eye(4)
        pose[:3, 3] = xyz
        return ObjectConfig(
            name=name,
            shape="box",
            body_type=body,
            half_size=size,
            T_world_object=pose.tolist(),
        )

    scene = SceneDefinition(
        config=SceneConfig(),
        objects=[
            box("table", [0.55, 0, 0.775], [0.65, 0.45, 0.025], "static"),
            box("block", [0.53, 0, 0.827], [0.025] * 3, "dynamic"),
        ],
    )
    from simulation_human.functions.host_setup import prepare_robot
    from tempfile import TemporaryDirectory

    out = Path(destination)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        preset = ROOT / "simulation_human/scenes_new/complex_workstation_v1"
        _, robot = prepare_robot(
            ROOT / "resources/robots/fr3_real/robot_config.json",
            preset / "cameras.json",
            "wrist",
            Path(folder),
            preset / "initial_joints.json",
        )
        config = PhysicsConfig(
            robot_dir=str(robot),
            camera_config="capture_cameras.json",
            default_scene=False,
            cameras=("wrist",),
            max_episode_steps=24,
        )
        with SimulatorBridge(PhysicsBackend(config, scene_definition=scene)) as bridge:
            initial = bridge.reset(seed=7)
            q = np.array(initial.robot_state.joint_positions)
            image = initial.images[0]
            if (
                image.rgb.dtype != np.uint8
                or image.depth.dtype != np.float32
                or image.rgb.shape[:2] != image.depth.shape
                or not np.any(image.depth > 0)
            ):
                raise ValueError("Invalid RGB-D observation")
            if bridge.get_observation().step_index != initial.step_index:
                raise ValueError("Read unexpectedly advanced physics")
            target = q.copy()
            target[0] += 0.025
            for _ in range(12):
                obs = bridge.step(
                    JointPositionCommand(
                        np.r_[target, initial.robot_state.gripper_position]
                    )
                ).observation
            moved = float(obs.robot_state.joint_positions[0] - q[0])
            if moved <= 0.001 or obs.sim_time <= initial.sim_time:
                raise ValueError("No measured motion")
            reset = bridge.reset(seed=7)
            if not np.allclose(reset.robot_state.joint_positions, q, atol=1e-5):
                raise ValueError("Reset differs from initial joints")
            report = dict(
                kind="live_sapien",
                camera=image.name,
                rgb_shape=image.rgb.shape,
                valid_depth_pixels=int((image.depth > 0).sum()),
                steps=12,
                measured_delta_rad=moved,
                reset_verified=True,
            )
    atomic(Path(destination), report)
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    print(run(p.parse_args().output))
