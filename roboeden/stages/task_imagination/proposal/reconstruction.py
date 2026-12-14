"""Project a reconstruction bundle through the Stage 3 scene loader, without taking actions."""

import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import tomllib
import xml.etree.ElementTree as ET

from roboeden.stages.task_imagination.infra.artifacts import digest, write_json
from .observation import ENDPOINT_STATE, endpoint_filename, read_packet, validate_summary


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _tree_hash(root, *, skip=()):
    entries = {}
    def visit(directory):
        for path in directory.iterdir():
            if directory == root and path.name in skip:
                continue
            key = path.relative_to(root).as_posix()
            if path.is_symlink():
                target = path.resolve(strict=True)
                if (path.readlink().is_absolute() or not target.is_relative_to(root)
                        or target == root or target.relative_to(root).parts[0] in skip):
                    raise ValueError(f"Resource link outside the selected reconstruction or robot: {key}")
                # The contained target is hashed at its own entry, as in Stage 3 checkpoints.
                entries[key] = {"link": str(path.readlink())}
            elif path.is_dir():
                visit(path)
            else:
                entries[key] = file_hash(path)
    visit(root)
    return digest(entries)


def inventory(definition):
    objects = [{"name": obj.name, "joints": []} for obj in definition.objects]
    for obj in definition.articulations:
        joints = ET.parse(obj.urdf_path).getroot().findall("joint")
        objects.append({"name": obj.name, "joints": [j.attrib["name"] for j in joints if j.attrib["type"] != "fixed"]})
    return {"objects": objects}


def capabilities(robot):
    # Stage 3's Robot profile declares a single arm chain, end effector and gripper.
    if not (robot["arm_joint_names"] and isinstance(robot["end_effector"], str) and robot["end_effector"]
            and isinstance(robot["gripper_root_link"], str) and robot["gripper_root_link"]):
        raise ValueError("Unsupported arm/gripper profile")
    width, _, depth = robot["gripper"]["sweep"]["extents_open"]
    cameras = list(robot["cameras"])
    return dict(camera_count=len(cameras), camera_names=cameras, arm_count=1,
                grippers=[dict(max_opening_m=width, usable_depth_m=depth)])


def opposite_limit(start, lower, upper):
    if not all(map(math.isfinite, (start, lower, upper))) or not lower <= start <= upper or lower == upper:
        raise ValueError("A movable scene joint requires finite travel containing its initial position")
    return upper if upper - start >= start - lower else lower


def render(folder, runtime, definition, configure, cameras):
    from PIL import Image
    from roboeden_simulator_bridge import SimulatorBridge, PhysicsBackend, PhysicsConfig

    simulation = tomllib.loads(runtime.path.read_text()).get("simulation", {})
    physics = PhysicsConfig(
        robot_dir=str(runtime.robot_dir), camera_config=runtime.camera_config,
        cameras=tuple(cameras), physics_freq=definition.config.physics_hz,
        default_scene=False, max_episode_steps=None, recording_rgb=simulation.get("recording_rgb", "auto"),
        gripper_close_force_n=simulation.get("gripper_close_force_n"),
    )
    def save_frame(images, name, filename):
        matches = [frame.rgb for frame in images if frame.name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one public RGB frame for {name}")
        image = Image.fromarray(matches[0])
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB from {name}")
        image.save(folder / filename)

    refs = []
    movable = [item.name for item in definition.articulations if item.initial_joints]
    backend = PhysicsBackend(physics, scene_definition=definition, scene_setup=configure)
    with SimulatorBridge(backend) as bridge:
        images = bridge.reset(seed=0).images
        for i, name in enumerate(cameras):
            filename = f"view-{i}.png"
            save_frame(images, name, filename)
            refs.append({"camera_name": name, "image": filename})
        if movable:
            initial = backend.scene.get_scene_state()["articulations"]

    if movable:
        # Diagnostic reset only: no controller commands, physics steps, or bundle edits.
        copy = definition.model_copy(deep=True)
        evidence = {}
        for item in copy.articulations:
            if item.name not in movable:
                continue
            actual = initial[item.name]
            evidence[item.name] = {}
            for (joint, start), (lo, hi) in zip(actual["joints"].items(), actual["joint_limits"], strict=True):
                target = opposite_limit(start, lo, hi)
                item.initial_joints[joint] = target
                evidence[item.name][joint] = dict(initial=start, lower=lo, upper=hi, target=target)
        backend = PhysicsBackend(physics, scene_definition=copy, scene_setup=configure)
        with SimulatorBridge(backend) as bridge:
            images = bridge.reset(seed=0).images
            observed = backend.scene.get_scene_state()["articulations"]
            for obj, joints in evidence.items():
                for joint, row in joints.items():
                    row["observed"] = observed[obj]["joints"][joint]
                    if row["observed"] != row["target"]:
                        raise ValueError(f"Joint reference did not reach endpoint: {obj}/{joint}")
            for i, name in enumerate(cameras):
                filename = endpoint_filename(i)
                save_frame(images, name, filename)
                refs.append({"camera_name": name, "image": filename, "state": ENDPOINT_STATE})
        write_json(folder / "joint_endpoint_evidence.json", evidence)
    write_json(folder / "agent_view.json", refs)
    # A thumbnail for existing reports and feedback, never an Imagine input.
    shutil.copyfile(folder / refs[0]["image"], folder / "agentview.png")


def packet_hash(folder):
    views, status, config = read_packet(folder)
    return digest(dict(views=[(view.camera_name, view.state, file_hash(view.image)) for view in views],
                       endpoints=file_hash(folder / "joint_endpoint_evidence.json") if views[-1].state == ENDPOINT_STATE else None,
                       status=status, config=config, thumbnail=file_hash(folder / "agentview.png")))


def prepare(bundle, agent_config, folder, *, reuse_only=False):
    from roboeden_robot import Robot
    from roboeden_runtime.configuration import load_runtime_configuration
    from roboeden_runtime.hosting.scene import setup

    runtime = load_runtime_configuration(agent_config)
    bundle = bundle.resolve(strict=True)
    info = json.loads((bundle / "bundle.json").read_bytes())
    if info.get("schema") != "roboeden-agent-assets-v1":
        raise ValueError("Expected a scene reconstruction agent bundle")
    robot = Robot.load_parameters(runtime.robot_configs, runtime.robot_id, camera_config=runtime.camera_config)
    binding = info["robot"]
    if binding["robot_id"] != robot["robot_id"] or binding["configuration_fingerprint"] != robot["configuration_fingerprint"]:
        raise ValueError("Reconstruction and selected runtime robot/calibration do not match")
    if any(folder.resolve().is_relative_to(root) for root in (bundle, runtime.robot_dir)):
        raise ValueError("Output must be outside the reconstruction and robot resources")
    source = dict(schema_version=3, scene_sha256=file_hash(bundle / info["scene"]),
                  agent_config_sha256=file_hash(runtime.path), robot_sha256=_tree_hash(runtime.robot_dir),
                  bundle_sha256=_tree_hash(bundle, skip=("recording",)))
    if folder.exists():
        if json.loads((folder / "source.json").read_bytes()) != dict(**source, packet_sha256=packet_hash(folder)):
            raise ValueError("Reconstruction or retained packet changed; choose a new output")
        return source
    if reuse_only:
        raise ValueError("Missing reconstruction packet under --reuse-only")
    definition, configure, metadata = setup(bundle, runtime)
    status, config = capabilities(robot), inventory(definition)
    validate_summary(status, config)
    if metadata["robot_camera_names"] != status["camera_names"]:
        raise ValueError("Public camera configuration mismatch")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "packet"
        write_json(staged / "robot_status.json", status)
        write_json(staged / "scene_config.json", config)
        render(staged, runtime, definition, configure, status["camera_names"])
        write_json(staged / "source.json", dict(**source, packet_sha256=packet_hash(staged)))
        staged.rename(folder)
    return source
