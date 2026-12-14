"""Load a robot-base asset bundle for the simulation host."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from roboeden_robot import Robot
from roboeden_sapien import CameraConfig, SceneDefinition

from ..configuration import RuntimeConfiguration


def _camera_pose(eye, target):
    """OpenCV camera pose: right, down, forward columns in world coordinates."""
    eye = np.asarray(eye, dtype=float)
    forward = np.asarray(target, dtype=float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    pose[:3, 3] = eye
    return pose.tolist()


def _apply_material(shapes, parameters):
    import sapien

    material_keys = ("static_friction_estimate", "dynamic_friction_estimate", "friction_estimate",
                     "restitution_estimate")
    for shape in shapes:
        if any(key in parameters for key in material_keys):
            # Match reconstruction validation: older bundles supply one friction estimate for static and dynamic friction.
            old = shape.get_physical_material()
            friction = parameters.get("friction_estimate")
            static = parameters.get("static_friction_estimate", old.static_friction if friction is None else friction)
            dynamic = parameters.get("dynamic_friction_estimate", old.dynamic_friction if friction is None else friction)
            restitution = parameters.get("restitution_estimate", old.restitution)
            shape.set_physical_material(sapien.physx.PhysxMaterial(static, dynamic, restitution))
        if "contact_offset_m" in parameters:
            shape.set_contact_offset(parameters["contact_offset_m"])
        if "rest_offset_m" in parameters:
            shape.set_rest_offset(parameters["rest_offset_m"])


def setup(package: Path, runtime: RuntimeConfiguration):
    """Return the scene declaration, reset callback and host-only source metadata."""
    package = package.expanduser().resolve()
    bundle = json.loads((package / "bundle.json").read_text())
    document = json.loads((package / bundle["scene"]).read_text())
    if bundle["world_frame"] != "robot_base" or document["world_frame"] != "robot_base":
        raise ValueError("The scene bundle must use robot_base coordinates")
    robot = Robot.load_parameters(
        runtime.robot_configs, runtime.robot_id, camera_config=runtime.camera_config
    )
    if document["frame_binding"]["root_link"] != robot["root_link"]:
        raise ValueError("Scene and runtime robot root links must match")
    transform = np.asarray(robot["initial_robot_base_pose_world"])
    declaration = document["definition"]
    declaration["config"]["gravity"] = (
        transform[:3, :3] @ declaration["config"]["gravity"]
    ).tolist()
    for item in declaration["objects"]:
        item["T_world_object"] = (transform @ item["T_world_object"]).tolist()
        if item["visual_mesh"]:
            item["visual_mesh"] = str(package / item["visual_mesh"])
        item["collision_meshes"] = [
            str(package / path) for path in item["collision_meshes"]
        ]
    joint_speeds = {}
    for item in declaration["articulations"]:
        item["T_world_root"] = (transform @ item["T_world_root"]).tolist()
        item["urdf_path"] = str(package / item["urdf_path"])
        joint_speeds[item["name"]] = {
            joint.attrib["name"]: float(joint.find("limit").attrib["velocity"])
            for joint in ET.parse(item["urdf_path"]).getroot().findall("joint")
            if joint.attrib["type"] != "fixed"
        }
    declaration["cameras"] = [
        CameraConfig(
            name="evaluation",
            width=960,
            height=720,
            K=[[780, 0, 480], [0, 780, 360], [0, 0, 1]],
            T_parent_camera=_camera_pose([-0.55, -1.15, 1.75], [0, 0, 0.87]),
            near=0.01,
            far=5,
        ).model_dump()
    ]
    definition = SceneDefinition.model_validate(declaration)
    estimates = document["shape_estimates"]
    lighting = document["render_settings"]
    light_direction = (transform[:3, :3] @ lighting["direction"]).tolist() if lighting else None

    def apply(scene, rng):
        import sapien

        for item in definition.objects:
            actor = scene._actors[item.name]
            body = actor.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
            _apply_material(body.get_collision_shapes(), estimates.get(item.name, {}))
        for item in definition.articulations:
            articulation = scene._robots[item.name]["robot"]
            parameters = estimates.get(item.name, {})
            for link in articulation.get_links():
                _apply_material(link.get_collision_shapes(), parameters)
            for joint in articulation.get_active_joints():
                if "joint_friction" in parameters:
                    joint.set_friction(parameters["joint_friction"])
                joint.max_velocity = joint_speeds[item.name][joint.name]
        if lighting:
            for light in list(scene.native.render_system.lights):
                scene.native.remove_light(light)
            scene.native.set_ambient_light(lighting["ambient"])
            scene.native.add_directional_light(
                light_direction, lighting["color"], shadow=False
            )

    metadata = dict(
        scene_package=str(package),
        scene_file=str(package / bundle["scene"]),
        source_frame="robot_base",
        runtime_config=str(runtime.path),
        robot_id=runtime.robot_id,
        robot_camera_names=list(robot["cameras"]),
        root_link=robot["root_link"],
        T_world_base=transform.tolist(),
        physics_hz=definition.config.physics_hz,
        entities=[
            item.name for item in (*definition.objects, *definition.articulations)
        ],
    )
    return definition, apply, metadata
