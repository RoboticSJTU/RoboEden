"""Host-only implementation of the human-help example (explicit scene-truth exception).

No robot trajectory, IK or inference. Only the named apple is changed. The site
is developer-owned for this reconstructed scene, not a general placement planner.
"""
from itertools import count
from time import perf_counter
import numpy as np
from roboeden_runtime._io import atomic_json


def apple_to_table_handler(backend, definition, evidence, save_rgb, record):
    import sapien

    sequence = count(1)
    objects = {item.name: item for item in definition.objects}

    def execute():
        started = perf_counter()
        apple_spec, table_spec = objects["red_apple"], objects["observed_table"]
        if table_spec.shape != "box" or apple_spec.body_type != "dynamic":
            raise ValueError("unsupported_human_assistance_scene")
        actors = backend.scene._actors
        apple, table = actors["red_apple"], actors["observed_table"]
        body = apple.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if body is None:
            raise ValueError("apple_is_not_dynamic")
        # Exact collision vertices, only in the host-only artificial assistance path.
        vertices = []
        for mesh in apple_spec.collision_meshes:
            with open(mesh) as stream:
                vertices.extend([float(x) for x in line.split()[1:4]]
                                for line in stream if line.startswith("v "))
        vertices = np.asarray(vertices) * np.asarray(apple_spec.scale)
        if vertices.ndim != 2 or not len(vertices):
            raise ValueError("missing_apple_geometry")
        before = apple.pose.to_transformation_matrix().copy()
        table_pose = table.pose.to_transformation_matrix()
        rotation = before[:3, :3]
        local_vertices = vertices @ rotation.T @ table_pose[:3, :3]
        local_center = np.array([-0.23, -0.28,
                                table_spec.half_size[2] - local_vertices[:, 2].min() + 0.001])
        if np.any(np.abs(local_vertices[:, :2] + local_center[:2]) >= np.asarray(table_spec.half_size[:2])):
            raise ValueError("apple_outside_table_site")
        target = before.copy()
        target[:3, 3] = table_pose[:3, :3] @ local_center + table_pose[:3, 3]
        label = f"human_help_{next(sequence):03d}"
        initial = backend.get_observation()
        initial_images = save_rgb(initial, label + "_before")
        apple.set_pose(sapien.Pose(target))
        body.set_linear_velocity([0, 0, 0])
        body.set_angular_velocity([0, 0, 0])
        # The backend normally captures after a robot step. Here there is no step.
        backend._observation = backend._capture()
        final = backend.get_observation()
        final_images = save_rgb(final, label + "_after")
        record(final)
        atomic_json(evidence / (label + ".json"), dict(
            execution_kind="simulated_human_help", actor="red_apple",
            before=before.tolist(), after=apple.pose.to_transformation_matrix().tolist(),
            table_pose=table_pose.tolist(), table_half_size=list(table_spec.half_size),
            apple_table_local_bounds=(np.array([local_vertices.min(0), local_vertices.max(0)]) + local_center).tolist(),
            robot_joints_before=initial.robot_state.joint_positions.tolist(),
            robot_joints_after=final.robot_state.joint_positions.tolist(),
            physics_steps=0, initial_images=initial_images, final_images=final_images,
            elapsed_seconds=perf_counter() - started,
        ))
        return final

    return execute


def handlers(backend, definition, evidence, save_rgb, record):
    """Explicit simulation-only capabilities installed by this application."""
    action=apple_to_table_handler(backend,definition,evidence,save_rgb,record)
    def execute():
        observation=action()
        return dict(status='completed',completed_steps=0,total_steps=0,truncated=False,
                    command_outcome_unknown=False,execution_kind='simulated_human_help',observation=observation)
    return {'human_help_apple_to_table':execute}
