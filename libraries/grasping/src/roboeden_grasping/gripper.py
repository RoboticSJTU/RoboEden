"""Contact pad boxes and joint limits from the published standalone gripper."""

import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from roboeden_robot.config import local_path


class GripperGeometry:
    def __init__(self, robot):
        import torch
        import pytorch_kinematics as pk

        if robot.spec.kind != "gripper":
            raise ValueError("Pass the standalone gripper model, not the full robot")
        self.planning = robot.motion_planning
        directory = robot.spec.manifest.parent
        profile = json.loads((directory / "robot_config.json").read_text())
        contact = profile.get("grasping", {})
        if contact.get("schema_version") != 1:
            raise ValueError("robot_config.json requires grasping contact metadata")
        if contact.get("closing_axis") != [1, 0, 0] or contact.get("approach_axis") != [0, 0, 1]:
            raise ValueError("Contact adapter requires root X closing and +Z approach")
        from .depth_geometry import depth_segments

        descriptor = json.loads(local_path(profile["graspgenx_config"], directory).read_text())
        self.depth_segments = depth_segments(descriptor.get("sweep"))
        self.depth_geometry_config = {
            name: descriptor["sweep"][name]
            for name in ("extents_open", "offset_open", "fingertip_depth")
        }
        self.open = self.planning.configuration(contact["open"])
        self.closed = self.planning.configuration(contact["close"])
        if not bool(self.planning.validate(self.open)):
            raise ValueError("Open gripper has self collision")
        data = json.loads(robot.spec.manifest.read_text())
        urdf = ET.parse(local_path(data["source_urdf"], directory)).getroot()
        if any(j.get("type") not in ("fixed", "prismatic") for j in urdf.findall("joint")):
            raise ValueError("Parallel contact adapter requires prismatic active joints")
        boxes = {}
        collision_vertices = []
        for link in urdf.findall("link"):
            for element in link.findall("collision"):
                origin = element.find("origin")
                T = np.eye(4)
                if origin is not None:
                    T[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    T[:3, :3] = Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    ).as_matrix()
                mesh = element.find("geometry/mesh")
                solid_box = element.find("geometry/box")
                if mesh is not None:
                    import trimesh

                    geometry = trimesh.load_mesh(local_path(mesh.get("filename"), directory))
                    vertices = np.array(geometry.vertices) * np.fromstring(
                        mesh.get("scale", "1 1 1"), sep=" "
                    )
                    vertices = vertices[ConvexHull(vertices).vertices]
                elif solid_box is not None:
                    signs = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]])
                    vertices = signs * np.fromstring(solid_box.get("size"), sep=" ") / 2
                else:
                    raise ValueError("Source plane checker supports mesh and box collisions")
                collision_vertices.append((link.get("name"), vertices @ T[:3, :3].T + T[:3, 3]))
                if element.get("name") in contact["pad_collision_names"]:
                    box = element.find("geometry/box")
                    if box is None:
                        raise ValueError("Contact pad must be a URDF box")
                    boxes[element.get("name")] = (
                        link.get("name"),
                        T,
                        np.fromstring(box.get("size"), sep=" "),
                    )
        if len(boxes) != 2 or set(boxes) != set(contact["pad_collision_names"]):
            raise ValueError("Exactly two named contact pad boxes are required")
        for link in urdf.findall("link"):
            for element in list(link):
                if element.tag in ("visual", "collision"):
                    link.remove(element)
        chain = pk.build_chain_from_urdf(ET.tostring(urdf)).to(device="cuda:0", dtype=torch.float32)
        names = chain.get_joint_parameter_names()
        from roboeden_robot.joint_coupling import JointCoupling

        coupling = JointCoupling(urdf)
        indices, multipliers, offsets = coupling.tensor_parameters(names, list(robot.joint_names))
        joints = torch.tensor(np.stack([self.open, self.closed])[:, indices], device="cuda:0")
        joints = joints * torch.tensor(multipliers, device="cuda:0") + torch.tensor(
            offsets, device="cuda:0"
        )
        transforms = chain.forward_kinematics(joints)
        source_vertices = []
        for link, vertices in collision_vertices:
            matrices = transforms[link].get_matrix().detach().cpu().numpy()
            source_vertices.append(
                np.einsum("bij,sj->bsi", matrices[:, :3, :3], vertices) + matrices[:, None, :3, 3]
            )
        self.source_vertices = np.concatenate(source_vertices, axis=1).astype(np.float32)
        bounds = []
        signs = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]])
        for name in contact["pad_collision_names"]:
            link, T, size = boxes[name]
            matrices = transforms[link].get_matrix().detach().cpu().numpy() @ T
            vertices = (
                np.einsum("bij,sj->bsi", matrices[:, :3, :3], signs * size / 2)
                + matrices[:, None, :3, 3]
            )
            # Rotated pads need an oriented-contact adapter, not their AABBs.
            if not np.allclose(
                np.sort(np.abs(matrices[0, :3, :3]), axis=0), [[0] * 3, [0] * 3, [1] * 3], atol=1e-5
            ):
                raise ValueError("Contact pad axes must align with gripper root axes")
            bounds.append(np.stack([vertices.min(axis=1), vertices.max(axis=1)], axis=1))
        bounds = np.array(bounds)
        order = np.argsort(bounds[:, 0, :, 0].mean(axis=1))
        left, right = bounds[order]
        self.open_gap = float(right[0, 0, 0] - left[0, 1, 0])
        self.closed_gap = float(right[1, 0, 0] - left[1, 1, 0])
        if (
            not np.allclose(left[0, :, 1:], left[1, :, 1:], atol=1e-6, rtol=0)
            or not np.allclose(right[0, :, 1:], right[1, :, 1:], atol=1e-6, rtol=0)
            or not np.isclose(right[0, 0, 0] + left[0, 1, 0], right[1, 0, 0] + left[1, 1, 0], atol=1e-6)
        ):
            raise ValueError("Contact adapter requires symmetric X motion with a fixed pad midpoint")
        low = np.maximum(left[0, 0, 1:], right[0, 0, 1:])
        high = np.minimum(left[0, 1, 1:], right[0, 1, 1:])
        if self.open_gap <= self.closed_gap or np.any(high <= low):
            raise ValueError("Invalid contact pad overlap or opening motion")
        self.pad_center = np.r_[0.5 * (left[0, 1, 0] + right[0, 0, 0]), (low + high) / 2].astype(
            np.float32
        )
        self.pad_half = ((high - low) / 2).astype(np.float32)
        self.spheres = self.planning.fk(self.open[None])[0]
        self.plane_spheres = np.concatenate([self.spheres, self.planning.fk(self.closed[None])[0]])
        self.contact_spheres = np.zeros(len(self.spheres), dtype=bool)
        for bound in (left[0], right[0]):
            self.contact_spheres |= (
                (self.spheres[:, :3] - self.spheres[:, 3:4] >= bound[0] - 2e-5)
                & (self.spheres[:, :3] + self.spheres[:, 3:4] <= bound[1] + 2e-5)
            ).all(axis=1)
        if not self.contact_spheres.any() or self.contact_spheres.all():
            raise ValueError("Cannot identify contact-contained collision spheres")
        self.directory = directory

    def plane_valid(self, poses, plane, *, widths=None, approach=0.0):
        """Exact source-mesh halfspace endpoints for affine prismatic motion."""
        if widths is None:
            vertices = self.source_vertices[0][None]
        else:
            fraction = np.clip(
                (np.asarray(widths) - self.closed_gap) / (self.open_gap - self.closed_gap), 0, 1
            )
            vertices = (
                self.source_vertices[1][None]
                + fraction[:, None, None] * (self.source_vertices[0] - self.source_vertices[1])[None]
            )
        normal = np.einsum("bi,bij->bj", np.broadcast_to(plane[:3], (len(poses), 3)), poses[:, :3, :3])
        vertices = np.broadcast_to(vertices, (len(poses), *vertices.shape[1:]))
        margin = (
            np.einsum("bvi,bi->bv", vertices, normal) + (poses[:, :3, 3] @ plane[:3] + plane[3])[:, None]
        )
        value = margin.min(axis=1)
        if approach:
            value += np.minimum(0, -approach * (poses[:, :3, 2] @ plane[:3]))
        return value >= 1e-5

    def _closing_joints(self, widths, steps):
        fraction = np.clip((widths - self.closed_gap) / (self.open_gap - self.closed_gap), 0, 1)
        fraction = 1 + np.linspace(0, 1, steps)[None] * (fraction[:, None] - 1)
        joints = self.closed[None, None] + fraction[:, :, None] * (self.open - self.closed)[None, None]
        return joints.reshape(-1, len(self.open))

    def _closing_tensor(self, poses, widths, steps=5):
        """Keep sampled FK and transformed spheres on the collision device."""
        import torch

        joints = self._closing_joints(widths, steps)
        balls = self.planning._sphere_batch(joints).reshape(len(poses), steps, -1, 4)
        transform = torch.as_tensor(poses, device=balls.device)
        rotation = transform[:, None, None, :3, :3]
        # Preserve the float32 three-term contraction order of np.einsum.
        xyz = rotation[..., 0] * balls[..., 0:1]
        xyz = xyz + rotation[..., 1] * balls[..., 1:2]
        xyz = xyz + rotation[..., 2] * balls[..., 2:3]
        balls[..., :3] = xyz + transform[:, None, None, :3, 3]
        return balls

    def closing_sets(self, poses, widths, steps=5):
        """Sample closure to first contact; never command penetration past it."""
        joints = self._closing_joints(widths, steps)
        local = self.planning.fk(joints).reshape(len(poses), steps, -1, 4)
        result = local.copy()
        result[..., :3] = (
            np.einsum("bij,btpj->btpi", poses[:, :3, :3], local[..., :3]) + poses[:, None, None, :3, 3]
        )
        return result
