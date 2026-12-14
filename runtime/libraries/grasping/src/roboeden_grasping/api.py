"""Camera-frame grasp generation using a standalone published gripper."""

from dataclasses import replace
from numbers import Integral
from collections.abc import Mapping
import json
from types import SimpleNamespace
import time
import tomllib
from importlib.resources import files

import numpy as np

from roboeden_robot.cameras import rigid

from .generator import GraspGenerator as _GeometryGenerator
from ._screening import distinct_indices


class GraspGenerator:
    """Load only gripper resources; return candidates without selecting an action."""

    def __init__(
        self,
        robot_id=None,
        *,
        robot_configs=None,
        config_path=None,
        native_dir=None,
        network_source=None,
        network_checkpoints=None,
        camera_config=None,
    ):
        if robot_id is None:
            from roboeden_robot import load_selection

            selected = load_selection()
            robot_id = selected.robot_id
            if robot_configs is None:
                robot_configs = selected.robot_configs
        from roboeden_robot import RobotRegistry
        from roboeden_robot.motion_planning.api import MotionPlanning

        registry = RobotRegistry(robot_configs, robot_id=robot_id, model_kind="gripper")
        spec = registry.models[f"{robot_id}/gripper"]
        planning = MotionPlanning(registry, spec)
        gripper = SimpleNamespace(spec=spec, motion_planning=planning, joint_names=spec.joint_names)
        self._geometry = _GeometryGenerator(gripper, config_path=config_path, native_dir=native_dir)
        self._planning = planning
        self._camera_config = camera_config
        from roboeden_robot.config import local_path

        directory = spec.manifest.parent
        profile = json.loads((directory / "robot_config.json").read_text())
        calibration = json.loads(
            local_path(
                profile["cameras"] if camera_config is None else camera_config, directory
            ).read_text()
        )
        self._observed_finger_names = tuple(calibration["gripper_joint_names"])
        from .network import NetworkProposals

        repository = None
        if network_source is None or network_checkpoints is None:
            from roboeden_robot.config import repository_root

            repository = repository_root()
        self._network = NetworkProposals(
            self._geometry.geometry.directory,
            network_source or repository / "runtime/third_party/GraspGenX",
            network_checkpoints or repository / "runtime/resources/models/graspgenx/release",
        )
        self.diagnostics = {}

    def warmup(self):
        """Explicitly load GraspGenX; ordinary geometry calls retain lazy loading."""
        from .network import _NETWORK_LOCK

        with _NETWORK_LOCK:
            self._network._initialize()

    def generate(
        self,
        image,
        mask,
        camera_name,
        *,
        depth,
        T_world_camera,
        T_world_root,
        joints,
        seed=0,
        proposal_strategy="lazy",
        max_candidates=None,
        max_anchors=None,
        roll_samples=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all feasible unique camera-frame poses and scores as NumPy arrays.

        Camera intrinsics are read from the named robot_configs calibration.
        Local support is estimated from depth outside the mask; gravity is
        world -Z. Both input poses and joints describe the capture state.
        max_candidates, max_anchors and roll_samples override geometry sampling
        for this call only; None uses each configured value. Network proposal_count
        is independent.
        """
        if proposal_strategy not in ("lazy", "all"):
            raise ValueError("proposal_strategy must be lazy or all")
        from roboeden_pointcloud import masked_pointclouds
        from roboeden_pointcloud.config import _radius
        from .calibration import calibrated_image

        camera, capture = rigid(T_world_camera, "T_world_camera"), rigid(T_world_root, "T_world_root")
        image = calibrated_image(
            self._geometry.geometry.directory,
            camera_name,
            image,
            depth,
            camera,
            camera_config=self._camera_config,
        )
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != np.shape(image.depth):
            raise ValueError("mask must be bool HxW aligned with image.depth")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not isinstance(joints, Mapping):
            values = np.asarray(joints)
            if values.shape == (len(self._observed_finger_names),) and len(
                self._observed_finger_names
            ) != len(self._planning.joint_names):
                joints = dict(zip(self._observed_finger_names, values))
        joints = self._planning.configuration_from_observation(joints).measured
        self.diagnostics = {}
        start = time.perf_counter()
        engine = self._geometry
        engine._refresh_config(max_candidates, max_anchors, roll_samples)
        config = tomllib.loads(
            (engine._config_path or files(__package__).joinpath("package_config.toml")).read_text()
        )
        voxel_radius = _radius(config["pointcloud"]["voxel_radius_m"])
        network_config = config["grasping_network"]
        if set(network_config) != {"proposal_count", "proposal_chunk"} or any(
            type(v) is not int or v < 1 for v in network_config.values()
        ):
            raise ValueError(
                "grasping_network requires positive integer proposal_count and proposal_chunk"
            )
        configuration = engine._configuration_snapshot
        radius = engine.point_radius
        from .support import SupportOptions, local_background, estimate_support

        support_options = SupportOptions.read(config.get("grasping_support"))
        # Reuse only the uploaded pixels. Voxel and contact geometry use
        # different precision, and each retains its own projection arithmetic.
        torch = engine.torch
        device_image = replace(
            image, depth=torch.tensor(np.ascontiguousarray(image.depth), device="cuda:0")
        )
        device_mask = torch.tensor(np.ascontiguousarray(mask), device="cuda:0")
        points, target = masked_pointclouds(device_image, device_mask, voxel_radius=voxel_radius)
        raw_counts = (len(points), len(target))

        def filtered(world, *, return_indices=False):
            local = np.ascontiguousarray((world - capture[:3, 3]) @ capture[:3, :3], dtype=np.float32)
            indices = self._planning.filter_self_from_pointcloud(
                local, joints, point_radius=radius, return_indices=True
            )
            return indices if return_indices else world[indices].copy()

        points, target = filtered(points), filtered(target)
        from .generator import _ProjectedView, _backproject

        contact_points, image_camera = _backproject(device_image, device_mask)
        raw_target = contact_points
        kept = filtered(raw_target, return_indices=True)
        if len(kept) != len(raw_target):
            pixels = np.flatnonzero(mask & np.isfinite(image.depth) & (np.asarray(image.depth) > 0))
            clean_mask = np.zeros_like(mask)
            clean_mask.flat[pixels[kept]] = True
            mask = clean_mask
            device_mask = torch.tensor(np.ascontiguousarray(mask), device="cuda:0")
            # A changed mask must use the filtered raster order, including
            # any batch-size-dependent rounding in the matrix products.
            if len(kept) and len(target):
                contact_points, _ = _backproject(device_image, device_mask)
        if not len(target):
            mask = np.zeros_like(mask)
        raw_target = raw_target[kept]
        support_start = time.perf_counter()
        if len(target) and len(raw_target):
            # The CPU ring test only uses this XY slab. Drop irrelevant points
            # on-device before copying background geometry back to the host.
            bounds = (
                raw_target[:, :2].min(0) - support_options.search_radius_m,
                raw_target[:, :2].max(0) + support_options.search_radius_m,
            )
            background, _ = _backproject(device_image, ~device_mask, xy_bounds=bounds)
            nearby = filtered(local_background(background, raw_target, support_options))
        else:
            nearby = np.empty((0, 3), np.float32)
        plane, support = estimate_support(nearby, raw_target, support_options)
        support["elapsed_s"] = time.perf_counter() - support_start
        common = dict(
            point_radius_m=radius,
            voxel_radius_m=voxel_radius,
            support=support,
            sampling={
                name: getattr(engine.options, name)
                for name in ("max_candidates", "max_anchors", "roll_samples")
            },
            support_mode="observed_plane" if plane is not None else "observed_surface",
            camera_name=camera_name,
            camera_K=image.K.copy(),
            scene_before=raw_counts[0],
            scene_after=len(points),
            target_before=raw_counts[1],
            target_after=len(target),
            filtered_scene_camera=(points - camera[:3, 3]) @ camera[:3, :3],
            filtered_target_camera=(target - camera[:3, 3]) @ camera[:3, :3],
        )
        if not len(target) or not len(raw_target):
            self.diagnostics = dict(
                common,
                backend="none",
                stages={},
                returned=0,
                network_initialized=self._network.initialized,
                native_scores=None,
                reason="insufficient_observation",
                total_s=time.perf_counter() - start,
            )
            return np.empty((0, 4, 4), np.float32), np.empty(0, np.float32)
        # Only the target mask is used for contact inference; all scene points
        # remain present in the final open-approach collision gate.
        inputs = dict(
            image=_ProjectedView(image, mask, contact_points, image_camera),
            mask=mask,
            support_plane=plane,
            collision_pointcloud=target,
            scene_pointcloud=points,
            view_mode="single_view",
            num_grasps=engine.options.max_candidates,
            seed=int(seed),
            max_candidates=max_candidates,
            max_anchors=max_anchors,
            roll_samples=roll_samples,
        )
        poses, scores = engine.generate(**inputs)
        stages = {"geometry": engine.diagnostics}
        backend = "geometry"
        native_scores = None
        pooled = [poses]
        pooled_scores = [scores]
        sources = ["geometry"] * len(poses)
        if not len(poses) or proposal_strategy == "all":
            poses, scores = engine.generate(**inputs, _free_space_backup=True)
            stages["free_space_backup"] = engine.diagnostics
            backend = "free_space_backup"
            if proposal_strategy == "all":
                pooled.append(poses)
                pooled_scores.append(scores)
                sources.extend(["free_space_backup"] * len(poses))
        if (not len(poses) or proposal_strategy == "all") and len(target) >= 30:
            proposals, native_scores = self._network.generate(
                target, int(seed), network_config["proposal_count"], network_config["proposal_chunk"]
            )
            inputs["num_grasps"] = len(proposals)
            poses, scores = engine.rank(proposals, **inputs)
            stages["graspgenx_ranked"] = engine.diagnostics
            backend = "graspgenx_ranked"
            if proposal_strategy == "all":
                pooled.append(poses)
                pooled_scores.append(scores)
                sources.extend(["graspgenx"] * len(poses))
        if proposal_strategy == "all":
            # Each branch already has depth, contact and closing certificates.
            # Merge scores and suppress duplicates without screening again.
            proposals = engine.torch.cat(pooled, dim=0)
            all_scores = engine.torch.cat(pooled_scores)
            host = proposals.cpu().numpy()
            values = all_scores.cpu().numpy()
            chosen = distinct_indices(host, values)
            poses, scores = proposals[chosen], all_scores[chosen]
            stages["combined_ranked"] = dict(
                returned=len(chosen),
                screened_poses=host,
                screened_scores=values,
                output_indices=np.asarray(chosen, np.int64),
                proposal_sources=sources,
                output_sources=[sources[i] for i in chosen],
                reused_branch_certificates=True,
            )
            backend = "combined_ranked"
        if engine._configuration_snapshot != configuration:
            raise RuntimeError(
                "Grasping configuration changed during generation; retry with a stable config file"
            )
        torch = engine.torch
        inverse = torch.as_tensor(np.linalg.inv(camera), dtype=poses.dtype, device=poses.device)
        result = inverse @ poses
        self.diagnostics = dict(
            common,
            backend=backend,
            stages=stages,
            returned=len(poses),
            network_initialized=self._network.initialized,
            native_scores=native_scores,
            total_s=time.perf_counter() - start,
        )
        return result.detach().cpu().numpy().copy(), scores.detach().cpu().numpy().copy()

    def visualize(self, poses, scores, *, depth=None, camera_name=None, mask=None):
        """Return an interactive Plotly figure containing every camera-frame grasp."""
        from .visualization import grasp_figure
        from .calibration import calibrated_image

        image = None
        if depth is not None:
            image = calibrated_image(
                self._geometry.geometry.directory,
                camera_name,
                np.zeros((*np.shape(depth), 3), np.uint8),
                depth,
                np.eye(4),
            )
        elif camera_name is not None:
            raise ValueError("camera_name requires depth for visualization")
        return grasp_figure(poses, scores, self._geometry.geometry, image=image, mask=mask)

    def collision_vertices(self):
        """Return independent (2,V,3) source collision vertices, open then closed.

        Float32 metres in the standalone gripper root frame; includes every
        collision element's convex-hull vertices, without obstacle inflation.
        These are the configured symmetric prismatic endpoint states, not FK
        for arbitrary joint inputs. Reading them performs no collision query.
        """
        return self._geometry.geometry.source_vertices.copy()
