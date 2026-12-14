"""Geometry-constructed parallel-jaw grasps with a final native VAMP gate."""

from dataclasses import asdict, dataclass, fields, replace
from importlib.resources import files
from numbers import Integral, Real
from pathlib import Path
import math
import time
import tomllib

import numpy as np
from scipy.spatial import cKDTree

from .contact_policy import ContactPolicy, bilateral, shallow_slip_penalty
from .collision import SphereEnvironment, load_library, _DEPTH_EPSILON_M
from .gripper import GripperGeometry
from ._screening import distinct_indices, screen_closure

try:
    from roboeden_pointcloud._rows import unique_rows as _unique_rows
except ModuleNotFoundError:  # Older pointcloud installations
    _unique_rows = np.unique


@dataclass(frozen=True)
class _Options:
    friction_coefficient: float
    surface_spacing_m: float
    contact_tolerance_m: float
    min_contact_area_m2: float
    edge_margin_m: float
    clearance_m: float
    max_local_lift_m: float
    approach_m: float
    collision_spacing_m: float
    max_surface_points: int
    max_anchors: int
    max_candidates: int
    roll_samples: int
    depth_relaxation_m: float
    robustness_translation_m: float
    normal_margin_deg: float
    outline_depth_m: float
    local_lift_pose_chunk: int
    local_lift_point_chunk: int
    local_lift_max_iterations: int
    local_lift_epsilon_m: float
    max_view_approach_angle_deg: float
    contact_policy: ContactPolicy = ContactPolicy()


def _configuration(path):
    source = Path(path) if path else files(__package__).joinpath("package_config.toml")
    data = tomllib.loads(source.read_text(encoding="utf-8"))
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported package configuration schema")
    values = data.get("grasping", {})
    if isinstance(values, dict):
        values = values.copy()
        legacy = values.pop("balance_weight", 0.0)
        if isinstance(legacy, bool) or not isinstance(legacy, Real) or not 0 <= legacy < 1:
            raise ValueError("Legacy balance_weight must be in [0,1); it no longer affects ranking")
    expected = {f.name for f in fields(_Options)} - {"contact_policy"}
    if not isinstance(values, dict) or values.keys() != expected:
        raise ValueError("Grasping configuration must contain exactly the documented fields")
    options = _Options(**values, contact_policy=ContactPolicy.read(data.get("grasping_contact", {})))
    for field in fields(options):
        if field.name == "contact_policy":
            continue
        value = getattr(options, field.name)
        if field.name in (
            "max_surface_points",
            "max_anchors",
            "max_candidates",
            "roll_samples",
            "local_lift_pose_chunk",
            "local_lift_point_chunk",
            "local_lift_max_iterations",
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{field.name} must be a positive integer")
        elif field.name == "depth_relaxation_m":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError("depth_relaxation_m must be finite and nonnegative")
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{field.name} must be finite and positive")
    if options.max_view_approach_angle_deg > 90:
        raise ValueError("max_view_approach_angle_deg must be in (0,90]")
    radius = data.get("motion_planning", {}).get("point_radius_m")
    if (
        isinstance(radius, bool)
        or not isinstance(radius, Real)
        or not math.isfinite(radius)
        or radius < 0
    ):
        raise ValueError("motion_planning.point_radius_m must be finite and nonnegative")
    return options, float(radius)


def _points(value, name):
    import torch

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite (N,3) points, in metres")
    return np.ascontiguousarray(result)


def _camera(value):
    T = np.asarray(value, dtype=np.float64)
    if (
        T.shape != (4, 4)
        or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("camera_pose must be a rigid T_world_camera")
    return T


@dataclass(frozen=True)
class _ProjectedView:
    """Per-request contact data for the exact mask used by every proposal branch."""

    image: object
    mask: np.ndarray
    points: np.ndarray
    camera: np.ndarray


def _contact_view(image, mask):
    if isinstance(image, _ProjectedView):
        if image.mask is not mask:
            raise ValueError("Precomputed contact points require the original mask")
        return image
    points, camera = _backproject(image, mask)
    return _ProjectedView(image, mask, points, camera)


def _backproject(image, mask, *, xy_bounds=None):
    from roboeden_pointcloud import RGBDImage
    import torch

    if not isinstance(image, RGBDImage):
        raise TypeError("image must be roboeden_pointcloud.RGBDImage")
    depth = torch.as_tensor(image.depth, device="cuda:0")
    mask = torch.as_tensor(mask, device="cuda:0")
    if (
        depth.ndim != 2
        or not depth.is_floating_point()
        or mask.shape != depth.shape
        or mask.dtype != torch.bool
    ):
        raise ValueError("mask must be bool HxW aligned with floating metre depth")
    K = np.asarray(image.K, dtype=float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or abs(np.linalg.det(K)) < 1e-15
    ):
        raise ValueError("Invalid pinhole camera intrinsics")
    offset = image.pixel_center_offset
    if (
        isinstance(offset, bool)
        or not isinstance(offset, (int, float))
        or not np.isfinite(offset)
        or not 0 <= offset <= 1
    ):
        raise ValueError("pixel_center_offset must be in [0,1]")
    T = _camera(image.T_world_camera)
    y, x = torch.where(mask & torch.isfinite(depth) & (depth > 0))
    pixel = torch.stack([x.float() + offset, y.float() + offset, torch.ones_like(x).float()], dim=1)
    ray = pixel @ torch.tensor(np.linalg.inv(K).T, dtype=torch.float32, device="cuda:0")
    points = ray * (depth[y, x] / ray[:, 2])[:, None]
    points = points @ torch.tensor(T[:3, :3].T, dtype=torch.float32, device="cuda:0") + torch.tensor(
        T[:3, 3], device="cuda:0"
    )
    points = points.float()
    if xy_bounds is not None:
        low, high = (torch.as_tensor(x, device=points.device) for x in xy_bounds)
        points = points[((points[:, :2] >= low) & (points[:, :2] <= high)).all(dim=1)]
    return points.cpu().numpy(), T


def _surface_indices(points, normals, origins, options, rng):
    """Choose the same representative per cell, source view and orientation class."""
    cells = np.floor(points / options.surface_spacing_m).astype(np.int64)
    views = None
    if origins is not None:
        _, views = _unique_rows(origins, axis=0, return_inverse=True)
        keys = np.column_stack([cells, views])
    elif normals is not None:
        # Opposing thin surfaces can share a spatial cell. Keep their observed
        # orientation classes rather than collapsing one side out of existence.
        orientation = (normals > 0).astype(np.int64) @ np.array([1, 2, 4])
        keys = np.column_stack([cells, orientation])
    else:
        keys = cells
    _, indices = _unique_rows(keys, axis=0, return_index=True)
    if len(indices) > options.max_surface_points:
        indices = rng.choice(indices, options.max_surface_points, replace=False)
    return indices, views


def _proxy_surface(points, normals, options, rng, torch):
    """Sample constructed sidewalls with known normals, without a tangent fit.

    The proposal scorer uses only positions and the supplied normals. The
    general surface constructor still needs neighbourhood quality for ranking.
    """
    indices, _ = _surface_indices(points, normals, None, options, rng)
    return torch.tensor(points[indices], device="cuda:0"), torch.tensor(
        normals[indices], device="cuda:0"
    )


def _surface(points, normals, camera, origins, options, rng, torch):
    indices, views = _surface_indices(points, normals, origins, options, rng)
    p = torch.tensor(points[indices], device="cuda:0")
    if origins is None:
        neighbours = cKDTree(points).query(points[indices], k=min(24, len(points)), workers=1)[1]
    else:
        # Thin opposing walls from different views must not contaminate each
        # other's tangent fit. Fit within the originating observation first;
        # fuse the resulting observed surfels, not their raw neighbourhoods.
        neighbours = np.empty((len(indices), 24), dtype=np.int64)
        for view in np.unique(views[indices]):
            source = np.flatnonzero(views == view)
            selected = np.flatnonzero(views[indices] == view)
            count = min(24, len(source))
            nearest = cKDTree(points[source]).query(points[indices[selected]], k=count, workers=1)[1]
            nearest = np.asarray(nearest).reshape(len(selected), count)
            if count < 24:
                nearest = np.pad(nearest, ((0, 0), (0, 24 - count)), mode="edge")
            neighbours[selected] = source[nearest]
    local = torch.tensor(points[neighbours], device="cuda:0")
    offsets = local - local.mean(dim=1, keepdim=True)
    eigenvalues, eigenvectors = torch.linalg.eigh(offsets.transpose(1, 2) @ offsets)
    quality = ((eigenvalues[:, 1] - eigenvalues[:, 0]) / eigenvalues[:, 2].clamp_min(1e-12)).clamp(0, 1)
    if normals is None:
        n = eigenvectors[:, :, 0]
        if origins is not None:
            toward = torch.tensor(origins[indices], device="cuda:0") - p
        else:
            toward = (
                torch.tensor(camera[:3, 3], device="cuda:0") - p
                if camera is not None
                else p - p.mean(dim=0)
            )
        n = torch.where(((n * toward).sum(dim=1) < 0)[:, None], -n, n)
    else:
        n = torch.tensor(normals[indices], device="cuda:0")
    return p, n, quality


def _rotations(axes, count, torch):
    # Downward is the phase origin; the complete 360-degree roll is sampled.
    down = axes.new_tensor([0.0, 0.0, -1.0]).expand_as(axes)
    ref = down - (down * axes).sum(dim=1, keepdim=True) * axes
    alternative = axes.new_tensor([0.0, 1.0, 0.0]).expand_as(axes)
    ref = torch.where(
        (ref.norm(dim=1) < 0.1)[:, None],
        alternative - (alternative * axes).sum(dim=1, keepdim=True) * axes,
        ref,
    )
    ref = torch.nn.functional.normalize(ref, dim=1)
    perpendicular = torch.cross(axes, ref, dim=1)
    angles = torch.arange(count, device="cuda:0") * (2 * math.pi / count)
    z = ref[:, None] * angles.cos()[None, :, None] + perpendicular[:, None] * angles.sin()[None, :, None]
    x = axes[:, None].expand_as(z)
    y = torch.cross(z, x, dim=-1)
    return torch.stack([x, y, z], dim=-1)


class GraspGenerator:
    """Cached standalone gripper geometry; generate() returns CUDA poses/scores.

    Not thread-safe: diagnostics belongs to the most recent successful call.
    No model weights, compilation or downloads occur during construction.
    """

    def __init__(self, gripper, *, config_path=None, native_dir=None):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Geometric grasp generation requires CUDA")
        self.torch = torch
        self._config_path = Path(config_path).absolute() if config_path is not None else None
        self.geometry = GripperGeometry(gripper)
        self._refresh_config()
        self.library = load_library(native_dir or self.geometry.directory / "grasping_native")
        self.diagnostics = {}

    def _refresh_config(self, max_candidates=None, max_anchors=None, roll_samples=None):
        # One read per public call; publish only a fully validated snapshot.
        options, radius = _configuration(self._config_path)
        overrides = {}
        for name, value in dict(
            max_candidates=max_candidates, max_anchors=max_anchors, roll_samples=roll_samples
        ).items():
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                    raise ValueError(f"{name} must be a positive integer or None")
                overrides[name] = int(value)
        options = replace(options, **overrides)
        if options.edge_margin_m >= self.geometry.pad_half.min():
            raise ValueError("edge_margin_m exceeds contact pad half-size")
        if 2 * (self.geometry.pad_half.min() - options.edge_margin_m) < 2 * options.surface_spacing_m:
            raise ValueError("Contact grid needs at least two cells per pad dimension")
        if options.robustness_translation_m >= self.geometry.pad_half.min() - options.edge_margin_m:
            raise ValueError("robustness_translation_m leaves no pad interior")
        if options.normal_margin_deg >= math.degrees(math.atan(options.friction_coefficient)):
            raise ValueError("normal_margin_deg exceeds the friction cone half-angle")
        self.options, self.point_radius = options, radius
        self._configuration_snapshot = dict(
            grasping=asdict(options), motion_planning=dict(point_radius_m=radius)
        )

    def _view_approach(self, poses, camera):
        """Gate approach by the ray from the observing camera to each pad center."""
        center = poses[:, :3, 3] + poses[:, :3, :3] @ self.geometry.pad_center
        ray = center - camera[:3, 3]
        distance = np.linalg.norm(ray, axis=1)
        cosine = np.einsum("bi,bi->b", ray, poses[:, :3, 2]) / np.maximum(distance, 1e-12)
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        passed = (distance > 1e-12) & (angle <= self.options.max_view_approach_angle_deg) & (cosine > 0)
        return passed, angle

    def generate(
        self,
        point_cloud=None,
        *,
        image=None,
        mask=None,
        images=None,
        masks=None,
        normals=None,
        camera_pose=None,
        collision_pointcloud=None,
        scene_pointcloud=None,
        support_plane=None,
        center_of_mass=None,
        view_mode="surface",
        num_grasps=200,
        seed=0,
        _free_space_backup=False,
        max_candidates=None,
        max_anchors=None,
        roll_samples=None,
    ):
        """Construct and validate up to num_grasps T_world_gripper_root poses.

        Supply point_cloud OR image+mask. collision_pointcloud defaults to the
        original input points, never to the downsampled contact representation.
        All returned poses have an analytic continuous open-approach certificate
        against that exact cloud and scene_pointcloud. No target is removed.
        """
        self._refresh_config(max_candidates, max_anchors, roll_samples)
        if isinstance(num_grasps, bool) or not isinstance(num_grasps, Integral) or num_grasps < 0:
            raise ValueError("num_grasps must be a nonnegative integer")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if view_mode not in ("surface", "top_down", "single_view"):
            raise ValueError("view_mode must be surface, top_down or single_view")
        if view_mode in ("top_down", "single_view") and (
            image is None or mask is None or images is not None or point_cloud is not None
        ):
            raise ValueError(f"{view_mode} requires one image/mask")
        if view_mode == "top_down" and support_plane is None:
            raise ValueError("top_down requires support_plane")
        if center_of_mass is not None:
            center_of_mass = np.asarray(center_of_mass, dtype=np.float32)
            if center_of_mass.shape != (3,) or not np.isfinite(center_of_mass).all():
                raise ValueError("center_of_mass must be finite world XYZ in metres")
        origins = None
        if images is not None or masks is not None:
            if (
                point_cloud is not None
                or image is not None
                or mask is not None
                or camera_pose is not None
            ):
                raise ValueError(
                    "images/masks are mutually exclusive with point_cloud and image/mask/camera_pose"
                )
            if images is None or masks is None:
                raise ValueError("Supply both images and masks")
            images, masks = list(images), list(masks)
            if len(images) != len(masks):
                raise ValueError("images and masks must have equal lengths")
            projected = [_backproject(frame, selected) for frame, selected in zip(images, masks)]
            points = (
                np.concatenate([row[0] for row in projected])
                if projected
                else np.empty((0, 3), dtype=np.float32)
            )
            origins = (
                np.concatenate([np.broadcast_to(T[:3, 3], p.shape) for p, T in projected])
                if projected
                else points.copy()
            )
        elif point_cloud is None:
            if image is None or mask is None:
                raise ValueError("Supply point_cloud or image and mask")
            view = _contact_view(image, mask)
            image, points, image_camera = view.image, view.points, view.camera
            if camera_pose is not None:
                raise ValueError("image already specifies camera pose")
            camera_pose = image_camera
            origins = np.broadcast_to(image_camera[:3, 3], points.shape)
        else:
            if image is not None or mask is not None:
                raise ValueError("point_cloud and image/mask are mutually exclusive")
            points = _points(point_cloud, "point_cloud")
        camera = None if camera_pose is None else _camera(camera_pose)
        if normals is not None:
            normals = _points(normals, "normals")
            if normals.shape != points.shape or not np.allclose(
                np.linalg.norm(normals, axis=1), 1, atol=0.01
            ):
                raise ValueError("normals must be unit outward vectors aligned with point_cloud")
        collision_points = (
            points
            if collision_pointcloud is None
            else _points(collision_pointcloud, "collision_pointcloud")
        )
        # An empty cloud cannot certify any nonempty observed target.
        if len(points) and not len(collision_points):
            raise ValueError("collision_pointcloud cannot be empty for a nonempty target")
        scene = None if scene_pointcloud is None else _points(scene_pointcloud, "scene_pointcloud")
        plane = None
        if support_plane is not None:
            plane = np.asarray(support_plane, dtype=np.float32)
            if (
                plane.shape != (4,)
                or not np.isfinite(plane).all()
                or not np.isclose(np.linalg.norm(plane[:3]), 1, atol=1e-5)
            ):
                raise ValueError("support_plane must be unit [nx,ny,nz,d], free side n.p+d >= 0")
        self.diagnostics = {}
        torch, options, model = self.torch, self.options, self.geometry
        start = time.perf_counter()
        if view_mode in ("top_down", "single_view"):
            from .proposals import evaluate

            if _free_space_backup and view_mode != "single_view":
                raise ValueError("Free-space backup requires single_view input")
            return evaluate(
                self,
                points,
                image,
                mask,
                collision_points,
                scene,
                plane,
                center_of_mass,
                num_grasps,
                seed,
                view_mode=view_mode,
                free_space_backup=_free_space_backup,
            )
        if _free_space_backup:
            raise ValueError("Free-space backup requires single_view input")
        context = dict(
            view_mode=view_mode,
            center_of_mass_source="provided" if center_of_mass is not None else "surface_centroid",
        )
        with torch.inference_mode():
            if len(points) < 6 or num_grasps == 0:
                return self._empty(
                    start,
                    reason="zero_budget" if num_grasps == 0 else "insufficient_observation",
                    context=context,
                )
            if center_of_mass is None:
                _, unique = _unique_rows(
                    np.floor(points / options.surface_spacing_m), axis=0, return_index=True
                )
                center_of_mass = points[unique].mean(axis=0)
            context["center_of_mass_m"] = np.asarray(center_of_mass, dtype=np.float32)
            rng = np.random.default_rng(seed)
            p, n, quality = _surface(points, normals, camera, origins, options, rng, torch)
            R, centers = self._construct(p, n, quality, rng)
            constructed = len(R)
            if len(R):
                R, centers, _, _ = self._contacts(p, n, R, centers)
            initial = torch.eye(4, device="cuda:0").repeat(len(R), 1, 1)
            initial[:, :3, :3] = R
            initial[:, :3, 3] = centers - torch.einsum(
                "bij,j->bi", R, torch.as_tensor(model.pad_center, device="cuda:0")
            )
            moved, depth_info = self._depth_poses(initial.cpu().numpy(), collision_points, scene, seed)
            context.update(depth_info)
            keep = torch.as_tensor(depth_info["depth_passed"], device="cuda:0")
            if camera is not None:
                visible, _ = self._view_approach(moved, camera)
                keep &= torch.as_tensor(visible, device="cuda:0")
                context["view_approach_free"] = int(visible.sum())
            moved = torch.as_tensor(moved, device="cuda:0")
            R = moved[:, :3, :3]
            centers = moved[:, :3, 3] + torch.einsum(
                "bij,j->bi", R, torch.as_tensor(model.pad_center, device="cuda:0")
            )
            R, centers = R[keep], centers[keep]
            if len(R):
                # Keep lateral placement fixed after computing its depth bound.
                R, centers, score, info = self._contacts(p, n, R, centers, recenter=False)
            evidence = "two_sided"
            if not len(R):
                return self._empty(
                    start,
                    constructed=constructed,
                    reason="insufficient_bilateral_support"
                    if constructed
                    else "no_opposing_contact_pairs",
                    context=context,
                )
            contact_score = score.clone()
            arm = torch.as_tensor(center_of_mass, device="cuda:0", dtype=torch.float32) - centers
            gravity = arm.new_tensor([0.0, 0.0, -1.0]).expand_as(arm)
            moment = torch.cross(arm, gravity, dim=1)
            twist = (moment * R[:, :, 0]).sum(dim=1).abs()
            bend = (moment.square().sum(dim=1) - twist.square()).clamp_min(0).sqrt()
            patch_radius = (
                (torch.minimum(info["left_area_m2"], info["right_area_m2"]) / math.pi)
                .sqrt()
                .clamp_min(0.002)
            )
            balance = 1 / (
                1
                + (twist / patch_radius).square()
                + (bend / (info["predicted_width_m"] / 2 + patch_radius)).square()
            )
            score = contact_score
            info.update(
                contact_score=contact_score,
                balance_score=balance,
                gravity_lever_m=moment.norm(dim=1),
                twist_lever_m=twist,
            )
            poses = torch.eye(4, device="cuda:0").repeat(len(R), 1, 1)
            poses[:, :3, :3] = R
            poses[:, :3, 3] = centers - torch.einsum(
                "bij,j->bi", R, torch.tensor(model.pad_center, device="cuda:0")
            )
            host = poses.cpu().numpy()
            if camera is not None:
                visible, angle = self._view_approach(host, camera)
                context.update(view_approach_passed=visible, view_approach_angle_deg=angle)
            geometry_time = time.perf_counter() - start
            # First-entry depth geometry already certifies the whole approach.
            accepted = np.ones(len(host), dtype=bool)
            if camera is not None:
                accepted &= visible
            open_passed = int(accepted.sum())
            target_passed = screen_closure(
                self,
                host,
                info["predicted_width_m"].cpu().numpy(),
                accepted,
                observed=points,
                target=collision_points,
                scene=scene,
            )
            indices = np.flatnonzero(accepted)
            chosen = distinct_indices(host, score.cpu().numpy(), accepted, num_grasps)
            self.diagnostics = dict(
                configuration=self._configuration_snapshot,
                constructed=constructed,
                contact_valid=len(host),
                open_target_collision_free=open_passed,
                target_collision_free=target_passed,
                scene_collision_free=len(indices),
                returned=len(chosen),
                point_radius_m=float(self.point_radius),
                evidence=np.full(len(chosen), evidence),
                requires_bilateral_evidence=True,
                needs_more_views=False,
                failure_stage=None if chosen else "collision",
                geometry_s=geometry_time,
                total_s=time.perf_counter() - start,
                screened_poses=host.copy(),
                screened_scores=score.cpu().numpy().copy(),
                screened_evidence=np.full(len(host), evidence),
                open_target_passed=np.ones(len(host), bool),
                final_passed=accepted.copy(),
                output_indices=np.array(chosen, dtype=np.int64),
                **{key: value.cpu().numpy()[chosen] for key, value in info.items()},
                **context,
            )
            return poses[chosen].clone(), score[chosen].clone()

    def _empty(self, start, constructed=0, reason="insufficient_bilateral_support", context=None):
        self.diagnostics = dict(
            configuration=self._configuration_snapshot,
            constructed=constructed,
            contact_valid=0,
            target_collision_free=0,
            open_target_collision_free=0,
            scene_collision_free=0,
            returned=0,
            point_radius_m=float(self.point_radius),
            evidence=np.empty(0, dtype="U10"),
            geometry_s=time.perf_counter() - start,
            total_s=time.perf_counter() - start,
        )
        self.diagnostics.update(
            requires_bilateral_evidence=True,
            needs_more_views=reason != "zero_budget",
            failure_stage=reason,
        )
        self.diagnostics.update(context or {})
        return self.torch.empty((0, 4, 4), device="cuda:0"), self.torch.empty(0, device="cuda:0")

    def _construct(self, p, n, quality, rng, roll_samples=None):
        torch, opt, model = self.torch, self.options, self.geometry
        good = torch.where(quality > 0.08)[0].cpu().numpy()
        if len(good) > opt.max_anchors:
            good = rng.choice(good, opt.max_anchors, replace=False)
        anchors = torch.tensor(good, device="cuda:0")
        a, an = p[anchors], n[anchors]
        delta = p[None] - a[:, None]
        cosine = math.cos(math.atan(opt.friction_coefficient) - math.radians(opt.normal_margin_deg))
        axes = torch.nn.functional.normalize(n[None] - an[:, None], dim=-1)
        separation = (delta * axes).sum(dim=-1)
        opposition = -(an[:, None] * n[None]).sum(dim=-1)
        padding = self.point_radius + opt.clearance_m
        tangent = (delta - separation[..., None] * axes).norm(dim=-1)
        # These are patch anchors, not a claim that the two sampled pixels are
        # the final contact points. Opposed patch normals + tangential overlap
        # permit staggered samples on thin walls; _contacts verifies the actual
        # two pad support maps and their shared projection afterwards.
        eligible = (
            (opposition > 2 * cosine * cosine - 1)
            & (separation < model.open_gap - 2 * padding)
            & (separation > max(0.001, model.closed_gap + 0.0005))
            & (tangent < float(model.pad_half.min()))
            & (quality[None] > 0.08)
        )
        merit = torch.where(eligible, opposition - tangent * 20, -torch.inf)
        values, targets = merit.topk(min(3, len(p)), dim=1)
        rows, columns = torch.where(torch.isfinite(values))
        q, first = p[targets[rows, columns]], a[rows]
        # Opposed surface normals define the closing axis. The sampled point
        # pair may be tangentially offset; its chord would tilt flat-pad grasps.
        axis = torch.nn.functional.normalize(n[targets[rows, columns]] - an[rows], dim=1)
        center = (q + first) / 2
        rolls = opt.roll_samples if roll_samples is None else roll_samples
        rotation = _rotations(axis, rolls, torch)
        R = rotation.reshape(-1, 3, 3)
        c = center[:, None].expand(-1, rolls, -1).reshape(-1, 3)
        if len(R) > opt.max_candidates:
            ids = torch.tensor(rng.choice(len(R), opt.max_candidates, replace=False), device="cuda:0")
            R, c = R[ids], c[ids]
        return R, c

    def _lift_poses(self, poses, target, scene, plane):
        """Adjust all proposals against their local point/sphere geometry."""
        from .pose_clearance import lift_poses

        direction = np.array([0.0, 0.0, 1.0], dtype=np.float32) if plane is None else plane[:3]
        # Both clouds remain authoritative even when the supplied scene omits
        # target points. Deduplication changes no occupied point-ball geometry.
        points = target if scene is None else _unique_rows(np.vstack([target, scene]), axis=0)
        initial = np.asarray(poses, dtype=np.float32).copy()
        start = time.perf_counter()
        moved, distances, passed = lift_poses(
            initial,
            self.geometry.spheres,
            points,
            direction,
            self.point_radius,
            self.options.clearance_m,
            self.options.max_local_lift_m,
            pose_chunk=self.options.local_lift_pose_chunk,
            point_chunk=self.options.local_lift_point_chunk,
            max_iterations=self.options.local_lift_max_iterations,
            epsilon=self.options.local_lift_epsilon_m,
        )
        return moved, dict(
            initial_poses=initial,
            local_lift_m=distances,
            local_lift_passed=passed,
            local_lift_direction=direction.copy(),
            local_lift_collision_free=int(passed.sum()),
            local_lift_s=time.perf_counter() - start,
        )

    def _depth_poses(self, poses, target, scene, seed=0, *, sample=True):
        """Config U-outline cap, sphere-bound acceleration, one native VAMP gate."""
        from .collision import bounded_depths

        start = time.perf_counter()
        points = target if scene is None else _unique_rows(np.vstack([target, scene]), axis=0)
        initial = np.asarray(poses, dtype=np.float32)
        parents = np.arange(len(initial))
        rng = np.random.default_rng(seed)
        count = (
            min(3, self.options.max_candidates) if sample and self.options.depth_relaxation_m > 0 else 1
        )
        if sample and len(initial) > self.options.max_candidates // count:
            parents = np.sort(
                rng.choice(len(initial), self.options.max_candidates // count, replace=False)
            )
            initial = initial[parents]
        # Solve the complete sphere boundary analytically inside the outline
        # limit, sharing the local point transforms with the outline calculation.
        # This avoids iterative collision search or approach resampling.
        geometry_shift, sphere_limit = bounded_depths(
            self.library,
            initial,
            self.geometry.depth_segments,
            self.geometry.spheres,
            points,
            self.point_radius,
        )
        shift = np.minimum(geometry_shift, sphere_limit)
        passed = np.isfinite(shift)
        shift = np.where(passed, shift, 0).astype(np.float32)
        # An obstacle on the infinite upstream ray does not invalidate an
        # observed local contact pose reached by a finite planned approach.
        # Keep that original pose only when its full open-gripper endpoint is
        # collision-free in the unchanged target + scene. Contact/closure and
        # the caller's finite approach/transit/lift checks remain authoritative.
        finite_contact_preserved = np.zeros(len(initial), dtype=bool)
        upstream = np.flatnonzero(passed & (shift < -_DEPTH_EPSILON_M))
        if len(upstream):
            with SphereEnvironment(
                self.library, points, self.geometry.spheres[:, 3], self.point_radius
            ) as environment:
                finite_contact_preserved[upstream] = environment.check_poses(
                    initial[upstream], self.geometry.spheres
                )
            shift[finite_contact_preserved] = 0.0
        moved = initial.copy()
        moved[:, :3, 3] += shift[:, None] * moved[:, :3, 2]
        finite_contact_local_lift_m = np.zeros(len(initial), dtype=np.float32)
        unresolved = upstream[~finite_contact_preserved[upstream]]
        if len(unresolved):
            # Resolve only collision intervals containing the local contact,
            # using the existing bounded (30 mm by default) upward adjustment.
            # A disconnected obstacle farther upstream is not a local interval.
            local, local_info = self._lift_poses(initial[unresolved], points, None, None)
            good = local_info["local_lift_passed"]
            retained = unresolved[good]
            moved[retained] = local[good]
            shift[retained] = np.einsum(
                "ij,ij->i", local[good, :3, 3] - initial[retained, :3, 3], initial[retained, :3, 2]
            )
            finite_contact_preserved[retained] = True
            finite_contact_local_lift_m[retained] = local_info["local_lift_m"][good]
        offsets = np.zeros((len(initial), count), np.float32)
        if count > 1:
            offsets[:, -1] = self.options.depth_relaxation_m
        if count > 2:
            offsets[:, 1] = rng.uniform(0, self.options.depth_relaxation_m, len(initial))
        output = np.repeat(moved, count, axis=0)
        output[:, :3, 3] -= offsets.ravel()[:, None] * output[:, :3, 2]
        passed = np.repeat(passed, count)
        indices = np.flatnonzero(passed)
        # Every distinct sampled depth is queried once here. Later stages reuse
        # this result and continuous first-entry bounds; no open-approach replay.
        if len(indices):
            with SphereEnvironment(
                self.library, points, self.geometry.spheres[:, 3], self.point_radius
            ) as environment:
                passed[indices] &= environment.check_poses(output[indices], self.geometry.spheres)
        return output, dict(
            depth_initial_poses=np.repeat(initial, count, axis=0).copy(),
            depth_parent_indices=np.repeat(parents, count),
            depth_shift_m=np.repeat(shift, count) - offsets.ravel(),
            depth_translation_world_m=output[:, :3, 3] - np.repeat(initial[:, :3, 3], count, axis=0),
            finite_contact_preserved=np.repeat(finite_contact_preserved, count),
            finite_contact_preserved_count=int(finite_contact_preserved.sum()),
            finite_contact_local_lift_m=np.repeat(finite_contact_local_lift_m, count),
            depth_policy="infinite_ray_boundary_or_collision_free_original_contact; finite_path_required",
            depth_geometry_config=self.geometry.depth_geometry_config.copy(),
            depth_geometry_shift_m=np.repeat(geometry_shift, count),
            depth_sphere_shift_m=np.repeat(sphere_limit, count),
            depth_geometry_limited=np.repeat(geometry_shift < sphere_limit, count),
            depth_relaxation_sample_m=offsets.ravel(),
            depth_passed=passed,
            depth_s=time.perf_counter() - start,
            depth_boundary_tolerance_m=_DEPTH_EPSILON_M,
        )

    def rank(
        self,
        poses,
        *,
        image,
        mask,
        support_plane=None,
        collision_pointcloud=None,
        scene_pointcloud=None,
        center_of_mass=None,
        view_mode="top_down",
        num_grasps=200,
        seed=0,
        max_candidates=None,
        max_anchors=None,
        roll_samples=None,
    ):
        """Resolve external root poses' approach depth, filter and rank geometry.

        Input arrays stay unchanged; outputs translate along their local +Z axes.
        No infinite-plane collision is imposed.
        """
        self._refresh_config(max_candidates, max_anchors, roll_samples)
        if view_mode not in ("top_down", "single_view"):
            raise ValueError("rank view_mode must be top_down or single_view")
        torch = self.torch
        host = poses.detach().cpu().numpy() if isinstance(poses, torch.Tensor) else np.asarray(poses)
        if host.ndim != 3 or host.shape[1:] != (4, 4) or not np.isfinite(host).all():
            raise ValueError("poses must be finite (B,4,4) rigid root transforms")
        for T in host:
            _camera(T)
        if isinstance(num_grasps, bool) or not isinstance(num_grasps, Integral) or num_grasps < 0:
            raise ValueError("num_grasps must be a nonnegative integer")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        view = _contact_view(image, mask)
        image, points = view.image, view.points
        plane = None if support_plane is None else np.asarray(support_plane, dtype=np.float32)
        if plane is not None and (
            plane.shape != (4,)
            or not np.isfinite(plane).all()
            or not np.isclose(np.linalg.norm(plane[:3]), 1, atol=1e-5)
        ):
            raise ValueError("support_plane must be unit [nx,ny,nz,d]")
        if view_mode == "top_down" and plane is None:
            raise ValueError("top_down requires support_plane")
        target = (
            points
            if collision_pointcloud is None
            else _points(collision_pointcloud, "collision_pointcloud")
        )
        if len(points) and not len(target):
            raise ValueError("collision_pointcloud cannot be empty for a nonempty target")
        scene = None if scene_pointcloud is None else _points(scene_pointcloud, "scene_pointcloud")
        if center_of_mass is not None:
            center_of_mass = np.asarray(center_of_mass, dtype=np.float32)
            if center_of_mass.shape != (3,) or not np.isfinite(center_of_mass).all():
                raise ValueError("center_of_mass must be finite (3,)")
        from .proposals import evaluate

        return evaluate(
            self,
            points,
            image,
            mask,
            target,
            scene,
            plane,
            center_of_mass,
            num_grasps,
            seed,
            np.asarray(host, dtype=np.float32),
            view_mode=view_mode,
        )

    def _contacts(self, p, n, rotations, centers, *, recenter=True):
        torch, opt, model = self.torch, self.options, self.geometry
        results = []
        cosine = math.cos(math.atan(opt.friction_coefficient) - math.radians(opt.normal_margin_deg))
        half = torch.tensor(model.pad_half - opt.edge_margin_m, device="cuda:0")
        for first in range(0, len(rotations), 96):
            R, c = rotations[first : first + 96], centers[first : first + 96]
            local = torch.einsum("bnj,bjk->bnk", p[None] - c[:, None], R)
            normal = torch.einsum("nj,bjk->bnk", n, R)
            # A local grasp can pinch a rim/handle without enclosing the whole
            # object. Remote surfaces along the same closing ray are not pad
            # contacts; all original points remain in the VAMP environment.
            region = (local[..., 1:].abs() < half).all(dim=-1) & (
                local[..., 0].abs() < model.open_gap / 2 + opt.contact_tolerance_m
            )
            # Per-pad first contact: only surfaces near each outermost extent
            # can touch a rigid planar finger. Interior points do not add area.
            right = torch.where(region, local[..., 0], -torch.inf).amax(dim=1)
            left = torch.where(region, local[..., 0], torch.inf).amin(dim=1)
            observed_width = right - left
            midpoint_shift = (right + left) / 2
            plus = (
                region
                & (local[..., 0] >= right[:, None] - opt.contact_tolerance_m)
                & (normal[..., 0] > cosine)
            )
            minus = (
                region
                & (local[..., 0] <= left[:, None] + opt.contact_tolerance_m)
                & (normal[..., 0] < -cosine)
            )
            # Occupied 2D pad cells avoid rewarding high input sampling density.
            iyz = torch.floor((local[..., 1:] + half) / opt.surface_spacing_m).long()
            ny = max(1, int(math.ceil(float(2 * half[0]) / opt.surface_spacing_m)))
            nz = max(1, int(math.ceil(float(2 * half[1]) / opt.surface_spacing_m)))
            cell = (iyz[..., 0] * nz + iyz[..., 1]).clamp(0, ny * nz - 1)
            supports = []
            for mask in (minus, plus):
                grid = torch.zeros((len(R), ny * nz), device="cuda:0", dtype=torch.int32)
                grid.scatter_add_(1, cell, mask.int())
                supports.append(grid > 0)
            area_l, area_r = [s.sum(dim=1) * opt.surface_spacing_m**2 for s in supports]
            overlap = (supports[0] & supports[1]).sum(dim=1) * opt.surface_spacing_m**2
            # Require a contiguous 2x2 patch rather than scattered point cells.
            coherent = [
                torch.nn.functional.avg_pool2d(s.float().reshape(-1, 1, ny, nz), 2, stride=1)
                .flatten(1)
                .amax(dim=1)
                >= 1
                for s in supports
            ]
            robust_l, robust_r = area_l.clone(), area_r.clone()
            for axis in (1, 2):
                for sign in (-1, 1):
                    shifted = local[..., 1:].clone()
                    shifted[..., axis - 1] += sign * opt.robustness_translation_m
                    retained = (shifted.abs() < half).all(dim=-1)
                    shifted_cells = torch.floor((shifted + half) / opt.surface_spacing_m).long()
                    shifted_id = (shifted_cells[..., 0] * nz + shifted_cells[..., 1]).clamp(
                        0, ny * nz - 1
                    )
                    areas = []
                    for mask in (minus, plus):
                        grid = torch.zeros((len(R), ny * nz), device="cuda:0", dtype=torch.int32)
                        grid.scatter_add_(1, shifted_id, (mask & retained).int())
                        areas.append((grid > 0).sum(dim=1) * opt.surface_spacing_m**2)
                    robust_l = torch.minimum(robust_l, areas[0])
                    robust_r = torch.minimum(robust_r, areas[1])
            norm_l = (normal * minus[..., None]).sum(dim=1) / minus.sum(dim=1).clamp_min(1)[:, None]
            norm_r = (normal * plus[..., None]).sum(dim=1) / plus.sum(dim=1).clamp_min(1)[:, None]
            # Compression force's outward component; retained friction is finite.
            outward = (-(norm_l[:, 2] + norm_r[:, 2])).clamp_min(0)
            anti = torch.minimum(-norm_l[:, 0], norm_r[:, 0])
            fit = (
                (
                    (local[..., 0] - midpoint_shift[:, None]).abs()
                    <= model.open_gap / 2 - self.point_radius - opt.clearance_m
                )
                | ~region
            ).all(dim=1)
            double = (
                (robust_l >= opt.min_contact_area_m2)
                & (robust_r >= opt.min_contact_area_m2)
                & coherent[0]
                & coherent[1]
                & ((right + left).abs() <= 2 * opt.contact_tolerance_m)
                & (overlap >= opt.min_contact_area_m2 * 0.5)
                & (observed_width > max(0.001, model.closed_gap + 0.0005))
                & (anti > cosine)
                & (outward < opt.friction_coefficient * 0.7)
            )
            valid = fit & double
            if not recenter:
                # A symmetric closing command must reach both first-contact
                # planes together. Do not invalidate the depth certificate by
                # translating laterally after its geometry has been solved.
                valid &= midpoint_shift.abs() < _DEPTH_EPSILON_M
            area = torch.minimum(robust_l, robust_r)
            patch = (area / (4 * float(np.prod(model.pad_half)))).clamp(0, 1)
            direction = anti.clamp(0, 1)
            score = 0.65 * patch + 0.35 * ((direction - cosine) / (1 - cosine)).clamp(0, 1)
            # Symmetric fingers must reach the observed first-contact planes at
            # the same opening. Balance their extrema, not arbitrary anchors.
            pair = bilateral(
                local,
                normal,
                (minus, plus),
                supports,
                torch.ones_like(n[:, 0], dtype=torch.bool),
                model.pad_half - opt.edge_margin_m,
                opt.surface_spacing_m,
                opt.friction_coefficient,
                opt.normal_margin_deg,
                opt.contact_policy,
            )
            valid &= ~pair["cone_conflict"] & ~pair["tip_only"]
            score = 0.50 * score + 0.25 * pair["cone_fit"] + 0.25 * pair["seat_fit"]
            score = (
                score
                - shallow_slip_penalty(
                    pair, torch.ones_like(score), half[1], opt.friction_coefficient, opt.contact_policy
                )
            ).clamp_min(0.0)
            balanced = c + midpoint_shift[:, None] * R[:, :, 0] if recenter else c
            results.append(
                (
                    R[valid],
                    balanced[valid],
                    score[valid],
                    area_l[valid],
                    area_r[valid],
                    observed_width[valid],
                    overlap[valid],
                )
            )
        parts = [torch.cat([row[i] for row in results]) for i in range(7)]
        return (
            *parts[:3],
            dict(
                left_area_m2=parts[3],
                right_area_m2=parts[4],
                predicted_width_m=parts[5],
                overlap_area_m2=parts[6],
            ),
        )
