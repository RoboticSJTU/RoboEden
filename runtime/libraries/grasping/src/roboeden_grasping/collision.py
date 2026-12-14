"""GPU and native batch queries and analytical insertion depth."""

import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np

_DEPTH_EPSILON_M = 1e-5


def load_library(directory):
    directory = Path(directory)
    binary, receipt = directory / "posed_collision.so", directory / "build.json"
    if not binary.exists() or not receipt.exists():
        raise RuntimeError(
            "Missing grasping native build; run python -m roboeden_grasping.build --robot-configs ..."
        )
    data = json.loads(receipt.read_text())
    from roboeden_robot.native_runtime import check_native_runtime

    check_native_runtime(data.get("runtime_requirements"))
    source = Path(__file__).parent / "native/posed_collision.cpp"
    if (
        data.get("schema_version") != 1
        or data.get("source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest()
        or data.get("binary_sha256") != hashlib.sha256(binary.read_bytes()).hexdigest()
    ):
        raise ValueError("Grasping native build hash mismatch; rebuild")
    lib = ctypes.CDLL(str(binary))
    f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.make_environment.argtypes = [f, ctypes.c_uint, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.make_environment.restype = ctypes.c_void_p
    lib.destroy_environment.argtypes = [ctypes.c_void_p]
    lib.destroy_environment.restype = None
    lib.check.argtypes = [ctypes.c_void_p, f, ctypes.c_uint, ctypes.c_uint, u]
    lib.check.restype = ctypes.c_int
    lib.check_poses.argtypes = [ctypes.c_void_p, f, ctypes.c_uint, f, ctypes.c_uint, u]
    lib.check_poses.restype = ctypes.c_int
    lib.insertion_depth.argtypes = [
        f,
        ctypes.c_uint,
        f,
        ctypes.c_uint,
        f,
        ctypes.c_uint,
        ctypes.c_float,
        f,
    ]
    lib.insertion_depth.restype = ctypes.c_int
    lib.segment_depth.argtypes = [f, ctypes.c_uint, f, f, ctypes.c_uint, ctypes.c_float, f]
    lib.segment_depth.restype = ctypes.c_int
    lib.bounded_insertion_depth.argtypes = [
        f,
        ctypes.c_uint,
        f,
        f,
        ctypes.c_uint,
        f,
        ctypes.c_uint,
        ctypes.c_float,
        f,
        f,
    ]
    lib.bounded_insertion_depth.restype = ctypes.c_int
    return lib


def segment_depths(library, poses, segments, points, point_radius, epsilon=_DEPTH_EPSILON_M):
    """First +Z intersection of configured U lines with padded observed points.

    Return root translation limits relative to input poses. Missing intersections
    remain +inf; callers combine this cap with the complete sphere-model bound.
    This outline deliberately has no inferred finger thickness.
    """
    poses = np.ascontiguousarray(poses, dtype=np.float32)
    segments = np.ascontiguousarray(segments, dtype=np.float32)
    points = np.ascontiguousarray(points, dtype=np.float32)
    limits = np.full(len(poses), np.inf, np.float32)
    if len(poses) and len(points):
        if library.segment_depth(poses, len(poses), segments, points, len(points), point_radius, limits):
            raise RuntimeError("Configured three-segment depth geometry failed")
    return limits - epsilon


def bounded_depths(library, poses, segments, spheres, points, point_radius, epsilon=_DEPTH_EPSILON_M):
    """Compute configured-outline then sphere limits with shared local transforms.

    Returns two (B,) translation limits, before relaxation sampling or any VAMP
    query. This analytic broad/narrow calculation is not a collision query.
    """
    poses, segments, spheres, points = (
        np.ascontiguousarray(a, dtype=np.float32) for a in (poses, segments, spheres, points)
    )
    from .geometry_cuda import depth

    limits = depth(poses, segments, spheres, points, point_radius)
    if limits is not None:
        return limits[0] - epsilon, limits[1] - epsilon
    geometry = np.full(len(poses), np.inf, np.float32)
    sphere = geometry.copy()
    if len(poses) and len(points):
        if library.bounded_insertion_depth(
            poses,
            len(poses),
            segments,
            spheres,
            len(spheres),
            points,
            len(points),
            point_radius,
            geometry,
            sphere,
        ):
            raise RuntimeError("Bounded insertion-depth geometry failed")
    return geometry - epsilon, sphere - epsilon


def deepest_poses(library, poses, spheres, points, point_radius, epsilon=_DEPTH_EPSILON_M):
    """First reachable +Z collision boundary, backed off by epsilon metres.

    Uses the exact point-ball/sphere radii of SphereEnvironment. Infinity means
    the approach tube misses all obstacles, so no finite deepest pose exists.
    The entire ray before the boundary is clear, including disconnected clouds.
    """
    result = np.ascontiguousarray(poses, dtype=np.float32).copy()
    spheres = np.ascontiguousarray(spheres, dtype=np.float32)
    points = np.ascontiguousarray(points, dtype=np.float32)
    depths = np.full(len(result), np.inf, np.float32)
    if len(result) and len(points):
        if library.insertion_depth(
            result, len(result), spheres, len(spheres), points, len(points), point_radius, depths
        ):
            raise RuntimeError("Native insertion-depth geometry failed")
    valid = np.isfinite(depths)
    shift = np.where(valid, depths - epsilon, 0).astype(np.float32)
    result[:, :3, 3] += shift[:, None] * result[:, :3, 2]
    return result, shift, valid


class SphereEnvironment:
    def __init__(self, library, points, radii, point_radius):
        self.library, self.handle = library, None
        points = np.ascontiguousarray(points, dtype=np.float32)
        radii = np.asarray(radii)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or radii.size == 0
            or not np.isfinite(radii).all()
            or np.any(radii <= 0)
            or not np.isfinite(point_radius)
            or point_radius < 0
        ):
            raise ValueError("Invalid pointcloud, sphere radii or point radius")
        import torch
        from importlib.util import find_spec

        self.gpu = torch.cuda.is_available() and find_spec("warp") is not None
        if self.gpu:
            from ._sphere_cloud import Cloud

            self.handle = Cloud(points, point_radius)
        else:
            self.handle = library.make_environment(
                points, len(points), float(radii.min()), float(radii.max()), point_radius
            )
            if not self.handle:
                raise RuntimeError("VAMP CAPT construction failed")

    def check(self, sets):
        sets = np.ascontiguousarray(sets, dtype=np.float32)
        if (
            sets.ndim != 3
            or sets.shape[2] != 4
            or not sets.shape[1]
            or not np.isfinite(sets).all()
            or np.any(sets[..., 3] <= 0)
        ):
            raise ValueError("Expected finite (B,S,4) spheres with positive radii")
        if not self.handle:
            raise RuntimeError("Collision environment is closed")
        if self.gpu:
            from ._sphere_cloud import tensor

            return self.handle.free(tensor(sets)).cpu().numpy()
        result = np.zeros(len(sets), dtype=np.uint8)
        if len(sets) and self.library.check(self.handle, sets, len(sets), sets.shape[1], result):
            raise RuntimeError("VAMP batch collision query failed")
        return result.astype(bool)

    def _check_steps(self, balls):
        """Validate GPU sphere samples and transfer one decision per pose."""
        import torch

        if not self.handle:
            raise RuntimeError("Collision environment is closed")
        if (
            balls.ndim != 4
            or balls.shape[-1] != 4
            or not balls.shape[2]
            or balls.dtype != torch.float32
            or not balls.is_cuda
            or not (torch.isfinite(balls).all() & (balls[..., 3] > 0).all())
        ):
            raise ValueError("Expected finite GPU (B,T,S,4) spheres with positive radii")
        if not self.gpu:
            allowed = self.check(balls.flatten(0, 1).cpu().numpy())
            return allowed.reshape(balls.shape[:2]).all(axis=1)
        allowed = self.handle.free(balls.flatten(0, 1))
        return allowed.view(balls.shape[:2]).all(dim=1).cpu().numpy()

    def check_poses(self, poses, spheres):
        """Transform and test fixed spheres on the GPU."""
        poses, spheres = (np.ascontiguousarray(a, dtype=np.float32) for a in (poses, spheres))
        if (
            poses.ndim != 3
            or poses.shape[1:] != (4, 4)
            or not np.isfinite(poses).all()
            or spheres.ndim != 2
            or spheres.shape[1] != 4
            or not len(spheres)
            or not np.isfinite(spheres).all()
            or np.any(spheres[:, 3] <= 0)
        ):
            raise ValueError("Expected finite (B,4,4) poses and (S,4) positive-radius spheres")
        if not self.handle:
            raise RuntimeError("Collision environment is closed")
        if self.gpu:
            from ._sphere_cloud import posed, tensor

            return self.handle.free(posed(tensor(poses), tensor(spheres))).cpu().numpy()
        result = np.zeros(len(poses), dtype=np.uint8)
        if len(poses) and self.library.check_poses(
            self.handle, poses, len(poses), spheres, len(spheres), result
        ):
            raise RuntimeError("VAMP posed-sphere batch query failed")
        return result.astype(bool)

    def close(self):
        if self.handle and not self.gpu:
            self.library.destroy_environment(self.handle)
        self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def approach_sets(poses, spheres, distance, spacing):
    if not np.isfinite([distance, spacing]).all() or distance < 0 or spacing <= 0:
        raise ValueError("Approach must be nonnegative and spacing positive")
    count = max(1, int(np.ceil(distance / spacing)) + 1)
    offsets = np.linspace(-distance, 0, count)
    centers = np.einsum("bij,sj->bsi", poses[:, :3, :3], spheres[:, :3]) + poses[:, None, :3, 3]
    centers = centers[:, None] + offsets[None, :, None, None] * poses[:, None, None, :3, 2]
    radii = np.broadcast_to(spheres[None, None, :, 3:4], (*centers.shape[:3], 1))
    return np.ascontiguousarray(np.concatenate([centers, radii], axis=-1), dtype=np.float32)


def check_approach(environment, poses, spheres, distance, spacing, support_plane=None):
    results = []
    for first in range(0, len(poses), 128):
        sets = approach_sets(poses[first : first + 128], spheres, distance, spacing)
        valid = environment.check(sets.reshape(-1, sets.shape[2], 4)).reshape(sets.shape[:2])
        if support_plane is not None:
            plane = np.asarray(support_plane)
            clearance = sets[..., :3] @ plane[:3] + plane[3] - sets[..., 3]
            valid &= (clearance >= 0).all(axis=-1)
        results.append(valid)
    count = max(1, int(np.ceil(distance / spacing)) + 1)
    return np.concatenate(results) if results else np.empty((0, count), dtype=bool)
