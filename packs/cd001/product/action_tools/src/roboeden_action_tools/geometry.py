"""Planning contexts built from an observation point cloud."""

from functools import cached_property
import numpy as np
from scipy.spatial import cKDTree


def without(points, removed):
    """Remove cloud rows coincident with the supplied points (1 µm tolerance)."""
    if not len(points) or not len(removed):
        return points.copy()
    distances, _ = cKDTree(removed).query(points, distance_upper_bound=np.nextafter(1e-6, np.inf))
    return points[distances > 1e-6]


class PlanningGeometry:
    def __init__(
        self,
        robot,
        snapshot,
        points,
        target_points,
        *,
        point_radius,
        attachment=None,
        query_radius_range=None,
        updatable_pointcloud=False,
    ):
        self.robot, self.observation = robot, snapshot
        self.raw_pointcloud = self.pointcloud = np.array(points, dtype=np.float32, copy=True)
        self.pointcloud.setflags(write=False)
        self.target_points = np.asarray(target_points, np.float32)
        self.point_radius = point_radius
        mp = robot.motion_planning
        low, high = mp.native.min_max_radii()
        # Include the attachment radii in the collision query range.
        if query_radius_range is not None:
            low, high = query_radius_range
        if attachment is not None:
            low = min(low, float(attachment["spheres"][:, 3].min()))
            high = max(high, float(attachment["spheres"][:, 3].max()))
        self.query_radius_range = (low, high)
        self.updatable_pointcloud = updatable_pointcloud
        self._attachment = None if attachment is None else {k: np.array(v, copy=True) for k, v in attachment.items()}
        self.metrics = dict(
            operation="planning_geometry", points=len(points), observation_id=snapshot.observation_id
        )

    @cached_property
    def context(self):
        # A cloud may be used solely as perception input to derive(). Do not
        # build an obstacle index that will never be queried.
        return self.robot.motion_planning.prepare_context(
            pointcloud=self.pointcloud, point_radius=self.point_radius, query_radius_range=self.query_radius_range,
            attachment=self._attachment, updatable_pointcloud=self.updatable_pointcloud)

    def derive(self, attachment, *, include_attachment=True):
        points = self.robot.motion_planning.filter_self_from_pointcloud(
            self.pointcloud, self.observation.joints, attachment=attachment, point_radius=self.point_radius
        )
        return PlanningGeometry(
            self.robot,
            self.observation,
            points,
            [],
            point_radius=self.point_radius,
            attachment=attachment if include_attachment else None,
            query_radius_range=self.query_radius_range,
            updatable_pointcloud=self.updatable_pointcloud,
        )
