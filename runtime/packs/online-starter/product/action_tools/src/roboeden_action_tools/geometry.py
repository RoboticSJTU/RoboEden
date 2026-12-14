"""Planning contexts built from an observation point cloud."""

import numpy as np
from scipy.spatial import cKDTree


def without(points, removed):
    """Remove cloud rows coincident with the supplied points (1 µm tolerance)."""
    if not len(points) or not len(removed):
        return points.copy()
    return points[cKDTree(removed).query(points)[0] > 1e-6].copy()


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
    ):
        self.robot, self.observation = robot, snapshot
        self.raw_pointcloud = self.pointcloud = np.asarray(points, np.float32)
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
        self.context = mp.prepare_context(
            pointcloud=self.pointcloud,
            point_radius=point_radius,
            query_radius_range=self.query_radius_range,
            attachment=attachment,
        )
        self.metrics = dict(
            operation="planning_geometry", points=len(points), observation_id=snapshot.observation_id
        )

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
        )
