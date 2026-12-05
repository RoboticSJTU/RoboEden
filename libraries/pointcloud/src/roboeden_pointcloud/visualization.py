"""Interactive WebGL figures; rendering and HTML export are caller controlled."""
import math

import numpy as np

from .core import VoxelGrid, _torch


def _layout(figure, title, frame, points):
    scene = dict(aspectmode="data", camera=dict(eye=dict(x=1.8, y=1.8, z=1.5)))
    # Give planar/one-point clouds a metric padding rather than Plotly's
    # default unit-sized degenerate range, which hides thin observed surfaces.
    if len(points):
        low, high = points.min(axis=0), points.max(axis=0)
        padding = max(float((high-low).max()) * .08, 1e-6)
        for i, axis in enumerate(('xaxis', 'yaxis', 'zaxis')):
            scene[axis] = dict(range=[float(low[i]-padding), float(high[i]+padding)])
        spans = high-low+2*padding
        scene.update(aspectmode="manual", aspectratio=dict(zip(('x', 'y', 'z'), (spans/spans.max()).tolist())))
    scene.update(xaxis_title=f"{frame} X (m)", yaxis_title=f"{frame} Y (m)", zaxis_title=f"{frame} Z (m)")
    figure.update_layout(title=title, scene=scene)
    return figure


def visualize_voxels(voxels: VoxelGrid):
    """Return a plotly Figure containing the actual colored voxel cubes."""
    if not isinstance(voxels, VoxelGrid):
        raise TypeError("voxels must be a VoxelGrid from voxelize()")
    import plotly.graph_objects as go
    torch = _torch()
    with torch.no_grad():
        corners = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                                [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
                               dtype=torch.float64, device="cuda:0")
        vertices = (voxels.origin + (voxels.indices[:, None] + corners) * voxels.voxel_size).reshape(-1, 3)
        faces = torch.tensor([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                              [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                              [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
                             dtype=torch.int64, device="cuda:0")
        faces = (faces[None] + 8 * torch.arange(len(voxels), device="cuda:0")[:, None, None]).reshape(-1, 3)
        vertices, faces = vertices.cpu().numpy(), faces.cpu().numpy()
        colors = [f"rgb({r},{g},{b})" for r, g, b in voxels.colors.cpu().tolist()]
    mesh = go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                     i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                     facecolor=np.repeat(colors, 12).tolist(), flatshading=True,
                     hoverinfo="skip", name="occupied voxels")
    return _layout(go.Figure(mesh), "Colored voxels", "World", vertices)


def visualize_pointcloud(points, *, point_size=2.0):
    """Return a monochrome plotly Scatter3d Figure; point_size is in pixels."""
    import plotly.graph_objects as go
    if hasattr(points, "detach"):
        points = points.detach().cpu().numpy()
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points must be a finite N x 3 uncolored array")
    if isinstance(point_size, bool) or not isinstance(point_size, (int, float)) or not math.isfinite(point_size) or point_size <= 0:
        raise ValueError("point_size must be positive and finite, in display pixels")
    trace = go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
                         marker=dict(size=point_size, color="#2389da"), name="planning points")
    return _layout(go.Figure(trace), "Planning point cloud", "Frame", points)
