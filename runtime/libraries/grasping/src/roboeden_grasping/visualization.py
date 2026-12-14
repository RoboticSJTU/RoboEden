"""All-candidate 3D display with score-colored gripper wireframes."""
import numpy as np


def _host(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def grasp_figure(poses, scores, geometry, *, image=None, mask=None):
    import plotly.graph_objects as go
    from .generator import _backproject, _camera
    poses = _host(poses)
    scores = _host(scores)
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or scores.shape != (len(poses),)
            or not np.isfinite(poses).all() or not np.isfinite(scores).all()):
        raise ValueError('Expected finite poses (N,4,4) and scores (N,)')
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3], np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-5)):
        raise ValueError('poses must contain rigid transforms')
    if mask is not None and image is None:
        raise ValueError('mask requires image')
    figure = go.Figure()
    if image is not None:
        camera = _camera(image.T_world_camera)
        selected = np.ones(np.shape(image.depth), dtype=bool) if mask is None else mask
        world, _ = _backproject(image, selected)
        cloud = (world-camera[:3, 3]) @ camera[:3, :3]
        cloud = cloud[::max(1, int(np.ceil(len(cloud)/20000)))]
        figure.add_trace(go.Scatter3d(x=cloud[:, 0], y=cloud[:, 1], z=cloud[:, 2], mode='markers',
            name='RGB-D geometry', marker=dict(size=2, color='#99aabb', opacity=.35)))
    center = geometry.pad_center
    half = geometry.pad_half
    gap = geometry.open_gap/2
    local = np.array([[-gap, center[1], center[2]+half[1]],
                      [-gap, center[1], center[2]-half[1]],
                      [gap, center[1], center[2]-half[1]],
                      [gap, center[1], center[2]+half[1]]])
    corners = np.einsum('bij,sj->bsi', poses[:, :3, :3], local)+poses[:, None, :3, 3]
    lines = np.concatenate([corners, np.full((len(poses), 1, 3), np.nan)], axis=1).reshape(-1, 3)
    cmin = float(scores.min()) if len(scores) else 0.
    cmax = float(scores.max()) if len(scores) else 1.
    if cmin == cmax:
        cmin, cmax = min(0., cmin), max(1., cmax)
    figure.add_trace(go.Scatter3d(x=lines[:, 0], y=lines[:, 1], z=lines[:, 2], mode='lines', name='All grasp poses',
        line=dict(color=np.repeat(scores, 5), colorscale='Viridis', cmin=cmin, cmax=cmax, width=4), hoverinfo='skip'))
    centers = poses[:, :3, 3]+poses[:, :3, :3] @ center
    figure.add_trace(go.Scatter3d(x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode='markers', name='Grasp score',
        marker=dict(size=4, color=scores, colorscale='Viridis', cmin=cmin, cmax=cmax, showscale=True, colorbar=dict(title='Score')),
        customdata=np.column_stack([np.arange(len(scores)), scores]),
        hovertemplate='Grasp %{customdata[0]:.0f}<br>Score %{customdata[1]:.6f}<extra></extra>'))
    figure.update_layout(template='plotly_dark', title=f'All {len(poses)} grasp poses · camera frame',
        scene=dict(aspectmode='data', xaxis_title='Camera X (m)', yaxis_title='Camera Y (m)', zaxis_title='Camera Z (m)'),
        meta=dict(grasp_count=len(poses), frame='camera', all_grasps_displayed=True))
    return figure
