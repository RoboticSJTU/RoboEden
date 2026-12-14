"""World-frame display of captured attachments and unfiltered colored voxels."""
import numpy as np


def attachment_figure(voxels, spheres, T_world_object):
    from roboeden_pointcloud import visualize_voxels
    import plotly.graph_objects as go

    figure = visualize_voxels(voxels)
    figure.data[0].update(opacity=.45, showlegend=True)
    centers = spheres[:, :3] @ T_world_object[:3, :3].T + T_world_object[:3, 3]
    theta, phi = np.meshgrid(np.linspace(0, np.pi, 9), np.arange(16) * (2 * np.pi / 16), indexing='ij')
    unit = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1).reshape(-1, 3)
    vertices = (centers[:, None] + spheres[:, None, 3:4] * unit).reshape(-1, 3)
    faces = []
    for row in range(8):
        for column in range(16):
            a, b = row * 16 + column, row * 16 + (column + 1) % 16
            faces.extend(((a, b, b + 16), (a, b + 16, a + 16)))
    faces = (np.asarray(faces)[None] + len(unit) * np.arange(len(spheres))[:, None, None]).reshape(-1, 3)
    figure.add_trace(go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], color='#f28a27', opacity=.65,
        flatshading=False, name=f'attachment ({len(spheres)} spheres)', showlegend=True, hoverinfo='skip'))

    full = figure.layout.scene.to_plotly_json()
    low = (centers - spheres[:, 3, None]).min(0)
    high = (centers + spheres[:, 3, None]).max(0)
    padding = max(float((high - low).max()) * .2, 2 * voxels.voxel_size)
    low, high = low - padding, high + padding
    span = high - low
    close = dict(aspectmode='manual', aspectratio=dict(zip(('x', 'y', 'z'), (span / span.max()).tolist())))
    for i, axis in enumerate(('xaxis', 'yaxis', 'zaxis')):
        close[axis] = dict(full[axis], range=[float(low[i]), float(high[i])])
    figure.update_layout(scene=close, title='Saved attachment in original colored voxels (world frame)',
        legend=dict(orientation='h'), updatemenus=[dict(type='buttons', direction='right', x=0, y=1.12,
            buttons=[dict(label='Attachment close-up', method='relayout', args=[{'scene': dict(full, **close)}]),
                     dict(label='Full scene', method='relayout', args=[{'scene': full}])])])
    return figure
