"""Observed height-column mass proxy and explicit shallow side hypotheses."""
import numpy as np
from scipy.ndimage import binary_closing
from scipy.spatial import cKDTree


def height_columns(points, plane, camera, spacing, *, require_overhead=True):
    """Uniform-density observed columns; hidden volume and cavities are unknown."""
    up=plane[:3].astype(float)
    if require_overhead and np.dot(camera[:3,2],-up)<np.cos(np.deg2rad(10)):
        raise ValueError('top_down requires camera optical +Z within 10 degrees of -support normal')
    u=camera[:3,0]-np.dot(camera[:3,0],up)*up
    if np.linalg.norm(u)<1e-12:
        u=camera[:3,1]-np.dot(camera[:3,1],up)*up
    u/=np.linalg.norm(u)
    v=np.cross(up,u);basis=np.column_stack([u,v,up]);origin=-plane[3]*up
    local=(points-origin)@basis
    local=local[local[:,2]>.002]
    if not len(local):
        return None
    cells=np.floor(local[:,:2]/spacing).astype(np.int64);low=cells.min(axis=0)-2
    cells-=low;shape=cells.max(axis=0)+3
    if np.any(shape>1024):
        raise ValueError('top_down height grid exceeds 1024 cells per axis')
    height=np.zeros(shape,dtype=np.float32)
    np.maximum.at(height,(cells[:,0],cells[:,1]),local[:,2])
    occupied=height>0
    # Bridge sub-pixel sampling gaps only; retain larger holes and disconnected parts.
    filled=binary_closing(occupied,structure=np.ones((3,3)))
    added=filled & ~occupied
    if added.any():
        old=np.argwhere(occupied);new=np.argwhere(added)
        nearest=cKDTree(old).query(new,workers=1)[1]
        height[tuple(new.T)]=height[tuple(old[nearest].T)]
    occupied|=filled
    xy=np.argwhere(occupied);h=height[tuple(xy.T)]
    columns=np.column_stack([(xy+low+.5)*spacing,h/2])
    center=(columns*h[:,None]).sum(axis=0)/h.sum()
    return dict(center_of_mass=origin+basis@center,height=height,occupied=occupied,
                low=low,basis=basis,origin=origin,spacing=spacing)
