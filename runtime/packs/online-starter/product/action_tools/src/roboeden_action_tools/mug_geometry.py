"""Local observed circular-wall prior for an upright mug; not model registration."""
import numpy as np


def fit_mug_axis(points, up, opening_m, tolerance_m=0.003):
    points, up = np.asarray(points), np.asarray(up)
    tangent = np.cross(up, np.eye(3)[np.argmin(abs(up))])
    tangent /= np.linalg.norm(tangent)
    axes = np.column_stack((tangent, np.cross(up, tangent)))
    xy, height = points @ axes, points @ up
    bottom, top = np.quantile(height, [0.02, 0.98])
    usable = (height > bottom + 0.15*(top-bottom)) & (height < top)
    sample = xy[usable]
    best = None
    rng = np.random.default_rng(0)
    if len(sample) >= 3:
        for _ in range(768):
            triple = sample[rng.choice(len(sample),3,replace=False)]
            a = 2*(triple[1:]-triple[0])
            if abs(np.linalg.det(a)) < 1e-8:
                continue
            center = np.linalg.solve(a,np.sum(triple[1:]**2,axis=1)-np.sum(triple[0]**2))
            radius = np.linalg.norm(triple[0]-center)
            if not 0.2*opening_m <= radius <= opening_m:
                continue
            residual = abs(np.linalg.norm(sample-center,axis=1)-radius)
            count = int(np.count_nonzero(residual < tolerance_m))
            if best is None or count > best[0]:
                best = count, center, radius
    if best is None:
        return None
    count, center, radius = best
    return dict(center=axes@center, radius=float(radius), bottom=float(bottom), top=float(top), axes=axes, inliers=count)
