"""Optional mask cleanup independent of SAM weights and CUDA initialization."""
from dataclasses import dataclass, field
import numpy as np
from roboeden_pointcloud.filters import OutlierOptions, filter_outliers


@dataclass(frozen=True)
class MaskFilterOptions:
    enabled: bool = False
    spatial: OutlierOptions = field(default_factory=OutlierOptions)

    def __post_init__(self):
        if type(self.enabled) is not bool or not isinstance(self.spatial, OutlierOptions):
            raise ValueError('enabled must be bool and spatial must be OutlierOptions')

    @classmethod
    def from_mapping(cls, value):
        if value is None: return cls()
        if isinstance(value, cls): return value
        data = dict(value); enabled = data.pop('enabled', False)
        return cls(enabled, OutlierOptions(**data))


@dataclass(frozen=True)
class MaskFilterResult:
    mask: np.ndarray
    kept_pixel_indices: np.ndarray
    counts: dict
    reason: str


def filter_mask_geometry(mask, *, depth, K=None, pixel_center_offset=.5,
                         options=None, max_depth_deviation_m=None, anchor_pixels=None):
    """Aligned optical-Z depth in metres. Pixel indices are flat C-order indices.

    Invalid depth is always removed. With no depth allowance/spatial option,
    finite positive mask pixels are preserved. Does not change scene obstacles.
    """
    options = MaskFilterOptions.from_mapping(options)
    m = np.asarray(mask); z = np.asarray(depth)
    if m.ndim != 2 or m.dtype != bool or z.shape != m.shape or z.dtype.kind != 'f':
        raise ValueError('mask must be bool (H,W), depth aligned floating (H,W)')
    if isinstance(pixel_center_offset, bool) or not np.isfinite(pixel_center_offset) or not 0 <= pixel_center_offset <= 1:
        raise ValueError('pixel_center_offset must be in [0,1]')
    if max_depth_deviation_m is not None and (isinstance(max_depth_deviation_m, bool) or not np.isfinite(max_depth_deviation_m) or max_depth_deviation_m <= 0):
        raise ValueError('max_depth_deviation_m must be positive or None')
    if options.enabled:
        K = np.asarray(K, float)
        if K.shape != (3, 3) or not np.isfinite(K).all() or not np.allclose(K[2], [0, 0, 1]) or K[0,0] <= 0 or K[1,1] <= 0 or abs(np.linalg.det(K)) < 1e-12:
            raise ValueError('3D filtering requires valid calibrated K (3,3)')
    clean = m & np.isfinite(z) & (z > 0)
    valid = int(clean.sum()); reason = 'ok'
    if max_depth_deviation_m is not None and valid:
        clean &= z <= np.median(z[clean]) + max_depth_deviation_m
    if options.enabled and clean.any():
        pixels = np.flatnonzero(clean); y, x = np.unravel_index(pixels, m.shape)
        rays = np.column_stack((x + pixel_center_offset, y + pixel_center_offset, np.ones(len(x)))) @ np.linalg.inv(K).T
        points = rays * z.ravel()[pixels, None]
        anchors = None
        if anchor_pixels is not None:
            raw = np.asarray(anchor_pixels)
            if raw.ndim != 1 or raw.dtype.kind not in 'iu' or np.any(raw < 0) or np.any(raw >= m.size): raise ValueError('anchor_pixels must contain flat image indices')
            anchors = np.flatnonzero(np.isin(pixels, raw))
        result = filter_outliers(points, options=options.spatial, anchor_indices=anchors)
        clean[:] = False; clean.flat[pixels[result.keep_indices]] = True; reason = result.reason
    if not m.any(): reason = 'empty_mask'
    elif not valid: reason = 'no_valid_depth'
    elif not clean.any(): reason = 'filtered_empty'
    return MaskFilterResult(clean, np.flatnonzero(clean), {'input_pixels': int(m.sum()), 'valid_depth_pixels': valid, 'kept_pixels': int(clean.sum())}, reason)
