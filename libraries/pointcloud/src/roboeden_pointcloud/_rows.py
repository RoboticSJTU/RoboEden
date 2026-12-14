"""Exact row deduplication for narrow point and voxel tables."""

import numpy as np


_MIN_ROWS = 1024


def _can_sort(a, return_index, return_inverse):
    """Restrict lexsort to tables with identical NumPy ordering and output shapes."""
    if type(a) is not np.ndarray or a.ndim != 2 or len(a) < _MIN_ROWS or not 1 <= a.shape[1] <= 4:
        return False
    if a.dtype.kind not in "iuf" or not a.dtype.isnative or a.dtype.itemsize > 8:
        return False
    if return_inverse and np.__version__ == "2.0.0":
        return False
    if a.dtype.kind == "f":
        if not np.isfinite(a).all():
            return False
        # Without first indices NumPy may choose either sign for tied zeros.
        if not return_index and ((a == 0) & np.signbit(a)).any():
            return False
    return True


def unique_rows(a, *, axis, return_index=False, return_inverse=False, return_counts=False):
    """Match np.unique(axis=0), including sorted representatives and first indices."""
    if axis != 0 or not _can_sort(a, return_index, return_inverse):
        return np.unique(
            a,
            axis=axis,
            return_index=return_index,
            return_inverse=return_inverse,
            return_counts=return_counts,
        )
    # lexsort is stable and treats the last key as primary. Avoid structured
    # record comparisons, retaining the first source row of every group.
    order = np.lexsort(a.T[::-1])
    rows = a[order]
    heads = np.empty(len(order), dtype=bool)
    heads[0] = True
    heads[1:] = np.any(rows[1:] != rows[:-1], axis=1)
    starts = np.flatnonzero(heads)
    result = [rows[starts]]
    if return_index:
        result.append(order[starts])
    if return_inverse:
        inverse = np.empty_like(order)
        inverse[order] = np.cumsum(heads, dtype=np.intp) - 1
        result.append(inverse)
    if return_counts:
        result.append(np.diff(np.append(starts, len(order))))
    return tuple(result) if len(result) > 1 else result[0]
