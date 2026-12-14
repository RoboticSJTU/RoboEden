"""Stable voxel identifiers, representatives, counts and inverse reconstruction."""
import itertools
import numpy as np
import pytest

from roboeden_pointcloud._rows import unique_rows


def check(a):
    for index, inverse, counts in itertools.product([False, True], repeat=3):
        opts = dict(axis=0, return_index=index, return_inverse=inverse, return_counts=counts)
        actual = unique_rows(a, **opts)
        ref = np.unique(a, **opts)
        if not isinstance(ref, tuple):
            actual, ref = (actual,), (ref,)
        for x,y in zip(actual, ref, strict=True):
            np.testing.assert_array_equal(x, y, strict=True)
            assert x.tobytes() == y.tobytes()


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.uint16])
@pytest.mark.parametrize("width", [1, 3, 4, 5])
def test_row_order(dtype, width):
    data = np.random.default_rng(721).integers(0, 9, size=(3100, width)).astype(dtype)
    data[8::9] = data[0]
    data.flags.writeable = False
    check(data[::-2, ::-1])


def test_edges():
    for n in [0, 1, 1023, 1024, 4096]:
        check(np.ones((n,3)))
    a = np.zeros((2048, 3))
    a[1::2, 2] = -0.
    check(a)
    a[2:4, 1] = [np.nan, np.inf]
    check(a)
    check(np.array([[np.iinfo(np.int64).max, np.iinfo(np.int64).min], [0, -1]] * 600))
