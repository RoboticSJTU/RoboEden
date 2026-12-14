"""CUDA regression: one projection retains the two reference occupancy sets exactly."""
from dataclasses import replace

import numpy as np
import pytest

from roboeden_pointcloud import RGBDImage, masked_pointclouds, to_pointcloud, voxelize


@pytest.mark.parametrize("case", ["mixed", "empty_mask", "no_depth"])
def test_fused_masked_centers_match_independent_grids(case):
    r = np.random.default_rng(2)
    depth = r.choice([np.nan, 0., 1., .97], size=(26, 37)).astype(np.float32)
    mask = r.random(depth.shape) < .41
    if case == "no_depth":
        depth.fill(np.nan)
    if case == "empty_mask":
        mask[:] = False
    pose = np.eye(4)
    pose[:3, 3] = [-.081, .04, -.5]
    image = RGBDImage(r.integers(0, 256, (*depth.shape, 3), np.uint8), depth,
                      np.array([[140., 2., 19.], [0., 130., 13.], [0., 0., 1.]]), pose)
    actual = masked_pointclouds(image, mask, voxel_radius=.016)
    target = replace(image, depth=np.where(mask, depth, 0))
    for got, original in zip(actual, (image, target)):
        expected = to_pointcloud(voxelize([original], voxel_radius=.016))
        np.testing.assert_array_equal(got, expected)
