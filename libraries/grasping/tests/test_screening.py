"""Invariants shared by all geometry, fallback, and externally ranked poses."""
import numpy as np
from roboeden_grasping._screening import distinct_indices


def test_stable_order_and_limit():
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    poses[:, 0, 3] = [0, .002, .0031, .005, .009]
    scores = np.array([5., 5., 3., 4., 2.])
    assert distinct_indices(poses, scores) == [0, 3, 4]
    assert distinct_indices(poses, scores, np.array([False, True, True, False, True])) == [1,4]
    assert distinct_indices(poses, scores, limit=2) == [0,3]
    assert distinct_indices(poses, scores, np.zeros(5, bool)) == []


def test_same_translation_different_orientation():
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[2, :2, :2] = [[0., -1.], [1., 0.]]
    assert distinct_indices(poses, np.ones(3)) == [0,2]
