"""CPU regressions for local contact screening, not collision certification."""

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
import unittest

import numpy as np

from roboeden_action_tools.grasp_planning import _contact_candidates


class ContactWidthTests(unittest.TestCase):
    def setUp(self):
        self.descriptor = {
            "sweep": {"offset_open": [0., 0., .0858],
                      "extents_open": [.07996, .022, .0542]},
            "open": {"left": .04, "right": .04},
            "close": {"left": 0., "right": 0.},
        }
        self.robot = SimpleNamespace(get_parameters=lambda: {"gripper": self.descriptor})
        self.timing = SimpleNamespace(measure=lambda _: nullcontext())

    def screen(self, points, poses=None, fingers=("left", "right")):
        if poses is None:
            poses = np.eye(4)[None]
        rejected = Counter()
        result = _contact_candidates(
            self.robot, fingers, poses, np.asarray(points, dtype=float).reshape(-1, 3),
            point_radius=.002, timing=self.timing, rejected=rejected,
        )
        return result, rejected

    def test_remote_wall_does_not_change_local_contact(self):
        local = [[-.006, 0., .09], [.006, 0., .09]]
        expected, _ = self.screen(local)
        points = np.array(local + [[-.12, 0., .09], [.16, 0., .09]])
        before = points.copy()
        actual, rejected = self.screen(points)
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(actual[0], [.00402, .00402])
        self.assertFalse(rejected)
        np.testing.assert_array_equal(points, before)

    def test_only_remote_surfaces_cannot_establish_contact(self):
        actual, rejected = self.screen([[-.06, 0., .09], [.06, 0., .09]])
        self.assertFalse(actual)
        self.assertEqual(rejected, {"no_observed_contact_slab": 1})

    def test_other_sweep_axes_still_bound_contact(self):
        actual, rejected = self.screen([[.01, .03, .09], [.01, 0., .15]])
        self.assertFalse(actual)
        self.assertEqual(rejected, {"no_observed_contact_slab": 1})

    def test_empty_contact_is_rejected(self):
        actual, rejected = self.screen([])
        self.assertFalse(actual)
        self.assertEqual(rejected, {"no_observed_contact_slab": 1})

    def test_nonpositive_estimated_closure_is_still_rejected(self):
        actual, rejected = self.screen([[-.001, 0., .09], [.001, 0., .09]])
        self.assertFalse(actual)
        self.assertEqual(rejected, {"holding_width": 1})

    def test_open_boundary_is_inclusive_and_physical_limit_unchanged(self):
        half = self.descriptor["sweep"]["extents_open"][0] / 2
        actual, rejected = self.screen([[-half, 0., .09], [half, 0., .09]])
        np.testing.assert_allclose(actual[0], [.038, .038])
        self.assertFalse(rejected)
        outside, rejected = self.screen([[-half-1e-6, 0., .09], [half+1e-6, 0., .09]])
        self.assertFalse(outside)
        self.assertEqual(rejected, {"no_observed_contact_slab": 1})

    def test_local_frame_and_original_candidate_ids_are_preserved(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        pose[:3, 3] = [.4, .3, .2]
        local = np.array([[-.006, 0., .09], [.006, 0., .09], [.15, 0., .09]])
        points = local @ pose[:3, :3].T + pose[:3, 3]
        poses = np.stack([np.eye(4), pose])
        before = poses.copy()
        actual, rejected = self.screen(points, poses)
        self.assertEqual(list(actual), [1])
        np.testing.assert_allclose(actual[1], [.00402, .00402])
        np.testing.assert_array_equal(poses, before)
        self.assertEqual(rejected, {"no_observed_contact_slab": 1})

    def test_narrower_robot_descriptor_controls_opening(self):
        self.descriptor["sweep"]["extents_open"][0] = .03996
        self.descriptor["open"] = {"left": .02, "right": .02}
        actual, rejected = self.screen([[-.006, 0., .09], [.006, 0., .09], [.03, 0., .09]])
        np.testing.assert_allclose(actual[0], [.00402, .00402])
        self.assertFalse(rejected)


if __name__ == "__main__":
    unittest.main()
