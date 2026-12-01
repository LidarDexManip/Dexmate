"""Region weights, visibility and pixel assignment must retain finger evidence."""
import unittest
import numpy as np
from wuji_teleop.demo.glove_depth import BUDGET, inflate, raster_depth, region_weights, unique_assignment

class GloveDepthTests(unittest.TestCase):
    def test_palm_sample_count_cannot_take_tip_budget(self):
        labels = np.r_[np.zeros(12, int), np.full(1200, 10)]
        areas = np.r_[np.ones(12), np.ones(1200)]
        visible = np.bincount(labels, areas, minlength=11)
        weights = region_weights(labels, areas, visible, np.ones(5))
        self.assertAlmostEqual(weights[labels == 0].sum(), BUDGET[0])
        self.assertAlmostEqual(weights[labels == 10].sum(), BUDGET[10])
        self.assertAlmostEqual(weights.sum(), 0.22)
        duplicated = region_weights(
            np.repeat(labels, 2), np.repeat(areas / 2, 2), visible, np.ones(5)
        )
        self.assertAlmostEqual(duplicated.sum(), weights.sum())

    def test_missing_or_unreliable_finger_does_not_strengthen_palm(self):
        labels = np.r_[np.zeros(12, int), np.full(12, 10)]
        area = np.ones(24)
        visible = np.bincount(labels, area, minlength=11)
        conf = np.array([0.0, 1, 1, 1, 1])
        weights = region_weights(labels, area, visible, conf)
        self.assertEqual(weights[:12].sum(), 0)
        self.assertAlmostEqual(weights[12:].sum(), 0.1)
        sparse = region_weights(np.array([0, 0, 0]), np.ones(3), visible, np.ones(5))
        self.assertEqual(sparse.sum(), 0)

    def test_z_buffer_uses_nearest_surface_and_perspective(self):
        K = np.eye(3)
        near = np.array([[0, 0, 1], [8, 0, 2], [0, 8, 2]], float)
        far = near * 2
        vertices = np.vstack([far, near])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        z = raster_depth(vertices, faces, K, (5, 5))
        self.assertAlmostEqual(z[0, 0], 1)
        self.assertAlmostEqual(z[1, 1], 1 / (0.5 + 0.25 / 2 + 0.25 / 2))
        self.assertTrue(np.isinf(z[4, 4]))
        np.testing.assert_allclose(z, raster_depth(vertices, faces[::-1], K, (5, 5)))

    def test_surface_inflation_is_outward_and_exact(self):
        # Triangle with inward normal -Z; chosen winding sign makes it +Z.
        vertices = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]], float)
        result, normals = inflate(vertices, np.array([[0, 1, 2]]), 0.005, -1)
        np.testing.assert_allclose(result[:, 2], 0.005)
        np.testing.assert_allclose(np.linalg.norm(result - vertices, axis=1), 0.005)
        np.testing.assert_allclose(normals[:, 2], 1)

    def test_palm_cannot_take_over_when_tips_are_missing(self):
        labels = np.r_[np.full(12, 5), np.full(1200, 10)]
        area = np.ones(len(labels))
        visible = np.bincount(labels, area, minlength=11)
        weights = region_weights(labels, area, visible, np.ones(5), 0.1)
        self.assertAlmostEqual(weights[labels == 10].sum() / weights.sum(), 0.1)
        empty = region_weights(np.full(12, 10), np.ones(12), visible, np.ones(5), 0.1)
        self.assertEqual(empty.sum(), 0)

    def test_multiple_candidates_preserve_unique_measurements(self):
        distance = np.array([[0.01, 0.02], [0.011, 0.012]])
        measured = np.array([[5, 6], [5, 6]])
        source, target = unique_assignment(distance, measured, np.ones((2, 2), bool))
        self.assertEqual(set(source), {0, 1})
        self.assertEqual(set(target), {5, 6})

if __name__ == "__main__": unittest.main()
