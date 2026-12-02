"""A visible silhouette resolves depth's axial ambiguity on a partially seen tube."""
import unittest
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scripts.track_segmented_object import mask_constrained_fit


class MaskConstrainedObjectTests(unittest.TestCase):
    def test_partial_cylinder_depth_does_not_allow_axial_slide(self):
        angle, z = np.meshgrid(np.linspace(0, 2*np.pi, 48, endpoint=False),
                               np.linspace(-.06, .06, 40))
        points = np.column_stack((.01*np.cos(angle.ravel()),
                                  .01*np.sin(angle.ravel()), z.ravel()))
        normals = np.column_stack((np.cos(angle.ravel()), np.sin(angle.ravel()),
                                   np.zeros(angle.size)))
        model = SimpleNamespace(points=points, normals=normals, tree=cKDTree(points))
        truth = np.eye(4)
        truth[:3, :3] = Rotation.from_euler('x', 90, degrees=True).as_matrix()
        truth[:3, 3] = [0, 0, .5]
        camera = points @ truth[:3, :3].T + truth[:3, 3]
        # Only the middle of the cylindrical side has depth: no end-cap evidence.
        scene = camera[(camera[:, 2] < .496) & (np.abs(points[:, 2]) < .025)]
        K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.]])
        pixels = camera[:, :2] / camera[:, 2:] * 500 + [320, 240]
        mask = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(pixels.astype(np.int32)), 255)
        initial = truth.copy()
        initial[1, 3] -= .035
        fit = mask_constrained_fit(model, scene, initial, mask,
                                   np.full(mask.shape, np.nan), K)
        self.assertLess(np.linalg.norm(fit.pose[:3, 3]-truth[:3, 3]), .002)
        self.assertLess(fit.rms, .001)
        self.assertGreater(fit.inliers, 100)


if __name__ == '__main__':
    unittest.main()
