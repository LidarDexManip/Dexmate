"""Frame-aware wrist diagnostics and priors that preserve actual wrist motion."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from wuji_teleop.demo.wrist_debug import WristSeries, depth_evidence


def poses():
    n = 4
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(np.deg2rad([[0, 0, a] for a in [0, 20, 45, 80]])).as_matrix()
    T[:, :3, 3] = np.array([[0, 0, 1], [0.1, 0, 1], [0.2, 0.1, 1], [0.3, 0.2, 1]])
    W = T.copy()
    W[:, :3, 3] += np.einsum("nij,j->ni", T[:, :3, :3], [0.01, 0.02, 0.03])
    W[:, :3, :3] = (
        T[:, :3, :3] @ Rotation.from_rotvec(np.deg2rad([[a, 0, 0] for a in [0, 15, 30, 45]])).as_matrix()
    )
    E = Rotation.from_euler("y", 12, degrees=True).as_matrix()
    R = W[:, :3, :3] @ E @ W[:, :3, :3].transpose(0, 2, 1)
    target = T[:, :3, 3] + np.einsum("nij,j->ni", T[:, :3, :3], [0.02, 0.01, 0.04])
    shift = target - W[:, :3, 3]
    z = {
        "frame": np.arange(2600, 2604),
        "tracker_left": T,
        "wrist_left": W,
        "tracker_valid_left": np.ones(n, bool),
        "hand_valid_left": np.ones(n, bool),
    }
    fit = {
        "depth_R": R,
        "depth_t": shift,
        "valid": np.ones(n, bool),
        "joints21": np.repeat(target[:, None], 21, axis=1),
    }
    return z, fit


class WristDebugTests(unittest.TestCase):
    def test_viewer_handles_absent_hand_and_tracker_without_wrist(self):
        from wuji_teleop.demo.layer_view import Scene
        for side, absent in (("left", "right"), ("right", "left")):
            scene = Scene.__new__(Scene)
            scene.n = 1
            tracker = np.eye(4)[None]
            scene.z = {f"tracker_{side}": tracker,
                       f"tracker_valid_{side}": np.ones(1, bool)}
            self.assertEqual(scene.hand(0, absent, {}), {"tracker": None})
            observed = scene.hand(0, side, {})
            np.testing.assert_array_equal(observed["tracker"], tracker[0])
            self.assertNotIn("wrist", observed)

    def test_anchor_is_tracker_local_and_preserves_wrist_bending(self):
        z, fit = poses()
        d = WristSeries(z, fit, "left")
        np.testing.assert_allclose(d.offset, np.tile([0.02, 0.01, 0.04], (4, 1)), atol=1e-12)
        np.testing.assert_allclose(d.deviation_mm, 0, atol=1e-10)
        E = Rotation.from_euler("y", 12, degrees=True).as_matrix()
        for i in range(4):
            p = d.preview(i, 1, 1)
            np.testing.assert_allclose(p["R"], z["wrist_left"][i, :3, :3] @ E, atol=1e-9)
        self.assertGreater(np.linalg.norm(d.preview(0, 1, 1)["R"] - d.preview(3, 1, 1)["R"]), 0.5)

    def test_anatomical_wrist_rotates_about_model_root(self):
        z, fit = poses()
        pivot = z["wrist_left"][:, :3, 3] + [0.01, 0, 0]
        fit["joints21"][:, 0] = pivot + fit["depth_t"]
        d = WristSeries(z, fit, "left")
        expected = (
            np.einsum("nij,nj->ni", fit["depth_R"], z["wrist_left"][:, :3, 3] - pivot)
            + pivot
            + fit["depth_t"]
        )
        np.testing.assert_allclose(d.after, expected)
        self.assertGreater(np.linalg.norm(d.after - (z["wrist_left"][:, :3, 3] + fit["depth_t"])), 0.001)

    def test_preview_endpoints_and_reference_do_not_mutate_fit(self):
        z, fit = poses()
        fit["depth_t"][2] += [0.06, 0, 0]
        fit["joints21"][2] += [0.06, 0, 0]
        original = fit["depth_t"].copy()
        d = WristSeries(z, fit, "left", reference_frame=2600)
        np.testing.assert_allclose(d.preview(2, 0, 0)["position"], d.after[2])
        np.testing.assert_allclose(d.preview(2, 0, 0)["R"], d.after_R[2])
        np.testing.assert_allclose(d.preview(2, 1, 0)["offset"], d.offset[0])
        np.testing.assert_allclose(d.preview(2, 0.5, 0)["offset"], (d.offset[2] + d.offset[0]) / 2)
        np.testing.assert_array_equal(original, fit["depth_t"])
        with self.assertRaises(ValueError):
            d.set_reference(9999)
        with self.assertRaises(ValueError):
            d.preview(2, 1.1)

    def test_invalid_frames_are_excluded_from_reference(self):
        z, fit = poses()
        fit["valid"][2] = False
        fit["depth_t"][2] = np.nan
        d = WristSeries(z, fit, "left")
        self.assertIsNone(d.preview(2))
        self.assertTrue(np.isfinite(d.anchor_offset).all())
        with self.assertRaises(ValueError):
            d.set_reference(2602)

    def test_depth_residual_sign_and_truncation(self):
        V = np.array([[-0.1, -0.1, 1.02], [0.1, -0.1, 1.02], [0, 0.1, 1.02]])
        K = np.array([[50, 0, 32], [0, 50, 24], [0, 0, 1]])
        e = depth_evidence(V, np.array([[0, 2, 1]]), np.eye(4), K, np.ones((48, 64)))
        self.assertEqual(e["matched_vertices"], 3)
        self.assertAlmostEqual(e["median_mm"], 20)
        self.assertEqual(e["loss"], 1)
        e = depth_evidence(V, np.array([[0, 2, 1]]), np.eye(4), K, np.zeros((48, 64)))
        self.assertEqual(e["coverage"], 0)
        self.assertIsNone(e["median_mm"])

    def test_model_frame_ids_are_aligned_and_missing_frames_invalid(self):
        from wuji_teleop.demo.layer_view import load_model

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_left.npz"
            np.savez(
                path,
                frame=[101, 99],
                vertices=np.array([np.ones((3, 3)), np.zeros((3, 3))]),
                faces=np.array([[0, 1, 2]]),
                valid=[True, True],
            )
            fit = load_model({"left": path}, np.array([99, 100, 101]))["left"]
            np.testing.assert_array_equal(fit["valid"], [True, False, True])
            np.testing.assert_array_equal(fit["vertices"][0], 0)
            np.testing.assert_array_equal(fit["vertices"][2], 1)
            self.assertTrue(np.isnan(fit["vertices"][1]).all())
            np.savez(path, frame=[99, 99], vertices=np.zeros((2, 3, 3)), faces=[[0, 1, 2]])
            with self.assertRaisesRegex(ValueError, "duplicate frame IDs"):
                load_model({"left": path}, np.array([99, 100]))


if __name__ == "__main__":
    unittest.main()
