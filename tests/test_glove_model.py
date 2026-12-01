"""Raw glove geometry must survive sampling, placement, and display unchanged."""

import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from wuji_teleop.demo.glove_model import nearest_samples, recorded_hand
from wuji_teleop.demo.hands import FINGER_BONES
from wuji_teleop.demo.log import GLOVE_DTYPE


def recording():
    # Three samples of a finger closing. The first two queries straddle its
    # sampling midpoint: coordinate interpolation would shorten the bones.
    points = np.zeros((21, 3))
    for f in range(5):
        for j in range(4):
            points[1 + 4 * f + j] = [(f - 2) * 0.02, 0.04 + j * 0.025, 0]
    stream = np.zeros(3, GLOVE_DTYPE)
    stream["stamp_us"] = [1_000_000, 1_010_000, 1_020_000]
    stream["seq"] = [100, 101, 102]
    stream["confidence"] = 1
    for i, angle in enumerate([0, np.pi / 2, np.pi]):
        stream["keypoints"][i] = points
        rotation = Rotation.from_rotvec([angle, 0, 0]).as_matrix()
        stream["keypoints"][i, 6:9] = (points[6:9] - points[5]) @ rotation.T + points[5]
    stream["confidence"][:, 13:17] = 0  # preserve unreliable fingers as recorded
    wrist = np.repeat(np.eye(4)[None], 4, 0)
    wrist[:, :3, :3] = Rotation.from_rotvec([[0, 0, a] for a in [0.4, -0.3, 1, 0]]).as_matrix()
    wrist[:, :3, 3] = [[0.1, 0.3, 0.5], [0.4, -0.1, 0.6], [0.2, 0.4, 0.5], [0, 0, 0]]
    synced = {
        "frame": np.arange(4),
        "t_capture": np.array([1.004, 1.006, 1.02, 2]),
        "wrist_left": wrist,
        "hand_valid_left": np.ones(4, bool),
    }
    return synced, stream


class RecordedGloveTests(unittest.TestCase):
    def test_nearest_samples_and_missing_data(self):
        indices, valid = nearest_samples([0.0, 1.0], [-1, 0, 0.5, 0.9, 1, 2, np.nan], 0.5)
        np.testing.assert_array_equal(indices[:6], [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(valid, [False, True, True, True, True, False, False])
        for times in ([], [0, 0], [1, 0], [np.nan]):
            with self.assertRaises(ValueError):
                nearest_samples(times, [0])

    def test_no_finger_fitting_interpolation_or_confidence_repair(self):
        synced, stream = recording()
        # Sorting and duplicate timestamps must not change which record wins.
        shuffled = stream[[2, 0, 1, 1]].copy()
        shuffled[-1]["keypoints"] += 1
        model = recorded_hand(synced, shuffled, "left")
        np.testing.assert_array_equal(model["source_seq"][:3], [100, 101, 102])
        np.testing.assert_array_equal(model["valid"], [True, True, True, False])
        np.testing.assert_array_equal(model["source_keypoints_local"][:3], stream["keypoints"])
        np.testing.assert_array_equal(model["confidence"][:3], stream["confidence"])
        np.testing.assert_allclose(model["sample_dt_ms"][:3], [-4, 4, 0], atol=1e-10)
        world = model["joints21"][:3]
        wrist = synced["wrist_left"][:3]
        recovered = np.einsum("nvi,nij->nvj", world - wrist[:, None, :3, 3], wrist[:, :3, :3])
        np.testing.assert_allclose(recovered, stream["keypoints"], atol=1e-15)
        a, b = np.array(FINGER_BONES).T
        lengths = np.linalg.norm(world[:, b] - world[:, a], axis=2)
        source = stream["keypoints"].astype(float)
        np.testing.assert_allclose(lengths, np.linalg.norm(source[:, b] - source[:, a], axis=2), atol=1e-15)
        self.assertTrue(np.isfinite(model["vertices"][:3]).all())
        self.assertTrue(np.isnan(model["vertices"][3]).all())

    def test_viewer_uses_recorded_joints_and_ignores_anchor_preview(self):
        from tests.test_layer_view import _session
        from wuji_teleop.demo.layer_view import Scene

        synced, stream = recording()
        model = recorded_hand(synced, stream, "left")
        with tempfile.TemporaryDirectory() as tmp:
            root = _session(tmp, n=4)
            np.savez(root / "processed/glove_raw_left.npz", **model)
            scene = Scene(root)
            scene.z["wrist_left"] = synced["wrist_left"]
            # The synced/interpolated skeleton is deliberately different.
            scene.z["keypoints_left"][:] = 100
            scene.preview_weights = (1.0, 1.0)
            hand = scene.hand(1, "left", scene.model("glove_raw"), "glove_raw")
            np.testing.assert_array_equal(hand["keypoints"], model["joints21"][1])
            np.testing.assert_array_equal(hand["mesh"][0], model["vertices"][1])
            self.assertIsNone(scene.diagnostics("glove_raw", "left"))
            self.assertNotIn("anchor_wrist", hand)
            missing = scene.hand(3, "left", scene.model("glove_raw"), "glove_raw")
            self.assertNotIn("keypoints", missing)
            self.assertNotIn("mesh", missing)


if __name__ == "__main__":
    unittest.main()
