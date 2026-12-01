"""Independent timing alignment and camera axes must agree on synthetic motion."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from wuji_teleop.demo.feature_sync import (
    curve,
    describe_curve,
    projected_tracker,
    sample2,
)
from wuji_teleop.demo.headset import to_robot_world, xr_matrix
from wuji_teleop.demo.hands import tracker_poses


class FeatureSyncTests(unittest.TestCase):
    def test_uncalibrated_stationary_hand_keeps_raw_samples_without_invented_wrist(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from wuji_teleop.demo.feature_sync import resample_session
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'processed').mkdir()
            t=np.arange(20)*.01;T=np.repeat(np.eye(4)[None],len(t),axis=0)
            kp=np.arange(len(t)*63).reshape(len(t),21,3)*.00001
            np.savez(root/'processed/synced.npz',frame=np.arange(len(t)),t_packet=t+.05,
                     K=np.eye(3),image_size=[640,480],baseline_m=.064,disparity_scale=64.,
                     T_head_camera=np.eye(4),has_disparity=np.ones(len(t),bool),latency_s=.05)
            (root/'processed/sync_report.json').write_text(json.dumps({'wrist_calibration':{}}))
            with patch('wuji_teleop.demo.feature_sync.raw_pose_streams',return_value=((t,T),{'left':(t,T)},{})), \
                 patch('wuji_teleop.demo.feature_sync.hands.glove_series',return_value=(t,kp,np.ones((len(t),21)))), \
                 patch('wuji_teleop.demo.feature_sync.hands.imu_series',return_value=(t,Rotation.from_matrix(T[:,:3,:3]))):
                result=resample_session(root,root/'out',.05)
            self.assertEqual(result['hands']['left']['wrist_calibration'],'unavailable')
            with np.load(root/'out/synced.npz') as z:
                np.testing.assert_array_equal(z['glove_keypoints_left'],kp)
                np.testing.assert_array_equal(z['glove_source_time_left'],t)
                self.assertNotIn('wrist_left',z.files)

    def test_recovers_known_latency_with_jitter_and_missing_tracks(self):
        rng = np.random.default_rng(7)
        grid = np.arange(0, 25, 0.002)
        # Different frequencies on each axis avoid ambiguous periodic peaks.
        trajectory = np.column_stack(
            [
                30 * np.sin(grid * 3) + 4 * np.sin(grid * 11),
                15 * np.cos(grid * 5.3) + 7 * np.sin(grid * 1.7),
            ]
        )
        times = np.arange(0.7, 24, 1 / 30)
        times += rng.normal(0, 0.002, len(times))
        latency = 0.054
        observed = sample2(grid, trajectory, times[1:] - latency) - sample2(
            grid, trajectory, times[:-1] - latency
        )
        observed += rng.normal(0, 0.02, observed.shape)
        observed[::7] = np.nan
        lags = np.arange(-0.1, 0.301, 0.002)
        corr, count = curve(
            times[:-1],
            times[1:],
            observed,
            np.full(len(observed), 8),
            grid,
            trajectory,
            lags,
        )
        result = describe_curve(lags, corr, count)
        self.assertAlmostEqual(result["lag_s"], latency, delta=0.002)
        self.assertGreater(result["correlation"], 0.995)
        self.assertFalse(result["at_search_boundary"])

    def test_stationary_features_do_not_identify_latency(self):
        grid = np.arange(0, 10, 0.01)
        t = np.arange(1, 9, 1 / 30)
        lags = np.arange(-0.1, 0.3, 0.002)
        corr, n = curve(
            t[:-1],
            t[1:],
            np.zeros((len(t) - 1, 2)),
            np.full(len(t) - 1, 10),
            grid,
            np.zeros((len(grid), 2)),
            lags,
        )
        self.assertIsNone(describe_curve(lags, corr, n)["lag_s"])

    def test_camera_extrinsics_keep_head_local_openxr_axes(self):
        # Independently construct a point in front of a rotated, translated head.
        head = np.r_[
            [0.3, 1.5, 0.2], Rotation.from_euler("xyz", [0.1, -0.4, 0.2]).as_quat()
        ]
        H = xr_matrix(head)
        hc = np.eye(4)
        hc[:3, :3] = np.diag([1, -1, -1])
        hc[:3, 3] = [-0.023, -0.011, -0.074]
        pc = np.array([0.1, -0.05, 0.6, 1])
        raw_point = H @ hc @ pc
        tracker = np.r_[raw_point[:3], [0, 0, 0, 1]]
        hs = np.repeat(to_robot_world(H)[None], 2, axis=0)
        tr = tracker_poses(np.repeat(tracker[None], 2, axis=0))
        K = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1]])
        # interp_poses rejects >100ms gaps, so use a dense source cadence.
        ts = np.arange(0, 1.01, 0.01)
        uv, depth = projected_tracker(
            np.array([0.5]),
            (ts, np.repeat(hs[:1], len(ts), 0)),
            (ts, np.repeat(tr[:1], len(ts), 0)),
            hc,
            K,
        )
        np.testing.assert_allclose(uv[0], (K @ pc[:3])[:2] / pc[2], atol=1e-10)
        self.assertAlmostEqual(depth[0], pc[2])


if __name__ == "__main__":
    unittest.main()
