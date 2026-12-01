"""Curl augmentation must preserve finger spread and thumb root articulation."""
import unittest
import numpy as np
from wuji_teleop.retarget import augment_finger_curl


class CurlAugmentationTests(unittest.TestCase):
    def test_anatomical_dimensions_and_input_preservation(self):
        q = np.arange(1, 21, dtype=float).reshape(1,20) / 100
        before = q.copy()
        result = augment_finger_curl(q,1.3)
        # Thumb base J0/J1 unchanged, only its two distal joints bend more.
        np.testing.assert_array_equal(result[0,:2],q[0,:2])
        np.testing.assert_allclose(result[0,2:4],q[0,2:4]*1.3)
        for start in (4,8,12,16):
            self.assertEqual(result[0,start+1],q[0,start+1])
            np.testing.assert_allclose(result[0,[start,start+2,start+3]],
                                       q[0,[start,start+2,start+3]]*1.3)
        np.testing.assert_array_equal(q,before)

    def test_clips_modified_joints_only_and_retains_invalid_samples(self):
        q = np.full((2,20),.9)
        q[1] = np.nan
        result = augment_finger_curl(q,1.3,lower=np.full(20,-1.),upper=np.ones(20))
        self.assertEqual(result[0,2],1.)
        self.assertEqual(result[0,5],.9)
        self.assertTrue(np.isnan(result[1]).all())
        np.testing.assert_array_equal(augment_finger_curl(q,1),q)

    def test_invalid_parameters(self):
        for scale in (-1,np.inf,np.nan):
            with self.assertRaises(ValueError):
                augment_finger_curl(np.zeros(20),scale)
        with self.assertRaises(ValueError):
            augment_finger_curl(np.zeros(19),1.3)

    def test_thumb_override_is_relative_to_original(self):
        q = np.linspace(-.1,.7,20)
        baseline = augment_finger_curl(q,1.3)
        changed = augment_finger_curl(q,1.3,thumb_scale=1.5)
        np.testing.assert_allclose(changed[2:4],q[2:4]*1.5)
        np.testing.assert_array_equal(changed[:2],baseline[:2])
        np.testing.assert_array_equal(changed[4:],baseline[4:])
        np.testing.assert_allclose(augment_finger_curl(q,1,thumb_scale=1.5)[2:4],q[2:4]*1.5)
        with self.assertRaises(ValueError):
            augment_finger_curl(q,1.3,thumb_scale=float('nan'))


if __name__ == '__main__':
    unittest.main()
