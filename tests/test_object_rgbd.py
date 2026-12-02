import unittest
import numpy as np
from wuji_teleop.demo.object_rgbd import surface_mesh

class ObservedSurfaceTests(unittest.TestCase):
    def test_holes_background_and_depth_steps_are_not_bridged(self):
        depth=np.full((4,6),.5);depth[:,3:]=.8;depth[1,1]=np.nan
        mask=np.ones(depth.shape,np.uint8);mask[3,5]=0
        points,faces,uv=surface_mesh(depth,mask,np.array([[200,0,2],[0,200,2],[0,0,1]]),stride=1)
        self.assertEqual(len(points),22)
        self.assertTrue(np.isfinite(points).all())
        self.assertFalse(np.any(np.all(uv==[1,1],axis=1)))
        self.assertFalse(np.any(np.all(uv==[3,5],axis=1)))
        self.assertGreater(len(faces),0)
        self.assertTrue((np.ptp(points[faces,2],axis=1)<.01).all())

    def test_no_depth_is_an_empty_surface(self):
        points,faces,uv=surface_mesh(np.zeros((8,8)),np.ones((8,8)),np.eye(3))
        self.assertEqual(points.shape,(0,3));self.assertEqual(faces.shape,(0,3));self.assertEqual(uv.shape,(0,2))
