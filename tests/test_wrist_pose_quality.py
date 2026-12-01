import unittest
import numpy as np
from wuji_teleop.demo.wrist_pose_quality import mask_disagreement


class PoseQualityTests(unittest.TestCase):
    def test_audit_and_trajectory_do_not_require_an_unobserved_other_hand(self):
        import json
        import tempfile
        from pathlib import Path
        import cv2
        from wuji_teleop.demo.wrist_pose_quality import audit
        from wuji_teleop.demo.wrist_multisensor_review import save_reference_trajectory
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'processed').mkdir();source=root/'source'
            (source/'hawor_sam3_boxes').mkdir(parents=True)
            folder=source/'video_segmentation/masks/frame_000000_masks';folder.mkdir(parents=True)
            cv2.imwrite(str(folder/'right_hand_0.png'),np.ones((30,30),np.uint8)*255)
            np.savez(source/'hawor_sam3_boxes/observation_support.npz',detected=[[False],[True]])
            (root/'report.json').write_text(json.dumps(dict(source=str(source),selected_sides=['right'])))
            T=np.eye(4)[None];K=np.array([[10.,0,15],[0,10.,15],[0,0,1.]])
            z=dict(frame=[100],t_capture=[1.],T_world_camera=T,tracker_right=T,K=K)
            np.savez(root/'processed/synced.npz',**z)
            model=dict(joints21=np.tile([0,0,.5],(1,21,1)),valid=[True],wrist=T,
                       source_keypoints_local=np.zeros((1,21,3)),source_time=[1.],
                       rgb_supported=[True],rgb_frame_weight=[1.],depth_region_samples=np.zeros((1,11)))
            for stem in ('fusion_rgb','fusion'):np.savez(root/'processed'/f'{stem}_right.npz',**model)
            result=audit(root)
            self.assertEqual(set(result['models']),{'fusion_rgb_right','fusion_right'})
            m=dict(np.load(root/'processed/fusion_right.npz'))
            save_reference_trajectory(root,z,{'fusion':{'right':m}})
            with np.load(root/'reference_trajectory.npz') as trajectory:
                self.assertIn('T_tracker_wrist_right',trajectory.files)
                self.assertNotIn('T_tracker_wrist_left',trajectory.files)
                np.testing.assert_array_equal(trajectory['joints_world_right'],model['joints21'])

    def test_single_thumb_disagreement_does_not_reject_whole_wrist(self):
        K=np.array([[100.,0,150.],[0,100.,150.],[0,0,1.]])
        mask=np.zeros((300,300),np.uint8);mask[130:171,130:171]=255
        joints=np.tile([0.,0.,.5],(21,1))
        self.assertEqual(mask_disagreement(joints,K,mask),0.)
        joints[4,0]=1.
        self.assertEqual(mask_disagreement(joints,K,mask),0.)
        joints[[8,12],0]=1.
        self.assertGreater(mask_disagreement(joints,K,mask),80.)

    def test_behind_camera_prediction_conflicts_with_visible_glove(self):
        mask=np.ones((300,300),np.uint8)*255
        joints=np.tile([0.,0.,-.5],(21,1))
        self.assertGreater(mask_disagreement(joints,np.eye(3),mask),80.)


if __name__=='__main__':unittest.main()
