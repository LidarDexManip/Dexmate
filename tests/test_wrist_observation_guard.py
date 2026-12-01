import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from wuji_teleop.demo.wrist_observation_guard import guard_observations, rotation_center, guard_residuals
from wuji_teleop.demo.wrist_multisensor import FusionSettings, jacobian_pattern, residuals, temporal_seed_weights, image_mask_errors, basis_for_clip, initial_spline_coefficients
from tests.test_wrist_multisensor import synthetic


class ObservationGuardTests(unittest.TestCase):
    def test_long_missing_span_is_anchored_without_spline_rotation_overshoot(self):
        n=900;t=np.arange(n)/30
        off=np.tile([.01,-.02,.065],(n,1))
        R=Rotation.from_euler('z',(25*np.sin(t*2))[:,None],degrees=True).as_matrix()
        supported=(t<2)|(t>27)
        guard=guard_observations(off,R,R,supported,t)
        self.assertTrue(np.all(guard['anchor_weight'][~supported]==1))
        basis=basis_for_clip(t,supported,.3)
        coeff=initial_spline_coefficients(basis,guard['anchor'],supported,guard['frame_weight'],guard)
        x=basis['B_sparse']@coeff
        self.assertLess(np.rad2deg(np.linalg.norm(x[:,3:],axis=1)).max(),40.)
        gap_error=Rotation.from_rotvec(x[~supported,3:])*Rotation.from_rotvec(guard['anchor'][~supported,3:]).inv()
        self.assertLess(np.rad2deg(gap_error.magnitude()).max(),3.)
        bad=x.copy();bad[300:600,3]+=np.pi
        self.assertGreater(np.linalg.norm(guard_residuals(bad,guard)),np.linalg.norm(guard_residuals(x,guard))+5.)

    def fixture(self, n=300):
        times=np.arange(n)/30
        off=np.tile([.01,-.02,.065],(n,1))
        R=np.tile(np.eye(3),(n,1,1));supported=np.arange(n)<n-20
        return off,R,supported,times

    def test_prolonged_flip_rejected_when_short_median_accepts_it(self):
        off,R,supported,t=self.fixture()
        R[80:140]=Rotation.from_euler('y',150,degrees=True).as_matrix()
        off[80:140]+=[.08,0,.05]
        seed=np.c_[off,Rotation.from_matrix(R).as_rotvec()]
        _,old_weight=temporal_seed_weights(seed,supported)
        self.assertGreater(old_weight[110],.99)
        guard=guard_observations(off,R,R,supported,t)
        self.assertFalse(guard['accepted'][80:140].any())
        self.assertEqual(guard['frame_weight'][110],0)
        np.testing.assert_allclose(guard['anchor'][80:140,:3],np.tile(off[0],(60,1)),atol=1e-12)
        anchor_R=Rotation.from_rotvec(guard['anchor'][:,3:]).as_matrix()@guard['reference_R']
        self.assertLess(np.max(Rotation.from_matrix(anchor_R).magnitude()),1e-9)

    def test_real_tracker_rotation_is_removed_before_guard(self):
        off,R,supported,t=self.fixture()
        tracker=Rotation.from_euler('z',np.linspace(0,250,len(t))[:,None],degrees=True).as_matrix()
        camera_hand=tracker@R
        mount=tracker.transpose(0,2,1)@camera_hand
        guard=guard_observations(off,mount,mount,supported,t)
        self.assertTrue(guard['accepted'][supported].all())

    def test_rotation_wrap_does_not_create_flip(self):
        off,R,supported,t=self.fixture()
        angles=np.where(np.arange(len(t))%2,179.,-179.)
        R=Rotation.from_euler('z',angles[:,None],degrees=True).as_matrix()
        guard=guard_observations(off,R,R,supported,t)
        self.assertTrue(guard['accepted'][supported].all())
        self.assertLess(guard['angle_deg'].max(),2.)

    def test_smooth_moderate_mount_motion_is_retained(self):
        off,R,supported,t=self.fixture()
        R=Rotation.from_euler('x',(35*np.sin(t))[:,None],degrees=True).as_matrix()
        off[:,0]+=.015*np.sin(t)
        guard=guard_observations(off,R,R,supported,t)
        self.assertGreater(guard['accepted'][supported].mean(),.99)

    def test_infill_does_not_bias_mounting_consensus_or_anchors(self):
        off,R,supported,t=self.fixture()
        original=guard_observations(off,R,R,supported,t)
        off[~supported]=10
        R[~supported]=Rotation.from_euler('x',170,degrees=True).as_matrix()
        changed=guard_observations(off,R,R,supported,t)
        np.testing.assert_allclose(changed['reference_R'],original['reference_R'],atol=1e-12)
        np.testing.assert_allclose(changed['anchor'],original['anchor'],atol=1e-12)
        self.assertFalse(changed['accepted'][~supported].any())

    def test_bad_metric_seed_does_not_discard_valid_image_bearings(self):
        off,R,supported,t=self.fixture()
        off[80:140,2]+=.20
        guard=guard_observations(off,R,R,supported,t)
        self.assertTrue(guard['accepted'][80:140].all())
        self.assertFalse(guard['trusted'][80:140].any())
        self.assertTrue(np.all(guard['seed_reason'][80:140]&2))

    def test_mask_disagreement_rejects_image_even_with_normal_rotation(self):
        off,R,supported,t=self.fixture();mask_error=np.zeros(len(t));mask_error[80:140]=30
        guard=guard_observations(off,R,R,supported,t,mask_error_px=mask_error)
        self.assertFalse(guard['accepted'][80:140].any())
        self.assertTrue(np.all(guard['reason'][80:140]&32))

    def test_mask_check_allows_tool_occlusion_but_rejects_background(self):
        import tempfile,cv2
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'video_segmentation/masks/frame_000000_masks'
            folder.mkdir(parents=True)
            hand=np.zeros((80,100),np.uint8);hand[20:60,10:30]=255
            tool=np.zeros_like(hand);tool[20:60,30:50]=255
            cv2.imwrite(str(folder/'left_hand_0.png'),hand);cv2.imwrite(str(folder/'tool_0.png'),tool)
            under_tool=np.tile([40.,40.],(1,21,1));background=np.tile([90.,40.],(1,21,1))
            self.assertEqual(image_mask_errors(root,'left',under_tool,[True])[0],0.)
            self.assertGreater(image_mask_errors(root,'left',background,[True])[0],20.)

    def test_optimizer_cannot_satisfy_guard_with_long_flipped_mount(self):
        off,R,supported,t=self.fixture()
        guard=guard_observations(off,R,R,supported,t)
        good=guard_residuals(guard['anchor'],guard)
        bad=guard['anchor'].copy();bad[80:140,3]=np.pi;bad[80:140,2]+=.2
        self.assertLess(np.linalg.norm(good),1e-8)
        self.assertGreater(np.linalg.norm(guard_residuals(bad,guard)),10.)

    def test_guard_sparsity_includes_geodesic_rotation_coupling(self):
        data,coeff=synthetic();n=len(data['local']);t=np.arange(n)/30
        off=np.tile(coeff[0,:3],(n,1));R=Rotation.from_rotvec(np.tile(coeff[0,3:],(n,1))).as_matrix()
        data['guard']=guard_observations(off,R,R,np.ones(n,bool),t)
        data['guard']['anchor_weight'][:]=.7
        coeff=coeff.copy();coeff[:,0]+=.09;coeff[:,3:]+=[.9,.7,-.6]
        settings=FusionSettings(observation_guard=True)
        base=residuals(coeff.ravel(),data,settings)
        pattern=jacobian_pattern(data).toarray().astype(bool)
        self.assertEqual(pattern.shape,(len(base),coeff.size))
        for j in range(coeff.size):
            x=coeff.ravel().copy();x[j]+=1e-6
            changed=abs(residuals(x,data,settings)-base)>1e-9
            self.assertFalse(np.any(changed&~pattern[:,j]))


if __name__=='__main__':unittest.main()
