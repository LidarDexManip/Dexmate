import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from wuji_teleop.demo.wrist_multisensor import (
    FusionSettings, basis_for_clip, camera_points, jacobian_pattern,
    observation_weights, pose_camera, project, residuals, rigid_rotation,
    sample_distance, solve, temporal_seed_weights, cap_palm_after_gate, seed_poses,
    validate_resume, save_checkpoint, reliable_joint_weights,
)


def synthetic():
    rng=np.random.default_rng(9)
    n=40;times=np.arange(n)/30
    local=rng.normal(size=(21,3))*.035;local[0]=0;local[:,2]-=.05;local[0]=0
    local=np.tile(local,(n,1,1))
    basis=basis_for_clip(times,np.arange(n)<32,.3)
    K=np.array([[407,0,319.5],[0,407,239.5],[0,0,1.]])
    data=dict(local=local,K=K,basis=basis,reference_R=np.eye(3),A=np.tile(np.eye(3),(n,1,1)),
              origin=np.tile([0,0,.5],(n,1)),rgb_weights=np.ones((n,21)))
    truth=np.tile([.02,-.01,.04,.1,-.2,.04],(basis['B'].shape[1],1))
    R,t,_=pose_camera(truth,data)
    data['uv']=project(camera_points(local,R,t),K)
    return data,truth


class FusionTests(unittest.TestCase):
    def test_viewer_allows_unobserved_hand_without_wrist_calibration(self):
        from wuji_teleop.demo.layer_view import Scene
        scene=Scene.__new__(Scene);scene.n=1
        scene.z=dict(tracker_left=np.eye(4)[None],tracker_valid_left=np.ones(1,bool))
        result=scene.hand(0,'left',{})
        self.assertEqual(set(result),{'tracker'})
        np.testing.assert_array_equal(result['tracker'],np.eye(4))

    def test_bad_emf_finger_does_not_drive_wrist_but_palm_remains(self):
        weights=np.ones((2,21));confidence=np.ones((2,5));confidence[0,3]=.3
        result=reliable_joint_weights(weights,confidence)
        np.testing.assert_array_equal(result[0,14:17],0.)
        np.testing.assert_array_equal(result[0,[0,5,9,13,17]],1.)
        np.testing.assert_array_equal(result[1],1.)
        np.testing.assert_array_equal(weights,1.)

    def test_proper_rotation_and_projection(self):
        rng=np.random.default_rng(7);a=rng.normal(size=(10,3))
        R=Rotation.from_rotvec([.2,-.4,.7]).as_matrix()
        np.testing.assert_allclose(rigid_rotation(a,a@R.T+[3,2,1]),R,atol=1e-12)
        np.testing.assert_allclose(project(np.array([[1.,2.,4.]]),np.diag([2.,3.,1.])),[[.5,1.5]])

    def test_no_infill_observation(self):
        data,_=synthetic();local=data['local'][:2]
        weights,_=observation_weights(local,local+[0,0,.5],[True,False])
        self.assertGreater(weights[0].sum(),10)
        self.assertEqual(weights[1].sum(),0)

    def test_constant_mount_after_last_image_support(self):
        data,coeff=synthetic();B=data['basis']['B']
        np.testing.assert_allclose(B.sum(1),1,atol=1e-12)
        np.testing.assert_allclose(B[32:],np.tile(B[31],(8,1)),atol=1e-12)

    def test_solve_recovers_metric_rigid_pose(self):
        data,truth=synthetic();settings=FusionSettings(max_nfev=45)
        start=truth.copy();start[:,:3]+=[.03,-.02,.02];start[:,3:]+=[.2,0,-.1]
        solution=solve(data,start,settings).x.reshape(-1,6)
        R,t,_=pose_camera(solution,data);Rt,tt,_=pose_camera(truth,data)
        self.assertLess(np.max(np.linalg.norm(t-tt,axis=1)),.001)
        self.assertLess(np.max(Rotation.from_matrix(R@Rt.transpose(0,2,1)).magnitude()),.01)

    def test_fingers_unchanged_under_pose(self):
        data,coeff=synthetic();R,t,_=pose_camera(coeff,data)
        world=camera_points(data['local'],R,t)
        recovered=np.einsum('nji,nvj->nvi',R,world-t[:,None])
        np.testing.assert_allclose(recovered,data['local'],atol=1e-14)

    def test_jacobian_sparsity_covers_all_dependencies(self):
        data,coeff=synthetic();s=FusionSettings();base=residuals(coeff.ravel(),data,s)
        pattern=jacobian_pattern(data).toarray().astype(bool)
        self.assertEqual(pattern.shape,(len(base),coeff.size))
        for c in range(coeff.size):
            trial=coeff.ravel().copy();trial[c]+=1e-6
            changed=abs(residuals(trial,data,s)-base)>1e-9
            self.assertFalse(np.any(changed&~pattern[:,c]))

    def test_mask_bilinear_gradient_and_outside_image(self):
        field=np.tile(np.arange(5,dtype=float),(1,5,1))
        result=sample_distance(field,np.zeros(2,int),np.array([[1.5,2.3],[-2,2]]))
        np.testing.assert_allclose(result,[1.5,2])

    def test_reject_chunk_flip_without_using_infilled_tail(self):
        seed=np.zeros((120,6));seed[:,2]=.07
        seed[45:61,2]=.17;seed[45:61,4]=2.9
        seed[100:]=100 # poisoned infiller must not affect the last real estimate
        supported=np.arange(120)<100
        smooth,weight=temporal_seed_weights(seed,supported)
        self.assertLess(weight[45:61].max(),.001)
        np.testing.assert_allclose(smooth[:,2],.07,atol=1e-12)
        self.assertEqual(weight[100:].sum(),0)

    def test_palm_cap_survives_later_pixel_gate(self):
        weights=np.array([.3,.3,.3,.1]);regions=np.array([0,1,2,10])
        result=cap_palm_after_gate(weights,regions,np.array([True,False,False,True]))
        self.assertAlmostEqual(result[-1]/result.sum(),.1)
        result=cap_palm_after_gate(weights,regions,np.array([False,False,False,True]))
        self.assertEqual(result.sum(),0)

    def test_fusion_inspector_handles_recorded_mesh_and_propagation(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from matplotlib.figure import Figure
        from wuji_teleop.demo.wrist_inspector import Inspector
        n=3
        fit=dict(keypoint_source=np.array('recorded_glove'),pose_source=np.array('sam3_hawor_depth'),
                 link_length_mm=np.full(n,70.),rgb_supported=np.array([True,True,False]),
                 rgb_frame_weight=np.ones(n),rgb_error_px=np.ones((n,21))*4,
                 depth_region_samples=np.zeros((n,11)),inflation_mm=np.array(5.),depth_fitting=np.array(True))
        obj=Inspector.__new__(Inspector)
        obj.scene=SimpleNamespace(z={'frame':np.arange(n)},model=lambda name:{'left':fit},diagnostics=lambda *args:None)
        obj.state={'i':1};obj.side=Mock();obj.side.get.return_value='left'
        obj.model_var=Mock();obj.model_var.get.return_value='fusion'
        obj.anchor_widgets=[Mock()];obj.text=Mock();obj.reference_label=Mock();obj.chart=Mock()
        obj.axes=Figure().subplots(3,1);obj.plot_key=None
        obj.update();self.assertIn('No WiLoR',obj.text.insert.call_args.args[1])
        obj.state['i']=2;obj.update();self.assertIn('OUT OF VIEW',obj.text.insert.call_args.args[1])

        fit.update(rgb_guard_reason=np.array([0,7,16]),rgb_accepted=np.array([True,False,False]),
                   rgb_mount_angle_deg=np.array([10.,105.,0.]),rgb_mount_offset_error_mm=np.array([5.,99.,0.]),
                   guard_fitted_angle_deg=np.array([10.,19.,12.]))
        obj.state['i']=1;obj.plot_key=None;obj.update()
        message=obj.text.insert.call_args.args[1]
        self.assertIn('rotation inconsistent',message)
        self.assertIn('HaWoR weight is zero',message)
        self.assertIn('SAM3/depth remain active',message)

    def test_depth_and_mask_jacobian_dependencies(self):
        data,coeff=synthetic();n=len(data['local'])
        data['surface']=data['local'].copy();frame=np.array([1,7,18,29]);ids=np.array([4,8,12,16])
        data['silhouette']=dict(fields=np.tile(np.arange(640,dtype=float),(1,480,1)),frame=frame,
                                 ids=ids,field_index=np.zeros(4,int),weight=np.ones(4))
        R,t,_=pose_camera(coeff,data)
        points=np.einsum('nij,nj->ni',R[frame],data['surface'][frame,ids])+t[frame]
        pairs=dict(frame=frame,ids=ids,target=points+.002,normal=np.tile([0,0,-1.],(4,1)),
                   sigma=np.full(4,.005),point_sigma=np.full(4,.006),weights=np.full(4,.1),point_weight=np.ones(4))
        settings=FusionSettings();base=residuals(coeff.ravel(),data,settings,pairs)
        pattern=jacobian_pattern(data,pairs).toarray().astype(bool)
        self.assertEqual(pattern.shape,(len(base),coeff.size))
        for c in range(coeff.size):
            trial=coeff.ravel().copy();trial[c]+=1e-6
            changed=abs(residuals(trial,data,settings,pairs)-base)>1e-9
            self.assertFalse(np.any(changed&~pattern[:,c]))

    def test_monocular_depth_scale_is_only_initialization(self):
        data,coeff=synthetic();R,t,_=pose_camera(coeff,data)
        local=data['local'][:2];source=camera_points(local,R[:2],t[:2])*4
        uv=project(source,data['K'])
        fitted_R,fitted_t=seed_poses(local,source,uv,np.ones((2,21)),data['K'],R[:2])
        np.testing.assert_allclose(fitted_t,t[:2],atol=.001)
        np.testing.assert_allclose(fitted_R,R[:2],atol=.001)

    def test_resume_rejects_different_measurements(self):
        data,_=synthetic();data['side']='left';n=len(data['local'])
        z=dict(frame=np.arange(n),t_capture=np.arange(n)/30,glove_keypoints_left=data['local'])
        model=dict(frame=z['frame'],t_capture=z['t_capture'],source_keypoints_local=data['local'],
                   reference_uv=data['uv'].copy(),spline_knots=data['basis']['knots'],reference_rotation=data['reference_R'])
        validate_resume(z,data,model)
        model['reference_uv'][2,4,0]+=1
        with self.assertRaisesRegex(ValueError,'inputs differ'):validate_resume(z,data,model)

    def test_checkpoint_roundtrip_is_complete(self):
        import tempfile,json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'optimization.npz';coeff=np.arange(30).reshape(5,6)
            history=[dict(stage='rgb',cost=3.4)];report=dict(sources={'input':'hash'},settings={'knot_s':.3})
            save_checkpoint(path,coeff,history,report)
            saved=np.load(path);np.testing.assert_array_equal(saved['coefficients'],coeff)
            self.assertEqual(json.loads(str(saved['history'])),history)
            self.assertFalse(path.with_name('optimization.partial.npz').exists())


if __name__=='__main__':unittest.main()
