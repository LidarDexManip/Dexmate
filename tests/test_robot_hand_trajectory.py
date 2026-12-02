"""Both hands retain their own measured articulation, wrist and provenance."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from scripts import build_pickup_hand_trajectory as mapping
from wuji_teleop.simulation import joint_names

class BimanualTrajectoryTests(unittest.TestCase):
    def test_side_specific_mapping_preserves_other_hand_and_roundtrips(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session=root/'take';fit=session/'analysis/reference'
            (fit/'processed').mkdir(parents=True)
            raw=session/'processed/robot_hand';raw.mkdir(parents=True)
            for rel in ('scripts/build_pickup_hand_trajectory.py','wuji_teleop/retarget.py'):
                p=root/rel;p.parent.mkdir(exist_ok=True,parents=True);p.write_text('fixture provenance')
            n=3;t=np.arange(n)*.03;frame=np.arange(600,600+n)
            camera=np.tile(np.eye(4),(n,1,1));camera[:,:3,3]=[.1,.2,.3]
            ref=dict(frame=frame,t_capture=t,T_world_camera=camera)
            for side,value in [('left',.1),('right',.2)]:
                local=np.zeros((n,21,3));local[:,5]=[-.03,.07,0];local[:,9]=[0,.08,0];local[:,17]=[.03,.06,0]
                wrist=np.tile(np.eye(4),(n,1,1));wrist[:,:3,:3]=Rotation.from_euler('z',np.array([10,15,20])[:,None],degrees=True).as_matrix();wrist[:,:3,3]=[value,0,.5]
                ref.update({f'joints_local_{side}':local,f'T_world_wrist_{side}':wrist,f'valid_{side}':np.array([True,True,False])})
                np.savez(raw/f'{side}_raw.npz',joint_names=joint_names(side),timestamp_utc_s=t,qpos=np.full((n,20),value),valid=np.ones(n,bool))
            np.savez(fit/'reference_trajectory.npz',**ref)
            np.savez(fit/'processed/synced.npz',frame=frame,K=np.eye(3),image_size=[640,480])
            (session/'analysis/selected_result.json').write_text(json.dumps(dict(selected_run='analysis/reference',status='fixture')))
            with patch.object(mapping,'ROOT',root):
                mapping.build(session,curl_scale=1.3,thumb_curl_scale=1.5)
                output=raw/'curl_1p3_thumb_1p5';left=(output/'left_trajectory.npz').read_bytes()
                mapping.build(session,curl_scale=1.3,thumb_curl_scale=1.5,side='right')
                self.assertEqual(left,(output/'left_trajectory.npz').read_bytes())
            for side,value in [('left',.1),('right',.2)]:
                with np.load(output/f'{side}_trajectory.npz') as result:
                    np.testing.assert_array_equal(result['joint_names'],joint_names(side))
                    np.testing.assert_allclose(result['qpos_unaugmented'][:2],value)
                    np.testing.assert_allclose(result['qpos'][:2,2:4],value*1.5)
                    np.testing.assert_allclose(result['qpos'][:2,5],value)
                    self.assertTrue(np.isnan(result['qpos'][2]).all())
                    np.testing.assert_allclose(camera@result['T_camera_robot_wrist'],result['T_world_robot_wrist'])
                    np.testing.assert_allclose(result['T_world_robot_wrist'],ref[f'T_world_wrist_{side}']@result['T_glove_robot'])
                    self.assertAlmostEqual(np.linalg.det(result['T_glove_robot'][:3,:3]),1)
                self.assertEqual(json.loads((output/f'{side}_trajectory.json').read_text())['side'],side)
