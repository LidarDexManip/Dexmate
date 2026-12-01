"""Frame provenance and identity prompts for the external RGB adapter."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np

spec=importlib.util.spec_from_file_location('demo_rgb_adapter',Path(__file__).resolve().parents[1]/'scripts/reconstruct_demo_rgb.py')
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)


class RGBAdapterTests(unittest.TestCase):
    def test_private_adapter_skips_absent_hand_and_unsupported_bimanual_infill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);external=root/'external';runtime=root/'runtime'
            (external/'local').mkdir(parents=True);runtime.mkdir()
            (external/'local/run_hawor_camera.py').write_text('from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n')
            code="""import numpy as np
def tracked_hands(tracks):
    found=[]
    for idx in tracks:
        trk = tracks[idx]
        valid=np.array([t['det'] for t in trk])
        found.append(np.concatenate([t['det_handedness'] for t in trk])[valid])
    return found
def infill_hands(pred_valid):
    called=[]
    for k, idx in enumerate([1, 0]):
        called.append(idx)
    return called
"""
            src=external/'local/hawor_video_camera.py';src.write_text(code)
            adapter.local_camera_adapter(runtime,external)
            namespace={};exec((runtime/'hawor_video_camera.py').read_text(),namespace)
            tracks={0:[],1:[dict(det=True,det_handedness=[1])]}
            hands=namespace['tracked_hands'](tracks)
            self.assertEqual(len(hands),1);np.testing.assert_array_equal(hands[0],[1])
            self.assertEqual(namespace['infill_hands'](np.array([[False,False],[True,True]])),[])
            self.assertEqual(namespace['infill_hands'](np.ones((2,2),bool)),[1,0])
            self.assertEqual(src.read_text(),code)
            self.assertTrue((runtime/'adapter_provenance.json').exists())

    def test_reviewed_absence_preserves_other_hand_and_frame_boundaries(self):
        config=dict(intervals=[dict(side='left',source_first_frame=102,source_last_frame=104)])
        excluded=adapter.reviewed_exclusions(config,np.arange(100,108))
        np.testing.assert_array_equal(np.flatnonzero(excluded[0]),[2,3,4])
        self.assertFalse(excluded[1].any())
        config['intervals'][0]['source_last_frame']=108
        with self.assertRaisesRegex(ValueError,'outside source'):
            adapter.reviewed_exclusions(config,np.arange(100,108))

    def test_reappearance_prompt_can_omit_absent_hand_without_reassigning_identity(self):
        config=dict(objects={'1':dict(name='left_hand_0'),'2':dict(name='right_hand_0')},
                    chunk_prompts={'720':dict(source_frame=1400,objects={'1':dict(name='left_hand_0')})})
        manifest=dict(source_first_frame=576)
        anchor,objects=adapter.chunk_override(config,manifest,720,1520)
        self.assertEqual(anchor,824)
        self.assertEqual(set(objects),{1})
        self.assertIsNone(adapter.chunk_override(config,manifest,0,800))
        config['chunk_prompts']['720']['source_frame']=1000
        with self.assertRaisesRegex(ValueError,'outside chunk'):
            adapter.chunk_override(config,manifest,720,1520)
        config['chunk_prompts']['720']['source_frame']=1400
        config['chunk_prompts']['720']['objects']={'1':dict(name='right_hand_0')}
        with self.assertRaisesRegex(ValueError,'changes object identity'):
            adapter.chunk_override(config,manifest,720,1520)
        config['chunk_prompts']['720']['objects']={'3':dict(name='tool_0')}
        with self.assertRaisesRegex(ValueError,'unregistered'):
            adapter.chunk_override(config,manifest,720,1520)

    def test_interior_points_stay_in_correct_instance(self):
        mask=np.zeros((100,150),np.uint8);mask[15:85,30:120]=255;mask[30:60,70:80]=0
        points=adapter.interior_points(mask)
        self.assertEqual(len(points),3)
        for x,y in points:self.assertGreater(mask[y,x],0)
        self.assertEqual(adapter.interior_points(np.zeros_like(mask)),[])

    def test_prepare_keeps_original_frame_ids_and_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);session=root/'episode';(session/'pc').mkdir(parents=True);(session/'stereo/left').mkdir(parents=True)
            (session/'pc/events.jsonl').write_text(json.dumps(dict(label='demo_start',t=100.05))+'\n')
            (session/'stereo/meta.json').write_text(json.dumps(dict(K_left_nominal=np.eye(3).tolist())))
            with (session/'stereo/frames.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=['frame','packet_utc_ns']);w.writeheader()
                for frame,t in [(17,100.),(18,100.04),(19,100.08),(20,100.12)]:
                    w.writerow(dict(frame=frame,packet_utc_ns=int(t*1e9)))
                    cv2.imwrite(str(session/'stereo/left'/f'{frame:06d}.jpg'),np.full((16,20,3),frame,np.uint8))
            out=root/'analysis';adapter.prepare(session,out)
            rows=list(csv.DictReader((out/'frame_map.csv').open()))
            self.assertEqual([int(r['source_frame']) for r in rows],[19,20])
            self.assertEqual([int(r['clip_frame']) for r in rows],[0,1])
            self.assertEqual(int(rows[0]['packet_utc_ns']),100080000000)
            self.assertEqual((out/'hawor_sam3_boxes/extracted_images').resolve(),out/'all_frames')
            clipped=root/'clipped';adapter.prepare(session,clipped,end_frame=19)
            selected=list(csv.DictReader((clipped/'frame_map.csv').open()))
            self.assertEqual([int(r['source_frame']) for r in selected],[19])
            self.assertEqual(len(list((clipped/'all_frames').glob('*.png'))),1)
            with self.assertRaisesRegex(ValueError,'different source frames'):
                adapter.prepare(session,clipped,end_frame=20)
            with self.assertRaisesRegex(ValueError,'not in the source'):
                adapter.prepare(session,root/'absent',end_frame=99)


if __name__=='__main__':unittest.main()
