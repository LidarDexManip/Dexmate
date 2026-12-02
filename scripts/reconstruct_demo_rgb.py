#!/usr/bin/env python3
"""Reusable, offline SAM3-mask -> Do-As-I-Do HaWoR camera-space adapter.

Writes only into --output. External repositories, weights and environments
remain read-only. Prompts are saved in source-image coordinates. SAM3 is run
in overlapping chunks to bound memory, with interior mask points transferring
the same identities between chunks. HaWoR infill is exported but separately
labelled so it is never treated as an image measurement by wrist fusion.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from contextlib import contextmanager
import numpy as np
import cv2


@contextmanager
def gpu_slot():
    """Serialize offline inference across batch runners on this machine."""
    import fcntl
    with open('/tmp/dexmate-demo-reconstruction-gpu.lock','a') as lock:
        print('Waiting for reconstruction GPU slot',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        print('Acquired reconstruction GPU slot',flush=True)
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def prepare(session, output, end_frame=None):
    output.mkdir(parents=True,exist_ok=True)
    events={row['label']:row['t'] for row in map(json.loads,(session/'pc/events.jsonl').read_text().splitlines())}
    with (session/'stereo/frames.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    if end_frame is not None and end_frame not in {int(r['frame']) for r in rows}:
        raise ValueError('End frame is not in the source recording')
    selected=[r for r in rows if int(r['packet_utc_ns'])/1e9>=events['demo_start']
              and (end_frame is None or int(r['frame'])<=end_frame)]
    if not selected:raise ValueError('No demonstration frames')
    manifest=dict(source_session=str(session),source_first_frame=int(selected[0]['frame']),source_last_frame=int(selected[-1]['frame']),
                  frame_count=len(selected),video_fps=30,K=json.loads((session/'stereo/meta.json').read_text())['K_left_nominal'],
                  selection='Entire demonstration from demo_start; calibration excluded' if end_frame is None else
                  f'Demonstration from demo_start through original frame {end_frame} inclusive; later frames excluded')
    manifest_path=output/'input_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
        raise ValueError('Prepared output has different source frames; use a new output directory')
    frames=output/'all_frames';frames.mkdir(exist_ok=True)
    with (output/'frame_map.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['clip_frame','source_frame','packet_utc_ns','source_elapsed_s','clip_time_s'])
        writer.writeheader()
        for i,row in enumerate(selected):
            frame=int(row['frame']);src=session/'stereo/left'/f'{frame:06d}.jpg'
            im=cv2.imread(str(src))
            if im is None:raise ValueError(f'Missing source image {src}')
            dest=frames/f'{i:06d}.png'
            if not dest.exists():cv2.imwrite(str(dest),im)
            writer.writerow(dict(clip_frame=i,source_frame=frame,packet_utc_ns=row['packet_utc_ns'],
                                 source_elapsed_s=(int(row['packet_utc_ns'])-int(rows[0]['packet_utc_ns']))/1e9,clip_time_s=i/30))
    (output/'input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    seq=output/'hawor_sam3_boxes';seq.mkdir(exist_ok=True)
    if not (seq/'extracted_images').exists():(seq/'extracted_images').symlink_to(frames,target_is_directory=True)
    print(json.dumps(manifest,indent=2),flush=True)


def interior_points(mask, count=3):
    """Well-spaced, interior positive prompts, avoiding thin/uncertain boundaries."""
    distance=cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)
    points=[]
    for _ in range(count):
        y,x=np.unravel_index(np.argmax(distance),distance.shape)
        if distance[y,x]<2:break
        points.append([int(x),int(y)])
        cv2.circle(distance,(int(x),int(y)),20,0,-1)
    return points


def chunk_override(config, manifest, start, end):
    """Explicit reappearance prompts may omit a hand that is out of view."""
    override = config.get('chunk_prompts', {}).get(str(start))
    if override is None:
        return None
    anchor = int(override['source_frame']) - manifest['source_first_frame']
    if not start <= anchor < end:
        raise ValueError(f'Prompt frame is outside chunk {start}:{end}')
    objects = {int(k): v for k, v in override['objects'].items()}
    registered = {int(k): v for k, v in config['objects'].items()}
    if not objects or not set(objects) <= set(registered):
        raise ValueError('Chunk prompt contains an unregistered object')
    for oid, prompt in objects.items():
        if prompt['name'] != registered[oid]['name']:
            raise ValueError('Chunk prompt changes object identity')
    return anchor, objects


def segment(output, external, prompts_file, chunk_size=800, overlap=80, resume=False):
    import functools
    import importlib
    import gc
    sys.path.insert(0,str(external/'reconstruction/modules/sam3'))
    import torch
    torch.set_num_threads(4)
    cc=importlib.import_module('sam3.perflib.connected_components')
    cc.connected_components=cc.connected_components_cpu
    from sam3.model.sam3_video_inference import Sam3VideoInference
    original=Sam3VideoInference.init_state
    @functools.wraps(original)
    def cpu_images(self,*args,**kwargs):
        kwargs['offload_video_to_cpu']=True
        return original(self,*args,**kwargs)
    Sam3VideoInference.init_state=cpu_images
    from sam3.model_builder import build_sam3_video_predictor
    manifest=json.loads((output/'input_manifest.json').read_text());n=manifest['frame_count']
    config=json.loads(prompts_file.read_text());first_prompt=config['source_frame']-manifest['source_first_frame']
    if not 0<=first_prompt<min(chunk_size,n):raise ValueError('Initial prompt must be in first chunk')
    prompts={int(k):v for k,v in config['objects'].items()}
    # Four identities (two gloves, tube and cap) retain more tracker memory
    # than fits comfortably on a 16-GB GPU for an 800-frame chunk. Use the
    # upstream CPU-state option; computation and prompt identities are unchanged.
    offload_state = sum(1 in p['labels'] for p in prompts.values()) > 2
    if offload_state:
        from sam3.model.sam3_tracking_predictor import Sam3TrackerPredictor
        tracker_init = Sam3TrackerPredictor.init_state
        @functools.wraps(tracker_init)
        def cpu_tracker_state(self, *args, **kwargs):
            kwargs['offload_state_to_cpu'] = True
            return tracker_init(self, *args, **kwargs)
        Sam3TrackerPredictor.init_state = cpu_tracker_state
        print('SAM3: keeping multi-object tracker history in CPU memory', flush=True)
    active=config.get('active_sides',['left','right'])
    if not active or not set(active)<={'left','right'}:raise ValueError('Invalid active_sides')
    required=[1 if side=='left' else 2 for side in active]
    for start in range(0,n,chunk_size-overlap):
        chunk_override(config,manifest,start,min(n,start+chunk_size))
    signature=hashlib.sha256(json.dumps(dict(config=config,manifest=manifest,chunk_size=chunk_size,
        overlap=overlap,frame_map=(output/'frame_map.csv').read_text()),sort_keys=True).encode()).hexdigest()
    progress_path=output/'sam3_progress.json';score_path=output/'hawor_sam3_boxes/sam3_scores.npz'
    scores=np.zeros((max(prompts),n));chunk_report=[]
    if progress_path.exists():
        if not resume:raise ValueError('SAM3 progress exists; use --resume or a new output directory')
        saved=json.loads(progress_path.read_text())
        if saved['signature']!=signature:raise ValueError('SAM3 checkpoint has different inputs or prompts')
        scores=np.load(score_path)['scores'];chunk_report=saved['chunks']
        for chunk in chunk_report:
            for i in range(chunk['start'],chunk['end']):
                for p in prompts.values():
                    if not (output/'video_segmentation/masks'/f'frame_{i:06d}_masks'/f'{p["name"]}.png').exists():
                        raise ValueError(f'SAM3 checkpoint is missing frame {i}')
    (output/'sam3_hand_prompts.json').write_text(json.dumps(config,indent=2)+'\n')
    maskroot=output/'video_segmentation/masks';maskroot.mkdir(parents=True,exist_ok=True)
    completed={chunk['start'] for chunk in chunk_report}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        predictor=build_sam3_video_predictor()
        for start in range(0,n,chunk_size-overlap):
            if start in completed:continue
            end=min(n,start+chunk_size);folder=output/'sam3_chunks'/f'{start:06d}_{end:06d}'
            folder.mkdir(parents=True,exist_ok=True)
            for i in range(start,end):
                dest=folder/f'{i-start:06d}.png'
                if not dest.exists():dest.symlink_to(output/'all_frames'/f'{i:06d}.png')
            current=prompts;anchor=first_prompt
            override=chunk_override(config,manifest,start,end)
            if override is not None:
                anchor,current=override
            elif start:
                # Select the strongest shared frame for transferring both hands.
                candidates=range(start,min(start+overlap,end))
                best=None
                for i in candidates:
                    masks={oid:cv2.imread(str(maskroot/f'frame_{i:06d}_masks'/f'{p["name"]}.png'),0) for oid,p in prompts.items()}
                    quality=min(np.count_nonzero(masks[oid]) if masks[oid] is not None else 0 for oid in required)
                    if best is None or quality>best[0]:best=(quality,i,masks)
                _,anchor,masks=best
                current={}
                for oid,p in prompts.items():
                    positive=interior_points(masks[oid]) if masks[oid] is not None else []
                    if not positive:continue
                    negative=[]
                    for other in prompts:
                        if other!=oid and masks[other] is not None:negative+=interior_points(masks[other],1)
                    current[oid]=dict(p,points=positive+negative,labels=[1]*len(positive)+[0]*len(negative))
                if not all(oid in current for oid in required):
                    raise ValueError(f'Cannot safely transfer hand identity at chunk {start}; inspect masks and add a new prompt')
            print(f'SAM3 chunk {start}:{end}; prompt {anchor}',flush=True)
            sid=predictor.handle_request(dict(type='start_session',resource_path=str(folder)))['session_id']
            for oid,p in current.items():
                if not p['points']:
                    continue
                predictor.handle_request(dict(type='add_prompt',session_id=sid,frame_index=anchor-start,
                    points=torch.tensor(p['points'],dtype=torch.float32)/torch.tensor([640,480]),
                    point_labels=torch.tensor(p['labels'],dtype=torch.int32),obj_id=oid))
            for response in predictor.handle_stream_request(dict(type='propagate_in_video',session_id=sid,propagation_direction='both')):
                i=start+int(response['frame_index']);out=response['outputs']
                # Keep the first half of each overlap from the previous chunk.
                if start and i<start+overlap//2:continue
                dest=maskroot/f'frame_{i:06d}_masks';dest.mkdir(exist_ok=True)
                for oid,p in prompts.items():
                    found=np.flatnonzero(np.asarray(out['out_obj_ids'])==oid)
                    mask=np.asarray(out['out_binary_masks'][found[0]],np.uint8) if len(found) else np.zeros((480,640),np.uint8)
                    cv2.imwrite(str(dest/f'{p["name"]}.png'),mask*255)
                    scores[oid-1,i]=float(out['out_probs'][found[0]]) if len(found) else 0
                if i%100==0:print('SAM3 saved',i,flush=True)
            predictor.handle_request(dict(type='close_session',session_id=sid))
            gc.collect();torch.cuda.empty_cache()
            chunk_report.append(dict(start=start,end=end,anchor=anchor,prompts=current))
            np.savez_compressed(score_path.with_suffix('.tmp.npz'),scores=scores)
            score_path.with_suffix('.tmp.npz').replace(score_path)
            progress_path.with_suffix('.tmp').write_text(json.dumps(dict(signature=signature,chunks=chunk_report),indent=2)+'\n')
            progress_path.with_suffix('.tmp').replace(progress_path)
            if end==n:break
        predictor.shutdown()
    seq=output/'hawor_sam3_boxes';tracks={0:[],1:[]}
    for i in range(n):
        for side,oid in [('left',1),('right',2)]:
            mask=cv2.imread(str(maskroot/f'frame_{i:06d}_masks'/f'{side}_hand_0.png'),0)
            yy,xx=np.nonzero(mask)
            if len(xx)<1000 or np.ptp(xx)<30 or np.ptp(yy)<30:continue
            tracks[oid-1].append(dict(frame=i,det=True,det_box=np.array([[xx.min(),yy.min(),xx.max()+1,yy.max()+1,scores[oid-1,i]]],np.float32),det_handedness=np.array([oid-1],np.float32)))
    path=seq/f'tracks_0_{n}';path.mkdir(exist_ok=True)
    np.save(path/'model_tracks.npy',tracks);np.save(path/'model_boxes.npy',np.empty(0,dtype=object))
    np.savez_compressed(seq/'sam3_scores.npz',scores=scores)
    report=dict(source='SAM3 prompted RGB masks; no glove pose telemetry',counts={s:len(tracks[j]) for j,s in enumerate(['left','right'])},frame_count=n,chunks=chunk_report,tracker_state_offloaded_to_cpu=offload_state)
    (seq/'box_source.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['counts']),flush=True)


def local_camera_adapter(runtime, external):
    """Copy the pinned adapter locally, handling an entirely absent hand.

    The upstream bimanual infiller needs observations of both hands. Skip it
    for single-hand clips; missing observations stay invalid and wrist fusion
    propagates tracker motion. External code and checkpoints remain untouched.
    """
    paths={name:external/'local'/name for name in ('run_hawor_camera.py','hawor_video_camera.py')}
    texts={name:path.read_text() for name,path in paths.items()}
    replacements={
        'run_hawor_camera.py':[("ROOT = Path(__file__).resolve().parents[1]",f"ROOT = Path({str(external)!r})")],
        'hawor_video_camera.py':[
            ('        trk = tracks[idx]\n','        trk = tracks[idx]\n        if not any(row[\'det\'] for row in trk):\n            continue\n'),
            ('    for k, idx in enumerate([1, 0]):','    for k, idx in enumerate([1, 0] if pred_valid.any(axis=1).all() else []):')]}
    provenance={}
    for name,changes in replacements.items():
        code=texts[name]
        for old,new in changes:
            if code.count(old)!=1:raise ValueError(f'Unsupported external adapter version: {name}')
            code=code.replace(old,new)
        compile(code,str(runtime/name),'exec');(runtime/name).write_text(code)
        provenance[name]=dict(source=str(paths[name]),source_sha256=hashlib.sha256(texts[name].encode()).hexdigest(),
                              local_sha256=hashlib.sha256(code.encode()).hexdigest())
    (runtime/'adapter_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return runtime/'run_hawor_camera.py'


def reconstruct(output,external):
    # A private working directory supplies upstream relative asset paths without
    # modifying either the external checkout or its runtime directory.
    runtime=output/'hawor_runtime';runtime.mkdir(exist_ok=True)
    for name in ('_DATA','weights'):
        dest=runtime/name
        if not dest.exists():dest.symlink_to(external/'local/hawor_runtime'/name,target_is_directory=True)
    n=json.loads((output/'input_manifest.json').read_text())['frame_count']
    seq=output/'hawor_sam3_boxes'
    if not (seq/f'tracks_0_{n}/model_boxes.npy').exists():raise ValueError('SAM3 boxes required; never run fallback detector')
    focal=json.loads((output/'input_manifest.json').read_text())['K'][0][0]
    adapter=local_camera_adapter(runtime,external)
    subprocess.run([str(external/'local/hawor-venv/bin/python'),'-u',str(adapter),
                    '--video_path',str(seq/'extracted_images'),'--vis_mode','cam','--img_focal',str(focal),'--static_camera'],cwd=runtime,check=True)
    support(output)


def reviewed_exclusions(config, source_frames):
    excluded=np.zeros((2,len(source_frames)),bool)
    for row in config.get('intervals',[]):
        if row['side'] not in ('left','right'):
            raise ValueError('Unknown side in reviewed exclusion')
        first,last=row['source_first_frame'],row['source_last_frame']
        if first>last or first<source_frames[0] or last>source_frames[-1]:
            raise ValueError('Reviewed exclusion is outside source frames')
        excluded[('left','right').index(row['side'])] |= (source_frames>=first)&(source_frames<=last)
    return excluded


def support(output):
    import joblib
    seq=output/'hawor_sam3_boxes';n=json.loads((output/'input_manifest.json').read_text())['frame_count']
    tracks=np.load(seq/f'tracks_0_{n}/model_tracks.npy',allow_pickle=True).item()
    chunks=joblib.load(seq/f'tracks_0_{n}/frame_chunks_all.npy');detected=np.zeros((2,n),bool);estimated=detected.copy()
    for side in (0,1):
        for row in tracks[side]:detected[side,row['frame']]=row['det']
        for ck in chunks[side]:estimated[side,ck]=True
    rows=list(csv.DictReader((output/'frame_map.csv').open()));source_frames=np.array([int(r['source_frame']) for r in rows])
    review_path=output/'review_exclusions.json';excluded=np.zeros_like(detected)
    if review_path.exists():
        raw_tracks=seq/f'tracks_0_{n}/model_tracks.before_review.npy'
        if not raw_tracks.exists():shutil.copy2(seq/f'tracks_0_{n}/model_tracks.npy',raw_tracks)
        excluded=reviewed_exclusions(json.loads(review_path.read_text()),source_frames)
        for side,i in [('left',0),('right',1)]:
            for frame in np.flatnonzero(excluded[i]):
                relative=Path(f'frame_{frame:06d}_masks')/f'{side}_hand_0.png'
                mask=output/'video_segmentation/masks'/relative
                backup=output/'video_segmentation/raw_review_excluded_masks'/relative
                backup.parent.mkdir(parents=True,exist_ok=True)
                if not backup.exists():shutil.copy2(mask,backup)
                if not cv2.imwrite(str(mask),np.zeros((480,640),np.uint8)):
                    raise IOError(f'Cannot write reviewed mask {mask}')
        detected &= ~excluded;estimated &= ~excluded
    np.savez_compressed(seq/'observation_support.npz',detected=detected,estimated=estimated,
                        review_excluded=excluded,source_frames=source_frames,side_names=['left','right'])
    mesh=np.load(seq/'all_hand_meshes.npz')
    result={side:dict(detected=int(detected[i].sum()),image_estimated=int(estimated[i].sum()),
                     review_excluded=int(excluded[i].sum()),valid=int(mesh[f'{side}_valid'].sum())) for i,side in enumerate(['left','right'])}
    (output/'rgb_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','segment','hawor','support']);p.add_argument('session',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--external',type=Path,default=Path.home()/'do-as-i-do')
    p.add_argument('--prompts',type=Path);p.add_argument('--resume',action='store_true')
    p.add_argument('--end-frame',type=int,help='Inclusive original frame cutoff for prepare; raw recording is preserved')
    a=p.parse_args()
    a.session=a.session.resolve();a.output=a.output.resolve();a.external=a.external.resolve()
    cache=a.output/'runtime_cache';cache.mkdir(parents=True,exist_ok=True)
    for name in ('MPLCONFIGDIR','YOLO_CONFIG_DIR','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):
        path=cache/name.lower();path.mkdir(exist_ok=True);os.environ[name]=str(path)
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    if a.stage=='prepare':prepare(a.session,a.output,a.end_frame)
    elif a.stage=='segment':
        with gpu_slot():segment(a.output,a.external,a.prompts,resume=a.resume)
    elif a.stage=='hawor':
        with gpu_slot():reconstruct(a.output,a.external)
    else:support(a.output)


if __name__=='__main__':main()
