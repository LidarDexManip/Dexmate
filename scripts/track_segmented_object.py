#!/usr/bin/env python3
"""Fit a supplied metric object mesh to segmented stereo, with explicit quality flags."""
from pathlib import Path
import argparse,csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from wuji_teleop.demo.object_track import ObjectModel,icp
from wuji_teleop.demo.object_rgbd import surface_mesh
from wuji_teleop.demo.stream_sync import load_frame
from wuji_teleop.demo.mano_fit import draw_mesh
from wuji_teleop.demo.wrist_multisensor_review import ffmpeg_executable
from scripts.retarget_pickup_hands import digest
import subprocess


def run(session,source,sync_path,mesh_path,output,object_name='pipette_0',reference=None):
    output.mkdir(exist_ok=True,parents=True);z=dict(np.load(sync_path));mesh=trimesh.load(mesh_path,force='mesh',process=False)
    if not .02<float(np.max(mesh.extents))<.5:raise ValueError('Mesh must be supplied in metres')
    model=ObjectModel(mesh,samples=2500);ref=dict(np.load(reference)) if reference else {}
    with (source/'frame_map.csv').open() as f:frames=np.array([int(r['source_frame']) for r in csv.DictReader(f)])
    ix=np.searchsorted(z['frame'],frames);np.testing.assert_array_equal(z['frame'][ix],frames);C=z['T_world_camera'][ix];K=z['K'];n=len(frames)
    clouds=[];masks=[]
    for i,f in enumerate(frames):
        m=cv2.imread(str(source/'video_segmentation/masks'/f'frame_{i:06d}_masks'/f'{object_name}.png'),0)
        if m is None:raise ValueError(f'Missing mask frame {f}')
        _,_,d=load_frame(session,int(f),z);p,_,_=surface_mesh(d,cv2.erode(m,np.ones((3,3),np.uint8)),K,stride=2)
        clouds.append(p);masks.append(m)
    candidates=[i for i in range(min(60,n)) if len(clouds[i])>=40]
    if not candidates:raise ValueError('No supported initial object surface in the first 60 frames')
    start=max(candidates,key=lambda i:len(clouds[i]));p=clouds[start];center=np.median(p,axis=0)
    _,_,V=np.linalg.svd(p-center,full_matrices=False);axis=V[0];best=None
    for sign in [-1,1]:
        ez=axis*sign;ex=np.cross([0,0,1.],ez)
        if np.linalg.norm(ex)<1e-5:ex=np.cross([0,1.,0],ez)
        ex/=np.linalg.norm(ex);base=np.column_stack((ex,np.cross(ez,ex),ez))
        for roll in np.linspace(0,2*np.pi,12,endpoint=False):
            T=np.eye(4);T[:3,:3]=base@Rotation.from_rotvec([0,0,roll]).as_matrix();T[:3,3]=center-T[:3,:3]@model.center
            fit=icp(model,p,T,iterations=30,max_distance=(.07,.015))
            dist,_=model.tree.query((p-fit.pose[:3,3])@fit.pose[:3,:3]);cost=float(np.median(dist))
            if best is None or cost<best[0]:best=(cost,fit.pose)
    pose=np.full((n,4,4),np.nan);valid=np.zeros(n,bool);rms=np.full(n,np.nan);support=np.zeros(n);carried=np.full(n,'',dtype='U5')
    initial=C[start]@best[1];hands={s:ref[f'T_world_wrist_{s}'] for s in ('left','right') if f'T_world_wrist_{s}' in ref}
    if hands:np.testing.assert_array_equal(ref['frame'],frames)
    def pass_frames(indices):
        previous=None;current=initial.copy()
        for i in indices:
            pred=current.copy()
            if previous is not None:
                close=[(np.linalg.norm(W[previous,:3,3]-current[:3,3]),s) for s,W in hands.items() if np.isfinite(W[[i,previous]]).all()]
                if close and min(close)[0]<.18:
                    _,s=min(close);pred=hands[s][i]@np.linalg.inv(hands[s][previous])@current;carried[i]=s
            camera_pose=np.linalg.inv(C[i])@pred;p=clouds[i]
            if len(p)>=20:
                fit=icp(model,p,camera_pose,iterations=20,max_distance=(.035,.012))
                dist,_=model.tree.query((p-fit.pose[:3,3])@fit.pose[:3,:3]);fraction=float(np.mean(dist<.012))
                shift=np.linalg.norm(fit.pose[:3,3]-camera_pose[:3,3]);angle=Rotation.from_matrix(fit.pose[:3,:3]@camera_pose[:3,:3].T).magnitude()
                # Reject large frame-to-frame corrections; unsupported intervals
                # remain explicit tracker-carried predictions, not observations.
                ok=fit.inliers>=20 and fit.rms<.008 and fraction>.4 and shift<.05 and angle<np.deg2rad(35)
                rms[i]=fit.rms;support[i]=fraction
                if ok:pred=C[i]@fit.pose;valid[i]=True
            pose[i]=pred;current=pred;previous=i
            if i%200==0:print('Object tracking',i,'/',n,flush=True)
    pass_frames(range(start,n));pass_frames(range(start-1,-1,-1))
    np.savez_compressed(output/'object_pose.npz',frame=frames,t_capture=z['t_capture'][ix],T_world_object=pose,T_camera_object=np.linalg.inv(C)@pose,
        depth_fit_valid=valid,confidence=np.zeros(n,np.uint8),depth_rms_m=rms,depth_inlier_fraction=support,carried_by=carried,
        rotation_observed=np.zeros(n,bool),review_required=np.ones(n,bool))
    report=dict(object=object_name,frames=n,mesh=str(mesh_path),mesh_sha256=digest(mesh_path),mesh_extents_m=mesh.extents.tolist(),
        init_frame=int(frames[start]),depth_supported_frames=int(valid.sum()),median_supported_depth_rms_mm=float(np.median(rms[valid])*1000) if valid.any() else None,
        method='Known metric mesh; segmented stereo point-to-plane ICP; fitted hand wrist motion predicts through occlusion; large corrections rejected.',
        quality='Experimental geometric fit. Depth acceptance is not full-pose confidence. Axial roll has not been independently validated; confidence stays zero and all frames require review.',
        units='metres, recording world; T_A_B maps B-local column vectors to A')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    cmd=[ffmpeg_executable(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x480','-r','30','-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(output/'object_overlay.mp4')]
    writer=subprocess.Popen(cmd,stdin=subprocess.PIPE);samples=set(np.linspace(0,n-1,12,dtype=int));tiles=[]
    try:
        for i,f in enumerate(frames):
            image=cv2.imread(str(session/f'stereo/left/{int(f):06d}.jpg'));v=mesh.vertices@pose[i,:3,:3].T+pose[i,:3,3]
            draw_mesh(image,v,mesh.faces,np.linalg.inv(C[i]),K,(40,190,250),.4)
            label='depth supported' if valid[i] else 'prediction only'
            cv2.putText(image,f'{f} | {label} | roll unvalidated',(8,470),0,.52,(255,255,255),1)
            writer.stdin.write(image.tobytes())
            if i in samples:tiles.append(cv2.resize(image,(320,240)))
    finally:writer.stdin.close()
    if writer.wait():raise RuntimeError('Object video encoder failed')
    cv2.imwrite(str(output/'contact_sheet.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('session',type=Path)
    for name in ('source','sync','mesh','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--object',default='pipette_0');p.add_argument('--reference',type=Path);a=p.parse_args()
    run(a.session.resolve(),a.source.resolve(),a.sync.resolve(),a.mesh.resolve(),a.output.resolve(),a.object,a.reference)
