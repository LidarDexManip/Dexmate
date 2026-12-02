#!/usr/bin/env python3
"""Fit a supplied metric object mesh to segmented stereo, with explicit quality flags."""
from pathlib import Path
import argparse,csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from wuji_teleop.demo.object_track import ObjectModel,icp,FitResult
from wuji_teleop.demo.object_rgbd import surface_mesh
from wuji_teleop.demo.stream_sync import load_frame
from wuji_teleop.demo.mano_fit import draw_mesh
from wuji_teleop.demo.wrist_multisensor_review import ffmpeg_executable
from scripts.retarget_pickup_hands import digest
import subprocess


def mask_constrained_fit(model, scene, initial, mask, depth, K):
    """Penalize visible model surfaces outside the tool mask, including axial drift.

    Foreground depth may hide model surfaces. The supplied mesh is rigid; no
    shape or scale is fitted. Correspondences/visibility are refreshed outside
    each small pose solve to keep the residual smooth within that solve.
    """
    pose=initial.copy();outside=cv2.distanceTransform((mask==0).astype(np.uint8),cv2.DIST_L2,5).astype(float)
    scene=scene[::max(1,len(scene)//1200)];h,w=mask.shape
    for _ in range(3):
        local=(scene-pose[:3,3])@pose[:3,:3];dist,idx=model.tree.query(local)
        keep=dist<.035
        if keep.sum()<15:break
        q=model.points[idx[keep]];normal=model.normals[idx[keep]];observed=scene[keep]
        view=-pose[:3,3]@pose[:3,:3]
        front=np.einsum('ij,ij->i',model.normals,view-model.points)>0
        samples=model.points[front][::2];camera=samples@pose[:3,:3].T+pose[:3,3]
        uv=camera[:,:2]/np.maximum(camera[:,2:],.01)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
        inside=(camera[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1)
        z=map_coordinates(np.nan_to_num(depth,nan=0.),[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0.)
        visible=inside&((z<=0)|(z>camera[:,2]-.012));samples=samples[visible]
        base=pose.copy()
        def residual(x):
            R=Rotation.from_rotvec(x[3:]).as_matrix()@base[:3,:3];t=base[:3,3]+x[:3]
            plane=np.einsum('ij,ij->i',q@R.T+t-observed,normal@R.T)/np.sqrt(len(q))
            cam=samples@R.T+t
            uv=cam[:,:2]/np.maximum(cam[:,2:],.01)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
            silhouette=map_coordinates(outside,[uv[:,1],uv[:,0]],order=1,mode='nearest')*cam[:,2]/K[0,0]
            silhouette*=2./np.sqrt(max(1,len(samples)))
            # Weak frame-local regularization resolves poorly observed directions.
            prior=np.r_[x[:3]/.04,x[3:]/.5]*.002
            return np.r_[plane,silhouette,prior]
        fit=least_squares(residual,np.zeros(6),bounds=(np.r_[[-.04]*3,[-.5]*3],np.r_[[.04]*3,[.5]*3]),max_nfev=18,diff_step=1e-4)
        pose[:3,:3]=Rotation.from_rotvec(fit.x[3:]).as_matrix()@base[:3,:3];pose[:3,3]=base[:3,3]+fit.x[:3]
    local=(scene-pose[:3,3])@pose[:3,:3];dist,idx=model.tree.query(local);ok=dist<.012
    error=np.einsum('ij,ij->i',local[ok]-model.points[idx[ok]],model.normals[idx[ok]])
    return FitResult(pose,int(ok.sum()),float(np.sqrt(np.mean(error**2))) if len(error) else np.inf,0)


def silhouette_error(model, pose, mask, depth, K):
    outside=cv2.distanceTransform((mask==0).astype(np.uint8),cv2.DIST_L2,5)
    view=-pose[:3,3]@pose[:3,:3]
    front=np.einsum('ij,ij->i',model.normals,view-model.points)>0
    camera=model.points[front]@pose[:3,:3].T+pose[:3,3]
    uv=camera[:,:2]/np.maximum(camera[:,2:],.01)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
    h,w=mask.shape;inside=(camera[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1)
    z=map_coordinates(np.nan_to_num(depth,nan=0.),[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0.)
    visible=inside&((z<=0)|(z>camera[:,2]-.012))
    if visible.sum()<10:return np.inf
    error=map_coordinates(outside,[uv[visible,1],uv[visible,0]],order=1,mode='nearest')*camera[visible,2]/K[0,0]
    return float(np.minimum(error,.03).mean())


def initialize_pose(model, scene, mask, depth, K):
    """Reacquire from image/depth support when a previous pose is stale."""
    center=np.median(scene,axis=0);_,_,V=np.linalg.svd(scene-center,full_matrices=False);axis=V[0];candidates=[]
    def score(T):
        distance,_=model.tree.query((scene-T[:3,3])@T[:3,:3])
        return float(np.median(distance))+2*silhouette_error(model,T,mask,depth,K)
    for sign in [-1,1]:
        ez=axis*sign;ex=np.cross([0,0,1.],ez)
        if np.linalg.norm(ex)<1e-5:ex=np.cross([0,1.,0],ez)
        ex/=np.linalg.norm(ex);base=np.column_stack((ex,np.cross(ez,ex),ez))
        for roll in np.linspace(0,2*np.pi,12,endpoint=False):
            T=np.eye(4);T[:3,:3]=base@Rotation.from_rotvec([0,0,roll]).as_matrix();T[:3,3]=center-T[:3,:3]@model.center
            fit=icp(model,scene,T,iterations=30,max_distance=(.07,.015));candidates.append((score(fit.pose),fit.pose))
    fitted=[mask_constrained_fit(model,scene,T,mask,depth,K) for _,T in sorted(candidates,key=lambda c:c[0])[:3]]
    return min(fitted,key=lambda f:score(f.pose))


def run(session,source,sync_path,mesh_path,output,object_name='pipette_0',reference=None):
    output.mkdir(exist_ok=True,parents=True);z=dict(np.load(sync_path));mesh=trimesh.load(mesh_path,force='mesh',process=False)
    if not .02<float(np.max(mesh.extents))<.5:raise ValueError('Mesh must be supplied in metres')
    model=ObjectModel(mesh,samples=2500);ref=dict(np.load(reference)) if reference else {}
    with (source/'frame_map.csv').open() as f:frames=np.array([int(r['source_frame']) for r in csv.DictReader(f)])
    ix=np.searchsorted(z['frame'],frames);np.testing.assert_array_equal(z['frame'][ix],frames);C=z['T_world_camera'][ix];K=z['K'];n=len(frames)
    clouds=[];masks=[];depths=[]
    for i,f in enumerate(frames):
        m=cv2.imread(str(source/'video_segmentation/masks'/f'frame_{i:06d}_masks'/f'{object_name}.png'),0)
        if m is None:raise ValueError(f'Missing mask frame {f}')
        _,_,d=load_frame(session,int(f),z);p,_,_=surface_mesh(d,cv2.erode(m,np.ones((3,3),np.uint8)),K,stride=2)
        clouds.append(p);masks.append(m);depths.append(d)
    candidates=[i for i in range(min(60,n)) if len(clouds[i])>=40]
    if not candidates:raise ValueError('No supported initial object surface in the first 60 frames')
    start=max(candidates,key=lambda i:len(clouds[i]))
    pose=np.full((n,4,4),np.nan);valid=np.zeros(n,bool);rms=np.full(n,np.nan);support=np.zeros(n);carried=np.full(n,'',dtype='U5')
    reacquired=np.zeros(n,bool);silhouette=np.full(n,np.nan)
    first_fit=initialize_pose(model,clouds[start],masks[start],depths[start],K)
    initial=C[start]@first_fit.pose;hands={s:ref[f'T_world_wrist_{s}'] for s in ('left','right') if f'T_world_wrist_{s}' in ref}
    if hands:np.testing.assert_array_equal(ref['frame'],frames)
    def pass_frames(indices):
        previous=None;current=initial.copy();lost=0
        for i in indices:
            pred=current.copy()
            # Reliable visible geometry tracks motion directly. Wrist propagation
            # is a fallback only when the object has almost no stereo support.
            if previous is not None and len(clouds[i])<40:
                close=[(np.linalg.norm(W[previous,:3,3]-current[:3,3]),s) for s,W in hands.items() if np.isfinite(W[[i,previous]]).all()]
                if close and min(close)[0]<.18:
                    _,s=min(close);pred=hands[s][i]@np.linalg.inv(hands[s][previous])@current;carried[i]=s
            camera_pose=np.linalg.inv(C[i])@pred;p=clouds[i]
            if len(p)>=20:
                fit=mask_constrained_fit(model,p,camera_pose,masks[i],depths[i],K)
                dist,_=model.tree.query((p-fit.pose[:3,3])@fit.pose[:3,:3]);fraction=float(np.mean(dist<.012))
                shift=np.linalg.norm(fit.pose[:3,3]-camera_pose[:3,3]);angle=Rotation.from_matrix(fit.pose[:3,:3]@camera_pose[:3,:3].T).magnitude()
                # Reject large frame-to-frame corrections; unsupported intervals
                # remain explicit tracker-carried predictions, not observations.
                image_error=silhouette_error(model,fit.pose,masks[i],depths[i],K)
                ok=fit.inliers>=20 and fit.rms<.008 and fraction>.4 and image_error<.006 and shift<.05 and angle<np.deg2rad(35)
                if not ok and lost>=10 and lost%10==0 and len(p)>=60:
                    recovery=initialize_pose(model,p,masks[i],depths[i],K)
                    dist,_=model.tree.query((p-recovery.pose[:3,3])@recovery.pose[:3,:3]);recovery_fraction=float(np.mean(dist<.012))
                    recovery_image=silhouette_error(model,recovery.pose,masks[i],depths[i],K)
                    if recovery.inliers>=40 and recovery.rms<.006 and recovery_fraction>.6 and recovery_image<.004:
                        fit=recovery;fraction=recovery_fraction;image_error=recovery_image;ok=True;reacquired[i]=True
                silhouette[i]=image_error
                rms[i]=fit.rms;support[i]=fraction
                if ok:pred=C[i]@fit.pose;valid[i]=True
            lost=0 if valid[i] else lost+1
            pose[i]=pred;current=pred;previous=i
            if i%200==0:print('Object tracking',i,'/',n,flush=True)
    pass_frames(range(start,n));pass_frames(range(start-1,-1,-1))
    np.savez_compressed(output/'object_pose.npz',frame=frames,t_capture=z['t_capture'][ix],T_world_object=pose,T_camera_object=np.linalg.inv(C)@pose,
        depth_fit_valid=valid,confidence=np.zeros(n,np.uint8),depth_rms_m=rms,depth_inlier_fraction=support,carried_by=carried,
        reacquired=reacquired,visible_silhouette_error_m=silhouette,
        rotation_observed=np.zeros(n,bool),review_required=np.ones(n,bool))
    report=dict(object=object_name,frames=n,mesh=str(mesh_path),mesh_sha256=digest(mesh_path),mesh_extents_m=mesh.extents.tolist(),
        init_frame=int(frames[start]),depth_supported_frames=int(valid.sum()),median_supported_depth_rms_mm=float(np.median(rms[valid])*1000) if valid.any() else None,
        reacquired_source_frames=frames[reacquired].tolist(),
        method='Known metric mesh; multiple PCA/roll initializations ranked by depth and visible silhouette; segmented point-to-plane/silhouette alignment; hand motion predicts with sparse depth. After ten unsupported frames, periodic mask/depth reacquisition may replace a stale pose; reacquired frames are explicitly flagged.',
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
