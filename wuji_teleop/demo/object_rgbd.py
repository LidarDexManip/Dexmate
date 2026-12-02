"""Reconstruct visible segmented object surfaces from recorded metric stereo.

This is an observation-only reconstruction, not generative shape completion.
Transparent or occluded surfaces remain uncertain. Surface-centre trajectories
are camera-visible centroids, not object origins or validated six-DoF poses.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from .stream_sync import load_frame


def surface_mesh(depth, mask, K, *, stride=2, near=.10, far=1.5, max_edge_m=.012):
    """Triangulate only supported neighboring pixels; never bridge depth holes."""
    d=np.asarray(depth)[::stride,::stride];m=np.asarray(mask)[::stride,::stride]>0
    h,w=d.shape;v,u=np.indices(d.shape);u=u*stride;v=v*stride
    good=m&np.isfinite(d)&(d>near)&(d<far)
    xyz=np.stack(((u-K[0,2])*d/K[0,0],(v-K[1,2])*d/K[1,1],d),axis=-1)
    ids=np.full((h,w),-1,int);ids[good]=np.arange(good.sum());points=xyz[good]
    candidates=np.concatenate((np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1]],axis=-1).reshape(-1,3),
                               np.stack([ids[1:,1:],ids[1:,:-1],ids[:-1,1:]],axis=-1).reshape(-1,3)))
    triangles=candidates[np.all(candidates>=0,axis=1)]
    if len(triangles):
        p=points[triangles];edges=np.stack([np.linalg.norm(p[:,0]-p[:,1],axis=1),np.linalg.norm(p[:,0]-p[:,2],axis=1),np.linalg.norm(p[:,1]-p[:,2],axis=1)],axis=1)
        triangles=triangles[(edges<=max_edge_m).all(axis=1)]
    return points,triangles,np.column_stack((v[good],u[good]))


def save_ply(path,points,faces,colors):
    with Path(path).open('w') as f:
        f.write('ply\nformat ascii 1.0\ncomment visible RGB-D surface only; metres\n')
        f.write(f'element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write(f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        for p,c in zip(points,colors):f.write(' '.join([*(f'{x:.8f}' for x in p),*(str(int(x)) for x in c)])+'\n')
        for face in faces:f.write('3 '+' '.join(map(str,face))+'\n')


def run(session,source,sync_path,output):
    session=Path(session).resolve();source=Path(source).resolve();output=Path(output).resolve();output.mkdir(exist_ok=True,parents=True)
    with (source/'frame_map.csv').open() as f:rows=list(csv.DictReader(f))
    frames=np.array([int(r['source_frame']) for r in rows]);z=dict(np.load(sync_path,allow_pickle=False))
    ix=np.searchsorted(z['frame'],frames);np.testing.assert_array_equal(z['frame'][ix],frames)
    camera=z['T_world_camera'][ix];times=z['t_capture'][ix];K=z['K'];n=len(frames)
    config=json.loads((source/'prompts_input.json').read_text())
    prompt_frame=int(config['source_frame'])
    objects=[p['name'] for p in config['objects'].values() if 'hand' not in p['name']]
    reports={};contact=[]
    for name in objects:
        center=np.full((n,3),np.nan);center_world=center.copy();extent=center.copy();pixels=np.zeros(n,int);count=np.zeros(n,int)
        valid=np.zeros(n,bool);best=None;best_score=(-1,-1);previews={}
        samples=set(np.linspace(0,n-1,8,dtype=int));out=output/name;out.mkdir(exist_ok=True)
        for i,frame in enumerate(frames):
            mask=cv2.imread(str(source/'video_segmentation/masks'/f'frame_{i:06d}_masks'/f'{name}.png'),0)
            if mask is None:raise ValueError(f'Missing object mask {name} frame {frame}')
            pixels[i]=int(np.count_nonzero(mask));rgb,_,depth=load_frame(session,int(frame),z)
            if depth is None:continue
            interior=cv2.erode(mask,np.ones((3,3),np.uint8));points,faces,uv=surface_mesh(depth,interior,K)
            count[i]=len(points)
            if len(points)>=12:
                median=np.median(points,axis=0);distance=np.linalg.norm(points-median,axis=1)
                band=distance<=max(.015,float(np.percentile(distance,90)));clean=points[band]
                center[i]=np.median(clean,axis=0);extent[i]=np.ptp(clean,axis=0)
                center_world[i]=camera[i,:3,:3]@center[i]+camera[i,:3,3]
                valid[i]=np.isfinite(center_world[i]).all()
                # Prefer the image-reviewed prompt neighborhood. Taking the
                # largest mask over the whole clip can select a confused rack
                # or background after an object disappears behind a glove.
                score=(int(abs(int(frame)-prompt_frame)<=15),len(faces))
                if score[0] and score>best_score:
                    best_score=score;best=(i,points.copy(),faces.copy(),uv.copy(),rgb.copy())
            if i in samples:
                overlay=rgb.copy();overlay[mask>0]=(overlay[mask>0]*.45+np.array([40,170,240])*.55).astype(np.uint8)
                for v,u in uv[::max(1,len(uv)//500)]:cv2.circle(overlay,(int(u),int(v)),1,(80,255,80),-1)
                cv2.putText(overlay,f'{name} | frame {frame} | visible depth {len(points)}',(8,22),0,.48,(255,255,255),1)
                previews[i]=overlay
            if i%300==0:print(name,i,'/',n,flush=True)
        # No orientation is fabricated from a symmetric cap or transparent tube.
        np.savez_compressed(out/'observations.npz',frame=frames,t_capture=times,T_world_camera=camera,K=K,
            visible_surface_center_camera=center,visible_surface_center_world=center_world,visible_extent_camera=extent,
            mask_pixels=pixels,depth_points=count,depth_available=valid,pose_valid=np.zeros(n,bool),rotation_observed=np.zeros(n,bool),review_required=np.ones(n,bool))
        if best is not None:
            i,points,faces,uv,rgb=best;colors=rgb[uv[:,0],uv[:,1]][:,::-1]
            save_ply(out/'visible_surface_camera.ply',points,faces,colors)
            world=points@camera[i,:3,:3].T+camera[i,:3,3];save_ply(out/'visible_surface_world.ply',world,faces,colors)
            cv2.imwrite(str(out/'reference_rgb.jpg'),rgb)
            write_info=dict(source_frame=int(frames[i]),clip_frame=int(i),vertices=len(points),triangles=len(faces),T_world_camera=camera[i].tolist(),K=K.tolist())
        else:write_info=dict(source_frame=None,vertices=0,triangles=0)
        report=dict(object=name,frames=n,depth_available_frames=int(valid.sum()),reference=write_info,
            method='SAM3 object mask -> original metric stereo -> neighboring-pixel triangulation with depth discontinuity rejection',
            reference_selection='Best depth support within 15 source frames of the reviewed prompt; no mesh if that neighborhood has no supported depth.',
            reviewed_prompt_source_frame=prompt_frame,
            units='metres',geometry='Observed camera-facing surface only; no hidden-surface completion or metric shape prior.',
            trajectory='Visible surface centroid, not object origin. It moves with visibility/occlusion and must not be treated as a validated object pose.',
            limitations='Stereo may see background through transparent tubing. Cap axial twist is not observable from symmetric geometry. All object observations require review.',
            generative_reconstruction='SAM-3D Objects checkpoint unavailable to the current account (gated). No generative mesh was inferred.',
            pose_estimated=False)
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');reports[name]=report
        if previews:
            images=[cv2.resize(previews[k],(320,240)) for k in sorted(previews)]
            while len(images)%4:images.append(np.zeros_like(images[0]))
            sheet=np.vstack([np.hstack(images[k:k+4]) for k in range(0,len(images),4)])
            cv2.imwrite(str(out/'contact_sheet.jpg'),sheet);contact.append(sheet)
    (output/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
    if contact:cv2.imwrite(str(output/'contact_sheet.jpg'),np.vstack(contact))
    return reports

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('session',type=Path);p.add_argument('--source',type=Path,required=True);p.add_argument('--sync',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.session,a.source,a.sync,a.output)
