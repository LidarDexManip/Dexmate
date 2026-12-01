"""Same-frame review, numerical checks and trajectories for multi-sensor fusion."""
from __future__ import annotations
import argparse
import csv
import json
import subprocess
import shutil
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .mano_fit import draw_mesh
from .wrist_multisensor import SIDES, TIPS, project, camera_points
from .glove_depth import REGIONS

COLORS={'left':(230,180,50),'right':(70,180,250)}
EDGES=[(0,1+4*f) for f in range(5)]+[(1+4*f+j,2+4*f+j) for f in range(5) for j in range(3)]


def skeleton(im,uv,color):
    if not np.isfinite(uv).all() or np.max(abs(uv))>10000:return
    uv=np.rint(uv).astype(int)
    for a,b in EDGES:cv2.line(im,tuple(uv[a]),tuple(uv[b]),color,1,cv2.LINE_AA)
    for j in [0,*TIPS]:cv2.circle(im,tuple(uv[j]),3,(255,255,255),-1,cv2.LINE_AA)


def mesh_panel(im,models,z,i,skeleton_only=False):
    result=im.copy();T=np.linalg.inv(z['T_world_camera'][i])
    for side,m in models.items():
        if not m['valid'][i]:continue
        if not skeleton_only:draw_mesh(result,m['vertices'][i],m['faces'],T,z['K'],COLORS[side],.42)
        P=m['joints21'][i]@T[:3,:3].T+T[:3,3]
        if (P[:,2]>.05).all():skeleton(result,project(P,z['K']),COLORS[side])
    return result


def metric_summary(root,z,models):
    summary={};rows=[]
    for side in models['fusion']:
        before,after=models['fusion_rgb'][side],models['fusion'][side]
        p=dict(np.load(root/f'depth_pairs_{side}.npz'))
        fi,vi=p['frame'],p['ids'];C=z['T_world_camera']
        err={}
        for label,m in [('rgb_only',before),('fused',after)]:
            world=m['vertices'][fi,vi]
            camera=np.einsum('nji,nj->ni',C[fi,:3,:3],world-C[fi,:3,3])
            err[label]=abs(np.sum((camera-p['target'])*p['normal'],axis=1))*1000
        group=fi*11+p['regions'];size=len(z['frame'])*11
        counts=np.bincount(group,minlength=size)
        totals={key:np.bincount(group,weights=value,minlength=size) for key,value in err.items()}
        for g in np.flatnonzero(counts):
            i,region=divmod(int(g),11)
            rows.append(dict(side=side,frame=int(z['frame'][i]),region=REGIONS[region],samples=int(counts[g]),
                             rgb_only_plane_mm=float(totals['rgb_only'][g]/counts[g]),fused_plane_mm=float(totals['fused'][g]/counts[g])))
        keep=after['rgb_supported']
        wrist_step=np.linalg.norm(after['wrist'][:,:3,3]-before['wrist'][:,:3,3],axis=1)*1000
        angle=np.rad2deg(Rotation.from_matrix(after['wrist'][:,:3,:3]@before['wrist'][:,:3,:3].transpose(0,2,1)).magnitude())
        maskstats={}
        # Exact joint integrity and proper rotations are stronger than visual checks.
        local=after['source_keypoints_local']-after['source_keypoints_local'][:,:1]
        recovered=np.einsum('nji,nvj->nvi',after['wrist'][:,:3,:3],after['joints21']-after['wrist'][:,None,:3,3])
        for label,m in [('rgb_only',before),('fused',after)]:
            metrics={}
            for region_name,select in [('tips',p['regions']<5),('shafts',(p['regions']>=5)&(p['regions']<10)),('palm',p['regions']==10)]:
                # Each finger/frame gets one vote; avoid dense palm pixels dominating.
                select_rows=[r[f'{label}_plane_mm'] for r in rows if r['side']==side and
                             ((r['region'].endswith('_tip') if region_name=='tips' else r['region'].endswith('_shaft') if region_name=='shafts' else r['region']=='palm'))]
                metrics[region_name]=dict(matched_vertices=int(select.sum()),frame_region_mean_mm=float(np.mean(select_rows)) if select_rows else None,
                                          median_mm=float(np.median(err[label][select])) if select.any() else None)
            maskstats[label]=metrics
        summary[side]=dict(same_final_targets_depth=maskstats,depth_shift_median_mm=float(np.median(wrist_step[keep])),
                           depth_shift_p95_mm=float(np.percentile(wrist_step[keep],95)),depth_rotation_median_deg=float(np.median(angle[keep])),
                           depth_rotation_p95_deg=float(np.percentile(angle[keep],95)),max_joint_change_m=float(np.max(abs(recovered-local))),
                           proper_rotation_max_error=float(np.max(abs(np.linalg.det(after['wrist'][:,:3,:3])-1))))
    with (root/'alignment_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (root/'verification.json').write_text(json.dumps(dict(hands=summary,metric_caveat='Same final optimization correspondences for both poses; in-sample consistency, not ground-truth accuracy.'),indent=2)+'\n')
    return summary


def heldout_depth_metrics(root,z,models):
    """Depth on intervening frames, not used by the optimization.

    Correspondences are selected once using the RGB-only pose and retained for
    both models. Neighbouring frames are correlated: this is a withheld-frame
    consistency check, not an independent sequence or ground-truth evaluation.
    """
    from scipy.spatial import cKDTree
    from .stream_sync import load_frame
    from .glove_depth import Settings, correspondence, inflate, make_cloud, outward_sign, region_labels, vertex_area
    from .wuji_mesh import WujiMesh
    source=Path(json.loads((root/'report.json').read_text())['source']);rows=[]
    settings=Settings(max_distance_m=.045,occlusion_m=.025,normal_cosine=.3,palm_fraction_cap=.1,assignment_candidates=8,depth_floor_m=.005)
    for side in models['fusion']:
        before,after=models['fusion_rgb'][side],models['fusion'][side]
        mesh=WujiMesh(Path('demo_data/models/wuji-studio')/f'hand-{side}.glb',side)
        labels=region_labels(mesh);sign=outward_sign(mesh);C=z['T_world_camera']
        camera_all=np.einsum('nji,nvj->nvi',C[:,:3,:3],before['vertices']-C[:,None,:3,3])
        velocity=np.gradient(camera_all,z['t_capture'],axis=0)
        for i in range(1,len(z['frame']),12):
            if not before['rgb_supported'][i] or not before['valid'][i] or not after['valid'][i]:continue
            assert i%3!=0
            mask=cv2.imread(str(source/'video_segmentation/masks'/f'frame_{i:06d}_masks'/f'{side}_hand_0.png'),0)
            rgb,_,depth=load_frame(root,int(z['frame'][i]),z)
            if mask is None or depth is None:continue
            points,normals,_=make_cloud(rgb,depth,z['K'],[0,0,639,479])
            uv=np.rint(project(points,z['K'])).astype(int);mask=cv2.erode(mask,np.ones((3,3),np.uint8))
            keep=mask[uv[:,1],uv[:,0]]>0;points,normals=points[keep],normals[keep]
            local=before['source_keypoints_local'][i];local=local-local[:1]
            surface,nn=inflate(mesh.deform(local[None])[0],mesh.faces,.005,sign)
            W=before['wrist'][i];R=C[i,:3,:3].T@W[:3,:3];t=(W[:3,3]-C[i,:3,3])@C[i,:3,:3]
            confidence=before['emf_confidence'][i] if 'emf_confidence' in before else np.ones(5)
            record=dict(local=surface,normals=nn,A=R,origin=t,cloud=(points,normals,cKDTree(points)),
                        depth=depth,area=vertex_area(surface,mesh.faces),velocity=velocity[i],confidence=confidence,baseline_m=float(z['baseline_m']))
            p=correspondence(record,labels,mesh.faces,z['K'],settings,np.zeros(6))
            if not len(p['ids']):continue
            source_uv=project(surface[p['ids']]@R.T+t,z['K'])
            ok=(np.linalg.norm(source_uv-project(p['target'],z['K']),axis=1)<20)&(p['weights']>0)
            error={}
            for name,m in [('rgb_only',before),('fused',after)]:
                pc=(m['vertices'][i,p['ids']]-C[i,:3,3])@C[i,:3,:3]
                error[name]=abs(np.sum((pc-p['target'])*p['normal'],axis=1))*1000
            for j,region in enumerate(REGIONS):
                take=ok&(p['regions']==j)
                if not take.any():continue
                rows.append(dict(side=side,frame=int(z['frame'][i]),region=region,samples=int(take.sum()),
                                 rgb_only_plane_mm=float(np.mean(error['rgb_only'][take])),fused_plane_mm=float(np.mean(error['fused'][take]))))
        print('held-out depth',side,flush=True)
    with (root/'heldout_depth_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    result={}
    for side in models['fusion']:
        result[side]={}
        for name,suffix in [('tips','_tip'),('shafts','_shaft'),('palm','palm')]:
            selected=[r for r in rows if r['side']==side and r['region'].endswith(suffix)]
            result[side][name]=dict(frames=len({r['frame'] for r in selected}),samples=sum(r['samples'] for r in selected),
                                   **{k:float(np.mean([r[k] for r in selected])) if selected else None for k in ('rgb_only_plane_mm','fused_plane_mm')})
    target=root/'verification.json';v=json.loads(target.read_text());v['withheld_depth_frames']=result
    v['withheld_depth_definition']='Every twelfth clip frame starting at 1; optimizer uses multiples of 3. Same RGB-only-selected matches for both poses. Temporally correlated; not ground truth.'
    target.write_text(json.dumps(v,indent=2)+'\n')
    return result


def plots(root,z,models):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(7*len(models['fusion']),12),layout='constrained');FigureCanvasAgg(fig);axes=fig.subplots(4,len(models['fusion']),squeeze=False)
    t=z['t_capture']-z['t_capture'][0]
    for c,side in enumerate(models['fusion']):
        for name,label in [('fusion_rgb','RGB + mask'),('fusion','RGB + mask + depth')]:
            m=models[name][side];valid=m['rgb_supported'];err=m['rgb_error_px'].copy();err[~valid]=np.nan
            axes[0,c].plot(t,np.median(err,axis=1),label=label,lw=.8)
            axes[1,c].plot(t,m['link_length_mm'],label=label,lw=.9)
        final=models['fusion'][side]
        rejected=final['rgb_supported']&(final['rgb_frame_weight']<.2)
        axes[0,c].plot(t[rejected],np.median(final['rgb_error_px'][rejected],axis=1),'.',
                       color='red',ms=2,label='Strongly downweighted RGB')
        for j,name in enumerate('xyz'):
            axes[2,c].plot(t,final['tracker_offset'][:,j]*1000,label=name,lw=.9)
        for sl,label in [(slice(0,5),'tips'),(slice(5,10),'shafts'),(slice(10,11),'palm')]:
            count=final['depth_region_samples'][:,sl].sum(1);ids=count>0
            axes[3,c].plot(t[ids],count[ids],'.',ms=2,label=label)
        labels=['Median image landmark disagreement (px)','Tracker-to-wrist length (mm)','Tracker-local wrist offset (mm)','Surface matches (counts, not loss weight)']
        for r,ax in enumerate(axes[:,c]):
            ax.set(ylabel=labels[r],xlabel='Clip time (s)');ax.grid(alpha=.2);ax.legend(fontsize=8)
            no=~final['rgb_supported']
            if no.any():ax.axvspan(t[np.flatnonzero(no)[0]],t[-1],color='gray',alpha=.14)
        axes[0,c].set_title(side)
    fig.suptitle('Fixed glove articulation | SAM3/HaWoR image reference + stereo | shaded: tracker propagation only')
    fig.savefig(root/'diagnostics.png',dpi=135)


def save_reference_trajectory(root,z,models):
    payload=dict(frame=z['frame'],t_capture=z['t_capture'],T_world_camera=z['T_world_camera'],
                 units=np.array('metres; seconds; homogeneous column-vector transforms'),
                 world_axes=np.array('recording robot world: x forward, y left, z up'),
                 description=np.array('Fixed recorded glove geometry; fitted wrist; RGB quality is heuristic, not probability'))
    for side,m in models['fusion'].items():
        payload[f'T_world_wrist_{side}']=m['wrist']
        payload[f'T_tracker_wrist_{side}']=np.linalg.inv(z[f'tracker_{side}'])@m['wrist']
        payload[f'T_world_tracker_{side}']=z[f'tracker_{side}']
        if f'tracker_raw_{side}' in z:
            payload[f'T_world_tracker_raw_{side}']=z[f'tracker_raw_{side}']
        for key in ('tracker_position_interpolated','tracker_position_observed'):
            if f'{key}_{side}' in z:payload[f'{key}_{side}']=z[f'{key}_{side}']
        payload[f'joints_world_{side}']=m['joints21']
        payload[f'joints_local_{side}']=m['source_keypoints_local']-m['source_keypoints_local'][:,:1]
        payload[f'glove_source_time_{side}']=m['source_time']
        payload[f'valid_{side}']=m['valid']
        payload[f'rgb_supported_{side}']=m['rgb_supported']
        payload[f'rgb_weight_{side}']=m['rgb_frame_weight']
        payload[f'depth_region_samples_{side}']=m['depth_region_samples']
        for key in ('rgb_accepted','rgb_guard_reason','rgb_trusted_anchor','emf_confidence','emf_valid',
                    'measurement_valid','pose_review_flag','pose_mask_error_px'):
            if key in m:payload[f'{key}_{side}']=m[key]
    np.savez_compressed(root/'reference_trajectory.npz',**payload)


def render(root,z,models,preview_only=False):
    """Render the fitted glove without loading any other experiment's results."""
    return render_overlay_only(root,z,models,preview_only)


def ffmpeg_executable():
    executable = shutil.which('ffmpeg')
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError('Video rendering needs ffmpeg on PATH or imageio-ffmpeg') from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def render_overlay_only(root,z,models,preview_only=False):
    """The requested single fitted-mesh panel, with no comparison grid."""
    ffmpeg=None if preview_only else ffmpeg_executable()
    cmd=[str(ffmpeg),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
         '-s','640x480','-r','30','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(root/'glove_overlay.mp4')]
    writer=None if preview_only else subprocess.Popen(cmd,stdin=subprocess.PIPE)
    previews=np.unique(np.linspace(0,len(z['frame'])-1,16,dtype=int));thumbs=[]
    for i in (previews if preview_only else range(len(z['frame']))):
        frame=int(z['frame'][i]);im=cv2.imread(str(root/'stereo/left'/f'{frame:06d}.jpg'))
        if im is None:raise ValueError(f'Missing RGB frame {frame}')
        overlay=mesh_panel(im,models['fusion'],z,i)
        uncertain=[s.upper() for s,m in models['fusion'].items() if m.get('pose_review_flag',np.zeros(len(z['frame']),bool))[i]]
        if uncertain:
            message='/'.join(uncertain)+' wrist uncertain: tracker/image conflict'
            cv2.putText(overlay,message,(8,467),0,.46,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(overlay,message,(8,467),0,.46,(80,220,255),1,cv2.LINE_AA)
        if writer:writer.stdin.write(overlay.tobytes())
        if i in previews:
            cv2.imwrite(str(root/f'overlay_{frame:06d}.jpg'),overlay)
            thumb=cv2.resize(overlay,(320,240));cv2.putText(thumb,str(frame),(8,21),0,.6,(255,255,255),1)
            thumbs.append(thumb)
        if i%200==0:print('overlay',i,'/',len(z['frame']),flush=True)
    if writer:
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('ffmpeg overlay failed')
    while len(thumbs)%4:thumbs.append(np.zeros_like(thumbs[0]))
    cv2.imwrite(str(root/'contact_sheet.jpg'),np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,len(thumbs),4)]))


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--preview-only',action='store_true')
    p.add_argument('--overlay-only',action='store_true',help='Compatibility flag; the single fitted-mesh panel is now the default')
    p.add_argument('--no-render',action='store_true',help='Write trajectory and numerical quality reports only; no plots or videos')
    a=p.parse_args()
    report=json.loads((a.output/'report.json').read_text())
    sides=report.get('selected_sides',SIDES)
    from .wrist_pose_quality import audit
    audit(a.output)
    z=dict(np.load(a.output/'processed/synced.npz'));models={name:{s:dict(np.load(a.output/'processed'/f'{name}_{s}.npz')) for s in sides} for name in ('fusion_rgb','fusion')}
    save_reference_trajectory(a.output,z,models)
    print(json.dumps(metric_summary(a.output,z,models),indent=2),flush=True)
    print(json.dumps(heldout_depth_metrics(a.output,z,models),indent=2),flush=True)
    if a.no_render:
        return
    plots(a.output,z,models)
    if a.overlay_only:render_overlay_only(a.output,z,models,a.preview_only)
    else:render(a.output,z,models,a.preview_only)


if __name__=='__main__':main()
