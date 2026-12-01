"""Offline RGB/depth wrist fitting with immutable recorded glove articulation.

SAM3-guided HaWoR is a 2-D observation, not a metric skeleton or finger target.
Only six rigid wrist DOFs change. Tracker-local cubic splines carry the fast
motion, regularize the slow mounting correction, and propagate through gaps.
No WiLoR prediction or WiLoR-derived pose is read by this module.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .stream_sync import load_frame
from .glove_depth import (
    Settings, REGIONS, inflate, outward_sign, region_labels, vertex_area,
    correspondence, make_cloud, robust_residual, sha256, emf_confidence,
)
from .wuji_mesh import WujiMesh
from .wrist_observation_guard import GuardSettings, guard_observations, guard_residuals

SIDES = ('left', 'right')
PALM = np.array([0, 5, 9, 13, 17])
TIPS = np.array([4, 8, 12, 16, 20])


@dataclass
class FusionSettings:
    knot_s: float = 0.30
    rgb_sigma_px: float = 7.0
    silhouette_sigma_px: float = 5.0
    velocity_sigma_m_s: float = .12
    angular_velocity_sigma_deg_s: float = 90.
    acceleration_sigma_m_s2: float = .8
    angular_acceleration_sigma_deg_s2: float = 500.
    glitch_window_frames: int = 45
    link_sigma_m: float = .035
    rotation_spread_deg: float = 65.
    depth_weight: float = 2.0
    depth_stride: int = 3
    max_iterations: int = 5
    max_nfev: int = 35
    inflation_m: float = .005
    observation_guard: bool = False
    use_emf_confidence: bool = False


def project(points, K):
    p = np.asarray(points) @ K.T
    return p[..., :2] / np.maximum(p[..., 2:], .01)


def rigid_rotation(a, b):
    """Proper Kabsch rotation mapping corresponding row-vector points a to b."""
    a, b = a - np.mean(a, axis=0), b - np.mean(b, axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    return vt.T @ np.diag([1., 1., np.linalg.det(vt.T @ u.T)]) @ u.T


def finger_reliability(confidence):
    """Same sensor-quality ramp as depth matching; never alters articulation."""
    return np.clip((np.nan_to_num(confidence, nan=0.) - .5) / .4, 0., 1.)


def reliable_joint_weights(weights, confidence):
    result = weights.copy()
    result[:, 1:] *= np.repeat(finger_reliability(confidence), 4, axis=1)
    # MCP locations used to establish the palm are not distal EMF measurements.
    result[:, PALM] = weights[:, PALM]
    return result


def observation_weights(local, source, supported):
    """Reject infill; attenuate articulated landmarks inconsistent with glove.

    MANO and the glove do not share all joint-center definitions. Palm alignment
    and dimensionless finger directions detect gross disagreement, not truth.
    Confidence here is a heuristic weight, never a calibrated probability.
    """
    n = len(local)
    weights = np.ones((n, 21))
    rotations = np.empty((n, 3, 3))
    for i in range(n):
        rotations[i] = rigid_rotation(local[i, PALM], source[i, PALM])
        for f in range(5):
            ids = np.arange(1 + 4*f, 5 + 4*f)
            ga = (local[i, ids] - local[i, ids[0]]) @ rotations[i].T
            ha = source[i, ids] - source[i, ids[0]]
            scale = max(np.linalg.norm(ha[-1]), .015) / max(np.linalg.norm(ga[-1]), .015)
            mismatch = np.linalg.norm(ga * scale - ha, axis=1)
            weights[i, ids] = .12 + .88 * np.exp(-(mismatch / .025)**2)
    weights[:, 0] = .7
    weights[:, PALM[1:]] = 1.
    weights *= np.asarray(supported)[:, None]
    return weights, rotations


def seed_poses(local, source, uv, weights, K, rotations):
    """Independent RGB-only rigid fits; source Z initializes but is not a factor."""
    n = len(local)
    R, t = rotations.copy(), source[:, 0].copy()
    valid = weights.sum(1) > 0
    for i in np.flatnonzero(valid):
        # Monocular scale is only an initialization. A poor scale estimate
        # must not put the solver's initial point outside its metric bounds.
        if t[i,2] > .01:
            t[i] *= np.clip(t[i,2],.15,1.4) / t[i,2]
        else:
            t[i] = np.linalg.solve(K,np.r_[uv[i,0],1.]) * .5
        start = np.r_[Rotation.from_matrix(R[i]).as_rotvec(), t[i]]
        def fun(x):
            camera = local[i] @ Rotation.from_rotvec(x[:3]).as_matrix().T + x[3:]
            return (np.sqrt(weights[i, :, None]) *
                    robust_residual((project(camera, K) - uv[i]) / 7.)).ravel()
        sol = least_squares(fun, start, max_nfev=45,
                            bounds=(np.r_[[-np.inf]*5, .12], np.r_[[np.inf]*5, 1.5]))
        R[i] = Rotation.from_rotvec(sol.x[:3]).as_matrix()
        t[i] = sol.x[3:]
    return R, t


def basis_for_clip(times, supported, knot_s):
    """Constant extension outside measured interval, never cubic extrapolation."""
    valid = np.flatnonzero(supported)
    if len(valid) < 4:
        raise ValueError('Need at least four image-supported frames')
    start, end = times[valid[0]], times[valid[-1]]
    t = np.clip(times, start, end) - start
    duration = end - start
    knots = np.r_[np.zeros(4), np.arange(knot_s, duration, knot_s), np.full(4, duration)]
    spline = BSpline(knots, np.eye(len(knots)-4), 3)
    grid = np.linspace(0, duration, max(4, int(duration/.1)+1))
    basis = {'B': spline(t), 'D1': spline(grid, nu=1), 'D2': spline(grid, nu=2),
             'knots': knots, 'supported_interval': [int(valid[0]), int(valid[-1])]}
    for key in ('B', 'D1', 'D2'):
        basis[key+'_sparse'] = sparse.csr_matrix(basis[key])
    return basis


def camera_geometry(z, side):
    C, T = z['T_world_camera'], z[f'tracker_{side}']
    A = C[:, :3, :3].transpose(0, 2, 1) @ T[:, :3, :3]
    origin = np.einsum('nji,nj->ni', C[:, :3, :3], T[:, :3, 3] - C[:, :3, 3])
    return A, origin


def temporal_seed_weights(seed, supported, window=45):
    """Reject short inconsistent mounting excursions, including 16-frame flips.

    The filter acts on tracker-local mounting, not observed image motion. Fill
    unsupported ends before filtering so HaWoR's invented tail cannot bias the
    last observed mount. Rotation vectors are around the clip's mean rotation.
    """
    supported=np.asarray(supported,bool)
    ids=np.flatnonzero(supported)
    if not len(ids):raise ValueError('No supported seeds')
    valid_seed=np.stack([np.interp(np.arange(len(seed)),ids,seed[ids,j]) for j in range(6)],axis=1)
    smooth=median_filter(valid_seed,size=(window,1),mode='nearest')
    innovation=np.sqrt((np.linalg.norm(valid_seed[:,:3]-smooth[:,:3],axis=1)/.025)**2+
                       (np.linalg.norm(valid_seed[:,3:]-smooth[:,3:],axis=1)/np.deg2rad(20))**2)
    weights=np.where(supported,1/(1+innovation**4),0.)
    return smooth,weights


def initial_spline_coefficients(basis, seed, supported, frame_weight, guard=None):
    """Fit propagated anchors inside gaps, avoiding cubic overshoot at reentry."""
    keep=np.asarray(supported,bool)
    weight=np.asarray(frame_weight,float)
    if guard is not None:
        weight=np.maximum(weight,guard['anchor_weight'])
        keep=weight>0
    matrix=np.vstack([basis['B'][keep]*np.sqrt(weight[keep,None]),.01*basis['D2']])
    target=np.vstack([seed[keep]*np.sqrt(weight[keep,None]),np.zeros((len(basis['D2']),6))])
    return np.linalg.lstsq(matrix,target,rcond=None)[0]


def pose_camera(coefficients, data):
    x = data['basis'].get('B_sparse', data['basis']['B']) @ coefficients
    mount_R = Rotation.from_rotvec(x[:, 3:]).as_matrix() @ data['reference_R']
    R = data['A'] @ mount_R
    t = np.einsum('nij,nj->ni', data['A'], x[:, :3]) + data['origin']
    return R, t, x


def camera_points(points, R, t):
    return np.einsum('nij,nvj->nvi', R, points) + t[:, None]


def sample_distance(fields, frame, uv):
    """Bilinear distance-to-mask, including a penalty beyond image boundaries."""
    h, w = fields.shape[1:]
    x, y = np.clip(uv[:, 0], 0, w-1.001), np.clip(uv[:, 1], 0, h-1.001)
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = x-ix, y-iy
    value = ((1-dx)*(1-dy)*fields[frame,iy,ix] + dx*(1-dy)*fields[frame,iy,ix+1]
             + (1-dx)*dy*fields[frame,iy+1,ix] + dx*dy*fields[frame,iy+1,ix+1])
    return value + np.linalg.norm(uv - np.c_[x,y], axis=1)


def residuals(parameters, data, settings, pairs=None):
    coeff = parameters.reshape(-1, 6)
    R, t, x = pose_camera(coeff, data)
    B = data['basis']
    n = len(x)
    uv = project(camera_points(data['local'], R, t), data['K'])
    image = (np.sqrt(data['rgb_weights'][..., None]) *
             robust_residual((uv-data['uv']) / settings.rgb_sigma_px))
    parts = [image.ravel() / np.sqrt(n)]
    # The middle mounting pose is jointly fitted, not fixed to the RGB seed.
    # A star of relative factors retains a free global mount and sparse Jacobian.
    middle = sum(B['supported_interval']) // 2
    parts += [((x[:, :3]-x[middle, :3]) / settings.link_sigma_m / np.sqrt(n)).ravel(),
              ((x[:, 3:]-x[middle, 3:]) / np.deg2rad(settings.rotation_spread_deg) / np.sqrt(n)).ravel()]
    vs = np.r_[[settings.velocity_sigma_m_s]*3,
               [np.deg2rad(settings.angular_velocity_sigma_deg_s)]*3]
    ac = np.r_[[settings.acceleration_sigma_m_s2]*3,
               [np.deg2rad(settings.angular_acceleration_sigma_deg_s2)]*3]
    parts += [((B.get('D1_sparse',B['D1'])@coeff)/vs/np.sqrt(len(B['D1']))).ravel(),
              ((B.get('D2_sparse',B['D2'])@coeff)/ac/np.sqrt(len(B['D2']))).ravel()]
    if data.get('guard') is not None:
        parts.append(guard_residuals(x, data['guard']))
    if data.get('silhouette') is not None:
        s = data['silhouette']; fi, ids = s['frame'], s['ids']
        pc = np.einsum('nij,nj->ni', R[fi], data['surface'][fi, ids]) + t[fi]
        dist = sample_distance(s['fields'], s['field_index'], project(pc, data['K']))
        parts.append(np.sqrt(s['weight']) * robust_residual(np.maximum(dist-3.,0) / settings.silhouette_sigma_px) / np.sqrt(n))
    if pairs is not None and len(pairs['frame']):
        fi, ids = pairs['frame'], pairs['ids']
        pc = np.einsum('nij,nj->ni', R[fi], data['surface'][fi,ids]) + t[fi]
        error = pc - pairs['target']
        weight = np.sqrt(settings.depth_weight * pairs['weights'] / n * settings.depth_stride)
        parts += [weight * robust_residual(np.sum(error*pairs['normal'],axis=1)/pairs['sigma']),
                  (weight[:,None] * np.sqrt(pairs['point_weight'][:,None]) *
                   robust_residual(error / pairs['point_sigma'][:,None])).ravel()]
    return np.concatenate(parts)


def jacobian_pattern(data, pairs=None):
    B = sparse.csr_matrix(abs(data['basis']['B'])>1e-12)
    middle = sum(data['basis']['supported_interval']) // 2
    relative = sparse.csr_matrix(abs(data['basis']['B']-data['basis']['B'][middle])>1e-12)
    parts = [sparse.kron(B, np.ones((42,6))),
             sparse.kron(relative,np.c_[np.eye(3),np.zeros((3,3))]),
             sparse.kron(relative,np.c_[np.zeros((3,3)),np.eye(3)])]
    for key in ('D1','D2'):
        parts.append(sparse.kron(sparse.csr_matrix(abs(data['basis'][key])>1e-12),sparse.eye(6)))
    if data.get('guard') is not None:
        parts += [sparse.kron(B,np.c_[np.eye(3),np.zeros((3,3))]),
                  sparse.kron(B,np.c_[np.zeros((3,3)),np.ones((3,3))]),
                  sparse.kron(B,np.array([[0,0,0,1,1,1]])),
                  sparse.kron(B,np.array([[1,1,1,0,0,0]])),
                  sparse.kron(B,np.array([[1,1,1,0,0,0]]))]
    if data.get('silhouette') is not None:
        parts.append(sparse.kron(B[data['silhouette']['frame']],np.ones((1,6))))
    if pairs is not None and len(pairs['frame']):
        d=B[pairs['frame']]
        parts += [sparse.kron(d,np.ones((1,6))), sparse.kron(d,np.ones((3,6)))]
    return sparse.vstack(parts,format='csr')


def load_clip(source, sync):
    archive = dict(np.load(sync))
    source_frames = np.load(source/'hawor_sam3_boxes/observation_support.npz')['source_frames']
    rows = list(csv.DictReader((source/'frame_map.csv').open()))
    if not np.array_equal(source_frames, [int(r['source_frame']) for r in rows]):
        raise ValueError('Source frame maps disagree')
    lookup = {int(f):i for i,f in enumerate(archive['frame'])}
    ids = np.array([lookup[int(f)] for f in source_frames])
    n = len(archive['frame'])
    z = {k:(v[ids] if v.ndim and len(v)==n else v) for k,v in archive.items()}
    return z, dict(np.load(source/'hawor_sam3_boxes/all_hand_meshes.npz')),


def image_mask_errors(source, side, uv, supported):
    """Median palm-landmark distance outside SAM3 glove or allowed occluder."""
    error=np.zeros(len(uv))
    for i in np.flatnonzero(supported):
        folder=source/'video_segmentation/masks'/f'frame_{i:06d}_masks'
        mask=cv2.imread(str(folder/f'{side}_hand_0.png'),0)
        if mask is None:raise ValueError(f'Missing hand mask at {folder}')
        for path in folder.glob('*.png'):
            if 'hand' not in path.name:
                tool=cv2.imread(str(path),0)
                if tool is not None:mask=mask|tool
        field=cv2.distanceTransform((mask==0).astype(np.uint8),cv2.DIST_L2,5)
        xy=uv[i,PALM];clipped=np.clip(xy,[0,0],[mask.shape[1]-1,mask.shape[0]-1])
        ids=np.rint(clipped).astype(int)
        error[i]=np.median(field[ids[:,1],ids[:,0]]+np.linalg.norm(xy-clipped,axis=1))
    return error


def build_data(root, source, z, observations, side, settings, seed_cache=None):
    local = z[f'glove_keypoints_{side}'].astype(float)
    local -= local[:, :1]
    side_id = SIDES.index(side)
    support_file = np.load(source/'hawor_sam3_boxes/observation_support.npz')
    supported = support_file['estimated'][side_id] & observations[f'{side}_valid']
    supported &= z[f'glove_valid_{side}'] & z[f'tracker_valid_{side}']
    source_points = observations[f'{side}_joints'].astype(float)
    Ks = z['K'].copy(); Ks[0,2]=320.; Ks[1,2]=240.; Ks[1,1]=Ks[0,0]
    uv = project(source_points, Ks)
    weights, R0 = observation_weights(local, source_points, supported)
    confidence, emf_valid = emf_confidence(root,z['t_capture'],side) if settings.use_emf_confidence else (np.ones((len(local),5)),np.ones(len(local),bool))
    if settings.use_emf_confidence:
        weights = reliable_joint_weights(weights,confidence)
    raw_R = R0.copy()
    A,origin = camera_geometry(z,side)
    if seed_cache is not None:
        cached = dict(np.load(seed_cache/f'rgb_seed_{side}.npz'))
        for key,value in dict(frame=z['frame'],t_capture=z['t_capture'],local=local,uv=uv,
                              source_supported=supported,weights=weights,raw_R=raw_R,A=A,origin=origin).items():
            if not np.array_equal(cached[key],value):
                raise ValueError(f'RGB seed cache differs: {side} {key}')
        R0,t0 = cached['camera_R'],cached['camera_t']
    else:
        R0,t0 = seed_poses(local, source_points, uv, weights,z['K'],R0)
    mount_R = A.transpose(0,2,1) @ R0
    off = np.einsum('nji,nj->ni',A,t0-origin)
    ref = Rotation.from_matrix(mount_R[supported]).mean().as_matrix()
    rot = Rotation.from_matrix(mount_R @ ref.T).as_rotvec()
    seed = np.c_[off,rot]
    # In mounting coordinates real tracker motion is removed before glitch gating.
    smooth,frame_weight = temporal_seed_weights(seed,supported,settings.glitch_window_frames)
    guard = None
    if settings.observation_guard:
        guard = guard_observations(off,mount_R,A.transpose(0,2,1)@raw_R,supported,z['t_capture'],
                                   window=settings.glitch_window_frames,
                                   mask_error_px=image_mask_errors(source,side,uv,supported))
        ref = guard['reference_R']
        smooth,frame_weight = guard['anchor'],guard['frame_weight']
        print(f'{side}: rejected {np.sum(supported & ~guard["accepted"])} / {supported.sum()} image poses; '
              f'{guard["trusted"].sum()} trusted mounting anchors',flush=True)
    weights *= frame_weight[:,None]
    basis = basis_for_clip(z['t_capture'],supported,settings.knot_s)
    # Derivative regularization alone can overshoot across long missing spans.
    coeff=initial_spline_coefficients(basis,smooth,supported,frame_weight,guard)
    mesh=WujiMesh(Path('demo_data/models/wuji-studio')/f'hand-{side}.glb',side)
    vertices=mesh.deform(local); sign=outward_sign(mesh); labels=region_labels(mesh)
    surface=np.empty_like(vertices); normals=np.empty_like(vertices)
    for i in range(len(vertices)):
        surface[i],normals[i]=inflate(vertices[i],mesh.faces,settings.inflation_m,sign)
    data=dict(local=local,uv=uv,rgb_weights=weights,source_supported=supported,
              frame_weight=frame_weight,seed_camera_R=R0,seed_camera_t=t0,
              reference_R=ref,A=A,origin=origin,K=z['K'],basis=basis,surface=surface,
              raw_surface=vertices,normals=normals,labels=labels,mesh=mesh,side=side)
    data.update(emf_confidence=confidence,emf_valid=emf_valid)
    if guard is not None:
        data['guard'] = guard
    fields=np.empty(((len(local)+settings.depth_stride-1)//settings.depth_stride,480,640),np.float32)
    field_count=0; frame_ids=[]; ids_all=[]; field_index=[]; weights_all=[]; records=[]
    # Deterministic region-balanced surface samples for mask containment.
    chosen=[]; sw=[]
    for region in range(11):
        candidates=np.flatnonzero(labels==region)
        chosen.extend(candidates[np.linspace(0,len(candidates)-1,min(18,len(candidates)),dtype=int)])
        sw.extend([(.12 if region<5 else .06 if region<10 else .1)/min(18,len(candidates))]*min(18,len(candidates)))
    chosen=np.asarray(chosen);sw=np.asarray(sw)
    mask_supported = (support_file['detected'][side_id] & z[f'glove_valid_{side}'] &
                      z[f'tracker_valid_{side}']) if settings.observation_guard else supported
    for i in range(0,len(local),settings.depth_stride):
        if not mask_supported[i]: continue
        maskdir=source/'video_segmentation/masks'/f'frame_{i:06d}_masks'
        mask=cv2.imread(str(maskdir/f'{side}_hand_0.png'),0)
        if mask is None or not np.any(mask): continue
        tool=np.zeros_like(mask)
        for p in maskdir.glob('*'):
            if 'hand' not in p.name:
                m=cv2.imread(str(p),0)
                if m is not None:tool|=m
        silhouette_mask=mask|tool
        fields[field_count]=cv2.distanceTransform((silhouette_mask==0).astype(np.uint8),cv2.DIST_L2,5)
        frame_ids.extend([i]*len(chosen));ids_all.extend(chosen)
        field_index.extend([field_count]*len(chosen));field_count+=1
        # Segmentation is independent evidence. A rejected HaWoR skeleton must
        # not switch off a still-good SAM3 silhouette or its stereo points.
        mask_weight = 1. if settings.observation_guard else frame_weight[i]
        quality=np.r_[finger_reliability(confidence[i]),finger_reliability(confidence[i]),1.]
        weights_all.extend(sw*mask_weight*settings.depth_stride*2.*quality[labels[chosen]])
        rgb,_,depth=load_frame(root,int(z['frame'][i]),z)
        if depth is None:continue
        points,nn,_=make_cloud(rgb,depth,z['K'],[0,0,639,479])
        pix=np.rint(project(points,z['K'])).astype(int)
        eroded=cv2.erode(mask,np.ones((3,3),np.uint8))
        good=eroded[pix[:,1],pix[:,0]]>0
        points,nn=points[good],nn[good]
        records.append(dict(i=i,cloud=(points,nn,cKDTree(points)),depth=depth,
                            area=vertex_area(surface[i],mesh.faces)))
    data['silhouette']=dict(fields=fields[:field_count],frame=np.array(frame_ids),ids=np.array(ids_all),
                            field_index=np.array(field_index),weight=np.array(weights_all))
    data['depth_records']=records
    return data,coeff


def depth_pairs(data, coeff, z, settings):
    R,t,_=pose_camera(coeff,data)
    camera=camera_points(data['surface'],R,t)
    velocity=np.gradient(camera,z['t_capture'],axis=0)
    ds=Settings(inflation_m=settings.inflation_m,max_distance_m=.045,occlusion_m=.025,
                normal_cosine=.3,palm_fraction_cap=.1,assignment_candidates=8,depth_floor_m=.005)
    output={k:[] for k in ('frame','ids','target','normal','sigma','point_sigma','weights','regions','point_weight')}
    for base in data['depth_records']:
        i=base['i']
        record=dict(base,local=data['surface'][i],normals=data['normals'][i],A=R[i],origin=t[i],
                    velocity=velocity[i],confidence=data['emf_confidence'][i],baseline_m=float(z['baseline_m']))
        p=correspondence(record,data['labels'],data['mesh'].faces,z['K'],ds,np.zeros(6))
        if not len(p['ids']):continue
        # Avoid matching a nearby different finger just because it has similar Z.
        pixel_error=np.linalg.norm(project(camera[i,p['ids']],z['K'])-project(p['target'],z['K']),axis=1)
        keep=(pixel_error<20)&(p['weights']>0)
        # Pixel gating can remove fingers after correspondence() applied its
        # palm cap. Reapply the cap to the observations that actually remain.
        p['weights']=cap_palm_after_gate(p['weights'],p['regions'],keep)
        keep &= p['weights']>0
        for k in ('ids','target','normal','sigma','point_sigma','weights','regions'):
            output[k].append(p[k][keep])
        output['frame'].append(np.full(keep.sum(),i,int))
        output['point_weight'].append(np.where(p['regions'][keep]<5,.5,np.where(p['regions'][keep]<10,.1,0.)))
    return {k:np.concatenate(v) if v else np.empty(0,int if k in ('frame','ids','regions') else float) for k,v in output.items()}


def cap_palm_after_gate(weights, regions, keep, cap=.1):
    w=np.where(keep,weights,0.).copy()
    finger=w[regions<10].sum();palm=regions==10
    if w[palm].sum()>0:
        w[palm]*=min(1.,cap/(1-cap)*finger/w[palm].sum())
    return w


def solve(data, coeff, settings, pairs=None):
    return least_squares(residuals,coeff.ravel(),args=(data,settings,pairs),
                         jac_sparsity=jacobian_pattern(data,pairs),tr_solver='lsmr',
                         x_scale='jac',max_nfev=settings.max_nfev,ftol=2e-4,xtol=2e-4,gtol=1e-5)


def export_model(z,data,coeff,settings,pairs):
    R,t,x=pose_camera(coeff,data); C=z['T_world_camera']; side=data['side']
    W=np.tile(np.eye(4),(len(t),1,1));W[:,:3,:3]=C[:,:3,:3]@R
    W[:,:3,3]=np.einsum('nij,nj->ni',C[:,:3,:3],t)+C[:,:3,3]
    joints=camera_points(data['local'],W[:,:3,:3],W[:,:3,3])
    vertices=camera_points(data['surface'],W[:,:3,:3],W[:,:3,3]).astype(np.float32)
    count=np.zeros((len(t),11),int);error=np.full((len(t),11),np.nan)
    if pairs is not None and len(pairs['frame']):
        fi,vi=pairs['frame'],pairs['ids']
        pc=np.einsum('nij,nj->ni',R[fi],data['surface'][fi,vi])+t[fi]
        err=abs(np.sum((pc-pairs['target'])*pairs['normal'],axis=1))*1000
        np.add.at(count,(fi,pairs['regions']),1)
        total=np.zeros_like(error)
        np.add.at(total,(fi,pairs['regions']),err)
        np.divide(total,count,out=error,where=count>0)
    uv=project(camera_points(data['local'],R,t),z['K'])
    base=z[f'wrist_{side}']
    output = dict(frame=z['frame'],t_capture=z['t_capture'],vertices=vertices,joints21=joints,
                faces=data['mesh'].faces,valid=z[f'glove_valid_{side}']&z[f'tracker_valid_{side}'],wrist=W,
                source_keypoints_local=z[f'glove_keypoints_{side}'],source_time=z[f'glove_source_time_{side}'],
                confidence=z[f'glove_confidence_{side}'],keypoint_source=np.array('recorded_glove'),
                pose_source=np.array('sam3_hawor_depth'),wrist_correction=np.array('RGB + finger depth; weak tracker trend; unchanged glove joints'),
                depth_R=W[:,:3,:3]@base[:,:3,:3].transpose(0,2,1),depth_t=W[:,:3,3]-base[:,:3,3],
                tracker_offset=x[:,:3],tracker_wrist_rotation=Rotation.from_rotvec(x[:,3:]).as_matrix()@data['reference_R'],
                link_length_mm=np.linalg.norm(x[:,:3],axis=1)*1000,inflation_mm=np.array(settings.inflation_m*1000),
                rgb_supported=data['source_supported'],rgb_frame_weight=data['frame_weight'],rgb_joint_weights=data['rgb_weights'],
                rgb_error_px=np.linalg.norm(uv-data['uv'],axis=2),reference_uv=data['uv'],
                depth_region_samples=count,depth_region_error_mm=error,depth_sample_stride=np.array(settings.depth_stride),
                spline_coefficients=coeff,spline_knots=data['basis']['knots'],reference_rotation=data['reference_R'],
                depth_fitting=np.array(pairs is not None))
    if settings.use_emf_confidence:
        output.update(emf_confidence=data['emf_confidence'],emf_valid=data['emf_valid'])
    if data.get('guard') is not None:
        g=data['guard']
        output.update(rgb_accepted=g['accepted'],rgb_guard_reason=g['reason'],rgb_trusted_anchor=g['trusted'],
                      rgb_seed_guard_reason=g['seed_reason'],rgb_mask_error_px=g['mask_error_px'],
                      rgb_mount_angle_deg=g['angle_deg'],rgb_mount_offset_error_mm=g['offset_error_m']*1000,
                      rgb_mount_length_error_mm=g['length_error_m']*1000,guard_anchor=g['anchor'],
                      guard_center_offset=g['center_offset'],guard_center_length_m=np.array(g['center_length']),
                      guard_fitted_angle_deg=np.rad2deg(Rotation.from_rotvec(x[:,3:]).magnitude()),
                      wrist_correction=np.array('Guarded RGB + independent SAM3/depth; tracker bridges rejected image poses'))
    return output


def validate_resume(z, data, model):
    """A checkpoint is meaningful only for the same measurements and basis."""
    for a,b in ((model['frame'],z['frame']), (model['t_capture'],z['t_capture']),
                (model['source_keypoints_local'],z[f'glove_keypoints_{data["side"]}']),
                (model['reference_uv'],data['uv']), (model['spline_knots'],data['basis']['knots'])):
        if not np.array_equal(a,b):raise ValueError('Resume inputs differ from saved RGB fit')
    if not np.allclose(model['reference_rotation'],data['reference_R'],atol=1e-10,rtol=0):
        raise ValueError('Resume mounting reference differs from saved RGB fit')
    if data.get('guard') is not None:
        for key,value in [('rgb_guard_reason',data['guard']['reason']),('guard_anchor',data['guard']['anchor'])]:
            if key not in model or not np.array_equal(model[key],value):
                raise ValueError('Resume observation guard differs from saved RGB fit')


def save_checkpoint(path, coeff, history, report):
    temporary=path.with_name(path.stem+'.partial.npz')
    np.savez_compressed(temporary,coefficients=coeff,history=np.array(json.dumps(history)),
                        sources=np.array(json.dumps(report['sources'])),settings=np.array(json.dumps(report['settings'])))
    temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--sync',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rgb-only',action='store_true')
    p.add_argument('--sides',nargs='+',choices=SIDES,default=list(SIDES),help='Hands to reconstruct; default both')
    p.add_argument('--observation-guard',action='store_true',help='Reject prolonged image-pose failures against robust tracker-local consensus')
    p.add_argument('--emf-confidence',action='store_true',help='Reduce unreliable glove fingers in RGB/mask/depth factors without changing recorded joints')
    p.add_argument('--seed-cache',type=Path,help='Optional validated RGB-only seed cache; no prior fitted wrist is loaded')
    p.add_argument('--resume',action='store_true',help='Resume identical saved RGB/depth passes; completed hands are kept')
    args=p.parse_args();settings=FusionSettings(observation_guard=args.observation_guard,use_emf_confidence=args.emf_confidence);out=args.output.resolve();(out/'processed').mkdir(parents=True,exist_ok=True)
    root=args.session.resolve();source=args.source.resolve()
    z,observations=load_clip(source,args.sync)
    np.savez_compressed(out/'processed/synced.npz',**z)
    for name in ('stereo','pc'):
        dest=out/name
        if not dest.exists():dest.symlink_to(root/name,target_is_directory=True)
    report=dict(settings=asdict(settings),source=str(source),frames=len(z['frame']),first_frame=int(z['frame'][0]),
                last_frame=int(z['frame'][-1]),selected_sides=list(dict.fromkeys(args.sides)),hands={},sources={str(f):sha256(f) for f in
                  [args.sync,source/'hawor_sam3_boxes/all_hand_meshes.npz',source/'hawor_sam3_boxes/observation_support.npz']})
    if settings.observation_guard:
        report['guard_settings']=asdict(GuardSettings())
        report['implementation']={str(f):sha256(f) for f in [Path(__file__),Path(__file__).with_name('wrist_observation_guard.py'),Path(__file__).with_name('glove_depth.py')]}
    if settings.use_emf_confidence:
        report['sources'][str(root/'pc/emf.bin')]=sha256(root/'pc/emf.bin')
    review_path=source/'review_exclusions.json'
    if review_path.exists():report['sources'][str(review_path)]=sha256(review_path)
    if args.seed_cache:
        report['sources'].update({str(f):sha256(f) for f in [args.seed_cache/f'rgb_seed_{side}.npz' for side in report['selected_sides']]})
    previous={}
    if args.resume and (out/'report.json').exists():
        previous=json.loads((out/'report.json').read_text())
        if previous['sources']!=report['sources'] or previous['settings']!=report['settings']:
            raise ValueError('Saved run has different inputs or settings')
        if previous.get('selected_sides',list(SIDES))!=report['selected_sides']:
            raise ValueError('Saved run has different selected hands')
        if settings.observation_guard and (previous.get('guard_settings')!=report['guard_settings'] or
                                         previous.get('implementation')!=report['implementation']):
            raise ValueError('Saved run has different observation-guard implementation')
        report['hands']=previous['hands']
    for side in report['selected_sides']:
        if args.resume and side in report['hands'] and (out/'processed'/f'fusion_{side}.npz').exists():
            print(f'{side}: completed result retained',flush=True)
            continue
        print(f'{side}: build RGB, masks and depth',flush=True)
        data,coeff=build_data(root,source,z,observations,side,settings,args.seed_cache)
        rgb_path=out/'processed'/f'fusion_rgb_{side}.npz';checkpoint=out/f'optimization_{side}.npz'
        if args.resume and rgb_path.exists():
            rgb=dict(np.load(rgb_path));validate_resume(z,data,rgb);coeff=rgb['spline_coefficients']
            residual=residuals(coeff.ravel(),data,settings)
            history=[dict(stage='rgb',cost=float(.5*np.sum(residual**2)),nfev=None,resumed=True)]
            if checkpoint.exists():
                saved=np.load(checkpoint)
                if json.loads(str(saved['sources']))!=report['sources'] or json.loads(str(saved['settings']))!=report['settings']:
                    raise ValueError('Depth checkpoint has different inputs or settings')
                coeff=saved['coefficients'];history=json.loads(str(saved['history']))
            print(f'{side}: resumed after {len(history)-1} depth passes',flush=True)
        else:
            print(f'{side}: solve RGB + silhouette, {coeff.shape[0]} knots',flush=True)
            result=solve(data,coeff,settings);coeff=result.x.reshape(-1,6)
            rgb=export_model(z,data,coeff,settings,None)
            np.savez_compressed(rgb_path,**rgb)
            history=[dict(stage='rgb',cost=float(result.cost),nfev=result.nfev)]
        save_checkpoint(checkpoint,coeff,history,report)
        pairs=None
        if not args.rgb_only:
            for iteration in range(len(history)-1,settings.max_iterations):
                pairs=depth_pairs(data,coeff,z,settings)
                print(f'{side}: depth {iteration}, {len(pairs["frame"])} matches',flush=True)
                result=solve(data,coeff,settings,pairs)
                change=np.max(abs(result.x-coeff.ravel()));coeff=result.x.reshape(-1,6)
                history.append(dict(stage=f'depth_{iteration}',cost=float(result.cost),nfev=result.nfev,parameter_change=float(change),matches=len(pairs['frame'])))
                save_checkpoint(checkpoint,coeff,history,report)
                print(history[-1],flush=True)
                if change<.001:break
            if pairs is None:pairs=depth_pairs(data,coeff,z,settings)
        final=export_model(z,data,coeff,settings,pairs)
        np.savez_compressed(out/'processed'/f'fusion_{side}.npz',**final)
        if pairs is not None:np.savez_compressed(out/f'depth_pairs_{side}.npz',**pairs)
        keep=data['source_supported']
        world_back=np.einsum('nji,nvj->nvi',final['wrist'][:,:3,:3],final['joints21']-final['wrist'][:,None,:3,3])
        report['hands'][side]=dict(supported_frames=int(keep.sum()),propagated_frames=int((~keep).sum()),
                  downweighted_glitch_frames=int(np.sum(keep&(data['frame_weight']<.5))),
                  rgb_joint_median_px=float(np.median(final['rgb_error_px'][keep])),
                  rgb_only_joint_median_px=float(np.median(rgb['rgb_error_px'][keep])),
                  max_local_joint_change_m=float(np.max(abs(world_back-data['local']))),
                  link_length_median_mm=float(np.median(final['link_length_mm'])),
                  link_length_std_mm=float(np.std(final['link_length_mm'])),history=history)
        if data.get('guard') is not None:
            g=data['guard'];accepted=g['accepted']
            report['hands'][side]['observation_guard']=dict(rejected_frames=int(np.sum(keep&~accepted)),
                accepted_frames=int(accepted.sum()),trusted_anchors=int(g['trusted'].sum()),
                accepted_rgb_joint_median_px=float(np.median(final['rgb_error_px'][accepted])),
                max_fitted_mount_angle_deg=float(np.max(final['guard_fitted_angle_deg'])),
                median_link_length_mm=float(g['center_length']*1000),
                reason_bits={'1':'orientation inconsistent','8':'local rotation jump','16':'no image estimate',
                             '32':'image landmarks outside SAM3'},
                seed_reason_bits={'1':'orientation inconsistent','2':'offset inconsistent','4':'length inconsistent','16':'no image estimate'})
        if settings.use_emf_confidence:
            report['hands'][side]['emf_fraction_below_0_6']=np.mean(data['emf_confidence']<.6,axis=0).tolist()
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(side,report['hands'][side],flush=True)
        # Long episodes must not retain the previous hand's meshes, depth
        # images and solver Jacobian while constructing the next hand.
        data=rgb=final=pairs=result=None
        gc.collect()


if __name__=='__main__':main()
