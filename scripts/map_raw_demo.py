#!/usr/bin/env python3
"""Map calibrated raw demonstrations before image reconstruction, without hardware.

Writes a separate initial_mapping reference. Wrist poses use the recording's
tracker/palm-IMU calibration, never a pose borrowed from another take. Every
frame is explicitly marked pending visual refinement; numerical validity is
not image alignment. Robot targets use the same SDK and curl mapping as the
published dataset. Native recordings are preserved.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['WUJI_TELEMETRY_DISABLE']='1'
import numpy as np
from scripts.retarget_pickup_hands import convert,digest
from scripts.build_pickup_hand_trajectory import build
from wuji_teleop.demo.feature_sync import resample_session
from wuji_teleop.demo.glove_depth import emf_confidence


def write(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def map_session(session):
    session=Path(session).resolve();a=session/'analysis';out=a/'initial_mapping'
    out.mkdir(exist_ok=True,parents=True)
    complete=out/'complete.json'
    if complete.exists():
        info=json.loads(complete.read_text())
        for rel,expected in info['output_sha256'].items():
            if digest(session/rel)!=expected:raise ValueError(f'Changed completed mapping: {rel}')
        print(session.name,'mapping already complete',flush=True);return info
    if not (session/'processed/synced.npz').exists():
        with (out/'sync.log').open('w') as log:
            subprocess.run([sys.executable,'-u','-m','wuji_teleop.demo.process','sync',str(session),
                '--nominal-camera','--camera-offset','-0.023','-0.011','-0.074','--baseline-m','0.064','--no-plot'],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    report=json.loads((session/'processed/sync_report.json').read_text())
    meta=json.loads((session/'pc/meta.json').read_text());sides=list(meta['gloves'])
    missing=[s for s in sides if s not in report['wrist_calibration']]
    if missing:raise ValueError(f'No per-take wrist calibration for {missing}; inspect sync.log')
    # Same measured camera timing; nearest glove samples preserve local lengths.
    resample_session(session,out/'full_sync',report['latency']['seconds'])
    z=dict(np.load(out/'full_sync/synced.npz',allow_pickle=False));events={r['label']:r['t'] for r in map(json.loads,(session/'pc/events.jsonl').read_text().splitlines())}
    keep=(z['t_packet']>=events['demo_start'])&(z['t_packet']<=events['demo_end']);n0=len(keep)
    if not keep.any():raise ValueError('Empty demonstration interval')
    # Static arrays must never be mistaken for frame arrays on a short clip.
    static={'K','image_size','T_head_camera','baseline_m','disparity_scale','latency_s'}
    z={k:(v[keep] if k not in static and v.ndim and len(v)==n0 else v) for k,v in z.items()}
    (out/'processed').mkdir(exist_ok=True);np.savez_compressed(out/'processed/synced.npz',**z)
    n=len(z['frame']);payload=dict(frame=z['frame'],t_capture=z['t_capture'],T_world_camera=z['T_world_camera'],
        units=np.array('metres; seconds; homogeneous column-vector transforms'),world_axes=np.array('recording robot world: x forward, y left, z up'),
        description=np.array('Initial mapping: recorded glove joints; tracker/palm-IMU calibrated wrist. No image or depth wrist refinement.'))
    for side in sides:
        W=z[f'wrist_{side}'];A=z[f'tracker_{side}'];local=z[f'glove_keypoints_{side}'];local=local-local[:,:1]
        valid=z['head_valid']&z[f'hand_valid_{side}']&np.isfinite(W).all(axis=(1,2))
        confidence,emf_valid=emf_confidence(session,z['t_capture'],side)
        payload.update({f'T_world_wrist_{side}':W,f'T_world_tracker_{side}':A,f'T_tracker_wrist_{side}':np.linalg.inv(A)@W,
            f'joints_local_{side}':local,f'joints_world_{side}':np.einsum('nij,nvj->nvi',W[:,:3,:3],local)+W[:,None,:3,3],
            f'glove_source_time_{side}':z[f'glove_source_time_{side}'],f'valid_{side}':valid,
            f'rgb_supported_{side}':np.zeros(n,bool),f'rgb_weight_{side}':np.zeros(n),f'depth_region_samples_{side}':np.zeros((n,11),int),
            f'measurement_valid_{side}':np.zeros(n,bool),f'pose_review_flag_{side}':np.ones(n,bool),
            f'emf_confidence_{side}':confidence,f'emf_valid_{side}':emf_valid})
    np.savez_compressed(out/'reference_trajectory.npz',**payload)
    selection=dict(status='initial_calibration_mapping_pending_visual_reconstruction',selected_run='analysis/initial_mapping',sides=sides,frames=n,
        source_frame_range=z['frame'][[0,-1]].tolist(),method='Native-rate SDK robot finger targets; per-take tracker/palm-IMU wrist calibration; head-motion camera synchronization',
        visual_review=dict(status='not_refined',rendered=False),artifacts={str(p.relative_to(session)):digest(p) for p in [out/'reference_trajectory.npz',out/'processed/synced.npz']})
    selection_path=a/'selected_result.json'
    if selection_path.exists() and json.loads(selection_path.read_text())!=selection:
        raise ValueError('Another selected reconstruction exists; preserve it instead of replacing it')
    write(selection_path,selection);write(out/'selection.json',selection)
    outputs=[]
    for side in sides:
        if not (session/f'processed/robot_hand/{side}_raw.npz').exists():convert(session,side)
        build(session,curl_scale=1.3,thumb_curl_scale=1.5,side=side)
        outputs += [session/f'processed/robot_hand/curl_1p3_thumb_1p5/{side}_trajectory.{ext}' for ext in ['npz','csv','json']]
    sources=[*sorted((session/'pc').glob('*.bin')),session/'pc/meta.json',session/'pc/events.jsonl',session/'stereo/frames.csv',session/'stereo/meta.json',session/'processed/synced.npz',session/'processed/sync_report.json']
    info=dict(session=session.name,frames=n,sides=sides,source_frame_range=z['frame'][[0,-1]].tolist(),
        wrist_status='calibration_based_not_image_refined',latency=report['latency'],
        source_sha256={str(p.relative_to(session)):digest(p) for p in sources},output_sha256={str(p.relative_to(session)):digest(p) for p in outputs})
    write(complete,info);print(json.dumps(info | {'source_sha256':'saved','output_sha256':'saved'}),flush=True)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sessions',nargs='+',type=Path);args=p.parse_args()
    for s in args.sessions:map_session(s)
