#!/usr/bin/env python3
"""Resume offline pipette reconstruction and robot targets; never render or zip.

Requires reviewed SAM3 points in analysis/do_as_i_do/prompts_input.json and the
existing local SAM3/HaWoR environments. Run sessions sharing the established
nominal PICO camera calibration. All outputs stay inside each recording.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.retarget_pickup_hands import digest
from scripts.build_pickup_hand_trajectory import build
from wuji_teleop.demo.feature_sync import run, resample_session
from wuji_teleop.demo.hands import glove_series

PY = str(ROOT / '.venv/bin/python')
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='4', MPLCONFIGDIR='/tmp/dexmate-matplotlib',
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WUJI_TELEMETRY_DISABLE='1')


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def stage(session, name, command):
    folder = session / 'analysis/offline_status'
    folder.mkdir(parents=True, exist_ok=True)
    status = folder / f'{name}.json'
    if status.exists() and json.loads(status.read_text()).get('complete'):
        print(session.name, name, 'retained', flush=True)
        return
    info = dict(command=command, started=time.time(), complete=False)
    write(status, info)
    print(session.name, name, 'started', flush=True)
    with (folder / f'{name}.log').open('a') as log:
        result = subprocess.run(command, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    info.update(ended=time.time(), returncode=result.returncode, complete=result.returncode == 0)
    write(status, info)
    if result.returncode:
        raise RuntimeError(f'{session.name}: {name} failed; see {folder}/{name}.log')
    print(session.name, name, 'complete', flush=True)


def prepare(session):
    a = session / 'analysis'
    if (a / 'input_quality.json').exists() and (a / 'do_as_i_do/input_manifest.json').exists():
        return
    a.mkdir(exist_ok=True)
    events = {r['label']: r['t'] for r in map(json.loads, (session/'pc/events.jsonl').read_text().splitlines())}
    with (session/'stereo/frames.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if events['demo_start'] <= int(r['packet_utc_ns'])/1e9 <= events['demo_end']]
    if not rows:
        raise ValueError('No demonstration frames')
    sources = [*sorted((session/'pc').glob('*.bin')), session/'processed/synced.npz', session/'processed/sync_report.json']
    hashes = {str(p.relative_to(session)): digest(p) for p in sources}
    virtual = a / 'nominal_camera_input'
    (virtual/'processed').mkdir(parents=True, exist_ok=True)
    for name in ('pc', 'stereo'):
        link = virtual/name
        if not link.exists():
            link.symlink_to(session/name, target_is_directory=True)
    with np.load(session/'processed/synced.npz') as archive:
        z = dict(archive)
    report = json.loads((session/'processed/sync_report.json').read_text())
    if set(report['trackers']) != {'left'}:
        raise ValueError('This pipeline expects one left hand')
    z['T_head_camera'] = z['T_head_camera'].copy()
    z['T_head_camera'][:3,:3] = np.diag([1.,-1.,-1.])
    z['T_world_camera'] = z['T_world_head'] @ z['T_head_camera']
    report['camera_in_head'].update(R_head_camera=z['T_head_camera'][:3,:3].tolist(), estimated=False,
        selection='Established nominal PICO camera rotation used by pickups 1–16; original sync retained')
    np.savez_compressed(virtual/'processed/synced.npz', **z)
    write(virtual/'processed/sync_report.json', report)
    print(session.name, 'timing started', flush=True)
    with (a/'feature_sync.log').open('w') as log, contextlib.redirect_stdout(log):
        timing = run(virtual, a/'feature_sync', diagnostics=False)
        if 'combined' not in timing:
            raise ValueError(f'{session.name}: no reliable feature timing; inspect feature_sync/report.json')
        resample_session(virtual, a/'feature_sync', timing['combined']['lag_s'])
    stage(session, 'prepare', [PY, 'scripts/reconstruct_demo_rgb.py', 'prepare', str(session),
          '--output', str(a/'do_as_i_do'), '--end-frame', rows[-1]['frame']])
    write(a/'input_quality.json', dict(take=session.name, selected_frames=len(rows),
          source_frame_range=[int(rows[0]['frame']),int(rows[-1]['frame'])],
          raw_and_original_sync_sha256=hashes, feature_sync=timing['combined'],
          selection='demo_start through demo_end packet timestamps; originals preserved'))
    print(session.name, 'timing complete', timing['combined'], flush=True)


def validate(session):
    a = session/'analysis'; fit = a/'glove_fusion'
    quality = json.loads((a/'input_quality.json').read_text())
    for rel, expected in quality['raw_and_original_sync_sha256'].items():
        if digest(session/rel) != expected:
            raise ValueError(f'Original input changed: {session/rel}')
    with np.load(fit/'reference_trajectory.npz') as archive:
        tr = dict(archive)
    assert len(tr['frame']) == quality['selected_frames']
    assert tr['frame'][[0,-1]].tolist() == quality['source_frame_range']
    assert np.all(np.diff(tr['t_capture']) > 0)
    t, points, _ = glove_series(session/'pc', 'left')
    idx = np.searchsorted(t, tr['glove_source_time_left'])
    np.testing.assert_array_equal(t[idx], tr['glove_source_time_left'])
    local = points[idx] - points[idx,:1]
    np.testing.assert_allclose(tr['joints_local_left'], local, atol=1e-7)
    wrist = tr['T_world_wrist_left']; R = wrist[:,:3,:3]
    np.testing.assert_allclose(R.transpose(0,2,1)@R, np.broadcast_to(np.eye(3), R.shape), atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-8)
    back = np.einsum('nji,nvj->nvi', R, tr['joints_world_left']-wrist[:,None,:3,3])
    np.testing.assert_allclose(back, local, atol=1e-7)
    np.testing.assert_allclose(tr['T_world_tracker_left']@tr['T_tracker_wrist_left'], wrist, atol=1e-8)
    integrity = dict(frames=len(R), source_frame_range=quality['source_frame_range'],
        source_recordings_and_original_sync_unchanged=True, exact_original_glove_joints_and_timestamps=True,
        joint_roundtrip_max_m=float(np.max(abs(back-local))), proper_rotations=True,
        valid_frames=int(tr['valid_left'].sum()), image_supported_frames=int(tr['rgb_supported_left'].sum()),
        pose_review_frames=int(tr['pose_review_flag_left'].sum()), visual_review='Pending; no rendering requested')
    write(fit/'integrity.json', integrity)
    write(a/'selected_result.json', dict(status='numerically_validated_pending_visual_review',
        selected_run='analysis/glove_fusion', sides=['left'], frames=len(R),
        source_frame_range=quality['source_frame_range'],
        method='SAM3 + HaWoR + immutable glove skeleton + guarded tracker-relative wrist + finger-weighted stereo depth',
        visual_review=dict(status='pending', rendered=False),
        artifacts={str(p.relative_to(session)):digest(p) for p in
                   [fit/'reference_trajectory.npz',fit/'report.json',fit/'verification.json',fit/'integrity.json']}))


def post(session):
    a = session/'analysis'; fit=a/'glove_fusion'
    stage(session, 'fusion', [PY, '-u', '-m', 'wuji_teleop.demo.wrist_multisensor',
          '--session',str(session),'--source',str(a/'do_as_i_do'),'--sync',str(a/'feature_sync/synced.npz'),
          '--output',str(fit),'--sides','left','--observation-guard','--emf-confidence','--resume'])
    stage(session, 'numerical_review', [PY,'-u','-m','wuji_teleop.demo.wrist_multisensor_review',str(fit),'--no-render'])
    validate(session)
    build(session, curl_scale=1.3, thumb_curl_scale=1.5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sessions',nargs='+',type=Path)
    p.add_argument('--external',type=Path,default=Path.home()/'do-as-i-do',help='Do-As-I-Do checkout with local SAM3/HaWoR runtimes')
    args=p.parse_args();sessions=[s.resolve() for s in args.sessions]
    external=args.external.resolve()
    # Finish timing preparation before worker threads: stdout redirection is process-global.
    for s in sessions:
        prepare(s)
    errors=[];futures=[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for s in sessions:
            a=s/'analysis/do_as_i_do'
            try:
                stage(s,'segment',[str(external/'local/sam3-venv/bin/python'),'-u','scripts/reconstruct_demo_rgb.py',
                      'segment',str(s),'--external',str(external),'--output',str(a),'--prompts',str(a/'prompts_input.json'),'--resume'])
                stage(s,'hawor',[str(external/'local/hawor-venv/bin/python'),'-u','scripts/reconstruct_demo_rgb.py',
                      'hawor',str(s),'--external',str(external),'--output',str(a)])
                futures.append((s,pool.submit(post,s)))
            except Exception as exc:
                errors.append(str(exc));print('ERROR',exc,flush=True)
        for s,f in futures:
            try:
                f.result();print('COMPLETE',s.name,flush=True)
            except Exception as exc:
                errors.append(str(exc));print('ERROR',exc,flush=True)
    if errors:
        raise SystemExit('\n'.join(errors))


if __name__=='__main__':
    main()
