#!/usr/bin/env python3
"""Stage an additive RGB-D/robot release with explicit unrefined-wrist status."""
from pathlib import Path
import argparse,csv,hashlib,importlib.util,json,re,shutil,sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.retarget_pickup_hands import digest,align
from wuji_teleop.demo.hands import glove_series
from wuji_teleop.retarget import augment_finger_curl
from wuji_teleop.simulation import MODEL_DIR,joint_names
import mujoco


def write(path,value):
    path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(value,indent=2)+'\n')


def stage_take(session,out,revision):
    info=json.loads((session/'analysis/initial_mapping/complete.json').read_text())
    for rel,expected in {**info['source_sha256'],**info['output_sha256']}.items():
        assert digest(session/rel)==expected,rel
    dest=out/session.name;dest.mkdir(exist_ok=True,parents=True)
    sync=dict(np.load(session/'analysis/initial_mapping/processed/synced.npz'))
    frame=sync['frame'];n=len(frame);sides=info['sides'];trajectories={};clamped=0;thumb_clamped=0
    for side in sides:
        folder=session/'processed/robot_hand/curl_1p3_thumb_1p5'
        for ext in ['npz','csv','json']:shutil.copy2(folder/f'{side}_trajectory.{ext}',dest/f'{side}_trajectory.{ext}')
        shutil.copy2(session/f'processed/robot_hand/{side}_report.json',dest/('retargeting_provenance.json' if side=='left' else 'right_retargeting_provenance.json'))
        z=dict(np.load(dest/f'{side}_trajectory.npz',allow_pickle=False));trajectories[side]=z
        np.testing.assert_array_equal(z['frame'],frame);np.testing.assert_array_equal(z['t_capture'],sync['t_capture'])
        np.testing.assert_array_equal(z['joint_names'],joint_names(side));assert np.all(np.diff(z['t_capture'])>0)
        ok=z['valid'];assert ok.any()
        np.testing.assert_allclose(z['T_world_camera'][ok]@z['T_camera_robot_wrist'][ok],z['T_world_robot_wrist'][ok],atol=1e-9)
        np.testing.assert_allclose(z[f'T_world_wrist_{side}']@z['T_glove_robot'],z['T_world_robot_wrist'],atol=1e-9,equal_nan=True)
        np.testing.assert_allclose(np.linalg.det(z['T_world_robot_wrist'][ok,:3,:3]),1,atol=1e-8)
        t,points,_=glove_series(session/'pc',side);ix=np.searchsorted(t,z[f'glove_source_time_{side}'])
        np.testing.assert_array_equal(t[ix],z[f'glove_source_time_{side}']);np.testing.assert_allclose(points[ix]-points[ix,:1],z[f'joints_local_{side}'],atol=1e-7)
        raw=dict(np.load(session/f'processed/robot_hand/{side}_raw.npz'));q,qv=align(raw['timestamp_utc_s'],raw['qpos'],raw['valid'],z['t_capture']);q[~ok]=np.nan
        np.testing.assert_array_equal(q,z['qpos_unaugmented']);model=mujoco.MjModel.from_xml_path(str(MODEL_DIR/f'{side}.xml'))
        bounds=np.array([model.jnt_range[model.joint(name).id] for name in z['joint_names']])
        expected=augment_finger_curl(q,1.3,thumb_scale=1.5,lower=bounds[:,0],upper=bounds[:,1]);np.testing.assert_array_equal(expected,z['qpos'])
        assert z['pose_review_flag_'+side].all() and not z['measurement_valid_'+side].any()
        if side=='left':clamped=int(z['curl_limit_clipped'].sum());thumb_clamped=int(z['curl_limit_clipped'][:,:4].sum())
    left=trajectories['left'];K=sync['K'];baseline=float(sync['baseline_m']);scale=float(sync['disparity_scale'])
    assert baseline>0 and scale>0
    meta=json.loads((session/'stereo/meta.json').read_text())
    cal=dict(K=K.tolist(),image_size=sync['image_size'].tolist(),baseline_m=baseline,disparity_scale=scale,latency_s=float(sync['latency_s']),
        depth_units='metres',depth_dtype='float32',depth_invalid='NaN where disparity PNG equals zero',depth_definition='Camera optical-axis Z',
        formula='Z_m = K[0,0] * baseline_m * disparity_scale / disparity_png_value',pixel_alignment='Original rectified left-camera grid; no resize/crop',
        camera_axes='x right, y down, z forward',unprojection='X=(u-cx)*Z/fx; Y=(v-cy)*Z/fy; world = T_world_camera @ [X,Y,Z,1]',
        intrinsics_source=meta['intrinsics_source'],disparity_model=meta['disparity_model'],
        baseline_source='Same PICO stereo configuration and 0.064 m factory baseline as existing release; assumed unchanged',
        timing='Per-take head-motion/image-rotation synchronization; capture time = RGB packet time - latency_s',
        filtering='No depth cutoff, smoothing or hole filling',validity='Finite disparity is a measurement estimate, not an accuracy score')
    write(dest/'rgbd_calibration.json',cal)
    for name in ['rgb','disparity','depth_m']:(dest/name).mkdir(exist_ok=True)
    rows=[];proof=[];valid_pixels=0
    for i,f in enumerate(frame):
        stem=f'{int(f):06d}';rgb=session/f'stereo/left/{stem}.jpg';disp=session/f'stereo/disparity/{stem}.png'
        image=cv2.imread(str(rgb));d=cv2.imread(str(disp),cv2.IMREAD_UNCHANGED)
        assert image is not None and d is not None and d.dtype==np.uint16 and image.shape[:2]==d.shape==(480,640)
        for src,target in [(rgb,dest/f'rgb/{stem}.jpg'),(disp,dest/f'disparity/{stem}.png')]:
            if not target.exists():shutil.copy2(src,target)
            assert digest(src)==digest(target)
        good=d>0;depth=np.full(d.shape,np.nan,np.float32);depth[good]=(K[0,0]*baseline*scale/d[good].astype(float)).astype(np.float32)
        np.save(dest/f'depth_m/{stem}.npy',depth,allow_pickle=False)
        loaded=np.load(dest/f'depth_m/{stem}.npy',allow_pickle=False);np.testing.assert_array_equal(depth,loaded)
        row=dict(row_index=i,frame=int(f),timestamp_utc_s=float(left['t_capture'][i]),relative_time_s=float(left['relative_time_s'][i]),valid=int(left['valid'][i]),
            rgb_path=f'rgb/{stem}.jpg',disparity_path=f'disparity/{stem}.png',depth_m_path=f'depth_m/{stem}.npy',depth_valid_pixels=int(good.sum()),review_required=1)
        if 'right' in sides:row['right_valid']=int(trajectories['right']['valid'][i])
        rows.append(row);valid_pixels+=int(good.sum());proof.append(dict(frame=int(f),rgb_sha256=digest(rgb),disparity_sha256=digest(disp)))
    with (dest/'frames.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    flags=dict(frame=frame,valid=left['valid'],manual_review_required=np.zeros(n,bool),tracker_position_interpolated=np.zeros(n,bool),automated_pose_review=np.ones(n,bool),review_required=np.ones(n,bool))
    for side,z in trajectories.items():flags[f'valid_{side}']=z['valid'];flags[f'emf_confidence_{side}']=z[f'emf_confidence_{side}']
    np.savez_compressed(dest/'quality_flags.npz',**flags)
    review=dict(status='initial_calibration_mapping_pending_visual_reconstruction',sides=sides,review_required_frames=n,
        wrist='Tracker position plus per-take calibrated offset; palm-IMU orientation. Not SAM3/HaWoR/depth refined.',
        finger='Original-cadence SDK retargeting, then angle interpolation; 1.3 finger curl / 1.5 thumb MCP-IP, clamped to model limits.',
        flags='All frames require visual wrist review. Numerical valid is availability, not alignment. Inspect EMF for raw finger reliability.',
        reconstruction='Will be produced separately; this initial mapping is not a reconstructed hand/object result.')
    write(dest/'quality_review.json',review)
    write(dest/'rgbd_provenance.json',dict(source_repo='LIDAR-GT/wuji-glove-demo',source_revision=revision,source_prefix=f'tmp/{session.name}',
        source_frames=proof,conversion=cal,depth_valid_pixels=valid_pixels,raw_recording_hashes=info['source_sha256']))
    validation=dict(frames=n,sides=sides,original_glove_joints_preserved=True,robot_pose_roundtrips_pass=True,approved_curl_values_verified=True,
        all_rgb_and_disparity_decoded=True,all_depth_arrays_verified=True,capture_times_and_camera_poses_match=True,review_flags_present=True)
    write(dest/'validation.json',validation)
    shutil.copy2(session/'processed/sync_report.json',dest/'sync_report.json')
    (dest/'README.md').write_text(f'# {session.name}\n\nInitial robot mapping before visual reconstruction. All wrist frames require review.\n\n'
        'Use `left_trajectory.npz` / `.csv` / `.json` with the existing root reader. Bimanual takes also have `right_trajectory.*` with the same per-hand field conventions and right-prefixed joint names. Row i in either trajectory matches row i in `frames.csv`. RGB-D is shared by both hands.\n\n'
        'The wrist uses this recording\'s tracker/palm-IMU calibration. Fingers use recorded Wuji skeletons through the SDK, then angle interpolation and the shared 1.3/1.5 curl configuration. No image/depth wrist refinement has been applied. Raw articulation is retained in local-joint fields; unaugmented robot targets are `qpos_unaugmented`.\n\n'
        'Transforms T_A_B map B into A; metres, radians, xyzw quaternions. The recording world is not a physical robot base calibration. `valid` means finite available inputs. Every frame is flagged `review_required`; EMF confidence remains available. These are reference targets, not measured robot states or executable arm commands.\n\n'
        'Depth is float32 camera Z in metres from original disparity: fx × baseline × disparity_scale / PNG. Zero disparity becomes NaN; no range cutoff or hole filling. See `rgbd_calibration.json`, `rgbd_provenance.json`, trajectory provenance and `quality_review.json`. No raw PC logs, model checkpoints or intermediate inference files are included.\n')
    return dict(take=int(session.name.rsplit('_',1)[1]),session=session.name,directory=session.name,action='cap_twist' if session.name.startswith('cap_') else 'rack_pickup',
        sides=sides,frames=n,source_frame_range=frame[[0,-1]].tolist(),duration_s=float(np.ptp(left['t_capture'])),clamped_joint_values=clamped,thumb_clamped_values=thumb_clamped,
        rgb_frames=n,depth_frames=n,disparity_frames=n,depth_calibration='rgbd_calibration.json',quality_review='quality_review.json',review_required_frames=n,
        wrist_status='calibration_based_not_image_refined')


def initial_mapping_card(card, manifest):
    """Keep one current overview when publishing several additive batches."""
    card=card.replace('The dataset contains **21 left-hand pipette demonstrations (10,618 frames)**:', 'The original visually refined release contains **21 left-hand pipette demonstrations (10,618 frames)**:')
    phrase='For the original 21 takes, '
    while phrase+phrase in card:card=card.replace(phrase+phrase,phrase)
    if phrase+'Wuji SDK skeleton samples provide local glove articulation' not in card:
        card=card.replace('Wuji SDK skeleton samples provide local glove articulation',phrase+'Wuji SDK skeleton samples provide local glove articulation')
    card=re.sub(r'## (?:December 1: initial robot mappings|Initial robot mappings)\n.*?(?=## Contents and loading)', '', card, flags=re.S)
    initial=[x for x in manifest['takes'] if x.get('wrist_status')=='calibration_based_not_image_refined']
    frames=sum(x['frames'] for x in initial)
    section=f'## Initial robot mappings\n\nAdded **{len(initial)} recordings / {frames:,} frames**, for **{len(manifest["takes"])} recordings / {manifest["total_frames"]:,} frames** in the root trajectory index. These additions have calibration-based wrist poses and have **not** undergone visual hand/object reconstruction. Every new frame is flagged for wrist review. Existing takes and object-pose results are preserved.\n\n'
    section+='| Recording | Hands | Frames |\n|---|---|---|\n'
    for x in initial:section+=f'| [{x["session"]}]({x["session"]}) | {", ".join(x["sides"])} | {x["frames"]} |\n'
    section+='\nThe new takes use per-take head-motion camera synchronization and tracker/palm-IMU wrist calibration. SDK finger mapping and curl scales remain the same. `left_trajectory.*` retains the existing reader schema; cap-twist takes additionally provide `right_trajectory.*` with right-hand joint names, the same 20-joint ordering and identical RGB-D row indexing. Inspect `quality_review.json` and `quality_flags.npz`. Only robot trajectories, aligned RGB/disparity/depth, calibration and provenance are published here; raw recordings remain under `tmp/`.\n\n'
    assert card.count('## Contents and loading')==1
    return card.replace('## Contents and loading',section+'## Contents and loading')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True);args=p.parse_args();work=args.work.resolve();out=work/'upload';out.mkdir(exist_ok=True)
    inv=json.loads((work/'remote_tmp.json').read_text());names=sorted({x['path'].split('/')[1] for x in inv['files'] if x['size'] is not None})
    previous=json.loads((work/'remote_manifest.json').read_text());assert not set(names)&{x['directory'] for x in previous['takes']}
    spec=importlib.util.spec_from_file_location('published_reader',work/'remote_read_rgbd.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    results=[]
    for name in names:
        print('Staging',name,flush=True);item=stage_take(ROOT/'demo_data'/name,out,inv['revision'])
        for i in [0,item['frames']//2,item['frames']-1]:
            sample=reader.load_sample(out/name,i);assert sample['depth_m'].shape==(480,640) and sample['qpos'].shape==(20,)
        results.append(item);print('Validated',name,item['frames'],'frames',flush=True)
    manifest=previous.copy();manifest['takes']=previous['takes']+results;total=sum(x['frames'] for x in manifest['takes']);added=sum(x['frames'] for x in results)
    manifest.update(total_frames=total,total_clamped_joint_values=sum(x['clamped_joint_values'] for x in manifest['takes']),
        contents='Original pipette reconstructions plus initial rack-pickup and bimanual cap-twist robot mappings, with aligned RGB-D.',
        additional_hands='cap_twist takes include right_trajectory.* using the same schema; shared config names and root reader default to the left hand.')
    manifest['rgb']['total_images']=total;manifest['rgbd']['total_pairs']=total
    manifest['updates']=previous.get('updates',[])+[dict(date='2026-12-01',added_sessions=names,added_frames=added,
        method='Initial per-take tracker/palm-IMU wrist calibration + original Wuji SDK retargeting. Visual hand/object reconstruction is separate.',source_revision=inv['revision'])]
    write(out/'manifest.json',manifest)
    (out/'README.md').write_text(initial_mapping_card((work/'remote_README.md').read_text(),manifest))
    checks={line.split('  ',1)[1]:line.split('  ',1)[0] for line in (work/'remote_checksums.sha256').read_text().splitlines() if line.strip()}
    inventory=[]
    for path in sorted(out.rglob('*')):
        if not path.is_file() or '.cache' in path.parts or path.name=='checksums.sha256':continue
        rel=str(path.relative_to(out));h=digest(path);checks[rel]=h;inventory.append(dict(path=rel,bytes=path.stat().st_size,sha256=h))
    index=out/'checksums.sha256';index.write_text(''.join(f'{h}  {rel}\n' for rel,h in sorted(checks.items())))
    inventory.append(dict(path='checksums.sha256',bytes=index.stat().st_size,sha256=digest(index)))
    write(work/'upload_inventory.json',inventory)
    write(work/'staging_validation.json',dict(all_checks_pass=True,published_reader_first_middle_last_samples_pass=True,new_recordings=names,
        added_frames=added,total_frames=total,total_takes=len(manifest['takes']),new_files=len(inventory),new_bytes=sum(x['bytes'] for x in inventory)))
    print('Staging complete',len(results),added,'frames',flush=True)

if __name__=='__main__':main()
