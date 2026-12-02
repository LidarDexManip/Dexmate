#!/usr/bin/env python3
"""Combine selected fitted wrists and SDK finger targets, without hardware IO."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.retarget_pickup_hands import align, digest
from wuji_teleop.simulation import MODEL_DIR, joint_names
from wuji_teleop.retarget import augment_finger_curl, CURL_JOINT_INDICES


def palm_basis(points):
    """Right-handed basis from wrist, index MCP, middle MCP, pinky MCP."""
    wrist, index, middle, pinky = np.asarray(points)
    z = middle - wrist
    z /= np.linalg.norm(z)
    x = index - pinky
    x -= z * np.dot(x, z)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def build(session, curl_scale=1.0, thumb_curl_scale=None, *, side="left"):
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    thumb_curl_scale = curl_scale if thumb_curl_scale is None else thumb_curl_scale
    selection_path = session / 'analysis/selected_result.json'
    selection = json.loads(selection_path.read_text())
    source = session / selection['selected_run'] / 'reference_trajectory.npz'
    with np.load(source) as archive:
        ref = dict(archive)
    manual_review_path = source.parent / 'manual_review_flags.npz'
    extra_sources = []
    if manual_review_path.exists():
        with np.load(manual_review_path) as review:
            np.testing.assert_array_equal(review['frame'], ref['frame'])
            for key in review.files:
                if key != 'frame':
                    ref['manual_' + key] = review[key]
        extra_sources.append(manual_review_path)
    folder = session / 'processed/robot_hand'
    raw_path = folder / f'{side}_raw.npz'
    with np.load(raw_path) as raw:
        names = raw['joint_names']
        np.testing.assert_array_equal(names, joint_names(side))
        q, qvalid = align(raw['timestamp_utc_s'], raw['qpos'], raw['valid'], ref['t_capture'])

    model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / f'{side}.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot_palm = np.array([data.xpos[model.body(n).id] for n in
                          (f'{side[0]}_wrist', f'{side[0]}_index_finger_proximal',
                           f'{side[0]}_middle_finger_proximal', f'{side[0]}_pinky_proximal')])
    glove_palm = np.median(ref[f'joints_local_{side}'][ref[f'valid_{side}']][:, [0,5,9,17]], axis=0)
    mount = np.eye(4)
    mount[:3,:3] = palm_basis(glove_palm) @ palm_basis(robot_palm).T
    # Both origins represent the wrist. No physical flange/tool offset is inferred.
    wrist = ref[f'T_world_wrist_{side}'] @ mount
    valid = ref[f'valid_{side}'] & qvalid & np.isfinite(wrist).all(axis=(1,2))
    if not valid.any():
        raise ValueError('No valid combined trajectory frames')
    first = np.flatnonzero(valid)[0]
    relative = np.linalg.inv(wrist[first]) @ wrist
    camera = np.linalg.inv(ref['T_world_camera']) @ wrist
    quaternion = np.full((len(wrist),4),np.nan)
    quaternion[valid] = Rotation.from_matrix(wrist[valid,:3,:3]).as_quat()
    # Resolve the double cover for continuous quaternion sequences.
    previous = None
    for i in np.flatnonzero(valid):
        if previous is not None and quaternion[i] @ quaternion[previous] < 0:
            quaternion[i] *= -1
        previous = i
    pose = np.column_stack((wrist[:,:3,3],quaternion))
    pose[~valid] = np.nan
    q[~valid] = np.nan
    R = wrist[valid,:3,:3]
    np.testing.assert_allclose(R.transpose(0,2,1) @ R, np.broadcast_to(np.eye(3), R.shape), atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-8)
    np.testing.assert_allclose(ref['T_world_camera'][valid] @ camera[valid],wrist[valid],atol=1e-9)
    np.testing.assert_allclose(wrist[first] @ relative[valid],wrist[valid],atol=1e-9)
    limits = np.array([model.jnt_range[model.joint(n).id] for n in names])
    assert np.all(q[valid] >= limits[:,0]-1e-6) and np.all(q[valid] <= limits[:,1]+1e-6)
    original_q = q.copy()
    requested_q = augment_finger_curl(q, curl_scale, thumb_scale=thumb_curl_scale)
    q = augment_finger_curl(q, curl_scale, thumb_scale=thumb_curl_scale, lower=limits[:,0], upper=limits[:,1])
    clipped = valid[:,None] & (np.abs(q-requested_q) > 1e-10)
    if curl_scale != 1.0 or thumb_curl_scale != 1.0:
        variant = 'curl_' + format(curl_scale, '.6g').replace('.', 'p')
        if thumb_curl_scale != curl_scale:
            variant += '_thumb_' + format(thumb_curl_scale, '.6g').replace('.', 'p')
        folder = folder / variant
        folder.mkdir(parents=True, exist_ok=True)
    calibration_path = source.parent / 'processed/synced.npz'
    with np.load(calibration_path) as calibration:
        np.testing.assert_array_equal(calibration['frame'], ref['frame'])
        K, image_size = calibration['K'], calibration['image_size']
    result = dict(ref)
    result.update(qpos=q, joint_names=names, valid=valid, finger_valid=qvalid,
                  qpos_unaugmented=original_q, curl_scale=np.array(curl_scale),
                  thumb_curl_scale=np.array(thumb_curl_scale),
                  curl_joint_indices=np.array(CURL_JOINT_INDICES), curl_limit_clipped=clipped,
                  K=K, image_size=image_size,
                  T_glove_robot=mount, T_world_robot_wrist=wrist,
                  T_camera_robot_wrist=camera, T_initial_robot_wrist=relative,
                  robot_wrist_pose_xyzw=pose, initial_valid_index=np.array(first),
                  timestamp_utc_s=ref['t_capture'], relative_time_s=ref['t_capture']-ref['t_capture'][0],
                  robot_hand_model=np.array('WujiHand2'),
                  robot_trajectory_description=np.array('Recording-world wrist pose plus 20 SDK joint targets; geometric palm-frame alignment, coincident wrist origins'))
    np.savez_compressed(folder / f'{side}_trajectory.npz', **result)
    with (folder / f'{side}_trajectory.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame','timestamp_utc_s','relative_time_s','valid',
                         'wrist_x_m','wrist_y_m','wrist_z_m','wrist_qx','wrist_qy','wrist_qz','wrist_qw']+names.tolist())
        for i in range(len(q)):
            writer.writerow([ref['frame'][i],ref['t_capture'][i],result['relative_time_s'][i],int(valid[i])]
                            +pose[i].tolist()+q[i].tolist())
    report = dict(side=side, source=str(source.relative_to(ROOT)), selection=selection['selected_run'],
                  source_review_status=selection.get('status'),
                  source_visual_review=selection.get('visual_review'),
                  augmentation=dict(curl_scale=curl_scale, thumb_curl_scale=thumb_curl_scale,
                      rule='Signed angle multiplied about zero, then clamped to robot joint limits; only thumb MCP/IP and other fingers MCP flex/PIP/DIP.',
                      scaled_joint_names=names[list(CURL_JOINT_INDICES)].tolist(),
                      clipped_values=int(clipped.sum()), clipped_frames=int(clipped.any(axis=1).sum())),
                  frames=len(q), valid_frames=int(valid.sum()), frame_range=[int(ref['frame'][0]),int(ref['frame'][-1])],
                  duration_s=float(np.ptp(ref['t_capture'])),
                  convention='T_A_B maps B-local column vectors into A. metres/radians; quaternion xyzw.',
                  world='Recording-specific x forward, y left, z up; not calibrated to robot base.',
                  wrist_mapping='Constant rotation matching neutral robot palm basis to median recorded glove palm basis (wrist/index/middle/pinky MCP); zero translation, coincident wrist origins. Anatomical estimate, not physical mount calibration.',
                  T_glove_robot=mount.tolist(), robot_palm_landmarks=robot_palm.tolist(), glove_palm_landmarks=glove_palm.tolist(),
                  fingers='Raw-rate SDK output interpolated at selected fitted trajectory t_capture, not older video timestamps.',
                  validity=f'valid combines source valid_{side} and finger interpolation validity; original RGB/depth/EMF/review flags retained.',
                  schema={'qpos':'N x 20 radians, firmware order; names in joint_names',
                          'T_world_robot_wrist':'N x 4 x 4, robot root in recording world',
                          'T_camera_robot_wrist':'N x 4 x 4, robot root in RGB camera frame',
                          'T_initial_robot_wrist':'N x 4 x 4, relative to first valid robot wrist pose',
                          'robot_wrist_pose_xyzw':'N x 7: x,y,z,qx,qy,qz,qw',
                          'T_glove_robot':'4 x 4, constant robot-root to glove-wrist basis mapping',
                          'other_fields':'Preserved from selected reference_trajectory.npz; glove quantities retain original names'},
                  checks={'rigid_rotations':True,'camera_roundtrip':True,'relative_roundtrip':True,'finger_joint_limits':True},
                  source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [source,raw_path,selection_path,calibration_path,ROOT/'scripts/build_pickup_hand_trajectory.py',ROOT/'wuji_teleop/retarget.py',*extra_sources]})
    (folder / f'{side}_trajectory.json').write_text(json.dumps(report,indent=2)+'\n')
    review_count = int(np.asarray(ref.get(f'manual_review_required_{side}', []), dtype=bool).sum())
    repair_count = int(np.asarray(ref.get(f'tracker_position_interpolated_{side}', []), dtype=bool).sum())
    (folder / ('README.txt' if side == 'left' else 'README_right.txt')).write_text(
        f'{session.name}: Wuji Hand 2 {side} wrist and finger trajectory\n\n'
        f'Files: {side}_trajectory.npz (complete arrays and quality flags),\n'
        f'{side}_trajectory.csv (wrist xyzw pose and 20 joint angles), and\n'
        f'{side}_trajectory.json (configuration, provenance and numerical checks).\n\n'
        f'Curl multipliers: other fingers {curl_scale:g}x; thumb MCP/IP {thumb_curl_scale:g}x.\n'
        'Only MCP flexion, PIP and DIP of index/middle/ring/pinky, and thumb MCP/IP\n'
        'are multiplied about zero, then clamped to model joint limits. Finger\n'
        'abduction and both thumb CMC coordinates are unchanged. Wrist motion is unchanged.\n'
        'qpos_unaugmented retains original interpolated targets; curl_limit_clipped\n'
        'identifies joint-limit clamping. Joint order is in joint_names.\n\n'
        'Position: metres. Joint angles: radians. Quaternion: x,y,z,w.\n'
        'T_A_B maps B-local column vectors into A. The world is recording-specific\n'
        '(x forward, y left, z up), not calibrated to a physical robot base.\n'
        'T_world_robot_wrist gives the full wrist pose; T_initial_robot_wrist is\n'
        'relative to its first valid pose. The glove-to-robot palm alignment is an\n'
        'anatomical estimate with coincident wrist origins, not flange calibration.\n'
        'Frame IDs refer to original stereo/left JPEG filenames; t_capture is UTC seconds.\n\n'
        f'Source: {selection["selected_run"]}/reference_trajectory.npz\n'
        f'Source review status: {selection.get("status", "unspecified")}\n'
        f'Frames: {len(q)}; numerically valid: {int(valid.sum())}.\n'
        f'Manually flagged review frames: {review_count}; repaired tracker positions: {repair_count}.\n'
        'valid means available finite inputs, not verified alignment or execution safety.\n'
        'Inspect RGB, EMF, pose-review and tracker-repair flags retained in the NPZ.\n'
        'Manual review flags, where present, are prefixed manual_. Full source review\n'
        f'notes are in {side}_trajectory.json. No arm IK or collision checking is performed.\n'
        'No archive or video is generated by this conversion.\n')
    robot_folder = session / 'processed/robot_hand'
    relative_output = folder.relative_to(robot_folder)
    (robot_folder / ('README.txt' if side == 'left' else 'README_right.txt')).write_text(
        f'Selected full robot trajectory for {session.name}\n\n'
        f'Use: {relative_output}/{side}_trajectory.npz\n'
        f'CSV: {relative_output}/{side}_trajectory.csv\n'
        f'Configuration and source hashes: {relative_output}/{side}_trajectory.json\n'
        f'Field conventions and quality notes: {relative_output}/{"README.txt" if side == "left" else "README_right.txt"}\n\n'
        f'Other finger curl: {curl_scale:g}x; thumb MCP/IP: {thumb_curl_scale:g}x.\n'
        'These files contain the fitted wrist trajectory and all 20 finger joints.\n'
        f'{side}_raw.* and {side}_video.* are unaugmented finger-only intermediates.\n'
        'The word video in an intermediate filename means RGB-frame-aligned\n'
        'numerical samples; the converter does not render a video.\n'
        'Older variant directories, where present, are previous configurations.\n')
    print(f'{session.name}: {valid.sum()}/{len(valid)} full poses, frames {report["frame_range"]}',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sessions',nargs='+',type=Path)
    p.add_argument('--side',choices=('left','right'),default='left')
    p.add_argument('--curl-scale',type=float,default=1.0)
    p.add_argument('--thumb-curl-scale',type=float,help='Override thumb MCP/IP multiplier, relative to original angles')
    args = p.parse_args()
    for session in args.sessions:
        build(session.resolve(), curl_scale=args.curl_scale, thumb_curl_scale=args.thumb_curl_scale, side=args.side)
