"""Flag gross fitted-pose/image conflicts without changing recorded geometry.

This is a conservative review flag, not a calibrated accuracy score. A visible
glove with most predicted fingertips far outside its mask is unsuitable as a
reference until reviewed, even when the tracker stream contains finite poses.
"""
from pathlib import Path
import json
import cv2
import numpy as np
from .glove_depth import sha256
from .wrist_multisensor import TIPS, project, sample_distance


def mask_disagreement(camera_joints, K, mask):
    field=cv2.distanceTransform((mask==0).astype(np.uint8),cv2.DIST_L2,5)
    tips=np.asarray(camera_joints)[TIPS]
    error=sample_distance(field[None],np.zeros(5,int),project(tips,K))
    error[tips[:,2]<=.05]=1000.
    return float(np.median(error))


def audit(root, threshold_px=80.):
    """Keep original fitted archives; change validity flags only in active ones."""
    root=Path(root);z=dict(np.load(root/'processed/synced.npz'))
    report=json.loads((root/'report.json').read_text());source=Path(report['source'])
    support=np.load(source/'hawor_sam3_boxes/observation_support.npz')['detected']
    result=dict(method='Median fitted fingertip distance outside SAM3 glove/tool mask',
                threshold_px=threshold_px,meaning='Review required; no pose or finger coordinate is edited',
                implementation_sha256=sha256(Path(__file__)),models={})
    old_report=root/'pose_quality.json'
    previous=json.loads(old_report.read_text()) if old_report.exists() else None
    for stem in ('fusion_rgb','fusion'):
        for j,side in enumerate(('left','right')):
            if side not in report.get('selected_sides',('left','right')):continue
            path=root/'processed'/f'{stem}_{side}.npz'
            model=dict(np.load(path));name=f'{stem}_{side}'
            if 'pose_review_flag' in model:
                if previous is None or previous['implementation_sha256']!=result['implementation_sha256'] or previous['threshold_px']!=threshold_px:
                    raise ValueError('Different pose-quality audit; restore the pre_quality archive before changing settings')
                result['models'][name]=previous['models'][name]
                continue
            error=np.full(len(z['frame']),np.nan)
            for i in np.flatnonzero(support[j]):
                folder=source/'video_segmentation/masks'/f'frame_{i:06d}_masks'
                mask=cv2.imread(str(folder/f'{side}_hand_0.png'),0)
                if mask is None:raise ValueError(f'Missing SAM3 mask {folder}')
                for tool in folder.glob('*.png'):
                    if 'hand' not in tool.name:mask|=cv2.imread(str(tool),0)
                C=z['T_world_camera'][i]
                camera=(model['joints21'][i]-C[:3,3])@C[:3,:3]
                error[i]=mask_disagreement(camera,z['K'],mask)
            flagged=np.isfinite(error)&(error>threshold_px)
            model['measurement_valid']=model['valid'].copy()
            model['pose_review_flag']=flagged
            model['pose_mask_error_px']=error
            model['valid']=model['valid']&~flagged
            backup=root/'processed/pre_quality'/path.name;backup.parent.mkdir(exist_ok=True)
            if backup.exists():raise ValueError(f'Unfinished quality audit: {backup}')
            before=sha256(path)
            temporary=path.with_suffix('.quality.npz');np.savez_compressed(temporary,**model)
            path.replace(backup);temporary.replace(path)
            result['models'][name]=dict(flagged_frames=int(flagged.sum()),
                source_frames=z['frame'][flagged].tolist(),input_sha256=before,output_sha256=sha256(path),
                original_archive=str(backup))
            # Save after each archive so interruption does not lose provenance.
            old_report.write_text(json.dumps(result,indent=2)+'\n')
            print('Pose quality',name,':',int(flagged.sum()),'frames require review',flush=True)
    old_report.write_text(json.dumps(result,indent=2)+'\n')
    return result
