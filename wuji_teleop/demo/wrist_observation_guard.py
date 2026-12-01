"""Reject image pose failures in tracker-local coordinates before wrist fitting.

A short moving median alone accepts a sustained wrong pose. This guard also
uses a robust whole-clip mounting consensus. It assumes most image estimates
belong to the same mounting mode; its thresholds are heuristics, not calibrated
uncertainties. Real tracker motion is removed before any of these checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class GuardSettings:
    reject_angle_deg: float = 65.
    reject_offset_m: float = .090
    reject_length_change_m: float = .070
    temporal_angle_deg: float = 20.
    temporal_offset_m: float = .025
    anchor_position_sigma_m: float = .050
    anchor_rotation_sigma_deg: float = 15.
    rotation_free_deg: float = 60.
    rotation_barrier_sigma_deg: float = 5.
    length_free_m: float = .035
    length_barrier_sigma_m: float = .005
    offset_free_m: float = .060
    offset_barrier_sigma_m: float = .010
    mask_reject_px: float = 20.


def rotation_center(matrices):
    """Huber center on SO(3), independent of quaternion signs / Euler wrapping."""
    rotations = Rotation.from_matrix(matrices)
    center = rotations.mean()
    for _ in range(30):
        delta = (rotations * center.inv()).as_rotvec()
        angle = np.linalg.norm(delta, axis=1)
        weight = np.minimum(1., np.deg2rad(20.) / np.maximum(angle, 1e-12))
        step = np.average(delta, axis=0, weights=weight)
        center = Rotation.from_rotvec(step) * center
        if np.linalg.norm(step) < 1e-9:
            break
    return center.as_matrix()


def guard_observations(offset, mount_rotation, raw_mount_rotation, supported,
                       times, settings=None, window=45, mask_error_px=None):
    """Return hard rejection flags, image weights and bidirectional mount anchors.

    Only trusted image seeds contribute to anchors. Rejected observations and
    infilled tails cannot bias their interpolation or smoothing. SAM3/depth
    support is deliberately not an input: those remain independent evidence.
    """
    settings = settings or GuardSettings()
    supported = np.asarray(supported, bool)
    n = len(offset)
    ids = np.flatnonzero(supported)
    if len(ids) < 4:
        raise ValueError('Need at least four real image observations for mounting consensus')
    reference = rotation_center(mount_rotation[ids])
    relative = Rotation.from_matrix(mount_rotation @ reference.T)
    raw_relative = Rotation.from_matrix(raw_mount_rotation @ reference.T)
    angle = np.maximum(relative.magnitude(), raw_relative.magnitude())
    central = supported & (angle < np.deg2rad(40.))
    if central.sum() < 4:
        raise ValueError('No coherent mounting orientation; inspect image estimates')
    translation = np.median(offset[central], axis=0)
    length = float(np.median(np.linalg.norm(offset[central], axis=1)))
    distance = np.linalg.norm(offset-translation, axis=1)
    length_error = abs(np.linalg.norm(offset, axis=1)-length)
    # Reason bits: 1 rotation mode, 2 offset displacement, 4 link length,
    # 8 sharp local innovation, 16 unavailable image estimate.
    seed_reason = np.zeros(n, np.uint8)
    seed_reason[angle > np.deg2rad(settings.reject_angle_deg)] |= 1
    seed_reason[distance > settings.reject_offset_m] |= 2
    seed_reason[length_error > settings.reject_length_change_m] |= 4
    seed_reason[~supported] = 16
    preliminary = supported & (seed_reason == 0)
    if preliminary.sum() < 4:
        raise ValueError('Too few consistent mounting seeds')
    pids = np.flatnonzero(preliminary)
    rotvec = relative.as_rotvec()
    initial = np.c_[offset, rotvec]
    clean = np.stack([np.interp(times, times[pids], initial[pids, j]) for j in range(6)], axis=1)
    median = median_filter(clean, size=(window, 1), mode='nearest')
    local_angle = (relative * Rotation.from_rotvec(median[:, 3:]).inv()).magnitude()
    local_distance = np.linalg.norm(offset-median[:, :3], axis=1)
    innovation = np.sqrt((local_distance/settings.temporal_offset_m)**2 +
                         (local_angle/np.deg2rad(settings.temporal_angle_deg))**2)
    local_weight = 1/(1+innovation**4)
    # A bad metric RGB seed does not imply bad 2-D bearings. Exclude its
    # translation from mounting anchors, but retain image landmarks unless
    # orientation or independent mask evidence also contradicts them.
    reason = seed_reason & np.uint8(1|16)
    reason[supported & (local_weight < .05) & (local_angle > np.deg2rad(45.))] |= 8
    mask_error_px = np.zeros(n) if mask_error_px is None else np.asarray(mask_error_px)
    reason[supported & (mask_error_px > settings.mask_reject_px)] |= 32
    accepted = supported & (reason == 0)
    weight = np.where(accepted, local_weight, 0.)
    trusted = accepted & (seed_reason == 0) & (weight >= .5) & (angle < np.deg2rad(55.))
    tids = np.flatnonzero(trusted)
    if len(tids) < 4:
        raise ValueError('Too few trusted mounting anchors; refusing blind propagation')
    anchor_t = np.stack([np.interp(times, times[tids], offset[tids, j]) for j in range(3)], axis=1)
    anchor_R = Slerp(times[tids], Rotation.from_matrix(mount_rotation[tids]))(
        np.clip(times, times[tids[0]], times[tids[-1]])).as_matrix()
    anchor_v = Rotation.from_matrix(anchor_R @ reference.T).as_rotvec()
    dt = float(np.median(np.diff(times)))
    anchor = np.c_[anchor_t, anchor_v]
    anchor = median_filter(anchor, size=(11, 1), mode='nearest')
    anchor = gaussian_filter1d(anchor, max(.2/dt, .5), axis=0, mode='nearest')
    # Constant mount outside real observed interval; smoothing cannot invent
    # a drift in an unsupported tail, even if that tail's HaWoR values are huge.
    anchor[:ids[0]] = anchor[ids[0]]
    anchor[ids[-1]+1:] = anchor[ids[-1]]
    return dict(reference_R=reference, center_offset=translation, center_length=length,
                angle_deg=np.rad2deg(angle), offset_error_m=distance,
                length_error_m=length_error, local_angle_deg=np.rad2deg(local_angle),
                local_offset_error_m=local_distance, reason=reason,
                accepted=accepted, trusted=trusted, frame_weight=weight,seed_reason=seed_reason,
                mask_error_px=mask_error_px,anchor=anchor,
                # Missing image observations need the same propagated mount
                # constraint as rejected observations. Smoothness alone can
                # overshoot through a long gap by a full turn.
                anchor_weight=(~accepted).astype(float))


def guard_residuals(x, guard, settings=None):
    settings = settings or GuardSettings()
    weight = np.sqrt(guard['anchor_weight'])[:, None]
    anchor = guard['anchor']
    orientation = Rotation.from_rotvec(x[:, 3:])
    delta = (orientation * Rotation.from_rotvec(anchor[:, 3:]).inv()).as_rotvec()
    return np.concatenate([
        (weight*(x[:, :3]-anchor[:, :3])/settings.anchor_position_sigma_m).ravel(),
        (weight*delta/np.deg2rad(settings.anchor_rotation_sigma_deg)).ravel(),
        np.maximum(orientation.magnitude()-np.deg2rad(settings.rotation_free_deg), 0.) /
            np.deg2rad(settings.rotation_barrier_sigma_deg),
        np.maximum(abs(np.linalg.norm(x[:, :3], axis=1)-guard['center_length'])-
                   settings.length_free_m, 0.) / settings.length_barrier_sigma_m,
        np.maximum(np.linalg.norm(x[:, :3]-guard['center_offset'], axis=1)-
                   settings.offset_free_m, 0.) / settings.offset_barrier_sigma_m,
    ]) / np.sqrt(len(x))
