#!/usr/bin/env python3
"""Offline glove recordings -> Wuji Hand 2 targets using WujiRetargeter.

Run from the repository root:
  .venv/bin/python scripts/retarget_pickup_hands.py demo_data/left_pipette_pickup_{1..5}

Writes raw-rate and video-aligned NPZ/CSV files under each take's
processed/robot_hand/. Invalid samples remain NaN with valid=False. These are
retargeted position targets, not measured robot states or collision-checked
hardware commands. No devices are discovered, connected, or commanded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

os.environ["WUJI_TELEMETRY_DISABLE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from wuji_teleop.demo.log import load
from wuji_teleop.retarget import WujiRetargeter


def joint_names(side):
    names = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"]
    for finger in ("index_finger", "middle_finger", "ring_finger", "pinky"):
        names.extend(f"{finger}_{j}" for j in ("mcp_flex", "mcp_abd", "pip", "dip"))
    return np.array([f"{side[0]}_{name}" for name in names])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def align(t, q, valid, target, max_gap=0.1):
    """Interpolate only between adjacent valid raw frames, without extrapolation."""
    hi = np.searchsorted(t, target, side="left").clip(0, len(t) - 1)
    lo = (hi - 1).clip(0)
    exact = t[hi] == target
    lo[exact] = hi[exact]
    good = ((target >= t[0]) & (target <= t[-1]) & valid[lo] & valid[hi]
            & (t[hi] - t[lo] <= max_gap))
    result = np.full((len(target), 20), np.nan)
    weight = np.zeros(len(target))
    np.divide(target - t[lo], t[hi] - t[lo], out=weight, where=hi != lo)
    result[good] = q[lo[good]] + weight[good, None] * (q[hi[good]] - q[lo[good]])
    return result, good


def save_csv(path, t, q, valid, names, frames=None):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow((["frame"] if frames is not None else [])
                        + ["timestamp_utc_s", "relative_time_s", "valid"] + names.tolist())
        for i in range(len(t)):
            writer.writerow(([int(frames[i])] if frames is not None else [])
                            + [f"{t[i]:.6f}", f"{t[i]-t[0]:.6f}", int(valid[i])]
                            + [f"{v:.9f}" if valid[i] else "" for v in q[i]])


def convert(session, side):
    raw = load(session / "pc", "glove")
    raw = raw[raw["side"] == (0 if side == "left" else 1)]
    if not len(raw):
        raise ValueError(f"No {side} glove frames in {session}")
    t = raw["stamp_us"].astype(np.float64) / 1e6
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Glove timestamps must be finite and strictly increasing")
    retargeter = WujiRetargeter(side)
    q = np.full((len(raw), 20), np.nan)
    valid = np.zeros(len(raw), bool)
    errors, reset_indices, durations = [], [], []
    for i, row in enumerate(raw):
        if i == 0 or not valid[i-1] or t[i] - t[i-1] > 0.250:
            retargeter.reset()
            reset_indices.append(i)
        start = time.perf_counter()
        try:
            q[i] = retargeter.step(row["keypoints"])
            valid[i] = True
        except Exception as exc:
            errors.append({"index": i, "error": str(exc)})
        durations.append(time.perf_counter() - start)
    if not valid.any():
        raise RuntimeError(f"No frames converted: {errors[:3]}")

    names = joint_names(side)
    output = session / "processed" / "robot_hand"
    output.mkdir(parents=True, exist_ok=True)
    common = dict(joint_names=names, side=np.array(side), hand_model=np.array("WujiHand2"),
                  units=np.array("radians"), joint_order=np.array("firmware"))
    np.savez_compressed(output / f"{side}_raw.npz", **common, timestamp_utc_s=t,
                        received_utc_s=raw["t"], stamp_us=raw["stamp_us"], sequence=raw["seq"],
                        qpos=q, valid=valid, glove_confidence=raw["confidence"])
    save_csv(output / f"{side}_raw.csv", t, q, valid, names)

    sync_path = session / "processed" / "synced.npz"
    with np.load(sync_path) as synced:
        tc, frames = synced["t_capture"], synced["frame"]
        video_q, video_valid = align(t, q, valid, tc)
        video_valid &= synced[f"glove_valid_{side}"]
        video_q[~video_valid] = np.nan
        np.savez_compressed(output / f"{side}_video.npz", **common, frame=frames,
                            timestamp_utc_s=tc, qpos=video_q, valid=video_valid)
        save_csv(output / f"{side}_video.csv", tc, video_q, video_valid, names, frames)

    report = dict(session=session.name, side=side, sdk_version=version("wuji-sdk"),
                  retargeter="wuji_teleop.retarget.WujiRetargeter", hand_model="WujiHand2",
                  semantics="Position targets in radians; firmware finger-major order; not measured states",
                  input="pc/glove.bin keypoints: metres, glove wrist frame, MediaPipe order",
                  processing="One stateful session per take, original sample cadence; no extra filtering or finger substitution",
                  video_alignment="Linear joint-angle interpolation at processed/synced.npz t_capture; no extrapolation; max bracket gap 0.1 s",
                  raw_frames=len(t), raw_valid=int(valid.sum()), video_frames=len(tc),
                  video_valid=int(video_valid.sum()), duration_s=float(t[-1]-t[0]),
                  median_rate_hz=float(1/np.median(np.diff(t))), reset_indices=reset_indices,
                  joint_names=names.tolist(), min_rad=q[valid].min(axis=0).tolist(),
                  max_rad=q[valid].max(axis=0).tolist(),
                  solve_ms_median=float(np.median(durations)*1000),
                  solve_ms_p95=float(np.percentile(durations, 95)*1000), errors=errors,
                  source_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                 [session / "pc/glove.bin", sync_path, ROOT / "wuji_teleop/retarget.py"]})
    (output / f"{side}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{session.name}: raw {valid.sum()}/{len(t)}, video {video_valid.sum()}/{len(tc)} -> {output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--side", choices=("left", "right"), default="left")
    args = parser.parse_args()
    for path in args.sessions:
        convert(path.resolve(), args.side)


if __name__ == "__main__":
    main()
