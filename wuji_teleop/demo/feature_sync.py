"""Estimate RGB-to-XR timing from optical flow on the visible tracker pucks.

Uses raw tracker/head poses and the existing camera calibration, not wrist
fitting or WiLoR. A lag is subtracted from RGB packet arrival times. Writes
diagnostics separately; estimates are not automatically promoted to synced.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import hands
from . import stream_sync as sync
from .headset import to_robot_world, xr_matrix


def raw_pose_streams(root):
    meta = json.loads((root / "pc/meta.json").read_text())
    report = json.loads((root / "processed/sync_report.json").read_text())
    xr, t, clock = sync.xr_streams(root / "pc")
    good = np.isfinite(xr["headset"]).all(axis=1) & (
        np.linalg.norm(xr["headset"][:, 3:], axis=1) > 0.5
    )
    th, head = sync.strictly_increasing(t[good], xr["headset"][good])
    # Camera extrinsics use the original OpenXR head-local axes. Trackers,
    # unlike the head, also rotate their local axes into the robot convention.
    hp = np.array([to_robot_world(xr_matrix(row)) for row in head])
    trackers = {}
    for side, serial in report["trackers"].items():
        tt, raw = sync.tracker_series(xr, t, meta["tracker_serials"].index(serial))
        trackers[side] = (tt, hands.tracker_poses(raw))
    return (th, hp), trackers, clock


def projected_tracker(grid, head, tracker, T_head_camera, K):
    H, hv = hands.interp_poses(*head, grid)
    T, tv = hands.interp_poses(*tracker, grid)
    C = H @ T_head_camera
    p = np.einsum("nji,nj->ni", C[:, :3, :3], T[:, :3, 3] - C[:, :3, 3])
    good = hv & tv & (p[:, 2] > 0.1)
    uv = (p @ K.T)[:, :2] / p[:, 2:]
    uv[~good] = np.nan
    return uv, p[:, 2]


def sample2(grid, values, t):
    return np.column_stack(
        [np.interp(t, grid, values[:, j], left=np.nan, right=np.nan) for j in range(2)]
    )


def extract_flow(root, frames, centres, depths, K, output, diagnostics=True):
    import cv2

    cv2.setNumThreads(2)
    sides = list(centres)
    flows = {s: np.full((len(frames) - 1, 2), np.nan) for s in sides}
    counts = {s: np.zeros(len(frames) - 1, int) for s in sides}
    errors = {s: np.full(len(frames) - 1, np.nan) for s in sides}
    selected = {1850, 1950, 2000, 2150, 2500, 2653, 3200, 3600} if diagnostics else set()
    previous = None
    previous_color = None
    lk = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
    )
    for i, f in enumerate(frames):
        color = cv2.imread(str(root / "stereo/left" / f"{int(f):06d}.jpg"))
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        diagnostic = color.copy()
        if previous is not None:
            hsv = cv2.cvtColor(previous_color, cv2.COLOR_BGR2HSV)
            for side in sides:
                c0, c1 = centres[side][i - 1 : i + 1]
                if not np.isfinite([c0, c1]).all():
                    continue
                radius = int(np.clip(0.045 * K[0, 0] / depths[side][i - 1], 15, 70))
                mask = np.zeros_like(gray)
                cv2.circle(mask, tuple(np.rint(c0).astype(int)), radius, 255, -1)
                # The puck is light and relatively unsaturated; exclude the
                # yellow table and most of the dark glove/background.
                mask[(hsv[:, :, 1] > 140) | (hsv[:, :, 2] < 95)] = 0
                p0 = cv2.goodFeaturesToTrack(
                    previous,
                    mask=mask,
                    maxCorners=60,
                    qualityLevel=0.015,
                    minDistance=3,
                    blockSize=5,
                )
                if p0 is None or len(p0) < 4:
                    continue
                p1, st, _ = cv2.calcOpticalFlowPyrLK(previous, gray, p0, None, **lk)
                back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, previous, p1, None, **lk)
                good = (
                    (st[:, 0] > 0)
                    & (st2[:, 0] > 0)
                    & (np.linalg.norm(back - p0, axis=2)[:, 0] < 0.6)
                )
                good &= np.linalg.norm(p1[:, 0] - c1, axis=1) < radius + 8
                a, b = p0[good, 0], p1[good, 0]
                if len(a) < 4:
                    continue
                flow = b - a
                centre = np.median(flow, axis=0)
                residual = np.linalg.norm(flow - centre, axis=1)
                keep = residual < max(0.6, np.median(residual) * 2.5)
                a, b, flow = a[keep], b[keep], flow[keep]
                if len(a) < 4:
                    continue
                delta = np.median(flow, axis=0)
                if len(a) >= 6:
                    affine, inlier = cv2.estimateAffinePartial2D(
                        a, b, method=cv2.RANSAC, ransacReprojThreshold=1.0
                    )
                    if affine is not None and inlier.sum() >= max(5, 0.75 * len(a)):
                        delta = affine @ np.r_[c0, 1] - c0
                flows[side][i - 1] = delta
                counts[side][i - 1] = len(a)
                errors[side][i - 1] = float(
                    np.median(np.linalg.norm(flow - delta, axis=1))
                )
                if int(f) in selected:
                    cv2.circle(
                        diagnostic,
                        tuple(np.rint(c1).astype(int)),
                        radius,
                        (50, 200, 255),
                        1,
                    )
                    for u, v in zip(a, b):
                        cv2.circle(
                            diagnostic,
                            tuple(np.rint(v).astype(int)),
                            2,
                            (255, 255, 0),
                            -1,
                        )
                        cv2.line(
                            diagnostic,
                            tuple(np.rint(u).astype(int)),
                            tuple(np.rint(v).astype(int)),
                            (50, 255, 50),
                            1,
                        )
        if int(f) in selected:
            cv2.imwrite(str(output / f"features_{int(f):06d}.jpg"), diagnostic)
        previous, previous_color = gray, color
        if i % 300 == 0:
            print("feature tracks", i, "/", len(frames), flush=True)
    return flows, counts, errors


def curve(t0, t1, observed, counts, grid, projected, lags, mask=None):
    valid = np.isfinite(observed).all(axis=1) & (counts >= 4)
    valid &= (t1 - t0 > 0.015) & (t1 - t0 < 0.06)
    if mask is not None:
        valid &= mask
    # Use the same observations at every lag; reject intervals near pose gaps.
    for lag in (lags[0], lags[-1]):
        valid &= np.isfinite(sample2(grid, projected, t0 - lag)).all(axis=1)
        valid &= np.isfinite(sample2(grid, projected, t1 - lag)).all(axis=1)
    indices = np.flatnonzero(valid)
    values = np.full(len(lags), np.nan)
    if len(indices) < 30:
        return values, len(indices)
    y = observed[indices].copy()
    y -= y.mean(axis=0)
    if np.sqrt(np.mean(y * y)) < 0.08:
        return values, len(indices)
    for k, lag in enumerate(lags):
        x = sample2(grid, projected, t1[indices] - lag) - sample2(
            grid, projected, t0[indices] - lag
        )
        x -= x.mean(axis=0)
        ok = np.isfinite(x).all(axis=1)
        if ok.mean() < 0.98:
            continue
        values[k] = np.sum(x[ok] * y[ok]) / max(
            np.linalg.norm(x[ok]) * np.linalg.norm(y[ok]), 1e-12
        )
    return values, len(indices)


def describe_curve(lags, corr, count):
    lag, peak = sync.best_latency(lags, corr)
    if lag is None:
        return {"lag_s": None, "correlation": None, "pairs": count}
    ids = np.flatnonzero(corr >= peak - 0.02)
    return {
        "lag_s": lag,
        "correlation": peak,
        "pairs": count,
        "near_peak_range_s": [float(lags[ids[0]]), float(lags[ids[-1]])],
        "at_search_boundary": bool(np.nanargmax(corr) in (0, len(corr) - 1)),
    }


def run(root, output, diagnostics=True):
    root = Path(root).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(root / "processed/synced.npz") as z:
        K = z["K"]
        T_hc = z["T_head_camera"]
        old_lag = float(z["latency_s"])
    frames, t, _ = sync.read_frames(root / "stereo")
    head, trackers, clock = raw_pose_streams(root)
    grid = np.arange(t[0] - 0.7, t[-1] + 0.3, 0.005)
    projected = {}
    centres = {}
    depths = {}
    for side, tr in trackers.items():
        uv, z = projected_tracker(grid, head, tr, T_hc, K)
        projected[side] = uv
        centres[side] = sample2(grid, uv, t - old_lag)
        depths[side] = np.interp(t - old_lag, grid, z)
    cache = output / "feature_tracks.npz"
    data = dict(np.load(cache)) if cache.exists() else {}
    reusable = (
        int(data.get("version", 0)) == 2
        and np.array_equal(data.get("frame"), frames)
        and np.array_equal(data.get("t_packet"), t)
        and np.array_equal(data.get("K"), K)
        and np.array_equal(data.get("T_head_camera"), T_hc)
    )
    if reusable:
        flows = {s: data[f"flow_{s}"] for s in trackers}
        counts = {s: data[f"count_{s}"] for s in trackers}
        errors = {s: data[f"error_{s}"] for s in trackers}
    else:
        flows, counts, errors = extract_flow(root, frames, centres, depths, K, output, diagnostics=diagnostics)
        data = {
            "frame": frames,
            "t_packet": t,
            "version": np.array(2),
            "K": K,
            "T_head_camera": T_hc,
        }
        for s in trackers:
            data.update(
                {
                    f"flow_{s}": flows[s],
                    f"count_{s}": counts[s],
                    f"error_{s}": errors[s],
                }
            )
        np.savez_compressed(cache, **data)
    lags = np.arange(-0.1, 0.4001, 0.002)
    report = {
        "method": "KLT feature motion on bright tracker pucks vs projected raw XR tracker motion",
        "clock_mapping": clock,
        "old_latency_s": old_lag,
        "lag_convention": "capture = packet arrival - lag",
        "scope": "effective RGB-to-XR alignment; not independent glove processing latency",
        "hands": {},
        "windows": [],
    }
    curves = {}
    mid = (t[:-1] + t[1:]) / 2
    for side in trackers:
        c, n = curve(
            t[:-1], t[1:], flows[side], counts[side], grid, projected[side], lags
        )
        curves[side] = c
        report["hands"][side] = describe_curve(lags, c, n)
        for start in np.arange(t[0], t[-1] - 4, 8):
            mask = (mid >= start) & (mid < start + 8)
            c, n = curve(
                t[:-1],
                t[1:],
                flows[side],
                counts[side],
                grid,
                projected[side],
                lags,
                mask,
            )
            report["windows"].append(
                {
                    "side": side,
                    "start_s": float(start - t[0]),
                    "end_s": float(min(start + 8, t[-1]) - t[0]),
                    **describe_curve(lags, c, n),
                }
            )
    good = [
        w
        for w in report["windows"]
        if w["correlation"] is not None
        and w["correlation"] > 0.75
        and not w["at_search_boundary"]
    ]
    report["high_correlation_window_lag_median_s"] = (
        float(np.median([w["lag_s"] for w in good])) if good else None
    )
    report["high_correlation_window_lag_iqr_s"] = (
        np.percentile([w["lag_s"] for w in good], [25, 75]).tolist() if good else None
    )
    usable = [
        s
        for s in trackers
        if report["hands"][s]["correlation"] is not None
        and report["hands"][s]["correlation"] > 0.75
        and not report["hands"][s]["at_search_boundary"]
    ]
    if usable:
        combined = np.average(
            [curves[s] for s in usable],
            axis=0,
            weights=[report["hands"][s]["pairs"] for s in usable],
        )
        report["combined"] = describe_curve(
            lags, combined, sum(report["hands"][s]["pairs"] for s in usable)
        )
        report["combined"]["near_peak_range_interpretation"] = (
            "Sensitivity range within 0.02 correlation of the peak, not a statistical confidence interval"
        )
        curves["combined"] = combined
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / "lag_curves.npz", lags=lags, **curves)
    if not diagnostics:
        print(json.dumps(report, indent=2), flush=True)
        return report
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)
    for s, c in curves.items():
        axs[0, 0].plot(lags * 1000, c, label=s)
    axs[0, 0].axvline(
        old_lag * 1000, color="black", linestyle=":", label=f"initial {old_lag * 1000:.1f} ms"
    )
    axs[0, 0].set(
        xlabel="RGB lag relative to mapped XR clock (ms)",
        ylabel="2D motion correlation",
    )
    axs[0, 0].legend()
    for s in trackers:
        windows = [
            w
            for w in report["windows"]
            if w["side"] == s and w["correlation"] is not None
        ]
        axs[0, 1].scatter(
            [(w["start_s"] + w["end_s"]) / 2 for w in windows],
            [w["lag_s"] * 1000 for w in windows],
            s=[max(5, w["correlation"] * 45) for w in windows],
            label=s,
        )
    axs[0, 1].set(
        xlabel="Time since first RGB frame (s)", ylabel="8-second window best lag (ms)"
    )
    axs[0, 1].legend()
    for ax, side in zip(axs[1], trackers):
        sel = (frames[:-1] >= 1837) & (frames[:-1] < 2139)
        lag = report["hands"][side]["lag_s"] or old_lag
        pred = sample2(grid, projected[side], t[1:] - lag) - sample2(
            grid, projected[side], t[:-1] - lag
        )
        ax.plot(
            mid[sel] - t[0],
            np.linalg.norm(flows[side][sel], axis=1),
            label="RGB feature displacement",
            lw=1,
        )
        ax.plot(
            mid[sel] - t[0],
            np.linalg.norm(pred[sel], axis=1),
            label="XR projected displacement",
            lw=1,
        )
        ax.set(
            title=side + " forearm-turn interval",
            xlabel="Time (s)",
            ylabel="pixels/frame",
        )
        ax.legend(fontsize=8)
    fig.suptitle("Independent timing check: visible tracker motion, no hand fitting")
    fig.savefig(output / "feature_sync.png", dpi=150)
    print(json.dumps(report, indent=2), flush=True)
    return report


def resample_session(root, output, latency):
    """Re-sample raw streams into a separate candidate; preserve recorded bones.

    Camera and wrist calibration are held fixed. A camera-to-XR lag does not
    measure the glove firmware's processing delay, so no glove-specific delay
    is silently introduced. Frame IDs match the existing analysis archive.
    """
    from scipy.spatial.transform import Rotation
    from .glove_model import nearest_samples

    root, output = Path(root), Path(output)
    if not np.isfinite(latency) or not -0.1 <= latency <= 0.6:
        raise ValueError(
            "Latency must be finite and inside the measured search interval"
        )
    output.mkdir(parents=True, exist_ok=True)
    with np.load(root / "processed/synced.npz", allow_pickle=False) as archive:
        old = dict(archive)
    report = json.loads((root / "processed/sync_report.json").read_text())
    head, trackers, _ = raw_pose_streams(root)
    t = old["t_packet"] - latency
    out = {
        key: old[key]
        for key in (
            "frame",
            "t_packet",
            "K",
            "image_size",
            "baseline_m",
            "disparity_scale",
            "T_head_camera",
            "has_disparity",
        )
    }
    out.update(t_capture=t, latency_s=np.array(latency))
    H, hv = hands.interp_poses(*head, t)
    out.update(T_world_head=H, head_valid=hv, T_world_camera=H @ out["T_head_camera"])
    changes = {}
    for side, tr in trackers.items():
        A, va = hands.interp_poses(*tr, t)
        out[f"tracker_{side}"], out[f"tracker_valid_{side}"] = A, va
        tg, kp, conf = hands.glove_series(root / "pc", side)
        ix, vg = nearest_samples(tg, t)
        local, confidence = kp[ix], conf[ix]
        ti, ir = hands.imu_series(root / "pc", side)
        R, vi = hands.interp_rotation(ti, ir, t)
        q = np.full((len(t), 4), np.nan)
        q[vi] = Rotation.from_matrix(R[vi]).as_quat()
        for name, value in (("glove_keypoints", local), ("glove_confidence", confidence),
                            ("glove_valid", vg), ("imu_quat", q), ("imu_valid", vi),
                            ("glove_source_time", tg[ix])):
            out[f"{name}_{side}"] = value
        calibration = report["wrist_calibration"].get(side)
        if calibration is None:
            # A stationary unused hand may not supply a wrist calibration.
            # Retain measured streams without inventing its world-frame wrist.
            changes[side] = {"valid": 0, "wrist_calibration": "unavailable",
                             "glove_samples": int(vg.sum()), "tracker_samples": int(va.sum())}
            continue
        cal = hands.WristCalibration.from_json(calibration)
        good = va & vg & vi
        W = np.full((len(t), 4, 4), np.nan)
        W[good] = np.eye(4)
        W[good, :3, :3] = cal.Y @ R[good] @ cal.imu_in_wrist.T
        W[good, :3, 3] = A[good, :3, 3] + A[good, :3, :3] @ cal.offset
        world = (
            np.einsum("nij,nvj->nvi", W[:, :3, :3], local - local[:, :1])
            + W[:, None, :3, 3]
        )
        for name, value in (
            ("glove_keypoints", local),
            ("glove_confidence", confidence),
            ("glove_valid", vg),
            ("imu_quat", q),
            ("imu_valid", vi),
            ("keypoints", world),
            ("wrist", W),
            ("hand_valid", good),
            ("glove_source_time", tg[ix]),
        ):
            out[f"{name}_{side}"] = value
        ok = good & old[f"hand_valid_{side}"]
        distance = (
            np.linalg.norm(W[ok, :3, 3] - old[f"wrist_{side}"][ok, :3, 3], axis=1)
            * 1000
        )
        angle = np.rad2deg(
            Rotation.from_matrix(
                W[ok, :3, :3].transpose(0, 2, 1) @ old[f"wrist_{side}"][ok, :3, :3]
            ).magnitude()
        )
        changes[side] = {
            "valid": int(good.sum()),
            "wrist_shift_mm_p50_p95_max": np.percentile(
                distance, [50, 95, 100]
            ).tolist(),
            "wrist_rotation_deg_p50_p95_max": np.percentile(
                angle, [50, 95, 100]
            ).tolist(),
            "nearest_glove_age_ms_max": float(
                np.max(np.abs(tg[ix][good] - t[good])) * 1000
            ),
        }
    np.savez_compressed(output / "synced.npz", **out)
    info = {
        "latency_s": float(latency),
        "previous_latency_s": float(old["latency_s"]),
        "frames": len(t),
        "frame_range": old["frame"][[0, -1]].tolist(),
        "calibration": "Unchanged camera extrinsics, baseline and wrist calibration",
        "skeleton_sampling": "Nearest original SDK sample; no joint interpolation or finger fitting",
        "hands": changes,
    }
    (output / "resample_report.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--resample",
        action="store_true",
        help="Save separate synced.npz using the combined lag",
    )
    a = p.parse_args()
    report = run(a.session, a.output)
    if a.resample:
        if "combined" not in report:
            raise SystemExit(
                "No reliable motion agreement; no candidate synchronization written"
            )
        print(
            json.dumps(
                resample_session(a.session, a.output, report["combined"]["lag_s"]),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
