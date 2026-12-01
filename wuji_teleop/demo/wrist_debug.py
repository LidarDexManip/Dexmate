"""Inspect wrist corrections in tracker and palm frames, without refitting a take.

The position anchor is a tracker-local vector. The orientation anchor is a
correction in the calibrated palm frame: real wrist bending is preserved.
Preview weights shrink the saved correction towards these anchors. This is a
diagnostic preview, not a new optimization of the stereo depth likelihood.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def angles(R):
    """SO(3) geodesic angle in degrees, including NaNs for invalid rows."""
    return np.rad2deg(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def rotation_center(matrices):
    """Robust SO(3) centre; no Euler-angle averaging or quaternion sign issues."""
    centre = Rotation.from_matrix(matrices).mean()
    for _ in range(30):
        residual = (centre.inv() * Rotation.from_matrix(matrices)).as_rotvec()
        weight = 1 / np.maximum(np.linalg.norm(residual, axis=1), 1e-6)
        step = np.average(residual, axis=0, weights=weight)
        centre = centre * Rotation.from_rotvec(step)
        if np.linalg.norm(step) < 1e-7:
            break
    return centre.as_matrix()


class WristSeries:
    """The calibrated anatomical wrist before and after the saved rigid fit.

    The fit rotates about its MANO root, which need not equal the calibrated
    glove wrist. Transform the anatomical wrist around that same pivot instead
    of treating depth_t alone as its displacement.
    """

    def __init__(self, synced, fit, side, reference_frame=None):
        self.z, self.fit, self.side = synced, fit, side
        self.frames = np.asarray(synced["frame"])
        self.tracker = np.asarray(synced[f"tracker_{side}"], float)
        W = np.asarray(synced[f"wrist_{side}"], float)
        self.before, self.before_R = W[:, :3, 3], W[:, :3, :3]
        n = len(W)
        self.correction_R = np.asarray(fit.get("depth_R", np.tile(np.eye(3), (n, 1, 1))), float)
        shift = np.asarray(fit.get("depth_t", np.zeros((n, 3))), float)
        pivot = np.asarray(fit["joints21"], float)[:, 0] - shift if "joints21" in fit else self.before
        self.after = np.einsum("nij,nj->ni", self.correction_R, self.before - pivot) + pivot + shift
        self.after_R = self.correction_R @ self.before_R
        self.offset_before = np.einsum(
            "nji,nj->ni", self.tracker[:, :3, :3], self.before - self.tracker[:, :3, 3]
        )
        self.offset = np.einsum("nji,nj->ni", self.tracker[:, :3, :3], self.after - self.tracker[:, :3, 3])
        self.body_correction = self.before_R.transpose(0, 2, 1) @ self.after_R
        self.valid = (
            np.asarray(synced[f"hand_valid_{side}"], bool)
            & np.asarray(synced[f"tracker_valid_{side}"], bool)
            & np.asarray(fit.get("valid", np.ones(n)), bool)
            & np.isfinite(self.offset).all(1)
            & np.isfinite(self.body_correction).all(axis=(1, 2))
        )
        if not self.valid.any():
            raise ValueError(f"No valid {side} wrist poses")
        self.set_reference(reference_frame)

    def set_reference(self, frame=None):
        if frame is None:
            self.anchor_offset = np.median(self.offset[self.valid], axis=0)
            self.anchor_R = rotation_center(self.body_correction[self.valid])
            self.reference = "median of valid saved fits (not ground truth)"
        else:
            ix = np.flatnonzero(self.frames == frame)
            if not len(ix) or not self.valid[ix[0]]:
                raise ValueError(f"No valid {self.side} pose at stereo frame {frame}")
            self.anchor_offset = self.offset[ix[0]].copy()
            self.anchor_R = self.body_correction[ix[0]].copy()
            self.reference = f"stereo frame {frame} (user reference)"
        self.deviation_mm = np.linalg.norm(self.offset - self.anchor_offset, axis=1) * 1000
        self.angle_from_anchor = angles(self.anchor_R.T @ self.body_correction)

    def preview(self, i, position_weight=0.0, orientation_weight=0.0):
        """One diagnostic pose: 0 = saved fit, 1 = reference offset/correction."""
        if not 0 <= position_weight <= 1 or not 0 <= orientation_weight <= 1:
            raise ValueError("Preview weights must be between zero and one")
        if not self.valid[i]:
            return None
        offset = (1 - position_weight) * self.offset[i] + position_weight * self.anchor_offset
        delta = Rotation.from_matrix(self.anchor_R.T @ self.body_correction[i]).as_rotvec()
        E = self.anchor_R @ Rotation.from_rotvec((1 - orientation_weight) * delta).as_matrix()
        T = self.tracker[i]
        position, R = T[:3, 3] + T[:3, :3] @ offset, self.before_R[i] @ E
        return {
            "position": position,
            "R": R,
            "offset": offset,
            "delta_R": R @ self.after_R[i].T,
            "centre": self.after[i],
        }

    def summary(self, frame=None):
        ok = self.valid

        def percentiles(a):
            return dict(zip(("p50", "p95", "max"), map(float, np.nanpercentile(a[ok], [50, 95, 100]))))

        result = {
            "reference": self.reference,
            "anchor_offset_mm": (self.anchor_offset * 1000).tolist(),
            "valid_frames": int(ok.sum()),
            "wrist_displacement_mm": percentiles(np.linalg.norm(self.after - self.before, axis=1) * 1000),
            "offset_deviation_from_anchor_mm": percentiles(self.deviation_mm),
            "orientation_correction_deg": percentiles(angles(self.correction_R)),
            "orientation_deviation_from_anchor_deg": percentiles(self.angle_from_anchor),
            "offset_length_mm": percentiles(np.linalg.norm(self.offset, axis=1) * 1000),
            "offset_component_p5_p50_p95_mm": np.percentile(
                self.offset[ok] * 1000, [5, 50, 95], axis=0
            ).tolist(),
        }
        if frame is not None:
            ix = np.flatnonzero(self.frames == frame)
            if len(ix) and ok[ix[0]]:
                i = ix[0]
                result["selected"] = {
                    "stereo_frame": int(frame),
                    "synced_index": int(i),
                    "offset_before_mm": (self.offset_before[i] * 1000).tolist(),
                    "offset_fitted_mm": (self.offset[i] * 1000).tolist(),
                    "displacement_world_mm": ((self.after[i] - self.before[i]) * 1000).tolist(),
                    "offset_deviation_mm": float(self.deviation_mm[i]),
                    "orientation_correction_deg": float(angles(self.correction_R[i])),
                    "orientation_deviation_deg": float(self.angle_from_anchor[i]),
                }
        return result


def depth_evidence(vertices, faces, camera, K, depth, *, truncate=0.015):
    """Visible-vertex projective residuals: model Z minus observed Z, in metres.

    Uses the optimizer's facing threshold and 15 mm truncated squared loss.
    This is a surface diagnostic, not a correspondence/segmentation guarantee.
    """
    if depth is None or not np.isfinite(camera).all() or not np.isfinite(vertices).all():
        return None
    T = np.linalg.inv(camera)
    V = np.asarray(vertices) @ T[:3, :3].T + T[:3, 3]
    F = np.asarray(faces, int)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normal = np.zeros_like(V)
    for j in range(3):
        np.add.at(normal, F[:, j], fn)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    facing = np.sum(normal * -V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12), axis=1) > 0.3
    good = facing & (V[:, 2] > 0.05)
    uv = np.zeros((len(V), 2), int)
    uv[good] = np.rint((V[good] @ K.T)[:, :2] / V[good, 2:3]).astype(int)
    h, w = depth.shape
    inside = good & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    obs = np.zeros(len(V))
    obs[inside] = depth[uv[inside, 1], uv[inside, 0]]
    valid = inside & (obs > 0)
    residual = np.full(len(V), np.nan)
    residual[valid] = V[valid, 2] - obs[valid]
    cost = np.ones(len(V))
    cost[valid] = np.minimum((residual[valid] / truncate) ** 2, 1)
    return {
        "uv": uv,
        "valid": valid,
        "residual_m": residual,
        "facing_vertices": int(facing.sum()),
        "matched_vertices": int(valid.sum()),
        "coverage": float(valid.sum() / max(1, facing.sum())),
        "loss": float(cost[facing].mean()) if facing.any() else None,
        "median_mm": float(np.median(residual[valid]) * 1000) if valid.any() else None,
        "within_15mm": float((np.abs(residual[valid]) < truncate).mean()) if valid.any() else None,
    }


def export_analysis(scene, model_name, output, frame=None):
    """Write machine-readable metrics and a standalone plot, preserving fits."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "session": str(scene.root),
        "model": model_name,
        "definition": "Tracker-local anatomical wrist offset; orientation correction in calibrated palm frame.",
        "reference": "Median fitted offset and robust SO(3) correction centre; not ground truth.",
        "hands": {},
    }
    fig = Figure(figsize=(14, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2, sharex=True)
    for col, side in enumerate(("left", "right")):
        if side not in scene.model(model_name):
            continue
        series = WristSeries(scene.z, scene.model(model_name)[side], side)
        result["hands"][side] = series.summary(frame)
        rows = []
        for i, f in enumerate(series.frames):
            if not series.valid[i]:
                continue
            rows.append(
                [
                    int(f),
                    float(scene.t[i]),
                    *series.offset_before[i] * 1000,
                    *series.offset[i] * 1000,
                    float(series.deviation_mm[i]),
                    float(angles(series.correction_R[i])),
                    float(series.angle_from_anchor[i]),
                ]
            )
        with (output / f"{side}_offsets.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "stereo_frame",
                    "seconds",
                    "raw_x_mm",
                    "raw_y_mm",
                    "raw_z_mm",
                    "fit_x_mm",
                    "fit_y_mm",
                    "fit_z_mm",
                    "anchor_deviation_mm",
                    "correction_deg",
                    "anchor_rotation_deviation_deg",
                ]
            )
            writer.writerows(rows)
        for k, c in enumerate(("x", "y", "z")):
            axes[0, col].plot(
                series.frames, np.where(series.valid, series.offset[:, k] * 1000, np.nan), label=c
            )
        axes[0, col].set_title(f"{side}: tracker-local wrist offset")
        axes[0, col].set_ylabel("mm")
        axes[0, col].legend(ncol=3)
        axes[1, col].plot(series.frames, series.deviation_mm, label="offset deviation from median")
        axes[1, col].set_ylabel("mm")
        axes[1, col].legend()
        axes[2, col].plot(series.frames, angles(series.correction_R), label="total fitting rotation")
        axes[2, col].plot(series.frames, series.angle_from_anchor, label="deviation from reference")
        axes[2, col].set_ylabel("degrees")
        axes[2, col].set_xlabel("Original stereo frame")
        axes[2, col].legend()
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
            if frame is not None:
                ax.axvline(frame, color="red", alpha=0.6)
    fig.savefig(output / "offsets.png", dpi=140)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
