"""A capsule surface driven directly by recorded Wuji keypoints, without MANO.

Select the nearest raw skeleton at each synchronized image time, preserving
the recorded joint geometry. Only the calibrated wrist transform places it
in the world. Radii and palm thickness are display assumptions, not estimates
of the wearer's anatomy. No depth fitting or anchor correction is applied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .hands import BONE_RADII, FINGER_BONES, PALM_HALF_THICKNESS, HandSurface
from .log import load


def nearest_samples(times, query, max_age_s=0.02):
    """Indices and validity of nearest samples in strictly increasing times."""
    times, query = np.asarray(times, float), np.asarray(query, float)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Source times must be finite, nonempty and strictly increasing")
    right = np.clip(np.searchsorted(times, query), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    ix = np.where(np.abs(query - times[left]) <= np.abs(query - times[right]), left, right)
    valid = np.isfinite(query) & (np.abs(times[ix] - query) <= max_age_s)
    return ix, valid


def recorded_hand(synced, stream, side, max_age_s=0.02):
    """Exact selected local keypoints and their rigid world placement."""
    source = stream[stream["side"] == (0 if side == "left" else 1)]
    if not len(source):
        raise ValueError(f"No recorded {side} glove skeleton")
    source = source[np.argsort(source["stamp_us"], kind="stable")]
    source = source[np.r_[True, np.diff(source["stamp_us"]) > 0]]
    times = source["stamp_us"].astype(float) / 1e6
    query = np.asarray(synced["t_capture"], float)
    ix, valid = nearest_samples(times, query, max_age_s)
    local = source["keypoints"][ix].astype(float)
    wrist = np.asarray(synced[f"wrist_{side}"], float)
    valid &= (
        np.asarray(synced[f"hand_valid_{side}"], bool)
        & np.isfinite(local).all(axis=(1, 2))
        & np.isfinite(wrist).all(axis=(1, 2))
    )
    world = np.full_like(local, np.nan)
    world[valid] = (
        np.einsum("nij,nvj->nvi", wrist[valid, :3, :3], local[valid] - local[valid, :1])
        + wrist[valid, None, :3, 3]
    )
    if not valid.any():
        raise ValueError(f"No valid {side} poses within {max_age_s * 1000:g} ms")
    surface = HandSurface(world[np.flatnonzero(valid)[0]])
    vertices = np.full((len(query), surface.vertex_count, 3), np.nan, np.float32)
    # Keep temporary arrays small for long recordings.
    indices = np.flatnonzero(valid)
    for start in range(0, len(indices), 128):
        batch = indices[start : start + 128]
        vertices[batch] = surface.vertices(world[batch])
    return {
        "frame": np.asarray(synced["frame"]),
        "t_capture": query,
        "joints21": world,
        "vertices": vertices,
        "faces": surface.faces,
        "valid": valid,
        "keypoint_source": np.array("recorded_glove"),
        "source_keypoints_local": local,
        "source_stamp_us": source["stamp_us"][ix],
        "source_seq": source["seq"][ix],
        "sample_dt_ms": (times[ix] - query) * 1000,
        "confidence": source["confidence"][ix],
        "finger_radii_m": np.asarray(BONE_RADII),
        "palm_thickness_m": np.array(2 * PALM_HALF_THICKNESS),
    }


def build(session):
    root = Path(session).expanduser().resolve()
    with np.load(root / "processed/synced.npz", allow_pickle=False) as archive:
        synced = dict(archive)
    stream = load(root / "pc", "glove")
    report = {
        "source": "pc/glove.bin, nearest SDK-timestamped sample to each t_capture",
        "placement": "existing calibrated wrist pose from synced.npz",
        "corrections": "none: no depth fit, no anchors, no MANO",
        "surface": "capsules and palm slab; illustrative thickness, same radii for both hands",
        "finger_radii_mm": (np.asarray(BONE_RADII) * 1000).tolist(),
        "palm_thickness_mm": 2 * PALM_HALF_THICKNESS * 1000,
        "hands": {},
    }
    for side in ("left", "right"):
        if f"wrist_{side}" not in synced:
            continue
        model = recorded_hand(synced, stream, side)
        np.savez_compressed(root / "processed" / f"glove_raw_{side}.npz", **model)
        valid = model["valid"]
        a, b = np.asarray(FINGER_BONES).T
        local = model["source_keypoints_local"][valid]
        world = model["joints21"][valid]
        before = np.linalg.norm(local[:, b] - local[:, a], axis=2)
        after = np.linalg.norm(world[:, b] - world[:, a], axis=2)
        report["hands"][side] = {
            "valid_frames": int(valid.sum()),
            "frames": len(valid),
            "max_sample_time_difference_ms": float(np.max(np.abs(model["sample_dt_ms"][valid]))),
            "max_bone_length_change_mm": float(np.max(np.abs(before - after)) * 1000),
            "bone_lengths_mm": (np.median(before, axis=0) * 1000).tolist(),
        }
    (root / "processed/glove_raw_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def preview(session, frames=(2500, 2653), output=None):
    """Compare line skeleton and capsule surface at identical recorded poses."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from .hands import palm_pose

    root = Path(session).expanduser().resolve()
    with np.load(root / "processed/glove_raw_left.npz", allow_pickle=False) as archive:
        model = dict(archive)
    edges = [(0, b) for b in (1, 5, 9, 13, 17)] + FINGER_BONES + [(5, 9), (9, 13), (13, 17)]
    fig = Figure(figsize=(11, 4.7 * len(frames)), layout="constrained")
    FigureCanvasAgg(fig)
    for row, frame in enumerate(frames):
        matches = np.flatnonzero(model["frame"] == frame)
        if not len(matches) or not model["valid"][matches[0]]:
            raise ValueError(f"No valid left hand at stereo frame {frame}")
        i = matches[0]
        kp = model["joints21"][i]
        palm = palm_pose(kp[None])[0]
        points = (kp - kp[0]) @ palm[:3, :3] * 1000
        vertices = (model["vertices"][i] - kp[0]) @ palm[:3, :3] * 1000
        low, high = vertices.min(0) - 10, vertices.max(0) + 10
        centre = (low + high) / 2
        half = max(high - low) / 2
        for col in range(2):
            ax = fig.add_subplot(len(frames), 2, row * 2 + col + 1, projection="3d")
            if col:
                ax.add_collection3d(
                    Poly3DCollection(
                        vertices[model["faces"]], facecolor="#6ca7ce", edgecolor="none", alpha=0.32
                    )
                )
            segments = np.array([[points[a], points[b]] for a, b in edges])
            ax.add_collection3d(Line3DCollection(segments, colors="#172b48", linewidths=1.8))
            ax.scatter(*points.T, s=14, color="#d95e23", depthshade=False)
            for c, label in enumerate(("x", "y", "z")):
                getattr(ax, f"set_{label}lim")(centre[c] - half, centre[c] + half)
                getattr(ax, f"set_{label}label")(f"{label} (mm)", labelpad=-1)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=28, azim=-65)
            ax.set_title(
                f"Stereo {frame}: " + ("joint-and-line skeleton" if not col else "same skeleton + capsules")
            )
    fig.suptitle(
        "Left glove recording — identical joints in each row\nOrange dots: recorded landmarks; surface thickness is illustrative",
        fontsize=13,
    )
    output = Path(output) if output else root / "analysis/glove_model/choices.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--preview", nargs="+", type=int, metavar="STEREO_FRAME")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.session), indent=2))
    if args.preview:
        print("Preview:", preview(args.session, args.preview))


if __name__ == "__main__":
    main()
