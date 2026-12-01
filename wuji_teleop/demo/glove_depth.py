"""Shared glove-surface geometry and confidence-weighted stereo correspondences.

The final wrist fitter uses these helpers without importing earlier pose-fitting
experiments. Surface matching retains separate finger/palm budgets, visibility
checks, unique pixel assignments, and stereo/timing uncertainty.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .glove_model import nearest_samples
from .log import load
from .wuji_mesh import FINGERS, glb_to_sdk

REGIONS = tuple(f"{f}_tip" for f in FINGERS) + tuple(f"{f}_shaft" for f in FINGERS) + ("palm",)
BUDGET = np.array([0.60 / 5] * 5 + [0.30 / 5] * 5 + [0.10])


def mesh_normals(vertices, faces):
    face = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    normals = np.zeros_like(vertices)
    for j in range(3):
        np.add.at(normals, faces[:, j], face)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

@dataclass
class Settings:
    inflation_m: float = 0.005
    translation_sigma_m: float = 0.010
    rotation_sigma_deg: float = 5.0
    depth_weight: float = 4.0
    tip_point_weight: float = 0.15
    depth_floor_m: float = 0.003
    disparity_sigma_px: float = 0.5
    latency_sigma_s: float = 0.015
    max_distance_m: float = 0.025
    occlusion_m: float = 0.020
    self_visibility_m: float = 0.004
    normal_cosine: float = 0.50
    frame_stride: int = 6
    icp_iterations: int = 6
    max_shift_m: float = 0.020
    max_rotation_deg: float = 10.0
    cloud_margin_px: float = 25.0
    palm_fraction_cap: float = 1.0
    assignment_candidates: int = 1

def region_labels(mesh):
    """Anatomical labels in bind coordinates; cuff=-1, terminal half=tip.

    The GLB tip bones have no skin weights, so distal geometry is explicitly
    split along its bind bone. Metacarpal weights are palm, not fingers.
    """
    dominant = np.array(mesh.names)[
        mesh.indices[np.arange(len(mesh.indices)), mesh.weights.argmax(1)]
    ]
    labels = np.full(len(dominant), 10, int)
    wrist = mesh.bind_positions[mesh.lookup["wrist"]]
    bases = [
        mesh.bind_positions[mesh.lookup[f"{f}-phalanx-proximal"]] for f in FINGERS[1:]
    ]
    axis = np.mean(bases, axis=0) - wrist
    labels[(mesh.positions - wrist) @ axis < 0] = -1
    for f, name in enumerate(FINGERS):
        finger = np.array([s.startswith(name + "-phalanx") for s in dominant])
        labels[finger] = 5 + f
        distal = mesh.bind_positions[mesh.lookup[f"{name}-phalanx-distal"]]
        tip = mesh.bind_positions[mesh.lookup[f"{name}-tip"]]
        d = tip - distal
        u = (mesh.positions - distal) @ d / (d @ d)
        labels[finger & (u >= 0.5) & (dominant == f"{name}-phalanx-distal")] = f
    return labels

def outward_sign(mesh):
    v = glb_to_sdk(mesh.positions, mesh.side)
    v = v - v.mean(0)
    tri = v[mesh.faces]
    signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
    if abs(signed) < 1e-9:
        raise ValueError("Cannot establish mesh normal orientation")
    return float(np.sign(signed))

def inflate(vertices, faces, distance, sign):
    normals = sign * mesh_normals(vertices, faces)
    return vertices + distance * normals, normals

def vertex_area(vertices, faces):
    tri = vertices[faces]
    area = (
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        / 6
    )
    out = np.zeros(len(vertices))
    for j in range(3):
        np.add.at(out, faces[:, j], area)
    return out

def raster_depth(vertices_camera, faces, K, shape):
    """Exact perspective triangle z buffer at integer pixel centres, in NumPy.

    No backface culling: inflated self intersections and the other hand must
    occlude internal samples too. Bounded batches avoid large temporary arrays.
    """
    h, w = shape
    depth = np.full(h * w, np.inf)
    tri = vertices_camera[faces]
    tri = tri[np.isfinite(tri).all((1, 2)) & (tri[:, :, 2] > 0.05).all(1)]
    for start in range(0, len(tri), 256):
        t = tri[start : start + 256]
        uv = t @ K.T
        uv = uv[:, :, :2] / uv[:, :, 2:3]
        lo = np.maximum(np.ceil(uv.min(1)), [0, 0]).astype(int)
        hi = np.minimum(np.floor(uv.max(1)), [w - 1, h - 1]).astype(int)
        size = np.maximum(hi - lo + 1, 0)
        count = size.prod(1)
        ids = np.repeat(np.arange(len(t)), count)
        if not len(ids):
            continue
        q = np.arange(len(ids)) - np.repeat(np.cumsum(count) - count, count)
        x = lo[ids, 0] + q % size[ids, 0]
        y = lo[ids, 1] + q // size[ids, 0]
        a, b, c = uv[:, 0], uv[:, 1], uv[:, 2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (
            a[:, 1] - c[:, 1]
        )
        good = abs(den[ids]) > 1e-10
        safe = np.where(abs(den[ids]) > 1e-10, den[ids], 1)
        wa = (
            (b[ids, 1] - c[ids, 1]) * (x - c[ids, 0])
            + (c[ids, 0] - b[ids, 0]) * (y - c[ids, 1])
        ) / safe
        wb = (
            (c[ids, 1] - a[ids, 1]) * (x - c[ids, 0])
            + (a[ids, 0] - c[ids, 0]) * (y - c[ids, 1])
        ) / safe
        wc = 1 - wa - wb
        good &= (wa >= -1e-7) & (wb >= -1e-7) & (wc >= -1e-7)
        zz = 1 / (
            wa[good] / t[ids[good], 0, 2]
            + wb[good] / t[ids[good], 1, 2]
            + wc[good] / t[ids[good], 2, 2]
        )
        np.minimum.at(depth, y[good] * w + x[good], zz)
    return depth.reshape(h, w)

def apply_correction(points, A, origin, x):
    """Tracker-coordinate rotation about prior wrist, plus tracker translation."""
    R = Rotation.from_rotvec(x[3:]).as_matrix()
    return (points @ R.T + x[:3]) @ A.T + origin

def emf_confidence(root, times, side):
    stream = load(root / "pc", "emf")
    rows = stream[stream["side"] == (0 if side == "left" else 1)]
    rows = rows[np.argsort(rows["t"], kind="stable")]
    rows = rows[np.r_[True, np.diff(rows["t"]) > 0]]
    if not len(rows):
        return np.zeros((len(times), 5)), np.zeros(len(times), bool)
    idx, valid = nearest_samples(rows["t"], times, max_age_s=0.05)
    conf = np.clip(rows["confidence"][idx].astype(float), 0, 1)
    conf[~valid | ~np.isfinite(conf).all(1)] = 0
    return conf, valid

def make_cloud(rgb, depth, K, bounds):
    """Take2-specific dark-glove candidates; never claimed as semantic labels."""
    import cv2

    h, w = depth.shape
    yy, xx = np.mgrid[:h, :w]
    xyz = np.stack(
        ((xx - K[0, 2]) / K[0, 0] * depth, (yy - K[1, 2]) / K[1, 1] * depth, depth), -1
    )
    dx = np.roll(xyz, -1, 1) - np.roll(xyz, 1, 1)
    dy = np.roll(xyz, -1, 0) - np.roll(xyz, 1, 0)
    normals = np.cross(dx, dy)
    lengths = np.linalg.norm(normals, axis=2)
    normals /= np.maximum(lengths[:, :, None], 1e-12)
    normals *= np.where(np.sum(normals * xyz, axis=2, keepdims=True) > 0, -1, 1)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    yellow = (hsv[:, :, 0] > 20) & (hsv[:, :, 0] < 48) & (hsv[:, :, 1] > 90)
    keep = np.isfinite(xyz).all(2) & np.isfinite(normals).all(2) & (lengths > 1e-9)
    keep &= (depth > 0.15) & (depth < 1.5) & (hsv[:, :, 2] < 165) & ~yellow
    keep &= (abs(dx[:, :, 2]) < 0.012) & (abs(dy[:, :, 2]) < 0.012)
    keep &= (
        (xx >= bounds[0]) & (xx <= bounds[2]) & (yy >= bounds[1]) & (yy <= bounds[3])
    )
    keep[:2] = keep[-2:] = False
    keep[:, :2] = keep[:, -2:] = False
    points = xyz[keep]
    return points, normals[keep], cKDTree(points)

def correspondence(record, labels, faces, K, settings, x):
    points, normals, tree = record["cloud"]
    empty = {"ids": np.empty(0, int)}
    if not len(points):
        return empty
    pc = apply_correction(record["local"], record["A"], record["origin"], x)
    R = Rotation.from_rotvec(x[3:]).as_matrix()
    nc = record["normals"] @ R.T @ record["A"].T
    view = -pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-12)
    uv = pc @ K.T
    pix = np.rint(uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9)).astype(int)
    h, w = record["depth"].shape
    visible = (labels >= 0) & (pc[:, 2] > 0.05) & (np.sum(nc * view, axis=1) > 0.20)
    visible &= (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
    ids = np.flatnonzero(visible)
    if not len(ids):
        return empty
    surface = raster_depth(pc, faces, K, (h, w))
    if record.get("other_depth") is not None:
        surface = np.minimum(surface, record["other_depth"])
    zz = surface[pix[ids, 1], pix[ids, 0]]
    measured = record["depth"][pix[ids, 1], pix[ids, 0]]
    good = np.isfinite(zz) & (pc[ids, 2] <= zz + settings.self_visibility_m)
    good &= ~(
        np.isfinite(measured)
        & (measured > 0)
        & (pc[ids, 2] > measured + settings.occlusion_m)
    )
    ids = ids[good]
    visible_area = np.bincount(labels[ids], record["area"][ids], minlength=11)
    if not len(ids):
        return empty
    if settings.assignment_candidates == 1:
        distances, matches = tree.query(pc[ids])
        good = (distances < settings.max_distance_m) & (
            np.sum(nc[ids] * normals[matches], axis=1) > settings.normal_cosine
        )
        ids, matches, distances = ids[good], matches[good], distances[good]
        # Each measured pixel can be used once. Avoid collapsing several fingers.
        order = np.argsort(distances)
        _, first = np.unique(matches[order], return_index=True)
        chosen = order[first]
        ids, matches = ids[chosen], matches[chosen]
    else:
        k = min(settings.assignment_candidates, len(points))
        distances, matches = tree.query(pc[ids], k=list(range(1, k + 1)))
        allowed = (distances < settings.max_distance_m) & (
            np.sum(nc[ids, None] * normals[matches], axis=2) > settings.normal_cosine
        )
        a, b = unique_assignment(distances, matches, allowed)
        ids, matches = ids[a], b
    if not len(ids):
        return empty
    observed = points[matches]
    # Exclude an observation equally close to a different finger's visible mesh.
    all_ids = np.flatnonzero(visible)
    if len(all_ids) >= 2:
        dist, near = cKDTree(pc[all_ids]).query(observed, k=min(8, len(all_ids)))
        candidate_regions = labels[all_ids[near]]
        fingers = np.where(candidate_regions < 10, candidate_regions % 5, 5)
        assigned = np.where(labels[ids] < 10, labels[ids] % 5, 5)
        ambiguous = np.any(
            (fingers != assigned[:, None])
            & (dist < np.linalg.norm(pc[ids] - observed, axis=1)[:, None] + 0.002),
            axis=1,
        )
        ids, matches = ids[~ambiguous], matches[~ambiguous]
    n = normals[matches]
    # Disparity uncertainty grows quadratically with range; timing uncertainty
    # is projected along the observed normal, not treated as new pose evidence.
    range_sigma = (
        points[matches, 2] ** 2
        / (K[0, 0] * record["baseline_m"])
        * settings.disparity_sigma_px
    )
    timing = np.sum(record["velocity"][ids] * n, axis=1) * settings.latency_sigma_s
    sigma = np.sqrt(settings.depth_floor_m**2 + range_sigma**2 + timing**2)
    point_sigma = np.sqrt(
        settings.depth_floor_m**2
        + range_sigma**2
        + np.sum(record["velocity"][ids] ** 2, axis=1) * settings.latency_sigma_s**2
    )
    weights = region_weights(
        labels[ids],
        record["area"][ids],
        visible_area,
        record["confidence"],
        settings.palm_fraction_cap,
    )
    return {
        "ids": ids,
        "target": points[matches],
        "normal": n,
        "sigma": sigma,
        "point_sigma": point_sigma,
        "weights": weights,
        "regions": labels[ids],
    }

def unique_assignment(distances, matches, allowed):
    """Greedy distance-ordered matching, one source and one measured pixel each."""
    rows, cols = np.nonzero(allowed)
    order = np.argsort(distances[rows, cols], kind="stable")
    used_source, used_target, selected_source, selected_target = set(), set(), [], []
    for j in order:
        source, target = int(rows[j]), int(matches[rows[j], cols[j]])
        if source in used_source or target in used_target:
            continue
        used_source.add(source)
        used_target.add(target)
        selected_source.append(source)
        selected_target.append(target)
    return np.asarray(selected_source, int), np.asarray(selected_target, int)

def region_weights(labels, areas, visible_area, confidence, palm_fraction_cap=1.0):
    """Fixed budgets with separate area means, no redistribution when missing."""
    weights = np.zeros(len(labels))
    for g in range(11):
        keep = labels == g
        count = keep.sum()
        area = areas[keep].sum()
        if count < 4 or area <= 0:
            continue
        support = min(1.0, count / 12) * min(
            1.0, area / max(0.5 * visible_area[g], 1e-12)
        )
        quality = (
            float(np.clip((confidence[g % 5] - 0.5) / 0.4, 0, 1)) if g < 10 else 1.0
        )
        weights[keep] = BUDGET[g] * support * quality * areas[keep] / area
    if palm_fraction_cap < 1:
        palm = labels == 10
        maximum = weights[~palm].sum() * palm_fraction_cap / (1 - palm_fraction_cap)
        weights[palm] *= min(1.0, maximum / max(weights[palm].sum(), 1e-12))
    return weights

def robust_residual(r):
    """Signed square root of pseudo-Huber loss; weights apply AFTER robustness."""
    return r * np.sqrt(2 / (np.sqrt(1 + r * r) + 1))

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
