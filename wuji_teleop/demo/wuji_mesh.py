"""Animate Wuji Studio's rigged GLBs from recorded glove skeletons.

The coordinate conversion, bone mapping and position-driven linear blend
skinning follow Studio v2026.9.22's handModel renderer. Assets are supplied
separately with --models; no MANO shape or finger pose is used. Optional saved
MANO depth transforms only reuse the existing whole-hand camera alignment.

Example::

    python -m wuji_teleop.demo.wuji_mesh demo_data/take2 \
        --models demo_data/models/wuji-studio --alignment mano --video

Source: https://github.com/wuji-technology/wuji-studio/releases/tag/v2026.9.22
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation


FINGERS = ("thumb", "index-finger", "middle-finger", "ring-finger", "pinky-finger")
JOINT_BONES = ["wrist", "", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip"]
for _finger in FINGERS[1:]:
    JOINT_BONES.extend(f"{_finger}-{part}" for part in
                       ("phalanx-proximal", "phalanx-intermediate", "phalanx-distal", "tip"))


def sdk_to_glb(points, side):
    """Wuji wrist coordinates to Studio's GLB coordinates, in metres."""
    out = np.asarray(points, float)[..., [0, 2, 1]].copy()
    out[..., 0] *= -1 if side == "right" else 1
    out[..., 2] *= 1 if side == "right" else -1
    return out


def glb_to_sdk(points, side):
    out = np.asarray(points, float)[..., [0, 2, 1]].copy()
    out[..., 0] *= -1 if side == "right" else 1
    out[..., 1] *= 1 if side == "right" else -1
    return out


def read_glb(path):
    """Read the uncompressed embedded accessors in Studio's GLB assets."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError(f"Invalid GLB: {path}")
    chunks = {}
    offset = 12
    while offset < length:
        size, kind = struct.unpack_from("<I4s", data, offset)
        chunks[kind] = data[offset + 8:offset + 8 + size]
        offset += size + 8
    doc = json.loads(chunks[b"JSON"])
    payload = chunks[b"BIN\x00"]

    def accessor(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", width * dtype.itemsize)
        result = np.ndarray((a["count"], width), dtype, buffer=payload,
                            offset=offset, strides=(stride, dtype.itemsize)).copy()
        if a["type"] == "MAT4":
            result = result.reshape(-1, 4, 4).transpose(0, 2, 1)
        return result

    return doc, accessor


class WujiMesh:
    """Studio's flat 25-bone hand rig; positions drive the finger rotations."""

    def __init__(self, path, side):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        self.path, self.side = Path(path), side
        doc, accessor = read_glb(path)
        mesh_node = next(n for n in doc["nodes"] if "skin" in n and "mesh" in n)
        skin = doc["skins"][mesh_node["skin"]]
        nodes = [doc["nodes"][i] for i in skin["joints"]]
        # Studio's bones and mesh are siblings under an identity Armature.
        parent = next(n for n in doc["nodes"] if skin["joints"][0] in n.get("children", []))
        if not set(skin["joints"]).issubset(parent["children"]) or any(n.get("children") for n in nodes):
            raise ValueError("Expected Studio's flat hand rig")
        for n in (parent, mesh_node):
            if ("matrix" in n or not np.allclose(n.get("translation", [0, 0, 0]), 0)
                    or not np.allclose(n.get("rotation", [0, 0, 0, 1]), [0, 0, 0, 1])
                    or not np.allclose(n.get("scale", [1, 1, 1]), 1)):
                raise ValueError("Expected an identity mesh/armature transform")
        self.names = [n["name"].lower() for n in nodes]
        self.lookup = {name: i for i, name in enumerate(self.names)}
        self.bind_positions = np.array([n.get("translation", [0, 0, 0]) for n in nodes])
        self.bind_rotations = Rotation.from_quat([n.get("rotation", [0, 0, 0, 1]) for n in nodes]).as_matrix()
        self.scales = np.array([n.get("scale", [1, 1, 1]) for n in nodes])
        self.inverse_bind = accessor(skin["inverseBindMatrices"]).astype(float)
        primitive = doc["meshes"][mesh_node["mesh"]]["primitives"][0]
        attrs = primitive["attributes"]
        self.positions = accessor(attrs["POSITION"]).astype(float)
        self.indices = accessor(attrs["JOINTS_0"]).astype(int)
        self.weights = accessor(attrs["WEIGHTS_0"]).astype(float)
        self.weights /= self.weights.sum(axis=1, keepdims=True)
        self.faces = accessor(primitive["indices"]).reshape(-1, 3).astype(np.int32)
        self.mapping = {j: self.lookup[name] for j, name in enumerate(JOINT_BONES) if name in self.lookup}
        self.chains = []
        self.tips = []
        for finger in FINGERS:
            parts = ["metacarpal", "phalanx-proximal"]
            if finger != "thumb":
                parts.append("phalanx-intermediate")
            parts.extend(["phalanx-distal", "tip"])
            chain = [self.lookup[f"{finger}-{part}"] for part in parts]
            self.chains.extend(zip(chain[:-1], chain[1:]))
            self.tips.append((chain[-1], chain[-2]))

    def skin(self, positions, rotations):
        """Skin a batch of bone transforms in GLB coordinates."""
        matrices = np.broadcast_to(np.eye(4), positions.shape[:2] + (4, 4)).copy()
        matrices[..., :3, :3] = rotations * self.scales[None, :, None, :]
        matrices[..., :3, 3] = positions
        transforms = matrices @ self.inverse_bind
        result = np.zeros((len(positions), len(self.positions), 3))
        for influence in range(4):
            t = transforms[:, self.indices[:, influence]]
            v = np.einsum("nvij,vj->nvi", t[..., :3, :3], self.positions) + t[..., :3, 3]
            result += v * self.weights[None, :, influence, None]
        return result

    def deform(self, keypoints):
        """(N,21,3) local SDK skeletons -> (N,V,3) local SDK vertices."""
        points = np.asarray(keypoints, float)
        if points.ndim != 3 or points.shape[1:] != (21, 3) or not np.isfinite(points).all():
            raise ValueError("Expected finite keypoints with shape (N,21,3)")
        target = sdk_to_glb(points, self.side)
        positions = np.broadcast_to(self.bind_positions, (len(points),) + self.bind_positions.shape).copy()
        rotations = np.broadcast_to(self.bind_rotations, (len(points),) + self.bind_rotations.shape).copy()
        for joint, bone in self.mapping.items():
            positions[:, bone] = target[:, joint]
        for bone, child in self.chains:
            before = self.bind_positions[child] - self.bind_positions[bone]
            after = positions[:, child] - positions[:, bone]
            a_length, b_length = np.linalg.norm(before), np.linalg.norm(after, axis=1)
            if a_length <= 1e-6:
                continue
            a = before / a_length
            b = after / np.maximum(b_length[:, None], 1e-12)
            dot = b @ a
            valid = (b_length > 1e-6) & (dot >= -0.99)
            # Minimal rotation between directions, as Three.js setFromUnitVectors.
            quat = np.column_stack((np.cross(a, b[valid]), 1 + dot[valid]))
            if len(quat):
                delta = Rotation.from_quat(quat).as_matrix()
                rotations[valid, bone] = delta @ self.bind_rotations[bone]
        for tip, parent in self.tips:
            rotations[:, tip] = rotations[:, parent]
        return glb_to_sdk(self.skin(positions, rotations), self.side)


def build(session, models, alignment="none", log=print):
    root, models = Path(session).resolve(), Path(models).resolve()
    with np.load(root / "processed/synced.npz", allow_pickle=False) as archive:
        synced = dict(archive)
    report = {"model": "Wuji Studio v2026.9.22 GLB", "pose": "recorded glove skeleton, synchronized to camera",
              "alignment": alignment, "hands": {}}
    for side in ("left", "right"):
        if f"wrist_{side}" not in synced:
            continue
        mesh = WujiMesh(models / f"hand-{side}.glb", side)
        local = np.asarray(synced[f"glove_keypoints_{side}"], float)
        wrist = np.asarray(synced[f"wrist_{side}"], float)
        valid = (synced[f"hand_valid_{side}"].copy() & np.isfinite(local).all(axis=(1, 2))
                 & np.isfinite(wrist).all(axis=(1, 2)))
        vertices = np.full((len(local), len(mesh.positions), 3), np.nan, np.float32)
        ids = np.flatnonzero(valid)
        for start in range(0, len(ids), 32):
            batch = ids[start:start + 32]
            surface = mesh.deform(local[batch] - local[batch, :1])
            vertices[batch] = np.einsum("nij,nvj->nvi", wrist[batch, :3, :3], surface) + wrist[batch, None, :3, 3]
        joints = np.asarray(synced[f"keypoints_{side}"], float).copy()
        extra = {}
        if alignment != "none":
            from .depth_align import corrected_keypoints
            with np.load(root / "processed" / f"{alignment}_{side}.npz", allow_pickle=False) as archive:
                fit = dict(archive)
            if not np.array_equal(fit["frame"], synced["frame"]):
                raise ValueError("Alignment frame IDs must match the recording")
            if "depth_R" not in fit:
                raise ValueError(f"{alignment}_{side} has no saved rigid alignment")
            valid &= fit["valid"] & np.isfinite(fit["depth_R"]).all(axis=(1, 2)) & np.isfinite(fit["depth_t"]).all(axis=1)
            vertices = corrected_keypoints(vertices, fit).astype(np.float32)
            joints = corrected_keypoints(joints, fit)
            # Express the same transform around the recorded wrist for layer_view.
            extra = {"depth_R": fit["depth_R"], "depth_t": joints[:, 0] - synced[f"keypoints_{side}"][:, 0]}
        vertices[~valid] = np.nan
        joints[~valid] = np.nan
        output = root / "processed" / f"wuji_{side}.npz"
        np.savez_compressed(output, frame=synced["frame"], t_capture=synced["t_capture"],
                            vertices=vertices, faces=mesh.faces, joints21=joints, valid=valid,
                            confidence=synced[f"glove_confidence_{side}"],
                            wrist_correction=np.array(f"Saved {alignment} rigid alignment; Wuji mesh and glove fingers"),
                            **extra)
        report["hands"][side] = {"frames": len(valid), "valid": int(valid.sum()), "vertices": len(mesh.positions),
                                 "triangles": len(mesh.faces), "skin_bones": len(mesh.names),
                                 "asset_sha256": hashlib.sha256(mesh.path.read_bytes()).hexdigest()}
        log(f"{side}: {valid.sum()}/{len(valid)} frames -> {output}")
    (root / "processed/wuji_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def render(session, ffmpeg=None, preview=False, log=print, *, model_name="wuji", title=None):
    """Render original video beside the Wuji overlay; encode directly to H.264."""
    import cv2
    from .mano_fit import draw_mesh, OVERLAY_COLORS

    root = Path(session).resolve()
    z = dict(np.load(root / "processed/synced.npz", allow_pickle=False))
    hands = {side: dict(np.load(root / "processed" / f"{model_name}_{side}.npz", allow_pickle=False))
             for side in ("left", "right") if (root / "processed" / f"{model_name}_{side}.npz").exists()}
    if not hands:
        raise ValueError("Build the Wuji models before rendering")
    fps = 1 / np.median(np.diff(z["t_capture"]))
    output = root / "processed" / f"{model_name}_overlay.mp4"
    report_path = root / "processed" / f"{model_name}_report.json"
    alignment = json.loads(report_path.read_text()).get("alignment", "none") if report_path.exists() else "none"
    alignment_label = "Recorded wrist calibration" if alignment == "none" else "Saved wrist alignment"
    snapshots = root / "analysis" / f"{model_name}_mesh"
    snapshots.mkdir(parents=True, exist_ok=True)
    selected = set(np.linspace(0, len(z["frame"]) - 1, 7).astype(int))
    encoder = None
    if not preview:
        ffmpeg = ffmpeg or shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError("Pass --ffmpeg with an H.264-capable ffmpeg executable")
    written = 0
    try:
        for i, frame in enumerate(z["frame"]):
            if preview and i not in selected:
                continue
            original = cv2.imread(str(root / "stereo/left" / f"{frame:06d}.jpg"))
            if original is None:
                raise FileNotFoundError(f"Missing image for stereo frame {frame}")
            overlay = original.copy()
            camera = z["T_world_camera"][i]
            if np.isfinite(camera).all():
                transform = np.linalg.inv(camera)
                # Draw the more distant hand first.
                sides = sorted(hands, key=lambda s: float((transform @ np.r_[hands[s]["joints21"][i, 0], 1])[2]), reverse=True)
                for side in sides:
                    model = hands[side]
                    if model["valid"][i]:
                        draw_mesh(overlay, model["vertices"][i], model["faces"], transform, z["K"], OVERLAY_COLORS[side], alpha=0.62)
            h, w = original.shape[:2]
            canvas = np.full((h + 64, w * 2, 3), 24, np.uint8)
            canvas[64:, :w], canvas[64:, w:] = original, overlay
            def text(label, x, y, scale=0.6, color=(235, 235, 235)):
                cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            text(f"{root.name} | Recorded video", 14, 25)
            text(f"{z['t_capture'][i] - z['t_capture'][0]:05.2f} s   Frame {frame}", 14, 49, 0.48)
            text(title or "Wuji Studio mesh | recorded glove poses", w + 14, 25)
            text("Left", w + 14, 49, 0.48, OVERLAY_COLORS["left"])
            text("Right", w + 63, 49, 0.48, OVERLAY_COLORS["right"])
            text(alignment_label, w + 130, 49, 0.48)
            if i in selected:
                cv2.imwrite(str(snapshots / f"frame_{frame:06d}.jpg"), canvas)
            if not preview:
                if encoder is None:
                    encoder = subprocess.Popen([str(ffmpeg), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                                "-s", f"{canvas.shape[1]}x{canvas.shape[0]}", "-r", str(fps), "-i", "-",
                                                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                                                "-movflags", "+faststart", str(output)], stdin=subprocess.PIPE)
                encoder.stdin.write(canvas.tobytes())
                written += 1
                if written % 250 == 0:
                    log(f"Rendered {written}/{len(z['frame'])} frames", flush=True)
    finally:
        if encoder is not None:
            encoder.stdin.close()
            status = encoder.wait()
            if status:
                raise RuntimeError(f"ffmpeg failed with exit code {status}")
    log(str(snapshots if preview else output))
    return snapshots if preview else output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--alignment", default="none", help="Saved model's rigid alignment, e.g. mano; default none")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--ffmpeg")
    args = parser.parse_args(argv)
    if not args.render_only:
        build(args.session, args.models, args.alignment)
    if args.video or args.preview:
        render(args.session, args.ffmpeg, preview=args.preview)


if __name__ == "__main__":
    main()
