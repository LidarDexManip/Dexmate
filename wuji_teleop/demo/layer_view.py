"""Camera-view inspector of a synced live-stereo session, with layers switched on and off.

``scripts/view_demo_layers.sh SESSION`` (``.venv-vision``). Per camera frame it
shows the left image and, beside it (never on top), the stereo depth. Each layer
is a check box (or its number key) and is drawn on both panels:

1. **Trackers**: each wrist tracker's position and axes (x red, y green, z blue, 5 cm).
2. **Wrist**: the wrist joint centre, joined to its tracker by the mounting offset
   (yellow). After a depth fit a grey ring marks where it was before.
3. **Hand orientation**: the hand's axes at the wrist (palm IMU through the wrist
   calibration, then the depth fit; thick arrows, 4 cm).
4. **Depth**: the depth panel, near bright and far dark (``--near``/``--far``, metres; outside or no depth: dark blue).
5. **Finger skeleton**: the glove's 21 keypoints, placed by the wrist pose.
6. **Hand model**: the surface of the chosen model.
7. **Before fit**: the saved surface with its rigid correction undone.
8. **Reference**: median (or selected-frame) tracker-local wrist offset.
9. **Depth residual**: camera-facing vertices coloured by signed depth error.

Hand models are the ``processed/<name>_<side>.npz`` files with ``vertices`` and
``faces`` (``mano`` from ``fit_mano.sh``, other models from experiments). The
wrist, orientation and skeleton follow the chosen model's depth correction
(``depth_R``/``depth_t``); "none" shows them as synced, before any depth fit.
``glove_raw`` uses nearest recorded skeletons, without fitting or anchor previews.

Keys: Space play/pause, Left/Right one frame, Shift+Left/Right one second,
1-9 the layers, L/R the left/right hand. The diagnostics dock compares offsets
and allows non-destructive anchor previews; --compact hides it. --frame selects
an original stereo frame, while --start selects an index into synced.npz.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .depth_align import read_depth
from .mano_fit import _BONES21, OVERLAY_COLORS, draw_mesh

SIDES = ("left", "right")
LAYERS = (
    ("trackers", "1 Trackers"),
    ("wrist", "2 Wrist"),
    ("orientation", "3 Hand orientation"),
    ("depth", "4 Depth"),
    ("skeleton", "5 Finger skeleton"),
    ("model", "6 Hand model"),
    ("before", "7 Before fit"),
    ("anchor", "8 Reference"),
    ("residual", "9 Depth residual"),
)
AXIS_COLORS = ((60, 60, 255), (60, 220, 60), (255, 120, 40))  # BGR x, y, z
GAP_PX = 8


def find_models(processed):
    """{name: {side: path}} for every processed/<name>_<side>.npz that holds a surface."""
    models = {}
    for path in sorted(Path(processed).rglob("*_*.npz")):
        name, _, side = path.relative_to(processed).with_suffix("").as_posix().rpartition("_")
        if side not in SIDES or not name:
            continue
        with np.load(path) as d:
            if "vertices" in d.files and "faces" in d.files:
                models.setdefault(name, {})[side] = path
    return models


def load_model(paths, frame_ids=None):
    out = {}
    for side, path in paths.items():
        with np.load(path, allow_pickle=False) as archive:
            d = dict(archive)
        keys = (
            "vertices",
            "valid",
            "joints21",
            "depth_R",
            "depth_t",
            "global_orient",
            "t_capture",
            "sample_dt_ms",
            "confidence",
            "observation_accepted",
            "observed_wrist_px",
            "observation_source",
            "support_kind",
            "anchor_previous_frame",
            "anchor_next_frame",
            "anchor_blend",
            "anchor_distance_s",
            "rotation_update_accepted",
            "observation_score",
            "position_sigma_mm",
            "rotation_sigma_deg",
            "link_length_mm",
            "link_length_sigma_mm",
            "depth_translation_mm",
            "depth_rotation_deg",
            "depth_rotation_vector_deg",
            "depth_region_samples",
            "depth_region_error_mm",
            "emf_confidence",
            "measurement_valid",
            "pose_review_flag",
            "pose_mask_error_px",
            "rgb_supported",
            "rgb_frame_weight",
            "rgb_joint_weights",
            "rgb_error_px",
            "reference_uv",
            "rgb_accepted",
            "rgb_guard_reason",
            "rgb_seed_guard_reason",
            "rgb_mask_error_px",
            "rgb_trusted_anchor",
            "rgb_mount_angle_deg",
            "rgb_mount_offset_error_mm",
            "rgb_mount_length_error_mm",
            "guard_fitted_angle_deg",
        )
        if frame_ids is not None:
            n = len(d["vertices"])
            source = d.get("frame")
            if source is None:
                if n != len(frame_ids):
                    raise ValueError(f"{path}: model has no frame IDs and a different frame count")
            else:
                if len(np.unique(source)) != len(source):
                    raise ValueError(f"{path}: duplicate frame IDs")
                lookup = {int(f): i for i, f in enumerate(source)}
                indices = np.array([lookup.get(int(f), -1) for f in frame_ids])
                present = indices >= 0
                for key in keys:
                    if key not in d:
                        continue
                    a = d[key]
                    if len(a) != len(source):
                        raise ValueError(f"{path}: {key} does not match its frame IDs")
                    b = np.full(
                        (len(frame_ids),) + a.shape[1:],
                        "" if a.dtype.kind in "SU" else (False if a.dtype.kind == "b" else np.nan),
                        dtype=a.dtype if a.dtype.kind in "SU" else (bool if a.dtype.kind == "b" else float),
                    )
                    b[present] = a[indices[present]]
                    d[key] = b
                d["valid"] = present & np.asarray(d.get("valid", present), bool)
                d["frame"] = np.asarray(frame_ids)
        out[side] = {
            k: d[k]
            for k in keys
            + ("faces", "frame", "wrist_correction", "keypoint_source", "finger_radii_m", "palm_thickness_m",
               "pose_source", "depth_fitting", "estimator_mode", "detection_threshold",
               "prior_offset_sigma_mm", "prior_rotation_sigma_deg", "inflation_mm",
               "refinement_region_weights", "vertex_regions", "depth_sample_stride",
               "depth_palm_fraction_cap", "depth_knot_interval_s")
            if k in d
        }
    return out


class Scene:
    """Everything one frame needs, in the world frame; drawing is per panel scale."""

    def __init__(self, session, near=0.1, far=1.0):
        self.root = Path(session).expanduser().resolve()
        self.z = dict(np.load(self.root / "processed" / "synced.npz"))
        self.K = np.asarray(self.z["K"], float)
        self.n = len(self.z["frame"])
        self.t = self.z["t_capture"] - self.z["t_capture"][0]
        baseline = float(self.z["baseline_m"])
        self.fb = float(self.K[0, 0] * baseline) if np.isfinite(baseline) else None
        self.disparity_scale = float(self.z.get("disparity_scale", 64.0))
        self.near, self.far = near, far
        self.models = find_models(self.root / "processed")
        self._loaded = {}
        self._diagnostics = {}
        self.preview_weights = (0.0, 0.0)

    def model(self, name):
        if name not in self.models:
            return {}
        if name not in self._loaded:
            self._loaded[name] = load_model(self.models[name], self.z["frame"])
        return self._loaded[name]

    def diagnostics(self, name, side):
        from .wrist_debug import WristSeries

        key = (name, side)
        if key not in self._diagnostics:
            fit = self.model(name).get(side)
            if fit is None:
                return None
            if str(fit.get("keypoint_source", "")) == "recorded_glove":
                return None  # raw-data inspection must not apply fitting/anchor previews
            try:
                self._diagnostics[key] = WristSeries(self.z, fit, side)
            except ValueError:
                return None
        return self._diagnostics[key]

    def frame_index(self, frame):
        matches = np.flatnonzero(self.z["frame"] == frame)
        if not len(matches):
            raise ValueError(f"Stereo frame {frame} is not in synced.npz")
        return int(matches[0])

    @lru_cache(maxsize=4)
    def image(self, i):
        import cv2

        return cv2.imread(str(self.root / "stereo" / "left" / f"{int(self.z['frame'][i]):06d}.jpg"))

    @lru_cache(maxsize=4)
    def depth(self, i):
        return read_depth(self.root, self.z["frame"][i], self.fb, self.disparity_scale) if self.fb else None

    def depth_image(self, i, shape):
        import cv2

        Z = self.depth(i)
        if Z is None:
            img = np.zeros((*shape[:2], 3), np.uint8)
            cv2.putText(img, "no depth", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            return img
        v = np.clip((Z - self.near) / (self.far - self.near), 0, 1)
        img = cv2.cvtColor((235 - 185 * v).astype(np.uint8), cv2.COLOR_GRAY2BGR)  # near bright, far dark
        img[(Z <= 0) | (Z > self.far) | (Z < self.near)] = (60, 20, 20)  # no depth or out of range: dark blue
        return img

    def hand(self, i, side, model, model_name=None):
        """World tracker pose, wrist before/after the depth fit, hand rotation, keypoints, mesh."""
        z = self.z
        if f"tracker_{side}" not in z:
            return {"tracker": None}  # single-hand recordings omit the other side
        out = {"tracker": z[f"tracker_{side}"][i] if z[f"tracker_valid_{side}"][i] else None}
        if not z.get(f"hand_valid_{side}", np.zeros(self.n, bool))[i]:
            return out
        W = z[f"wrist_{side}"][i]
        R_fix, t_fix = np.eye(3), np.zeros(3)
        fit = model.get(side)
        fit_valid = fit is not None and bool(fit.get("valid", np.ones(self.n, bool))[i])
        if fit is not None and str(fit.get("keypoint_source", "")) == "recorded_glove" and not fit_valid:
            return out  # do not substitute interpolated points for missing raw samples
        if fit_valid and "depth_R" in fit and np.isfinite(fit["depth_t"][i]).all():
            R_fix, t_fix = np.asarray(fit["depth_R"][i], float), np.asarray(fit["depth_t"][i], float)
        pivot = fit["joints21"][i, 0] - t_fix if fit_valid and "joints21" in fit else W[:3, 3]
        out["wrist_before"] = W[:3, 3]
        out["wrist"] = R_fix @ (W[:3, 3] - pivot) + pivot + t_fix
        out["R_hand"] = R_fix @ W[:3, :3]
        kp = z[f"keypoints_{side}"][i]
        out["keypoints_before"] = kp
        out["keypoints"] = (R_fix @ (kp - pivot).T).T + pivot + t_fix
        if fit_valid and str(fit.get("keypoint_source", "")) == "recorded_glove":
            # This model carries nearest raw samples, not linearly interpolated joints.
            out["keypoints"] = fit["joints21"][i]
            out["keypoints_before"] = out["keypoints"]
        if fit_valid:
            out["mesh"] = (fit["vertices"][i], fit["faces"])
            out["mesh_before"] = ((fit["vertices"][i] - pivot - t_fix) @ R_fix + pivot, fit["faces"])
        out["saved_wrist"] = out["wrist"].copy()
        diag = self.diagnostics(model_name, side) if model_name else None
        if diag is not None and diag.valid[i]:
            ref = diag.preview(i, 1, 1)
            out["anchor_wrist"], out["anchor_R"] = ref["position"], ref["R"]
            preview = diag.preview(i, *self.preview_weights)
            D, centre = preview["delta_R"], preview["centre"]
            if any(self.preview_weights):
                out["wrist"], out["R_hand"] = preview["position"], preview["R"]
                out["keypoints"] = (out["keypoints"] - centre) @ D.T + preview["position"]
                if "mesh" in out:
                    out["mesh"] = ((out["mesh"][0] - centre) @ D.T + preview["position"], out["mesh"][1])
        return out


def _uv(P_world, Tcw, K):
    P = np.atleast_2d(P_world) @ Tcw[:3, :3].T + Tcw[:3, 3]
    if (P[:, 2] <= 0.05).any() or not np.isfinite(P).all():
        return None
    uv = (P @ K.T)[:, :2] / P[:, 2:3]
    return np.round(uv).astype(int)


def draw_layers(img, scene, i, layers, sides, model_name, scale):
    """Draw the switched-on layers into one panel (already resized by ``scale``)."""
    import cv2

    T = scene.z["T_world_camera"][i]
    if not np.isfinite(T).all():
        return
    Tcw = np.linalg.inv(T)
    K = scene.K.copy()
    K[:2] *= scale
    model = scene.model(model_name)
    lw = max(1, int(round(scale)))
    for side in sides:
        h = scene.hand(i, side, model, model_name)
        col = OVERLAY_COLORS[side]
        if layers.get("before") and "mesh_before" in h:
            draw_mesh(img, *h["mesh_before"], Tcw, K, (160, 160, 160), alpha=0.22)
        if layers["model"] and "mesh" in h:
            draw_mesh(img, h["mesh"][0], h["mesh"][1], Tcw, K, col, alpha=0.5)
        if layers["skeleton"] and "keypoints" in h:
            uv = _uv(h["keypoints"], Tcw, K)
            if uv is not None:
                for a, b in _BONES21:
                    cv2.line(img, tuple(uv[a]), tuple(uv[b]), (255, 255, 255), lw, cv2.LINE_AA)
                for p in uv:
                    cv2.circle(img, tuple(p), lw + 1, col, -1, cv2.LINE_AA)
        if layers["trackers"] and h.get("tracker") is not None:
            Tt = h["tracker"]
            pts = np.vstack([Tt[:3, 3], Tt[:3, 3] + 0.05 * Tt[:3, :3].T])
            uv = _uv(pts, Tcw, K)
            if uv is not None:
                for k in range(3):
                    cv2.line(img, tuple(uv[0]), tuple(uv[k + 1]), AXIS_COLORS[k], lw, cv2.LINE_AA)
                cv2.circle(img, tuple(uv[0]), 3 * lw, (255, 255, 255), lw, cv2.LINE_AA)
        if layers["wrist"] and "wrist" in h:
            fit = model.get(side, {})
            if "observation_accepted" in fit and fit["observation_accepted"][i]:
                observed = np.rint(fit["observed_wrist_px"][i] * scale).astype(int)
                cv2.drawMarker(img, tuple(observed), (255, 255, 255), cv2.MARKER_CROSS, 12 * lw, 2 * lw)
            if not np.allclose(h["wrist"], h["wrist_before"]):
                uv = _uv(h["wrist_before"], Tcw, K)
                if uv is not None:
                    cv2.circle(img, tuple(uv[0]), 4 * lw, (150, 150, 150), lw, cv2.LINE_AA)
            uv = _uv(h["wrist"], Tcw, K)
            if uv is not None:
                if h.get("tracker") is not None:
                    ut = _uv(h["tracker"][:3, 3], Tcw, K)
                    if ut is not None:
                        cv2.line(img, tuple(ut[0]), tuple(uv[0]), (0, 230, 255), lw, cv2.LINE_AA)
                cv2.circle(img, tuple(uv[0]), 4 * lw, (0, 230, 255), -1, cv2.LINE_AA)
                cv2.circle(img, tuple(uv[0]), 4 * lw, (0, 0, 0), 1, cv2.LINE_AA)
        if layers["orientation"] and "R_hand" in h:
            pts = np.vstack([h["wrist"], h["wrist"] + 0.04 * h["R_hand"].T])
            uv = _uv(pts, Tcw, K)
            if uv is not None:
                for k in range(3):
                    cv2.arrowedLine(
                        img,
                        tuple(uv[0]),
                        tuple(uv[k + 1]),
                        AXIS_COLORS[k],
                        2 * lw,
                        cv2.LINE_AA,
                        tipLength=0.25,
                    )
        if layers.get("anchor") and "anchor_wrist" in h:
            uv = _uv(np.vstack([h["anchor_wrist"], h["wrist"]]), Tcw, K)
            if uv is not None:
                cv2.drawMarker(img, tuple(uv[0]), (255, 0, 255), cv2.MARKER_CROSS, 12 * lw, 2 * lw)
                cv2.line(img, tuple(uv[0]), tuple(uv[1]), (255, 0, 255), lw, cv2.LINE_AA)
        if layers.get("residual") and "mesh" in h:
            from .wrist_debug import depth_evidence

            evidence = depth_evidence(*h["mesh"], T, scene.K, scene.depth(i))
            if evidence is not None:
                for p, residual in zip(
                    evidence["uv"][evidence["valid"]], evidence["residual_m"][evidence["valid"]]
                ):
                    colour = (
                        (60, 220, 60)
                        if abs(residual) < 0.005
                        else ((50, 50, 255) if residual > 0 else (255, 180, 40))
                    )
                    cv2.circle(img, tuple(np.rint(p * scale).astype(int)), max(1, lw), colour, -1)


def compose(scene, i, layers, sides, model_name, width, height):
    """The panels for frame i, side by side and scaled to fit width x height without overlap."""
    import cv2

    rgb = scene.image(i)
    if rgb is None:
        rgb = np.zeros((int(scene.z["image_size"][1]), int(scene.z["image_size"][0]), 3), np.uint8)
    h0, w0 = rgb.shape[:2]
    panels = [rgb]
    if layers["depth"]:
        panels.append(scene.depth_image(i, rgb.shape))
    n = len(panels)
    scale = max(min((width - GAP_PX * (n - 1)) / (n * w0), height / h0), 0.1)
    pw, ph = int(w0 * scale), int(h0 * scale)
    canvas = np.full((max(height, ph), max(width, n * pw + GAP_PX * (n - 1)), 3), 24, np.uint8)
    x0 = (canvas.shape[1] - (n * pw + GAP_PX * (n - 1))) // 2
    y0 = (canvas.shape[0] - ph) // 2
    for k, p in enumerate(panels):
        p = cv2.resize(p, (pw, ph), interpolation=cv2.INTER_LINEAR)
        draw_layers(p, scene, i, layers, sides, model_name, scale)
        x = x0 + k * (pw + GAP_PX)
        canvas[y0 : y0 + ph, x : x + pw] = p
    return canvas


def run(args):
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    scene = Scene(args.session, near=args.near, far=args.far)
    root = tk.Tk()
    root.title(f"Demo layers: {scene.root.name}")
    root.geometry(args.geometry)
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")  # check boxes with a visible tick
    if not args.no_topmost:
        root.attributes("-topmost", True)

    bar = ttk.Frame(root, padding=4)
    bar.pack(side="top", fill="x")
    layer_vars = {key: tk.BooleanVar(value=key not in args.off) for key, _ in LAYERS}
    for n, (key, label) in enumerate(LAYERS):
        ttk.Checkbutton(bar, text=label, variable=layer_vars[key], command=lambda: redraw()).grid(
            row=n // 6, column=n % 6, sticky="w", padx=5
        )
    selector = ttk.Frame(root, padding=(4, 0, 4, 4))
    selector.pack(side="top", fill="x")
    side_vars = {s: tk.BooleanVar(value=f"tracker_{s}" in scene.z) for s in SIDES}
    for s in SIDES:
        ttk.Checkbutton(selector, text=s.capitalize(), variable=side_vars[s],
                        state="normal" if f"tracker_{s}" in scene.z else "disabled",
                        command=lambda: redraw()).pack(
            side="left"
        )
    ttk.Label(selector, text="  Model:").pack(side="left")
    names = list(scene.models) + ["none"]
    model_var = tk.StringVar(value=args.model if args.model in names else names[0])
    box = ttk.Combobox(selector, textvariable=model_var, values=names, width=24, state="readonly")
    box.pack(side="left")
    box.bind("<<ComboboxSelected>>", lambda _e: (root.focus_set(), redraw()))

    # The bottom rows are packed before the image area so it never pushes them out of the window.
    legend = ttk.Label(
        root,
        padding=(6, 0, 6, 4),
        foreground="#555",
        text="Tracker: white ring + thin axes. Wrist: yellow dot and line. Before fit: grey. Reference: magenta. "
        "Axes: x red, y green, z blue. Depth residual: green <5 mm, red behind, cyan in front.",
    )
    legend.pack(side="bottom", fill="x")
    bottom = ttk.Frame(root, padding=4)
    bottom.pack(side="bottom", fill="x")
    # A canvas does not grow to its image (a label would, and resize itself in a loop).
    body = ttk.Frame(root)
    body.pack(side="top", fill="both", expand=True)
    canvas = tk.Canvas(body, background="#181818", highlightthickness=0, width=200, height=150)
    image_item = canvas.create_image(0, 0, anchor="nw")
    initial = (
        scene.frame_index(args.frame) if args.frame is not None else max(0, min(args.start, scene.n - 1))
    )
    state = {"i": initial, "playing": False, "photo": None}
    inspector = None
    play_btn = ttk.Button(bottom, text="Play", width=6)
    play_btn.pack(side="left")
    slider = ttk.Scale(
        bottom,
        from_=0,
        to=scene.n - 1,
        orient="horizontal",
        command=lambda v: goto(int(float(v)), from_slider=True),
    )
    slider.pack(side="left", fill="x", expand=True, padx=8)
    info = ttk.Label(bottom, width=42, anchor="w")
    info.pack(side="left")
    ttk.Label(selector, text="  Stereo frame:").pack(side="left")
    frame_var = tk.StringVar(value=str(int(scene.z["frame"][initial])))
    frame_entry = ttk.Entry(selector, textvariable=frame_var, width=8)
    frame_entry.pack(side="left")

    def jump(_event=None):
        from tkinter import messagebox

        try:
            goto(scene.frame_index(int(frame_var.get())))
        except ValueError as exc:
            messagebox.showerror("Frame unavailable", str(exc))
        return "break"

    ttk.Button(selector, text="Go", command=jump, width=4).pack(side="left")
    frame_entry.bind("<Return>", jump)
    hover = ttk.Label(selector, text="Hover over either image to inspect depth.", anchor="w")
    hover.pack(side="right", padx=8)

    def redraw():
        i = state["i"]
        w, h = max(canvas.winfo_width(), 200), max(canvas.winfo_height(), 150)
        layers = {k: v.get() for k, v in layer_vars.items()}
        sides = [s for s in SIDES if side_vars[s].get()]
        img = compose(scene, i, layers, sides, model_var.get(), w, h)
        state["photo"] = ImageTk.PhotoImage(Image.fromarray(img[:, :, ::-1]))
        canvas.itemconfigure(image_item, image=state["photo"])
        info.configure(
            text=f"frame {i} / {scene.n - 1}   stereo #{int(scene.z['frame'][i])}   t {scene.t[i]:.2f} s"
        )
        if inspector is not None:
            inspector.update()

    def goto(i, from_slider=False):
        target = int(np.clip(i, 0, scene.n - 1))
        if from_slider and target == state["i"]:
            return
        state["i"] = target
        if not from_slider:
            slider.set(state["i"])
        if root.focus_get() is not frame_entry:
            frame_var.set(str(int(scene.z["frame"][state["i"]])))
        redraw()

    period_ms = max(
        1, int(round(1000 * float(np.median(np.diff(scene.z["t_capture"]))))) if scene.n > 1 else 33
    )

    def tick():
        if not state["playing"]:
            return
        if state["i"] >= scene.n - 1:
            toggle_play()
            return
        goto(state["i"] + 1)
        root.after(period_ms, tick)

    def toggle_play(_e=None):
        state["playing"] = not state["playing"]
        play_btn.configure(text="Pause" if state["playing"] else "Play")
        if state["playing"]:
            tick()

    play_btn.configure(command=toggle_play)
    fps = max(1, int(round(1000 / max(period_ms, 1))))

    def shortcut(callback):
        def call(event):
            if event.widget.winfo_class() in ("TEntry", "Entry", "Text", "TCombobox", "TScale"):
                return
            callback(event)
            return "break"

        return call

    root.bind("<space>", shortcut(toggle_play))
    root.bind("<Left>", shortcut(lambda _e: goto(state["i"] - 1)))
    root.bind("<Right>", shortcut(lambda _e: goto(state["i"] + 1)))
    root.bind("<Shift-Left>", shortcut(lambda _e: goto(state["i"] - fps)))
    root.bind("<Shift-Right>", shortcut(lambda _e: goto(state["i"] + fps)))
    for n, (key, _) in enumerate(LAYERS, start=1):
        root.bind(str(n), shortcut(lambda _e, k=key: (layer_vars[k].set(not layer_vars[k].get()), redraw())))
    root.bind("l", shortcut(lambda _e: (side_vars["left"].set(not side_vars["left"].get()), redraw())))
    root.bind("r", shortcut(lambda _e: (side_vars["right"].set(not side_vars["right"].get()), redraw())))
    pending = {"id": None}

    def on_resize(_e):
        if pending["id"]:
            root.after_cancel(pending["id"])
        pending["id"] = root.after(60, redraw)

    canvas.bind("<Configure>", on_resize)

    def inspect_pixel(event):
        image = scene.image(state["i"])
        if image is None:
            return
        h0, w0 = image.shape[:2]
        panels = 2 if layer_vars["depth"].get() else 1
        cw, ch = max(canvas.winfo_width(), 200), max(canvas.winfo_height(), 150)
        scale = max(min((cw - GAP_PX * (panels - 1)) / (panels * w0), ch / h0), 0.1)
        pw, ph = int(w0 * scale), int(h0 * scale)
        x0 = (cw - (panels * pw + GAP_PX * (panels - 1))) // 2
        y0 = (ch - ph) // 2
        for k in range(panels):
            x = (event.x - x0 - k * (pw + GAP_PX)) / scale
            y = (event.y - y0) / scale
            if 0 <= x < w0 and 0 <= y < h0:
                depth = scene.depth(state["i"])
                value = depth[int(y), int(x)] if depth is not None else 0
                hover.configure(
                    text=f"Pixel ({int(x)}, {int(y)}) | "
                    + (f"depth {value:.3f} m" if value > 0 else "no stereo depth")
                )
                return

    canvas.bind("<Motion>", inspect_pixel)
    if not args.compact:
        from .wrist_inspector import Inspector

        inspector = Inspector(body, scene, state, model_var, redraw, goto)
        inspector.position.set(args.position_anchor)
        inspector.orientation.set(args.orientation_anchor)
        inspector.change_weight()
    scene.preview_weights = (args.position_anchor, args.orientation_anchor)
    for side in SIDES:
        diag = scene.diagnostics(model_var.get(), side)
        if diag is not None and args.reference_frame is not None:
            diag.set_reference(args.reference_frame)
    canvas.pack(side="left", fill="both", expand=True)
    root.after(100, lambda: goto(state["i"]))
    root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("session")
    parser.add_argument(
        "--model", default="mano", help="hand model shown first (processed/<model>_<side>.npz)"
    )
    parser.add_argument("--start", type=int, default=0, help="first frame (index into synced.npz)")
    parser.add_argument(
        "--frame", type=int, help="original stereo frame ID, e.g. 2653 (takes precedence over --start)"
    )
    parser.add_argument(
        "--reference-frame", type=int, help="reference stereo frame; default median saved offset"
    )
    parser.add_argument(
        "--position-anchor", type=float, default=0, help="diagnostic preview strength 0..1; does not refit"
    )
    parser.add_argument(
        "--orientation-anchor", type=float, default=0, help="palm-frame correction preview strength 0..1"
    )
    parser.add_argument("--compact", action="store_true", help="hide diagnostics dock")
    parser.add_argument(
        "--export-analysis", type=Path, help="write JSON, CSV and a plot here, without opening a window"
    )
    parser.add_argument("--near", type=float, default=0.1)
    parser.add_argument("--far", type=float, default=1.0)
    parser.add_argument(
        "--off",
        nargs="*",
        default=["before", "residual"],
        choices=[k for k, _ in LAYERS],
        help="layers switched off at start",
    )
    parser.add_argument("--geometry", default="1800x1000")
    parser.add_argument("--no-topmost", action="store_true")
    args = parser.parse_args(argv)
    if not (0 <= args.position_anchor <= 1 and 0 <= args.orientation_anchor <= 1):
        parser.error("anchor strengths must be between 0 and 1")
    if args.near >= args.far:
        parser.error("--near must be less than --far")
    if args.export_analysis:
        from .wrist_debug import export_analysis

        scene = Scene(args.session, near=args.near, far=args.far)
        if args.model not in scene.models:
            parser.error(f"Unknown model {args.model}")
        if args.frame is not None:
            scene.frame_index(args.frame)
        result = export_analysis(scene, args.model, args.export_analysis, args.frame)
        print(json.dumps(result, indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
