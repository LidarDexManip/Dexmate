"""Tk diagnostics dock for layer_view; imports GUI dependencies only on use."""

from __future__ import annotations

import numpy as np

from .wrist_debug import angles, depth_evidence


class Inspector:
    def __init__(self, parent, scene, state, model_var, redraw, goto):
        import tkinter as tk
        from tkinter import ttk

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.scene, self.state, self.model_var = scene, state, model_var
        self.redraw, self.goto = redraw, goto
        available = scene.models.get(model_var.get(), {})
        self.side = tk.StringVar(value=next((s for s in ("left", "right") if s in available), "left"))
        self.position = tk.DoubleVar(value=0)
        self.orientation = tk.DoubleVar(value=0)
        self.local = tk.BooleanVar(value=True)
        self.plot_key = None
        self.frame = ttk.Frame(parent, padding=8, width=470)
        self.frame.pack(side="right", fill="y")
        self.frame.pack_propagate(False)
        header = ttk.Frame(self.frame)
        header.pack(fill="x")
        ttk.Label(header, text="Wrist diagnostics", font=("TkDefaultFont", 12, "bold")).pack(side="left")
        box = ttk.Combobox(
            header, textvariable=self.side, values=["left", "right"], state="readonly", width=7
        )
        box.pack(side="right")
        box.bind("<<ComboboxSelected>>", lambda _e: redraw())
        self.reference_label = ttk.Label(
            self.frame, text="Reference: median saved fit; an estimate, not ground truth.", wraplength=445
        )
        self.reference_label.pack(fill="x", pady=4)
        refs = ttk.Frame(self.frame)
        refs.pack(fill="x")
        self.anchor_widgets = []
        for title, current in [("Use current frame", True), ("Use median", False)]:
            button = ttk.Button(refs, text=title, command=lambda c=current: self.reference(c))
            button.pack(side="left", padx=2)
            self.anchor_widgets.append(button)
        ttk.Label(
            self.frame, text="Prior preview only — does not refit or save poses.", foreground="#714a00"
        ).pack(fill="x", pady=(8, 0))
        self.labels = []
        for name, var in [
            ("Position anchor", self.position),
            ("Rotation correction anchor", self.orientation),
        ]:
            row = ttk.Frame(self.frame)
            row.pack(fill="x")
            label = ttk.Label(row, text=f"{name}: 0%", width=31)
            label.pack(side="left")
            self.labels.append((label, name, var))
            scale = ttk.Scale(row, from_=0, to=1, variable=var, command=self.change_weight)
            scale.pack(side="right", fill="x", expand=True)
            self.anchor_widgets.append(scale)
        ttk.Label(
            self.frame,
            text="Both hands: 0% = saved fit; 100% = reference offset/correction.",
            wraplength=445,
        ).pack(fill="x")
        self.text = tk.Text(
            self.frame,
            height=22,
            width=58,
            font=("TkFixedFont", 9),
            wrap="word",
            background="#f6f6f6",
            borderwidth=0,
        )
        self.text.pack(fill="x", pady=6)
        opts = ttk.Frame(self.frame)
        opts.pack(fill="x")
        ttk.Checkbutton(opts, text="Zoom to ±3 seconds", variable=self.local, command=redraw).pack(
            side="left"
        )
        ttk.Label(opts, text="Click a curve to seek").pack(side="right")
        fig = Figure(figsize=(4.5, 3.8), dpi=90, layout="constrained")
        self.axes = fig.subplots(3, 1, sharex=True)
        self.chart = FigureCanvasTkAgg(fig, master=self.frame)
        self.chart.get_tk_widget().pack(fill="both", expand=True)
        self.chart.mpl_connect("button_press_event", self.seek)
        self.pending = None

    def change_weight(self, _value=None):
        self.scene.preview_weights = (self.position.get(), self.orientation.get())
        for label, name, var in self.labels:
            label.configure(text=f"{name}: {var.get():.0%}")
        if self.pending is not None:
            self.frame.after_cancel(self.pending)
        self.pending = self.frame.after(80, self._redraw)

    def _redraw(self):
        self.pending = None
        self.redraw()

    def reference(self, current):
        from tkinter import messagebox

        diag = self.scene.diagnostics(self.model_var.get(), self.side.get())
        if diag is None:
            return
        try:
            diag.set_reference(int(self.scene.z["frame"][self.state["i"]]) if current else None)
        except ValueError as exc:
            messagebox.showerror("Reference unavailable", str(exc))
            return
        self.plot_key = None
        self.redraw()

    def seek(self, event):
        if event.inaxes is not None and event.xdata is not None:
            i = int(np.argmin(np.abs(self.scene.z["frame"] - event.xdata)))
            self.goto(i)

    def update(self):
        scene = self.scene
        i = self.state["i"]
        side = self.side.get()
        name = self.model_var.get()
        fit = scene.model(name).get(side, {})
        recorded = str(fit.get("keypoint_source", "")) == "recorded_glove"
        for widget in self.anchor_widgets:
            widget.configure(state="disabled" if recorded else "normal")
        diag = scene.diagnostics(name, side)
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        if recorded:
            if str(fit.get("pose_source", "")) == "sam3_hawor_depth":
                self.show_multisensor(fit, name, side, i)
            elif str(fit.get("pose_source", "")) in ("kalman_constant_depth", "kalman_spline_depth"):
                self.show_depth_refined(fit, name, side, i)
            else:
                self.show_recorded(fit, name, side, i)
            return
        if diag is None or not diag.valid[i]:
            self.text.insert("end", "No valid model/tracker/wrist pose at this frame.")
            self.text.configure(state="disabled")
            for ax in self.axes:
                ax.clear()
            self.chart.draw_idle()
            self.plot_key = None
            return
        h = scene.hand(i, side, scene.model(name), name)
        self.reference_label.configure(text="Reference: " + diag.reference)
        preview = diag.preview(i, *scene.preview_weights)

        def vec(a):
            return " ".join(f"{v:7.1f}" for v in np.asarray(a) * 1000)

        o = diag.offset[i]
        raw = diag.offset_before[i]
        shift = (diag.after[i] - diag.before[i]) * 1000
        camera = scene.z["T_world_camera"][i]
        shift_cam = camera[:3, :3].T @ shift
        lines = [
            f"Stereo #{int(scene.z['frame'][i])} | synced index {i}",
            "Offset in TRACKER axes (mm):     x       y       z",
            f"Calibrated wrist:        {vec(raw)}",
            f"Saved fit:               {vec(o)}",
            f"Reference:               {vec(diag.anchor_offset)}",
            f"Preview:                 {vec(preview['offset'])}",
            f"Length: {np.linalg.norm(raw) * 1000:.1f} → {np.linalg.norm(o) * 1000:.1f} mm (reference {np.linalg.norm(diag.anchor_offset) * 1000:.1f})",
            f"From reference: {diag.deviation_mm[i]:.1f} mm; rotation {diag.angle_from_anchor[i]:.1f}°",
            f"Total fitting rotation: {float(angles(diag.correction_R[i])):.1f}°",
            f"Wrist displacement: {np.linalg.norm(shift):.1f} mm",
            "Camera displacement (right, down, away), mm:",
            "  " + " ".join(f"{v:+.1f}" for v in shift_cam),
        ]
        kalman = str(fit.get("pose_source", "")) == "rgb_tracker_kalman"
        rgb_anchors = kalman or str(fit.get("pose_source", "")) == "rgb_tracker_anchors"
        if kalman:
            lines += [
                f"Kalman estimator: {fit['estimator_mode']}; DEPTH FITTING OFF.",
                f"Detector threshold >= {float(fit['detection_threshold']):.2f}; consistency + innovation gates.",
                f"This frame: {fit['support_kind'][i]}",
                f"Position update: {bool(fit['observation_accepted'][i])}; rotation update: {bool(fit['rotation_update_accepted'][i])}",
                f"Source: {fit['observation_source'][i] or 'none'}; box score: {fit['observation_score'][i]:.3f}",
                f"RGB frames: {int(fit['anchor_previous_frame'][i])} / {int(fit['anchor_next_frame'][i])}; nearest {fit['anchor_distance_s'][i]:.1f}s",
                f"Offset sigma: {fit['position_sigma_mm'][i]:.1f} mm; orientation sigma: {fit['rotation_sigma_deg'][i]:.1f} deg",
                f"Link length: {fit['link_length_mm'][i]:.1f} +/- {fit['link_length_sigma_mm'][i]:.1f} mm (1 sigma)",
                f"Stationary deviation prior: {float(fit['prior_offset_sigma_mm']):.1f} mm / {float(fit['prior_rotation_sigma_deg']):.1f} deg.",
                "Sigma is assumed-model uncertainty, not verified accuracy.",
                "White cross = accepted RGB position update.",
                "Tracker motion is applied directly; relative pose is filtered.",
            ]
        elif rgb_anchors:
            lines += [
                "RGB wrist anchors + tracker motion; DEPTH FITTING OFF.",
                f"This frame: {fit['support_kind'][i]}",
                f"Anchor frames: {int(fit['anchor_previous_frame'][i])} / {int(fit['anchor_next_frame'][i])}",
                f"Forward/backward blend: {fit['anchor_blend'][i]:.2f}; nearest anchor {fit['anchor_distance_s'][i]:.2f} s away",
                f"Accepted RGB wrist here: {bool(fit['observation_accepted'][i])}",
                f"Observation source: {fit['observation_source'][i] or 'none'}",
                "White cross = accepted RGB wrist location.",
                "Range: tracker/RGB calibration; no stereo-depth input.",
                "Orientation between anchors follows tracker rotation.",
                "Long gaps are propagated estimates, not visual measurements.",
            ]
        else:
            lines += [
                "Pose chain: world → tracker → wrist; palm IMU → wrist rotation.",
                "Depth residual: model Z − stereo Z. + = behind surface.",
            ]
        for label, mesh in [
            ("Before fit", h.get("mesh_before")),
            ("Saved fit", (scene.model(name)[side]["vertices"][i], scene.model(name)[side]["faces"])),
            ("Preview", h.get("mesh")),
        ]:
            if rgb_anchors:
                break
            if mesh is None:
                continue
            e = depth_evidence(*mesh, camera, scene.K, scene.depth(i))
            if e is None or e["median_mm"] is None:
                lines.append(f"{label}: no valid depth support")
                continue
            lines.append(
                f"{label}: loss {e['loss']:.3f}, median {e['median_mm']:+.1f} mm, valid depth {e['coverage']:.0%}"
            )
        if not rgb_anchors:
            lines += [
                "Loss: mean squared residual, capped at 15 mm; no glove segmentation.",
                "Residual colours: green <5 mm; red behind; cyan in front.",
                "Ghost grey = before rigid fit; magenta cross = reference.",
                "Orientation anchor constrains correction, not wrist bending.",
            ]
        self.text.insert("end", "\n".join(lines))
        self.text.configure(state="disabled")
        # Rebuild only on model/reference/weight changes; seeking moves cursors.
        key = (name, side, diag.reference, *diag.anchor_offset, *scene.preview_weights)
        x = diag.frames
        if key != self.plot_key:
            for ax in self.axes:
                ax.clear()
                ax.grid(alpha=0.2)
                ax.tick_params(labelsize=8)
            for k, colour in enumerate(("#d64040", "#239d49", "#386bdf")):
                self.axes[0].plot(
                    x,
                    np.where(diag.valid, diag.offset[:, k] * 1000, np.nan),
                    color=colour,
                    label="xyz"[k],
                    linewidth=1,
                )
                self.axes[0].axhline(diag.anchor_offset[k] * 1000, color=colour, linestyle=":", linewidth=0.8)
            self.axes[0].set_ylabel("offset mm", fontsize=8)
            self.axes[0].legend(ncol=3, fontsize=7, loc="upper right")
            self.axes[1].plot(x, diag.deviation_mm, label="saved", color="#111", linewidth=1)
            self.axes[1].plot(
                x,
                (1 - scene.preview_weights[0]) * diag.deviation_mm,
                label="preview",
                color="#bc00bc",
                linewidth=1,
            )
            self.axes[1].set_ylabel("anchor Δ mm", fontsize=8)
            self.axes[1].legend(fontsize=7, loc="upper right")
            self.axes[2].plot(x, diag.angle_from_anchor, color="#111", linewidth=1)
            self.axes[2].plot(
                x, (1 - scene.preview_weights[1]) * diag.angle_from_anchor, color="#bc00bc", linewidth=1
            )
            self.axes[2].set_ylabel("anchor Δ deg", fontsize=8)
            self.axes[2].set_xlabel("Original stereo frame", fontsize=8)
            self.cursors = [ax.axvline(x[i], color="#e98500", linewidth=1) for ax in self.axes]
            self.plot_key = key
        for cursor in self.cursors:
            cursor.set_xdata([x[i], x[i]])
        if self.local.get():
            lo = max(0, int(np.searchsorted(scene.t, scene.t[i] - 3)))
            hi = min(scene.n - 1, int(np.searchsorted(scene.t, scene.t[i] + 3)))
            self.axes[-1].set_xlim(x[lo] - 0.5, x[hi] + 0.5)
        else:
            lo, hi = 0, scene.n - 1
            self.axes[-1].set_xlim(x[0] - 0.5, x[-1] + 0.5)
        mask = diag.valid[lo : hi + 1]
        values = [
            np.r_[diag.offset[lo : hi + 1][mask].ravel() * 1000, diag.anchor_offset * 1000],
            np.r_[0, diag.deviation_mm[lo : hi + 1][mask]],
            np.r_[0, diag.angle_from_anchor[lo : hi + 1][mask]],
        ]
        for ax, value in zip(self.axes, values):
            a, b = np.nanmin(value), np.nanmax(value)
            pad = max((b - a) * 0.12, 1)
            ax.set_ylim(a - pad, b + pad)
        self.chart.draw_idle()

    def show_multisensor(self, fit, name, side, i):
        self.reference_label.configure(text="SAM3/HaWoR image reference; recorded glove fingers fixed.")
        supported = bool(fit['rgb_supported'][i])
        has_depth = bool(fit.get('depth_fitting', False))
        lines = [f"Stereo #{int(self.scene.z['frame'][i])} | {side}",
                 ("RGB + finger depth + weak tracker motion. No WiLoR." if has_depth else
                  "RGB + mask + weak tracker motion, before depth. No WiLoR."),
                 f"Tracker-to-wrist length: {fit['link_length_mm'][i]:.2f} mm",
                 f"Surface inflation: {float(fit['inflation_mm']):.1f} mm; original glove joint geometry.",
                 "RGB supported" if supported else "OUT OF VIEW: fitted mount held constant, carried by tracker."]
        if 'rgb_guard_reason' in fit:
            lines[1] = ('Guarded RGB + independent SAM3/depth + tracker propagation. No WiLoR.' if has_depth else
                        'Guarded RGB + independent SAM3 + tracker propagation, before depth. No WiLoR.')
        if 'pose_review_flag' in fit and fit['pose_review_flag'][i]:
            lines += ['WRIST UNCERTAIN: fitted fingertips conflict with the visible glove; reference validity is false.',
                      f"Median fingertip distance outside SAM3: {fit['pose_mask_error_px'][i]:.1f} px"]
        interpolated=self.scene.z.get(f'tracker_position_interpolated_{side}')
        if interpolated is not None and interpolated[i]:
            lines += ['Tracker position is interpolated across a recorded dropout; its rotation is measured.']
        if supported:
            lines += [f"RGB temporal weight: {fit['rgb_frame_weight'][i]:.3f} (heuristic, not probability)",
                      f"Median joint disagreement with HaWoR: {np.median(fit['rgb_error_px'][i]):.1f} px",
                      "Finger disagreement is expected: the glove supplies articulation."]
        if 'rgb_guard_reason' in fit:
            reason=int(fit['rgb_guard_reason'][i])
            labels={1:'rotation inconsistent',2:'offset inconsistent',4:'link length inconsistent',
                    8:'local pose jump',16:'no image estimate',32:'landmarks outside SAM3 mask'}
            status='; '.join(v for bit,v in labels.items() if reason&bit) or 'accepted'
            lines += [f"HaWoR observation: {status}",
                      f"Image-pose mounting deviation: {fit['rgb_mount_angle_deg'][i]:.1f} deg / "
                      f"{fit['rgb_mount_offset_error_mm'][i]:.1f} mm",
                      f"Fitted mounting rotation from consensus: {fit['guard_fitted_angle_deg'][i]:.1f} deg"]
            if supported and reason:
                lines += ['HaWoR weight is zero. Tracker bridges trusted neighbors; SAM3/depth remain active.']
            if 'rgb_seed_guard_reason' in fit and int(fit['rgb_seed_guard_reason'][i])&6:
                lines += ['RGB-only metric seed unreliable; excluded from mounting anchors.']
            if 'rgb_mask_error_px' in fit:
                lines += [f"Palm landmark distance outside SAM3: {fit['rgb_mask_error_px'][i]:.1f} px"]
        counts = fit['depth_region_samples'][i]
        if counts.sum():
            for j, finger in enumerate(('thumb','index','middle','ring','pinky')):
                lines.append(f"{finger}: tip {int(counts[j])} / shaft {int(counts[j+5])} depth pairs")
            lines.append(f"Palm: {int(counts[10])}; active palm contribution capped at 10%.")
        else:
            lines.append(f"No saved depth pairs here; sampled every {int(fit.get('depth_sample_stride',3))} frames.")
        lines += ["fusion_rgb: same glove before stereo refinement. fusion: final.",
                  "Depth errors are fitted-surface consistency, not ground truth.",
                  "Legacy before/anchor/residual overlays are not this estimator's factors."]
        self.text.insert('end','\n'.join(lines));self.text.configure(state='disabled')
        x=self.scene.z['frame'];key=(name,side,'multisensor')
        if key!=self.plot_key:
            rgb=np.median(fit['rgb_error_px'],axis=1);rgb[~fit['rgb_supported'].astype(bool)]=np.nan
            values=[fit['link_length_mm'],rgb,fit['depth_region_samples'][:,:5].sum(1)]
            for ax,value,label in zip(self.axes,values,['link mm','RGB px','tip pairs']):
                ax.clear();ax.plot(x,value,linewidth=.8);ax.set_ylabel(label,fontsize=8);ax.grid(alpha=.2)
                if 'rgb_accepted' in fit:
                    rejected=fit['rgb_supported'].astype(bool)&~fit['rgb_accepted'].astype(bool)
                    ax.plot(x[rejected],value[rejected],'.',color='red',markersize=2)
            self.axes[-1].set_xlabel('Original stereo frame',fontsize=8)
            self.cursors=[ax.axvline(x[i],color='#e98500',linewidth=1) for ax in self.axes]
            self.plot_key=key
        for cursor in self.cursors:cursor.set_xdata([x[i],x[i]])
        self.chart.draw_idle()

    def show_depth_refined(self, fit, name, side, i):
        """Fixed fingers with a refined wrist; preserve disabled anchor sliders."""
        self.reference_label.configure(text="Reference: saved Kalman result. No interactive pose changes.")
        lines = [f"Stereo #{int(self.scene.z['frame'][i])} | {side}",
                 f"Tracker-to-wrist length: {fit['link_length_mm'][i]:.2f} mm"]
        smooth = str(fit.get("pose_source", "")) == "kalman_spline_depth"
        lines += [
            (f"Kalman prior + smooth depth correction; spline knots {float(fit.get('depth_knot_interval_s', 1)):.1f}s."
             if smooth else "Kalman prior + ONE constant tracker-frame depth correction."),
            f"Added translation xyz: {fit['depth_translation_mm'][i].round(2)} mm",
            f"Added rotation: {fit['depth_rotation_deg'][i]:.2f} deg",
            f"Surface inflation: {float(fit['inflation_mm']):.1f} mm; recorded joints unchanged.",
            "Depth budgets: fingertips 60%; fingers 30%; palm 10%; cuff 0%.",
            f"Correction prior: {float(fit['prior_offset_sigma_mm']):.1f} mm / {float(fit['prior_rotation_sigma_deg']):.1f} deg.",
            f"EMF thumb..pinky: {fit['emf_confidence'][i].round(2)}",
            "Region errors below use fixed initial matches, surface-normal distance.",
        ]
        if smooth:
            lines += [
                "Loose trial: depth can move the wrist by centimetres / tens of degrees.",
                f"Palm capped at {float(fit.get('depth_palm_fraction_cap', 1)):.0%} of active depth weight.",
                "Full 3D fingertip residual + surface-normal depth residual.",
            ]
        counts = fit['depth_region_samples'][i]
        errors = fit['depth_region_error_mm'][i]
        if counts.sum() == 0:
            lines.append(f"No stored usable depth samples here (evaluation sampled every {int(fit.get('depth_sample_stride', 6))} frames).")
        else:
            for j, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
                lines.append(f"{finger}: tip {int(counts[j])} pairs / {errors[j]:.1f} mm; shaft {int(counts[j+5])} / {errors[j+5]:.1f} mm")
            lines.append(f"Palm: {int(counts[10])} pairs / {errors[10]:.1f} mm")
        lines += [
            "Compare depth_prior (same 5 mm surface) with depth_refined.",
            "depth_refined_raw shows the corrected pose without inflation.",
            "rgb_kalman is the original result. Before/anchor refer to old calibration/median.",
            "Residual colour overlay is legacy same-pixel depth, NOT the fitting loss.",
        ]
        self.text.insert("end", "\n".join(lines))
        self.text.configure(state="disabled")
        x = self.scene.z["frame"]
        key = (name, side, "depth-refined")
        if key != self.plot_key:
            values = [fit["link_length_mm"], fit["depth_region_samples"][:, :5].sum(1),
                      fit["depth_region_samples"][:, 5:10].sum(1)]
            labels = ["link length mm", "tip samples", "finger samples"]
            for ax, value, label in zip(self.axes, values, labels):
                ax.clear()
                keep = np.isfinite(value) if label == "link length mm" else value > 0
                if label == "link length mm":
                    ax.plot(x[keep], value[keep], linewidth=1)
                else:
                    ax.plot(x[keep], value[keep], linestyle="none", marker=".", markersize=2)
                ax.set_ylabel(label, fontsize=8)
                ax.tick_params(labelsize=8)
                ax.grid(alpha=0.2)
            self.axes[-1].set_xlabel("Original stereo frame", fontsize=8)
            self.cursors = [ax.axvline(x[i], color="#e98500", linewidth=1) for ax in self.axes]
            self.plot_key = key
        for cursor in self.cursors:
            cursor.set_xdata([x[i], x[i]])
        lo, hi = 0, self.scene.n - 1
        if self.local.get():
            lo = max(0, int(np.searchsorted(self.scene.t, self.scene.t[i] - 3)))
            hi = min(hi, int(np.searchsorted(self.scene.t, self.scene.t[i] + 3)))
        self.axes[-1].set_xlim(x[lo] - 0.5, x[hi] + 0.5)
        self.chart.draw_idle()

    def show_recorded(self, fit, name, side, i):
        """Raw sample provenance and confidence; no offset optimization controls."""
        from .hands import FINGER_BONES

        self.reference_label.configure(text="Recorded glove skeleton. Anchor controls are disabled.")
        valid = np.asarray(fit["valid"], bool)
        a, b = np.asarray(FINGER_BONES).T
        lengths = np.linalg.norm(fit["joints21"][:, b] - fit["joints21"][:, a], axis=2) * 1000
        lines = [
            f"Stereo #{int(self.scene.z['frame'][i])} | synced index {i}",
            f"Source: pc/glove.bin, {side} glove",
            "Nearest recorded skeleton; no joint interpolation.",
            "Placement: existing calibrated wrist pose.",
            "No depth fitting, finger repair or anchor correction.",
            "Thickness is illustrative, not measured anatomy.",
            f"Palm thickness: {float(fit['palm_thickness_m']) * 1000:g} mm",
        ]
        if valid[i]:
            lines += [
                f"Sample minus image capture time: {fit['sample_dt_ms'][i]:+.3f} ms",
                "Recorded segment lengths (mm), base to tip:",
            ]
            for f, label in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky")):
                lengths_text = " / ".join(f"{v:.1f}" for v in lengths[i, f * 3 : f * 3 + 3])
                conf = fit["confidence"][i, 1 + f * 4 : 5 + f * 4]
                lines.append(f"{label:6s}: {lengths_text}; min conf {conf.min():.2f}")
            lines += [
                "Confidence is the SDK skeleton's, not the EMF sensor's.",
                "Low-confidence fingers are shown as recorded.",
                "Keys 5 / 6 toggle skeleton / surface.",
                "Bone change below is vs first valid sample, not a fit.",
            ]
        else:
            lines.append("No valid raw sample/wrist pose at this frame.")
        self.text.insert("end", "\n".join(lines))
        self.text.configure(state="disabled")
        key = (name, side, "recorded")
        x = self.scene.z["frame"]
        if key != self.plot_key:
            first = np.flatnonzero(valid)[0] if valid.any() else 0
            values = [
                fit["sample_dt_ms"],
                fit["confidence"].min(axis=1),
                np.max(np.abs(lengths - lengths[first]), axis=1),
            ]
            labels = ["sample Δ ms", "min confidence", "bone Δ mm"]
            for ax, value, label in zip(self.axes, values, labels):
                ax.clear()
                ax.plot(x, np.where(valid, value, np.nan), linewidth=1)
                ax.set_ylabel(label, fontsize=8)
                ax.tick_params(labelsize=8)
                ax.grid(alpha=0.2)
            self.axes[1].set_ylim(-0.05, 1.05)
            self.axes[-1].set_xlabel("Original stereo frame", fontsize=8)
            self.cursors = [ax.axvline(x[i], color="#e98500", linewidth=1) for ax in self.axes]
            self.plot_key = key
        for cursor in self.cursors:
            cursor.set_xdata([x[i], x[i]])
        lo, hi = 0, self.scene.n - 1
        if self.local.get():
            lo = max(0, int(np.searchsorted(self.scene.t, self.scene.t[i] - 3)))
            hi = min(hi, int(np.searchsorted(self.scene.t, self.scene.t[i] + 3)))
        self.axes[-1].set_xlim(x[lo] - 0.5, x[hi] + 0.5)
        self.chart.draw_idle()
