"""
SafePath AI — Live Detection Test (Tkinter Display)
=====================================================
Plays a video file (or webcam) with live AI detections rendered in a
Tkinter window.  Uses cv2 ONLY for capture + image processing — no
cv2.imshow() calls — so it works with opencv-python-headless too.

Usage
-----
    python test.py                                        # webcam
    python test.py --source road_video.mp4               # video file
    python test.py --source video.mp4 --speed 0.5        # slow-motion

Controls
--------
    Q / ESC  → Quit
    SPACE    → Pause / Resume
    S        → Save current annotated frame as PNG
    R        → Reset detection history
"""

import sys
import base64
import time
import argparse
from pathlib import Path
from datetime import datetime

import tkinter as tk
from tkinter import font as tkfont

# ── Project path ──────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

# Optional PIL for faster tkinter image display
try:
    from PIL import Image, ImageTk
    _PIL = True
except ImportError:
    _PIL = False

from config.logging_config import setup_logging
from ai_detection.detector import RoadDetector
from retro_reflectivity.reflectivity import ReflectivityAnalyzer, ReflectivityCategory
from distance.distance_estimator import DistanceEstimator
from lighting.lighting import LightingDetector, LightCondition

setup_logging("INFO")

# ── Display config ────────────────────────────────────────────────────────────
DISPLAY_W = 1100
DISPLAY_H = 620
PANEL_W   = 280

# ── Colour palette (BGR for cv2) ──────────────────────────────────────────────
_C = {
    "road_sign":    (255, 200,  0),
    "lane_marking": (100, 255,  0),
    "speed_breaker":(255, 140,  0),
    "sharp_turn":   (255,  50,  0),
    "pothole":      (255,   0, 100),
    "stop sign":    (255,  50,  0),
    "traffic light":(200, 255,   0),
    "poor_lighting":(100, 100, 100),
    "default":      (0,   255, 255),
}
_REF_C = {
    ReflectivityCategory.GOOD:     (80,  220,   0),
    ReflectivityCategory.MODERATE: (255, 200,   0),
    ReflectivityCategory.POOR:     (255, 140,   0),
    ReflectivityCategory.CRITICAL: (255,  40,   0),
}
_LIGHT_C = {
    LightCondition.DAYLIGHT: (80,  220,   0),
    LightCondition.DUSK:     (255, 200,   0),
    LightCondition.SHADOW:   (255, 140,   0),
    LightCondition.NIGHT:    (255,  40,   0),
}

# ── cv2 drawing helpers ───────────────────────────────────────────────────────

def _semi(img, pt1, pt2, colour, alpha=0.55, radius=6):
    """Semi-transparent filled rounded rectangle (cv2, no GUI needed)."""
    overlay = img.copy()
    x1, y1 = pt1; x2, y2 = pt2; r = radius
    cv2.rectangle(overlay, (x1+r, y1), (x2-r, y2), colour, -1)
    cv2.rectangle(overlay, (x1, y1+r), (x2, y2-r), colour, -1)
    for cx, cy in [(x1+r, y1+r),(x2-r, y1+r),(x1+r, y2-r),(x2-r, y2-r)]:
        cv2.circle(overlay, (cx, cy), r, colour, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)


def _label(img, text, x, y, bg, fg=(255,255,255), scale=0.52, thick=1):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 4
    _semi(img, (x, y-th-2*pad), (x+tw+2*pad, y), bg, alpha=0.88, radius=4)
    cv2.putText(img, text, (x+pad, y-pad),
                cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def draw_detection(img, det, ref_result, dist_est):
    x, y, w, h = det.bbox
    ih, iw = img.shape[:2]
    x = max(0, min(x, iw-1)); y = max(0, min(y, ih-1))
    x2 = max(0, min(x+w, iw-1)); y2 = max(0, min(y+h, ih-1))
    if x2 <= x or y2 <= y: return

    col  = _C.get(det.label, _C["default"])
    corn = 16
    for (cx, cy, dx, dy) in [(x,y,1,1),(x2,y,-1,1),(x,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(img, (cx, cy), (cx+dx*corn, cy), col, 2)
        cv2.line(img, (cx, cy), (cx, cy+dy*corn), col, 2)

    _label(img, f"{det.label.replace('_',' ').title()}  {int(det.confidence*100)}%",
           x, max(y-2, 14), col)

    if dist_est and dist_est.distance_m < 500:
        _label(img, f"{dist_est.distance_m:.1f} m", x, y2+20,
               (40, 40, 60), fg=(200, 220, 255), scale=0.44)

    if ref_result:
        bar_h = max(y2-y, 10)
        fill  = int(bar_h * ref_result.value)
        bx    = min(x2+6, iw-12)
        rc    = _REF_C.get(ref_result.category, (200,200,200))
        cv2.rectangle(img, (bx, y), (bx+7, y2), (50,50,50), -1)
        cv2.rectangle(img, (bx, y2-fill), (bx+7, y2), rc, -1)
        dot   = (0,220,80) if ref_result.irc_compliant else (0,40,255)
        cv2.circle(img, (bx+3, y-8), 5, dot, -1)
        cv2.putText(img, ref_result.category.value[:3].upper(),
                    (bx-1, y2+18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, rc, 1, cv2.LINE_AA)

    if dist_est and dist_est.alert_message:
        ac = (0,40,255) if dist_est.distance_m <= 20 else (0,140,255)
        cv2.putText(img, f"! {dist_est.alert_message}", (x, max(y-28, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ac, 2, cv2.LINE_AA)


def draw_overlay(img, fps, frame_no, light_result, n_det, paused):
    """HUD panel drawn directly onto the cv2 frame."""
    lc   = light_result.condition if light_result else LightCondition.DAYLIGHT
    lc_c = _LIGHT_C.get(lc, (200,200,200))

    _semi(img, (8, 8), (330, 120), (15,15,25), alpha=0.72, radius=8)
    cv2.line(img, (0,0), (img.shape[1],0), (255,180,0), 2)

    lines = [
        (f"SafePath AI  |  {'PAUSED' if paused else 'LIVE'}",
         (80,220,255) if not paused else (0,140,255)),
        (f"FPS {fps:5.1f}   Frame {frame_no}",      (190,190,190)),
        (f"Lighting: {lc.value}",                    lc_c),
        (f"Detections: {n_det}",                     (190,190,190)),
        ("[Q] Quit  [SPACE] Pause  [S] Save",         (100,100,100)),
    ]
    for i, (txt, col) in enumerate(lines):
        cv2.putText(img, txt, (16, 28 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    # Legend
    h = img.shape[0]
    cats = [
        ("Good ≥70%",    _REF_C[ReflectivityCategory.GOOD]),
        ("Moderate 45%", _REF_C[ReflectivityCategory.MODERATE]),
        ("Poor 25%",     _REF_C[ReflectivityCategory.POOR]),
        ("Critical",     _REF_C[ReflectivityCategory.CRITICAL]),
    ]
    lw = 165; lh = 14 + len(cats)*20
    _semi(img, (img.shape[1]-lw-10, h-lh-10), (img.shape[1]-10, h-10),
          (15,15,25), alpha=0.72, radius=8)
    cv2.putText(img, "Reflectivity", (img.shape[1]-lw-2, h-lh+12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160,160,160), 1, cv2.LINE_AA)
    for i, (txt, col) in enumerate(cats):
        cy = h - lh + 26 + i*20
        cv2.circle(img, (img.shape[1]-lw+8, cy-4), 5, col, -1)
        cv2.putText(img, txt, (img.shape[1]-lw+18, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200,200,200), 1, cv2.LINE_AA)


# ── Frame → tkinter image ─────────────────────────────────────────────────────

def frame_to_tk(frame, tk_img_ref: list):
    """Convert BGR numpy frame to tkinter PhotoImage (holds reference)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if _PIL:
        pil = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(pil)
    else:
        h, w = rgb.shape[:2]
        header = f"P6\n{w} {h}\n255\n".encode()
        data   = base64.b64encode(header + rgb.tobytes()).decode()
        photo  = tk.PhotoImage(data=data)
    tk_img_ref[0] = photo          # Prevent garbage collection
    return photo


# ── Tkinter App ───────────────────────────────────────────────────────────────

class DetectionApp:
    def __init__(self, root: tk.Tk, source, speed: float, save_dir: str):
        self.root     = root
        self.speed    = speed
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)

        # State
        self.paused      = False
        self.frame_no    = 0
        self.fps_timer   = time.monotonic()
        self.fps_count   = 0
        self.actual_fps  = 0.0
        self.saved_count = 0
        self._tk_img     = [None]   # Holds PhotoImage ref

        # AI modules
        self.detector  = RoadDetector()
        self.analyzer  = ReflectivityAnalyzer()
        self.estimator = DistanceEstimator()
        self.lighting  = LightingDetector()

        # Open video
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            print(f"[ERROR] Cannot open: {source}")
            root.destroy(); return

        self.native_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.is_file    = isinstance(source, str) and Path(source).exists()
        self.delay_ms   = max(1, int(1000 / self.native_fps / speed))

        print(f"[INFO] Source: {source}")
        print(f"[INFO] FPS: {self.native_fps:.1f}   Speed: {speed}x")
        print(f"[INFO] PIL display: {'Yes' if _PIL else 'No (PPM fallback)'}")
        print("[INFO] Q=Quit  SPACE=Pause  S=Save  R=Reset")

        # ── Build UI ──────────────────────────────────────────────────────
        root.title("SafePath AI — Live Detection")
        root.configure(bg="#0a0c10")
        root.resizable(True, True)

        # Top title bar
        title_bar = tk.Frame(root, bg="#111318", height=38)
        title_bar.pack(fill="x")
        tk.Label(title_bar, text="🛣️  SafePath AI  |  Live Detection",
                 bg="#111318", fg="#3b82f6",
                 font=("Segoe UI", 13, "bold")).pack(side="left", padx=12, pady=6)
        self._status_lbl = tk.Label(title_bar, text="⬤  LIVE",
                                    bg="#111318", fg="#22c55e",
                                    font=("Segoe UI", 10))
        self._status_lbl.pack(side="right", padx=16)

        # Main content row
        content = tk.Frame(root, bg="#0a0c10")
        content.pack(fill="both", expand=True)

        # Video canvas
        video_w = DISPLAY_W - PANEL_W
        self.canvas = tk.Canvas(content, width=video_w, height=DISPLAY_H,
                                bg="#000000", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)

        # Side panel
        panel = tk.Frame(content, bg="#111318", width=PANEL_W)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        self._build_panel(panel)

        # Status bar
        status_bar = tk.Frame(root, bg="#0d1117", height=24)
        status_bar.pack(fill="x")
        self._status_bar_lbl = tk.Label(
            status_bar, text="Initialising…", bg="#0d1117", fg="#475569",
            font=("Segoe UI", 8), anchor="w")
        self._status_bar_lbl.pack(side="left", padx=8)

        # Key bindings
        root.bind("<KeyPress-q>",     lambda _: self._quit())
        root.bind("<KeyPress-Q>",     lambda _: self._quit())
        root.bind("<Escape>",         lambda _: self._quit())
        root.bind("<space>",          lambda _: self._toggle_pause())
        root.bind("<KeyPress-s>",     lambda _: self._save_frame())
        root.bind("<KeyPress-S>",     lambda _: self._save_frame())
        root.bind("<KeyPress-r>",     lambda _: self._reset())
        root.bind("<KeyPress-R>",     lambda _: self._reset())
        root.protocol("WM_DELETE_WINDOW", self._quit)
        root.focus_force()

        # Start loop
        self._annotated = None
        self.root.after(100, self._loop)

    # ── Panel builder ─────────────────────────────────────────────────────

    def _build_panel(self, panel):
        def section(title):
            f = tk.Frame(panel, bg="#161b24", bd=0)
            f.pack(fill="x", padx=8, pady=(8, 0))
            tk.Label(f, text=title, bg="#161b24", fg="#64748b",
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=8, pady=(6,2))
            return f

        def row(parent, label):
            r = tk.Frame(parent, bg="#161b24")
            r.pack(fill="x", padx=8, pady=1)
            tk.Label(r, text=label, bg="#161b24", fg="#94a3b8",
                     font=("Segoe UI", 8), width=12, anchor="w").pack(side="left")
            var = tk.StringVar(value="—")
            lbl = tk.Label(r, textvariable=var, bg="#161b24", fg="#f1f5f9",
                           font=("Segoe UI", 9, "bold"), anchor="e")
            lbl.pack(side="right")
            return var, lbl

        # Stats section
        sf = section("DETECTION")
        self._v_object,   self._l_object   = row(sf, "Object")
        self._v_conf,     self._l_conf     = row(sf, "Confidence")
        self._v_distance, self._l_distance = row(sf, "Distance")

        # Reflectivity
        rf = section("REFLECTIVITY")
        self._v_ref_val,  self._l_ref_val  = row(rf, "Value")
        self._v_ref_cat,  self._l_ref_cat  = row(rf, "Category")
        self._v_ref_irc,  self._l_ref_irc  = row(rf, "IRC Status")

        # Lighting
        lf = section("LIGHTING")
        self._v_light,    self._l_light    = row(lf, "Condition")
        self._v_lum,      self._l_lum      = row(lf, "Luminance")

        # Performance
        pf = section("PERFORMANCE")
        self._v_fps,      _                = row(pf, "FPS")
        self._v_frame,    _                = row(pf, "Frame #")
        self._v_saved,    _                = row(pf, "Saved")

        # Controls hint
        ctrl = tk.Frame(panel, bg="#0a0c10")
        ctrl.pack(fill="x", padx=8, pady=12)
        hints = [("Q / ESC","Quit"),("SPACE","Pause"),("S","Save"),("R","Reset")]
        for key, action in hints:
            r = tk.Frame(ctrl, bg="#0a0c10")
            r.pack(fill="x", pady=1)
            tk.Label(r, text=key, bg="#1c2333", fg="#3b82f6",
                     font=("Consolas", 8, "bold"), width=9,
                     relief="flat", padx=4).pack(side="left")
            tk.Label(r, text=action, bg="#0a0c10", fg="#64748b",
                     font=("Segoe UI", 8)).pack(side="left", padx=6)

    # ── Main update loop ──────────────────────────────────────────────────

    def _loop(self):
        if self.paused:
            self.root.after(80, self._loop)
            return

        ret, frame = self.cap.read()
        if not ret:
            if self.is_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.estimator = DistanceEstimator()
                self.root.after(self.delay_ms, self._loop)
                return
            else:
                self.root.after(100, self._loop)
                return

        self.frame_no += 1

        # Resize frame to fit canvas
        canvas_w = self.canvas.winfo_width() or (DISPLAY_W - PANEL_W)
        canvas_h = self.canvas.winfo_height() or DISPLAY_H
        fh, fw   = frame.shape[:2]
        scale    = min(canvas_w / fw, canvas_h / fh)
        disp_w   = int(fw * scale)
        disp_h   = int(fh * scale)
        display  = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

        # Scale bboxes for display
        scale_x = disp_w / fw
        scale_y = disp_h / fh

        # Run detection on original-size frame
        light_result = self.lighting.analyse(frame)
        detections   = self.detector.detect(frame)

        best_ref = None; best_det = None; best_dist = None

        for det in detections:
            if det.label == "poor_lighting":
                ov = display.copy()
                cv2.rectangle(ov, (0,0), (disp_w, disp_h), (80,0,0), -1)
                cv2.addWeighted(ov, 0.2, display, 0.8, 0, display)
                continue

            # Scale bbox to display frame
            ox, oy, ow, oh = det.bbox
            sx = int(ox*scale_x); sy = int(oy*scale_y)
            sw = int(ow*scale_x); sh = int(oh*scale_y)
            from ai_detection.detector import Detection
            disp_det = Detection(label=det.label, confidence=det.confidence,
                                 bbox=(sx, sy, sw, sh))

            dist_est   = self.estimator.estimate(det)       # Use original bbox for distance
            ref_result = self.analyzer.analyse(frame, det, dist_est.distance_m)
            draw_detection(display, disp_det, ref_result, dist_est)

            if best_det is None or det.confidence > best_det.confidence:
                best_det = det; best_ref = ref_result; best_dist = dist_est

        road_dets = [d for d in detections if d.label != "poor_lighting"]
        draw_overlay(display, self.actual_fps, self.frame_no,
                     light_result, len(road_dets), self.paused)
        self._annotated = display

        # Show on canvas
        photo = frame_to_tk(display, self._tk_img)
        self.canvas.config(width=disp_w, height=disp_h)
        self.canvas.create_image(0, 0, anchor="nw", image=photo)
        self.canvas.image = photo   # Prevent GC

        # Update side panel
        self._update_panel(best_det, best_ref, best_dist, light_result)
        self._status_bar_lbl.config(
            text=f"Frame {self.frame_no} | FPS {self.actual_fps:.1f} | "
                 f"Detections: {len(road_dets)} | Saved: {self.saved_count}")

        # FPS
        self.fps_count += 1
        if self.fps_count >= 20:
            self.actual_fps = self.fps_count / (time.monotonic() - self.fps_timer)
            self.fps_count = 0; self.fps_timer = time.monotonic()

        self.root.after(self.delay_ms, self._loop)

    # ── Panel update ──────────────────────────────────────────────────────

    def _update_panel(self, det, ref, dist, light):
        if det:
            self._v_object.set(det.label.replace("_", " ").title())
            self._v_conf.set(f"{int(det.confidence*100)}%")
            self._v_distance.set(f"{dist.distance_m:.1f} m" if dist else "—")
        else:
            self._v_object.set("No detection"); self._v_conf.set("—"); self._v_distance.set("—")

        if ref:
            self._v_ref_val.set(f"{ref.value*100:.1f}%")
            self._v_ref_cat.set(ref.category.value)
            cat_colors = {
                "Good": "#22c55e", "Moderate": "#eab308",
                "Poor": "#f97316", "Critical": "#ef4444"
            }
            self._l_ref_cat.config(fg=cat_colors.get(ref.category.value, "#f1f5f9"))
            self._v_ref_irc.set("✅ Compliant" if ref.irc_compliant else "❌ Non-compliant")
            self._l_ref_irc.config(fg="#22c55e" if ref.irc_compliant else "#ef4444")
        else:
            self._v_ref_val.set("—"); self._v_ref_cat.set("—"); self._v_ref_irc.set("—")

        if light:
            self._v_light.set(light.condition.value)
            self._v_lum.set(f"{light.frame_luminance:.0f}")
            lc_colors = {"Daylight":"#22c55e","Dusk":"#eab308","Shadow":"#f97316","Night":"#ef4444"}
            self._l_light.config(fg=lc_colors.get(light.condition.value, "#f1f5f9"))

        self._v_fps.set(f"{self.actual_fps:.1f}")
        self._v_frame.set(str(self.frame_no))
        self._v_saved.set(str(self.saved_count))

    # ── Controls ──────────────────────────────────────────────────────────

    def _toggle_pause(self):
        self.paused = not self.paused
        self._status_lbl.config(
            text="⬤  PAUSED" if self.paused else "⬤  LIVE",
            fg="#f97316" if self.paused else "#22c55e")
        print(f"[INFO] {'Paused' if self.paused else 'Resumed'}")

    def _save_frame(self):
        if self._annotated is None: return
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.save_dir / f"detection_{ts}_{self.frame_no}.png"
        cv2.imwrite(str(path), self._annotated)
        self.saved_count += 1
        print(f"[SAVE] → {path}")

    def _reset(self):
        self.estimator = DistanceEstimator()
        print("[INFO] Detection history reset.")

    def _quit(self):
        print(f"[INFO] Done. Frames: {self.frame_no}  Saved: {self.saved_count}")
        self.cap.release()
        self.root.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SafePath AI — Live Detection Test")
    p.add_argument("--source",   default=0,
                   help="Video file path or camera index (default: 0)")
    p.add_argument("--speed",    type=float, default=1.0,
                   help="Playback speed multiplier (default: 1.0)")
    p.add_argument("--save-dir", default="test_output",
                   help="Folder for saved screenshots")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    source = args.source
    try: source = int(source)
    except (ValueError, TypeError): pass

    root = tk.Tk()
    app  = DetectionApp(root, source, speed=args.speed, save_dir=args.save_dir)
    root.mainloop()
