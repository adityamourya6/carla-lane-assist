"""
carla_dms_main.py  —  Lane Assist + DMS Integration  (3-Window Edition)
=======================================================================
Run carla_spawn.py first (spawns on Town04 highway).

THREE INDEPENDENT WINDOWS  (each 800×600, repositioned on startup):

  [WIN_LANE]   Hood cam + lane detection + HUD + DMS alert banner
  [WIN_BEV]    Bird-eye cam + road-plane gaze heatmap (JET, [J] toggle)
  [WIN_DMS]    Driver webcam — chip bar + face mesh + metric dashboard

Keyboard  (any of the three windows must be focused):
  Q       Quit
  H       HUD on/off on Lane window              (matches base)
  J       Gaze heatmap on/off on BEV window      (new, no conflict)
  F       Fullscreen toggle on all windows
  C       Cycle driving camera on BEV window
  D       Cycle debug overlay on Lane window
  1-4     Jump to debug mode
  G       Steering trajectory arc on Lane window
  V       Swap lane-detector backend (CV / CLRNet / Noisy)
  R       Reload ROI from roi_config_hood.py
  T       Open/close live ROI tuner
  A       Adaptive PID autotune toggle
  Z       Ziegler-Nichols autotune
  U       Manual PID tune mode
  I       Inferred lane-lines on/off
  Y       Independent full-screen debug window
  S       Save snapshot + PID gains
  P       Print pipeline stats

Keyboard driving (when no steering wheel):
  Arrow keys  steer / throttle / brake
  Space       handbrake
  L           LKAS on/off
  M           manual/auto gear
  X           reverse/drive
  , / .       gear down/up
  N           n-back match
  B           respawn
"""
import os
import sys, os, time, math, threading
import numpy as np
import cv2

try:
    import carla
except ImportError:
    carla = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── CARLA base-class imports ──────────────────────────────────────────────────
from carla_main import (
    CarlaLaneAssist,
    CAM_W, CAM_H, CAM_FOV,
    DRIVE_VIEWS, DETECT_CAM_IDX,
    _TRAJ_CAM_HEIGHT, _TRAJ_CAM_PITCH,
    _HUD_BG, _HUD_EDGE, _HUD_TX1, _HUD_TX2,
    _HUD_G, _HUD_R, _HUD_O, _HUD_Y, _HUD_CAM,
    draw_hud, draw_trajectory, _det_modes,
    BTN_HUD, BTN_LKAS, BTN_VIEW, BTN_HANDBRAKE,
    BTN_HORN, BTN_RESPAWN, BTN_FEEDBACK,
    LaneDetector,
)
from modules.geometry import (compute_lateral_error, compute_heading_error,
                               get_lane_width, compute_curvature,
                               compute_signed_curvature)
from modules.dms_bridge import DMSBridge, DMS_W, DMS_H, _glass, _px

# ════════════════════════════════════════════════════════════════════════════
# WINDOW NAMES
# ════════════════════════════════════════════════════════════════════════════
WIN_LANE = "Lane Assist — Hood Detection"
WIN_BEV  = "BEV Gaze Heatmap"
WIN_DMS  = "Driver Monitor"
WIN_DBG  = "Debug View"

PANEL_W  = CAM_W    # 800
PANEL_H  = CAM_H    # 600

# BEV grid
BEV_PPM  = 40       # pixels per metre
BEV_CX   = PANEL_W // 2    # 400 — vehicle lateral centre
BEV_CY   = PANEL_H - 40    # 560 — vehicle front (near bottom)

_CAM_H_M   = float(_TRAJ_CAM_HEIGHT)          # 1.5 m
_CAM_PITCH = abs(float(_TRAJ_CAM_PITCH))       # 5 °
_FOV_HALF  = CAM_FOV / 2.0                     # 45 °

# ── Alert colours (BGR) ───────────────────────────────────────────────────────
_COL_DROWSY = (60,  70,  235)
_COL_YAWN   = (40,  165, 255)
_COL_DIST   = (80,  210, 240)
_COL_OK     = (100, 220, 120)

# ── Experiment Protocol & Synchronization ─────────────────────────────────────
CLAPPERBOARD_FLASH_FRAMES = 5  # Flash white for this many frames to sync logs
CLAPPERBOARD_DONE = False
BASELINE_CALIBRATION_FRAMES = 30 * 120 # Assuming 30fps for 2 mins = 3600 frames
BASELINE_CALIBRATION_DONE = False
CURRENT_BASELINE_FRAME = 0

# ════════════════════════════════════════════════════════════════════════════
# ROAD-PLANE GAZE HEATMAP
# ════════════════════════════════════════════════════════════════════════════
class RoadGazeHeatmap:
    """
    Accumulates driver gaze hits on the BEV road plane with exponential decay.
    BEV origin: vehicle centre at (BEV_CX, BEV_CY).
    """

    def __init__(self, decay_secs: float = 30.0, fps: float = 30.0):
        self._decay = math.exp(-1.0 / (decay_secs * fps))
        self._acc   = np.zeros((PANEL_H, PANEL_W), dtype=np.float32)
        self.on     = True

    def toggle(self):
        self.on = not self.on
        return self.on

    def update(self, gaze_h: float, gaze_v: float):
        self._acc *= self._decay
        if not self.on:
            return
        bx, by = _gaze_to_bev(gaze_h, gaze_v)
        if bx is None:
            return
        ix, iy = int(round(bx)), int(round(by))
        if not (0 <= ix < PANEL_W and 0 <= iy < PANEL_H):
            return
        r = 14
        x1, x2 = max(0, ix - r), min(PANEL_W, ix + r + 1)
        y1, y2 = max(0, iy - r), min(PANEL_H, iy + r + 1)
        yg, xg  = np.mgrid[y1:y2, x1:x2]
        gauss   = np.exp(-((xg - ix)**2 + (yg - iy)**2) / (2.0 * (r/2.5)**2))
        self._acc[y1:y2, x1:x2] += gauss.astype(np.float32)

    def render_overlay(self, bev_bgr: np.ndarray) -> np.ndarray:
        if not self.on:
            return bev_bgr
        mx = self._acc.max()
        if mx < 1e-6:
            return bev_bgr
        norm  = (self._acc / mx * 255.0).astype(np.uint8)
        heat  = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        blend = cv2.addWeighted(bev_bgr, 0.45, heat, 0.55, 0)
        active = norm > 18
        result = bev_bgr.copy()
        result[active] = blend[active]
        return result


def _gaze_to_bev(gh: float, gv: float):
    """Project iris gaze offsets [-1,1] to BEV pixel (bev_x, bev_y) or (None,None)."""
    angle_down_deg = _CAM_PITCH - gv * _FOV_HALF
    if angle_down_deg <= 0.5:
        return None, None
    d_fwd = min(_CAM_H_M / math.tan(math.radians(angle_down_deg)), 20.0)
    lat_m = d_fwd * math.tan(math.radians(gh * _FOV_HALF))
    return BEV_CX - lat_m * BEV_PPM, BEV_CY - d_fwd * BEV_PPM


# ════════════════════════════════════════════════════════════════════════════
# DMS WINDOW RENDERER  (WIN_DMS — matches main_inference.py chip-based style)
# ════════════════════════════════════════════════════════════════════════════

_DMS_CHIP_H  = 34    # chip bar height
_DMS_FACE_H  = 340   # webcam image height
_DMS_DASH_Y  = _DMS_CHIP_H + _DMS_FACE_H   # dashboard start y


def draw_dms_window(cam_frame, metrics: dict,
                    w: int = PANEL_W, h: int = PANEL_H) -> np.ndarray:
    """
    Compose the driver monitor window:
      Row 0 — chip bar  (face status / EAR / MAR / fatigue level / alert)
      Row 1 — webcam face mesh image
      Row 2 — metric dashboard  (yaw/pitch/roll | gaze | fatigue bar | alert chip)
    """
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[:] = (8, 12, 18)

    # ── Chip bar ──────────────────────────────────────────────────────────────
    _glass(canvas, 0, 0, w, _DMS_CHIP_H)
    face_ok = metrics.get("face_ok", False)
    alert   = metrics.get("alert",   "")
    ear     = metrics.get("ear",     0.0)
    mar     = metrics.get("mar",     0.0)
    fat     = metrics.get("fatigue", 0.0)

    # Chip helper
    def chip(x, label, val_txt, accent):
        cw = len(label) * 7 + len(val_txt) * 8 + 18
        cv2.rectangle(canvas, (x, 4), (x + cw, _DMS_CHIP_H - 4), (22, 26, 38), -1)
        cv2.rectangle(canvas, (x, 4), (x + cw - 1, _DMS_CHIP_H - 5), _HUD_EDGE, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x + 2, 7), (x + 5, _DMS_CHIP_H - 8), accent, -1)
        cv2.putText(canvas, label, (x + 9,  _DMS_CHIP_H - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.33, _HUD_TX2, 1, cv2.LINE_AA)
        cv2.putText(canvas, val_txt, (x + 9 + len(label) * 7, _DMS_CHIP_H - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.36, accent, 1, cv2.LINE_AA)
        return x + cw + 6

    f_col   = _HUD_G if fat < 40 else (_HUD_O if fat < 70 else _HUD_R)
    st_col  = _HUD_G if face_ok else _HUD_R
    al_col  = {"DROWSY": _HUD_R, "YAWN": _HUD_O, "DISTRACTED": _HUD_Y}.get(alert, _HUD_G)
    perclos   = metrics.get("perclos",   0.0)
    blink_bpm = metrics.get("blink_bpm", 0)
    gaze_zone = metrics.get("gaze_zone", "—")
    gz_col    = _HUD_G if gaze_zone == "FORWARD" else _HUD_Y

    cx = 8
    cx = chip(cx, "FACE",  "OK"    if face_ok else "LOST", st_col)
    cx = chip(cx, "EAR ",  f"{ear:.2f}",                   _HUD_CAM)
    cx = chip(cx, "MAR ",  f"{mar:.2f}",                   _HUD_CAM)
    cx = chip(cx, "FAT ",  f"{fat:.0f}",                   f_col)
    cx = chip(cx, "PCL ",  f"{perclos:.0f}%",              f_col)
    cx = chip(cx, "BPM ",  f"{blink_bpm}",                 _HUD_CAM)
    if alert:
        chip(cx, "ALT ", alert, al_col)

    # ── Webcam face image ─────────────────────────────────────────────────────
    face_y1 = _DMS_CHIP_H
    face_y2 = face_y1 + _DMS_FACE_H
    if cam_frame is not None:
        try:
            rsz = cv2.resize(cam_frame, (w, _DMS_FACE_H))
            canvas[face_y1:face_y2, :] = rsz
        except Exception:
            pass
    else:
        cv2.putText(canvas, "Webcam not ready",
                    (w//2 - 100, face_y1 + _DMS_FACE_H//2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (72, 74, 98), 1)

    # ── Metric dashboard ──────────────────────────────────────────────────────
    dash_y = _DMS_DASH_Y
    _glass(canvas, 0, dash_y, w, h)

    yaw       = metrics.get("yaw",       0.0)
    pitch     = metrics.get("pitch",     0.0)
    roll      = metrics.get("roll",      0.0)
    gh        = metrics.get("gaze_h",    0.0)
    gv        = metrics.get("gaze_v",    0.0)
    gaze_zone = metrics.get("gaze_zone", "—")
    perclos   = metrics.get("perclos",   0.0)
    blink_bpm = metrics.get("blink_bpm", 0)
    emo       = metrics.get("emotion",   "")
    gz_col    = _HUD_G if gaze_zone == "FORWARD" else _HUD_Y
    M         = 14

    r1 = dash_y + 22
    r2 = dash_y + 44
    r3 = dash_y + 66
    r4 = dash_y + 90
    r5 = dash_y + 118

    def dp(txt, x, y, sc=0.42, col=_HUD_TX1, th=1):
        cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, col, th, cv2.LINE_AA)

    # Row 1: head pose
    dp(f"YAW  {yaw:+.0f}",    M,       r1, col=_HUD_TX1)
    dp(f"PITCH {pitch:+.0f}", w//3,    r1, col=_HUD_TX1)
    dp(f"ROLL  {roll:+.0f}",  w*2//3,  r1, col=_HUD_TX1)

    # Row 2: gaze offset + zone
    dp("GAZE", M, r2, col=_HUD_TX2)
    dp(f"H {gh:+.2f}", M + 50,  r2, col=_HUD_CAM)
    dp(f"V {gv:+.2f}", M + 140, r2, col=_HUD_CAM)
    dp(gaze_zone, w - len(gaze_zone) * 9 - 8, r2, 0.42, gz_col)

    # Road gaze projection
    bx, by = _gaze_to_bev(gh, gv)
    if bx is not None:
        fwd = (BEV_CY - by) / BEV_PPM
        lat = (bx - BEV_CX) / BEV_PPM
        dp(f"ROAD  {fwd:.1f}m fwd  {lat:+.1f}m lat", w//2 - 10, r2, 0.36, _HUD_TX2)

    # Row 3: PERCLOS + blink rate (+ emotion if present)
    dp(f"PERCLOS {perclos:.0f}%", M, r3, col=_HUD_TX2 if perclos < 20 else
                                              (_HUD_O if perclos < 50 else _HUD_R))
    dp(f"BLINKS {blink_bpm}/min", w // 2, r3, col=_HUD_CAM)
    if emo:
        dp(f"EMO  {emo}", M, r3 + 20, col=_HUD_Y)

    # Fatigue bar
    fat_row = r3 + (40 if emo else 20)
    dp("FATIGUE", M, fat_row, col=_HUD_TX2)
    bar_x = M + 78
    bar_w = w - bar_x - 55
    bar_y = fat_row - 12
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 14), (24, 26, 38), -1)
    fill = int(bar_w * np.clip(fat / 100.0, 0, 1))
    if fill > 0:
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill, bar_y + 14), f_col, -1)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w - 1, bar_y + 13), _HUD_EDGE, 1)
    dp(f"{fat:.0f}", w - 45, bar_y + 12, 0.45, f_col)

    # Alert chip (bottom)
    if alert:
        ax = w // 2 - 70
        _glass(canvas, ax, r5 - 20, ax + 140, r5 + 8)
        dp(alert, ax + 14, r5, 0.58, al_col, 2)
    else:
        dp("ALL CLEAR", M, r5, 0.42, _HUD_G)

    # Hint bar
    _glass(canvas, 0, h - 22, w, h)
    cv2.putText(canvas, "[J] Heatmap  [H] HUD  [F] Fullscr  [C] Cam  [Q] Quit",
                (8, h - 7), cv2.FONT_HERSHEY_DUPLEX, 0.30, _HUD_TX2, 1, cv2.LINE_AA)

    return canvas


# ── BEV window helpers ────────────────────────────────────────────────────────
def _draw_bev_dashboard(panel: np.ndarray, speed_kmh: float, gear: int, reverse: bool, drive_mode: int):
    h, w = panel.shape[:2]
    # High-end circular dashboard at bottom right
    R = 85
    cx = w - R - 25
    cy = h - R - 25

    # Glass background with a slight dark tint
    overlay = panel.copy()
    cv2.circle(overlay, (cx, cy), R, (10, 12, 16), -1)
    # Inner and outer rings
    cv2.circle(overlay, (cx, cy), R, (60, 65, 75), 1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), R - 6, (30, 35, 45), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.90, panel, 0.10, 0, panel)

    # SPEED (Center, prominent)
    speed_text = f"{int(speed_kmh)}"
    (tw, th), _ = cv2.getTextSize(speed_text, cv2.FONT_HERSHEY_DUPLEX, 2.2, 2)
    cv2.putText(panel, speed_text, (cx - tw//2, cy + 15), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 2, cv2.LINE_AA)
    
    # km/h (Just below speed)
    (kw, kh), _ = cv2.getTextSize("km/h", cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
    cv2.putText(panel, "km/h", (cx - kw//2, cy + 35), cv2.FONT_HERSHEY_DUPLEX, 0.5, (150, 160, 180), 1, cv2.LINE_AA)

    # GEAR (Left side)
    gear_text = "R" if reverse else (f"D{gear}" if gear > 0 else "N")
    g_col = (0, 180, 255) if reverse else ((80, 255, 80) if gear > 0 else (180, 180, 180))
    cv2.putText(panel, gear_text, (cx - 70, cy + 5), cv2.FONT_HERSHEY_DUPLEX, 0.9, g_col, 2, cv2.LINE_AA)

    # DRIVE MODE (Top arc area)
    modes = ["MANUAL", "ASSIST", "AUTO"]
    mode_cols = [(180, 180, 180), (0, 200, 255), (50, 255, 50)]
    m_idx = min(2, max(0, drive_mode))
    m_text = modes[m_idx]
    m_col = mode_cols[m_idx]
    
    # A small accent arc for drive mode
    cv2.ellipse(panel, (cx, cy), (R-6, R-6), 0, 210, 330, m_col, 2, cv2.LINE_AA)
    
    (mw, mh), _ = cv2.getTextSize(m_text, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
    cv2.putText(panel, m_text, (cx - mw//2, cy - 50), cv2.FONT_HERSHEY_DUPLEX, 0.55, m_col, 1, cv2.LINE_AA)

    # Simple speed arc matching the speed
    max_speed = 150.0
    speed_ratio = np.clip(speed_kmh / max_speed, 0.0, 1.0)
    # From angle 140 to 400 (bottom left to bottom right)
    start_angle = 140
    sweep_angle = int(260 * speed_ratio)
    
    # Base track
    cv2.ellipse(panel, (cx, cy), (R-14, R-14), 0, start_angle, start_angle + 260, (40, 45, 55), 4, cv2.LINE_AA)
    # Speed fill
    s_col = (255, 255, 255) if speed_kmh < 100 else (0, 165, 255)
    if speed_ratio > 0:
        cv2.ellipse(panel, (cx, cy), (R-14, R-14), 0, start_angle, start_angle + sweep_angle, s_col, 4, cv2.LINE_AA)

def draw_bev_window(bev_frame, metrics: dict,
                    heatmap: RoadGazeHeatmap,
                    speed_kmh: float = 0.0,
                    gear: int = 1,
                    reverse: bool = False,
                    drive_mode: int = 0,
                    show_dashboard: bool = True) -> np.ndarray:
    if bev_frame is not None:
        panel = bev_frame.copy()
    else:
        panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
        panel[:] = (10, 12, 18)
        cv2.putText(panel, "BEV camera not ready",
                    (PANEL_W//2 - 120, PANEL_H//2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (72, 74, 98), 1)

    panel = heatmap.render_overlay(panel)

    # Gaze cursor
    gh, gv = metrics.get("gaze_h", 0.0), metrics.get("gaze_v", 0.0)
    bx, by = _gaze_to_bev(gh, gv)
    if heatmap.on and bx is not None:
        ix, iy = int(round(bx)), int(round(by))
        if 4 <= ix < PANEL_W - 4 and 4 <= iy < PANEL_H - 4:
            cv2.drawMarker(panel, (ix, iy), (0, 255, 255),
                           cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
            cv2.circle(panel, (ix, iy), 9, (0, 200, 200), 1, cv2.LINE_AA)

    # Vehicle marker
    cv2.drawMarker(panel, (BEV_CX, BEV_CY), _HUD_G,
                   cv2.MARKER_TRIANGLE_UP, 20, 2, cv2.LINE_AA)

    # Info strip
    _glass(panel, 0, 0, PANEL_W, 30)
    if bx is not None:
        fwd = (BEV_CY - by) / BEV_PPM
        lat = (bx - BEV_CX) / BEV_PPM
        info = f"Gaze  {fwd:.1f} m fwd  {lat:+.1f} m lat"
    else:
        info = "Gaze  — (no road hit)"
    hm_hint = "  HM:ON" if heatmap.on else "  HM:OFF [J]"
    cv2.putText(panel, info + hm_hint, (10, 20),
                cv2.FONT_HERSHEY_DUPLEX, 0.38, _HUD_TX1, 1, cv2.LINE_AA)

    if show_dashboard:
        _draw_bev_dashboard(panel, speed_kmh, gear, reverse, drive_mode)

    return panel


# ── Lane window DMS banner ───────────────────────────────────────────────────
def draw_dms_banner(lane_panel: np.ndarray, metrics: dict):
    alert = metrics.get("alert", "")
    fat   = metrics.get("fatigue", 0.0)
    if not alert and fat < 40:
        return
    h, w = lane_panel.shape[:2]
    bh, by1 = 30, h - 34
    a_col = (_HUD_R if alert == "DROWSY" else
             _HUD_O if alert == "YAWN"   else
             _HUD_Y if alert == "DISTRACTED" else _HUD_G)
    _glass(lane_panel, 4, by1, w - 4, by1 + bh)
    lbl = f"DMS: {alert}" if alert else f"DMS: FAT {fat:.0f}"
    cv2.putText(lane_panel, lbl, (14, by1 + 20),
                cv2.FONT_HERSHEY_DUPLEX, 0.52, a_col, 1, cv2.LINE_AA)
    f_col = _HUD_G if fat < 40 else (_HUD_O if fat < 70 else _HUD_R)
    cv2.putText(lane_panel, f"FAT {fat:.0f}", (w - 100, by1 + 20),
                cv2.FONT_HERSHEY_DUPLEX, 0.48, f_col, 1, cv2.LINE_AA)


# ════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ════════════════════════════════════════════════════════════════════════════
class CarlaLaneDMS(CarlaLaneAssist):
    def __init__(self, dms_cam_idx: int = 0, video_path: str = None, dms_video_path: str = None, csv_path: str = None):
        super().__init__()
        self._offline_mode = bool(video_path and dms_video_path and csv_path)
        self._video_path = video_path
        self._dms_video_path = dms_video_path
        self._csv_path = csv_path
        
        self._dms       = DMSBridge(cam_idx=dms_cam_idx, video_path=dms_video_path)
        self._heatmap   = RoadGazeHeatmap()
        self._bev_frame = None
        self._fullscr   = False
        self._bev_dash_on = True
        self.camera_bev = None
        self._lane_detection_on = True
        self._is_recording = False
        self._video_writers = {}
        self._record_csv = None
        self._last_video_write_time = 0
        
        print("\n" + "="*50)
        print("  CARLA DMS + LANE ASSIST SYSTEM INITIALIZED")
        print("="*50)
        print("  [H] Toggle HUD on Lane window")
        print("  [J] Toggle Gaze Heatmap on BEV window")
        print("  [I] Toggle Professional Dashboard on BEV window")
        print("  [F] Toggle Fullscreen across all windows")
        print("  [C] Cycle driving camera (Hood/Chase/Dash)")
        print("  [V] Toggle Lane Detector")
        print("  [D] Cycle Detector Overlays")
        print("  [G] Toggle Steering trajectory arc")
        print("  [1-4] Select specific Detector Mode")
        print("  [T] Open/Close Live Tuner")
        print("  [O] Start/Stop Telemetry Recording")
        print("  [R] Restart Experiment Sequence")
        print("  [Q] Quit Application")
        print("="*50 + "\n")

    def attach_camera(self):
        super().attach_camera()
        try:
            import carla
            bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
            for k, v in [("image_size_x", str(CAM_W)), ("image_size_y", str(CAM_H)), ("fov", "90")]:
                bp.set_attribute(k, v)
            self.camera_bev = self.world.spawn_actor(bp, self._cam_tfs[3], attach_to=self.vehicle)
            self.camera_bev.listen(self._on_bev_frame)
            print("[DMS] BEV camera attached.")
        except Exception as e:
            print(f"[DMS] BEV camera failed: {e}")

    def _on_bev_frame(self, image):
        arr = np.frombuffer(image.raw_data, np.uint8).reshape((image.height, image.width, 4))
        with self._frame_lock: self._bev_frame = arr[:, :, :3].copy()

    def _toggle_detector(self):
        self._detector_mode = (self._detector_mode + 1) % 5
        if self._detector_mode == 4:
            self._lane_detection_on = False; self._notif = "LANE DETECT: OFF"; self._notif_timer = time.time() + 1.8; return
        self._lane_detection_on = True
        if self._detector_mode == 3:
            self._notif = "DETECTOR: CARLA GT"; self._notif_timer = time.time() + 1.8; self.detector = None; self.controller.reset(); return
        try:
            self.detector = self._build_detector(self._detector_mode); self.controller.reset(); self._debug_idx = 0
            labels = ["CV", "CLRNET", "NOISY CLR"]
            self._notif = f"DETECTOR: {labels[self._detector_mode % 3]}"; self._notif_timer = time.time() + 1.8
        except Exception as e:
            self._lane_detection_on = False; self._detector_mode = 4; self._notif = "LANE DETECT: OFF"

    def _cycle_drive_cam(self):
        self._drive_view = (self._drive_view + 1) % len(DRIVE_VIEWS)
        if self.camera_bev:
            try: self.camera_bev.set_transform(self._cam_tfs[DRIVE_VIEWS[self._drive_view][1]])
            except Exception: pass
        self._notif = f"VIEW: {DRIVE_VIEWS[self._drive_view][0]}"; self._notif_timer = time.time() + 1.5

    def run_offline(self):
        """Synchronous offline execution using pre-recorded files."""
        print(f"[DEBUG] Entering offline mode using:\n  Lane Video: {self._video_path}\n  DMS Video: {self._dms_video_path}\n  CSV: {self._csv_path}")
        import pygame
        import csv
        
        cap_lane = cv2.VideoCapture(self._video_path)
        cap_dms = cv2.VideoCapture(self._dms_video_path)
        
        if not cap_lane.isOpened():
            print(f"[ERROR] Could not open lane video: {self._video_path}")
            return
        if not cap_dms.isOpened():
            print(f"[ERROR] Could not open DMS video: {self._dms_video_path}")
            return
            
        csv_file = open(self._csv_path, mode='r')
        csv_reader = csv.DictReader(csv_file)
        
        _DMS_WIN_H = 450
        for wn, x, y in [(WIN_LANE, 0, 30), (WIN_BEV, 820, 30), (WIN_DMS, 0, 640)]:
            cv2.namedWindow(wn, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(wn, PANEL_W, PANEL_H if wn != WIN_DMS else _DMS_WIN_H)
            try: cv2.moveWindow(wn, x, y)
            except Exception: pass
            
        self._dms.start()
        os.makedirs("debug_snap", exist_ok=True)
        clock = pygame.time.Clock()
        
        print("[DEBUG] Started offline loop.")
        # Auto-start recording in offline mode
        ts = time.strftime("%Y%m%d_%H%M%S")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        os.makedirs("logs", exist_ok=True)
        self._video_writers = {
            "dms_anno": cv2.VideoWriter(f"logs/offline_{ts}_dms_anno.mp4", fourcc, 15.0, (PANEL_W, _DMS_WIN_H)),
            "dms_raw": cv2.VideoWriter(f"logs/offline_{ts}_dms_raw.mp4", fourcc, 15.0, (PANEL_W, _DMS_WIN_H))
        }
        self._record_csv = open(f"logs/offline_{ts}_dms_log.csv", "w", newline="")
        self._record_csv.write("timestamp,ear,mar,yaw,pitch,roll,gaze_h,gaze_v,perclos,blink_bpm,fatigue,attention,emotion,phone,object_label,hr_bpm,br_bpm\n")
        self._recording_start_time = time.time()
        
        while self.running:
            clock.tick(30) # Run up to 30 fps
            pygame.event.pump()
            
            # Read synchronously
            ret_lane, frame_lane = cap_lane.read()
            ret_dms, frame_dms = cap_dms.read()
            
            try:
                row = next(csv_reader)
            except StopIteration:
                print("[DEBUG] End of CSV reached.")
                break
                
            if not ret_lane or not ret_dms:
                print("[DEBUG] End of video stream reached.")
                break
                
            # Inject DMS frame
            self._dms.set_offline_frame(frame_dms)
            
            # Simulated telemetry from CSV
            speed_kmh = float(row.get('speed_kmh', 0.0))
            cte_m_csv = float(row.get('cte_m', 0.0))
            steer_csv = float(row.get('steer', 0.0))
            gear_raw = row.get('gear', '0')
            if gear_raw == 'R':
                gear_val = 0
                reverse_val = True
            else:
                try: gear_val = int(gear_raw)
                except: gear_val = 0
                reverse_val = False
                
            drive_mode_csv = int(row.get('lkas', 0)) # Using lkas col for mode
            
            # Wait a tiny bit for DMS bridge to process
            time.sleep(0.01)
            dms_metrics = self._dms.metrics
            if dms_metrics.get("face_ok"): self._heatmap.update(dms_metrics["gaze_h"], dms_metrics["gaze_v"])
            else: self._heatmap._acc *= self._heatmap._decay
            if hasattr(self._dms, 'set_vehicle_speed'): self._dms.set_vehicle_speed(speed_kmh)
            
            # Use original lane frame as-is (contains HUD/CTE already)
            lane_panel = cv2.resize(frame_lane, (PANEL_W, PANEL_H))
            bev_frame = np.zeros((PANEL_H, PANEL_W, 3), np.uint8) # BEV not available offline
            
            sug_deg = 0.0
            alert_msg = ""
            severity = "OK"
            orig_lane_sev = "OK"
            
            dms_alert_raw = dms_metrics.get("alert", "")
            # DMS HUD Banner still useful to see live inference on top
            draw_dms_banner(lane_panel, dms_metrics)
            bev_panel = draw_bev_window(bev_frame, dms_metrics, self._heatmap, speed_kmh, gear_val, reverse_val, drive_mode_csv)
            dms_cam = self._dms.get_annotated_frame()
            dms_panel = dms_cam if dms_cam is not None else np.zeros((PANEL_H, PANEL_W, 3), np.uint8)

            # Keyboard Input (N-back or quit)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')): self.running = False
            elif key in (ord('j'), ord('J')): self._heatmap.toggle()
            elif key in (ord('i'), ord('I')): self._bev_dash_on = not getattr(self, '_bev_dash_on', True)
            elif key in (ord('f'), ord('F')):
                self._fullscr = not self._fullscr
                for wn in (WIN_LANE, WIN_BEV, WIN_DMS): cv2.setWindowProperty(wn, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if self._fullscr else cv2.WINDOW_NORMAL)
            
            # Manually trigger N-back log (since wheel isn't connected)
            if key in (ord('n'), ord('N')):
                self._notif = "N-BACK MATCH!"
                try:
                    with open("logs/nback_match.tmp", "w") as f: f.write("1")
                except Exception: pass

            cv2.imshow(WIN_LANE, lane_panel)
            cv2.imshow(WIN_BEV, bev_panel)
            cv2.imshow(WIN_DMS, cv2.resize(dms_panel, (PANEL_W, _DMS_WIN_H)))
            
            # Write to offline outputs (Only DMS related)
            t_now = float(row.get('t', time.time()))
            self._video_writers["dms_anno"].write(cv2.resize(dms_panel, (PANEL_W, _DMS_WIN_H)))
            d_raw = self._dms.get_raw_frame()
            if d_raw is not None:
                self._video_writers["dms_raw"].write(cv2.resize(d_raw, (PANEL_W, _DMS_WIN_H)))
                
            self._record_csv.write(f"{t_now},{dms_metrics.get('ear',0)},{dms_metrics.get('mar',0)},{dms_metrics.get('yaw',0)},{dms_metrics.get('pitch',0)},{dms_metrics.get('roll',0)},{dms_metrics.get('gaze_h',0)},{dms_metrics.get('gaze_v',0)},{dms_metrics.get('perclos',0)},{dms_metrics.get('blink_bpm',0)},{dms_metrics.get('fatigue',0)},{dms_metrics.get('attention',0)},{dms_metrics.get('emotion','NEUTRAL')},{dms_metrics.get('phone',0)},{dms_metrics.get('object_label','NONE')},{dms_metrics.get('hr_bpm',0)},{dms_metrics.get('br_bpm',0)}\n")

        self._dms.stop()
        cap_lane.release()
        cap_dms.release()
        csv_file.close()
        for w in self._video_writers.values(): w.release()
        if self._record_csv: self._record_csv.close()
        cv2.destroyAllWindows()

    def run(self):
        print("[DEBUG] Entering CarlaLaneDMS.run()")
        import pygame
        _DMS_WIN_H = 450
        for wn, x, y in [(WIN_LANE, 0, 30), (WIN_BEV, 820, 30), (WIN_DMS, 0, 640)]:
            cv2.namedWindow(wn, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(wn, PANEL_W, PANEL_H if wn != WIN_DMS else _DMS_WIN_H)
            try: cv2.moveWindow(wn, x, y)
            except Exception: pass
        cv2.namedWindow(WIN_DBG, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN_DBG, PANEL_W, PANEL_H)
        try: cv2.setWindowProperty(WIN_DBG, cv2.WND_PROP_VISIBLE, 0)
        except Exception: pass

        self._dms.start(); os.makedirs("debug_snap", exist_ok=True)
        clock = pygame.time.Clock(); lane_panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)

        print(f"[DEBUG] self.running is {self.running}")
        _loop_count = 0
        while self.running:
            t_now = time.time()
            _loop_count += 1
            if _loop_count % 100 == 1: print(f"[DEBUG] Loop iteration {_loop_count}, self.running={self.running}")
            clock.tick(60); pygame.event.pump()
            with self._frame_lock:
                detect_frame = self._detect_frame.copy() if self._detect_frame is not None else None
                bev_frame = self._bev_frame.copy() if self._bev_frame is not None else None
            
            if detect_frame is None:
                blank = np.zeros((PANEL_H, PANEL_W, 3), np.uint8); cv2.putText(blank, "Waiting...", (200, 300), cv2.FONT_HERSHEY_DUPLEX, 1, (100,100,100), 1)
                cv2.imshow(WIN_LANE, blank); cv2.imshow(WIN_BEV, blank)
                _dp = self._dms.get_annotated_frame()
                if _dp is not None: cv2.imshow(WIN_DMS, cv2.resize(_dp, (PANEL_W, _DMS_WIN_H)))
                if cv2.waitKey(1) & 0xFF == ord('q'): self.running = False
                continue

            dms_metrics = self._dms.metrics
            if dms_metrics.get("face_ok"): self._heatmap.update(dms_metrics["gaze_h"], dms_metrics["gaze_v"])
            else: self._heatmap._acc *= self._heatmap._decay

            try:
                vel = self.vehicle.get_velocity(); speed_kmh = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                if hasattr(self._dms, 'set_vehicle_speed'): self._dms.set_vehicle_speed(speed_kmh)
                
                left_fit = right_fit = None; dbg_label = "OFF"
                if getattr(self, '_detector_mode', 0) == 3:
                    wp = self.world.get_map().get_waypoint(self.vehicle.get_location()); loc = self.vehicle.get_location()
                    vec = loc - wp.transform.location; raw_cte = vec.x * wp.transform.get_right_vector().x + vec.y * wp.transform.get_right_vector().y
                    lane_ok = True; lane_panel = detect_frame.copy()
                    cv2.putText(lane_panel, "CARLA GT ACTIVE", (200, 50), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,255,255), 2)
                    lw_px, lane_w_m, cte_m, h_err, curve_r, kappa = 70.0, wp.lane_width, raw_cte, 0.0, 9999.0, 0.0
                    sug_norm = self.controller.suggest_steering(cte_m, speed_kmh/3.6, 0.0)
                    severity = self.alerter.check(cte_m*20.0, lw_px)
                else:
                    if self._lane_detection_on and self.detector:
                        try: left_fit, right_fit, _ = self.detector.detect(detect_frame)
                        except Exception: pass
                    lane_ok = left_fit is not None and right_fit is not None
                    lane_panel = self.detector.draw_lanes(detect_frame.copy(), left_fit, right_fit, show_inferred=self._show_inferred) if self.detector else detect_frame.copy()
                    if self.detector:
                        _modes = _det_modes(self.detector); dbg_label, dbg_mode = _modes[self._debug_idx % len(_modes)]
                        if dbg_mode is not None:
                            dbg_img = self.detector.get_debug_view(dbg_mode)
                            if dbg_img is not None:
                                if getattr(self, '_debug_window_on', False): cv2.imshow(WIN_DBG, dbg_img)
                                stamp = cv2.resize(dbg_img, (PANEL_W//3, PANEL_H//3))
                                lane_panel[85:85+PANEL_H//3, PANEL_W-PANEL_W//3-10:PANEL_W-10] = stamp
                    lw_px = get_lane_width(left_fit, right_fit, PANEL_H); lane_w_m = (lw_px/20.0) if lw_px else 3.5
                    cte_px, cte_m, _ = compute_lateral_error(left_fit, right_fit, PANEL_H, PANEL_W, 20.0)
                    cte_m = cte_m if cte_m is not None else 0.0; h_err = compute_heading_error(left_fit, right_fit, PANEL_H)
                    curve_r = compute_curvature(left_fit, right_fit, PANEL_H); kappa = compute_signed_curvature(left_fit, right_fit, PANEL_H, 20.0) if lane_ok else 0.0
                    sug_norm = self.controller.suggest_steering(cte_m, speed_kmh/3.6, h_err) if lane_ok else 0.0
                    severity = self.alerter.check(cte_px if cte_px else 0.0, lw_px if lw_px else 1.0)
                
                sug_deg = sug_norm * 35.0
                
                # --- Alert Prioritization (Visual & Audio) ---
                dms_alert_raw = dms_metrics.get("alert", "")
                grd_msg_raw = self.controller.guardian_alert_msg
                orig_lane_sev = severity

                # Priority: 1:Lane Critical, 2:Drowsy, 3:Guardian Active, 4:Distracted, 5:Lane Warning, 6:Yawn, 7:Guardian Returning
                prio_list = []
                if orig_lane_sev == "CRITICAL": prio_list.append((1, f"LANE CRITICAL {abs(cte_m):.2f}m", "CRITICAL"))
                if "DROWSY" in dms_alert_raw: prio_list.append((2, "DMS: DROWSY", "CRITICAL"))
                if grd_msg_raw and "ACTIVE" in grd_msg_raw: prio_list.append((3, grd_msg_raw, "CRITICAL"))
                if "DISTRACTED" in dms_alert_raw: prio_list.append((4, "DMS: DISTRACTED", "WARNING"))
                if orig_lane_sev == "WARNING": prio_list.append((5, f"LANE DEPARTURE {abs(cte_m):.2f}m", "WARNING"))
                if "YAWN" in dms_alert_raw: prio_list.append((6, "DMS: YAWN", "WARNING"))
                if grd_msg_raw and "RETURNING" in grd_msg_raw: prio_list.append((7, grd_msg_raw, "WARNING"))
                
                prio_list.sort(key=lambda x: x[0])
                
                if prio_list:
                    alert_msg = prio_list[0][1]
                    severity = prio_list[0][2] # Overwrite for HUD and audio
                else:
                    alert_msg = ""
                    severity = orig_lane_sev

                toggles = getattr(self._dms, '_tuner', None).toggles if (hasattr(self._dms, '_tuner') and self._dms._tuner) else {}
                if toggles.get("Audio: Lane", self._snd_on) and time.time() - self._last_beep > 1.0:
                    if severity in ("CRITICAL", "WARNING"): 
                        self._alert_ch.play(self._snd_critical if severity=="CRITICAL" else self._snd_warn)
                        self._last_beep = time.time()

                # Input — read raw inputs first (matches older working order)
                steer_input = self.wheel.steer()
                thr_input   = self.wheel.throttle()
                brk_input   = self.wheel.brake()
                note        = self.trans.update_from_buttons(self.wheel.js, speed_kmh)

                # Sensitivity — update after inputs so sens_note is not overwritten
                sens_note, hat_y = self.wheel.update_sensitivity()
                self.sensitivity = self.wheel.sensitivity
                if sens_note: note = sens_note

                # Volume adjustment
                if hat_y != getattr(self, '_prev_hat_y', 0):
                    self._volume = round(max(0.0, min(1.0, self._volume + (0.1 if hat_y == 1 else -0.1))), 1)
                    self._alert_ch.set_volume(self._volume)
                    note = f"VOL {int(self._volume * 100)}%"
                self._prev_hat_y = hat_y
                if self.trans._rising_edge(self.wheel.js, BTN_LKAS) or (hasattr(self.wheel, 'kb') and self.wheel.kb._h('L') and not getattr(self, '_l_held', False)):
                    self.drive_mode = (self.drive_mode + 1) % 3; self.controller.reset()
                    msgs = {0: "MODE: MANUAL", 1: "MODE: GUARDIAN", 2: "MODE: FULL AUTO"}; self._notif = msgs[self.drive_mode]; self._notif_timer = time.time() + 1.5
                self._l_held = hasattr(self.wheel, 'kb') and self.wheel.kb._h('L')
                if self.trans._rising_edge(self.wheel.js, BTN_VIEW): self._cycle_drive_cam()
                if self.trans._rising_edge(self.wheel.js, BTN_HORN):
                    self._notif = "N-BACK MATCH!"
                    self._notif_timer = time.time() + 0.5
                    try:
                        with open("logs/nback_match.tmp", "w") as f: f.write("1")
                    except Exception: pass
                    if self._log:
                        self._log.write(f"{time.time():.3f},0,0,0,0,0,NBACK_MATCH,0\n")
                if self.trans._rising_edge(self.wheel.js, BTN_RESPAWN): self.vehicle.set_transform(self.world.get_map().get_spawn_points()[0]); self.controller.reset()
                
                thr_final, eng_brk = self.trans.apply_gear_limit(thr_input, speed_kmh); brk_final = max(brk_input, eng_brk)
                if self.drive_mode == 2 and lane_ok:
                    a_thr, a_brk = self.controller.compute_longitudinal(speed_kmh/3.6, cte_m, h_err, curvature_1pm=kappa)
                    thr_final, brk_final = (0.0, max(brk_input, a_brk)) if brk_input > 0.05 else (float(a_thr), float(max(a_brk, eng_brk)))
                
                steer_cmd = self.controller.compute(cte_m, h_err, speed_kmh/3.6, steer_input, self.drive_mode, curvature=kappa) if lane_ok else steer_input
                self.vehicle.apply_control(carla.VehicleControl(throttle=float(thr_final), steer=float(steer_cmd), brake=float(brk_final), reverse=self.trans.reverse, hand_brake=bool(self.wheel.js.get_button(BTN_HANDBRAKE)), gear=self.trans.gear if self.trans.manual else 0, manual_gear_shift=self.trans.manual))

                if note: self._notif = note; self._notif_timer = time.time() + 1.5
                notif = self._notif if time.time() < self._notif_timer else ""

                if getattr(self, '_show_trajectory', True): draw_trajectory(lane_panel, steer_cmd)
                if self._hud_on:
                    tags = ["CV", "CLR", "NOISY", "GT", "OFF"]
                    draw_hud(lane_panel, speed_kmh, cte_m, steer_cmd, severity, alert_msg, self.drive_mode, self.trans, self.sensitivity, notif, lane_w_m, thr_final, brk_final, "HOOD", self._volume, lane_ok, dbg_label, curve_r, sug_norm if lane_ok else None, sug_deg if lane_ok else None, tags[self._detector_mode % 5], self.controller.active_mode, self.controller.autotune_hud_state())
                max_speed_for_gear = {1: 40, 2: 70, 3: 110, 4: 160, 5: 210, 6: 280}
                g = self.trans.gear if self.trans.gear in max_speed_for_gear else 6
                    
                draw_dms_banner(lane_panel, dms_metrics)
                bev_panel = draw_bev_window(bev_frame, dms_metrics, self._heatmap, speed_kmh, self.trans.gear, self.trans.reverse, getattr(self, '_bev_dash_on', True))
                dms_cam = self._dms.get_annotated_frame(); dms_panel = dms_cam if dms_cam is not None else np.zeros((PANEL_H, PANEL_W, 3), np.uint8)

                global CLAPPERBOARD_DONE
                if self._is_recording and not CLAPPERBOARD_DONE:
                    if not hasattr(self, '_flash_counter'): self._flash_counter = 0
                    if self._flash_counter < CLAPPERBOARD_FLASH_FRAMES: lane_panel[:], bev_panel[:], dms_panel[:] = (255,255,255), (255,255,255), (255,255,255); self._flash_counter += 1
                    else: CLAPPERBOARD_DONE = True
                elif self._is_recording:
                    elapsed = t_now - self._recording_start_time
                    for p, txt, y in [(lane_panel, f"REC: {elapsed:.1f}s", 40), (dms_panel, f"REC: {elapsed:.1f}s", 25)]: cv2.putText(p, txt, (20, y), cv2.FONT_HERSHEY_DUPLEX, 0.8 if y==40 else 0.6, (100, 200, 255), 2 if y==40 else 1)

                if self._is_recording:
                    # TRUE-SYNC: Calculate how many frames SHOULD have been written by now
                    target_fps = 15.0
                    elapsed_real = t_now - self._recording_start_time
                    frames_should_have = int(elapsed_real * target_fps)
                    
                    if not hasattr(self, '_frames_written'): self._frames_written = 0
                    
                    # If we are behind, write enough frames to catch up to wall-clock time
                    frames_to_write = frames_should_have - self._frames_written
                    
                    if frames_to_write > 0:
                        l_frame = cv2.resize(lane_panel, (PANEL_W, PANEL_H))
                        d_anno = cv2.resize(dms_panel, (PANEL_W, _DMS_WIN_H))
                        d_raw = self._dms.get_raw_frame()
                        if d_raw is not None:
                            d_raw_res = cv2.resize(d_raw, (PANEL_W, _DMS_WIN_H))
                            if not CLAPPERBOARD_DONE: d_raw_res[:] = (255,255,255)
                        
                        for _ in range(frames_to_write):
                            self._video_writers["lane"].write(l_frame)
                            self._video_writers["dms_anno"].write(d_anno)
                            if d_raw is not None:
                                self._video_writers["dms_raw"].write(d_raw_res)
                            self._frames_written += 1
                        
                        self._last_video_write_time = t_now
                    if self._record_csv: self._record_csv.write(f"{t_now},{dms_metrics.get('ear',0)},{dms_metrics.get('mar',0)},{dms_metrics.get('yaw',0)},{dms_metrics.get('pitch',0)},{dms_metrics.get('roll',0)},{dms_metrics.get('gaze_h',0)},{dms_metrics.get('gaze_v',0)},{dms_metrics.get('perclos',0)},{dms_metrics.get('blink_bpm',0)},{dms_metrics.get('fatigue',0)},{dms_metrics.get('attention',0)},{dms_metrics.get('emotion','NEUTRAL')},{dms_metrics.get('phone',0)},{dms_metrics.get('object_label','NONE')},{dms_metrics.get('hr_bpm',0)},{dms_metrics.get('br_bpm',0)}\n")
                    if self._log:
                        lane_alert = orig_lane_sev if orig_lane_sev in ("WARNING", "CRITICAL") else ""
                        combined_log_alert = " | ".join(filter(None, [lane_alert, dms_alert_raw, grd_msg_raw])) or "OK"
                        self._log.write(f"{t_now:.3f},{speed_kmh:.2f},{cte_m:.4f},{steer_cmd:.4f},{'R' if self.trans.reverse else str(self.trans.gear)},{self.drive_mode},{combined_log_alert},{DRIVE_VIEWS[self._drive_view][0]}\n")

                cv2.imshow(WIN_LANE, lane_panel); cv2.imshow(WIN_BEV, bev_panel); cv2.imshow(WIN_DMS, cv2.resize(dms_panel, (PANEL_W, _DMS_WIN_H)))

            except Exception as e:
                import traceback; print(f"[ERR] {e}"); traceback.print_exc()

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')): self.running = False
            elif key == ord('['):
                self.sensitivity = round(max(0.1, self.sensitivity - 0.1), 1)
                self.wheel.sensitivity = self.sensitivity
                self._notif = f"SENS: {self.sensitivity:.1f}"
                self._notif_timer = time.time() + 1.2
            elif key == ord(']'):
                self.sensitivity = round(min(2.0, self.sensitivity + 0.1), 1)
                self.wheel.sensitivity = self.sensitivity
                self._notif = f"SENS: {self.sensitivity:.1f}"
                self._notif_timer = time.time() + 1.2
            elif key in (ord('h'), ord('H')): self._hud_on = not self._hud_on
            elif key in (ord('j'), ord('J')): self._heatmap.toggle()
            elif key in (ord('i'), ord('I')): self._bev_dash_on = not getattr(self, '_bev_dash_on', True)
            elif key in (ord('f'), ord('F')):
                self._fullscr = not self._fullscr
                for wn in (WIN_LANE, WIN_BEV, WIN_DMS): cv2.setWindowProperty(wn, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if self._fullscr else cv2.WINDOW_NORMAL)
            elif key in (ord('c'), ord('C')): self._cycle_drive_cam()
            elif key in (ord('v'), ord('V')): self._toggle_detector()
            elif key in (ord('d'), ord('D')): self._debug_idx = (self._debug_idx + 1) % len(_det_modes(self.detector))
            elif key in (ord('1'), ord('2'), ord('3'), ord('4')): self._detector_mode = key - ord('1'); self._toggle_detector()
            elif key in (ord('k'), ord('K')):
                self._tuner_on = not self._tuner_on
                if self._tuner_on and self._tuner is None:
                    from live_tuner import LiveTuner; self._tuner = LiveTuner(CAM_W, CAM_H, 'roi_config_hood.py', self.detector, [detect_frame], self._frame_lock)
            elif key in (ord('t'), ord('T')):
                if hasattr(self._dms, '_tuner') and self._dms._tuner:
                    try:
                        if self._dms._tuner.root.state() == 'iconic' or not self._dms._tuner.root.winfo_viewable(): self._dms._tuner.root.deiconify(); self._dms._tuner.root.focus_force()
                        else: self._dms._tuner.root.withdraw()
                    except Exception: pass
            elif key in (ord('r'), ord('R')):
                with open("logs/scenario_restart_req.tmp", "w") as f: f.write("restart")
                if self._is_recording:
                    self._is_recording = False
                    for w in self._video_writers.values(): w.release()
                    self._video_writers.clear()
                    if self._record_csv: self._record_csv.close(); self._record_csv = None
                    if hasattr(self, '_log') and self._log and not self._log.closed: self._log.close(); self._log = open('data/carla_log.csv', 'a')
                    if os.path.exists("logs/recording_active.tmp"): os.remove("logs/recording_active.tmp")
                self._notif = "EXPERIMENT RESTARTED"
                self._notif_timer = time.time() + 2.0
            elif key in (ord('o'), ord('O')):
                self._is_recording = not self._is_recording
                if self._is_recording:
                    # Start recording
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    os.makedirs("logs", exist_ok=True)
                    
                    # 1. Initialize session-specific video writers
                    self._video_writers = {
                        "lane": cv2.VideoWriter(f"logs/rec_{ts}_lane.mp4", fourcc, 15.0, (PANEL_W, PANEL_H)),
                        "dms_anno": cv2.VideoWriter(f"logs/rec_{ts}_dms_anno.mp4", fourcc, 15.0, (PANEL_W, _DMS_WIN_H)),
                        "dms_raw": cv2.VideoWriter(f"logs/rec_{ts}_dms_raw.mp4", fourcc, 15.0, (PANEL_W, _DMS_WIN_H))
                    }
                    
                    # 2. Create clean session-specific logs (No practice data)
                    self._record_csv = open(f"logs/rec_{ts}_dms_log.csv", "w", newline="")
                    self._record_csv.write("timestamp,ear,mar,yaw,pitch,roll,gaze_h,gaze_v,perclos,blink_bpm,fatigue,attention,emotion,phone,object_label,hr_bpm,br_bpm\n")
                    
                    # Close the generic practice log and open a dedicated experiment telemetry log
                    if hasattr(self, '_log') and self._log and not self._log.closed:
                        self._log.close()
                    self._log = open(f"logs/rec_{ts}_carla_log.csv", "w")
                    self._log.write("t,speed_kmh,cte_m,steer,gear,lkas,alert,cam\n")
                    
                    self._recording_start_time = time.time()
                    self._frames_written = 0
                    with open("logs/recording_active.tmp", "w") as f: f.write("active")
                    if hasattr(self, '_dms') and self._dms:
                        self._dms.reset_scores()
                    self._notif = "RECORDING STARTED"
                else:
                    # Stop recording
                    for w in self._video_writers.values(): w.release()
                    self._video_writers.clear()
                    if self._record_csv: self._record_csv.close(); self._record_csv = None
                    
                    # Close experiment log and revert to a dummy so the loop doesn't crash
                    if self._log: self._log.close(); self._log = open('data/carla_log.csv', 'a')
                    
                    if os.path.exists("logs/recording_active.tmp"): os.remove("logs/recording_active.tmp")
                    self._notif = "RECORDING SAVED"
                self._notif_timer = time.time() + 2.0
                
            if self._is_recording and os.path.exists("logs/recording_stop_req.tmp"):
                self._is_recording = False
                for w in self._video_writers.values(): w.release()
                self._video_writers.clear()
                if self._record_csv: self._record_csv.close(); self._record_csv = None
                if self._log: self._log.close(); self._log = open('data/carla_log.csv', 'a')
                if os.path.exists("logs/recording_active.tmp"): os.remove("logs/recording_active.tmp")
                os.remove("logs/recording_stop_req.tmp")
                self._notif = "RECORDING AUTO-SAVED"
                self._notif_timer = time.time() + 2.0

        if self._is_recording:
            for w in self._video_writers.values(): w.release()
            if self._record_csv: self._record_csv.close()
        self._dms.stop()
        for cam in (self.camera_bev,):
            if cam:
                try: cam.stop(); cam.destroy()
                except Exception: pass
        cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dms-cam", type=int, default=0)
    parser.add_argument("--video", type=str, default=None, help="Path to offline lane video (e.g. logs/rec_..._lane.mp4)")
    parser.add_argument("--dms-video", type=str, default=None, help="Path to offline DMS raw video (e.g. logs/rec_..._dms_raw.mp4)")
    parser.add_argument("--csv", type=str, default=None, help="Path to offline CARLA log (e.g. logs/rec_..._carla_log.csv)")
    args = parser.parse_args()
    print("[DEBUG] Main starting")
    app = None
    try: 
        app = CarlaLaneDMS(dms_cam_idx=args.dms_cam, video_path=args.video, dms_video_path=args.dms_video, csv_path=args.csv)
        
        if args.video and args.dms_video and args.csv:
            print("[DEBUG] Offline mode detected. Bypassing CARLA connection.")
            app.run_offline()
        else:
            print("[DEBUG] Calling app.connect()")
            app.connect()
            print("[DEBUG] Calling app.find_vehicle()")
            app.find_vehicle()
            print("[DEBUG] Calling app.attach_camera()")
            app.attach_camera()
            print("[DEBUG] Calling app.run()")
            app.run()
        print("[DEBUG] app.run() returned normally")
    except BaseException as e: 
        print(f"[DEBUG] Caught exception in main: {type(e).__name__}: {e}")
        import traceback; traceback.print_exc()
    finally:
        print("[DEBUG] Entering finally block")
        if app:
            for c in ('camera_detect', 'camera_drive', 'camera_bev'):
                cam = getattr(app, c, None)
                if cam:
                    print(f"[DEBUG] Destroying camera {c}")
                    try: cam.stop(); cam.destroy()
                    except Exception: pass
            if hasattr(app, '_log'): 
                print("[DEBUG] Closing log")
                try: app._log.close()
                except Exception: pass
            print("[DEBUG] Stopping DMS")
            app._dms.stop()
        import pygame; pygame.quit(); cv2.destroyAllWindows()
        print("[DEBUG] Process exiting")