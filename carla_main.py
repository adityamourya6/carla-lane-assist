"""
carla_main.py  —  Lane Assist  (Split-Screen Edition)
======================================================
Run carla_spawn.py first (spawns on Town04 highway).

LEFT HALF  = Lane detection view — ALWAYS hood cam, fixed (never changes)
RIGHT HALF = Normal driving view — switchable camera for driving

Wheel buttons:
  Btn 0   = Cycle RIGHT driving camera (dashboard / 3rd person / bird-eye)
  Btn 7   = Toggle LKAS on/off
  Btn 8   = Toggle HUD
  Btn 1   = Handbrake
  Btn 2   = Toggle Auto/Manual gear
  Btn 3   = Toggle Reverse/Drive
  Btn 4/5 = Gear down/up
  Btn 6   = Toggle sound
  Btn 9   = N-back Match
  Btn 10  = Respawn

Keyboard (OpenCV window must be focused):
  Q       = Quit
  D       = Cycle debug overlay on LEFT panel
              OFF → COLOR_MASK → WARPED → HISTOGRAM → WINDOWS → OFF
  S       = Save debug snapshot  (saves all 4 debug views to debug_snap/)
  P       = Print pipeline stats to terminal (pixel counts, lock state, CTE)
  R       = Reload ROI from roi_config_hood.py without restarting
  T       = Toggle LIVE tuner window (adjust ROI + thresholds while driving)
  A       = Toggle adaptive PID autotune
  H       = Toggle HUD on LEFT panel
  C       = Cycle RIGHT driving camera (same as Btn 0)
  1-4     = Jump directly to debug mode  1=COLOR 2=WARPED 3=HIST 4=WINDOWS
"""
import sys, time, math, threading
import numpy as np
import cv2
import pygame, pygame.mixer
import os
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import carla
except ImportError:
    pass # we might be running offline

from modules.detector   import LaneDetector
from modules.geometry   import (compute_lateral_error, compute_heading_error,
                                 get_lane_width, compute_curvature,
                                 compute_signed_curvature)
from modules.alert      import LaneDeviationAlert
from modules.adaptive_controller import DualController
from modules.logger      import DiagnosticLogger
from live_tuner import LiveTuner

# ── Detector selection ────────────────────────────────────────────────────────
# In CARLA we DEFAULT to the classical CV detector because:
#   - it's tuned for CARLA hood-cam + the roi_config_hood.py ROI
#   - the current CLRNet weights (weights/culane_r18.pth) are CULane real-
#     world photos, which are out-of-distribution for CARLA's synthetic
#     rendering — detection quality is poor until you train on CARLA.
# Flip USE_CLRNET_DEFAULT = True once you have a CARLA-trained checkpoint.
# You can also toggle at runtime with the 'V' key (vision mode swap).
USE_CLRNET_DEFAULT = False
CLRNET_CONFIG      = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CLRNet/configs/clrnet/clr_resnet18_culane.py')
CLRNET_CKPT        = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights/culane_r18.pth')

try:
    from modules.clrnet_torch import CLRNetDetector
    _CLRNET_AVAILABLE = True
except ImportError as e:
    print(f"[Main] CLRNet import unavailable ({e}) — V key will be disabled.")
    CLRNetDetector    = None
    _CLRNET_AVAILABLE = False

# ════════════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════════════
CARLA_HOST    = '127.0.0.1'
CARLA_PORT    = 2000
CARLA_TIMEOUT = 30.0
CAM_W = CAM_WIDTH  = 800
CAM_H = CAM_HEIGHT = 600
CAM_FOV = 90

# Two independent windows:
#   WIN_DETECT — hood cam (always fixed) + lane overlays + HUD + PiP
#   WIN_DRIVE  — driver's chosen camera, clean feed (no overlays)
WIN_DETECT = "Lane Assist — Hood (Detection)"
WIN_DRIVE  = "Driving View"
WIN_DEBUG  = "Debug View Fullscreen"

AX_STEER, AX_THROTTLE, AX_BRAKE = 0, 5, 4
INVERT_PEDALS = False

BTN_VIEW=0; BTN_HANDBRAKE=1; BTN_MODE=2;  BTN_REVERSE=3
BTN_GEAR_DN=4; BTN_GEAR_UP=5; BTN_FEEDBACK=6; BTN_LKAS=7
BTN_HUD=8; BTN_HORN=9; BTN_RESPAWN=10

EXPO=2.5; SENS_DEFAULT=0.7; SENS_STEP=0.1; SENS_MIN=0.1; SENS_MAX=1.0
GEAR_LIMITS = {1:(0,20),2:(15,40),3:(35,70),4:(60,100),5:(90,130),6:(120,180)}
ENGINE_BRAKE_FORCE = 0.15
STANLEY_K=0.28; MAX_STEER_RAD=0.25; PIX_PER_M=20.0
LOG_PATH = 'data/carla_log.csv'

# LEFT panel detection camera is ALWAYS hood — fixed, never changes
DETECT_CAM_IDX  = 0   # index into _cam_tfs for hood position

# RIGHT panel driving cameras — cycled with Btn0 / C key
DRIVE_VIEWS = [
    ("DASHBOARD",  1),   # (label, index into _cam_tfs)
    ("3RD PERSON", 2),
    ("BIRD EYE",   3),
]

# Debug-mode list is per-detector (CV vs CLRNet expose different views).
# Read it from `self.detector.DEBUG_MODES_LIST` at runtime via the helpers
# below — never hardcode here, or the D-key cycler will desync after a swap.
def _det_modes(det):
    """[(label, mode_key), ...] for the active detector. Falls back to OFF."""
    return getattr(det, 'DEBUG_MODES_LIST', [("OFF", None)])


# ════════════════════════════════════════════════════════════════════════════
# STEERING TRAJECTORY PROJECTION
# ════════════════════════════════════════════════════════════════════════════
# Bicycle-model arc rendered in the hood-cam view as a blue dotted line.
# Toggle with 'F' key. Uses the camera's known geometry (FOV=90, mounted
# at cam_height ≈ 1.5m, pitch ≈ −5°) to project world-coordinate trajectory
# points onto the image plane.

_TRAJ_WHEELBASE  = 2.7     # m — sedan wheelbase
_TRAJ_MAX_DELTA  = 1.22    # rad — max front wheel angle at steer_cmd=1.0 (≈70°)
_TRAJ_CAM_HEIGHT = 1.5     # m — hood cam height above ground
_TRAJ_CAM_PITCH  = -5.0    # degrees
_TRAJ_LOOK_AHEAD = 25.0    # m — draw arc this far forward
_TRAJ_STEP       = 0.3     # m between sample points
_TRAJ_DOT_LEN    = 4       # draw every Nth segment (dash pattern)


def draw_trajectory(img, steer_cmd, cam_w=CAM_W, cam_h=CAM_H, fov=CAM_FOV):
    """
    Draw a blue dotted arc on `img` showing where the car would go at
    the current steering angle (bicycle model, constant steer assumption).
    `steer_cmd` is in [-1, +1] (same as CARLA VehicleControl.steer).
    """
    import math
    delta = float(steer_cmd) * _TRAJ_MAX_DELTA
    focal = (cam_w / 2.0) / math.tan(math.radians(fov / 2.0))
    cx    = cam_w / 2.0
    cy    = cam_h / 2.0
    
    # FIX 1: Inverse pitch. Camera is pitched down (-5), so world points must rotate up (+5).
    pitch = math.radians(-_TRAJ_CAM_PITCH)

    # Generate world-coordinate trajectory points (x=lateral, z=forward)
    pts = []
    n_steps = int(_TRAJ_LOOK_AHEAD / _TRAJ_STEP)
    if abs(delta) < 0.005:
        # Straight line
        for i in range(n_steps):
            z = (i + 1) * _TRAJ_STEP
            pts.append((0.0, z))
    else:
        R = _TRAJ_WHEELBASE / math.tan(delta)
        for i in range(n_steps):
            arc = (i + 1) * _TRAJ_STEP
            theta = arc / R
            x = R * (1 - math.cos(theta))
            z = abs(R) * math.sin(abs(theta))
            pts.append((x, z))

    # Project world (x, z) → image (u, v)
    # Camera frame: right=+x, down=+y, forward=+z
    cp, sp = math.cos(pitch), math.sin(pitch)
    img_pts = []
    
    for x_w, z_w in pts:
        if z_w < 0.5:
            continue
            
        # FIX 2: Ground is at POSITIVE Y relative to the camera because Camera Y is DOWN.
        y_cam = _TRAJ_CAM_HEIGHT
        z_cam = z_w
        
        # Apply pitch rotation around X
        y_rot = y_cam * cp - z_cam * sp
        z_rot = y_cam * sp + z_cam * cp
        
        if z_rot < 0.3:
            continue
            
        u = int(cx + focal * x_w / z_rot)
        v = int(cy + focal * y_rot / z_rot)
        
        if 0 <= u < cam_w and 0 <= v < cam_h:
            img_pts.append((u, v))

    # Draw dotted blue
    for i in range(len(img_pts) - 1):
        if (i // _TRAJ_DOT_LEN) % 2 == 0:
            cv2.line(img, img_pts[i], img_pts[i + 1], (255, 160, 40), 3, cv2.LINE_AA)
            
    return img

_G=(0,210,0); _R=(0,0,210); _W=(255,255,255); _K=(0,0,0)
_O=(0,140,255); _A=(0,180,255); _CY=(220,210,0); _BK=(12,12,18); _GD=(50,130,180)


# ════════════════════════════════════════════════════════════════════════════
# TRANSMISSION
# ════════════════════════════════════════════════════════════════════════════
class TransmissionState:
    def __init__(self):
        self.gear=1; self.reverse=False; self.manual=False; self._prev={}

    def _rising_edge(self, js, btn):
        cur=bool(js.get_button(btn)); was=self._prev.get(btn,False)
        self._prev[btn]=cur; return cur and not was

    def update_from_buttons(self, js, speed_kmh):
        note=""
        if self._rising_edge(js,BTN_MODE):
            self.manual=not self.manual; self.gear=1
            note="MANUAL" if self.manual else "AUTO"
        if self._rising_edge(js,BTN_REVERSE):
            self.reverse=not self.reverse
            note="REVERSE" if self.reverse else "DRIVE"
        if self.manual and not self.reverse:
            lo,hi=GEAR_LIMITS.get(self.gear,(0,999))
            if self._rising_edge(js,BTN_GEAR_UP):
                if speed_kmh>=lo and self.gear<6: self.gear+=1; note=f"GEAR {self.gear}"
                elif speed_kmh<lo: note="TOO SLOW"
                else: note="MAX GEAR"
            if self._rising_edge(js,BTN_GEAR_DN):
                _,ph=GEAR_LIMITS.get(self.gear-1,(0,999))
                if speed_kmh<=ph and self.gear>1: self.gear-=1; note=f"GEAR {self.gear}"
                elif speed_kmh>ph: note="TOO FAST"
                else: note="MIN GEAR"
        return note

    def apply_gear_limit(self, throttle, speed_kmh):
        if not self.manual or self.reverse: return throttle, 0.0
        _,gmax=GEAR_LIMITS.get(self.gear,(0,999))
        return (0.0,ENGINE_BRAKE_FORCE) if speed_kmh>gmax else (throttle,0.0)


# ════════════════════════════════════════════════════════════════════════════
# WHEEL
# ════════════════════════════════════════════════════════════════════════════
class WheelController:
    # Real-world acceleration/deceleration values (drive-by-wire smoothing)
    THROTTLE_RAMP  = 0.03   # ~1 second to reach full throttle
    THROTTLE_DECAY = 0.08   # release pedal -> coasting deceleration
    BRAKE_RAMP     = 0.08   # ~0.4s to reach full brake (emergency stomp)
    BRAKE_DECAY    = 0.15   # brake release

    def __init__(self, js):
        self.js=js; self.sensitivity=SENS_DEFAULT; self._prev_hat=(0,0)
        self._throttle = 0.0
        self._brake = 0.0

    def _expo(self,v): return math.copysign(abs(v)**EXPO,v)
    def steer(self):
        return float(np.clip(self._expo(float(np.clip(self.js.get_axis(AX_STEER),-1,1)))*self.sensitivity,-1,1))
        
    def throttle(self):
        raw = self.js.get_axis(AX_THROTTLE)
        target = float(np.clip((raw+1)/2 if not INVERT_PEDALS else (1-raw)/2,0,1))
        
        if target > self._throttle:
            self._throttle = min(target, self._throttle + self.THROTTLE_RAMP)
        else:
            self._throttle = max(target, self._throttle - self.THROTTLE_DECAY)
        return float(self._throttle)
        
    def brake(self):
        raw = self.js.get_axis(AX_BRAKE)
        target = float(np.clip((raw+1)/2 if not INVERT_PEDALS else (1-raw)/2,0,1))
        
        if target > self._brake:
            self._brake = min(target, self._brake + self.BRAKE_RAMP)
        else:
            self._brake = max(target, self._brake - self.BRAKE_DECAY)
        return float(self._brake)
        
    def update_sensitivity(self):
        hat=self.js.get_hat(0); note=""
        if hat!=self._prev_hat:
            if hat[0]==1: self.sensitivity=round(min(SENS_MAX,self.sensitivity+SENS_STEP),1); note=f"SENS {self.sensitivity:.1f}"
            elif hat[0]==-1: self.sensitivity=round(max(SENS_MIN,self.sensitivity-SENS_STEP),1); note=f"SENS {self.sensitivity:.1f}"
        self._prev_hat=hat
        return note, hat[1]


# ════════════════════════════════════════════════════════════════════════════
# KEYBOARD  (fallback when no steering wheel / joystick is present)
# ════════════════════════════════════════════════════════════════════════════
#
# Uses Win32 GetAsyncKeyState so key polling is global (works regardless of
# which window has focus). Presents the SAME API as WheelController + a
# _FakeJoystick that implements just enough of pygame.joystick.Joystick
# (get_button / get_hat / get_axis / get_name / init) for TransmissionState
# and the BTN_* rising-edge button handlers in the main loop to work
# unchanged.
#
# Driving (continuous, held):
#   ← →   steer left / right   (ramps to limit, springs back to centre)
#   ↑     throttle
#   ↓     brake
#   Space handbrake
#
# Rising-edge actions (tap once):
#   L     toggle LKAS
#   M     toggle manual/auto gear
#   X     toggle reverse/drive
#   , / . gear down / up
#   N     n-back match
#   B     respawn
#   F     toggle sound
#
# NOTE: H (HUD) and C (drive cam cycle) are already handled by the
# cv2.waitKey path in the main loop, so they're intentionally NOT mapped
# here — mapping them would cause a double-toggle per press.

class KeyboardController:
    # Windows virtual-key codes
    _VK = {
        'LEFT':  0x25, 'UP':    0x26, 'RIGHT': 0x27, 'DOWN':  0x28,
        'SPACE': 0x20, 'L':     0x4C, 'M':     0x4D, 'X':     0x58,
        'COMMA': 0xBC, 'PERIOD':0xBE, 'N':     0x4E, 'B':     0x42,
        'F':     0x46,
    }

    STEER_RAMP  = 0.035   # per frame — hold ~30 frames to reach full lock
    STEER_DECAY = 0.090   # per frame springback when no key held
    
    # Real-world acceleration/deceleration values
    THROTTLE_RAMP  = 0.03   # ~1 second to reach full throttle
    THROTTLE_DECAY = 0.08   # release pedal -> coasting deceleration
    BRAKE_RAMP     = 0.08   # ~0.4s to reach full brake (emergency stomp)
    BRAKE_DECAY    = 0.15   # brake release

    def __init__(self):
        import ctypes
        self._gaks = ctypes.windll.user32.GetAsyncKeyState
        self._steer = 0.0
        self._throttle = 0.0
        self._brake = 0.0
        self.sensitivity = SENS_DEFAULT
        self._prev_hat = (0, 0)
        self.js = _FakeJoystick(self)

    def _held(self, vk):
        return bool(self._gaks(vk) & 0x8000)

    def _h(self, name):
        return self._held(self._VK[name])

    def steer(self):
        left  = self._h('LEFT')
        right = self._h('RIGHT')
        if left and not right:
            self._steer = max(-1.0, self._steer - self.STEER_RAMP)
        elif right and not left:
            self._steer = min( 1.0, self._steer + self.STEER_RAMP)
        else:
            # Springback to centre
            if self._steer > 0:
                self._steer = max(0.0, self._steer - self.STEER_DECAY)
            else:
                self._steer = min(0.0, self._steer + self.STEER_DECAY)
        return float(self._steer) * self.sensitivity

    def throttle(self):
        if self._h('UP'):
            self._throttle = min(1.0, self._throttle + self.THROTTLE_RAMP)
        else:
            self._throttle = max(0.0, self._throttle - self.THROTTLE_DECAY)
        return float(self._throttle)

    def brake(self):
        if self._h('DOWN'):
            self._brake = min(1.0, self._brake + self.BRAKE_RAMP)
        else:
            self._brake = max(0.0, self._brake - self.BRAKE_DECAY)
        return float(self._brake)

    def update_sensitivity(self):
        # No wheel hat-switch on keyboard → no sensitivity / volume hat.
        return "", 0


class _FakeJoystick:
    """
    Pygame-joystick-compatible shim backed by the keyboard controller.
    Implements just enough for TransmissionState._rising_edge and the
    BTN_* handlers in the main loop.
    """
    # BTN_* index → key name in KeyboardController._VK
    _BTN_KEY = {
        BTN_HANDBRAKE: 'SPACE',
        BTN_MODE:      'M',
        BTN_REVERSE:   'X',
        BTN_GEAR_DN:   'COMMA',
        BTN_GEAR_UP:   'PERIOD',
        BTN_FEEDBACK:  'F',
        BTN_LKAS:      'L',
        BTN_HORN:      'N',
        BTN_RESPAWN:   'B',
        # BTN_VIEW and BTN_HUD are intentionally unmapped — the cv2
        # waitKey path already handles C (drive cam) and H (HUD).
    }

    def __init__(self, kb):
        self.kb = kb

    def get_button(self, btn):
        name = self._BTN_KEY.get(btn)
        if name is None:
            return False
        return self.kb._h(name)

    def get_hat(self, _idx):
        return (0, 0)

    def get_axis(self, _idx):
        return 0.0

    def get_name(self):
        return "Keyboard (no wheel)"

    def init(self):
        pass


# ════════════════════════════════════════════════════════════════════════════
# HUD — glass-panel chip-bar layout
# ════════════════════════════════════════════════════════════════════════════
#
# Layout of the LEFT (detection) panel at 800×600:
#
#   ┌─────────────────────────────────────────────────────────────┐
#   │  [FWD] [AUT 2] [LKAS ON] [DET CV] [CAM HOOD]    DBG  VOL    │  ← chip bar
#   │            ╭─────── LANE POSITION ───────╮                  │
#   │            │  ◀═══════■  0.32m R>  ════▶ │                  │  ← CTE meter
#   │            ╰──────────────────────────────╯                 │
#   │   LANE DEPARTURE — steer LEFT 6°                            │  ← alert banner (conditional)
#   │                                                             │
#   │                                                             │
#   │  ┌──────────────┐                       ┌──────────────┐    │
#   │  │  speed arc   │                       │ T│B   ◯ dial │    │
#   │  │   128 km/h   │                       │ ▓│░   SUG    │    │
#   │  │    MAN 3     │                       │ ▓│░  14°     │    │
#   │  └──────────────┘                       └──────────────┘    │
#   └─────────────────────────────────────────────────────────────┘
#
# All panels use a single `_glass()` helper (translucent dark + thin border).

# New HUD colour palette (CARLA-safe BGR values)
_HUD_BG   = (14, 16, 22)        # glass base
_HUD_EDGE = (72, 74, 98)        # glass border
_HUD_TX1  = (215, 218, 228)     # primary text
_HUD_TX2  = (132, 136, 155)     # secondary text
_HUD_G    = (100, 220, 120)     # good / forward / LKAS
_HUD_R    = (60, 70, 235)       # critical / reverse
_HUD_O    = (40, 165, 255)      # warning / throttle
_HUD_Y    = (80, 210, 240)      # suggestion / manual-gear / info
_HUD_CAM  = (240, 200, 80)      # camera-chip accent


def _px(img, txt, x, y, sc, col, th=1):
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, col, th, cv2.LINE_AA)

def _px_c(img, txt, cx, y, sc, col, th=1):
    (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, sc, th)
    cv2.putText(img, txt, (cx - tw // 2, y), cv2.FONT_HERSHEY_DUPLEX, sc, col, th, cv2.LINE_AA)

def _px_r(img, txt, rx, y, sc, col, th=1):
    (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, sc, th)
    cv2.putText(img, txt, (rx - tw, y), cv2.FONT_HERSHEY_DUPLEX, sc, col, th, cv2.LINE_AA)

def _glass(img, x1, y1, x2, y2, alpha=0.74, border=_HUD_EDGE):
    """Frosted glass rectangle with thin anti-aliased border."""
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img.shape[1], x2); y2 = min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    sub = img[y1:y2, x1:x2]
    bg  = np.full_like(sub, _HUD_BG)
    cv2.addWeighted(bg, alpha, sub, 1 - alpha, 0, sub)
    img[y1:y2, x1:x2] = sub
    cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border, 1, cv2.LINE_AA)

def _chip(img, x, y, w, h, text, fg=_HUD_TX1, accent=None, sc=0.38):
    """Small pill-shaped chip with optional colored accent bar on the left edge."""
    cv2.rectangle(img, (x, y),   (x + w, y + h),             (26, 28, 40), -1)
    cv2.rectangle(img, (x, y),   (x + w - 1, y + h - 1),     _HUD_EDGE, 1, cv2.LINE_AA)
    tx = x + 9
    if accent is not None:
        cv2.rectangle(img, (x + 3, y + 4), (x + 6, y + h - 4), accent, -1)
        tx = x + 12
    _px(img, text, tx, y + int(h * 0.70), sc, fg, 1)
    return x + w

def _vbar(img, x, y, bw, bh, fill, fc):
    """Vertical fill bar (throttle/brake). Tick marks on the right edge."""
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (26, 28, 40), -1)
    fh = int(bh * max(0.0, min(1.0, fill)))
    if fh > 0:
        cv2.rectangle(img, (x, y + bh - fh), (x + bw, y + bh), fc, -1)
    cv2.rectangle(img, (x, y), (x + bw - 1, y + bh - 1), _HUD_EDGE, 1)
    for k in range(1, 4):
        ty = y + bh * k // 4
        cv2.line(img, (x + bw - 3, ty), (x + bw - 1, ty), (95, 100, 125), 1)

def _arc_speed(img, cx, cy, r, spd):
    """180° gradient arc: green < 70 km/h, cyan < 130, red above."""
    for deg in range(0, 181, 2):
        rad = math.radians(deg)
        v   = deg / 180.0 * 220.0
        col = (100, 220, 120) if v < 70 else ((60, 180, 255) if v < 130 else (60, 70, 235))
        x1 = int(cx + (r - 5) * math.cos(math.pi - rad))
        y1 = int(cy - (r - 5) * math.sin(math.pi - rad))
        x2 = int(cx + r       * math.cos(math.pi - rad))
        y2 = int(cy - r       * math.sin(math.pi - rad))
        cv2.line(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
    # Needle
    nr = math.radians(min(max(spd, 0) / 220.0, 1.0) * 180)
    nx = int(cx + (r - 8) * math.cos(math.pi - nr))
    ny = int(cy - (r - 8) * math.sin(math.pi - nr))
    cv2.line(img, (cx, cy), (nx, ny), _HUD_TX1, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, _HUD_CAM, -1, cv2.LINE_AA)

def _dial(img, cx, cy, r, steer, lkas_on, suggest=None, suggest_live=False):
    """
    Steering dial with optional ghost suggestion needle.
      steer        : primary needle value in [-1..1]  (driver input or applied LKAS)
      lkas_on      : True → primary drawn in green, False → drawn in manual-yellow
      suggest      : recommendation in [-1..1]; if set AND lkas_on=False AND
                     suggest_live=True, draw a cyan ghost needle showing where
                     the Stanley controller WOULD steer right now
      suggest_live : False = lane not detected, don't render the ghost
    """
    cv2.circle(img, (cx, cy), r,     (26, 28, 40), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r,     _HUD_EDGE, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r - 4, (42, 45, 62), 1, cv2.LINE_AA)
    # Tick marks at −90, −60, −30, 0, +30, +60, +90
    for frac in (-1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0):
        ar = math.radians(frac * 90)
        x1 = cx + int((r - 6) * math.sin(ar))
        y1 = cy - int((r - 6) * math.cos(ar))
        x2 = cx + int((r - 1) * math.sin(ar))
        y2 = cy - int((r - 1) * math.cos(ar))
        tick_col = _HUD_TX1 if abs(frac) < 0.01 else (95, 100, 125)
        cv2.line(img, (x1, y1), (x2, y2), tick_col, 1, cv2.LINE_AA)
    # Ghost "suggestion" needle — cyan, slightly thinner
    if (not lkas_on) and (suggest is not None) and suggest_live:
        ar_s = math.radians(float(np.clip(suggest, -1, 1)) * 90)
        tip_s = (cx + int((r - 9) * math.sin(ar_s)),
                 cy - int((r - 9) * math.cos(ar_s)))
        cv2.line(img, (cx, cy), tip_s, (110, 210, 240), 2, cv2.LINE_AA)
    # Primary needle
    ar  = math.radians(float(np.clip(steer, -1, 1)) * 90)
    col = _HUD_G if lkas_on else _HUD_Y
    tip = (cx + int((r - 6) * math.sin(ar)),
           cy - int((r - 6) * math.cos(ar)))
    cv2.line(img, (cx, cy), tip, col, 3, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 4, (10, 10, 14), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 4, col, 1, cv2.LINE_AA)


def draw_hud(frame, speed_kmh, cte_m, steer_cmd, alert_level, alert_msg,
             drive_mode, trans, sensitivity, notification, lane_width_m,
             thr_val, brk_val, cam_name, volume, lane_ok, dbg_label,
             curve_radius, suggest_cmd=None, suggest_deg=None, detector_tag="CV",
             ctrl_mode="PID", tune_state=None):
    h, w = frame.shape[:2]
    M = 10  # outer margin

    # ── 1. TOP CHIP BAR ───────────────────────────────────────────────
    bar_h = 32
    _glass(frame, M, M, w - M, M + bar_h, alpha=0.78)

    cx = M + 8
    cy = M + 3
    ch = bar_h - 6

    fr_txt = "REV" if trans.reverse else "FWD"
    fr_acc = _HUD_R if trans.reverse else _HUD_G
    cx = _chip(frame, cx, cy, 56, ch, fr_txt, accent=fr_acc) + 6

    g_num = "R" if trans.reverse else str(trans.gear)
    g_mode = "MAN" if trans.manual else "AUT"
    g_acc  = _HUD_Y if trans.manual else _HUD_G
    cx = _chip(frame, cx, cy, 76, ch, f"{g_mode} {g_num}", accent=g_acc) + 6

    if drive_mode == 2:
        lkas_txt, lkas_acc, lkas_fg = "AUTO", _HUD_G, _HUD_TX1
    elif drive_mode == 1:
        lkas_txt, lkas_acc, lkas_fg = "GUARDIAN", _HUD_O, _HUD_TX1
    else:
        lkas_txt, lkas_acc, lkas_fg = "MANUAL", (60, 64, 84), _HUD_TX2

    cx = _chip(frame, cx, cy, 94, ch, lkas_txt, fg=lkas_fg, accent=lkas_acc) + 6

    det_acc = _HUD_Y if detector_tag == "CLR" else _HUD_G
    cx = _chip(frame, cx, cy, 68, ch, f"DET {detector_tag}", accent=det_acc) + 6

    # Controller mode chip — green=PID, yellow=STANLEY, magenta=NMPC,
    # orange=guardian blend, slate=manual.
    if ctrl_mode == "PID":
        cm_acc, cm_fg = _HUD_G, _HUD_TX1
    elif ctrl_mode == "STANLEY":
        cm_acc, cm_fg = _HUD_Y, _HUD_TX1
    elif ctrl_mode == "NMPC":
        cm_acc, cm_fg = (190, 90, 230), _HUD_TX1   # magenta — stands out
    elif ctrl_mode.startswith("GRD"):
        cm_acc, cm_fg = _HUD_O, _HUD_TX1
    elif ctrl_mode == "MANUAL":
        cm_acc, cm_fg = (60, 64, 84), _HUD_TX2
    else:
        cm_acc, cm_fg = _HUD_Y, _HUD_TX1
    cx = _chip(frame, cx, cy, 90, ch, f"CTL {ctrl_mode[:7]}", fg=cm_fg, accent=cm_acc) + 6

    if tune_state and tune_state.get("active"):
        phase = str(tune_state.get("phase", "LEARN"))
        if phase == "LEARN":
            tune_txt, tune_acc = "TUNE LEARN", (60, 180, 235)
        elif phase == "APPLY":
            tune_txt, tune_acc = "TUNE APPLY", (120, 215, 130)
        else:
            tune_txt, tune_acc = "TUNE VERIFY", _HUD_Y
        cx = _chip(frame, cx, cy, 116, ch, tune_txt, fg=_HUD_TX1, accent=tune_acc) + 6

    # Camera chip — trimmed if too long
    cam_lbl = cam_name if len(cam_name) <= 10 else cam_name[:9] + "…"
    cx = _chip(frame, cx, cy, 124, ch, f"CAM {cam_lbl}",
               fg=_HUD_CAM, accent=_HUD_CAM) + 6

    # Right side of chip bar: VOL + optional DBG
    rx = w - M - 10
    vol_txt = f"VOL {int(volume * 100)}%"
    _px_r(frame, vol_txt, rx, M + 22, 0.34, _HUD_TX2, 1)
    (vw, _), _ = cv2.getTextSize(vol_txt, cv2.FONT_HERSHEY_DUPLEX, 0.34, 1)
    rx -= (vw + 14)
    if dbg_label != "OFF":
        d_txt = f"DBG {dbg_label}"
        _px_r(frame, d_txt, rx, M + 22, 0.34, (180, 130, 255), 1)

    # Curvature Readout (Right-aligned, directly below Volume)
    if lane_ok and curve_radius < 3000:
        _px_r(frame, f"RAD {int(curve_radius)}m", w - M - 10, M + 44, 0.34, _HUD_Y, 1)
    elif lane_ok:
        _px_r(frame, "STRAIGHT", w - M - 10, M + 44, 0.34, _HUD_TX2, 1)

    # ── 2. CTE METER (prominent, under chip bar) ──────────────────────
    mw = min(440, w - 2 * (M + 20))
    mh = 28
    mx = (w - mw) // 2
    my = M + bar_h + 14

    _glass(frame, mx - 12, my - 20, mx + mw + 12, my + mh + 10, alpha=0.76)
    _px_c(frame, "LANE POSITION", mx + mw // 2, my - 6, 0.34, _HUD_TX2, 1)

    half = mw // 2
    lane_half = max(lane_width_m / 2.0, 0.5)

    cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (22, 24, 34), -1)
    # Safety zones (thin strip along the bottom)
    zone_g = int(half * 0.30)
    zone_y = int(half * 0.70)
    strip_y1, strip_y2 = my + mh - 4, my + mh - 1
    cv2.rectangle(frame, (mx + half - zone_g, strip_y1),
                          (mx + half + zone_g, strip_y2), (100, 200, 120), -1)
    cv2.rectangle(frame, (mx + half - zone_y, strip_y1),
                          (mx + half - zone_g, strip_y2), (40, 170, 220), -1)
    cv2.rectangle(frame, (mx + half + zone_g, strip_y1),
                          (mx + half + zone_y, strip_y2), (40, 170, 220), -1)
    cv2.rectangle(frame, (mx,                 strip_y1),
                          (mx + half - zone_y, strip_y2), (60, 70, 230), -1)
    cv2.rectangle(frame, (mx + half + zone_y, strip_y1),
                          (mx + mw,           strip_y2), (60, 70, 230), -1)

    if lane_ok:
        fill_px = int(half * min(abs(cte_m) / lane_half, 1.0))
        bar_col = _HUD_R if alert_level == "CRITICAL" else \
                  (_HUD_O if alert_level == "WARNING" else _HUD_G)
        if cte_m > 0:
            cv2.rectangle(frame, (mx + half - fill_px, my + 6),
                                  (mx + half,           my + mh - 6), bar_col, -1)
        else:
            cv2.rectangle(frame, (mx + half,            my + 6),
                                  (mx + half + fill_px, my + mh - 6), bar_col, -1)

    cv2.line(frame, (mx + half, my + 2), (mx + half, my + mh - 2),
             _HUD_TX1, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (mx, my), (mx + mw - 1, my + mh - 1),
                  _HUD_EDGE, 1, cv2.LINE_AA)
    _px(frame,   "L", mx + 4,      my + mh - 9, 0.32, _HUD_TX2, 1)
    _px_r(frame, "R", mx + mw - 4, my + mh - 9, 0.32, _HUD_TX2, 1)

    if lane_ok:
        side = "<L" if cte_m >= 0 else "R>"
        _px_c(frame, f"{abs(cte_m):.2f} m   {side}", mx + mw // 2,
              my + mh // 2 + 4, 0.42, _HUD_TX1, 1)
    else:
        _px_c(frame, "NO LANE LOCK", mx + mw // 2,
              my + mh // 2 + 4, 0.42, _HUD_TX2, 1)

    # ── 3. ALERT BANNER (below the CTE meter, conditional) ───────────
    if alert_level in ("WARNING", "CRITICAL"):
        ay1 = my + mh + 14
        ay2 = ay1 + 30
        ac  = (40, 165, 255) if alert_level == "WARNING" else (50, 60, 230)
        sub = frame[ay1:ay2, M:w - M]
        bg  = np.full_like(sub, ac)
        cv2.addWeighted(bg, 0.66, sub, 0.34, 0, sub)
        frame[ay1:ay2, M:w - M] = sub
        cv2.rectangle(frame, (M, ay1), (w - M - 1, ay2 - 1),
                      _HUD_TX1, 1, cv2.LINE_AA)
        _px_c(frame, alert_msg, w // 2, ay1 + 20, 0.48, (10, 12, 20), 2)

    # ── 4. BOTTOM-LEFT — SPEED + GEAR cluster ────────────────────────
    BW, BH = 184, 114
    lx1 = M
    ly1 = h - BH - M
    _glass(frame, lx1, ly1, lx1 + BW, ly1 + BH)

    # Speed arc + digital readout
    sc_cx = lx1 + 58
    sc_cy = ly1 + 66
    _arc_speed(frame, sc_cx, sc_cy, 48, speed_kmh)
    _px_c(frame, f"{int(speed_kmh)}", sc_cx, sc_cy + 4,  0.78, _HUD_TX1, 2)
    _px_c(frame, "km/h",              sc_cx, sc_cy + 20, 0.30, _HUD_TX2, 1)

    # Gear block
    gx1 = lx1 + 116
    gy1 = ly1 + 10
    gx2 = lx1 + BW - 8
    gy2 = ly1 + BH - 10
    cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (24, 26, 38), -1)
    cv2.rectangle(frame, (gx1, gy1), (gx2 - 1, gy2 - 1), _HUD_EDGE, 1, cv2.LINE_AA)
    g_str = "R" if trans.reverse else str(trans.gear)
    g_col = _HUD_R if trans.reverse else (_HUD_Y if trans.manual else _HUD_G)
    gcx = (gx1 + gx2) // 2
    _px_c(frame, g_str, gcx, gy1 + 50, 1.30, g_col, 2)
    _px_c(frame, "MAN" if trans.manual else "AUT", gcx, gy1 + 66, 0.32, _HUD_TX2, 1)
    lo, hi = GEAR_LIMITS.get(trans.gear, (0, 999))
    _px_c(frame, f"{lo}-{hi}", gcx, gy1 + 82, 0.28, _HUD_TX2, 1)

    # ── 5. BOTTOM-RIGHT — T/B bars + dial + suggest ──────────────────
    rx1 = w - BW - M
    ry1 = h - BH - M
    _glass(frame, rx1, ry1, rx1 + BW, ry1 + BH)

    # Throttle + brake bars on the left of the panel
    bw2, bh2, gap = 18, 78, 6
    tbx = rx1 + 12
    tby = ry1 + 20
    _px_c(frame, "T", tbx + bw2 // 2,                ry1 + 14,
          0.32, (120, 220, 140), 1)
    _px_c(frame, "B", tbx + bw2 + gap + bw2 // 2,    ry1 + 14,
          0.32, (120, 150, 240), 1)
    _vbar(frame, tbx,                tby, bw2, bh2, thr_val, (100, 215, 130))
    _vbar(frame, tbx + bw2 + gap,    tby, bw2, bh2, brk_val, (70, 90, 235))
    _px_c(frame, f"{int(thr_val * 100)}", tbx + bw2 // 2,
          ry1 + BH - 6, 0.30, (140, 220, 155), 1)
    _px_c(frame, f"{int(brk_val * 100)}", tbx + bw2 + gap + bw2 // 2,
          ry1 + BH - 6, 0.30, (150, 170, 240), 1)

    # Steering dial on the right of the panel
    dial_r = 40
    dcx = rx1 + BW - dial_r - 12
    dcy = ry1 + 58
    _dial(frame, dcx, dcy, dial_r, steer_cmd, (drive_mode == 2),
          suggest=suggest_cmd,
          suggest_live=(lane_ok and suggest_cmd is not None))

    # Degree readout under the dial (MAX_STEER ≈ 14° ≈ 0.25 rad)
    deg_val = int(round(abs(steer_cmd) * math.degrees(MAX_STEER_RAD)))
    # # Curvature Readout
    # if lane_ok and curve_radius < 3000:
    #     _px_c(frame, f"RAD {int(curve_radius)}m", dcx, ry1 + 14, 0.34, _HUD_Y, 1)
    # elif lane_ok:
    #     _px_c(frame, "STRAIGHT", dcx, ry1 + 14, 0.34, _HUD_TX2, 1)
    deg_sign = "<" if steer_cmd > 0 else (">" if steer_cmd < 0 else "·")
    _px_c(frame, f"{deg_sign}{deg_val}°", dcx, ry1 + BH - 20,
          0.38, _HUD_TX1, 1)

    # Suggestion hint above the dial (only manual/guardian + live lane + nontrivial)
    if (drive_mode != 2) and lane_ok and suggest_deg is not None and abs(suggest_deg) >= 1.0:
        arrow = ">" if suggest_deg > 0 else "<"   # positive = steer RIGHT (CARLA convention)
        _px_c(frame, f"SUG {arrow}{abs(suggest_deg):.0f}°",
              dcx, ry1 + 14, 0.34, (110, 210, 240), 1)

    # Sensitivity micro-bar under the dial
    sbw = 52
    sbx = dcx - sbw // 2
    sby = ry1 + BH - 9
    cv2.rectangle(frame, (sbx, sby - 4), (sbx + sbw, sby), (30, 32, 45), -1)
    sf = int(sbw * (sensitivity - SENS_MIN) / (SENS_MAX - SENS_MIN))
    scol = (_HUD_G if sensitivity >= 0.7 else
           (_HUD_O if sensitivity >= 0.4 else _HUD_R))
    if sf > 0:
        cv2.rectangle(frame, (sbx, sby - 4), (sbx + sf, sby), scol, -1)
    cv2.rectangle(frame, (sbx, sby - 4), (sbx + sbw, sby), _HUD_EDGE, 1)
    if tune_state and tune_state.get("active"):
        phase = str(tune_state.get("phase", "LEARN"))
        if phase == "LEARN":
            tune_acc, phase_txt = (60, 180, 235), "LEARNING"
        elif phase == "APPLY":
            tune_acc, phase_txt = (120, 215, 130), "APPLYING"
        else:
            tune_acc, phase_txt = _HUD_Y, "VERIFYING"

        if phase == "LEARN" and tune_state.get("stable_count", 0) == 0:
            lower_label = f"WINDOW {int(tune_state.get('window_progress', 0.0) * 100):02d}%"
            lower_fill = float(tune_state.get("window_progress", 0.0))
        else:
            lower_label = (f"STABLE {tune_state.get('stable_count', 0)}/"
                           f"{tune_state.get('stable_target', 0)}")
            lower_fill = float(tune_state.get("stable_progress", 0.0))

        tw, th = 252, 88
        tx1 = w - tw - M
        ty1 = ry1 - th - 10
        _glass(frame, tx1, ty1, tx1 + tw, ty1 + th, alpha=0.84)
        cv2.rectangle(frame, (tx1, ty1), (tx1 + tw - 1, ty1 + th - 1),
                      _HUD_EDGE, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (tx1 + 2, ty1 + 2), (tx1 + tw - 3, ty1 + 5), tune_acc, -1)

        _px(frame, "AUTO-TUNE", tx1 + 12, ty1 + 20, 0.36, _HUD_TX1, 1)
        _px_r(frame, phase_txt, tx1 + tw - 12, ty1 + 20, 0.34, tune_acc, 1)

        _px(frame,
            f"DRIVER {tune_state.get('sample_count', 0)}/{tune_state.get('sample_target', 0)}",
            tx1 + 12, ty1 + 38, 0.30, _HUD_TX2, 1)
        _px(frame, lower_label, tx1 + 12, ty1 + 62, 0.30, _HUD_TX2, 1)

        bar_x1 = tx1 + 114
        bar_x2 = tx1 + tw - 12
        bars = [
            (ty1 + 30, float(tune_state.get("sample_progress", 0.0)), (70, 165, 235)),
            (ty1 + 54, lower_fill, tune_acc),
        ]
        for by, fill_ratio, bar_col in bars:
            cv2.rectangle(frame, (bar_x1, by), (bar_x2, by + 8), (28, 30, 42), -1)
            fill_w = int((bar_x2 - bar_x1) * float(np.clip(fill_ratio, 0.0, 1.0)))
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x1, by), (bar_x1 + fill_w, by + 8), bar_col, -1)
            cv2.rectangle(frame, (bar_x1, by), (bar_x2, by + 8), _HUD_EDGE, 1, cv2.LINE_AA)

        gains_txt = (f"Kp {tune_state.get('kp', 0.0):.3f}  "
                     f"Ki {tune_state.get('ki', 0.0):.4f}  "
                     f"Kd {tune_state.get('kd', 0.0):.3f}  "
                     f"Kh {tune_state.get('kh', 0.0):.2f}")
        _px(frame, gains_txt, tx1 + 12, ty1 + th - 8, 0.26, _HUD_TX2, 1)

    # ── 6. CENTRE NOTIFICATION POPUP ─────────────────────────────────
    if notification:
        font = cv2.FONT_HERSHEY_DUPLEX
        (tw, thx), _ = cv2.getTextSize(notification, font, 0.80, 2)
        px = w // 2 - tw // 2
        py = h // 2 - 20
        _glass(frame, px - 18, py - thx - 12, px + tw + 18, py + 14, alpha=0.86)
        cv2.putText(frame, notification, (px, py), font,
                    0.80, _HUD_CAM, 2, cv2.LINE_AA)


# NOTE: The right (driving) window is intentionally kept clean — no HUD,
# no badges, no text. All telemetry lives in the hood-detection window so
# the driver gets an unobstructed cockpit view.


# ════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ════════════════════════════════════════════════════════════════════════════
class CarlaLaneAssist:

    def __init__(self):
        pygame.init(); pygame.joystick.init()
        if pygame.joystick.get_count() > 0:
            js = pygame.joystick.Joystick(0); js.init()
            print(f"Wheel: {js.get_name()}")
            self.wheel = WheelController(js)
            self._input_mode = 'wheel'
        else:
            print("No wheel/joystick detected — falling back to KEYBOARD control.")
            print("  Drive : Arrow keys  (UP=throttle  DOWN=brake  LEFT/RIGHT=steer)")
            print("  Space : handbrake    |  L : LKAS toggle")
            print("  M     : manual/auto  |  X : reverse/drive")
            print("  , / . : gear - / +   |  N : n-back match")
            print("  B     : respawn      |  F : sound toggle")
            print("  (H = HUD, C = drive cam, D = debug — handled by OpenCV window)")
            self.wheel = KeyboardController()
            self._input_mode = 'keyboard'
        self.trans  = TransmissionState()
        self.sensitivity = SENS_DEFAULT
        self.client=self.world=self.vehicle=self.camera=None
        self.running=True

        # ── LOAD SAVED PID GAINS (Absolute Path) ──
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roi_config_hood.py')
        # Defaults match DualController/PIDController highway-tuned gains.
        # The previous fallback (0.10/0.001/0.40/0.50) was so weak that at
        # 25 m/s the P contribution for a 0.3 m offset was ~0.016 — the car
        # could not centre itself at speed regardless of speed scheduling.
        kp, ki, kd, kh = 0.50, 0.003, 0.60, 0.90 # Default fallbacks
        
        if os.path.exists(config_path):
            ns = {}
            try:
                with open(config_path) as f:
                    exec(f.read(), ns)
                kp = ns.get('PID_KP', kp)
                ki = ns.get('PID_KI', ki)
                kd = ns.get('PID_KD', kd)
                kh = ns.get('PID_KH', kh)
                print(f"[Main] Loaded gains: Kp={kp:.3f} Ki={ki:.4f} Kd={kd:.3f} Kh={kh:.2f}")
            except Exception as e:
                print(f"[Main] Error loading PID gains: {e}")

        self.controller = DualController(kp=kp, ki=ki, kd=kd, k_heading=kh)

        self.drive_mode = 0
        self._hud_on = True

        # Detection camera always fixed — never changes
        # Mode cycle: 0=CV, 1=CLRNet, 2=Noisy CLRNet
        self._detector_mode = 1 if (USE_CLRNET_DEFAULT and _CLRNET_AVAILABLE) else 0
        self.detector       = self._build_detector(self._detector_mode)
        self._tuner     = None   # LiveTuner instance, created on demand
        self._tuner_on  = False
        self._drive_view = 0   # index into DRIVE_VIEWS for right panel
        self._detect_frame = None   # latest hood-cam frame for left panel
        self._drive_frame  = None   # latest driving-cam frame for right panel
        self.alerter    = LaneDeviationAlert()

        self._debug_idx=0
        self._show_trajectory=False   # G key toggle — blue dotted arc
        self._debug_window_on = False  # Y key toggle
        self._show_inferred   = True     # I key toggles yellow inferred lines

        pygame.mixer.init(frequency=22050,size=-16,channels=2,buffer=512)

        t=np.linspace(0,0.15,int(22050*0.15),False)
        w2=(np.sin(2*np.pi*880*t)*0.4*32767).astype(np.int16)
        self._snd_warn=pygame.sndarray.make_sound(np.column_stack([w2,w2]))
        t2=np.linspace(0,0.4,int(22050*0.4),False)
        cr=(np.sin(2*np.pi*440*t2)*0.8*32767).astype(np.int16)
        self._snd_critical=pygame.sndarray.make_sound(np.column_stack([cr,cr]))
        # Lane-lock-lost: a distinctive descending three-tone chirp so the
        # driver can tell it apart from the warn / critical beeps.
        t3=np.linspace(0,0.25,int(22050*0.25),False)
        ll_parts=[]
        for f in (1046, 784, 523):   # C6 → G5 → C5
            seg=(np.sin(2*np.pi*f*t3)*0.7*32767).astype(np.int16)
            ll_parts.append(seg)
        ll=np.concatenate(ll_parts)
        self._snd_lock_lost=pygame.sndarray.make_sound(np.column_stack([ll,ll]))
        self._alert_ch=pygame.mixer.Channel(0)
        self._snd_on=True; self._last_beep=0.0
        self._volume=0.7; self._prev_hat_y=0

        self._frame=None; self._frame_lock=threading.Lock()
        self._notif=""; self._notif_timer=0.0

        # Manual PID tune mode — toggled with U. While active, a small HUD
        # panel shows live gains and the number keys adjust them.
        self._pid_tune_on = False

        # ── BUG FIX: Removed local 'import os;' to prevent UnboundLocalError ──
        os.makedirs('data',exist_ok=True)
        self._log=open(LOG_PATH,'w')
        self._log.write("t,speed_kmh,cte_m,steer,gear,lkas,alert,cam\n")
        self.diag_logger = DiagnosticLogger('data/diagnostic_log.csv')
        # ── STARTUP SETTINGS SUMMARY ──
        print("\n" + "═"*60)
        print("  LANE ASSIST STARTUP SETTINGS")
        print("─"*60)
        print(f"  PID GAINS      : Kp={kp:.3f}  Ki={ki:.4f}  Kd={kd:.3f}  Kh={kh:.2f}")
        print(f"  DETECTOR MODE  : {['CV', 'CLRNET', 'NOISY CLR'][self._detector_mode]}")
        if _CLRNET_AVAILABLE and hasattr(self.detector, 'conf_threshold'):
            print(f"  CLR CONF THRESH: {self.detector.conf_threshold:.3f}")
        print(f"  INPUT DEVICE   : {self._input_mode.upper()}")
        print(f"  AUDIO FEEDBACK : {'ENABLED' if self._snd_on else 'DISABLED'}")
        print(f"  VOLUME         : {int(self._volume*100)}%")
        print(f"  SENSITIVITY    : {self.sensitivity:.2f}")
        print("═"*60 + "\n")

    def connect(self):
        print("Connecting...")
        self.client=carla.Client(CARLA_HOST,CARLA_PORT)
        self.client.set_timeout(CARLA_TIMEOUT)
        self.world=self.client.get_world()
        print(f"Connected — {self.world.get_map().name}")
        s=self.world.get_settings()
        s.synchronous_mode=False; s.fixed_delta_seconds=0.0
        self.world.apply_settings(s)
        # ── Weather: ZERO sun glare / reflections ──────────────────────
        # sun_altitude_angle=45 = mid-angle, evenly lights road with no glare
        # cloudiness=80 = mostly overcast, soft diffuse light, no harsh shadows
        # wetness=0 = dry road surface, no mirror reflections
        self.world.set_weather(carla.WeatherParameters(
            cloudiness=80.0,
            precipitation=0.0,
            precipitation_deposits=0.0,
            wind_intensity=0.0,
            sun_azimuth_angle=0.0,
            sun_altitude_angle=45.0,   # mid-angle sun — even road lighting, zero glare
            fog_density=0.0,
            fog_distance=0.0,
            wetness=0.0,
            fog_falloff=0.0,
            scattering_intensity=0.0,
            mie_scattering_scale=0.0,
            rayleigh_scattering_scale=0.0331,
        ))
        print("Weather set — even lighting, no glare, no reflections.")

    def find_vehicle(self):
        actors=self.world.get_actors().filter('vehicle.*')
        if not len(actors): raise RuntimeError("No vehicle. Run carla_spawn.py first.")
        self.vehicle=actors[0]
        print(f"Vehicle: {self.vehicle.type_id}")
        for _ in range(20):
            self.vehicle.apply_control(carla.VehicleControl(
                throttle=0,brake=0,steer=0,hand_brake=False,reverse=False))
        time.sleep(0.3)
    
    def _save_pid_gains(self, kp=None, ki=None, kd=None):
        """Writes current PID gains to roi_config_hood.py with deep logging."""
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roi_config_hood.py')
        pid = self.controller.pid
        
        # Grab values either from the tuner callback or the active controller
        new_kp = kp if kp is not None else pid.kp
        new_ki = ki if ki is not None else pid.ki
        new_kd = kd if kd is not None else pid.kd
        new_kh = pid.k_heading
        
        print("\n" + "="*50)
        print(f"[SAVE TRIGGERED] Attempting to write gains...")
        print(f" -> Target File: {path}")
        print(f" -> New Gains:   Kp={new_kp:.5f}, Ki={new_ki:.5f}, Kd={new_kd:.5f}")
        
        vals = {
            'PID_KP': new_kp,
            'PID_KI': new_ki,
            'PID_KD': new_kd,
            'PID_KH': new_kh
        }
        
        content = ""
        if os.path.exists(path):
            with open(path, 'r') as f:
                content = f.read()
        
        for key, val in vals.items():
            pattern = rf'^{key}\s*=.*$'
            replacement = f'{key} = {val:.6f}'
            if re.search(pattern, content, re.MULTILINE):
                content = re.sub(pattern, replacement, content, flags=re.MULTILINE)
            else:
                content += f"\n{replacement}"
        
        try:
            with open(path, 'w') as f:
                f.write(content.strip() + "\n")
            print("[SUCCESS] File successfully updated on disk!")
            self._notif = (f"SAVED  Kp={new_kp:.3f} Ki={new_ki:.4f} "
                           f"Kd={new_kd:.3f} Kh={new_kh:.2f}")
        except Exception as e:
            print(f"[ERROR] Windows blocked the file write: {e}")
            self._notif = f"SAVE FAILED: {e}"
        print("="*50 + "\n")
        self._notif_timer = time.time() + 3.0

    def attach_camera(self):
        bp=self.world.get_blueprint_library().find("sensor.camera.rgb")
        for k,v in [("image_size_x",str(CAM_W)),("image_size_y",str(CAM_H)),
                    ("fov",str(CAM_FOV)),("motion_blur_intensity","0"),
                    ("enable_postprocess_effects","true"),("gamma","2.2"),
                    ("sensor_tick","0.033")]:
            bp.set_attribute(k,v)

        # Camera transforms:
        #   [0] DETECT     — windshield/roof junction, sees far ahead, no bonnet
        #   [1] DASHBOARD  — driving cam option
        #   [2] 3RD PERSON — driving cam option
        #   [3] BIRD EYE   — driving cam option
        # Camera placements are derived per-vehicle from its bounding box so
        # the hood cam never shows bonnet on a compact and never clips the
        # sky on a van/truck. See _auto_cam_tfs().
        self._cam_tfs = self._auto_cam_tfs(self.vehicle)
        print(f"[CAM] Auto-tuned for {self.vehicle.type_id}: "
              f"detect=x{self._cam_tfs[0].location.x:.2f} z{self._cam_tfs[0].location.z:.2f}")

        # Spawn TWO cameras simultaneously
        self.camera_detect = self.world.spawn_actor(
            bp, self._cam_tfs[DETECT_CAM_IDX], attach_to=self.vehicle)
        self.camera_drive  = self.world.spawn_actor(
            bp, self._cam_tfs[DRIVE_VIEWS[self._drive_view][1]], attach_to=self.vehicle)

        self.camera_detect.listen(self._on_detect_frame)
        self.camera_drive.listen(self._on_drive_frame)
        print("Cameras attached: hood (detect) + driving cam.")

    # ── Detector factory + runtime toggle ───────────────────────────────
    def _build_detector(self, mode):
        # mode: 0=CV, 1=CLRNet, 2=Noisy CLRNet
        from modules.detector import LaneDetector, NoisyDetector
        
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roi_config_hood.py')
        conf_thresh = 0.25
        if os.path.exists(config_path):
            ns = {}
            try:
                with open(config_path) as f: exec(f.read(), ns)
                conf_thresh = ns.get('CLR_CONF_THRESH', 0.25)
            except: pass

        if mode == 0:
            print("[Detector] Classical CV LaneDetector — tuned for CARLA hood cam.")
            return LaneDetector(CAM_WIDTH, CAM_HEIGHT, cam_mode='hood')
        
        if not _CLRNET_AVAILABLE:
            print("[Detector] CLRNet N/A - fallback to CV")
            return LaneDetector(CAM_WIDTH, CAM_HEIGHT, cam_mode='hood')

        print(f"[Detector] CLRNet (PyTorch) — CULane weights. Noisy={mode==2} conf={conf_thresh:.3f}")
        base = CLRNetDetector(
            CLRNET_CONFIG, CLRNET_CKPT,
            device='cuda',
            img_width=CAM_WIDTH, img_height=CAM_HEIGHT,
            cam_mode='hood',
            conf_threshold=conf_thresh)
        
        if mode == 2:
            return NoisyDetector(base, noise_sigma=12.0, brightness_var=25)
        return base

    def _toggle_detector(self):
        self._detector_mode = (self._detector_mode + 1) % 3
        if self._detector_mode >= 1 and not _CLRNET_AVAILABLE:
            self._detector_mode = 0
            self._notif = "CLRNet N/A"; self._notif_timer = time.time()+1.5
            return
            
        try:
            self.detector = self._build_detector(self._detector_mode)
            self.controller.reset()
            self._debug_idx = 0
            labels = ["CV", "CLRNET", "NOISY CLR"]
            label = labels[self._detector_mode]
            self._notif = f"DETECTOR: {label}"
            self._notif_timer = time.time()+1.8
        except Exception as e:
            print(f"[Detector] Swap failed ({e}) — falling back.")
            self._detector_mode = 0
            self.detector    = self._build_detector(0)

    # ── Per-vehicle camera placement (uses bounding box) ────────────────
    def _auto_cam_tfs(self, vehicle):
        """
        Build the 4 camera transforms based on the vehicle's bounding box:
          detect   — windshield top, looking forward, slight pitch-down
          dashboard— just behind the windshield, level
          3rd-prsn — chase cam, scaled to vehicle length
          bird-eye — straight down, altitude scaled
        Works for everything from a cooper to a firetruck.
        """
        try:
            ext = vehicle.bounding_box.extent     # half-sizes (x=len/2, y=wid/2, z=hgt/2)
        except Exception:
            ext = type('X', (), dict(x=2.4, y=1.0, z=0.75))()  # sedan defaults

        # Clamp to sane ranges so broken BBs don't fly the cam off
        ex = max(0.8, min(6.0, float(ext.x)))
        ez = max(0.4, min(2.5, float(ext.z)))

        # Hood cam: ~45% from pivot toward the nose, ~1.9× top-half height
        detect_x = ex * 0.45
        detect_z = ez * 1.90
        # Dashboard: shortly behind the windshield top, slightly offset left
        dash_x   = ex * 0.15
        dash_y   = -0.30
        dash_z   = ez * 1.65
        # 3rd person: chase cam, pull further back and elevate significantly
        third_x  = -ex * 3.8
        third_z  = ez * 4.5
        # Bird eye: altitude grows with vehicle size
        bird_z   = max(10.0, ez * 9.0)

        return [
            carla.Transform(carla.Location(x=detect_x, y=0.0,    z=detect_z),
                            carla.Rotation(pitch=-5.0)),
            carla.Transform(carla.Location(x=dash_x,   y=dash_y, z=dash_z),
                            carla.Rotation(pitch=-2.0)),
            carla.Transform(carla.Location(x=third_x,  y=0.0,    z=third_z),
                            carla.Rotation(pitch=-20.0)),  # <- Increased downward pitch
            carla.Transform(carla.Location(x=0.0,      y=0.0,    z=bird_z),
                            carla.Rotation(pitch=-90.0)),
        ]

    def _on_detect_frame(self, image):
        arr = np.frombuffer(image.raw_data, np.uint8).reshape((image.height, image.width, 4))
        with self._frame_lock:
            self._detect_frame = arr[:, :, :3].copy()

    def _on_drive_frame(self, image):
        arr = np.frombuffer(image.raw_data, np.uint8).reshape((image.height, image.width, 4))
        with self._frame_lock:
            self._drive_frame = arr[:, :, :3].copy()

    def _on_frame(self, image):
        """Legacy fallback — routes to detect frame."""
        self._on_detect_frame(image)

    def _cycle_drive_cam(self):
        """Cycle the RIGHT panel driving camera."""
        self._drive_view = (self._drive_view + 1) % len(DRIVE_VIEWS)
        lbl, tf_idx = DRIVE_VIEWS[self._drive_view]
        self.camera_drive.set_transform(self._cam_tfs[tf_idx])
        self._notif = f"CAM: {lbl}"; self._notif_timer = time.time() + 1.5
        print(f"[CAM] Drive cam → {lbl}")

    def run(self):
        cv2.namedWindow(WIN_DETECT, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_DETECT, CAM_W, CAM_H)
        cv2.namedWindow(WIN_DRIVE,  cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_DRIVE,  CAM_W, CAM_H)
        cv2.namedWindow(WIN_DEBUG,  cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_DEBUG,  CAM_W, CAM_H)
        # Place side by side on first launch (user can drag afterwards)
        try:
            cv2.moveWindow(WIN_DETECT, 40,             60)
            cv2.moveWindow(WIN_DRIVE,  40 + CAM_W + 24, 60)
            cv2.moveWindow(WIN_DEBUG,  40 + 2*(CAM_W + 24), 60)
        except Exception:
            pass
        # Initially hide debug window
        try: cv2.setWindowProperty(WIN_DEBUG, cv2.WND_PROP_VISIBLE, 0)
        except: pass

        import os; os.makedirs("debug_snap", exist_ok=True)
        print(f"Running!  Two windows: {CAM_W}x{CAM_H} each")
        print("  HOOD (DETECTION) — always fixed, lane overlays + HUD + PiP")
        print("  DRIVING VIEW     — driver's selected camera, clean (no overlays)")
        print("  DEBUG VIEW       — full-screen debug (independent, toggle with Y)")
        print()
        print("┌─────────────────────────────────────────────────────────────────────┐")
        print("│                       CONTROL REFERENCE                             │")
        print("├─────────────────────────────────────────────────────────────────────┤")
        print("│ KEYBOARD                                                            │")
        print("│   Q         Quit                                                    │")
        print("│   G         Toggle steering trajectory forecast (blue dotted arc)   │")
        print("│   Y         Toggle independent full-screen DEBUG window             │")
        print("│   H         Toggle HUD overlay                                      │")
        print("│   C         Cycle driving-view camera (hood→dash→3rd→bird)          │")
        print("│   V         Swap detector backend (CV ↔ CLRNet ↔ Noisy CLRNet)      │")
        print("│   D         Cycle debug overlay (NORMAL→COLOR→WARP→HIST→WIN)        │")
        print("│   1 2 3 4   Jump directly to a debug mode                           │")
        print("│   R         Reload ROI from roi_config_hood.py (CV detector only)   │")
        print("│   T         Open / close live ROI tuner                             │")
        print("│   A         Toggle adaptive PID autotune                            │")
        print("│   S         Save snapshot of all debug views to debug_snap/         │")
        print("│   P         Print pipeline stats (fits, lock, CTE, heading)         │")
        print("├─────────────────────────────────────────────────────────────────────┤")
        print("│ WHEEL BUTTONS (G29 / G27)                                           │")
        print("│   BTN  0    Cycle driving-view camera                               │")
        print("│   BTN  1    Handbrake (hold)                                        │")
        print("│   BTN  2    Auto / Manual transmission toggle                       │")
        print("│   BTN  3    Reverse toggle                                          │")
        print("│   BTN  4    Gear DOWN  (manual mode)                                │")
        print("│   BTN  5    Gear UP    (manual mode)                                │")
        print("│   BTN  6    Sound feedback ON / OFF                                 │")
        print("│   BTN  7    LKAS ON / OFF                                           │")
        print("│   BTN  8    HUD ON / OFF                                            │")
        print("│   BTN  9    N-back Match                                            │")
        print("│   BTN 10    Respawn vehicle to first spawn point                    │")
        print("├─────────────────────────────────────────────────────────────────────┤")
        print("│ HAT / D-PAD                                                         │")
        print("│   ↑ ↓       Volume up / down                                        │")
        print("│   ← →       Steering sensitivity − / +                              │")
        print("├─────────────────────────────────────────────────────────────────────┤")
        print("│ TUNER MODE (when T is active — keys are consumed by tuner)          │")
        print("│   Q W E R   Adjust ROI top-left  / top-right corners                │")
        print("│   A S D F   Adjust ROI bottom-left / bottom-right corners           │")
        print("│   1 2 3 4   Threshold tuning (L, Sobel, Sigma, Gate)                │")
        print("│   ( )       Adjust CLRNet confidence threshold                      │")
        print("│   SPACE     Save settings & reload detector                         │")
        print("│   ESC       Close tuner                                             │")
        print("└─────────────────────────────────────────────────────────────────────┘")
        print()
        clock=pygame.time.Clock()

        # Main loop at 60 Hz. Combined with DualController's internal
        # N_SUBSTEPS=4 bicycle-model substepping, the PID/Stanley/NMPC tick
        # at an effective ~240 Hz while the detector still runs once per
        # camera frame (throttled naturally by CLRNet inference time when it
        # falls behind). Bumping from 30→60 roughly halves the lateral
        # control latency; the substepping makes each controller step see a
        # fresher predicted state than the raw camera rate would allow.
        while self.running:
            clock.tick(60); pygame.event.pump()
            with self._frame_lock:
                detect_frame = self._detect_frame.copy() if self._detect_frame is not None else None
                drive_frame  = self._drive_frame.copy()  if self._drive_frame  is not None else None

            if detect_frame is None:
                blank_d = np.zeros((CAM_H, CAM_W, 3), np.uint8)
                cv2.putText(blank_d, "Waiting for hood cam...",
                            (CAM_W//2 - 140, CAM_H//2),
                            cv2.FONT_HERSHEY_DUPLEX, 0.7, _A, 1)
                cv2.imshow(WIN_DETECT, blank_d)
                blank_v = np.zeros((CAM_H, CAM_W, 3), np.uint8)
                cv2.putText(blank_v, "Waiting for driving cam...",
                            (CAM_W//2 - 160, CAM_H//2),
                            cv2.FONT_HERSHEY_DUPLEX, 0.7, _A, 1)
                cv2.imshow(WIN_DRIVE, blank_v)
                if cv2.waitKey(1)&0xFF==ord('q'): self.running=False
                continue

            try:
                t_loop_start = time.time()
                vel=self.vehicle.get_velocity()
                speed_kmh=3.6*math.sqrt(vel.x**2+vel.y**2+vel.z**2)
                drive_label = DRIVE_VIEWS[self._drive_view][0]

                # ── Lane detection — always on hood cam ──────────────────────
                left_fit=right_fit=None
                left_fit = right_fit = None
                # Save frame for standalone tuner (data/latest_frame.png)
                try:
                    import os; os.makedirs('data', exist_ok=True)
                    cv2.imwrite('data/latest_frame.png', detect_frame)
                except: pass

                t0 = time.time()
                if self.detector:
                    try: left_fit, right_fit, _ = self.detector.detect(detect_frame)
                    except Exception as e: print(f"[DETECT] {e}")
                t_detect = (time.time() - t0) * 1000.0

                lane_ok=(left_fit is not None and right_fit is not None)
                # ── LEFT panel: hood cam + lane overlays ─────────────────────
                left_panel = detect_frame.copy()
                if self.detector:
                    left_panel = self.detector.draw_lanes(
                        left_panel, left_fit, right_fit,
                        show_inferred=self._show_inferred)

                # Debug inset on left panel — read modes from the active
                # detector so CV vs CLRNet each show their own views.
                _modes = _det_modes(self.detector)
                self._debug_idx = self._debug_idx % len(_modes)
                dbg_label, dbg_mode = _modes[self._debug_idx]
                if dbg_mode is not None:
                    dbg_img=self.detector.get_debug_view(dbg_mode)
                    if dbg_img is not None:
                        # Full-screen debug window (independent)
                        if self._debug_window_on:
                            cv2.imshow(WIN_DEBUG, dbg_img)
                        
                        # Inset PiP on left panel
                        if dbg_mode==LaneDetector.DEBUG_HISTOGRAM:
                            th=min(dbg_img.shape[0],100)
                            stamp=cv2.resize(dbg_img,(CAM_W,th))
                            y0=CAM_H-128-th; left_panel[y0:y0+th,0:CAM_W]=stamp
                        else:
                            # Render at 1/3 scale to save screen real estate
                            tw3 = CAM_W // 3
                            th3 = CAM_H // 3
                            stamp = cv2.resize(dbg_img, (tw3, th3))
                            cv2.rectangle(stamp, (0,0), (tw3-1, th3-1), (100,50,50), 2)
                            
                            # Place it on the right side, lower down (Y=85) to clear HUD text
                            x_start = CAM_W - tw3 - 10
                            left_panel[85:85+th3, x_start:x_start+tw3] = stamp

                # ── RIGHT panel: clean driving cam ───────────────────────────
                right_panel = drive_frame.copy() if drive_frame is not None else np.zeros((CAM_H,CAM_W,3),np.uint8)
                cam_name = drive_label   # used by HUD draw calls below

                # ── Compute metrics ─────────────────────────────────────────
                lane_width_px=get_lane_width(left_fit,right_fit,CAM_H)
                lane_width_m=(lane_width_px/PIX_PER_M) if lane_width_px else 3.5
                cte_px,cte_m,_=compute_lateral_error(left_fit,right_fit,CAM_H,CAM_W,PIX_PER_M)
                cte_m=cte_m or 0.0
                heading_err=compute_heading_error(left_fit,right_fit,CAM_H)
                curve_radius = compute_curvature(left_fit, right_fit, CAM_H)
                # Signed κ (1/m) drives the NMPC feed-forward term so the
                # controller proactively turns into curves instead of only
                # reacting to the CTE they build up.
                kappa_signed = compute_signed_curvature(
                    left_fit, right_fit, CAM_H, PIX_PER_M) if lane_ok else 0.0
                severity=self.alerter.check(cte_px or 0.0,lane_width_px or 1.0)

                # ── Stateless suggested steering (for HUD hint + dial ghost) ──
                speed_mps = speed_kmh / 3.6
                if lane_ok:
                    # PID suggest_steering returns a normalized [-1, 1] value
                    suggest_norm = self.controller.suggest_steering(cte_m, speed_mps, heading_err)
                else:
                    suggest_norm = 0.0
                
                # Approximate max physical wheel turn is ~35 degrees for the readout
                # Approximate max physical wheel turn is ~35 degrees for the readout
                suggest_deg = suggest_norm * 35.0

                # Alert banner text.
                # Geometry convention (modules/geometry.py): cte_m > 0 → car is
                # LEFT of lane centre; cte_m < 0 → car is RIGHT of lane centre.
                # The banner should show where the CAR IS, then tell the driver
                # to steer the OPPOSITE way to re-centre. A small deadband
                # keeps the label stable while hugging the centreline.
                _SIDE_DEADBAND_M = 0.05
                if cte_m < -_SIDE_DEADBAND_M:
                    side, steer_dir = 'R', 'LEFT'
                elif cte_m > _SIDE_DEADBAND_M:
                    side, steer_dir = 'L', 'RIGHT'
                else:
                    side, steer_dir = '-', None
                if lane_ok and steer_dir is not None and abs(suggest_deg) >= 1.0:
                    hint = f"  ->  steer {steer_dir} {abs(suggest_deg):.0f} deg"
                else:
                    hint = ""
                
                # Guardian overrides the alert banner with its countdown message
                grd_msg = self.controller.guardian_alert_msg
                if grd_msg:
                    alert_msg = grd_msg
                    # Force WARNING severity so the banner is always visible in guardian
                    if severity == "NONE":
                        severity = "WARNING"
                else:
                    alert_msg = f"LANE DEPARTURE  {abs(cte_m):.2f}m {side}{hint}"

                if self._snd_on and time.time()-self._last_beep>1.0:
                    if severity=="CRITICAL": self._alert_ch.play(self._snd_critical); self._last_beep=time.time()
                    elif severity=="WARNING": self._alert_ch.play(self._snd_warn); self._last_beep=time.time()

                steer_input=self.wheel.steer()
                thr_input=self.wheel.throttle()
                brk_input=self.wheel.brake()
                note=self.trans.update_from_buttons(self.wheel.js,speed_kmh)

                if self.trans._rising_edge(self.wheel.js,BTN_LKAS) or \
                   (hasattr(self.wheel, 'kb') and self.wheel.kb._h('L') and not getattr(self, '_l_held', False)):
                    prev_mode = self.drive_mode
                    self.drive_mode = (self.drive_mode + 1) % 3
                    self.controller.reset()
                    if hasattr(self.detector, 'reset_ego_tracking'):
                        self.detector.reset_ego_tracking()
                    # Freeze detector when entering Guardian/Auto so the ego
                    # lane cannot re-latch onto an adjacent one. Unfreeze on
                    # return to Manual so normal ego selection resumes.
                    if self.drive_mode in (1, 2):
                        if hasattr(self.detector, 'freeze_ego'):
                            self.detector.freeze_ego()
                    else:
                        if hasattr(self.detector, 'unfreeze_ego'):
                            self.detector.unfreeze_ego()
                    if self.drive_mode == 2: self._notif = "MODE: FULL AUTO  [LANE LOCKED]"
                    elif self.drive_mode == 1: self._notif = "MODE: GUARDIAN  [LANE LOCKED]"
                    else: self._notif = "MODE: MANUAL"
                    self._notif_timer = time.time() + 1.5
                self._l_held = hasattr(self.wheel, 'kb') and self.wheel.kb._h('L')

                if self.trans._rising_edge(self.wheel.js,BTN_VIEW):
                    self._cycle_drive_cam()

                if self.trans._rising_edge(self.wheel.js,BTN_HUD):
                    self._hud_on=not self._hud_on
                    self._notif="HUD ON" if self._hud_on else "HUD OFF"; self._notif_timer=time.time()+1.5

                handbrake=bool(self.wheel.js.get_button(BTN_HANDBRAKE))

                if self.trans._rising_edge(self.wheel.js,BTN_HORN):
                    self._notif="N-BACK MATCH!"; self._notif_timer=time.time()+0.5
                    try:
                        with open("logs/nback_match.tmp", "w") as f: f.write("1")
                    except Exception: pass
                    if hasattr(self, '_log') and self._log:
                        self._log.write(f"{time.time():.3f},0,0,0,0,0,NBACK_MATCH,0\n")

                if self.trans._rising_edge(self.wheel.js,BTN_RESPAWN):
                    pts=self.world.get_map().get_spawn_points()
                    self.vehicle.set_transform(pts[0])
                    self.controller.reset()
                    if hasattr(self.detector, 'reset_ego_tracking'):
                        self.detector.reset_ego_tracking()
                    self._notif="RESPAWNED"; self._notif_timer=time.time()+1.5

                if self.trans._rising_edge(self.wheel.js,BTN_FEEDBACK):
                    self._snd_on=not self._snd_on
                    if not self._snd_on: self._alert_ch.stop()
                    self._notif="SOUND ON" if self._snd_on else "SOUND OFF"; self._notif_timer=time.time()+1.5

                sens_note,hat_y=self.wheel.update_sensitivity()
                self.sensitivity=self.wheel.sensitivity
                if sens_note: note=sens_note
                if hat_y!=self._prev_hat_y:
                    if hat_y==1:
                        self._volume=round(min(1.0,self._volume+0.1),1)
                        self._alert_ch.set_volume(self._volume); pygame.mixer.Channel(1).set_volume(self._volume)
                        note=f"VOL {int(self._volume*100)}%"
                    elif hat_y==-1:
                        self._volume=round(max(0.0,self._volume-0.1),1)
                        self._alert_ch.set_volume(self._volume); pygame.mixer.Channel(1).set_volume(self._volume)
                        note=f"VOL {int(self._volume*100)}%"
                self._prev_hat_y=hat_y

                thr_final,eng_brk=self.trans.apply_gear_limit(thr_input,speed_kmh)
                brk_final=max(brk_input,eng_brk)

                # ── Longitudinal governor (AUTO only) ────────────────────────
                # In AUTO the car owns both axes — the speed governor slows
                # for curves, large CTE and large heading error so the
                # lateral controller stays inside its authority envelope.
                # MANUAL & GUARDIAN keep the driver's pedals untouched.
                if self.drive_mode == 2 and lane_ok:
                    auto_thr, auto_brk = self.controller.compute_longitudinal(
                        speed_mps, cte_m, heading_err,
                        curvature_1pm=kappa_signed,
                    )
                    # Driver brake always wins (panic override).
                    if brk_input > 0.05:
                        thr_final, brk_final = 0.0, max(brk_input, auto_brk)
                    else:
                        thr_final = float(auto_thr)
                        brk_final = float(max(auto_brk, eng_brk))

                # ── Stale-fit timeout check (runs every frame in G/A) ────────
                # The frozen detector holds stale polynomial fits so lane_ok
                # stays True even when markings are invisible. After
                # STALE_HANDOVER_SECS of no fresh markings we give up and
                # hand control back to the driver with a distinct beep.
                if self.drive_mode != 0 and hasattr(self.detector, 'stale_secs'):
                    _stale = self.detector.stale_secs
                    if self.controller.check_stale_timeout(_stale):
                        if self._snd_on:
                            self._alert_ch.play(self._snd_lock_lost)
                            self._last_beep = time.time()
                        self.drive_mode = 0
                        if hasattr(self.detector, 'unfreeze_ego'):
                            self.detector.unfreeze_ego()
                        self.controller.reset()
                        self._notif = "LANE LOST — TAKE OVER"
                        self._notif_timer = time.time() + 2.5

                # ── Three modes ─────────────────────────────────────────────
                t0_ctrl = time.time()
                if lane_ok:
                    steer_cmd = self.controller.compute(
                        cte_m, heading_err, speed_mps,
                        steer_input, self.drive_mode,
                        curvature=kappa_signed,
                    )
                else:
                    # Truly no fits (frozen hold also exhausted or manual mode).
                    lost_while_locked = (self.drive_mode != 0 and
                                         self.controller.notify_lines_lost())
                    if lost_while_locked:
                        if self._snd_on:
                            self._alert_ch.play(self._snd_lock_lost)
                            self._last_beep = time.time()
                        self.drive_mode = 0
                        if hasattr(self.detector, 'unfreeze_ego'):
                            self.detector.unfreeze_ego()
                        self.controller.reset()
                        self._notif = "LANE LOST — TAKE OVER"
                        self._notif_timer = time.time() + 2.5
                    steer_cmd = steer_input
                t_control = (time.time() - t0_ctrl) * 1000.0

                # ── Log diagnostic data ──────────────────────────────────────
                failure_reason = getattr(self.detector, 'failure_reason', "")
                lock_state = getattr(self.detector, '_locked', False)
                good_streak = getattr(self.detector, '_good_streak', 0)
                bad_streak = getattr(self.detector, '_bad_streak', 0)
                status_msg = f"Mode:{self.drive_mode} Lock:{lock_state} GS:{good_streak} BS:{bad_streak}"
                
                self.diag_logger.log(
                    speed_kmh, cte_m, heading_err, curve_radius or 0.0,
                    steer_cmd, self.drive_mode, lane_ok,
                    t_detect, t_control,
                    status_msg=status_msg, failure_reason=failure_reason
                )

                if self.trans.reverse:
                    ctrl=carla.VehicleControl(
                        throttle=float(thr_final),steer=float(steer_cmd),
                        brake=float(brk_final),reverse=True,
                        hand_brake=handbrake,gear=-1,manual_gear_shift=False)
                else:
                    ctrl=carla.VehicleControl(
                        throttle=float(thr_final),steer=float(steer_cmd),
                        brake=float(brk_final),reverse=False,hand_brake=handbrake,
                        gear=self.trans.gear if self.trans.manual else 0,
                        manual_gear_shift=self.trans.manual)
                self.vehicle.apply_control(ctrl)

                if note: self._notif=note; self._notif_timer=time.time()+1.5
                notif=self._notif if time.time()<self._notif_timer else ""

                # ── Steering trajectory (F key toggle) ──────────────────────
                if self._show_trajectory:
                    draw_trajectory(left_panel, steer_cmd)

                # ── Draw HUD on left panel ───────────────────────────────────
                if self._hud_on:
                    tags = ["CV", "CLR", "NOISY"]
                    det_tag = tags[self._detector_mode]
                    tune_state = self.controller.autotune_hud_state()
                    draw_hud(left_panel,speed_kmh,cte_m,steer_cmd,
                             severity,alert_msg,self.drive_mode,self.trans,
                             self.sensitivity,notif,lane_width_m,
                             thr_final,brk_final,"HOOD",self._volume,lane_ok,dbg_label,
                             curve_radius,
                             suggest_cmd=suggest_norm if lane_ok else None,
                             suggest_deg=suggest_deg  if lane_ok else None,
                             detector_tag=det_tag,
                             ctrl_mode=self.controller.active_mode,
                             tune_state=tune_state)

                # ── Manual PID tune overlay ──────────────────────────────────
                if self._pid_tune_on:
                    pid = self.controller.pid
                    panel_x, panel_y = 10, CAM_H - 150
                    cv2.rectangle(left_panel, (panel_x, panel_y),
                                  (panel_x + 300, panel_y + 135), (0, 0, 0), -1)
                    cv2.rectangle(left_panel, (panel_x, panel_y),
                                  (panel_x + 300, panel_y + 135),
                                  (0, 255, 255), 2)
                    cv2.putText(left_panel, "MANUAL PID TUNE (U to exit)",
                                (panel_x + 8, panel_y + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 255), 1)
                    rows = [
                        (f"Kp={pid.kp:.3f}",         "5/6"),
                        (f"Ki={pid.ki:.4f}",         "9/0"),
                        (f"Kd={pid.kd:.3f}",         "7/8"),
                        (f"Kh={pid.k_heading:.2f}",  "[ / ]"),
                    ]
                    for i, (gain, keys) in enumerate(rows):
                        y = panel_y + 42 + i * 22
                        cv2.putText(left_panel, gain,
                                    (panel_x + 10, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (255, 255, 255), 1)
                        cv2.putText(left_panel, f"[{keys}]",
                                    (panel_x + 170, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (180, 180, 180), 1)

                # ── Tuner update (renders into drive window when active) ─────
                if self._tuner_on and self._tuner is not None:
                    tuner_vis = self._tuner.render(detect_frame)
                    if tuner_vis is not None:
                        right_panel = cv2.resize(tuner_vis, (CAM_W, CAM_H))
                    # Tuner ESC key sets _running=False
                    if not self._tuner._running:
                        self._tuner_on = False
                        self._tuner._running = True   # reset so it can reopen
                        self._notif = "TUNER OFF"; self._notif_timer = time.time()+1.0

                # ── Two independent windows ──────────────────────────────────
                #   DETECT : hood cam, lanes + HUD + PiP
                #   DRIVE  : clean driver-selected view (or tuner when active)
                cv2.imshow(WIN_DETECT, left_panel)
                cv2.imshow(WIN_DRIVE,  right_panel)
                g_str="R" if self.trans.reverse else str(self.trans.gear)
                self._log.write(f"{time.time():.3f},{speed_kmh:.2f},{cte_m:.4f},"
                                f"{steer_cmd:.4f},{g_str},{self.drive_mode},{severity},{cam_name}\n")

            except Exception as e:
                import traceback; print(f"\n[ERR] {e}"); traceback.print_exc()

            key=cv2.waitKey(1)&0xFF

            # ── Route keys to tuner when active ──────────────────────────────
            # Tuner consumes: Q W E R A S D F U I O P J K L ; 1-9 0 SPACE ENTER Z ESC ( )
            # Main still gets: T (toggle), Q (quit)
            TUNER_KEYS = set(b'qwerasdfuiopjkl;1234567890 \rz\x1b()')
            if self._tuner_on and self._tuner is not None and key != 255:
                if key in TUNER_KEYS:
                    self._tuner.feed_key(key)
                    # ESC closes tuner
                    if key == 27:
                        self._tuner_on = False
                        self._tuner._running = True
                        self._notif = "TUNER OFF"; self._notif_timer = time.time()+1.0
                    key = 255   # consume — don't fall through to main handlers

            if key in(ord('q'),ord('Q')):
                self.running=False

            # ── Manual PID tune mode ─────────────────────────────────────────
            # Toggle with U. While on, the number keys adjust live gains:
            #   5/6 = Kp down/up      7/8 = Kd down/up
            #   9/0 = Ki down/up      [ / ] = Kh down/up
            # Press S to save (reuses _save_pid_gains), U/ESC to exit.
            elif key in(ord('u'),ord('U')):
                self._pid_tune_on = not self._pid_tune_on
                if self._pid_tune_on and self.controller.is_tuning:
                    self.controller.cancel_autotune()
                self._notif = "PID TUNE ON" if self._pid_tune_on else "PID TUNE OFF"
                self._notif_timer = time.time() + 1.5

            elif self._pid_tune_on and key in(
                    ord('5'), ord('6'), ord('7'), ord('8'),
                    ord('9'), ord('0'), ord('['), ord(']')):
                pid = self.controller.pid
                step_mul_dn, step_mul_up = 0.90, 1.10
                ki_step = 0.0002
                kh_step = 0.05
                if key == ord('5'):
                    pid.kp = max(0.001, pid.kp * step_mul_dn)
                elif key == ord('6'):
                    pid.kp = min(0.60, pid.kp * step_mul_up)
                elif key == ord('7'):
                    pid.kd = max(0.001, pid.kd * step_mul_dn)
                elif key == ord('8'):
                    pid.kd = min(1.20, pid.kd * step_mul_up)
                elif key == ord('9'):
                    pid.ki = max(0.0, pid.ki - ki_step)
                elif key == ord('0'):
                    pid.ki = min(0.05, pid.ki + ki_step)
                elif key == ord('['):
                    pid.k_heading = max(0.10, pid.k_heading - kh_step)
                elif key == ord(']'):
                    pid.k_heading = min(1.40, pid.k_heading + kh_step)
                self._notif = (f"Kp={pid.kp:.3f} Ki={pid.ki:.4f} "
                               f"Kd={pid.kd:.3f} Kh={pid.k_heading:.2f}")
                self._notif_timer = time.time() + 1.2

            elif key in(ord('a'),ord('A')):
                if self.controller.is_tuning:
                    self.controller.cancel_autotune()
                    self.controller.cancel_zn_autotune()
                    self._notif = "AUTOTUNE CANCELED"
                else:
                    # UPDATED: Pass the callback here
                    self.controller.start_autotune(callback=self._save_pid_gains)
                    self._notif = "AUTOTUNE STARTED"
                self._notif_timer = time.time() + 1.5

            elif key in(ord('z'),ord('Z')):
                # Ziegler-Nichols relay auto-tune: forces a short limit-cycle
                # to identify Ku/Tu and applies classic ZN PID rules. Only run
                # on a straight, flat stretch of road with clear lane markings.
                if self.controller.is_tuning:
                    self.controller.cancel_autotune()
                    self.controller.cancel_zn_autotune()
                    self._notif = "AUTOTUNE CANCELED"
                else:
                    self.controller.start_zn_autotune(callback=self._save_pid_gains)
                    self._notif = "ZN-AUTOTUNE STARTED (straight road only)"
                self._notif_timer = time.time() + 2.0

            elif key in(ord('d'),ord('D')):
                _modes = _det_modes(self.detector)
                self._debug_idx = (self._debug_idx + 1) % len(_modes)
                lbl = _modes[self._debug_idx][0]
                self._notif=f"DBG: {lbl}"; self._notif_timer=time.time()+1.5
                print(f"[DEBUG] Mode → {lbl}")

            elif key in(ord('1'),ord('2'),ord('3'),ord('4')):
                # Jump directly to a debug mode (mode list comes from
                # the active detector — '1' is the first non-OFF mode).
                _modes = _det_modes(self.detector)
                idx = key - ord('0')
                if idx < len(_modes):
                    self._debug_idx = idx
                    lbl = _modes[self._debug_idx][0]
                    self._notif=f"DBG: {lbl}"; self._notif_timer=time.time()+1.5
                    print(f"[DEBUG] Jumped to → {lbl}")

            elif key in(ord('c'),ord('C')):
                self._cycle_drive_cam()

            elif key in(ord('g'),ord('G')):
                self._show_trajectory=not self._show_trajectory
                self._notif="TRAJECTORY ON" if self._show_trajectory else "TRAJECTORY OFF"
                self._notif_timer=time.time()+1.5

            elif key in(ord('y'),ord('Y')):
                self._debug_window_on = not self._debug_window_on
                self._notif = "DEBUG WIN ON" if self._debug_window_on else "DEBUG WIN OFF"
                self._notif_timer = time.time() + 1.5
                try:
                    vis = 1 if self._debug_window_on else 0
                    cv2.setWindowProperty(WIN_DEBUG, cv2.WND_PROP_VISIBLE, vis)
                except: pass

            elif key in(ord('i'),ord('I')):
                self._show_inferred = not self._show_inferred
                self._notif = "INFERRED LINES ON" if self._show_inferred else "INFERRED LINES OFF"
                self._notif_timer = time.time() + 1.5

            elif key in(ord('h'),ord('H')):
                self._hud_on=not self._hud_on
                self._notif="HUD ON" if self._hud_on else "HUD OFF"
                self._notif_timer=time.time()+1.5

            elif key in(ord('r'),ord('R')):
                # Reload ROI from file without restart (CV detector only)
                if hasattr(self.detector, '_build_transforms'):
                    self.detector._build_transforms('hood')
                    self.detector._reset_state()
                    self._notif="ROI RELOADED"; self._notif_timer=time.time()+1.5
                    print("[ROI] Reloaded roi_config_hood.py")
                else:
                    self._notif="ROI N/A (CLRNet)"; self._notif_timer=time.time()+1.5

            elif key in(ord('v'),ord('V')):
                # Swap detector backend: classical CV <-> CLRNet
                self._toggle_detector()

            elif key in(ord('t'),ord('T')):
                # Toggle live tuner window
                self._tuner_on = not self._tuner_on
                if self._tuner_on:
                    if self._tuner is None:
                        self._tuner = LiveTuner(
                            img_w=CAM_W, img_h=CAM_H,
                            config_path='roi_config_hood.py',
                            detector=self.detector,
                            shared_frame=[detect_frame],
                            frame_lock=self._frame_lock)
                    self._notif="TUNER ON"; self._notif_timer=time.time()+1.5
                    print("[TUNER] Opened — adjust ROI while driving")
                else:
                    if self._tuner is not None:
                        self._tuner._running = True   # keep alive for next open
                    self._notif="TUNER OFF"; self._notif_timer=time.time()+1.0

            elif key in(ord('s'),ord('S')):
                # Save snapshot of all debug views (per active detector)
                ts=int(time.time())
                for lbl, mode in _det_modes(self.detector)[1:]:
                    img=self.detector.get_debug_view(mode)
                    if img is not None:
                        fn=f"debug_snap/{ts}_{lbl.replace(' ','_')}.png"
                        cv2.imwrite(fn,img); print(f"[SNAP] Saved {fn}")
                # Also save raw detect frame and left panel
                if detect_frame is not None:
                    cv2.imwrite(f"debug_snap/{ts}_raw_hood.png", detect_frame)
                cv2.imwrite(f"debug_snap/{ts}_left_panel.png", left_panel)
                self._save_pid_gains()
                self._notif="SNAPSHOT SAVED"; self._notif_timer=time.time()+2.0
                print(f"[SNAP] All debug images saved to debug_snap/ and PID gains saved")

            elif key in(ord('p'),ord('P')):
                # Print pipeline diagnostic stats to terminal
                d=self.detector
                lf=d.left_fit; rf=d.right_fit
                print("\n══ PIPELINE STATS ══════════════════════════")
                print(f"  Left fit     : {lf}")
                print(f"  Right fit    : {rf}")
                if hasattr(d, '_dbg'):   # CV detector path
                    warped=d._dbg.get('warped')
                    cmask=d._dbg.get('color_mask')
                    px_total = int(np.sum(warped>0)) if warped is not None else -1
                    px_mask  = int(np.sum(cmask>0))  if cmask is not None else -1
                    print(f"  Lock state   : {'LOCKED' if d._locked else 'SEARCHING'}  streak={d._good_streak}  bad={d._bad_streak}")
                    print(f"  Color mask px: {px_mask}")
                    print(f"  Warped px    : {px_total}")
                elif hasattr(d, '_last_n_lanes'):   # CLRNet path
                    print(f"  Detector     : CLRNet (PyTorch)")
                    print(f"  N lanes      : {d._last_n_lanes}")
                    print(f"  Inference ms : {d._last_inference_ms:.1f}")
                if lf is not None and rf is not None:
                    y=CAM_H-1
                    lx=float(np.polyval(lf, y))
                    rx=float(np.polyval(rf, y))
                    print(f"  Lane width px: {abs(rx-lx):.1f}")
                    print(f"  CTE          : {cte_m:.3f} m  ({cte_px:.1f} px)")
                    print(f"  Heading err  : {heading_err:.4f} rad")
                print(f"  Speed        : {speed_kmh:.1f} km/h")
                print(f"  Steer cmd    : {steer_cmd:.4f}")
                print("════════════════════════════════════════════\n")
                self._notif="STATS PRINTED"; self._notif_timer=time.time()+1.0

            elif key in(ord('n'),ord('N')):
                algo = self.controller.toggle_algo()
                self._notif = f"CTRL: {algo}"
                self._notif_timer = time.time() + 2.0

        cv2.destroyAllWindows()

    def cleanup(self):
        print("Cleaning up...")
        for cam_attr in ('camera_detect', 'camera_drive', 'camera'):
            try:
                cam = getattr(self, cam_attr, None)
                if cam: cam.stop(); cam.destroy()
            except: pass
        try:
            if self._log: self._log.close()
            if hasattr(self, 'diag_logger'): self.diag_logger.close()
        except: pass
        try:
            if self._tuner is not None:
                self._tuner.close()
        except: pass
        pygame.quit(); print("Done.")


def main():
    a=CarlaLaneAssist()
    try:
        a.connect(); a.find_vehicle(); a.attach_camera()
        time.sleep(2.0); a.run()
    except KeyboardInterrupt: print("\nInterrupted.")
    except Exception as e:
        print(f"\nERROR: {e}"); import traceback; traceback.print_exc()
    finally: a.cleanup()

if __name__=="__main__": main()
