"""
dms_bridge.py  —  Full DMS pipeline for CARLA integration.

Runs the complete main_inference.py-equivalent pipeline in a background
daemon thread, producing a fully rendered 1280×720 canvas every frame.

Exposes:
    bridge.metrics                 -> dict updated at webcam FPS
    bridge.get_annotated_frame()   -> fully rendered 1280×720 BGR canvas
"""
import sys, os, time, threading, math, json
from collections import deque
import concurrent.futures
import numpy as np
import cv2

# ── Canvas size (matches main_inference.py) ───────────────────────────────────
DMS_W, DMS_H = 1280, 720

# ── DMS workspace path ────────────────────────────────────────────────────────
_DMS_PATH = os.environ.get('DMS_WORKSPACE', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'dms_workspace_face_mesh')))
if _DMS_PATH not in sys.path:
    sys.path.insert(0, _DMS_PATH)

# ── Imports (all gracefully optional) ────────────────────────────────────────
try:
    from src.face_module import (FaceAnalyzer, MultiFaceDetector,
                                  calculate_ear, calculate_mar,
                                  calculate_ear_3d, calculate_mar_3d)
    _FACE_OK = True
except ImportError as e:
    print(f"[DMSBridge] FaceAnalyzer unavailable: {e}")
    FaceAnalyzer = MultiFaceDetector = None
    calculate_ear = calculate_mar = calculate_ear_3d = calculate_mar_3d = None
    _FACE_OK = False

try:
    from ultralytics import YOLO
    class ObjectDetector:
        def __init__(self, cfg):
            import os
            model_path = cfg.get("model_path", "yolov8m.pt")
            if not os.path.exists(model_path):
                model_path = "yolov8n.pt" 
            self.model = YOLO(model_path)
            self.conf_thresh = cfg.get("confidence", 0.15)
        
        def detect_objects(self, frame):
            import cv2
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.model(rgb, verbose=False, conf=self.conf_thresh)
            objects = []
            phone_ids = [67, 63, 64, 65, 66, 73, 74]
            food_ids = [47, 48, 49, 50, 51, 52, 53, 54, 55]
            bev_ids = [39, 40, 41, 42, 43, 44, 45, 46]
            
            for r in results:
                if not r.boxes: continue
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    label = "ITEM"
                    color = (40, 40, 230)
                    if cls_id in phone_ids: 
                        label = "PHONE"
                        color = (40, 40, 230)
                    elif cls_id in food_ids: 
                        label = "FOOD"
                        color = (30, 165, 255)
                    elif cls_id in bev_ids: 
                        label = "BEVERAGE"
                        color = (60, 200, 255)
                    else: continue
                    
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    objects.append({
                        "box": [int(x1), int(y1), int(x2), int(y2)],
                        "label": label,
                        "conf": conf,
                        "color": color
                    })
            return objects

    _OBJ_OK = True
except ImportError as e:
    print(f"[DMSBridge] ObjectDetector (ultralytics) unavailable: {e}")
    ObjectDetector = None; _OBJ_OK = False

try:
    from hsemotion.facial_emotions import HSEmotionRecognizer
    class EmotionDetector:
        def __init__(self, cfg):
            self.er = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf', device='cpu')
            self.history = []
            self.history_len = cfg.get("history_len", 5)

        def update_emotion(self, crop):
            if crop is None or crop.size == 0: return "NEUTRAL"
            import cv2
            import torch
            try:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                with torch.no_grad():
                    emotion, _ = self.er.predict_emotions(rgb)
            except Exception as e:
                print(f"[Emotion] prediction error: {e}")
                return "NEUTRAL"
            
            mapping = {
                'Anger': 'STRESSED/AGITATED',
                'Disgust': 'STRESSED/AGITATED',
                'Fear': 'STRESSED/AGITATED',
                'Sadness': 'SAD',
                'Happiness': 'SMILING',
                'Surprise': 'NEUTRAL',
                'Neutral': 'NEUTRAL',
                'Contempt': 'NEUTRAL'
            }
            mapped = mapping.get(emotion, "NEUTRAL")
            
            self.history.append(mapped)
            if len(self.history) > self.history_len:
                self.history.pop(0)
            return max(set(self.history), key=self.history.count)

    _EMO_OK = True
except ImportError as e:
    print(f"[DMSBridge] EmotionDetector (hsemotion) unavailable: {e}")
    EmotionDetector = None; _EMO_OK = False

try:
    from src.audio_logic import FatigueScorer as _AudioFatigueScorer, EscalationStateMachine
    _AUDIO_OK = True
except ImportError as e:
    print(f"[DMSBridge] AudioLogic unavailable: {e}")
    _AudioFatigueScorer = EscalationStateMachine = None; _AUDIO_OK = False

try:
    from src.rppg_module import RPPGMonitor, BreathMonitor
    _RPPG_OK = True
except ImportError as e:
    print(f"[DMSBridge] rPPG unavailable: {e}")
    RPPGMonitor = BreathMonitor = None; _RPPG_OK = False

try:
    import mediapipe as mp
    _mp_drawing        = mp.solutions.drawing_utils
    _mp_drawing_styles = mp.solutions.drawing_styles
    _mp_face_mesh      = mp.solutions.face_mesh
    _MP_OK = True
except (ImportError, AttributeError):
    print("[DMSBridge] mediapipe unavailable")
    _MP_OK = False
    _MP_OK = False

# ── Colour palette (BGR — identical to main_inference.py) ─────────────────────
C = {
    "panel":  (32,  22,  18), "border": (80,  55,  45),
    "accent": (60,  200, 255), "cyan":   (230, 240,  60),
    "green":  ( 80, 220, 120), "orange": ( 30, 165, 255),
    "red":    ( 40,  40, 230), "purple": (220,  80, 220),
    "white":  (240, 245, 255), "dim":    (110, 120, 140),
}

import threading
import queue
try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

class DMSAudioEngine:
    def __init__(self):
        self.q = queue.Queue()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        
    def _run(self):
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass

        print("[DMSAudioEngine] Thread active.")
        while True:
            text = self.q.get()
            if text is None: break
            if pyttsx3 is None:
                # print(f"[DMSAudioEngine] (TTS disabled) {text}")
                continue
            try:
                # Re-initialize per phrase to prevent SAPI5 COM loop hangs
                engine = pyttsx3.init()
                engine.setProperty('rate', 160)
                engine.say(text)
                engine.runAndWait()
                del engine
            except Exception as e:
                print(f"[DMSAudioEngine] TTS Error: {e}")            
    def say(self, text):
        if self.q.empty():
            self.q.put(text)
            
    def close(self):
        self.q.put(None)
FONT  = cv2.FONT_HERSHEY_DUPLEX
FONTS = cv2.FONT_HERSHEY_SIMPLEX

# overlay helpers (also exported for carla_dms_main compat)
_BG   = (14,  16,  22)
_OK   = (100, 220, 120)
_WARN = (40,  165, 255)
_CRIT = (60,  70,  235)
_TX1  = (215, 218, 228)
_TX2  = (132, 136, 155)
_EDGE = (72,  74,  98)


def _px(img, txt, x, y, sc=0.42, col=_TX1, th=1):
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, col, th, cv2.LINE_AA)


def _glass(img, x1, y1, x2, y2, alpha=0.76):
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    sub = img[y1:y2, x1:x2]
    bg  = np.full_like(sub, _BG)
    cv2.addWeighted(bg, alpha, sub, 1 - alpha, 0, sub)
    img[y1:y2, x1:x2] = sub
    cv2.rectangle(img, (x1, y1), (x2-1, y2-1), _EDGE, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# DRAW HELPERS  (verbatim from main_inference.py)
# ─────────────────────────────────────────────────────────────────────────────

def _smooth_data(data, kernel_size=7):
    if len(data) < kernel_size:
        return data
    arr = np.array(data, dtype=np.float32)
    k   = np.ones(kernel_size, dtype=np.float32) / kernel_size
    pad = np.pad(arr, kernel_size // 2, mode='edge')
    return np.convolve(pad, k, mode='valid')[:len(arr)].tolist()


def draw_panel_pro(frame, x, y, w, h, title="", bar_color=None, alpha=0.82):
    roi = frame[y:y+h, x:x+w]
    bg  = np.full((h, w, 3), (9, 12, 21), dtype=np.uint8)
    frame[y:y+h, x:x+w] = cv2.addWeighted(bg, alpha, roi, 1-alpha, 0)
    col = bar_color or C["accent"]
    cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), (30, 38, 58), 1)
    if title:
        cv2.rectangle(frame, (x, y),   (x+w, y+3),  col, -1)
        cv2.rectangle(frame, (x, y+3), (x+w, y+25), (13, 17, 30), -1)
        cv2.putText(frame, title, (x+9, y+19), FONTS, 0.37, col, 1, cv2.LINE_AA)
    cs, ct = 10, 2
    for px, py, dx, dy in [(x,y,cs,0),(x,y,0,cs),(x+w-1,y,-cs,0),(x+w-1,y,0,cs),
                            (x,y+h-1,cs,0),(x,y+h-1,0,-cs),(x+w-1,y+h-1,-cs,0),(x+w-1,y+h-1,0,-cs)]:
        cv2.line(frame, (px, py), (px+dx, py+dy), col, ct, cv2.LINE_AA)


def draw_graph(frame, x, y, w, h, data, max_val, color, threshold=None, label=None):
    cv2.rectangle(frame, (x, y), (x+w, y+h), (14, 18, 26), -1)
    cv2.rectangle(frame, (x, y), (x+w, y+h), C["border"], 1)
    for gi in range(1, 4):
        gy = y + int(h * gi / 4)
        cv2.line(frame, (x+1, gy), (x+w-1, gy), (30, 35, 48), 1)
    if threshold is not None and max_val > 0:
        ty = int(y + h - (min(threshold, max_val) / max_val) * h)
        ty = max(y+1, min(y+h-1, ty))
        for dx in range(0, w, 9):
            cv2.line(frame, (x+dx, ty), (x+min(dx+5, w-1), ty), (40, 60, 200), 1)
    if len(data) > 1:
        smoothed = _smooth_data(list(data))
        step = w / max(1, len(smoothed) - 1)
        pts  = [(int(x + i*step),
                 int(y + h - (min(max(v, 0), max_val) / max(max_val, 1e-6)) * h))
                for i, v in enumerate(smoothed)]
        poly = pts + [(pts[-1][0], y+h), (pts[0][0], y+h)]
        ov   = frame.copy()
        cv2.fillPoly(ov, [np.array(poly, np.int32)], color)
        cv2.addWeighted(ov, 0.22, frame, 0.78, 0, dst=frame)
        cv2.polylines(frame, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.circle(frame, pts[-1], 3, (255, 255, 255), -1, cv2.LINE_AA)
        if label:
            cv2.putText(frame, label, (x+4, y+h-5), FONTS, .33, C["dim"], 1, cv2.LINE_AA)
        cv2.putText(frame, f"{data[-1]:.2f}", (x+w-44, y+14), FONTS, .38, C["white"], 1, cv2.LINE_AA)


def draw_gauge(frame, cx, cy, r, value, max_val, color, label):
    angle = int(270 * (value / max(max_val, 1)))
    cv2.ellipse(frame, (cx, cy), (r, r), -135, 0, 270, C["border"], 3, cv2.LINE_AA)
    if angle > 0:
        cv2.ellipse(frame, (cx, cy), (r, r), -135, 0, angle, color, 3, cv2.LINE_AA)
    cv2.putText(frame, str(int(value)), (cx-14, cy+6), FONT, .5, C["white"], 1, cv2.LINE_AA)
    cv2.putText(frame, label, (cx - len(label)*4, cy+r+14), FONTS, .32, C["dim"], 1, cv2.LINE_AA)


def draw_face_reticle(frame, face_box, cw, ch, alarm=False):
    x0, y0 = max(0, face_box[0]), max(0, face_box[1])
    x1, y1 = min(cw, face_box[2]), min(ch, face_box[3])
    col = C["red"] if alarm else C["accent"]
    L   = 18
    for px, py, dx, dy in [(x0,y0,L,0),(x0,y0,0,L),(x1,y0,-L,0),(x1,y0,0,L),
                           (x0,y1,L,0),(x0,y1,0,-L),(x1,y1,-L,0),(x1,y1,0,-L)]:
        cv2.line(frame, (px, py), (px+dx, py+dy), col, 2, cv2.LINE_AA)
    cv2.putText(frame, "ALERT" if alarm else "LOCKED",
                (x0+4, y0-7), FONTS, .35, col, 1, cv2.LINE_AA)


def draw_fatigue_bar(frame, x, y, w, score):
    segs  = 10
    seg_w = (w - segs) // segs
    filled = int(score / 10)
    for i in range(segs):
        sx  = x + i * (seg_w + 1)
        col = (C["green"] if i < 4 else C["orange"] if i < 7 else C["red"]) \
              if i < filled else (35, 40, 55)
        cv2.rectangle(frame, (sx, y), (sx+seg_w, y+8), col, -1)
    cv2.putText(frame, f"FATIGUE  {score}%", (x, y-5), FONTS, .38, C["dim"], 1, cv2.LINE_AA)


def draw_trend_arrow(frame, x, y, history, label):
    if len(history) < 10:
        return
    recent = list(history)
    delta  = recent[-1] - recent[-10]
    if delta > 1.0:
        arrow, col = chr(8593), C["red"]
    elif delta < -1.0:
        arrow, col = chr(8595), C["green"]
    else:
        arrow, col = chr(8594), C["dim"]
    cv2.putText(frame, f"{label} {arrow}", (x, y), FONTS, .38, col, 1, cv2.LINE_AA)


def draw_head_pose_indicator(frame, x, y, size, yaw, pitch):
    cx = x + size // 2
    cy = y + size // 2
    cv2.circle(frame, (cx, cy), size // 2, C["border"], 1)
    px = cx + int(np.clip(yaw   / 40, -1, 1) * (size // 2 - 4))
    py = cy - int(np.clip(pitch / 40, -1, 1) * (size // 2 - 4))
    dot_col = C["red"] if (abs(yaw) > 25 or abs(pitch) > 20) else C["cyan"]
    cv2.circle(frame, (px, py), 5, dot_col, -1, cv2.LINE_AA)
    cv2.line(frame, (cx - size//2 + 2, cy), (cx + size//2 - 2, cy), C["dim"], 1)
    cv2.line(frame, (cx, cy - size//2 + 2), (cx, cy + size//2 - 2), C["dim"], 1)
    cv2.putText(frame, "HEAD", (x, y + size + 12), FONTS, .30, C["dim"], 1, cv2.LINE_AA)


def draw_value_bar(frame, x, y, w, value, max_val, color, height=6):
    cv2.rectangle(frame, (x, y), (x+w, y+height), (20, 26, 42), -1)
    fill = int(w * min(value / max(max_val, 1e-6), 1.0))
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x+fill, y+height), color, -1)
    cv2.rectangle(frame, (x, y), (x+w, y+height), (30, 38, 58), 1)


def draw_divider(frame, x, y, w, color=None):
    c = color or (28, 35, 54)
    cv2.line(frame, (x, y), (x+w, y), c, 1)


def draw_status_chip(frame, x, y, label, value, val_color):
    vstr = str(value)
    cw   = max(70, len(label)*6 + len(vstr)*9 + 16)
    cv2.rectangle(frame, (x,   y),    (x+cw,   y+34), (13, 17, 30), -1)
    cv2.rectangle(frame, (x,   y),    (x+cw,   y+2),  val_color, -1)
    cv2.rectangle(frame, (x,   y),    (x+cw,   y+34), (30, 38, 58), 1)
    cv2.putText(frame, label, (x+5, y+13), FONTS, 0.28, C["dim"],     1, cv2.LINE_AA)
    cv2.putText(frame, vstr,  (x+5, y+28), FONTS, 0.40, val_color,    1, cv2.LINE_AA)
    return cw + 4


# ─────────────────────────────────────────────────────────────────────────────
# GESTURE HELPER
# ─────────────────────────────────────────────────────────────────────────────
def _detect_thumbs_up(hands_result, frame_w, frame_h):
    if not hands_result or not hands_result.multi_hand_landmarks:
        return False, None
    for hl in hands_result.multi_hand_landmarks:
        lm   = hl.landmark
        tips = [lm[8].y, lm[12].y, lm[16].y, lm[20].y]
        if lm[4].y < min(tips) and lm[4].y < lm[3].y:
            dist = np.sqrt((lm[4].x - lm[5].x)**2 + (lm[4].y - lm[5].y)**2)
            if dist > 0.08:
                t_tip  = (int(lm[4].x * frame_w), int(lm[4].y * frame_h))
                t_base = (int(lm[5].x * frame_w), int(lm[5].y * frame_h))
                f_tips = [(int(lm[i].x * frame_w), int(lm[i].y * frame_h))
                          for i in [8, 12, 16, 20]]
                return True, (t_tip, t_base, f_tips)
    return False, None


_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12), (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20), (5,9),(9,13),(13,17),
]


# ─────────────────────────────────────────────────────────────────────────────
# CORE FATIGUE SCORER  (matches main_inference.py CoreFatigueScorer)
# ─────────────────────────────────────────────────────────────────────────────
class _CoreFatigueScorer:
    def __init__(self):
        self.score    = 0.0
        self._alpha   = 0.05
        self._yawns   = 0
        self._yawning = False

    def update(self, perclos, bpm, mar, mar_th, max_bpm) -> int:
        raw = (min(perclos / 30., 1.) * 40
               + min(bpm / max(max_bpm, 1), 1.) * 30
               + min(self._yawns / 5., 1.) * 30)
        if mar > mar_th and not self._yawning:
            self._yawning = True; self._yawns += 1
        elif mar <= mar_th:
            self._yawning = False
        self.score = self._alpha * raw + (1 - self._alpha) * self.score
        return int(self.score)


# ─────────────────────────────────────────────────────────────────────────────
# ATTENTION SCORER
# ─────────────────────────────────────────────────────────────────────────────
class _AttentionScorer:
    def __init__(self):
        self.score  = 100.0
        self._alpha = 0.08

    def update(self, gaze_zone, fatigue, distracted) -> int:
        gaze_pen    = 0 if gaze_zone == "FORWARD" else 30
        fat_pen     = min(fatigue, 60)
        dist_pen    = 40 if distracted else 0
        raw = max(0, 100 - gaze_pen - fat_pen * 0.5 - dist_pen)
        self.score = self._alpha * raw + (1 - self._alpha) * self.score
        return int(self.score)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION LOGGER
# ─────────────────────────────────────────────────────────────────────────────
class _SessionLogger:
    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.fname = os.path.join(log_dir,
                                  f"session_{time.strftime('%Y%m%d_%H%M%S')}.log")
        self._f          = open(self.fname, 'w')
        self._start_ts   = time.time()
        self._counts     = {}
        self._f.write(json.dumps({"event": "SESSION_START", "ts": self._start_ts}) + "\n")

    def log(self, event, data=None):
        rec = {"ts": time.time(), "time": time.strftime("%H:%M:%S"),
               "event": event, **(data or {})}
        self._f.write(json.dumps(rec) + "\n"); self._f.flush()
        self._counts[event] = self._counts.get(event, 0) + 1

    def total_alerts(self): return sum(self._counts.values())

    def close(self):
        try:
            summary = {"event": "SESSION_END", "ts": time.time(),
                       "duration_s": int(time.time() - self._start_ts),
                       "alert_counts": self._counts}
            self._f.write(json.dumps(summary) + "\n")
            self._f.close()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# THREADED CAMERA
# ─────────────────────────────────────────────────────────────────────────────
class _ThreadedCamera:
    def __init__(self, src=0, w=1280, h=720):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = False, None
        self.running = True
        self._lock   = threading.Lock()
        threading.Thread(target=self._update, daemon=True, name="dms-cam").start()

    def _update(self):
        while self.running:
            ret, f = self.cap.read()
            if ret:
                with self._lock:
                    self.ret, self.frame = ret, f

    def read(self):
        with self._lock:
            if self.frame is not None:
                f = self.frame; self.frame = None; return self.ret, f
        return False, None

    def release(self):
        self.running = False; time.sleep(0.1)
        if self.cap.isOpened(): self.cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# PARALLEL PIPELINE (YOLO + Emotion + Hands in thread pool)
# ─────────────────────────────────────────────────────────────────────────────
class _ParallelPipeline:
    def __init__(self, object_detector, emotion_detector, mp_hands):
        self._pool     = concurrent.futures.ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="dms-pipe")
        self._od       = object_detector
        self._ed       = emotion_detector
        self._mh       = mp_hands
        self._lock     = threading.Lock()
        self._results  = {"objects": [], "emotion": "NEUTRAL", "hands": None}
        self._running  = {"yolo": False, "emotion": False, "hands": False}
        self._skip_h   = 0

    def _run_yolo(self, f):
        try:
            r = self._od.detect_objects(f) if self._od else []
        except Exception as e:
            print(f"[YOLO] Error: {e}")
            r = []
        with self._lock: self._results["objects"] = r; self._running["yolo"] = False

    def _run_emotion(self, crop):
        try:
            r = self._ed.update_emotion(crop) if self._ed else "NEUTRAL"
        except Exception as e:
            print(f"[Emotion] Error: {e}")
            r = "NEUTRAL"
        with self._lock: self._results["emotion"] = r; self._running["emotion"] = False

    def _run_hands(self, f):
        try:
            r = self._mh.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) if self._mh else None
        except Exception as e:
            print(f"[Hands] Error: {e}")
            r = None
        with self._lock: self._results["hands"] = r; self._running["hands"] = False

    def submit_async(self, frame, face_crop=None):
        with self._lock:
            if not self._running["yolo"]:
                self._running["yolo"] = True
                self._pool.submit(self._run_yolo, frame)
            if not self._running["emotion"]:
                self._running["emotion"] = True
                crop = face_crop if (face_crop is not None and face_crop.size > 0) else frame
                self._pool.submit(self._run_emotion, crop)
            self._skip_h += 1
            if self._skip_h >= 3 and not self._running["hands"]:
                self._skip_h = 0
                self._running["hands"] = True
                self._pool.submit(self._run_hands, frame)

    def get(self):
        with self._lock: return dict(self._results)

    def shutdown(self): self._pool.shutdown(wait=False)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BRIDGE CLASS
# ─────────────────────────────────────────────────────────────────────────────
class DMSBridge:
    _EMPTY = {
        "ear": 0.0, "mar": 0.0,
        "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
        "gaze_h": 0.0, "gaze_v": 0.0, "gaze_zone": "—",
        "perclos": 0.0, "blink_bpm": 0,
        "fatigue": 0.0, "attention": 100,
        "hr_bpm": 0, "hr_conf": 0.0,
        "br_bpm": 0, "br_conf": 0.0,
        "alert":  "",       # "DROWSY" | "YAWN" | "DISTRACTED" | ""
        "face_ok": False,
        "emotion": "",
        "microsleeps": 0,
        "session_alerts": 0,
        "escalation": 0,
        "night_mode": False,
    }

    def __init__(self, cam_idx: int = 0,
                 ear_th: float = 0.22, mar_th: float = 0.65, yaw_th: float = 30.0,
                 video_path: str = None):
        self._cam_idx = cam_idx
        self._video_path = video_path
        self._ear_th  = ear_th
        self._mar_th  = mar_th
        self._yaw_th  = yaw_th
        self._lock     = threading.Lock()
        self._metrics  = dict(self._EMPTY)
        self._canvas   = None
        self._raw_frame = None
        self._running  = False
        self._thread   = None
        self._vehicle_speed = 0.0
        self._request_reset = False
        self._offline_frame = None
        self._offline_mode = (self._video_path is not None)
    
    def set_offline_frame(self, frame):
        """Allows injecting an offline frame synchronously."""
        with self._lock:
            self._offline_frame = frame

    def set_vehicle_speed(self, speed_kmh: float):
        with self._lock:
            self._vehicle_speed = speed_kmh

    def reset_scores(self):
        self._request_reset = True

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True, name="dms-bridge")
        self._thread.start()
        print("[DMSBridge] Full pipeline started.")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=4.0)
        print("[DMSBridge] Stopped.")

    @property
    def metrics(self) -> dict:
        with self._lock:
            return dict(self._metrics)

    def get_annotated_frame(self):
        """Returns the fully rendered 1280×720 DMS canvas (BGR)."""
        with self._lock:
            return self._canvas.copy() if self._canvas is not None else None

    def get_raw_frame(self):
        """Returns the raw unannotated frame (BGR)."""
        with self._lock:
            return self._raw_frame.copy() if self._raw_frame is not None else None

    # ── Main pipeline loop ────────────────────────────────────────────────────
    def _run(self):
        try:
            self._run_inner()
        except Exception as e:
            try:
                import traceback
                err_msg = traceback.format_exc()
                print(f"[DMSBridge] FATAL exception in pipeline: {e}")
                print(err_msg)
            except Exception:
                # Fallback if printing fails (e.g. WinError 6)
                pass
        finally:
            with self._lock:
                self._running = False
            try:
                print("[DMSBridge] Pipeline loop ended.")
            except Exception:
                pass

    def _run_inner(self):
        import gc
        import torch
        # ── Initialize core variables immediately to avoid NameErrors ────────
        audio_scorer = None
        audio_engine = None
        
        # ── Load config from DMS workspace ───────────────────────────────────
        cfg_path = os.path.join(_DMS_PATH, 'dms_config.json')
        try:
            with open(cfg_path) as f:
                cfg_full = json.load(f)
            if "profiles" not in cfg_full:
                cfg_full = {"profiles": {"Default": cfg_full}, "current_profile": "Default"}
        except Exception:
            cfg_full = {"profiles": {"Default": {}}, "current_profile": "Default",
                        "models": {"yolo": {"model_path": "yolov8m.pt", "device": "0",
                                           "confidence": 0.30, "infer_size": 640,
                                           "every_n": 1, "every_n_high_risk": 1},
                                   "emotion": {"history_len": 5, "every_n": 8,
                                               "every_n_high_risk": 3}}}

        prof = cfg_full["profiles"].get(cfg_full.get("current_profile", "Default"), {})
        EAR_TH  = prof.get("EAR Sens",      22) / 100.0
        MAR_TH  = prof.get("MAR Sens",       50) / 100.0
        YAW_MIN = prof.get("Yaw Min",       -30)
        YAW_MAX = prof.get("Yaw Max",        30)
        PITCH_MIN = prof.get("Pitch Min",   -20)
        PITCH_MAX = prof.get("Pitch Max",    20)
        ROLL_MIN  = prof.get("Roll Min",    -25)
        ROLL_MAX  = prof.get("Roll Max",     25)
        EAR_TIME  = prof.get("EAR Time (ds)", 15) / 10.0
        MAR_TIME  = prof.get("MAR Time (ds)", 15) / 10.0
        YAW_TIME  = prof.get("Yaw Time (ds)", 20) / 10.0
        MAX_BPM   = prof.get("Max BPM", 30)
        HND_TIME  = prof.get("Hand (ds)", 30) / 10.0
        MICROSLEEP_MIN_S = prof.get("Sleep Min (ds)",  5) / 10.0
        MICROSLEEP_MAX_S = prof.get("Sleep Max (ds)", 15) / 10.0
        HR_HIGH   = prof.get("HR High", 110)
        BR_LOW    = prof.get("BR Low",    8)
        BR_HIGH   = prof.get("BR High",  25)
        # ── Subsystem initialisation (each guarded — crash in any one must not kill thread) ─
        try:
            face_analyzer = FaceAnalyzer(
                detection_conf=prof.get("Detect Conf", 50) / 100.0,
                tracking_conf =prof.get("Track Conf",  50) / 100.0,
            ) if _FACE_OK else None
        except Exception as _e:
            print(f"[DMSBridge] FaceAnalyzer init failed: {_e}"); face_analyzer = None

        yolo_cfg = cfg_full.get("models", {}).get("yolo", {
            "model_path": "yolov8m.pt", "device": "0",
            "confidence": 0.30, "infer_size": 640,
            "every_n": 1, "every_n_high_risk": 1})
        yolo_path = yolo_cfg.get("model_path", "yolov8m.pt")
        if not os.path.isabs(yolo_path):
            yolo_cfg["model_path"] = os.path.join(_DMS_PATH, yolo_path)
        
        # Fallback to CPU if CUDA is not available in this conda environment
        import torch
        if not torch.cuda.is_available():
            yolo_cfg["device"] = "cpu"

        try:
            object_detector = ObjectDetector(yolo_cfg) if _OBJ_OK else None
        except Exception as _e:
            print(f"[DMSBridge] ObjectDetector init failed: {_e}"); object_detector = None

        emo_cfg = cfg_full.get("models", {}).get("emotion",
                               {"history_len": 5, "every_n": 8, "every_n_high_risk": 3})
        emo_path = emo_cfg.get("model_path", "models/emotion.h5")
        if not os.path.isabs(emo_path):
            emo_cfg["model_path"] = os.path.join(_DMS_PATH, emo_path)
        
        try:
            emotion_detector = EmotionDetector(emo_cfg) if _EMO_OK else None
        except Exception as _e:
            print(f"[DMSBridge] EmotionDetector init failed: {_e}"); emotion_detector = None

        mp_hands = None
        if _MP_OK:
            try:
                mp_hands = mp.solutions.hands.Hands(
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            except Exception:
                pass

        try:
            from modules.dms_tuner_gui import TunerGUI
            self._tuner = TunerGUI(cfg_full, {
                "Face Mesh": True,
                "Dashboard": True,
                "Emotion AI": True,
                "Hands Tracker": True,
                "Multi-Face Reject": True,
                "Strict Gesture": True,
                "Thumb Bypass": True,
                "Fatigue Score": True,
                "Session Logging": True,
                "Microsleep": True,
                "Night Mode": True,
                "Heart Rate": True,
                "Breath Rate": True,
                "Visual: Drowsy": True,
                "Audio: Drowsy": True,
                "Visual: Yawn": True,
                "Audio: Yawn": True,
                "Visual: Blink": True,
                "Audio: Blink": True,
                "Visual: Distract": True,
                "Audio: Distract": True,
                "Visual: Face Lost": True,
                "Audio: Face Lost": True,
                "Visual: HR": True,
                "Audio: HR": True,
                "Visual: BR": True,
                "Audio: BR": True,
                "Visual: Lane": True,
                "Audio: Lane": True
            })
        except Exception as e:
            print(f"[DMSBridge] Failed to load TunerGUI: {e}")
            self._tuner = None

        core_scorer  = _CoreFatigueScorer()
        
        try:
            audio_engine = DMSAudioEngine()
        except Exception as _e:
            print(f"[DMSBridge] AudioEngine init failed: {_e}")

        escalation_sm = None

        attention_scorer = _AttentionScorer()
        session_log      = None
        try:
            session_log = _SessionLogger()
        except Exception as _e:
            print(f"[DMSBridge] SessionLogger init failed: {_e}")

        try:
            rppg_monitor   = RPPGMonitor(fps=30)   if _RPPG_OK else None
            breath_monitor = BreathMonitor(fps=30) if _RPPG_OK else None
        except Exception as _e:
            print(f"[DMSBridge] rPPG init failed: {_e}"); rppg_monitor = breath_monitor = None

        try:
            multi_face_det = MultiFaceDetector(min_conf=0.5, every_n=5) \
                             if _FACE_OK and MultiFaceDetector else None
        except Exception as _e:
            print(f"[DMSBridge] MultiFaceDetector init failed: {_e}"); multi_face_det = None

        pipeline = _ParallelPipeline(object_detector, emotion_detector, mp_hands)

        # ── Camera ────────────────────────────────────────────────────────────
        cap = None
        if not self._offline_mode:
            try:
                cap = _ThreadedCamera(self._cam_idx, DMS_W, DMS_H)
            except Exception as _e:
                print(f"[DMSBridge] Camera open failed (cam_idx={self._cam_idx}): {_e}")
                return
            # Wait up to 2 s for first real frame — VideoCapture.isOpened() lies on Windows
            for _t in range(40):
                time.sleep(0.05)
                if cap.ret:
                    break
            else:
                print(f"[DMSBridge] WARNING: no frames from camera {self._cam_idx} after 2 s.")
                print(f"[DMSBridge]   → try:  python carla_dms_main.py --dms-cam 1")
                # Keep running — camera may arrive late (USB enumeration) or user may replug

        # ── History & state ───────────────────────────────────────────────────
        ear_hist  = deque(maxlen=120)
        mar_hist  = deque(maxlen=120)
        pcl_hist  = deque(maxlen=120)
        fps_hist  = deque(maxlen=60)
        blink_ts  = deque()
        pcl_buf   = deque()
        event_log = deque(maxlen=14)

        _gaze_history  = deque(maxlen=9)
        _yaw_history   = deque(maxlen=7)
        _pitch_history = deque(maxlen=7)
        _roll_history  = deque(maxlen=7)
        _blink_buf     = deque(maxlen=5)
        _yawn_mar_buf  = deque(maxlen=5)

        _hr_bpm = _hr_conf = _br_bpm = _br_conf = 0
        _t_hr_alert = _t_br_alert = 0.0

        t_drowsy_start = t_distract_start = t_yawn_start = t_hand_start = 0.0
        t_no_face_start = t_gesture_suppress = 0.0
        is_blinking = False
        _eye_close_start = 0.0
        _is_eyes_closed  = False
        _microsleep_count = 0

        prev_alarms         = {"drowsy": False, "distracted": False,
                               "phone": False, "hand": False, "no_face": False}
        session_alerts_total = 0
        _attention_score    = 100
        _posture_status     = "OK"
        _seatbelt_on        = False
        _seatbelt_confirm   = 0
        _passenger_count    = 0
        _escalation_level   = 0
        _frame_count        = 0

        smooth_fps    = 30
        prev_time     = time.time()
        session_start = time.time()

        canvas = np.zeros((DMS_H, DMS_W, 3), dtype=np.uint8)

        def log_event(msg, color, event_key=""):
            nonlocal session_alerts_total
            event_log.appendleft((time.strftime("%H:%M:%S"), msg, color))
            if event_key:
                session_alerts_total += 1
                try:
                    if session_log: session_log.log(event_key, {"msg": msg})
                except Exception:
                    pass

        log_event("DMS online — CARLA integration active", C["green"], "BOOT")

        # ── Main loop ─────────────────────────────────────────────────────────
        _no_frame_warn = 0
        while self._running:
            # Periodic GC collection to prevent memory leaks from ML models
            if _frame_count % 1000 == 1:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            if self._request_reset:
                self._request_reset = False
                core_scorer = _CoreFatigueScorer()
                attention_scorer = _AttentionScorer()
                _microsleep_count = 0
                _attention_score = 100
                session_alerts_total = 0
                event_log.clear()
                ear_hist.clear()
                mar_hist.clear()
                pcl_hist.clear()
                blink_ts.clear()
                pcl_buf.clear()
                t_drowsy_start = t_distract_start = t_yawn_start = t_hand_start = 0.0
                t_no_face_start = t_gesture_suppress = 0.0
                _eye_close_start = 0.0
                _is_eyes_closed = False
                log_event("SCORES RESET (Experiment Start)", C["cyan"], "RESET")

            now = time.time()
            
            with self._lock:
                current_speed = self._vehicle_speed

            if hasattr(self, "_tuner") and self._tuner:
                tp = self._tuner.state.get("params", {})
                if tp:
                    EAR_TH  = tp.get("EAR Sens", 22) / 100.0
                    MAR_TH  = tp.get("MAR Sens", 50) / 100.0
                    YAW_MIN = tp.get("Yaw Min", -30)
                    YAW_MAX = tp.get("Yaw Max",  30)
                    PITCH_MIN = tp.get("Pitch Min", -20)
                    PITCH_MAX = tp.get("Pitch Max",  20)
                    ROLL_MIN  = tp.get("Roll Min", -25)
                    ROLL_MAX  = tp.get("Roll Max",  25)
                    EAR_TIME  = tp.get("EAR Time (ds)", 15) / 10.0
                    MAR_TIME  = tp.get("MAR Time (ds)", 15) / 10.0
                    YAW_TIME  = tp.get("Yaw Time (ds)", 20) / 10.0
                    MAX_BPM   = tp.get("Max BPM", 30)
                    HND_TIME  = tp.get("Hand (ds)", 30) / 10.0
                    MICROSLEEP_MIN_S = tp.get("Sleep Min (ds)", 5) / 10.0
                    MICROSLEEP_MAX_S = tp.get("Sleep Max (ds)", 15) / 10.0
                    HR_HIGH   = tp.get("HR High", 110)
                    BR_LOW    = tp.get("BR Low", 8)
                    BR_HIGH   = tp.get("BR High", 25)

                EAR_TH_ADJ = EAR_TH
                YAW_MIN_ADJ, YAW_MAX_ADJ = YAW_MIN, YAW_MAX
                if current_speed >= 100:
                    EAR_TH_ADJ += 0.03
                    YAW_MIN_ADJ = min(YAW_MIN + 8, -15)
                    YAW_MAX_ADJ = max(YAW_MAX - 8,  15)
                elif current_speed >= 60:
                    EAR_TH_ADJ += 0.015
                    YAW_MIN_ADJ = min(YAW_MIN + 4, -20)
                    YAW_MAX_ADJ = max(YAW_MAX - 4,  20)

            ret, raw = False, None
            if self._offline_mode:
                with self._lock:
                    if self._offline_frame is not None:
                        ret, raw = True, self._offline_frame.copy()
                        self._offline_frame = None
                if not ret:
                    time.sleep(0.005)
                    continue
            else:
                ret, raw = cap.read()
                
            if not ret or raw is None:
                _no_frame_warn += 1
                if _no_frame_warn == 200 and not self._offline_mode:   # ~2s at 100Hz sleep
                    print("[DMSBridge] WARNING: webcam not delivering frames "
                          f"(cam_idx={self._cam_idx}). Check camera connection.")
                time.sleep(0.01)
                continue
            _no_frame_warn = 0

            try:
                raw = cv2.flip(raw, 1)
                # Fill the full canvas — same as main_inference.py
                # center-crop to target AR so the face fills the background
                ch, cw = raw.shape[:2]
                target_ar = DMS_W / DMS_H
                src_ar    = cw / ch
                if src_ar > target_ar:
                    # wider than target — crop left/right
                    crop_w   = int(ch * target_ar)
                    cx_start = (cw - crop_w) // 2
                    raw_fit  = raw[:, cx_start:cx_start + crop_w]
                else:
                    # taller than target — crop top/bottom
                    crop_h   = int(cw / target_ar)
                    cy_start = (ch - crop_h) // 2
                    raw_fit  = raw[cy_start:cy_start + crop_h, :]
                canvas[:] = cv2.resize(raw_fit, (DMS_W, DMS_H))
                frame = canvas
                nw, nh = DMS_W, DMS_H
                xo, yo = 0, 0
            except Exception as _e:
                # Log only once per 100 errors to avoid console spam/WinError 6
                if _frame_count % 100 == 0:
                    print(f"[DMSBridge] Frame processing error: {_e}")
                time.sleep(0.01)
                continue

            # Publish webcam immediately — WIN_DMS shows live video even if panels crash
            # (REMOVED bare canvas publishing to fix blinking GUI issue)
            # with self._lock:
            #     self._canvas = canvas.copy()

            # Night mode
            night_mode = False
            try:
                gray_mean = np.mean(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY))
                night_mode = bool(gray_mean < 45)
            except Exception:
                pass

            # ── Face mesh ─────────────────────────────────────────────────────
            left_eye = right_eye = mouth = face_box = lm = None
            _passenger_rejected = False
            if face_analyzer is not None:
                try:
                    left_eye, right_eye, mouth, face_box, lm = \
                        face_analyzer.extract_features(frame)
                        
                    if face_box is not None:
                        bx, by, bw, bh = face_box
                        cx = bx + bw / 2
                        frame_w = frame.shape[1]
                        
                        # Fetch toggle for rejection
                        mfr_on = self._tuner.toggles.get("Multi-Face Reject", True) if self._tuner else True
                        
                        # Reject faces that are small (background) or far right (passenger seat)
                        if mfr_on and (bw < frame_w * 0.15 or cx > frame_w * 0.65):
                            _passenger_rejected = True
                            left_eye = right_eye = mouth = face_box = lm = None
                except Exception:
                    pass

            # Apply tracking hold (anti-flicker) for Face Mesh under high CPU load
            if lm is not None:
                self._last_lm = lm
                self._last_face_box = face_box
                self._last_left_eye = left_eye
                self._last_right_eye = right_eye
                self._last_mouth = mouth
                self._missed_frames = 0
            else:
                self._missed_frames = getattr(self, '_missed_frames', 0) + 1
                if self._missed_frames <= 5 and hasattr(self, '_last_lm') and self._last_lm is not None:
                    # Hold previous frame data for up to 5 frames (~150ms) to bridge CPU stutters
                    lm = self._last_lm
                    face_box = self._last_face_box
                    left_eye = self._last_left_eye
                    right_eye = self._last_right_eye
                    mouth = self._last_mouth
                else:
                    self._last_lm = None  # Clear cache after 5 missed frames

            # ── Pipe target (640 for YOLO) ────────────────────────────────────
            _pw = min(640, frame.shape[1])
            _ph = int(frame.shape[0] * (_pw / frame.shape[1]))
            small = cv2.resize(frame, (_pw, _ph)) if _pw < frame.shape[1] else frame.copy()

            face_crop = forehead_roi = None
            if face_box:
                sx = _pw / DMS_W; sy = _ph / DMS_H
                fx1 = max(0,   int(face_box[0] * sx))
                fy1 = max(0,   int(face_box[1] * sy))
                fx2 = min(_pw, int(face_box[2] * sx))
                fy2 = min(_ph, int(face_box[3] * sy))
                if fx2 > fx1 and fy2 > fy1:
                    face_crop = small[fy1:fy2, fx1:fx2]
                    fh        = fy2 - fy1
                    frow_end  = fy1 + max(4, int(fh * 0.30))
                    forehead_roi = small[fy1:frow_end, fx1:fx2]

            # ── rPPG / breath ─────────────────────────────────────────────────
            hr_alarm = br_alarm = False
            if rppg_monitor and forehead_roi is not None:
                try:
                    _hr_bpm, _hr_conf = rppg_monitor.update(forehead_roi, smooth_fps)
                    if _hr_bpm > 0 and _hr_conf > 0.3:
                        if _hr_bpm > HR_HIGH:
                            if _t_hr_alert == 0: _t_hr_alert = now
                            elif (now - _t_hr_alert) > 20.0: hr_alarm = True
                        else:
                            _t_hr_alert = 0
                except Exception:
                    pass
            if breath_monitor and forehead_roi is not None:
                try:
                    _br_bpm, _br_conf = breath_monitor.update(forehead_roi, smooth_fps)
                    if _br_bpm > 0 and _br_conf > 0.3:
                        if _br_bpm < BR_LOW or _br_bpm > BR_HIGH:
                            if _t_br_alert == 0: _t_br_alert = now
                            elif (now - _t_br_alert) > 20.0: br_alarm = True
                        else:
                            _t_br_alert = 0
                except Exception:
                    pass

            # ── Parallel pipeline ─────────────────────────────────────────────
            pipeline.submit_async(small, face_crop=face_crop)
            res = pipeline.get()
            objects_detected = res.get("objects", [])
            emotion_status   = res.get("emotion", "NEUTRAL")
            hands_result     = res.get("hands")

            # ── YOLO rendering ────────────────────────────────────────────────
            phone_detected = False
            object_label = "NONE"
            for d in objects_detected:
                x1, y1, x2, y2 = d["box"]
                sx = DMS_W / _pw; sy2 = DMS_H / _ph
                x1, y1 = int(x1*sx), int(y1*sy2)
                x2, y2 = int(x2*sx), int(y2*sy2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), d["color"], 3)
                cv2.putText(frame, f"{d['label']}  {d.get('conf', 0):.0%}",
                            (x1, y1-10), FONT, .5, d["color"], 1, cv2.LINE_AA)
                if d["label"] in ("PHONE", "ITEM", "FOOD", "BEVERAGE"):
                    phone_detected = True
                    object_label = d["label"]

            toggles = self._tuner.toggles if self._tuner else {}
            strict_gesture = toggles.get("Strict Gesture", True)
            thumb_bypass = toggles.get("Thumb Bypass", True)
            hands_tracker = toggles.get("Hands Tracker", True)

            # ── Gesture ───────────────────────────────────────────────────────
            gesture_active, dbg = _detect_thumbs_up(hands_result, DMS_W, DMS_H)
            gesture_obstructs   = False
            if gesture_active and dbg:
                t_tip, t_base, f_tips = dbg
                if strict_gesture and face_box and (face_box[0] < t_tip[0] < face_box[2]
                                 and face_box[1] < t_tip[1] < face_box[3]):
                    gesture_active = False; gesture_obstructs = True
                elif thumb_bypass:
                    t_gesture_suppress = now + 5.0
                    cv2.line(frame, t_tip, t_base, C["green"], 2)
                    cv2.circle(frame, t_tip, 6, C["green"], -1)
                    for f in f_tips:
                        cv2.circle(frame, f, 4, C["red"], -1)
                    cv2.putText(frame, "THUMBS-UP: ALERTS SUPPRESSED",
                                (t_tip[0]+15, t_tip[1]), FONTS, .45, C["green"], 1, cv2.LINE_AA)

            # ── Driving style ─────────────────────────────────────────────────
            if emotion_status in ("STRESSED/AGITATED",):
                driving_style, style_col = "AGGRESSIVE", C["red"]
            elif emotion_status in ("SAD",):
                driving_style, style_col = "DISTRACTED", C["orange"]
            elif emotion_status in ("SMILING",):
                driving_style, style_col = "RELAXED",    C["green"]
            elif emotion_status == "NEUTRAL":
                driving_style, style_col = "FOCUSED",    C["cyan"]
            else:
                driving_style, style_col = "UNKNOWN",    C["dim"]

            # ── Hands / face obstruction ──────────────────────────────────────
            hand_in_face = gesture_obstructs
            hand_alarm   = False
            face_reason  = "NOMINAL"

            if hands_tracker and not hand_in_face and hands_result and hands_result.multi_hand_landmarks:
                for hl in hands_result.multi_hand_landmarks:
                    for a, b in _HAND_CONNECTIONS:
                        pa = (int(hl.landmark[a].x * DMS_W),
                              int(hl.landmark[a].y * DMS_H))
                        pb = (int(hl.landmark[b].x * DMS_W),
                              int(hl.landmark[b].y * DMS_H))
                        cv2.line(frame, pa, pb, (60, 160, 220), 1, cv2.LINE_AA)
                    for i, hlm in enumerate(hl.landmark):
                        px = int(hlm.x * DMS_W); py = int(hlm.y * DMS_H)
                        r  = 5 if i in (4, 8, 12, 16, 20) else 3
                        col = (100, 220, 255) if i in (4, 8, 12, 16, 20) else (60, 160, 220)
                        cv2.circle(frame, (px, py), r, col, -1, cv2.LINE_AA)
                    hx = int(hl.landmark[8].x * DMS_W)
                    hy = int(hl.landmark[8].y * DMS_H)
                    if face_box and (face_box[0] < hx < face_box[2]
                                     and face_box[1] < hy < face_box[3]):
                        hand_in_face = True

            if hand_in_face:
                if t_hand_start == 0: t_hand_start = now
                elif (now - t_hand_start) > HND_TIME: hand_alarm = True
                face_reason = "FACE OBSTRUCTED"
            else:
                t_hand_start = 0

            # ── Face metrics ──────────────────────────────────────────────────
            avg_ear = 0.35; left_ear = 0.35; right_ear = 0.35
            mar = pitch = yaw = roll = bpm = 0; perclos = 0.0; gaze_zone = "—"
            gh = gv = 0.0
            drowsy_alarm = distracted_alarm = yawn_alarm = blink_alarm = no_face_alarm = False
            pose_distracted = False

            if lm:
                t_no_face_start = 0
                if calculate_ear and left_eye and right_eye:
                    left_ear  = calculate_ear(left_eye)
                    right_ear = calculate_ear(right_eye)
                    avg_ear   = (left_ear + right_ear) / 2.0
                ear_hist.append(avg_ear)

                if avg_ear < EAR_TH_ADJ:
                    if t_drowsy_start == 0: t_drowsy_start = now
                    elif (now - t_drowsy_start) > EAR_TIME: drowsy_alarm = True
                    if not is_blinking:
                        is_blinking = True; _eye_close_start = now; _is_eyes_closed = True
                else:
                    t_drowsy_start = 0
                    if is_blinking:
                        is_blinking = False; blink_ts.append(now)
                    if _is_eyes_closed:
                        duration = now - _eye_close_start
                        if MICROSLEEP_MIN_S <= duration < MICROSLEEP_MAX_S:
                            _microsleep_count += 1
                            log_event(f"MICROSLEEP #{_microsleep_count} ({duration:.2f}s)",
                                      C["orange"], "MICROSLEEP")
                    _is_eyes_closed = False

                while blink_ts and now - blink_ts[0] > 60.0: blink_ts.popleft()
                bpm = len(blink_ts)
                if bpm > MAX_BPM: blink_alarm = True

                pcl_buf.append((now, 1 if avg_ear < EAR_TH_ADJ else 0))
                while pcl_buf and now - pcl_buf[0][0] > 20.0: pcl_buf.popleft()
                perclos = (sum(b[1] for b in pcl_buf) / len(pcl_buf) * 100) if pcl_buf else 0
                pcl_hist.append(perclos)

                if calculate_mar_3d and mouth:
                    try: mar = calculate_mar_3d(lm, face_analyzer.MOUTH, nw, nh)
                    except Exception:
                        if calculate_mar: mar = calculate_mar(mouth)
                elif calculate_mar and mouth:
                    mar = calculate_mar(mouth)
                mar_hist.append(mar)

                _yawn_mar_buf.append(1 if mar > MAR_TH else 0)
                yawn_vote = sum(_yawn_mar_buf) >= max(1, len(_yawn_mar_buf) // 2 + 1)

                if yawn_vote:
                    if t_yawn_start == 0: t_yawn_start = now
                    elif (now - t_yawn_start) > MAR_TIME: yawn_alarm = True
                else:
                    t_yawn_start = 0

                try:
                    pitch, yaw, roll = face_analyzer.get_head_pose(frame, lm)
                except Exception:
                    pitch = yaw = roll = 0.0

                _yaw_history.append(yaw);   _pitch_history.append(pitch)
                _roll_history.append(roll)
                s_yaw   = sum(_yaw_history)   / len(_yaw_history)
                s_pitch = sum(_pitch_history) / len(_pitch_history)
                s_roll  = sum(_roll_history)  / len(_roll_history)
                pose_distracted = (s_yaw < YAW_MIN_ADJ or s_yaw > YAW_MAX_ADJ
                                   or s_pitch < PITCH_MIN or s_pitch > PITCH_MAX
                                   or s_roll < ROLL_MIN or s_roll > ROLL_MAX)
                if pose_distracted:
                    if t_distract_start == 0: t_distract_start = now
                    elif (now - t_distract_start) > YAW_TIME: distracted_alarm = True
                else:
                    t_distract_start = 0

                try:
                    _, _, raw_gaze = face_analyzer.get_gaze(frame, lm)
                    # Map head yaw to horizontal gaze for accurate head tracking feedback
                    gh = float(np.clip(yaw / 30.0, -1.0, 1.0))
                    # Track eye lids (EAR) to move the marker vertically
                    gv = float(np.clip((0.28 - avg_ear) * 6.0, -1.0, 1.0))
                except Exception:
                    gh, gv, raw_gaze = 0.0, 0.0, "—"
                _gaze_history.append(raw_gaze)
                gaze_zone = max(set(_gaze_history), key=_gaze_history.count)

                # Face mesh overlay
                ear_col = (60,  230, 240)
                mar_col_line = (30, 165, 255)
                if left_eye and right_eye:
                    cv2.polylines(frame, [np.array(left_eye)],  True, ear_col, 1, cv2.LINE_AA)
                    cv2.polylines(frame, [np.array(right_eye)], True, ear_col, 1, cv2.LINE_AA)
                    for pt in left_eye + right_eye:
                        cv2.circle(frame, pt, 3, ear_col, -1, cv2.LINE_AA)
                if mouth:
                    cv2.polylines(frame, [np.array(mouth)], True, mar_col_line, 1, cv2.LINE_AA)
                    for pt in mouth:
                        cv2.circle(frame, pt, 3, mar_col_line, -1, cv2.LINE_AA)

                # All 468 landmarks — unified soft-teal dot mesh
                lm_col = (100, 200, 160)
                fh_f, fw_f = frame.shape[:2]
                all_pts = [(int(lm[i].x * fw_f), int(lm[i].y * fh_f))      
                           for i in range(min(468, len(lm)))]
                for pt in all_pts:
                    cv2.circle(frame, pt, 1, lm_col, -1, cv2.LINE_AA)

                draw_face_reticle(frame, face_box, DMS_W, DMS_H,
                                  alarm=drowsy_alarm or hand_alarm)
                cv2.putText(frame, "CARLA DMS",
                            (max(0, face_box[0]), max(0, face_box[1] - 15)),
                            FONTS, .45, C["accent"], 1, cv2.LINE_AA)
                cv2.putText(frame, f"L:{left_ear:.2f}  R:{right_ear:.2f}",
                            (max(0, face_box[0]), max(0, face_box[1] - 28)),
                            FONTS, .40, C["cyan"], 1, cv2.LINE_AA)
            else:
                if _passenger_rejected:
                    face_reason = "PASSENGER REJECTED"
                elif face_reason == "NOMINAL":
                    try:
                        face_reason = ("LOW LIGHTING"
                                       if np.mean(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)) < 40
                                       else "TRACKING LOST")
                    except Exception:
                        face_reason = "TRACKING LOST"
                if t_no_face_start == 0:
                    t_no_face_start = now
                elif (now - t_no_face_start) > 3.0:
                    no_face_alarm = True

            # ── Scoring ───────────────────────────────────────────────────────
            fatigue = core_scorer.update(perclos, bpm, mar, MAR_TH, MAX_BPM)
            if audio_scorer:
                try: audio_scorer.update(perclos, bpm, mar, MAR_TH, MAX_BPM)
                except Exception: pass

            _attention_score = attention_scorer.update(gaze_zone, fatigue, distracted_alarm)

            if multi_face_det:
                try: _, _passenger_count = multi_face_det.process(frame)
                except Exception: pass

            if escalation_sm:
                try:
                    any_alert = (drowsy_alarm or distracted_alarm or phone_detected
                                 or hand_alarm or no_face_alarm)
                    if any_alert: escalation_sm.trigger()
                    escalation_sm.reset_check(avg_ear, EAR_TH_ADJ, gaze_zone)
                    _escalation_level = escalation_sm.update()
                except Exception:
                    pass

            # Gesture suppression
            if now < t_gesture_suppress:
                drowsy_alarm = distracted_alarm = yawn_alarm = blink_alarm = False
                hand_alarm = hr_alarm = br_alarm = False

            # ── Event log (edge-triggered) & Audio (level-triggered) ──────────
            toggles = self._tuner.toggles if self._tuner else {}
            
            # Apply Master Toggles (Supresses all visual logging and audio)
            if not toggles.get("Visual: Drowsy", True): drowsy_alarm = False
            if not toggles.get("Visual: Distract", True): distracted_alarm = False; phone_detected = False
            if not toggles.get("Visual: Face Lost", True): hand_alarm = False; no_face_alarm = False
            if not toggles.get("Visual: HR", True): hr_alarm = False
            if not toggles.get("Visual: BR", True): br_alarm = False
            if not toggles.get("Visual: Yawn", True): yawn_alarm = False
            if not toggles.get("Visual: Blink", True): blink_alarm = False
            
            if drowsy_alarm:
                if not prev_alarms.get("drowsy"):
                    log_event("CRITICAL: Drowsiness Detected", C["red"], "DROWSY")
                if audio_engine and toggles.get("Audio: Drowsy", True): 
                    audio_engine.say("Drowsiness Detected. Please Wake Up.")
                    
            if distracted_alarm:
                if not prev_alarms.get("distracted"):
                    log_event("WARNING: Head turned away", C["orange"], "DISTRACTED")
                if audio_engine and toggles.get("Audio: Distract", True): 
                    audio_engine.say("Driver Distracted. Keep eyes on road.")
                    
            if phone_detected:
                if not prev_alarms.get("phone"):
                    log_event("VIOLATION: Distraction Item", C["purple"], "PHONE")
                if audio_engine and toggles.get("Audio: Distract", True): 
                    audio_engine.say("Phone usage detected.")
                    
            if hand_alarm:
                if not prev_alarms.get("hand"):
                    log_event("WARNING: Face Obstructed", C["orange"], "HAND_OBSTRUCT")
                if audio_engine and toggles.get("Audio: Face Lost", True): 
                    audio_engine.say("Camera obstructed.")
                    
            if no_face_alarm:
                if not prev_alarms.get("no_face"):
                    log_event("CRITICAL: Face Tracking Lost", C["red"], "NO_FACE")
                if audio_engine and toggles.get("Audio: Face Lost", True): 
                    audio_engine.say("Face tracking lost.")
                    
            if hr_alarm:
                if not prev_alarms.get("hr"):
                    log_event(f"WARNING: High HR {_hr_bpm} BPM", C["orange"], "HR_HIGH")
                if audio_engine and toggles.get("Audio: HR", True):
                    audio_engine.say("Warning. Heart rate high.")
                    
            if br_alarm:
                if not prev_alarms.get("br"):
                    log_event(f"WARNING: Abnormal BR {_br_bpm}", C["orange"], "BR_ANOM")
                if audio_engine and toggles.get("Audio: BR", True):
                    audio_engine.say("Warning. Breathing abnormal.")
                    
            if yawn_alarm:
                if not prev_alarms.get("yawn"):
                    log_event("WARNING: Frequent Yawning", C["orange"], "YAWN")
                if audio_engine and toggles.get("Audio: Yawn", True):
                    audio_engine.say("Driver Yawning.")
                    
            if blink_alarm:
                if not prev_alarms.get("blink"):
                    log_event("WARNING: High Blink Rate", C["orange"], "BLINK")
                if audio_engine and toggles.get("Audio: Blink", True):
                    audio_engine.say("High blink rate detected.")

            prev_alarms = {
                "drowsy": drowsy_alarm, "distracted": distracted_alarm,
                "phone": phone_detected, "hand": hand_alarm,
                "no_face": no_face_alarm, "hr": hr_alarm, "br": br_alarm,
                "yawn": yawn_alarm, "blink": blink_alarm
            }

            # ── FPS ───────────────────────────────────────────────────────────
            _frame_count += 1
            dt = now - prev_time; prev_time = now
            if dt > 0: fps_hist.append(1.0 / dt)
            smooth_fps = int(sum(fps_hist) / len(fps_hist)) if fps_hist else 0
            _pulse = (_frame_count // 8) % 2 == 0
            session_elapsed = int(now - session_start)
            sm, ss = divmod(session_elapsed, 60)

            # ── Derived alert ─────────────────────────────────────────────────
            active_alarm = (drowsy_alarm or blink_alarm or hand_alarm
                            or distracted_alarm or yawn_alarm or phone_detected
                            or no_face_alarm or hr_alarm or br_alarm)
            if active_alarm:
                if   drowsy_alarm:      atxt, acol = "CRITICAL  —  DROWSINESS DETECTED",         C["red"]
                elif blink_alarm:       atxt, acol = "FATIGUE   —  HIGH BLINK RATE",              C["red"]
                elif hand_alarm:        atxt, acol = "CRITICAL  —  FACE OBSTRUCTED",              C["red"]
                elif no_face_alarm:     atxt, acol = "CRITICAL  —  FACE TRACKING LOST",           C["red"]
                elif phone_detected:    atxt, acol = "WARNING   —  DISTRACTION ITEM",             C["purple"]
                elif distracted_alarm:  atxt, acol = "WARNING   —  DRIVER DISTRACTED",            C["orange"]
                elif hr_alarm:          atxt, acol = f"WARNING   —  HIGH HEART RATE  {_hr_bpm}",  C["orange"]
                elif br_alarm:          atxt, acol = f"WARNING   —  ABNORMAL BREATH  {_br_bpm}",  C["orange"]
                else:                   atxt, acol = "WARNING   —  YAWN / FATIGUE SIGN",           C["orange"]
            else:
                atxt, acol = "", C["green"]

            # ── Colour helpers ────────────────────────────────────────────────
            fps_col  = C["green"] if smooth_fps >= 20 else C["orange"] if smooth_fps >= 10 else C["red"]
            ear_col2 = C["red"]   if avg_ear < EAR_TH_ADJ  else C["cyan"]
            mar_col2 = C["orange"] if mar > MAR_TH      else C["dim"]
            pcl_col  = C["green"] if perclos < 15 else C["orange"] if perclos < 30 else C["red"]
            bpm_col  = C["green"] if bpm < MAX_BPM else C["red"]
            gaze_col = C["green"] if gaze_zone == "FORWARD" else C["orange"]
            yw_c     = C["red"] if (yaw < YAW_MIN_ADJ or yaw > YAW_MAX_ADJ) else C["cyan"]
            pt_c     = C["red"] if (pitch < PITCH_MIN or pitch > PITCH_MAX) else C["cyan"]
            rl_c     = C["red"] if (roll < ROLL_MIN or roll > ROLL_MAX)   else C["cyan"]
            hr_c     = C["green"] if 55 <= _hr_bpm <= 100 else C["orange"]
            br_c     = C["green"] if 10 <= _br_bpm <= 20  else C["orange"]
            fat_c    = C["green"] if fatigue < 40 else C["orange"] if fatigue < 70 else C["red"]
            ms_col   = C["green"] if _microsleep_count == 0 else C["orange"]
            att_col  = C["green"] if _attention_score >= 70 else C["orange"] if _attention_score >= 40 else C["red"]
            esc_col  = C["green"] if _escalation_level == 0 else C["orange"] if _escalation_level <= 2 else C["red"]

            # ════════════════════════════════════════════════════════════════
            # DASHBOARD PANELS
            # ════════════════════════════════════════════════════════════════
            LX, LW = 14, 322
            RX      = DMS_W - 326
            RW      = 312
            P_TOP   = 52
            INNER_W = LW - 16

            # ── LEFT PANEL 1: BIOMETRIC SIGNALS ──────────────────────────────
            P1_H = 300
            draw_panel_pro(frame, LX, P_TOP, LW, P1_H, "BIOMETRIC  SIGNALS",
                           bar_color=ear_col2 if avg_ear < EAR_TH_ADJ else C["accent"])
            row_x = LX + 8; row_w = INNER_W
            gy = P_TOP + 30
            cv2.putText(frame, "EAR", (row_x, gy), FONTS, .32, C["dim"], 1, cv2.LINE_AA)
            cv2.putText(frame, f"{avg_ear:.3f}", (row_x+38, gy), FONTS, .45, ear_col2, 1, cv2.LINE_AA)
            cv2.putText(frame, "CLOSED" if avg_ear < EAR_TH_ADJ else "OPEN",
                        (row_x+110, gy), FONTS, .34,
                        C["red"] if avg_ear < EAR_TH_ADJ else C["green"], 1, cv2.LINE_AA)
            draw_value_bar(frame, row_x, gy+4, row_w, avg_ear, 0.5, ear_col2, 5)
            draw_graph(frame, row_x, gy+12, row_w, 52, list(ear_hist), .5, C["cyan"], EAR_TH_ADJ)
            draw_divider(frame, LX+6, gy+68, LW-12)

            gy += 74
            cv2.putText(frame, "MAR", (row_x, gy), FONTS, .32, C["dim"], 1, cv2.LINE_AA)
            cv2.putText(frame, f"{mar:.3f}", (row_x+38, gy), FONTS, .45, mar_col2, 1, cv2.LINE_AA)
            cv2.putText(frame, "YAWN" if mar > MAR_TH else "CLOSED",
                        (row_x+110, gy), FONTS, .34,
                        C["orange"] if mar > MAR_TH else C["dim"], 1, cv2.LINE_AA)
            draw_value_bar(frame, row_x, gy+4, row_w, mar, 1.0, C["orange"], 5)
            draw_graph(frame, row_x, gy+12, row_w, 52, list(mar_hist), 1., C["orange"], MAR_TH)
            draw_divider(frame, LX+6, gy+68, LW-12)

            gy += 74
            cv2.putText(frame, "PERCLOS", (row_x, gy), FONTS, .32, C["dim"], 1, cv2.LINE_AA)
            cv2.putText(frame, f"{perclos:.1f}%", (row_x+66, gy), FONTS, .45, pcl_col, 1, cv2.LINE_AA)
            draw_trend_arrow(frame, row_x+138, gy, pcl_hist, "")
            draw_value_bar(frame, row_x, gy+4, row_w, perclos, 100, pcl_col, 5)
            draw_graph(frame, row_x, gy+12, row_w, 48, list(pcl_hist), 100., pcl_col, 15.)

            gy = P_TOP + P1_H - 22
            cv2.putText(frame, f"BLINK  {bpm}/min", (row_x, gy), FONTS, .36, bpm_col, 1, cv2.LINE_AA)
            cv2.putText(frame, f"uSLEEP  {_microsleep_count}", (row_x+148, gy), FONTS, .36, ms_col, 1, cv2.LINE_AA)

            # ── LEFT PANEL 2: COGNITIVE PROFILE ──────────────────────────────
            P2_Y = P_TOP + P1_H + 6
            P2_H = 258
            draw_panel_pro(frame, LX, P2_Y, LW, P2_H, "COGNITIVE  PROFILE")
            draw_gauge(frame, LX+54,  P2_Y+66, 34, min(bpm, 60), 60, bpm_col, "BLINK")
            draw_gauge(frame, LX+161, P2_Y+66, 34, perclos, 100, pcl_col, "PERCLOS")
            draw_gauge(frame, LX+268, P2_Y+66, 34, min(fatigue, 100), 100, fat_c, "FATIGUE")

            draw_head_pose_indicator(frame, LX+6, P2_Y+104, 68, yaw, pitch)
            py2 = P2_Y + 106
            cv2.putText(frame, f"YAW  {int(yaw):+d}°",   (LX+84, py2+10), FONTS, .38, yw_c, 1, cv2.LINE_AA)
            cv2.putText(frame, f"PTCH {int(pitch):+d}°", (LX+84, py2+28), FONTS, .38, pt_c, 1, cv2.LINE_AA)
            cv2.putText(frame, f"ROLL {int(roll):+d}°",  (LX+84, py2+46), FONTS, .38, rl_c, 1, cv2.LINE_AA)
            cv2.putText(frame, f"GAZE: {gaze_zone}",     (LX+84, py2+66), FONTS, .40, gaze_col, 1, cv2.LINE_AA)
            draw_divider(frame, LX+6, py2+74, LW-12)

            emo_y = py2 + 90
            cv2.putText(frame, "EMOTION:", (row_x, emo_y), FONTS, .32, C["dim"], 1, cv2.LINE_AA)
            cv2.putText(frame, emotion_status, (row_x+70, emo_y), FONTS, .38, C["white"], 1, cv2.LINE_AA)
            cv2.putText(frame, "STYLE:",   (row_x, emo_y+18), FONTS, .32, C["dim"], 1, cv2.LINE_AA)
            cv2.putText(frame, driving_style, (row_x+70, emo_y+18), FONT, .44, style_col, 1, cv2.LINE_AA)
            draw_divider(frame, LX+6, emo_y+24, LW-12)

            bio_y = P2_Y + P2_H - 60
            hr_txt = f"HR  {_hr_bpm} BPM" if _hr_bpm else "HR  warming up…"
            cv2.putText(frame, hr_txt, (row_x, bio_y), FONTS, .38,
                        hr_c if _hr_bpm else C["dim"], 1, cv2.LINE_AA)
            bio_y += 20
            br_txt = f"BR  {_br_bpm} BrPM" if _br_bpm else "BR  warming up…"
            cv2.putText(frame, br_txt, (row_x, bio_y), FONTS, .38,
                        br_c if _br_bpm else C["dim"], 1, cv2.LINE_AA)
            draw_fatigue_bar(frame, row_x, P2_Y+P2_H-18, INNER_W, fatigue)

            if night_mode:
                cv2.rectangle(frame, (LX+INNER_W-82, P2_Y+P2_H-38),
                              (LX+INNER_W+8, P2_Y+P2_H-22), (25, 34, 55), -1)
                cv2.putText(frame, "NIGHT MODE", (LX+INNER_W-78, P2_Y+P2_H-28),
                            FONTS, .32, C["orange"], 1, cv2.LINE_AA)

            # ── RIGHT PANEL 1: EVENT LOG ──────────────────────────────────────
            LOG_H = 370
            draw_panel_pro(frame, RX, P_TOP, RW, LOG_H, "SYSTEM  EVENT  LOG")
            for i, (ts, msg, col) in enumerate(event_log):
                ey = P_TOP + 34 + i * 24
                if ey > P_TOP + LOG_H - 10: break
                cv2.rectangle(frame, (RX+4, ey-11), (RX+7, ey+4), col, -1)
                cv2.putText(frame, ts, (RX+12, ey-2),  FONTS, .30, C["dim"], 1, cv2.LINE_AA)
                cv2.putText(frame, msg[:36], (RX+12, ey+11), FONTS, .34, col, 1, cv2.LINE_AA)

            # ── RIGHT PANEL 2: SESSION OVERVIEW ──────────────────────────────
            SP2_Y = P_TOP + LOG_H + 6
            SP2_H = 114
            draw_panel_pro(frame, RX, SP2_Y, RW, SP2_H, "SESSION  OVERVIEW")
            a_col2 = (C["green"] if session_alerts_total == 0 else
                      C["orange"] if session_alerts_total < 5 else C["red"])
            cv2.putText(frame, f"TIME   {sm:02d}:{ss:02d}", (RX+10, SP2_Y+30),
                        FONTS, .40, C["white"], 1, cv2.LINE_AA)
            cv2.putText(frame, f"ALERTS  {session_alerts_total}", (RX+10, SP2_Y+50),
                        FONTS, .40, a_col2, 1, cv2.LINE_AA)
            cv2.putText(frame, f"uSLEEPS  {_microsleep_count}", (RX+10, SP2_Y+70),
                        FONTS, .40, ms_col, 1, cv2.LINE_AA)
            draw_value_bar(frame, RX+10, SP2_Y+82, RW-20, session_alerts_total, 10, a_col2, 4)
            draw_fatigue_bar(frame, RX+10, SP2_Y+94, RW-20, fatigue)
            pst_col  = C["green"] if _posture_status == "OK" else C["orange"]
            belt_col = C["green"] if _seatbelt_on else C["dim"]
            cv2.putText(frame, f"POSTURE:{_posture_status}", (RX+10, SP2_Y+SP2_H-6),
                        FONTS, .32, pst_col, 1, cv2.LINE_AA)
            cv2.putText(frame, f"BELT:{'ON' if _seatbelt_on else 'OFF'}", (RX+130, SP2_Y+SP2_H-6),
                        FONTS, .32, belt_col, 1, cv2.LINE_AA)
            cv2.putText(frame, f"PAX:{_passenger_count}", (RX+210, SP2_Y+SP2_H-6),
                        FONTS, .32, C["dim"], 1, cv2.LINE_AA)

            # ── RIGHT PANEL 3: OBJECTS (if any) ──────────────────────────────
            SP3_Y = SP2_Y + SP2_H + 6
            if objects_detected:
                OBJ_H = max(50, len(objects_detected[:4]) * 24 + 32)
                draw_panel_pro(frame, RX, SP3_Y, RW, OBJ_H,
                               "DETECTED  OBJECTS", bar_color=C["purple"])
                for oi, obj in enumerate(objects_detected[:4]):
                    oy = SP3_Y + 32 + oi * 24
                    cv2.circle(frame, (RX+13, oy-4), 6, obj["color"], -1, cv2.LINE_AA)
                    cv2.putText(frame, f"{obj['label']}",
                                (RX+24, oy), FONTS, .40, obj["color"], 1, cv2.LINE_AA)
                    draw_value_bar(frame, RX+110, oy-8, RW-124, obj["conf"], 1.0, obj["color"], 7)
                    cv2.putText(frame, f"{obj['conf']:.0%}", (RX+RW-44, oy),
                                FONTS, .34, obj["color"], 1, cv2.LINE_AA)

            # ── RIGHT PANEL 4: VITALS ─────────────────────────────────────────
            if not objects_detected or SP3_Y + max(50, len(objects_detected[:4])*24+32) + 6 < DMS_H - 80:
                VIT_Y = (SP3_Y + max(50, len(objects_detected[:4])*24+32) + 6
                         if objects_detected else SP3_Y)
                VIT_H = min(100, DMS_H - VIT_Y - 30)
                if VIT_H > 40:
                    draw_panel_pro(frame, RX, VIT_Y, RW, VIT_H, "VITALS")
                    cv2.putText(frame, f"ATT  {_attention_score}%",
                                (RX+10, VIT_Y+30), FONTS, .40, att_col, 1, cv2.LINE_AA)
                    cv2.putText(frame, f"ESC  {_escalation_level}",
                                (RX+120, VIT_Y+30), FONTS, .40, esc_col, 1, cv2.LINE_AA)
                    cv2.putText(frame, f"PAX  {_passenger_count}",
                                (RX+210, VIT_Y+30), FONTS, .40, C["dim"], 1, cv2.LINE_AA)
                    if VIT_H > 60:
                        draw_value_bar(frame, RX+10, VIT_Y+40, RW-20,
                                       _attention_score, 100, att_col, 5)

            # ════════════════════════════════════════════════════════════════
            # TOP STATUS BAR
            # ════════════════════════════════════════════════════════════════
            cv2.rectangle(frame, (0, 0), (DMS_W, 48), (7, 10, 19), -1)
            cv2.rectangle(frame, (0, 0), (DMS_W,  3), C["accent"], -1)
            cv2.rectangle(frame, (0, 46),(DMS_W, 48), (24, 30, 48), -1)

            cv2.putText(frame, "DMS", (12, 35), FONT, 0.92, C["accent"], 2, cv2.LINE_AA)
            cv2.putText(frame, "v4.0", (70, 34), FONTS, 0.36, C["dim"], 1, cv2.LINE_AA)
            cv2.line(frame, (108, 6), (108, 42), (26, 32, 50), 1)
            cv2.putText(frame, "PILOT",      (116, 16), FONTS, 0.27, C["dim"],   1, cv2.LINE_AA)
            cv2.putText(frame, "CARLA DMS",  (116, 34), FONTS, 0.42, C["white"], 1, cv2.LINE_AA)
            cv2.line(frame, (236, 6), (236, 42), (26, 32, 50), 1)
            cv2.putText(frame, f"{sm:02d}:{ss:02d}", (244, 35), FONTS, 0.50, C["accent"], 1, cv2.LINE_AA)
            cv2.line(frame, (310, 6), (310, 42), (26, 32, 50), 1)

            _cx = 318
            for clbl, cval, ccol in [
                ("EAR",  f"{avg_ear:.2f}",                          ear_col2),
                ("MAR",  f"{mar:.2f}",                              C["orange"]),
                ("PCL",  f"{perclos:.0f}%",                         pcl_col),
                ("BPM",  str(bpm),                                  bpm_col),
                ("HR",   f"{_hr_bpm}bpm" if _hr_bpm else "warmup", hr_c if _hr_bpm else C["dim"]),
                ("BR",   f"{_br_bpm}br"  if _br_bpm else "warmup", br_c if _br_bpm else C["dim"]),
                ("FAT",  f"{fatigue}%",                             fat_c),
                ("ATT",  f"{_attention_score}%",                    att_col),
                ("ESC",  str(_escalation_level),                    esc_col),
                ("FPS",  f"{smooth_fps}",                           fps_col),
            ]:
                _cx += draw_status_chip(frame, _cx, 7, clbl, cval, ccol)

            _s_col = C["red"] if active_alarm else (C["orange"] if not lm else C["green"])
            _s_txt = "ALARM" if active_alarm else ("NO FACE" if not lm else "NOMINAL")
            sx = DMS_W - 118
            if active_alarm and _pulse:
                cv2.circle(frame, (sx, 24), 11, _s_col, 1, cv2.LINE_AA)
            cv2.circle(frame, (sx, 24), 7, _s_col, -1, cv2.LINE_AA)
            cv2.putText(frame, _s_txt, (sx+12, 28), FONTS, 0.38, _s_col, 1, cv2.LINE_AA)

            # ── Alert banner ──────────────────────────────────────────────────
            if active_alarm:
                bdr = 8 if _pulse else 4
                cv2.rectangle(frame, (0, 0), (DMS_W, DMS_H), acol, bdr)
                cv2.rectangle(frame, (0, 48), (DMS_W, 88), acol, -1)
                tw = len(atxt) * 9
                cv2.putText(frame, atxt, (DMS_W//2 - tw//2, 76),
                            FONT, 0.80, (6, 8, 16), 2, cv2.LINE_AA)
            else:
                st_txt = f"STATUS: NOMINAL  |  {face_reason}" if not lm else "STATUS: NOMINAL"
                if night_mode: st_txt = "STATUS: NOMINAL  |  LOW-LIGHT MODE"
                st_col = C["orange"] if (not lm and face_reason != "NOMINAL") else C["green"]
                cv2.rectangle(frame, (0, DMS_H-34), (DMS_W, DMS_H-32), (24, 30, 48), -1)
                cv2.putText(frame, st_txt,
                            (DMS_W//2 - len(st_txt)*5, DMS_H-16),
                            FONTS, .44, st_col, 1, cv2.LINE_AA)

            # ── Bottom hint bar ───────────────────────────────────────────────
            cv2.rectangle(frame, (0, DMS_H-16), (DMS_W, DMS_H), (5, 7, 14), -1)
            hx = 12
            for hk, hd in [("[Q]","Quit  "), ("[H]","HUD  "), ("[J]","Heatmap  "),
                            ("[F]","Fullscr"), ("[C]","Camera")]:
                cv2.putText(frame, hk, (hx, DMS_H-4), FONTS, .30, C["accent"], 1, cv2.LINE_AA)
                hx += len(hk)*7 + 2
                cv2.putText(frame, hd, (hx, DMS_H-4), FONTS, .30, C["dim"], 1, cv2.LINE_AA)
                hx += len(hd)*7 + 8

            # ── Determine primary alert string for carla banner ───────────────
            if   drowsy_alarm:     carla_alert = "DROWSY"
            elif yawn_alarm:       carla_alert = "YAWN"
            elif distracted_alarm: carla_alert = "DISTRACTED"
            elif hand_alarm:       carla_alert = "DISTRACTED"
            elif no_face_alarm:    carla_alert = "DISTRACTED"
            else:                  carla_alert = ""

            # ── Publish under lock ────────────────────────────────────────────
            new_m = {
                "ear":             round(float(avg_ear),   3),
                "mar":             round(float(mar),       3),
                "yaw":             round(float(yaw),       1),
                "pitch":           round(float(pitch),     1),
                "roll":            round(float(roll),      1),
                "gaze_h":          round(float(gh),        3),
                "gaze_v":          round(float(gv),        3),
                "gaze_zone":       gaze_zone,
                "perclos":         round(float(perclos),   1),
                "blink_bpm":       int(bpm),
                "fatigue":         round(float(fatigue),   1),
                "attention":       int(_attention_score),
                "hr_bpm":          int(_hr_bpm),
                "hr_conf":         round(float(_hr_conf),  2),
                "br_bpm":          int(_br_bpm),
                "br_conf":         round(float(_br_conf),  2),
                "phone":           int(phone_detected),
                "object_label":    str(object_label),
                "alert":           carla_alert,
                "face_ok":         bool(lm is not None),
                "emotion":         str(emotion_status),
                "microsleeps":     int(_microsleep_count),
                "session_alerts":  int(session_alerts_total),
                "escalation":      int(_escalation_level),
                "night_mode":      bool(night_mode),
            }
            if hasattr(self, "_tuner") and self._tuner:
                try:
                    self._tuner.push_live(
                        ear=avg_ear, mar=mar, bpm=bpm, perclos=perclos,
                        yaw=yaw, pitch=pitch, roll=roll, fps=smooth_fps,
                        gaze=gaze_zone, emotion=emotion_status,
                        style=driving_style, fatigue=fatigue,
                        microsleeps=_microsleep_count,
                        session_alerts=session_alerts_total,
                        hr_bpm=_hr_bpm, br_bpm=_br_bpm,
                        attention=_attention_score, speed=current_speed,
                        posture=_posture_status, seatbelt="ON" if _seatbelt_on else "OFF",
                        passengers=_passenger_count, escalation=_escalation_level
                    )
                except Exception: pass

            with self._lock:
                self._metrics = new_m
                self._canvas  = frame.copy()
                self._raw_frame = raw.copy()

        # ── Cleanup ───────────────────────────────────────────────────────────
        if cap is not None:
            cap.release()
        pipeline.shutdown()
        if audio_engine: audio_engine.close()
        try:
            if session_log: session_log.close()
        except Exception:
            pass
