"""
clrnet_torch.py  —  PyTorch CLRNet detector for CARLA
======================================================
Drop-in replacement for modules.detector.LaneDetector. Uses the upstream
CLRNet source + weights/culane_r18.pth (same code path as run_lanes.py,
wrapped into a stateful class with a polynomial-coefficient output).

Key fix: applies the CULane `cut_height` crop to every input frame
before inference (see base_dataset.py:40). Without this, the network
gets an out-of-distribution image layout and returns zero lanes.

Public API — matches LaneDetector so carla_main.py can swap detectors
without touching geometry.py / controller.py / alert.py:

    det = CLRNetDetector(config_path, ckpt_path, device='cuda')
    left_fit, right_fit, warped = det.detect(frame)
        # fits are np.array([A, B, C]) where x = A*y^2 + B*y + C, or None
        # warped is always None (CLRNet has no birds-eye view)
    overlay = det.draw_lanes(frame, left_fit, right_fit)
    dbg     = det.get_debug_view(mode)   # one detections overlay for all modes
    det.switch_cam(mode)                 # no-op — CLRNet works on any mount
"""

import os
import re
import sys
import time
import textwrap

import cv2
import numpy as np

# CLRNet source must be importable before we can build the model.
_CLRNET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'CLRNet')
if _CLRNET_PATH not in sys.path:
    sys.path.insert(0, _CLRNET_PATH)

import torch
from mmcv import Config
# Supply the fallback before importing the model without rewriting the checkout.
from modules import lane_nms
sys.modules.setdefault("clrnet.ops.nms", lane_nms)
from clrnet.models.registry import build_net
from clrnet.datasets.process import Process


class CLRNetDetector:
    """
    PyTorch-backed CLRNet lane detector. Same public API as LaneDetector.
    """

    # CLRNet-specific debug overlay modes. The CV-only modes (color mask,
    # warped binary, histogram, sliding windows) are meaningless here since
    # CLRNet is end-to-end. These views are tailored to assess the network's
    # raw output and runtime behaviour instead.
    DEBUG_NONE        = None
    DEBUG_ALL_LANES   = 'all_lanes'     # Every detected curve in distinct colour, ego highlighted
    DEBUG_ANCHORS     = 'anchors'       # Raw network anchor points (pre-fit) per lane
    DEBUG_MODEL_INPUT = 'model_input'   # The cut-and-resized frame fed to the model
    DEBUG_STATS       = 'stats'         # Bars: latency, num lanes, per-lane confidence

    # Detector-owned debug-mode list — carla_main.py's D key reads this
    # from the active detector so the cycler shows views relevant to the
    # current backend.
    DEBUG_MODES_LIST = [
        ("OFF",         DEBUG_NONE),
        ("ALL LANES",   DEBUG_ALL_LANES),
        ("ANCHORS",     DEBUG_ANCHORS),
        ("MODEL INPUT", DEBUG_MODEL_INPUT),
        ("STATS",       DEBUG_STATS),
    ]

    _SMOOTH_N = 5    # history length for confidence-weighted fit smoothing

    def __init__(self,
                 config_path,
                 ckpt_path,
                 device='cuda',
                 img_width=800,
                 img_height=600,
                 cam_mode='hood',
                 conf_threshold=0.25,
                 nms_thres=35):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"CLRNet config not found: {config_path}")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"CLRNet checkpoint not found: {ckpt_path}")

        self.device   = device
        self.width    = img_width
        self.height   = img_height
        self.cam_mode = cam_mode

        # ── Load config (and patch conf/nms in-file so Process/head pick them up) ──
        with open(config_path) as f:
            cfg_text = f.read()
        cfg_text = re.sub(r'conf_threshold\s*=\s*[\d.]+',
                          f'conf_threshold = {conf_threshold}', cfg_text)
        cfg_text = re.sub(r'nms_thres\s*=\s*[\d.]+',
                          f'nms_thres = {nms_thres}', cfg_text)
        with open(config_path, 'w') as f:
            f.write(cfg_text)

        self.cfg = Config.fromfile(config_path)
        self.cut_ratio = self.cfg.cut_height / self.cfg.ori_img_h  # 270/590 ≈ 0.458

        # ── Build + load model ────────────────────────────────────────────
        self.model = build_net(self.cfg)
        ckpt = torch.load(ckpt_path, map_location=device)
        state = {k.replace('module.', ''): v for k, v in ckpt['net'].items()}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        self.model.to(device).eval()
        self.processes = Process(self.cfg.val_process, self.cfg)

        print(f"[CLRNet-Torch] Model loaded  missing={len(missing)}  unexpected={len(unexpected)}")
        print(f"[CLRNet-Torch] conf_thresh={self.cfg.test_parameters.conf_threshold}  "
              f"nms_thres={self.cfg.test_parameters.nms_thres}  "
              f"cut_ratio={self.cut_ratio:.3f}")

        # ── Smoothing state ───────────────────────────────────────────────
        self.left_fit    = None
        self.right_fit   = None
        self._prev_left  = []   # [(fit, conf), ...]
        self._prev_right = []

        # ── Debug state ───────────────────────────────────────────────────
        self._dbg_overlay       = None
        self._last_inference_ms = 0.0
        self._last_n_lanes      = 0
        # Per-lane metadata captured each detect() — used by the new
        # CLRNet-specific debug overlay modes.
        self._last_lane_meta = []   # [(coords, raw_pts_norm, conf, fit), ...]
        # The cropped frame actually fed to the network (post-cut, pre-resize).
        self._last_model_input = None
        # Per-frame full image dims so debug builders don't need to be passed them.
        self._last_frame_shape = None

        # ── Raw ego-lane coord chains (for draw_lanes, matches run_lanes.py) ──
        # Stored directly from _assign_ego_lanes so the overlay tracks the
        # actual detected anchor range — no parabolic extrapolation outside
        # the network's support region.
        self._last_left_coords  = []
        self._last_right_coords = []
        # All detected lanes from the most recent frame (every curve CLRNet
        # returned, including non-ego ones) — drawn as faint outlines so the
        # user can see the full network output and confirm visually that the
        # green-filled ego selection matches the actual ego lane.
        self._last_all_coords = []
        self._last_width_px   = None
        self._inferred_side   = None

        # Ego-lane freeze state (Guardian / Auto)
        self._frozen_cx    = None   # non-None → use this cx in _assign_ego_lanes
        self._stale_frames = 0
        self._stale_since  = 0.0

    @property
    def conf_threshold(self):
        return self.cfg.test_parameters.conf_threshold

    @conf_threshold.setter
    def conf_threshold(self, value):
        self.cfg.test_parameters.conf_threshold = value
        # Also update the model head's threshold if it's stored there
        if hasattr(self.model, 'heads'):
            self.model.heads.test_parameters.conf_threshold = value
        print(f"[CLRNet-Torch] Updated conf_threshold to {value:.3f}")

    # ═════════════════════════════════════════════════════════════════════════
    # INFERENCE
    # ═════════════════════════════════════════════════════════════════════════

    def _run_model(self, frame_crop):
        """Run CLRNet. Returns list of Lane spline objects from clrnet.utils.lane."""
        data = {'img': frame_crop.copy(), 'lanes': []}
        data = self.processes(data)
        data['img'] = data['img'].unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(data)
        lane_objects = self.model.heads.get_lanes(output)
        return lane_objects[0]  # batch size 1

    # Minimum vertical span (in pixels) required before we trust a cubic
    # fit on this lane. Below this the lane is a short stub; extrapolating
    # a cubic outside the sampled range would swing wildly. Lowered from
    # 40 -> 25 so CLRNet's partial detections on sharp turns survive.
    _MIN_Y_SPAN = 25

    # Curvature threshold: if the quadratic A coefficient exceeds this,
    # the lane is in a sharp turn — use cubic fit for geometry too.
    _CURVE_A_THRESHOLD = 0.0008   # px⁻¹  (highway ~0.0002, sharp turn ~0.001+)

    def _lane_to_coords(self, lane, fh, fw):
        """
        Returns (coords, fit, y_bot_px) where:
            coords    : list of (x, y) int visible polyline samples
            fit       : np.array([a2, a1, a0]) geometry-safe quadratic
            y_bot_px  : float, largest y sampled by the network for this lane
        """
        pts = np.asarray(lane.points, dtype=np.float64)
        if pts.shape[0] < 4:
            return [], None, 0.0

        xs_px = pts[:, 0] * fw
        ys_px = pts[:, 1] * fh

        y_top_px = float(ys_px.min())
        y_bot_px = float(ys_px.max())
        y_span   = y_bot_px - y_top_px

        # Need at least 40px vertical span — short stubs cause wild polynomial swing
        if y_span < 40:
            return [], None, 0.0

        try:
            fit2 = np.polyfit(ys_px, xs_px, 2)
            fit3 = np.polyfit(ys_px, xs_px, 3)
        except Exception:
            return [], None, 0.0

        # ── Curvature-adaptive geometry fit ──────────────────────────────────
        # On sharp turns the quadratic A*y² term diverges badly when evaluated
        # far from the sampled region. When curvature is high we fit a local
        # quadratic to the dense cubic samples inside the detected y-range only.
        a_coef = abs(fit2[0])
        if a_coef > self._CURVE_A_THRESHOLD:
            y_eval_dense = np.linspace(y_top_px, y_bot_px, 100)
            x_cubic      = np.polyval(fit3, y_eval_dense)
            try:
                fit2 = np.polyfit(y_eval_dense, x_cubic, 2)
            except Exception:
                pass   # fall back to original fit2

        # ── Visual coords from cubic ─────────────────────────────────────────
        ys_dense = np.linspace(y_top_px, y_bot_px, 200)
        xs_dense = np.polyval(fit3, ys_dense)

        coords = [(int(x), int(y)) for x, y in zip(xs_dense, ys_dense)
                  if 0 <= x < fw and 0 <= y < fh]

        if len(coords) < 4:
            return [], None, 0.0

        return coords, fit2, y_bot_px

    def _assign_ego_lanes(self, lane_tuples, fw, fh):
        """
        Refined Ego-lane picker:
        - In Manual mode: picks the lane pair closest to the vehicle center.
        - In Frozen mode (Guardian/Auto): picks the lane pair that matches the
          identity of the originally locked lane, strictly.
        """
        if self._frozen_cx is not None:
            # We are in frozen mode. cx is STATIC to the original lane identity.
            cx = self._frozen_cx
        else:
            # Manual mode: dynamic cx
            cx = fw / 2.0
            if self._last_left_coords and self._last_right_coords:
                prev_lbx = float(self._last_left_coords[-1][0])
                prev_rbx = float(self._last_right_coords[-1][0])
                cx = 0.5 * (prev_lbx + prev_rbx)
                if prev_lbx > fw * 0.46 or prev_rbx < fw * 0.54:
                    cx = fw / 2.0

        y_ref = float(fh * 0.92)

        # 2. Extract comparable candidates
        cands = []
        for coords, fit, conf, y_bot in lane_tuples:
            if fit is None or len(coords) < 4:
                continue
            bx = float(np.polyval(fit, y_ref))
            if bx < -fw * 1.5 or bx > fw * 2.5: # wider search to see all lanes
                continue
            cands.append({'bx': bx, 'coords': coords, 'fit': fit, 'conf': conf})

        if not cands:
            return (None, None), (None, None)

        # 3. Sort by proximity to the tracked center
        left_cands  = sorted([c for c in cands if c['bx'] <  cx], key=lambda c: abs(c['bx'] - cx))
        right_cands = sorted([c for c in cands if c['bx'] >= cx], key=lambda c: abs(c['bx'] - cx))

        best_l = left_cands[0]  if left_cands  else None
        best_r = right_cands[0] if right_cands else None

        # 4. Update the tracking center ONLY if it's a smooth curvature change
        # (NOT a lateral drift).
        if best_l and best_r:
            new_cx = 0.5 * (best_l['bx'] + best_r['bx'])
            if self._frozen_cx is not None:
                # Tight update: only allow slow, curvature-like shifts.
                # Lateral drifts are captured as error (CTE) for the controller.
                max_update = fw * 0.05 # small window
                if abs(new_cx - self._frozen_cx) < max_update:
                    self._frozen_cx = new_cx

        self._inferred_side = None
        left  = (best_l['coords'], best_l['fit']) if best_l else (None, None)
        right = (best_r['coords'], best_r['fit']) if best_r else (None, None)
        return left, right

    def _mirror_candidate(self, cand, cx, fh, fw, side):
        return None

    def reset_ego_tracking(self):
        """
        Clear smoothing history and cached coords. Called after a lane
        change, respawn, LKAS toggle, or detector swap so the next
        detect() starts from a clean slate. Ego picking itself is
        stateless (per-frame nearest-on-each-side), so there's no
        tracker state to reset — only the temporal smoothing history.
        """
        self._prev_left     = []
        self._prev_right    = []
        self.left_fit       = None
        self.right_fit      = None
        self._last_left_coords  = []
        self._last_right_coords = []
        self._last_all_coords   = []
        self._last_lane_meta    = []
        self._last_model_input  = None
        self._last_frame_shape  = None
        self._last_width_px     = None
        self._inferred_side     = None
        self.failure_reason     = ""

    def freeze_ego(self):
        """
        Freeze the ego centre-x at its current position so _assign_ego_lanes
        always picks the same lane pair regardless of where the car drifts.
        Called when entering Guardian / Auto mode.
        """
        if self._last_left_coords and self._last_right_coords:
            lbx = float(self._last_left_coords[-1][0])
            rbx = float(self._last_right_coords[-1][0])
            self._frozen_cx = 0.5 * (lbx + rbx)
        elif hasattr(self, '_last_frame_shape') and self._last_frame_shape:
            self._frozen_cx = self._last_frame_shape[1] / 2.0
        else:
            self._frozen_cx = None
        self._stale_frames = 0
        self._stale_since  = 0.0
        if self._frozen_cx is not None:
            print(f"[CLRNet] Ego frozen at cx={self._frozen_cx:.1f}px")

    def unfreeze_ego(self):
        """Restore dynamic ego-lane picking (Manual mode)."""
        self._frozen_cx    = None
        self._stale_frames = 0
        self._stale_since  = 0.0

    @property
    def stale_frames(self):
        return getattr(self, '_stale_frames', 0)

    @property
    def stale_secs(self):
        sf = getattr(self, '_stale_since', 0.0)
        if not getattr(self, '_stale_frames', 0) or sf == 0.0:
            return 0.0
        import time
        return time.monotonic() - sf

    # ═════════════════════════════════════════════════════════════════════════
    # SMOOTHING
    # ═════════════════════════════════════════════════════════════════════════

    def _smooth(self, history):
        """Confidence × recency weighted average of recent fits."""
        if not history:
            return None
        fits    = np.array([f for f, _ in history])
        weights = np.array([c for _, c in history], dtype=np.float32)
        recency = np.linspace(0.5, 1.0, len(weights))
        weights = weights * recency
        total   = weights.sum()
        if total == 0:
            return fits[-1]
        return np.average(fits, axis=0, weights=weights / total)

    def _update_history(self, lf, rf, lc=1.0, rc=1.0):
        if lf is not None:
            self._prev_left.append((lf, float(lc)))
            if len(self._prev_left) > self._SMOOTH_N:
                self._prev_left.pop(0)
        if rf is not None:
            self._prev_right.append((rf, float(rc)))
            if len(self._prev_right) > self._SMOOTH_N:
                self._prev_right.pop(0)

    # ═════════════════════════════════════════════════════════════════════════
    # DEBUG VIEW
    # ═════════════════════════════════════════════════════════════════════════

    def _build_debug_overlay(self, frame):
        """
        Debug PiP — shows EVERY lane CLRNet detected this frame as a faint
        white outline, with the sticky-tracked ego pair highlighted by a
        translucent green fill on top. No per-lane rotating colours, so
        nothing flickers between frames.

        Drawing all detections lets the user verify visually that the
        ego-fill matches the actual road lane the vehicle is in, even
        when the network produces 4–6 candidates simultaneously.
        """
        dbg = frame.copy()

        # 1. Red outlines for ALL detected lanes (non-ego)
        for coords in self._last_all_coords:
            if len(coords) < 2:
                continue
            pts = np.array(coords, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(dbg, [pts], False, (60, 60, 220), 1, cv2.LINE_AA)

        # 2. Translucent green fill on the ego pair, plus brighter ego edges
        lc = self._last_left_coords
        rc = self._last_right_coords
        if lc and rc and len(lc) >= 3 and len(rc) >= 3:
            poly    = np.array(lc + rc[::-1], dtype=np.int32)
            overlay = dbg.copy()
            cv2.fillPoly(overlay, [poly], (80, 220, 120))
            cv2.addWeighted(overlay, 0.35, dbg, 0.65, 0, dbg)
            lpts = np.array(lc, dtype=np.int32).reshape(-1, 1, 2)
            rpts = np.array(rc, dtype=np.int32).reshape(-1, 1, 2)
            
            inferred = getattr(self, '_inferred_side', None)
            l_col = (40, 200, 240) if inferred == 'left'  else (60, 220, 110)
            r_col = (40, 200, 240) if inferred == 'right' else (60, 220, 110)
            
            cv2.polylines(dbg, [lpts], False, l_col, 2, cv2.LINE_AA)
            cv2.polylines(dbg, [rpts], False, r_col, 2, cv2.LINE_AA)

        # Stats badge (top-left)
        cv2.putText(dbg, f'CLRNet  {self._last_n_lanes}L  {self._last_inference_ms:.0f}ms',
                    (8, 22), cv2.FONT_HERSHEY_DUPLEX, 0.45,
                    (100, 220, 140), 1, cv2.LINE_AA)
        return dbg

    # ═════════════════════════════════════════════════════════════════════════
    # PUBLIC API
    # ═════════════════════════════════════════════════════════════════════════

    def detect(self, frame):
        """
        Run CLRNet on a BGR frame.
        Returns:
            left_fit:  np.array([A,B,C]) or None
            right_fit: np.array([A,B,C]) or None
            warped:    None  (no birds-eye view — caller's debug logic
                              already null-checks this)
        """
        t0      = time.perf_counter()
        fh, fw  = frame.shape[:2]
        self.failure_reason = ""

        # ── Cut top to match CULane training crop ─────────────────────
        cut_y      = int(fh * self.cut_ratio)
        frame_crop = frame[cut_y:, :, :]

        # ── Inference ─────────────────────────────────────────────────
        try:
            lane_splines = self._run_model(frame_crop)
        except Exception as e:
            print(f"[CLRNet-Torch] inference error: {e}")
            lane_splines = []
            self.failure_reason = f"Inference error: {e}"

        if not lane_splines and not self.failure_reason:
            self.failure_reason = "Model returned zero lanes"

        # ── Convert to (coords, fit, conf, raw_pts, y_bot) in full frame space ──
        lane_tuples = []   # [(coords, fit, conf, raw_pts, y_bot), ...]
        for lane in lane_splines:
            coords, fit, y_bot = self._lane_to_coords(lane, fh, fw)
            if fit is None:
                continue
            try:
                conf = float(lane.metadata.get('conf', 1.0))
            except Exception:
                conf = 1.0
            raw_pts = np.asarray(lane.points, dtype=np.float64)  # normalised [0,1]
            lane_tuples.append((coords, fit, conf, raw_pts, y_bot))

        self._last_n_lanes      = len(lane_tuples)
        self._last_inference_ms = (time.perf_counter() - t0) * 1000
        self._last_frame_shape  = (fh, fw)
        self._last_model_input  = frame_crop
        self._last_lane_meta    = lane_tuples

        if not lane_tuples and not self.failure_reason:
            self.failure_reason = "No valid lanes after post-process"

        # ── Per-frame ego pick (nearest-on-each-side) ─────────────────
        (l_coords, lf_new), (r_coords, rf_new) = self._assign_ego_lanes(
            [(t[0], t[1], t[2], t[4]) for t in lane_tuples], fw, fh)

        # ── Mirroring and Stale-Hold (Frozen Mode) ──────────────────────
        # When ego is frozen, we want to hold onto the last known fits and
        # mirror them if only one is found. This keeps lane_ok True.
        if self._frozen_cx is not None:
            import time as _t
            
            got_something = (lf_new is not None or rf_new is not None)
            if got_something:
                # Mirroring: use the last known lane width at y_eval=0.92
                y_ref = fh * 0.92
                if lf_new is not None and rf_new is not None:
                    self._last_width_px = abs(np.polyval(rf_new, y_ref) - np.polyval(lf_new, y_ref))
                
                width = getattr(self, '_last_width_px', fw * 0.45) # fallback width
                
                self._inferred_side = None
                if lf_new is None and rf_new is not None:
                    lf_new = rf_new.copy()
                    lf_new[-1] -= width
                    self._inferred_side = 'left'
                    # Generate coords for mirrored side so it can be filled
                    l_coords = [(int(x), int(y)) for x, y in zip(
                        np.polyval(lf_new, np.linspace(fh*0.4, fh*0.95, 100)),
                        np.linspace(fh*0.4, fh*0.95, 100))]
                elif rf_new is None and lf_new is not None:
                    rf_new = lf_new.copy()
                    rf_new[-1] += width
                    self._inferred_side = 'right'
                    # Generate coords for mirrored side
                    r_coords = [(int(x), int(y)) for x, y in zip(
                        np.polyval(rf_new, np.linspace(fh*0.4, fh*0.95, 100)),
                        np.linspace(fh*0.4, fh*0.95, 100))]

                self.left_fit = lf_new
                self.right_fit = rf_new
                self._stale_frames = 0
                self._stale_since  = 0.0
            else:
                self._stale_frames += 1
                if self._stale_since == 0.0: self._stale_since = _t.monotonic()
                self.failure_reason = f"Frozen stale frames: {self._stale_frames}"
                # Use last known fits (stale hold)
                # Ensure we have some coords for drawing the stale hold
                if self.left_fit is not None:
                    l_coords = [(int(x), int(y)) for x, y in zip(
                        np.polyval(self.left_fit, np.linspace(fh*0.4, fh*0.95, 100)),
                        np.linspace(fh*0.4, fh*0.95, 100))]
                if self.right_fit is not None:
                    r_coords = [(int(x), int(y)) for x, y in zip(
                        np.polyval(self.right_fit, np.linspace(fh*0.4, fh*0.95, 100)),
                        np.linspace(fh*0.4, fh*0.95, 100))]
            
            # Update coord chains for drawing
            self._last_left_coords  = l_coords if l_coords else []
            self._last_right_coords = r_coords if r_coords else []
        else:
            # Manual mode: raw per-frame fit directly
            self.left_fit  = lf_new
            self.right_fit = rf_new
            self._last_left_coords  = l_coords if l_coords else []
            self._last_right_coords = r_coords if r_coords else []
        
        # All detected curves this frame — drawn as faint outlines so
        # the user can see the full network output behind the ego fill.
        self._last_all_coords = [t[0] for t in lane_tuples if t[0]]

        # Build debug overlay AFTER ego coords are set so the PiP and
        # the main overlay show exactly the same ego lock.
        self._dbg_overlay = self._build_debug_overlay(frame)

        return self.left_fit, self.right_fit, None

    # ─────────────────────────────────────────────────────────────────────────
    # CLRNet-specific debug views
    # ─────────────────────────────────────────────────────────────────────────

    # Distinct BGR colours, cycled per lane index, for ALL_LANES / ANCHORS.
    _LANE_PALETTE = [
        ( 80, 220, 120),   # green
        ( 80, 200, 255),   # gold
        (255, 140,  60),   # blue
        ( 60,  80, 255),   # red
        (255,  80, 200),   # magenta
        ( 80, 255, 220),   # cyan
    ]

    def _dbg_all_lanes(self):
        """Every detected lane in a distinct colour, ego pair filled green."""
        if self._last_frame_shape is None or not self._last_lane_meta:
            return None
        fh, fw = self._last_frame_shape
        canvas = np.zeros((fh, fw, 3), np.uint8)
        # 1. Per-lane coloured polylines
        for i, (coords, fit, conf, _raw, _ybot) in enumerate(self._last_lane_meta):
            if len(coords) < 2:
                continue
            col = self._LANE_PALETTE[i % len(self._LANE_PALETTE)]
            pts = np.array(coords, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, col, 3, cv2.LINE_AA)
            # Lane index + confidence label near the top of each curve
            lx, ly = coords[len(coords) // 2]
            cv2.putText(canvas, f"L{i} {conf:.2f}",
                        (int(lx) + 6, int(ly)),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42, col, 1, cv2.LINE_AA)
        # 2. Ego fill on top
        lc = self._last_left_coords
        rc = self._last_right_coords
        if lc and rc and len(lc) >= 3 and len(rc) >= 3:
            poly    = np.array(lc + rc[::-1], dtype=np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly], (80, 220, 120))
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
        cv2.putText(canvas, f"ALL LANES  n={self._last_n_lanes}",
                    (8, 22), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        return canvas

    def _dbg_anchors(self):
        """Raw network anchor points (lane.points before parabola fit)."""
        if self._last_frame_shape is None or not self._last_lane_meta:
            return None
        fh, fw = self._last_frame_shape
        canvas = np.zeros((fh, fw, 3), np.uint8)
        for i, (_coords, _fit, conf, raw_pts, _ybot) in enumerate(self._last_lane_meta):
            if raw_pts.size == 0:
                continue
            col = self._LANE_PALETTE[i % len(self._LANE_PALETTE)]
            xs = (raw_pts[:, 0] * fw).astype(int)
            ys = (raw_pts[:, 1] * fh).astype(int)
            for x, y in zip(xs, ys):
                if 0 <= x < fw and 0 <= y < fh:
                    cv2.circle(canvas, (int(x), int(y)), 4, col, -1, cv2.LINE_AA)
            if len(xs):
                cv2.putText(canvas, f"L{i} pts={len(xs)}",
                            (int(xs[len(xs)//2]) + 6, int(ys[len(ys)//2])),
                            cv2.FONT_HERSHEY_DUPLEX, 0.42, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, "RAW ANCHORS  (pre-fit)",
                    (8, 22), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        return canvas

    def _dbg_model_input(self):
        """Cut-and-resized frame actually fed to CLRNet (post cut_height)."""
        if self._last_model_input is None:
            return None
        crop = self._last_model_input.copy()
        cv2.putText(crop,
                    f"MODEL INPUT  cut={self.cut_ratio:.3f}  shape={crop.shape[1]}x{crop.shape[0]}",
                    (8, 22), cv2.FONT_HERSHEY_DUPLEX, 0.45,
                    (220, 220, 220), 1, cv2.LINE_AA)
        return crop

    def _dbg_stats(self):
        """Performance dashboard: latency, n_lanes, per-lane confidence bars."""
        if self._last_frame_shape is None:
            return None
        fh, fw = self._last_frame_shape
        canvas = np.zeros((fh, fw, 3), np.uint8)
        x0, y0, w_bar = 24, 60, fw - 80

        # Title
        cv2.putText(canvas, "CLRNet Performance",
                    (x0, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7,
                    (220, 220, 220), 1, cv2.LINE_AA)

        # Latency bar (target 33 ms = 30 fps)
        ms = float(self._last_inference_ms)
        target = 33.0
        frac = min(1.0, ms / (target * 2))
        col = (80, 220, 120) if ms <= target else (80, 200, 255) if ms <= target * 1.5 else (60, 80, 255)
        cv2.putText(canvas, f"Inference  {ms:5.1f} ms   (target ≤ {target:.0f} ms)",
                    (x0, y0), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0 + 8),
                      (x0 + w_bar, y0 + 26), (60, 60, 60), -1)
        cv2.rectangle(canvas, (x0, y0 + 8),
                      (x0 + int(w_bar * frac), y0 + 26), col, -1)
        cv2.rectangle(canvas,
                      (x0 + int(w_bar * (target / (target * 2))), y0 + 6),
                      (x0 + int(w_bar * (target / (target * 2))) + 1, y0 + 28),
                      (220, 220, 220), -1)

        # Lane count
        y0 += 56
        cv2.putText(canvas, f"Lanes detected   {self._last_n_lanes}",
                    (x0, y0), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        ego_l = bool(self._last_left_coords)
        ego_r = bool(self._last_right_coords)
        ego_state = ("EGO L" if ego_l else "—  L") + "   " + ("EGO R" if ego_r else "—  R")
        ego_col = (80, 220, 120) if (ego_l and ego_r) else (80, 200, 255)
        cv2.putText(canvas, ego_state,
                    (x0 + 240, y0), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    ego_col, 1, cv2.LINE_AA)

        # Per-lane confidence bars
        y0 += 36
        cv2.putText(canvas, "Per-lane confidence",
                    (x0, y0), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        y0 += 12
        for i, (_coords, _fit, conf, _raw, _ybot) in enumerate(self._last_lane_meta):
            col = self._LANE_PALETTE[i % len(self._LANE_PALETTE)]
            yb = y0 + 14 + i * 26
            cv2.putText(canvas, f"L{i}", (x0, yb + 14),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45,
                        (200, 200, 200), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0 + 28, yb),
                          (x0 + 28 + w_bar - 28, yb + 18), (60, 60, 60), -1)
            cv2.rectangle(canvas, (x0 + 28, yb),
                          (x0 + 28 + int((w_bar - 28) * conf), yb + 18),
                          col, -1)
            cv2.putText(canvas, f"{conf:.2f}",
                        (x0 + 28 + w_bar - 56, yb + 14),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42,
                        (220, 220, 220), 1, cv2.LINE_AA)
        return canvas

    def get_debug_view(self, mode):
        """Return the requested CLRNet debug overlay, or None for OFF."""
        if mode is None or mode == self.DEBUG_NONE:
            return None
        if mode == self.DEBUG_ALL_LANES:
            return self._dbg_all_lanes()
        if mode == self.DEBUG_ANCHORS:
            return self._dbg_anchors()
        if mode == self.DEBUG_MODEL_INPUT:
            return self._dbg_model_input()
        if mode == self.DEBUG_STATS:
            return self._dbg_stats()
        # Unknown mode (e.g. CV-detector key passed in by stale state) → fallback
        return self._dbg_overlay

    def switch_cam(self, cam_mode):
        """No-op — CLRNet has no camera-specific warp matrix."""
        self.cam_mode = cam_mode

    # ═════════════════════════════════════════════════════════════════════════
    # DRAW LANES  (same visual style as modules.detector.LaneDetector)
    # ═════════════════════════════════════════════════════════════════════════

    def draw_lanes(self, frame, left_fit, right_fit, show_inferred=True):
        """
        Paint EVERY lane CLRNet detected this frame as a faint white
        outline, with the sticky-tracked ego pair highlighted by a
        translucent green polygon filling the road in between. Same
        visual layout as the debug PiP, so what the user sees in the
        main view exactly mirrors the network's full output plus the
        ego selection.

        Uses the raw coord chains captured during the last detect() call
        — no parabolic extrapolation past the network's actual y-range,
        so the fill tracks the real detection region instead of drifting
        off the lane on turns.

        `left_fit` / `right_fit` are still accepted (and used by the
        downstream geometry/controller stack) but not consumed here.
        """
        result = frame.copy()
        h, w   = result.shape[:2]

        # 1. Draw all detected lanes as red outlines (non-ego).
        for coords in self._last_all_coords:
            if len(coords) < 2:
                continue
            pts = np.array(coords, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(result, [pts], False, (60, 60, 220), 2, cv2.LINE_AA)

        # 2. Highlight the ego lane: translucent green fill + bright edges
        lc = self._last_left_coords
        rc = self._last_right_coords
        if lc and rc and len(lc) >= 3 and len(rc) >= 3:
            poly    = np.array(lc + rc[::-1], dtype=np.int32)
            overlay = result.copy()
            cv2.fillPoly(overlay, [poly], (80, 220, 120))
            cv2.addWeighted(overlay, 0.32, result, 0.68, 0, result)
            lpts = np.array(lc, dtype=np.int32).reshape(-1, 1, 2)
            rpts = np.array(rc, dtype=np.int32).reshape(-1, 1, 2)
            
            inferred = getattr(self, '_inferred_side', None)
            l_is_inferred = (inferred == 'left')
            r_is_inferred = (inferred == 'right')

            draw_left  = not l_is_inferred or show_inferred
            draw_right = not r_is_inferred or show_inferred

            l_col = (40, 200, 240) if l_is_inferred else (40, 200, 90)
            r_col = (40, 200, 240) if r_is_inferred else (40, 200, 90)

            if draw_left:
                cv2.polylines(result, [lpts], False, l_col, 3, cv2.LINE_AA)
            if draw_right:
                cv2.polylines(result, [rpts], False, r_col, 3, cv2.LINE_AA)

        # Inference badge (just above the bottom HUD panel so it doesn't clash)
        cv2.putText(result,
                    f'CLRNet  {self._last_n_lanes}L  {self._last_inference_ms:.0f}ms',
                    (8, h - 128), cv2.FONT_HERSHEY_DUPLEX,
                    0.42, (100, 220, 140), 1, cv2.LINE_AA)
        return result
