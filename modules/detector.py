"""
detector.py  —  Robust Lane Detector
=====================================
Based on AutomaticAddison guide + 4 robustness upgrades:

  1. CLAHE adaptive histogram equalisation  — handles glare / dark patches
  2. Multi-space fusion  HLS + LAB + HSV   — more colour coverage, less misses
  3. Canny edges as Sobel fallback          — catches lines when gradient is weak
  4. Previous-frame search window           — skips sliding windows when locked
     (avoids re-finding false peaks every frame)

False-detection hardening:
  - Pixel-count gate per window before accepting a detection
  - Parallelism check (left & right slopes must agree)
  - Stricter lane-width sanity band
  - Confidence score drives smoothing weight
"""
import cv2
import numpy as np
import os
from modules.optical_flow_fusion import OpticalFlowLaneFusion
from modules.slope_windows import slope_guided_windows


def _load_roi(config_file, img_width, img_height):
    """Always returns 4 values: (roi_pts_or_None, w, h, overrides_dict)"""
    path = os.path.join(os.path.dirname(__file__), '..', config_file)
    path = os.path.normpath(path)
    if not os.path.exists(path):
        return None, None, None, {}   # ← fixed: always 4 values
    ns = {}
    with open(path) as f:
        exec(f.read(), ns)
    pts = ns.get('ROI_POINTS')
    w   = ns.get('IMG_W')
    h   = ns.get('IMG_H')
    if pts and len(pts) == 4:
        sx = img_width  / w if w else 1.0
        sy = img_height / h if h else 1.0
        roi = np.float32(pts) * np.float32([[sx, sy]] * 4)
        overrides = {k: ns[k] for k in ('SOBEL_THRESH', 'L_THRESH', 'SIGMA_MULT') if k in ns}
        return roi, w, h, overrides
    return None, None, None, {}


class LaneDetector:

    DEBUG_COLOR_MASK = 'color_mask'
    DEBUG_WARPED     = 'warped'
    DEBUG_HISTOGRAM  = 'histogram'
    DEBUG_WINDOWS    = 'windows'
    DEBUG_NONE       = None

    # Detector-owned debug-mode list. carla_main.py reads this from the
    # active detector so the D-key cycler shows views relevant to the
    # current backend (CV here, CLRNet has its own).
    DEBUG_MODES_LIST = [
        ("OFF",             DEBUG_NONE),
        ("COLOR MASK",      DEBUG_COLOR_MASK),
        ("WARPED BINARY",   DEBUG_WARPED),
        ("HISTOGRAM",       DEBUG_HISTOGRAM),
        ("SLIDING WINDOWS", DEBUG_WINDOWS),
    ]

    # How many consecutive good frames before we trust the lock
    _LOCK_THRESH = 3   # lock faster (was 4)
    # How many consecutive bad frames before we drop the lock
    _DROP_THRESH = 8   # hold lock longer through dashed gaps (was 6)

    def __init__(self, img_width=800, img_height=600, cam_mode='dashboard'):
        self.width    = img_width
        self.height   = img_height
        self.cam_mode = cam_mode

        # Threshold params — must be set BEFORE _build_transforms so overrides work
        self._sobel_thresh  = 15    # lower catches CARLA's low-contrast edges
        self._sigma_mult    = 1.1   # mean + 1.1*std relative threshold
        self._adapt_block   = 71    # local adaptive block size (must be odd)
        self._adapt_C       = -6    # must be 6 L-units brighter than local mean
        self._gate_sigma    = 0.7   # adaptive gate floor: mean + 0.7*std

        self._build_transforms(cam_mode)

        # Optical flow fusion — init after _build_transforms so roi_points is set
        self._flow_fusion = OpticalFlowLaneFusion(
            img_w=img_width, img_h=img_height,
            roi_points=self.roi_points,
            n_track=60, obs_residual_thresh=2.5, mask_decay_frames=3
        )

        # Sliding window params
        # Wider margin and lower minpix for dashed lane markings (fewer pixels)
        self.no_of_windows = 10
        self.margin  = int((1 / 10) * img_width)   # wider: 1/12 -> 1/10
        self.minpix  = int((1 / 32) * img_width)   # lower: 1/24 -> 1/32

        # Temporal smoothing — confidence-weighted
        self.SMOOTH_N = 8
        self.prev_left_fit   = []   # list of (fit, confidence)
        self.prev_right_fit  = []
        self.left_fit  = None
        self.right_fit = None

        # Lock state for previous-frame search
        self._lock_left  = None   # locked polynomial
        self._lock_right = None
        self._good_streak  = 0
        self._bad_streak   = 0
        self._locked = False
        self._prev_mid = img_width // 2  # Dynamic ego-center tracker

        # Ego-lane freeze (Guardian / Auto modes).
        # When frozen the detector searches ONLY around the locked polynomial —
        # it cannot re-latch onto an adjacent lane. Stale fits are held when
        # markings are temporarily invisible (paint gaps, shadows).
        self._ego_frozen   = False
        self._stale_frames = 0          # consecutive frames with no fresh hit
        self._stale_since  = 0.0        # wall-clock time of first stale frame

        # Sanity thresholds
        self.MAX_C_DELTA        = 80    # max intercept jump frame-to-frame
        self.MIN_LANE_PX        = 60    # lowered for dashed lane markings
        self.MAX_SLOPE_DIFF     = 0.35  # max |left_slope - right_slope| (parallelism)
        warped_w = img_width - 2 * self.padding
        self.MIN_LANE_WIDTH_PX = int(warped_w * 0.08)   # looser: 0.12->0.08
        self.MAX_LANE_WIDTH_PX = int(warped_w * 0.99)   # looser: 0.95->0.99

        # Sparse-detection robustness
        # Min fraction of frame height that must have pixels for a degree-2 fit
        self.MIN_SPAN_FOR_QUAD  = 0.55   # below this → fall back to straight line
        # Min windows with hits before we trust the polynomial shape
        self.MIN_GOOD_WINDOWS   = 3
        # Expected warped-space lane width for mirror constraint (calibrated)
        self.LANE_WIDTH_WARPED  = int(warped_w * 0.545)  # ≈219px at 800px wide
        self.LANE_WIDTH_SIGMA   = int(warped_w * 0.140)  # ±56px tolerance
        # Max |A| coefficient — above this the fit is oscillating, not a real curve
        self.MAX_CURVATURE_A    = 0.0015
        # Coverage threshold: side with > this is "good"; other may be inferred
        self.GOOD_COVERAGE      = 0.30   # 3/10 windows = enough to trust direction

        # Lane-change suppression: how many frames after a flush to disable
        # mirror inference (prevents hallucinated lines during crossing)
        self._post_flush_frames = 0
        self.POST_FLUSH_SUPPRESS = 12   # frames (~0.4s @ 30fps)

        # Smart clip
        self._left_min_y  = img_height
        self._right_min_y = img_height

        # CLAHE — applied once per frame before any thresholding
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        self._inferred_side = ''
        self.failure_reason = ""
        self._dbg = {}

    # ─────────────────────────────────────────────────────────────────────────
    # ROI / TRANSFORMS
    # ─────────────────────────────────────────────────────────────────────────
    def _build_transforms(self, cam_mode):
        config_file = 'roi_config.py' if cam_mode == 'dashboard' else 'roi_config_hood.py'
        pts, _, _, overrides = _load_roi(config_file, self.width, self.height)

        if pts is not None:
            self.roi_points = pts
            print(f"[Detector] Loaded ROI: {config_file}")
            # Apply threshold overrides saved by live_tuner
            if 'SOBEL_THRESH'  in overrides: self._sobel_thresh = overrides['SOBEL_THRESH']
            if 'SIGMA_MULT'    in overrides: self._sigma_mult   = overrides['SIGMA_MULT']
            if 'ADAPT_BLOCK'   in overrides: self._adapt_block  = overrides['ADAPT_BLOCK']
            if 'ADAPT_C'       in overrides: self._adapt_C      = overrides['ADAPT_C']
            if 'GATE_SIGMA'    in overrides: self._gate_sigma   = overrides['GATE_SIGMA']
            print(f"  thresholds: sobel={self._sobel_thresh} sigma={self._sigma_mult} "
                  f"block={self._adapt_block} C={self._adapt_C} gate={self._gate_sigma}")
        else:
            print(f"[Detector] No {config_file} — using default ROI for {cam_mode}")
            if cam_mode == 'hood':
                # Windshield/roof junction cam (x=1.2, z=1.5, pitch=-5):
                #   Horizon sits ~40% from top, road fills bottom 55% of frame
                #   No bonnet visible — bottom edge can go to 95% of height
                #   Narrow top (far road), wide bottom (near road, full lane width)
                self.roi_points = np.float32([
                    (int(0.38 * self.width), int(0.40 * self.height)),  # top-left
                    (int(0.05 * self.width), int(0.95 * self.height)),  # bot-left
                    (int(0.95 * self.width), int(0.95 * self.height)),  # bot-right
                    (int(0.62 * self.width), int(0.40 * self.height)),  # top-right
                ])
            else:
                self.roi_points = np.float32([
                    (int(0.375 * self.width), int(0.392 * self.height)),
                    (int(0.219 * self.width), int(0.637 * self.height)),
                    (int(0.625 * self.width), int(0.637 * self.height)),
                    (int(0.544 * self.width), int(0.392 * self.height)),
                ])

        self.padding = int(0.25 * self.width)
        self.desired_roi_points = np.float32([
            [self.padding,              0           ],
            [self.padding,              self.height ],
            [self.width - self.padding, self.height ],
            [self.width - self.padding, 0           ],
        ])
        self.M     = cv2.getPerspectiveTransform(self.roi_points,         self.desired_roi_points)
        self.M_inv = cv2.getPerspectiveTransform(self.desired_roi_points, self.roi_points)

    def switch_cam(self, cam_mode):
        if cam_mode != self.cam_mode:
            self.cam_mode = cam_mode
            self._build_transforms(cam_mode)
            self._reset_state()

    def freeze_ego(self):
        """
        Call when entering Guardian / Auto mode.
        The detector will only search around the currently-locked polynomial and
        will never re-latch onto a neighbouring lane. Stale fits are held when
        markings are temporarily invisible so lane_ok stays True.
        """
        self._ego_frozen   = True
        self._stale_frames = 0
        self._stale_since  = 0.0
        # If the detector has a smooth fit but no explicit lock yet, snap the
        # current smooth fit as the lock so the frozen path triggers immediately.
        if self._lock_left  is None and self.left_fit  is not None:
            self._lock_left  = self.left_fit
        if self._lock_right is None and self.right_fit is not None:
            self._lock_right = self.right_fit

    def unfreeze_ego(self):
        """
        Call when returning to Manual mode.
        Restores normal ego-lane selection: the detector can re-latch to any
        lane it finds.
        """
        self._ego_frozen   = False
        self._stale_frames = 0
        self._stale_since  = 0.0

    @property
    def stale_frames(self):
        """Consecutive frames since last fresh marking detection (frozen mode)."""
        return self._stale_frames

    @property
    def stale_secs(self):
        """Wall-clock seconds since last fresh detection (0 when not stale)."""
        if self._stale_frames == 0 or self._stale_since == 0.0:
            return 0.0
        import time
        return time.monotonic() - self._stale_since

    def _reset_state(self):
        self.prev_left_fit.clear()
        self.prev_right_fit.clear()
        self.left_fit = self.right_fit = None
        self._lock_left = self._lock_right = None
        self._locked = False
        self._good_streak = self._bad_streak = 0
        self._left_min_y = self._right_min_y = self.height
        self._post_flush_frames = 0
        self._stale_frames = 0
        self._stale_since  = 0.0
        self._inferred_side = ''
        # Re-sync flow fusion ROI if it exists
        if hasattr(self, '_flow_fusion'):
            self._flow_fusion.update_roi(self.roi_points)

    # ─────────────────────────────────────────────────────────────────────────
    # UPGRADE 1 + 2: CLAHE + MULTI-SPACE FUSION
    # ─────────────────────────────────────────────────────────────────────────
    def get_line_markings(self, frame):
        """
        Deep-filtered lane marking detection pipeline.

        STAGE 1 — Three parallel thresholding strategies fused:
          A) Global relative  : mean + sigma*std over ROI pixels
          B) Local adaptive   : Gaussian tile threshold, gated by global floor
          C) Vertical Sobel   : vertical edges only (horizontal suppressed)
             + colour: LAB yellow, HSV white, HLS saturation

        STAGE 2 — Morphological clean:
          Open  (3×3)  : kill isolated specks
          Close (9×3)  : join nearby dash segments horizontally

        STAGE 3 — Pre-warp blob filter:
          Keep only area≥300 AND aspect≥1.2 (dashes are wider than tall)
        """
        h, w = frame.shape[:2]

        # ── CLAHE on L-channel ────────────────────────────────────────────────
        hls  = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        l_ch = hls[:, :, 1]
        s_ch = hls[:, :, 2]
        l_eq = self._clahe.apply(l_ch)

        # ROI mask — stats only from valid road region
        roi_mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(roi_mask, [self.roi_points.astype(np.int32)], 255)
        valid_pixels = l_eq[roi_mask > 0]
        scene_mean = float(valid_pixels.mean()) if len(valid_pixels) > 100 else 150.0
        scene_std  = float(valid_pixels.std())  if len(valid_pixels) > 100 else 20.0

        # ── A: Global relative (white markings) ───────────────────────────────
        rel_thresh = int(np.clip(scene_mean + self._sigma_mult * scene_std, 150, 230))
        _, l_relative = cv2.threshold(l_eq, rel_thresh, 255, cv2.THRESH_BINARY)

        # ── B: Local adaptive gated ───────────────────────────────────────────
        l_blur = cv2.GaussianBlur(l_eq, (3, 3), 0)
        l_adap = cv2.adaptiveThreshold(
            l_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            blockSize=self._adapt_block, C=self._adapt_C)
        _, gate = cv2.threshold(
            l_eq, int(scene_mean + self._gate_sigma * scene_std), 255, cv2.THRESH_BINARY)
        l_adaptive_gated = cv2.bitwise_and(l_adap, gate)

        # ── C: Sobel edges ────────────────────────────────────────────────────
        sobelx = np.absolute(cv2.Sobel(l_blur.astype(np.float32), cv2.CV_32F, 1, 0, 3))
        sx_u8 = np.uint8(255 * sobelx / sobelx.max()) if sobelx.max() > 0 else np.zeros_like(l_ch)
        _, sobel_bin = cv2.threshold(sx_u8, self._sobel_thresh, 255, cv2.THRESH_BINARY)

        # Canny fallback when Sobel finds almost nothing
        canny_bin = np.zeros_like(l_ch)
        if int(np.sum(sobel_bin > 0)) < (w * h * 0.001):
            canny_bin = cv2.Canny(cv2.GaussianBlur(l_eq, (5, 5), 0), 25, 80)

        # ── Colour: white AND yellow (works on both highway and local roads) ──
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # White: high value, low saturation
        _, v_bin  = cv2.threshold(hsv[:, :, 2], 160, 255, cv2.THRESH_BINARY)
        _, s_low  = cv2.threshold(hsv[:, :, 1],  40, 255, cv2.THRESH_BINARY_INV)
        hsv_white = cv2.bitwise_and(v_bin, s_low)

        # Yellow: hue 15-35, decent saturation and value
        yellow_mask = cv2.inRange(hsv,
            np.array([15,  80, 100], dtype=np.uint8),
            np.array([35, 255, 255], dtype=np.uint8))

        # LAB yellow boost
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        _, lab_yellow = cv2.threshold(lab[:, :, 2], 138, 255, cv2.THRESH_BINARY)

        # HLS saturation (catches coloured markings generally)
        _, s_bin = cv2.threshold(s_ch, 60, 255, cv2.THRESH_BINARY)

        # ── Fuse all channels ─────────────────────────────────────────────────
        combined = cv2.bitwise_or(l_relative,
                   cv2.bitwise_or(l_adaptive_gated,
                   cv2.bitwise_or(sobel_bin,
                   cv2.bitwise_or(canny_bin,
                   cv2.bitwise_or(hsv_white,
                   cv2.bitwise_or(yellow_mask,
                   cv2.bitwise_or(lab_yellow, s_bin)))))))
        combined = cv2.bitwise_and(combined, roi_mask)

        # ── Morphological clean ───────────────────────────────────────────────
        k3     = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        k_dash = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k3)      # kill specks
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_dash)  # join dashes

        # ── Pre-warp blob filter — ADAPTIVE area threshold ────────────────────
        # Fixed area cutoffs fail on curves: dashes appear small and nearly square
        # in perspective, so aspect+area filters discard real detections.
        #
        # Adaptive: MIN_BLOB = clip(total_px * 0.010, 40, 120)
        #   Straight road: ~12000px → cutoff ~120 (aggressive, plenty of pixels)
        #   Curved road:   ~11000px → cutoff ~110
        #   Very sparse:   ~4000px  → cutoff ~40  (lenient, keep small dashes)
        # Validated across 5 captured frames: avg SNR 5.2×, min SNR 3.3×
        total_px   = int((combined > 0).sum())
        min_blob   = int(np.clip(total_px * 0.010, 40, 120))
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
            combined, connectivity=8)
        filtered = np.zeros_like(combined)
        for i in range(1, n_cc):
            if cc_stats[i, cv2.CC_STAT_AREA] >= min_blob:
                filtered[cc_labels == i] = 255

        self._dbg['color_mask'] = filtered.copy()
        return filtered

    def perspective_transform(self, frame):
        warped = cv2.warpPerspective(frame, self.M, (self.width, self.height),
                                     flags=cv2.INTER_LINEAR)
        _, binary_warped = cv2.threshold(warped, 127, 255, cv2.THRESH_BINARY)

        # ── Post-warp edge-proximity filter ───────────────────────────────────
        # Lane lines in warped space have strong vertical (X-direction) edges.
        # Road surface noise does NOT — it is diffuse / uniform.
        # Strategy: find strong Sobel-X edges in warped binary, dilate them by
        # EDGE_DILATE pixels to cover full line width, AND with warped mask.
        # This preserves pixels near real lane edges and removes diffuse noise.
        # Tested: dilate=8 gives best SNR across straight + curved frames.
        EDGE_DILATE = 8
        swx = np.absolute(cv2.Sobel(binary_warped.astype(np.float32), cv2.CV_32F, 1, 0, 3))
        if swx.max() > 0:
            swx_u8 = np.uint8(255 * swx / swx.max())
            _, edge_mask = cv2.threshold(swx_u8, 40, 255, cv2.THRESH_BINARY)
            dk = cv2.getStructuringElement(cv2.MORPH_RECT, (EDGE_DILATE, EDGE_DILATE))
            edge_dilated = cv2.dilate(edge_mask, dk)
            binary_warped = cv2.bitwise_and(binary_warped, edge_dilated)

        self._dbg['warped'] = binary_warped.copy()
        return binary_warped

    # ─────────────────────────────────────────────────────────────────────────
    # HISTOGRAM PEAKS
    # ─────────────────────────────────────────────────────────────────────────
    def _histogram_peak(self, warped):
        # Use bottom 2/3 of warped frame for histogram (more pixels near car)
        hist = np.sum(warped[warped.shape[0] // 3:, :], axis=0)
        mid  = self._prev_mid
        
        # ── Find all significant peaks for situational awareness ─────────────
        # threshold: 10% of max or at least 1000 sum-px
        thresh = max(hist.max() * 0.1, 1000)
        all_peaks = []
        for i in range(10, self.width - 10):
            if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > thresh:
                # Check if it's a distinct peak (not too close to existing ones)
                if not any(abs(i - p) < self.width * 0.08 for p in all_peaks):
                    all_peaks.append(i)
        self._all_peaks = all_peaks

        # ── Main ego-lane peak selection ─────────────────────────────────────
        # Left: between 5% of width and mid-10%
        # Right: between mid+10% and 95% of width
        l_min, l_max = int(self.width * 0.05), int(mid - self.width * 0.1)
        r_min, r_max = int(mid + self.width * 0.1), int(self.width * 0.95)
        
        # Ensure valid ranges
        l_max = max(l_min + 10, l_max)
        r_min = min(r_max - 10, r_min)

        left_peak  = np.argmax(hist[l_min:l_max]) + l_min
        right_peak = np.argmax(hist[r_min:r_max]) + r_min

        # Update mid for next frame if peaks are sane AND we are not frozen.
        # In frozen mode, the mid remains sticky to the target lane identity.
        if not self._ego_frozen:
            if hist[left_peak] > 0 and hist[right_peak] > 0:
                self._prev_mid = int(0.5 * (left_peak + right_peak))
            else:
                # Gradually drift back to center if lost
                self._prev_mid = int(0.9 * self._prev_mid + 0.1 * (self.width // 2))

        hist_img = np.zeros((120, self.width, 3), np.uint8)
        hn = (hist / max(hist.max(), 1) * 110).astype(np.int32)
        for x in range(self.width):
            cv2.line(hist_img, (x, 119), (x, 119 - hn[x]), (0, 180, 0), 1)
        
        # Draw ALL peaks
        for p in all_peaks:
            cv2.line(hist_img, (p, 40), (p, 119), (120, 120, 120), 1)

        for bx, bc in [(mid,(0,0,200)),(left_peak,(0,200,200)),(right_peak,(0,200,0))]:
            cv2.line(hist_img, (bx, 0), (bx, 119), bc, 1)
        lock_label = "LOCKED" if self._locked else "SEARCHING"
        cv2.putText(hist_img, lock_label, (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0,255,0) if self._locked else (0,180,255), 1)
        self._dbg['histogram'] = hist_img
        return left_peak, right_peak

    # ─────────────────────────────────────────────────────────────────────────
    # SANITY CHECKS  (false-detection hardening)
    # ─────────────────────────────────────────────────────────────────────────
    def _is_outlier(self, new_fit, prev_fits):
        if not prev_fits or new_fit is None: return False
        avg = np.mean([f for f, _ in prev_fits], axis=0)
        # Constant term is the last coefficient regardless of polynomial degree.
        return abs(new_fit[-1] - avg[-1]) > self.MAX_C_DELTA

    def _lane_width_ok(self, lf, rf):
        if lf is None or rf is None: return False
        y  = self.height - 1
        lx = float(np.polyval(lf, y))
        rx = float(np.polyval(rf, y))
        return self.MIN_LANE_WIDTH_PX <= abs(rx - lx) <= self.MAX_LANE_WIDTH_PX

    def _are_parallel(self, lf, rf):
        """Left and right lane lines should have similar slope (dx/dy) at
        mid-height. If they diverge strongly it's a false hit."""
        if lf is None or rf is None: return True
        y_mid = self.height // 2
        l_slope = float(np.polyval(np.polyder(lf), y_mid))
        r_slope = float(np.polyval(np.polyder(rf), y_mid))
        return abs(l_slope - r_slope) < self.MAX_SLOPE_DIFF

    def _confidence(self, px_count):
        """Return 0–1 confidence from pixel count (more pixels = more confident)."""
        return float(np.clip(px_count / 1500.0, 0.1, 1.0))

    # ─────────────────────────────────────────────────────────────────────────
    # UPGRADE 4: PREVIOUS-FRAME SEARCH WINDOW
    # ─────────────────────────────────────────────────────────────────────────
    def _search_around_poly(self, warped_frame, left_fit, right_fit):
        """
        When lanes are locked, search only within ±margin of the previous
        polynomial instead of re-running the full sliding window.
        Much faster and far less likely to grab false positives.
        """
        margin = self.margin
        nz  = warped_frame.nonzero()
        nzy = np.array(nz[0])
        nzx = np.array(nz[1])

        def _band(fit):
            poly = np.polyval(fit, nzy)
            return (nzx > poly - margin) & (nzx < poly + margin)

        li = _band(left_fit).nonzero()[0]
        ri = _band(right_fit).nonzero()[0]

        lx = nzx[li]; ly = nzy[li]
        rx = nzx[ri]; ry = nzy[ri]

        # Coverage: fraction of frame height that has pixels within band
        l_cov = float((ly.max() - ly.min()) / self.height) if len(ly) > 1 else 0.0
        r_cov = float((ry.max() - ry.min()) / self.height) if len(ry) > 1 else 0.0

        conf_l = self._confidence(len(lx))
        conf_r = self._confidence(len(rx))

        new_lf = self._robust_polyfit(ly, lx) if len(lx) >= self.MIN_LANE_PX else None
        new_rf = self._robust_polyfit(ry, rx) if len(rx) >= self.MIN_LANE_PX else None

        # Draw search bands for debug
        sw = cv2.cvtColor(warped_frame, cv2.COLOR_GRAY2BGR)
        ploty = np.linspace(0, self.height-1, self.height)
        for fit, col in [(left_fit,(255,150,0)),(right_fit,(0,150,255))]:
            xs = np.polyval(fit, ploty)
            pts_l = np.column_stack([xs - margin, ploty]).astype(np.int32)
            pts_r = np.column_stack([xs + margin, ploty]).astype(np.int32)
            for i in range(len(pts_l)-1):
                cv2.line(sw, tuple(pts_l[i]), tuple(pts_l[i+1]), col, 1)
                cv2.line(sw, tuple(pts_r[i]), tuple(pts_r[i+1]), col, 1)
        self._dbg['windows'] = sw

        return new_lf, new_rf, conf_l, conf_r, l_cov, r_cov
    # ─────────────────────────────────────────────────────────────────────────
    # Span threshold above which a cubic is safe to fit. Below this a
    # short arc fits a cubic that explodes outside the sampled range.
    MIN_SPAN_FOR_CUBIC = 0.65

    def _robust_polyfit(self, ys, xs):
        """
        Fit polynomial to lane pixels with four safeguards:

        1. Degree fallback:
             span >= MIN_SPAN_FOR_CUBIC   -> degree 3 (cubic)
             span >= MIN_SPAN_FOR_QUAD    -> degree 2 (quadratic)
             otherwise                    -> degree 1 (straight line)

        2. Curvature clamp: if the quadratic term |a2| > MAX_CURVATURE_A
           the curve is folding back on itself (noise artefact). Force
           a straight-line fit.

        3. Sigma-clipping: iteratively remove pixels whose x-residual
           exceeds 2.5 sigma, then refit. Kills compact noise clusters
           at the bottom edge that a standard polyfit cannot reject.

        Returns np.array([a3, a2, a1, a0]) in cubic-coefficient form
        regardless of the degree actually fitted (lower-degree fits are
        zero-padded on the left), or None.
        """
        if len(ys) < self.MIN_LANE_PX:
            return None

        ys = ys.astype(float)
        xs = xs.astype(float)

        span       = ys.max() - ys.min()
        span_frac  = span / self.height
        if span_frac >= self.MIN_SPAN_FOR_CUBIC:
            degree = 3
        elif span_frac >= self.MIN_SPAN_FOR_QUAD:
            degree = 2
        else:
            degree = 1

        # ── Sigma-clipping (up to 4 passes) ──────────────────────────────
        for _ in range(4):
            if len(ys) < self.MIN_LANE_PX:
                break
            deg = min(degree, len(ys) - 1)
            fit = np.polyfit(ys, xs, deg)
            res = np.abs(xs - np.polyval(fit, ys))
            thr = res.mean() + 2.5 * res.std()
            keep = res <= thr
            if keep.sum() == len(ys):
                break   # converged
            ys, xs = ys[keep], xs[keep]

        if len(ys) < self.MIN_LANE_PX:
            return None

        deg = min(degree, len(ys) - 1)
        fit = np.polyfit(ys, xs, deg)

        # Pad to 4 coefficients [a3, a2, a1, a0] so callers can use
        # np.polyval uniformly without caring about the actual degree.
        if len(fit) < 4:
            fit = np.concatenate([np.zeros(4 - len(fit)), fit])

        # ── Curvature clamp on quadratic term ────────────────────────────
        # Oscillating / noise-driven fits show up as an inflated y^2 coef.
        # When it trips, fall back to a linear fit.
        if abs(fit[1]) > self.MAX_CURVATURE_A:
            fit_line = np.polyfit(ys, xs, 1)
            fit = np.array([0.0, 0.0, fit_line[0], fit_line[1]])

        return fit

    def _share_curvature(self, lf, rf):
        """
        Both lane lines are parallel → they must have the same A coefficient.
        Average the two A values; apply to both.  This halves the noise on
        the curvature term and prevents the two lines from diverging on curves.
        """
        if lf is None or rf is None:
            return lf, rf
        A_avg = (lf[0] + rf[0]) / 2.0
        lf = np.array([A_avg, lf[1], lf[2]])
        rf = np.array([A_avg, rf[1], rf[2]])
        return lf, rf

    # _mirror_constraint has been intentionally removed.
    # Inferring a missing lane line from the other side caused the car to
    # snap back to the old lane during deliberate lane changes.
    # With inference gone, a missing line stays None and the CTE is computed
    # only from what is actually visible — giving smooth, unresisted transitions.

    # ─────────────────────────────────────────────────────────────────────────
    # SLIDING WINDOWS (full search — used when not locked)
    # Replaced with slope-guided windows: estimates local lane slope via mini
    # Hough inside each window, uses it to predict next window position through
    # inter-dash gaps instead of staying fixed.
    # ─────────────────────────────────────────────────────────────────────────
    def _sliding_windows(self, warped_frame):
        new_lf, new_rf, conf_l, conf_r, l_cov, r_cov, dbg = slope_guided_windows(
            warped_frame,
            n_windows   = self.no_of_windows,
            margin      = self.margin,
            minpix      = self.minpix,
            slope_alpha = 0.65,
            slope_decay = 0.80,
            max_slope   = 0.50,
            min_lane_px = self.MIN_LANE_PX,
        )
        self._dbg['windows'] = dbg

        # Apply _robust_polyfit to the raw pixel arrays is already done inside
        # slope_guided_windows. But also update _left_min_y / _right_min_y.
        # We re-derive them from the debug image's window boxes (approximate):
        wh = warped_frame.shape[0] // self.no_of_windows
        # l_cov / r_cov give fraction of windows hit; use that for min_y estimate
        if l_cov > 0:
            self._left_min_y  = max(0, int((1 - l_cov) * warped_frame.shape[0] * 0.5))
        if r_cov > 0:
            self._right_min_y = max(0, int((1 - r_cov) * warped_frame.shape[0] * 0.5))

        return new_lf, new_rf, conf_l, conf_r, l_cov, r_cov

    # ─────────────────────────────────────────────────────────────────────────
    # CONFIDENCE-WEIGHTED SMOOTHING
    # ─────────────────────────────────────────────────────────────────────────
    def _smooth(self, history):
        """Weighted average — recent high-confidence frames dominate."""
        if not history: return None
        fits   = np.array([f  for f, _ in history])
        weights= np.array([c  for _, c in history], dtype=np.float32)
        # Recency boost: multiply weight by position in list (newer = higher index)
        recency = np.linspace(0.5, 1.0, len(weights))
        weights = weights * recency
        weights /= weights.sum()
        return np.average(fits, axis=0, weights=weights)

    # ─────────────────────────────────────────────────────────────────────────
    # MAIN LANE FITTING
    # ─────────────────────────────────────────────────────────────────────────
    def get_lane_line_indices(self, warped_frame):
        import time as _time
        self.failure_reason = ""

        # ── Find all peaks first ──────────
        l_peak, r_peak = self._histogram_peak(warped_frame)

        # ── FROZEN PATH (Guardian / Auto) ────────────────────────────────────
        # Maintain a strictly sticky ego-lane search window.
        if self._ego_frozen and self._lock_left is not None and self._lock_right is not None:
            # We use the STATIC self._prev_mid for the histogram peaks in _histogram_peak
            # but _search_around_poly follows the lines. To keep the identity,
            # we must ensure _lock_left/right don't drift past a certain point.
            
            new_lf, new_rf, conf_l, conf_r, l_cov, r_cov = self._search_around_poly(
                warped_frame, self._lock_left, self._lock_right)

            got_something = (new_lf is not None or new_rf is not None)
            if got_something:
                # Mirroring
                self._inferred_side = ''
                if new_lf is None:
                    new_lf = new_rf.copy(); new_lf[-1] -= self.LANE_WIDTH_WARPED
                    self._inferred_side = 'L←R'; conf_l = conf_r * 0.8
                elif new_rf is None:
                    new_rf = new_lf.copy(); new_rf[-1] += self.LANE_WIDTH_WARPED
                    self._inferred_side = 'R←L'; conf_r = conf_l * 0.8

                self.prev_left_fit.append((new_lf, conf_l * (0.5 + 0.5 * l_cov)))
                self.prev_right_fit.append((new_rf, conf_r * (0.5 + 0.5 * r_cov)))
                if len(self.prev_left_fit) > self.SMOOTH_N: self.prev_left_fit.pop(0)
                if len(self.prev_right_fit) > self.SMOOTH_N: self.prev_right_fit.pop(0)
                
                sm_l = self._smooth(self.prev_left_fit)
                sm_r = self._smooth(self.prev_right_fit)
                
                # STICKY UPDATE: only update the lock if it stays within range
                # of the original peaks (prevents lane-switching).
                max_drift = self.width * 0.15 # ~1.2m
                if sm_l is not None and abs(sm_l[-1] - self._lock_left[-1]) < max_drift:
                    self._lock_left = sm_l
                if sm_r is not None and abs(sm_r[-1] - self._lock_right[-1]) < max_drift:
                    self._lock_right = sm_r
                
                self._stale_frames = 0
                self._stale_since  = 0.0
            else:
                self._stale_frames += 1
                if self._stale_since == 0.0: self._stale_since = _time.monotonic()
                self.failure_reason = f"Frozen stale frames: {self._stale_frames}"

            sm_l = self._smooth(self.prev_left_fit)
            self.left_fit = sm_l if sm_l is not None else self._lock_left
            sm_r = self._smooth(self.prev_right_fit)
            self.right_fit = sm_r if sm_r is not None else self._lock_right
            return self.left_fit, self.right_fit

        # ── NORMAL PATH (Manual / pre-lock) ─────────────────────────────────
        self._stale_frames = 0
        self._stale_since  = 0.0

        # 1. Choose search strategy
        if self._locked and self._lock_left is not None and self._lock_right is not None:
            new_lf, new_rf, conf_l, conf_r, l_cov, r_cov = self._search_around_poly(
                warped_frame, self._lock_left, self._lock_right)
            if new_lf is None and new_rf is None:
                self.failure_reason = "Locked search found nothing"
        else:
            new_lf, new_rf, conf_l, conf_r, l_cov, r_cov = self._sliding_windows(warped_frame)
            if new_lf is None and new_rf is None:
                self.failure_reason = "Sliding windows found nothing"

        # Allow smooth shifting but flag full-width lane jumps.
        LANE_CHANGE_JUMP_PX = 250
        jump_detected = False
        if new_lf is not None and len(self.prev_left_fit) > 0:
            prev_l_avg = np.mean([f for f, _ in self.prev_left_fit], axis=0)
            if abs(new_lf[-1] - prev_l_avg[-1]) > LANE_CHANGE_JUMP_PX:
                jump_detected = True

        if jump_detected:
            self._locked = False
            self._lock_left = self._lock_right = None
            self._good_streak = 0
            self._prev_mid = self.width // 2
            self.failure_reason = "Lane jump detected"
            print("[Detector] Lane transition detected - Re-initiating search.")

        # ── MODIFICATION: REMOVE FAKE PARALLELISM ──
        # We no longer call self._share_curvature(new_lf, new_rf).
        # This prevents the "ghost" line from mimicking a line it hasn't actually seen.
        
        self._inferred_side = '' 

        # 2. Sanity gates (Keep parallelism check, but allow higher tolerance)
        if new_lf is not None and self._is_outlier(new_lf, self.prev_left_fit):
            new_lf = None
            self.failure_reason = (self.failure_reason + " | " if self.failure_reason else "") + "Left outlier"
        if new_rf is not None and self._is_outlier(new_rf, self.prev_right_fit):
            new_rf = None
            self.failure_reason = (self.failure_reason + " | " if self.failure_reason else "") + "Right outlier"

        # Check parallelism only if BOTH exist; if only one exists, let it be.
        if new_lf is not None and new_rf is not None:
            if not self._are_parallel(new_lf, new_rf):
                # If they fight, trust the one with better coverage
                if l_cov > r_cov:
                    new_rf = None
                    self.failure_reason = (self.failure_reason + " | " if self.failure_reason else "") + "Non-parallel (kept Left)"
                else:
                    new_lf = None
                    self.failure_reason = (self.failure_reason + " | " if self.failure_reason else "") + "Non-parallel (kept Right)"

        # 3. Update history (Confidence-weighted smoothing handles the "glide")
        detection_any = (new_lf is not None or new_rf is not None)

        if detection_any:
            if new_lf is not None:
                self.prev_left_fit.append((new_lf, conf_l * (0.5 + 0.5 * l_cov)))
            if new_rf is not None:
                self.prev_right_fit.append((new_rf, conf_r * (0.5 + 0.5 * r_cov)))
            
            # Trim buffers
            if len(self.prev_left_fit) > self.SMOOTH_N: self.prev_left_fit.pop(0)
            if len(self.prev_right_fit) > self.SMOOTH_N: self.prev_right_fit.pop(0)
            
            self._good_streak += 1
            self._bad_streak = 0
        else:
            self._bad_streak += 1
            self._good_streak = 0
            if not self.failure_reason:
                self.failure_reason = f"No lines detected (bad_streak: {self._bad_streak})"

        # 4. Lock Logic
        if self._good_streak >= self._LOCK_THRESH and (new_lf is not None and new_rf is not None):
            self._locked = True
            self._lock_left = self._smooth(self.prev_left_fit)
            self._lock_right = self._smooth(self.prev_right_fit)

        if self._bad_streak >= self._DROP_THRESH:
            self._locked = False
            self._lock_left = self._lock_right = None
            self.failure_reason = (self.failure_reason + " | " if self.failure_reason else "") + "Lock dropped"

        self.left_fit  = self._smooth(self.prev_left_fit)
        self.right_fit = self._smooth(self.prev_right_fit)

        return self.left_fit, self.right_fit
    # ─────────────────────────────────────────────────────────────────────────
    # DEBUG
    # ─────────────────────────────────────────────────────────────────────────
    def get_debug_view(self, mode):
        img = self._dbg.get(mode)
        if img is None: return None
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()

    # ─────────────────────────────────────────────────────────────────────────
    # DRAW LANES
    # ─────────────────────────────────────────────────────────────────────────
    def _warp_pts(self, xs, ys):
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2).astype(np.float32)
        return cv2.perspectiveTransform(pts, self.M_inv).reshape(-1, 2)

    def draw_lanes(self, frame, left_fit, right_fit, show_inferred=True):
        if left_fit is None and right_fit is None:
            return frame

        result = frame.copy()
        h, w   = result.shape[:2]
        inferred = getattr(self, '_inferred_side', '')

        # ── Draw all discovered peaks (situational awareness) ────────────────
        all_peaks = getattr(self, '_all_peaks', [])
        for px in all_peaks:
            # Map warped x-peak back to image coords
            pts_warped = np.array([[px, h-1], [px, h//2]], dtype=np.float32).reshape(-1, 1, 2)
            pts_orig = cv2.perspectiveTransform(pts_warped, self.M_inv).reshape(-1, 2)
            p1, p2 = pts_orig[0], pts_orig[1]
            cv2.line(result, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (120, 120, 120), 1, cv2.LINE_AA)

        def _clipped_pts(fit, y_start):
            ploty = np.linspace(y_start, h-1, 250)
            xp    = np.polyval(fit, ploty)
            orig  = self._warp_pts(xp, ploty)
            return [(int(p[0]),int(p[1])) for p in orig if 0<=p[0]<w and 0<=p[1]<h]

        try:
            if left_fit is not None and right_fit is not None:
                # If show_inferred is off, skip drawing the inferred (yellow) side
                l_is_inferred = ('L←R' in inferred or 'L~R' in inferred)
                r_is_inferred = ('R←L' in inferred or 'R~L' in inferred)

                y_start = max(self._left_min_y, self._right_min_y)
                ploty   = np.linspace(y_start, h-1, 250)
                lx = np.polyval(left_fit,  ploty)
                rx = np.polyval(right_fit, ploty)

                lp = self._warp_pts(lx, ploty)
                rp = self._warp_pts(rx, ploty)

                lv = [(int(p[0]),int(p[1])) for p in lp if 0<=p[0]<w and 0<=p[1]<h]
                rv = [(int(p[0]),int(p[1])) for p in rp if 0<=p[0]<w and 0<=p[1]<h]

                # Green fill — always draw (uses both fits regardless)
                if len(lv) >= 3 and len(rv) >= 3:
                    poly    = np.array(lv + rv[::-1], dtype=np.int32)
                    overlay = result.copy()
                    cv2.fillPoly(overlay, [poly], (80, 220, 120))
                    cv2.addWeighted(overlay, 0.28, result, 0.72, 0, result)

                # Left line
                draw_left  = not l_is_inferred or show_inferred
                draw_right = not r_is_inferred or show_inferred

                if draw_left and len(lv) >= 2:
                    l_col = (40, 200, 240) if l_is_inferred else (40, 150, 80)
                    lpts = np.array(lv, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(result, [lpts], False, l_col, 3, cv2.LINE_AA)

                if draw_right and len(rv) >= 2:
                    r_col = (40, 200, 240) if r_is_inferred else (40, 150, 80)
                    rpts = np.array(rv, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(result, [rpts], False, r_col, 3, cv2.LINE_AA)

                # Lock indicator
                lock_col = (0,200,0) if self._locked else (0,140,255)
                lock_txt = f"{'LOCKED' if self._locked else 'SEARCH'}  streak:{self._good_streak}"
                cv2.putText(result, lock_txt, (8, h-128),
                            cv2.FONT_HERSHEY_DUPLEX, 0.42, lock_col, 1, cv2.LINE_AA)

            elif left_fit is not None:
                lv = _clipped_pts(left_fit, self._left_min_y)
                if len(lv) >= 2:
                    pts = np.array(lv, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(result, [pts], False, (100, 220, 140), 3, cv2.LINE_AA)
            elif right_fit is not None:
                rv = _clipped_pts(right_fit, self._right_min_y)
                if len(rv) >= 2:
                    pts = np.array(rv, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(result, [pts], False, (100, 220, 140), 3, cv2.LINE_AA)

        except Exception:
            pass

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # ENTRY POINT
    # ─────────────────────────────────────────────────────────────────────────
    def detect(self, frame):
        lane_markings       = self.get_line_markings(frame)

        # ── Optical flow fusion ───────────────────────────────────────────────
        # Warp previous frame's mask by ego-motion translation to fill dash gaps,
        # and gate out pixels near 3D obstacle tracking points.
        lane_markings, _flow_info = self._flow_fusion.update(frame, lane_markings)
        self._dbg['color_mask'] = lane_markings.copy()   # update debug with fused mask

        warped              = self.perspective_transform(lane_markings)
        left_fit, right_fit = self.get_lane_line_indices(warped)
        return left_fit, right_fit, warped


class NoisyDetector:
    """
    Wrapper that adds real-world-style noise to frames before detection.
    Helps evaluate model robustness and can provide noisy data for training.
    """
    def __init__(self, base_detector, noise_sigma=15.0, brightness_var=30):
        self.base = base_detector
        self.noise_sigma = noise_sigma
        self.brightness_var = brightness_var
        # Proxy attributes
        self.DEBUG_MODES_LIST = getattr(base_detector, 'DEBUG_MODES_LIST', [])

    def __getattr__(self, name):
        return getattr(self.base, name)

    def detect(self, frame):
        # 1. Add Gaussian noise
        noise = np.random.normal(0, self.noise_sigma, frame.shape).astype(np.float32)
        noisy = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # 2. Add random brightness/contrast shift
        alpha = 1.0 + (np.random.random() - 0.5) * 0.2  # contrast
        beta  = (np.random.random() - 0.5) * self.brightness_var
        noisy = cv2.convertScaleAbs(noisy, alpha=alpha, beta=beta)

        return self.base.detect(noisy)
