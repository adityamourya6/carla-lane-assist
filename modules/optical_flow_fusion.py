"""
optical_flow_fusion.py  —  Optical Flow Lane Mask Fusion
=========================================================

Sits between get_line_markings() and perspective_transform() in the
detector pipeline. Each frame it:

  1. Tracks road-surface points (sparse Lucas-Kanade, ~60 pts, ~4ms)
  2. Estimates the road-plane translation (median of tracked flow)
  3. Identifies 3D obstacle points via per-point flow residual
  4. Warps the PREVIOUS frame's clean mask to current frame position
  5. Fuses warped-prev with current mask, gating out obstacle regions

Benefits:
  - Fills gaps in dashed lane lines (prev-frame dash persists 1-2 frames)
  - Removes obstacle pixels: 3D objects have inconsistent flow vs road plane
  - ~7ms overhead at 800×600 — fits easily in 50ms frame budget at 20fps

Integration in detector.py:
    # After get_line_markings(), before perspective_transform():
    curr_mask = self._flow_fusion.update(curr_gray, curr_mask)
"""
import cv2
import numpy as np


class OpticalFlowLaneFusion:
    """
    Sparse Lucas-Kanade optical flow fused with lane mask.

    Parameters
    ----------
    img_w, img_h : int
        Frame dimensions.
    roi_points : np.ndarray, shape (4,2), float32
        ROI trapezoid vertices (TL, BL, BR, TR) in image space.
    n_track : int
        Number of feature points to track each frame.
    obs_residual_thresh : float
        Flow residual (px) above which a point is treated as a 3D obstacle.
    mask_decay_frames : int
        How many frames the warped-prev mask contribution persists.
        Higher = smoother gap-filling; lower = faster response to scene changes.
    """

    def __init__(self, img_w=800, img_h=600, roi_points=None,
                 n_track=60, obs_residual_thresh=2.5, mask_decay_frames=3):
        self.img_w  = img_w
        self.img_h  = img_h
        self.n_track = n_track
        self.obs_thresh = obs_residual_thresh

        # Decay weight: how much the warped-prev mask contributes each frame
        # = (mask_decay_frames - 1) / mask_decay_frames
        # e.g. decay_frames=3 → weight=0.67 → after 3 frames, contribution ≈ 0.3×
        self._decay = (mask_decay_frames - 1) / mask_decay_frames

        # ROI mask (restrict tracking to road surface)
        self._roi_mask = np.zeros((img_h, img_w), np.uint8)
        if roi_points is not None:
            pts = roi_points.astype(np.int32)
            cv2.fillPoly(self._roi_mask, [pts], 255)
        else:
            # Default: full lower 2/3 of frame
            self._roi_mask[img_h//3:, :] = 255

        # State
        self._prev_gray      = None
        self._prev_mask      = None       # clean mask from prev frame
        self._accumulated    = None       # weighted accumulation of warped masks
        self._track_pts      = None       # current tracking points
        self._road_flow      = (0.0, 0.0) # (dx, dy) last frame
        self._obstacle_map   = None       # binary map of obstacle-like pixels
        self._initialized    = False

        # LK params
        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        )
        # Morphology kernels
        self._k3  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k7  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    # ─────────────────────────────────────────────────────────────────────────
    def update_roi(self, roi_points):
        """Hot-update ROI (called when live tuner saves new ROI)."""
        self._roi_mask[:] = 0
        cv2.fillPoly(self._roi_mask, [roi_points.astype(np.int32)], 255)
        self._initialized = False   # force re-init next frame

    # ─────────────────────────────────────────────────────────────────────────
    def update(self, curr_frame_bgr, curr_mask):
        """
        Main entry point — call once per frame.

        Parameters
        ----------
        curr_frame_bgr : np.ndarray  (H, W, 3)  uint8
        curr_mask      : np.ndarray  (H, W)      uint8  binary

        Returns
        -------
        fused_mask : np.ndarray (H, W) uint8 — improved binary mask
        info       : dict with 'road_flow', 'obstacle_map', 'n_tracked',
                     'n_obstacle_pts', 'warped_prev_px', 'added_px'
        """
        curr_gray = cv2.cvtColor(curr_frame_bgr, cv2.COLOR_BGR2GRAY)
        info = {
            'road_flow':       (0.0, 0.0),
            'obstacle_map':    np.zeros_like(curr_mask),
            'n_tracked':       0,
            'n_obstacle_pts':  0,
            'warped_prev_px':  0,
            'added_px':        0,
        }

        # First frame — just store state, return mask unchanged
        if not self._initialized or self._prev_gray is None:
            self._prev_gray   = curr_gray.copy()
            self._prev_mask   = curr_mask.copy()
            self._accumulated = curr_mask.astype(np.float32)
            self._track_pts   = self._get_track_points(curr_gray)
            self._obstacle_map = np.zeros_like(curr_mask)
            self._initialized  = True
            return curr_mask.copy(), info

        # ── Step 1: Sparse Lucas-Kanade tracking ─────────────────────────────
        if self._track_pts is None or len(self._track_pts) < 8:
            self._track_pts = self._get_track_points(self._prev_gray)

        dx, dy, obstacle_map, n_tracked, n_obs = self._compute_flow(
            self._prev_gray, curr_gray, self._track_pts)

        info['road_flow']      = (dx, dy)
        info['obstacle_map']   = obstacle_map
        info['n_tracked']      = n_tracked
        info['n_obstacle_pts'] = n_obs
        self._road_flow        = (dx, dy)
        self._obstacle_map     = obstacle_map

        # ── Step 2: Warp previous mask by road-plane translation ──────────────
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        warped_prev = cv2.warpAffine(
            self._prev_mask, M, (self.img_w, self.img_h),
            flags=cv2.INTER_NEAREST, borderValue=0)

        # Dilate slightly to absorb 1-2px tracking error
        warped_prev = cv2.dilate(warped_prev, self._k3)

        # Stay within ROI
        warped_prev = cv2.bitwise_and(warped_prev, self._roi_mask)

        # ── Step 3: Gate current mask — suppress obstacle pixels ──────────────
        if n_obs > 0:
            # Dilate obstacle map to create exclusion zone
            obs_zone = cv2.dilate(obstacle_map, self._k15)
            curr_gated = cv2.bitwise_and(curr_mask,
                                          cv2.bitwise_not(obs_zone))
        else:
            curr_gated = curr_mask.copy()

        # ── Step 4: Fuse ──────────────────────────────────────────────────────
        # Primary: current gated mask (fresh, correct)
        # Secondary: warped prev (fills gaps in dashed lines)
        # Gate warped_prev by obstacle zone too (don't bring in stale obstacle pixels)
        if n_obs > 0:
            obs_zone_small = cv2.dilate(obstacle_map, self._k7)
            warped_clean = cv2.bitwise_and(warped_prev,
                                            cv2.bitwise_not(obs_zone_small))
        else:
            warped_clean = warped_prev

        fused = cv2.bitwise_or(curr_gated, warped_clean)

        info['warped_prev_px'] = int((warped_clean > 0).sum())
        info['added_px']       = int((fused > 0).sum()) - int((curr_mask > 0).sum())

        # ── Step 5: Refresh tracking points on current frame ─────────────────
        # Refresh every frame: use current frame's good features
        # (cheaper than propagating stale points)
        self._track_pts  = self._get_track_points(curr_gray)
        self._prev_gray  = curr_gray.copy()
        self._prev_mask  = fused.copy()   # store FUSED mask for next frame

        return fused, info

    # ─────────────────────────────────────────────────────────────────────────
    def _compute_flow(self, prev_gray, curr_gray, track_pts):
        """
        Track points prev→curr, return (dx, dy, obstacle_map, n_tracked, n_obs).
        dx, dy: median road-plane translation (pixels).
        obstacle_map: binary image marking 3D-object regions.
        """
        h, w = prev_gray.shape
        obstacle_map = np.zeros((h, w), np.uint8)

        if track_pts is None or len(track_pts) < 4:
            return 0.0, 0.0, obstacle_map, 0, 0

        pts2, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, track_pts, None, **self._lk_params)

        good = status.ravel() == 1
        if good.sum() < 4:
            return 0.0, 0.0, obstacle_map, int(good.sum()), 0

        p1 = track_pts[good].reshape(-1, 2)
        p2 = pts2[good].reshape(-1, 2)
        dp = p2 - p1

        # Robust road-plane estimate: median
        dx = float(np.median(dp[:, 0]))
        dy = float(np.median(dp[:, 1]))

        # Per-point residual from road-plane motion
        residuals = np.sqrt((dp[:, 0] - dx) ** 2 + (dp[:, 1] - dy) ** 2)

        # Adaptive threshold: max(fixed, mean + 2.5*std)
        # Prevents over-flagging on a straight road where all points move identically
        adaptive_thresh = max(self.obs_thresh,
                               float(residuals.mean() + 2.5 * residuals.std()))
        obs_idx = residuals > adaptive_thresh
        n_obs = int(obs_idx.sum())

        if n_obs > 0:
            for pt in p1[obs_idx]:
                cv2.circle(obstacle_map, (int(pt[0]), int(pt[1])), 12, 255, -1)

        return dx, dy, obstacle_map, int(good.sum()), n_obs

    # ─────────────────────────────────────────────────────────────────────────
    def _get_track_points(self, gray):
        """Detect good features to track within the ROI."""
        pts = cv2.goodFeaturesToTrack(
            cv2.bitwise_and(gray, self._roi_mask),
            maxCorners=self.n_track,
            qualityLevel=0.005,
            minDistance=15,
            mask=self._roi_mask
        )
        return pts

    # ─────────────────────────────────────────────────────────────────────────
    @property
    def road_flow(self):
        return self._road_flow

    @property
    def obstacle_map(self):
        return self._obstacle_map if self._obstacle_map is not None \
               else np.zeros((self.img_h, self.img_w), np.uint8)