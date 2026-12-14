"""
slope_windows.py  —  Slope-Guided Sliding Windows
==================================================

Replaces the standard sliding-window search with a version that estimates
the LOCAL SLOPE (dx/dy) of the lane marking inside each window using a
mini Hough transform, then uses that slope to PREDICT where the lane
will be in the next window — even when there are no pixels in between.

Why this is better than standard sliding windows for dashed lanes:
----------------------------------------------------------------------
Standard SW:  when a window hits an inter-dash gap (no pixels), the
              window center stays fixed at the last seen position.
              This lets the search drift onto nearby noise or obstacles.

Slope-guided: the slope estimated from the last VISIBLE dash is used to
              advance the window center through the gap:
                x_next = x_curr + slope * window_height
              The window follows the lane DIRECTION even when invisible.

              When pixels reappear (next dash), the position is corrected.
              The slope itself decays toward zero during gaps (increasing
              uncertainty) so it doesn't drift indefinitely.

Integration:
    Replace detector._sliding_windows() with this module's function.
    Drop-in: same inputs (warped_frame) and outputs (lf, rf, conf_l, conf_r, l_cov, r_cov).
"""
import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def _local_hough_slope(warped, yl, yh, xl, xr, min_seg_len=10):
    """
    Extract local slope (dx/dy) from pixels inside a window using mini-Hough.
    Returns slope float or None if not enough pixels / no lines found.
    """
    window_h = yh - yl
    window_w = xr - xl
    if window_h <= 0 or window_w <= 0:
        return None

    # Crop the window from the warped binary
    mini = warped[yl:yh, xl:xr].copy()
    if mini.sum() < 200:   # < ~8 white pixels, not worth Houghing
        return None

    segs = cv2.HoughLinesP(
        mini, rho=1, theta=np.pi / 180,
        threshold=8,
        minLineLength=min_seg_len,
        maxLineGap=4
    )
    if segs is None or len(segs) == 0:
        return None

    slopes = []
    lengths = []
    for s in segs:
        x1, y1, x2, y2 = s[0]
        dy = float(y2 - y1)
        dx = float(x2 - x1)
        if abs(dy) < 2:
            continue
        raw_slope = dx / dy
        angle_from_vert = abs(np.degrees(np.arctan2(abs(dx), abs(dy))))
        if angle_from_vert > 35:        # too horizontal → noise
            continue
        slopes.append(raw_slope)
        lengths.append(np.sqrt(dx**2 + dy**2))

    if not slopes:
        return None

    # Weighted median by segment length
    lengths = np.array(lengths)
    slopes  = np.array(slopes)
    order   = np.argsort(slopes)
    cum_w   = np.cumsum(lengths[order])
    median_slope = slopes[order[np.searchsorted(cum_w, cum_w[-1] / 2)]]
    return float(median_slope)


# ─────────────────────────────────────────────────────────────────────────────
def slope_guided_windows(
        warped_frame,
        n_windows    = 10,
        margin       = 80,
        minpix       = 30,
        slope_alpha  = 0.65,   # IIR weight for slope update (higher = smoother)
        slope_decay  = 0.80,   # slope fade per gap window (uncertainty growth)
        max_slope    = 0.50,   # reject local slopes above this |dx/dy|
        min_lane_px  = 60,
):
    """
    Slope-guided sliding window search.

    Parameters
    ----------
    warped_frame : np.ndarray  (H, W)  uint8 binary
    n_windows    : int    number of horizontal bands
    margin       : int    half-width of each window in pixels
    minpix       : int    min pixels in window to update position
    slope_alpha  : float  IIR smoothing for slope estimate (0=no smoothing)
    slope_decay  : float  slope fade per empty window (0=instant reset)
    max_slope    : float  max |dx/dy| — larger = horizontal = noise
    min_lane_px  : int    min total pixels to attempt a polynomial fit

    Returns
    -------
    left_fit, right_fit : np.ndarray([a3,a2,a1,a0]) or None
                          (lower-degree fits zero-padded on the left)
    conf_l, conf_r      : float 0–1
    l_cov, r_cov        : float 0–1  (fraction of windows with pixel hits)
    debug_img           : BGR image with window visualization
    """
    h, w = warped_frame.shape
    wh   = h // n_windows

    nz   = warped_frame.nonzero()
    nzy  = np.array(nz[0])
    nzx  = np.array(nz[1])

    # Starting positions from histogram of bottom half
    hist = np.sum(warped_frame[h // 2:, :], axis=0).astype(float)
    mid  = w // 2
    lcx  = int(np.argmax(hist[:mid]))
    rcx  = int(mid + np.argmax(hist[mid:]))

    # Running slope state
    l_slope = 0.0
    r_slope = 0.0

    # Collected pixel indices and window hit positions
    li_all, ri_all   = [], []
    l_wins,  r_wins  = [], []   # window indices with hits
    l_pos,   r_pos   = [], []   # (y_center, x_center) per hit window

    # Debug visualisation
    dbg = cv2.cvtColor(warped_frame, cv2.COLOR_GRAY2BGR)

    for win in range(n_windows):
        yl  = h - (win + 1) * wh
        yh2 = h - win       * wh
        y_c = (yl + yh2) / 2.0

        # Clamp window to frame
        xl1 = max(0, lcx - margin);  xl2 = min(w, lcx + margin)
        xr1 = max(0, rcx - margin);  xr2 = min(w, rcx + margin)

        # Draw dim window outlines
        cv2.rectangle(dbg, (xl1, yl), (xl2, yh2), (100, 60,  0), 1)
        cv2.rectangle(dbg, (xr1, yl), (xr2, yh2), ( 0, 60, 100), 1)

        # Find pixels in each window
        gl = ((nzy >= yl) & (nzy < yh2) & (nzx >= xl1) & (nzx < xl2)).nonzero()[0]
        gr = ((nzy >= yl) & (nzy < yh2) & (nzx >= xr1) & (nzx < xr2)).nonzero()[0]
        li_all.append(gl)
        ri_all.append(gr)

        # ── LEFT update ───────────────────────────────────────────────────────
        if len(gl) >= minpix:
            # Pixel hit: update position and slope
            px_mean_l = float(np.mean(nzx[gl]))
            new_sl = _local_hough_slope(warped_frame, yl, yh2, xl1, xl2)
            if new_sl is not None and abs(new_sl) <= max_slope:
                l_slope = slope_alpha * l_slope + (1 - slope_alpha) * new_sl

            # Blend pixel mean with slope-predicted position
            if abs(l_slope) > 0.02:
                slope_pred = lcx + l_slope * wh
                lcx = int(0.55 * px_mean_l + 0.45 * slope_pred)
            else:
                lcx = int(px_mean_l)

            l_wins.append(win)
            l_pos.append((y_c, float(np.mean(nzx[gl]))))
            cv2.rectangle(dbg, (xl1, yl), (xl2, yh2), (255, 180, 0), 2)
        else:
            # GAP: advance by current slope estimate
            if abs(l_slope) > 0.005:
                lcx = int(round(lcx + l_slope * wh))
                l_slope *= slope_decay           # fade slope in gap
            lcx = int(np.clip(lcx, margin, w - margin))

        # ── RIGHT update ──────────────────────────────────────────────────────
        if len(gr) >= minpix:
            px_mean_r = float(np.mean(nzx[gr]))
            new_sr = _local_hough_slope(warped_frame, yl, yh2, xr1, xr2)
            if new_sr is not None and abs(new_sr) <= max_slope:
                r_slope = slope_alpha * r_slope + (1 - slope_alpha) * new_sr

            if abs(r_slope) > 0.02:
                slope_pred = rcx + r_slope * wh
                rcx = int(0.55 * px_mean_r + 0.45 * slope_pred)
            else:
                rcx = int(px_mean_r)

            r_wins.append(win)
            r_pos.append((y_c, float(np.mean(nzx[gr]))))
            cv2.rectangle(dbg, (xr1, yl), (xr2, yh2), (0, 180, 255), 2)
        else:
            if abs(r_slope) > 0.005:
                rcx = int(round(rcx + r_slope * wh))
                r_slope *= slope_decay
            rcx = int(np.clip(rcx, margin, w - margin))

        # Draw slope arrow from this window center (one row up)
        if abs(l_slope) > 0.02 and yl > wh:
            tip = (int(lcx + l_slope * wh * 0.5), yl - wh // 2)
            cv2.arrowedLine(dbg, (lcx, int(y_c)), tip, (200, 140, 0), 1, tipLength=0.4)
        if abs(r_slope) > 0.02 and yl > wh:
            tip = (int(rcx + r_slope * wh * 0.5), yl - wh // 2)
            cv2.arrowedLine(dbg, (rcx, int(y_c)), tip, (0, 140, 200), 1, tipLength=0.4)

    # ── Coverage ──────────────────────────────────────────────────────────────
    l_cov = len(l_wins) / n_windows
    r_cov = len(r_wins) / n_windows

    # ── Pixel arrays ─────────────────────────────────────────────────────────
    li_flat = np.concatenate(li_all)
    ri_flat = np.concatenate(ri_all)
    lx_px   = nzx[li_flat];  ly_px = nzy[li_flat]
    rx_px   = nzx[ri_flat];  ry_px = nzy[ri_flat]

    def confidence(n): return float(np.clip(n / 1500.0, 0.1, 1.0))
    conf_l = confidence(len(lx_px))
    conf_r = confidence(len(rx_px))

    # ── Fit polynomial from window hit positions ──────────────────────────────
    # Using window centroids is more stable than raw pixels when coverage is sparse
    def fit_poly(positions, px_ys, px_xs, min_span=0.55, frame_h=600,
                 cubic_span=0.65):
        """
        Fit from window hit positions. Falls back to raw pixels if too few
        windows hit. Degree depends on vertical span:
            span >= cubic_span   -> cubic    (degree 3)
            span >= min_span     -> quadratic (degree 2)
            otherwise            -> linear    (degree 1)
        Returns np.array([a3, a2, a1, a0]) (zero-padded for low-degree fits).
        """
        if len(positions) >= 4:
            ys = np.array([p[0] for p in positions])
            xs = np.array([p[1] for p in positions])
        elif len(px_ys) >= min_lane_px:
            ys = px_ys.astype(float)
            xs = px_xs.astype(float)
        else:
            return None

        span = (ys.max() - ys.min()) / frame_h
        if span >= cubic_span:
            deg = 3
        elif span >= min_span:
            deg = 2
        else:
            deg = 1
        deg = min(deg, len(ys) - 1)
        if deg < 1:
            return None

        fit = np.polyfit(ys, xs, deg)
        if len(fit) < 4:
            fit = np.concatenate([np.zeros(4 - len(fit)), fit])

        # Curvature clamp on the quadratic (y^2) term -> force linear if it
        # blows up, same threshold that used to guard the A coefficient.
        if abs(fit[1]) > 0.0015:
            fit_lin = np.polyfit(ys, xs, 1)
            fit = np.array([0.0, 0.0, fit_lin[0], fit_lin[1]])

        return fit

    left_fit  = fit_poly(l_pos, ly_px, lx_px, frame_h=h)
    right_fit = fit_poly(r_pos, ry_px, rx_px, frame_h=h)

    # Draw final fitted curves on debug image
    ploty = np.linspace(0, h - 1, h)
    for fit, col in [(left_fit, (255, 220, 60)), (right_fit, (60, 220, 255))]:
        if fit is None:
            continue
        xs = np.polyval(fit, ploty)
        pts = np.column_stack([xs, ploty]).astype(np.int32)
        valid = (pts[:, 0] >= 0) & (pts[:, 0] < w)
        for i in np.where(valid)[0][:-1]:
            if valid[i + 1]:
                cv2.line(dbg, tuple(pts[i]), tuple(pts[i + 1]), col, 2)

    return left_fit, right_fit, conf_l, conf_r, l_cov, r_cov, dbg