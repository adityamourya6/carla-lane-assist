import cv2


class LaneDeviationAlert:
    """
    Checks cross-track error and triggers WARNING or CRITICAL alerts.

    Severity levels
    ---------------
    NONE     — vehicle is well within the lane
    WARNING  — vehicle is drifting (> 30% of half lane width)
    CRITICAL — vehicle is about to cross the line (> 60% of half lane width)

    Hysteresis
    ----------
    Enter/exit thresholds differ so the severity doesn't chatter when the
    deviation sits right on a boundary. A short hold counter also forces
    a transition to persist across a few frames before it takes effect.
    """

    def __init__(self,
                 warning_threshold=0.30,
                 critical_threshold=0.60,
                 release_margin=0.08,
                 hold_frames=3,
                 direction_deadband=0.05):
        """
        warning_threshold   : fraction of half-lane-width that triggers WARNING
        critical_threshold  : fraction of half-lane-width that triggers CRITICAL
        release_margin      : how far below the entry threshold the deviation
                              must fall before the severity is downgraded
        hold_frames         : number of consecutive frames a new severity must
                              persist before it is accepted (debounce)
        direction_deadband  : |cte| / half-lane below this keeps the last
                              steer hint instead of flipping LEFT/RIGHT
        """
        self.warning_threshold   = warning_threshold
        self.critical_threshold  = critical_threshold
        self.release_margin      = release_margin
        self.hold_frames         = max(1, int(hold_frames))
        self.direction_deadband  = direction_deadband

        self.severity            = "NONE"
        self.alert_active        = False
        self._pending_severity   = "NONE"
        self._pending_count      = 0
        self._last_direction     = "RIGHT"

    def _raw_severity(self, deviation_ratio):
        """Severity with hysteresis applied relative to the current state."""
        w_up = self.warning_threshold
        c_up = self.critical_threshold
        w_dn = max(0.0, self.warning_threshold  - self.release_margin)
        c_dn = max(w_up, self.critical_threshold - self.release_margin)

        if self.severity == "CRITICAL":
            if deviation_ratio < c_dn:
                return "WARNING" if deviation_ratio > w_dn else "NONE"
            return "CRITICAL"

        if self.severity == "WARNING":
            if deviation_ratio > c_up:
                return "CRITICAL"
            if deviation_ratio < w_dn:
                return "NONE"
            return "WARNING"

        # currently NONE
        if deviation_ratio > c_up:
            return "CRITICAL"
        if deviation_ratio > w_up:
            return "WARNING"
        return "NONE"

    def check(self, cte_pixels, lane_width_pixels):
        """
        Parameters
        ----------
        cte_pixels        : float — cross-track error in pixels
        lane_width_pixels : float — full lane width in pixels

        Returns
        -------
        severity : str — "NONE", "WARNING", or "CRITICAL"
        """
        if lane_width_pixels is None or lane_width_pixels == 0:
            self.severity          = "NONE"
            self.alert_active      = False
            self._pending_severity = "NONE"
            self._pending_count    = 0
            return self.severity

        deviation_ratio = abs(cte_pixels) / (lane_width_pixels / 2)
        target = self._raw_severity(deviation_ratio)

        if target == self.severity:
            self._pending_severity = target
            self._pending_count    = 0
        else:
            if target == self._pending_severity:
                self._pending_count += 1
            else:
                self._pending_severity = target
                self._pending_count    = 1

            # Promotions (towards higher severity) take effect immediately so
            # we never under-warn; demotions must survive hold_frames.
            order = {"NONE": 0, "WARNING": 1, "CRITICAL": 2}
            promoting = order[target] > order[self.severity]
            if promoting or self._pending_count >= self.hold_frames:
                self.severity       = target
                self._pending_count = 0

        self.alert_active = self.severity != "NONE"
        return self.severity

    def draw_alert(self, frame, severity, cte_meters, lane_width_pixels=None,
                   cte_pixels=None):
        """
        Draw alert box in top-left corner of frame.

        Colors:
          NONE     → green
          WARNING  → orange
          CRITICAL → red
        """
        color_map = {
            "NONE":     (0, 200, 0),
            "WARNING":  (0, 165, 255),
            "CRITICAL": (0, 0, 255),
        }
        color = color_map.get(severity, (0, 200, 0))

        cv2.rectangle(frame, (10, 10), (340, 95), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (340, 95), color, 3)

        cv2.putText(frame, severity,
                    (25, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)

        # Suggested steering direction.
        # Convention (see modules/geometry.py): cte = lane_center - vehicle_center
        #   cte > 0 → car is LEFT of centre  → steer RIGHT to re-centre
        #   cte < 0 → car is RIGHT of centre → steer LEFT  to re-centre
        # A small deadband around zero holds the last hint so the label does
        # not flip LEFT/RIGHT while the car sits near the centreline.
        if lane_width_pixels and cte_pixels is not None:
            deadband_m = self.direction_deadband * (lane_width_pixels / 2) \
                         * (cte_meters / cte_pixels if cte_pixels else 0.0)
        else:
            deadband_m = 0.02  # ~2 cm fallback

        if cte_meters > deadband_m:
            direction = "RIGHT"
        elif cte_meters < -deadband_m:
            direction = "LEFT"
        else:
            direction = self._last_direction
        self._last_direction = direction

        offset_label = f"Steer {direction} {abs(cte_meters):.2f}m"
        cv2.putText(frame, offset_label,
                    (25, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame
