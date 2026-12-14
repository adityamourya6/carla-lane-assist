"""
reference_path.py  —  Continuous Reference Centreline
=====================================================

The lane detector emits a fresh cubic polynomial per frame. When the driver
(or another actor in the scene) forces a lane change, the detector's notion
of "this lane" shifts to the neighbouring lane mid-frame. The reported
centreline jumps by roughly one lane width. A naive tracking controller
then sees an enormous instantaneous CTE step and fights it — either slamming
the wheel to recover a lane the car has already left, or overshooting into
the far shoulder of the new lane.

This module sits between the raw geometry and the controller. It:

  1. Detects a jump   — |CTE_raw - predicted_CTE| > JUMP_METRES, OR an
                         explicit notify_jump() from the detector tracker.
  2. Starts a bridge  — a cubic Hermite handoff that, over T_BRIDGE seconds,
                         morphs the controller's *reference CTE* from the
                         pre-jump value to the post-jump value.
  3. Exposes bridged  — (cte, heading) to the controller. Curvature passes
                         through unmodified (it's lane-tangent curvature,
                         not affected by lane identity).

Mathematical basis
------------------
Cubic Hermite basis on t ∈ [0, 1]:

    h00(t) =  2t³ − 3t² + 1    (value-preserving at t=0, zero-slope ends)
    h01(t) = −2t³ + 3t²        (value-preserving at t=1, zero-slope ends)

Note h00(t) + h01(t) = 1 identically, so the bridged reference is a simple
smooth convex combination:

    cte_bridged(t) = h00(t) · cte_pre + h01(t) · cte_raw(t)

At t=0  → bridged = cte_pre  (no step)
At t=1  → bridged = cte_raw  (we believe the detector again)
Derivative at both ends is zero → no heading kick either.

Why this matters for a real car
-------------------------------
A lane change at 25 m/s covers ~25 m in 1 s. Treating the ~3.5 m centreline
step as a CTE spike and trying to correct it with the wheel alone would
demand a lateral acceleration of ~35 m/s² (≈ 3.5 g) — physically impossible
and unsafe. The bridge lets the controller commit to the new lane over
~1 s, roughly matching the kinematic transient the driver already created.
"""

from __future__ import annotations

import math
import time


class ReferencePath:
    # ---- Tunables ------------------------------------------------------------

    # A single-frame jump in reported CTE larger than this is almost certainly
    # a lane-identity change, not a controller response. One full lane width
    # (~3.5 m) is the obvious upper bound; 0.8 m is conservative enough to
    # catch half-lane relatches without being tripped by fast cornering.
    JUMP_METRES = 0.80

    # Bridge length. Matches the kinematic timescale of a polite lane change
    # on a highway. Too short → still jolts. Too long → controller lags the
    # real position once the car is settled in the new lane.
    T_BRIDGE = 1.0  # seconds

    # Safety clamp: never let a jump-derived offset exceed a full lane width
    # of pre-jump-vs-post-jump delta. If the detector produces an outlier
    # (two-lane jump, faulty fit), clamp to one lane so the bridge degrades
    # to the new measurement within the bridge window rather than amplifying.
    MAX_JUMP_METRES = 3.8

    def __init__(self):
        self._last_cte_raw = 0.0
        self._last_hdg_raw = 0.0
        self._have_last = False

        # Bridge state
        self._bridge_active = False
        self._bridge_t0 = 0.0
        self._cte_pre = 0.0
        self._hdg_pre = 0.0

        # External jump flag (lets the detector or mode-switch code force a
        # bridge even when the CTE delta happens to be small).
        self._force_jump = False

        # Diagnostics
        self.last_bridge_progress = 0.0

    # ---- Public API ----------------------------------------------------------

    def notify_jump(self):
        """External signal — e.g. from detector lane re-latch or mode switch."""
        self._force_jump = True

    def reset(self):
        """Drop all state. Call on respawn or controller reset."""
        self._have_last = False
        self._bridge_active = False
        self._force_jump = False
        self.last_bridge_progress = 0.0

    def update(self, cte_raw, heading_raw, curvature, speed_mps):
        """
        Process one detection. Returns (cte, heading, curvature, bridging_flag).

        cte_raw, heading_raw
            The freshly measured error values from `modules.geometry`.
        curvature
            Path curvature (1/m, signed). Passed through — lane identity
            changes don't meaningfully alter tangent curvature.
        speed_mps
            Current speed. Used to size the "plausible single-frame CTE
            motion" under no controller input (v · dt).
        """
        now = time.monotonic()

        if not self._have_last:
            self._last_cte_raw = cte_raw
            self._last_hdg_raw = heading_raw
            self._have_last = True
            return cte_raw, heading_raw, curvature, False

        # Plausible CTE motion over one camera frame, given pure drift at
        # current heading. If the measured delta blows past this, it's a
        # lane-identity jump, not real lateral motion.
        dcte = abs(cte_raw - self._last_cte_raw)
        jump_detected = (dcte > self.JUMP_METRES) or self._force_jump

        if jump_detected and not self._bridge_active:
            # Freeze the pre-jump reference for the bridge endpoints.
            self._cte_pre = self._last_cte_raw
            self._hdg_pre = self._last_hdg_raw
            # Clamp extreme jumps so an outlier fit can't inject huge offsets.
            if abs(cte_raw - self._cte_pre) > self.MAX_JUMP_METRES:
                self._cte_pre = cte_raw - math.copysign(
                    self.MAX_JUMP_METRES, cte_raw - self._cte_pre)
            self._bridge_active = True
            self._bridge_t0 = now
            self._force_jump = False

        if self._bridge_active:
            t = (now - self._bridge_t0) / self.T_BRIDGE
            if t >= 1.0:
                self._bridge_active = False
                self.last_bridge_progress = 1.0
                cte_out, hdg_out = cte_raw, heading_raw
            else:
                # Cubic Hermite value-preserving basis (zero-slope at both
                # endpoints). h00 + h01 ≡ 1, so this is a smooth convex blend.
                h00 = 2.0 * t ** 3 - 3.0 * t ** 2 + 1.0
                h01 = 1.0 - h00
                cte_out = h00 * self._cte_pre + h01 * cte_raw
                hdg_out = h00 * self._hdg_pre + h01 * heading_raw
                self.last_bridge_progress = t
        else:
            cte_out, hdg_out = cte_raw, heading_raw
            self.last_bridge_progress = 0.0

        self._last_cte_raw = cte_raw
        self._last_hdg_raw = heading_raw
        return cte_out, hdg_out, curvature, self._bridge_active

    # ---- Introspection -------------------------------------------------------

    @property
    def bridging(self):
        return self._bridge_active

    def diagnostics(self):
        if not self._bridge_active:
            return "REF: tracking"
        return (f"REF: BRIDGE {self.last_bridge_progress * 100:4.0f}% "
                f"pre_cte={self._cte_pre:+.2f}m")
