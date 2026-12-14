"""
adaptive_controller.py - PID + Stanley + NMPC lane controllers with passive
driver-learning auto-tuning and HUD-visible tune state.

Three-tier drive architecture (MANUAL / GUARDIAN / AUTO) hosts three
interchangeable steering algorithms:

    PID      — speed-scheduled, heading feed-forward, anti-windup, rate-limited.
    STANLEY  — geometric, arctan-saturated cross-track with heading feed-forward.
    NMPC     — linearised receding-horizon QP (see modules/nmpc_controller).

A ReferencePath layer (see modules/reference_path) smooths lane-identity
jumps with a cubic Hermite bridge before the CTE reaches any of the three
controllers, so a lane change never hits them as a metre-scale step.

Effective update rate is raised above the camera rate by N_SUBSTEPS inner
steps per compute() call — between substeps the state (e_y, e_ψ) is
propagated under a kinematic bicycle model using the controller's own
commanded steer. At the default 30 fps camera × 4 substeps this yields
a 120 Hz control loop without retriggering the detector.
"""

import collections
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from modules.nmpc_controller import NMPCController
from modules.reference_path import ReferencePath


# ══════════════════════════════════════════════════════════════════════════════
#  LANE LOCK
#
#  Two-layer mechanism that keeps the controller targeting the ORIGINAL lane
#  regardless of which lane the detector thinks is "ego":
#
#  Layer 1 — Detector freeze (carla_main calls freeze_ego() on the detector).
#    The CV detector searches only around the locked polynomial; CLRNet freezes
#    its tracked centre-x. Neither can re-latch to an adjacent lane.
#    CTE is therefore already in the locked-lane frame most of the time.
#
#  Layer 2 — CTE offset (this class). Watches for large one-frame CTE steps
#    that indicate the detector re-latched despite the freeze (e.g. line too
#    faint, CLRNet confident on new lane). When such a jump is detected it
#    snaps an offset so the locked CTE stays continuous. On return to the
#    original lane the offset auto-cancels.
#
#  Example (car drifts LEFT one lane, then recovers):
#    offset=0   → cte_raw: 0 … +1.7  → locked_cte: 0 … +1.7   (large = steer right)
#    detector latches left: cte_raw jumps +1.7 → -1.8
#      step = (-1.8+0) - 1.7 = -3.5  →  n=-1  →  offset=+3.5
#      locked_cte = -1.8+3.5 = +1.7  (continuous, car still 1.7 m left of target)
#    car centres in wrong lane: cte_raw=-0.0  → locked_cte=+3.5  (steer right hard)
#    car returns; detector latches back: cte_raw jumps -0.0 → +3.5
#      step = (3.5+3.5)-3.5 = 3.5  →  n=+1  →  offset=0
#      locked_cte = +3.5+0 = +3.5  (car back, offset cancelled)
# ══════════════════════════════════════════════════════════════════════════════

class LaneLock:
    LANE_WIDTH_M     = 3.5    # standard highway lane width
    JUMP_THRESHOLD_M = 1.6    # tightened to catch transitions more reliably
    STALE_HANDOVER_SECS = 4.5 # slightly longer hold for reliability

    def __init__(self):
        self.locked       = False
        self._offset_m    = 0.0
        self._prev_locked = 0.0
        self._target_lane_id = 0 # tracks which physical lane we are in relative to start

    def engage(self, cte_raw):
        self.locked       = True
        self._offset_m    = 0.0
        self._prev_locked = float(cte_raw)
        self._target_lane_id = 0
        print(f"[LaneLock] Engaged — target lane locked.")

    def release(self):
        self.locked       = False
        self._offset_m    = 0.0
        self._prev_locked = 0.0
        self._target_lane_id = 0

    def apply(self, cte_raw):
        """
        Maintains the identity of the engaged lane. If the detector snaps
        to an adjacent lane, this logic adds a 3.5m offset to keep the
        controller's target on the ORIGINAL physical lane.
        """
        if not self.locked:
            return float(cte_raw)

        # The 'locked_cte' is what the car thinks is the error relative to Lane 0.
        locked_cte = float(cte_raw) + self._offset_m
        step       = locked_cte - self._prev_locked

        # If the signal jumps by ~3.5m in one frame, the detector switched lanes.
        if abs(step) > self.JUMP_THRESHOLD_M:
            n = int(round(step / self.LANE_WIDTH_M))
            if n != 0:
                self._offset_m -= n * self.LANE_WIDTH_M
                self._target_lane_id += n
                locked_cte = float(cte_raw) + self._offset_m
                print(f"[LaneLock] Detector jumped {n} lanes — maintaining original identity (Offset: {self._offset_m:.1f}m)")

        self._prev_locked = locked_cte
        return locked_cte

    def check_stale_timeout(self, stale_secs):
        """
        Returns True (releases lock) when the detector has held stale fits
        for longer than STALE_HANDOVER_SECS. Caller should alert + hand over.
        """
        if self.locked and stale_secs >= self.STALE_HANDOVER_SECS:
            print(f"[LaneLock] Stale {stale_secs:.1f}s — releasing, handing to driver")
            self.release()
            return True
        return False

    @property
    def lanes_offset(self):
        """Signed integer count of net lane crossings from the locked lane."""
        return int(round(self._offset_m / self.LANE_WIDTH_M))


# ══════════════════════════════════════════════════════════════════════════════
#  SPEED-BUCKET LEARNER
#  Per-speed-bucket multipliers on Kp / Ki / Kd, persisted to configs/.
#  The PassiveTuner nudges the bucket that matches the *current* window's
#  average speed, so learning at 30 m/s doesn't clobber gains at 8 m/s.
# ══════════════════════════════════════════════════════════════════════════════

class SpeedBuckets:
    """
    Four speed buckets covering [0-8, 8-16, 16-24, 24+] m/s. Each bucket
    carries independent multipliers on Kp / Ki / Kd (identity = 1.0 until
    the tuner has learned something). At query time the bucket returns a
    linearly-interpolated multiplier between adjacent bucket centres so
    gains don't jump as the car crosses a boundary.

    Bucket layout and centres:
        bucket 0 : [ 0,  8)   centre  4 m/s
        bucket 1 : [ 8, 16)   centre 12 m/s
        bucket 2 : [16, 24)   centre 20 m/s
        bucket 3 : [24, +)    centre 30 m/s  (clamped)
    """

    EDGES   = (0.0, 8.0, 16.0, 24.0)
    CENTRES = (4.0, 12.0, 20.0, 30.0)

    # Hard safety rails — nothing the tuner does can push outside these.
    MULT_KP_RANGE = (0.30, 2.50)
    MULT_KI_RANGE = (0.00, 3.00)
    MULT_KD_RANGE = (0.40, 3.00)

    def __init__(self, path=None):
        n = len(self.CENTRES)
        self.mult_kp      = [1.0] * n
        self.mult_ki      = [1.0] * n
        self.mult_kd      = [1.0] * n
        self.clean_count  = [0]   * n
        self.path = path
        if path is not None:
            self.load()

    def bucket_of(self, speed_ms):
        """Return bucket index 0..3 that contains `speed_ms`."""
        for i in range(len(self.EDGES) - 1, -1, -1):
            if speed_ms >= self.EDGES[i]:
                return i
        return 0

    def multipliers(self, speed_ms):
        """Linearly interpolate between adjacent bucket centres."""
        v = max(float(speed_ms), 0.0)
        if v <= self.CENTRES[0]:
            return self.mult_kp[0], self.mult_ki[0], self.mult_kd[0]
        if v >= self.CENTRES[-1]:
            return self.mult_kp[-1], self.mult_ki[-1], self.mult_kd[-1]
        for i in range(len(self.CENTRES) - 1):
            c0, c1 = self.CENTRES[i], self.CENTRES[i + 1]
            if c0 <= v <= c1:
                t = (v - c0) / (c1 - c0)
                return (
                    (1.0 - t) * self.mult_kp[i] + t * self.mult_kp[i + 1],
                    (1.0 - t) * self.mult_ki[i] + t * self.mult_ki[i + 1],
                    (1.0 - t) * self.mult_kd[i] + t * self.mult_kd[i + 1],
                )
        return 1.0, 1.0, 1.0

    def nudge(self, speed_ms, *, kp=None, ki=None, kd=None):
        """Multiplicative nudge applied to the bucket that holds `speed_ms`."""
        b = self.bucket_of(speed_ms)
        if kp is not None:
            self.mult_kp[b] = self._clamp(self.mult_kp[b] * kp, *self.MULT_KP_RANGE)
        if ki is not None:
            self.mult_ki[b] = self._clamp(self.mult_ki[b] * ki, *self.MULT_KI_RANGE)
        if kd is not None:
            self.mult_kd[b] = self._clamp(self.mult_kd[b] * kd, *self.MULT_KD_RANGE)
        self.clean_count[b] = 0
        self.save()
        return b

    def mark_clean(self, speed_ms):
        """Credit the active bucket with one clean window."""
        self.clean_count[self.bucket_of(speed_ms)] += 1

    def summary(self):
        rows = []
        for i, c in enumerate(self.CENTRES):
            rows.append(f"  {c:>4.0f}m/s  kp×{self.mult_kp[i]:.2f} "
                        f"ki×{self.mult_ki[i]:.2f} kd×{self.mult_kd[i]:.2f} "
                        f"clean={self.clean_count[i]}")
        return "\n".join(rows)

    def save(self):
        if self.path is None:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump({
                    "mult_kp":     self.mult_kp,
                    "mult_ki":     self.mult_ki,
                    "mult_kd":     self.mult_kd,
                    "clean_count": self.clean_count,
                }, f, indent=2)
        except OSError as exc:
            print(f"[SpeedBuckets] save failed: {exc}")

    def load(self):
        if self.path is None or not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                data = json.load(f)
            n = len(self.CENTRES)
            def pull(key, default):
                v = data.get(key, [default] * n)
                return [float(x) for x in v[:n]] + [default] * max(0, n - len(v))
            self.mult_kp     = pull("mult_kp", 1.0)
            self.mult_ki     = pull("mult_ki", 1.0)
            self.mult_kd     = pull("mult_kd", 1.0)
            self.clean_count = [int(x) for x in
                                data.get("clean_count", [0] * n)[:n]]
            print(f"[SpeedBuckets] loaded from {self.path}")
        except (OSError, ValueError) as exc:
            print(f"[SpeedBuckets] load failed: {exc}")

    @staticmethod
    def _clamp(v, lo, hi):
        return max(lo, min(hi, v))


# Default persistence path lives alongside the other configs. Resolved once
# here so callers can reuse it without re-deriving the path.
DEFAULT_BUCKETS_PATH = str(
    Path(__file__).resolve().parent.parent / "configs" / "speed_buckets.json"
)


class PassiveTuner:
    """
    Background tuner that blends two signals:

    1. Human driving samples from MANUAL / GUARDIAN-normal windows.
    2. Lane-stability symptoms from the recent CTE trace.

    Human samples teach the tuner how aggressive the driver wants the lane
    centring response to feel. Stability heuristics still tune Ki / Kd and
    catch oscillation, overshoot, and steady offset.
    """

    WINDOW_SEC = 3.0
    NUDGE = 0.08
    HUMAN_BLEND = 0.15
    COMMIT_WINDOWS = 4
    MIN_SPEED_MS = 3.0
    MIN_DRIVER_SAMPLES = 18
    MIN_DRIVER_STEER = 0.035
    MIN_CTE_LEARN = 0.06
    MIN_HEADING_LEARN = 0.015
    # Consecutive windows with the same dominant symptom before we act.
    # Prevents flip-flopping between "drifting -> Kp up" and "overshoot -> Kp down"
    # when the car is legitimately settling.
    SYMPTOM_HOLD = 2

    KP_RANGE = (0.005, 0.60)
    KI_RANGE = (0.000, 0.050)
    # Upper Kd held at 1.2 — higher values amplify measurement noise into the
    # steering command and were the dominant cause of observed oscillation.
    KD_RANGE = (0.010, 1.200)
    KH_RANGE = (0.10, 1.40)

    # Lane-lock: if the measured CTE jumps by more than this between frames
    # the lane detector almost certainly re-latched onto a different lane
    # (either because the driver swayed or a neighbour lane became more
    # visible). Freezing the tuner for a few seconds prevents that jump
    # from being mis-learned as "oscillation" or committed as "stable".
    LANE_JUMP_M        = 1.00
    LANE_JUMP_FREEZE_S = 4.0

    # Driver-maneuver: in MANUAL / GUARDIAN, sustained strong driver input
    # means the human is steering on purpose (lane change, avoidance). Any
    # CTE we record during that window is about the driver's intent, not the
    # controller's performance — don't learn from it and don't count it
    # towards a clean commit.
    DRIVER_ACTIVE_STEER = 0.15
    DRIVER_ACTIVE_HOLD  = 1.0

    def __init__(self):
        self.is_tuning = False
        self._callback = None
        self._history = collections.deque()
        self._window_start = 0.0
        self._clean_count = 0
        self.last_status = ""
        self._pid = None
        self._phase = "IDLE"
        self._last_detail = "waiting"
        self._last_symptom = None
        self._symptom_streak = 0

        # Lane-lock + driver-maneuver state
        self._prev_cte_raw         = None
        self._jump_suspend_until   = 0.0
        self._driver_active_until  = 0.0

    def attach(self, pid):
        self._pid = pid

    def start(self, callback=None):
        self.is_tuning = True
        self._callback = callback
        self._history.clear()
        self._window_start = time.monotonic()
        self._clean_count = 0
        self._last_symptom = None
        self._symptom_streak = 0
        self.last_status = "AUTOTUNE: watching..."
        self._phase = "WATCH"
        self._last_detail = "just drive normally"
        print("\n[AUTOTUNE] Passive tuner started. Just drive normally.")
        print("  Analyses CTE every 3s and nudges gains automatically.")
        print("  MANUAL/GUARDIAN driving additionally teaches Kp/Kh from")
        print("  your corrections; AUTO mode tunes purely by stability.")
        print("  Press A again to cancel.")

    def cancel(self):
        self.is_tuning = False
        self.last_status = ""
        self._phase = "IDLE"
        self._last_detail = "cancelled"
        self._history.clear()
        print("[AUTOTUNE] Cancelled.")

    def feed(self, cte, speed_ms, heading_error_rad=0.0,
             driver_steer=None, pid_suggest=None, mode="AUTO"):
        """Collect one observation frame."""
        if not self.is_tuning or speed_ms < self.MIN_SPEED_MS:
            return

        now = time.monotonic()
        cte_f = float(cte)

        # ── Lane-lock: detect a one-frame CTE jump ────────────────────────────
        # A genuine controller response can't move CTE by a full metre between
        # frames at any realistic frame rate. If it does, the detector has
        # re-latched onto a different lane. Freeze and drop buffered samples
        # so the next window starts from a clean reference.
        if self._prev_cte_raw is not None:
            if abs(cte_f - self._prev_cte_raw) > self.LANE_JUMP_M:
                self._jump_suspend_until = now + self.LANE_JUMP_FREEZE_S
                self._history.clear()
                self._window_start = now
                self._last_symptom = None
                self._symptom_streak = 0
                self._phase = "LOCK"
                self._last_detail = (
                    f"lane jump |Δcte|={abs(cte_f - self._prev_cte_raw):.2f}m"
                    f" — freezing {self.LANE_JUMP_FREEZE_S:.0f}s")
                self.last_status = f"AUTOTUNE: {self._last_detail}"
                print(f"[AUTOTUNE] {self._last_detail}")
        self._prev_cte_raw = cte_f

        if now < self._jump_suspend_until:
            return  # still inside the freeze window

        # ── Driver-maneuver timer: any strong steer in MANUAL/GUARDIAN ────────
        # keeps the "active" flag raised for DRIVER_ACTIVE_HOLD seconds past
        # the input, so a brief relaxation mid-maneuver doesn't re-arm learning.
        if (driver_steer is not None
                and mode in ("MANUAL", "GUARDIAN")
                and abs(driver_steer) >= self.DRIVER_ACTIVE_STEER):
            self._driver_active_until = now + self.DRIVER_ACTIVE_HOLD

        self._history.append({
            "t": now,
            "cte": cte_f,
            "heading": float(heading_error_rad),
            "speed": float(speed_ms),
            "driver_steer": None if driver_steer is None else float(driver_steer),
            "pid_suggest": None if pid_suggest is None else float(pid_suggest),
            "mode": str(mode),
            "driver_active": now < self._driver_active_until,
        })

        cutoff = now - self.WINDOW_SEC
        while self._history and self._history[0]["t"] < cutoff:
            self._history.popleft()

        if (now - self._window_start) >= self.WINDOW_SEC:
            self._window_start = now
            self._analyse()

    def hud_state(self):
        """Small structured snapshot for the HUD."""
        if not self.is_tuning or self._pid is None:
            return None

        pid = self._pid
        sample_count = self._manual_sample_count()
        return {
            "active": True,
            "phase": self._phase,
            "detail": self._last_detail,
            "status": self.last_status,
            "window_progress": float(np.clip(
                (time.monotonic() - self._window_start) / max(self.WINDOW_SEC, 1e-3),
                0.0, 1.0)),
            "sample_count": sample_count,
            "sample_target": self.MIN_DRIVER_SAMPLES,
            "sample_progress": float(np.clip(
                sample_count / max(float(self.MIN_DRIVER_SAMPLES), 1.0), 0.0, 1.0)),
            "stable_count": self._clean_count,
            "stable_target": self.COMMIT_WINDOWS,
            "stable_progress": float(np.clip(
                self._clean_count / max(float(self.COMMIT_WINDOWS), 1.0), 0.0, 1.0)),
            "kp": pid.kp,
            "ki": pid.ki,
            "kd": pid.kd,
            "kh": pid.k_heading,
        }

    def _analyse(self):
        if len(self._history) < 10 or self._pid is None:
            self._phase = "LEARN"
            self._last_detail = "need more lane data"
            self.last_status = "AUTOTUNE: need more lane data..."
            return

        pid = self._pid

        # Driver-maneuver skip: if the human was actively steering at any
        # point in this window (lane change, avoidance), the CTE trace is
        # not about controller performance. Don't learn; don't count clean.
        if any(sample.get("driver_active") for sample in self._history):
            self._phase = "WATCH"
            self._last_detail = "driver maneuvering — not learning"
            gains_txt = (f"Kp={pid.kp:.3f} Ki={pid.ki:.4f} "
                         f"Kd={pid.kd:.3f} Kh={pid.k_heading:.2f}")
            self.last_status = f"AUTOTUNE: driver maneuvering | {gains_txt}"
            return

        ctes = [sample["cte"] for sample in self._history]
        n = len(ctes)

        # Average speed of the window — selects which SpeedBucket gets learned.
        avg_speed = sum(sample["speed"] for sample in self._history) / n
        buckets   = pid.buckets

        crossings = sum(1 for i in range(1, n) if ctes[i - 1] * ctes[i] < 0.0)
        cross_hz = crossings / self.WINDOW_SEC

        peaks = []
        cur_peak = ctes[0]
        for i in range(1, n):
            if abs(ctes[i]) > abs(cur_peak):
                cur_peak = ctes[i]
            if ctes[i - 1] * ctes[i] < 0.0:
                peaks.append(abs(cur_peak))
                cur_peak = ctes[i]

        mean_abs = sum(abs(c) for c in ctes) / n
        mean_cte = sum(ctes) / n
        overshoot = (peaks[1] / peaks[0]
                     if len(peaks) >= 2 and peaks[0] > 0.01 else 0.0)

        driver_samples = []
        kp_targets = []
        kh_targets = []
        suggest_ratios = []

        for sample in self._history:
            driver_steer = sample["driver_steer"]
            if driver_steer is None or sample["mode"] not in ("MANUAL", "GUARDIAN"):
                continue

            cte_eff = self._cte_after_deadband(pid, sample["cte"])
            heading = sample["heading"]
            if (abs(driver_steer) < self.MIN_DRIVER_STEER or
                    (abs(cte_eff) < self.MIN_CTE_LEARN and
                     abs(heading) < self.MIN_HEADING_LEARN)):
                continue

            driver_samples.append(sample)
            sf = pid._speed_factor(sample["speed"])

            if abs(cte_eff) >= self.MIN_CTE_LEARN and abs(heading) <= 0.05:
                if driver_steer * cte_eff > 0.0:
                    target = abs(driver_steer) / max(abs(cte_eff) * sf, 1e-3)
                    if 0.5 * self.KP_RANGE[0] <= target <= 1.5 * self.KP_RANGE[1]:
                        kp_targets.append(target)

            if abs(heading) >= self.MIN_HEADING_LEARN and abs(cte_eff) <= 0.18:
                if driver_steer * heading > 0.0:
                    target = abs(driver_steer) / max(abs(heading), 1e-3)
                    if 0.5 * self.KH_RANGE[0] <= target <= 1.5 * self.KH_RANGE[1]:
                        kh_targets.append(target)

            pid_suggest = sample["pid_suggest"]
            if pid_suggest is not None and abs(pid_suggest) >= 0.04:
                if driver_steer * pid_suggest > 0.0:
                    suggest_ratios.append(
                        abs(driver_steer) / max(abs(pid_suggest), 1e-3))

        gains_txt = (f"Kp={pid.kp:.3f} Ki={pid.ki:.4f} "
                     f"Kd={pid.kd:.3f} Kh={pid.k_heading:.2f}")

        adjustments = []

        # 1. Identify the dominant stability symptom (one at most per window).
        if cross_hz > 1.2:
            symptom = "OSC"
        elif overshoot > 0.35:
            symptom = "OVR"
        elif mean_abs > 0.25 and cross_hz < 0.1:
            symptom = "DRIFT"
        elif mean_abs > 0.10 and 0.0 < cross_hz < 0.3:
            symptom = "SLOW"
        elif abs(mean_cte) > 0.15 and cross_hz < 0.05:
            symptom = "OFFSET"
        else:
            symptom = None

        # 2. Require the symptom to persist across SYMPTOM_HOLD windows before
        # we actually nudge gains. Without this the tuner keeps flipping
        # "drifting -> Kp up" on one window and "overshoot -> Kp down" on the
        # next, which is exactly the oscillation the user is seeing.
        if symptom and symptom == self._last_symptom:
            self._symptom_streak += 1
        else:
            self._last_symptom = symptom
            self._symptom_streak = 1 if symptom else 0

        acted_on_symptom = False
        if symptom and self._symptom_streak >= self.SYMPTOM_HOLD and buckets is not None:
            acted_on_symptom = True
            # All nudges now go to the SpeedBucket for the window's avg speed,
            # not to the base gains. This is the "respect my speed" property:
            # learning at highway speed doesn't touch city behaviour and vice
            # versa. OSC emphasizes Kd (damping) because reducing Kp alone
            # leaves the resonance intact.
            N = self.NUDGE
            if symptom == "OSC":
                buckets.nudge(avg_speed,
                              kp=(1.0 - N * 0.5),
                              kd=(1.0 + N * 1.5))   # damping is the real fix
                adjustments.append(
                    f"oscillating {cross_hz:.1f}Hz @ {avg_speed:.0f}m/s "
                    f"-> Kd up, Kp down")
            elif symptom == "OVR":
                buckets.nudge(avg_speed,
                              kp=(1.0 - N * 0.5),
                              kd=(1.0 + N))
                adjustments.append(
                    f"overshoot {overshoot:.2f} @ {avg_speed:.0f}m/s "
                    f"-> Kp down, Kd up")
            elif symptom == "DRIFT":
                buckets.nudge(avg_speed,
                              kp=(1.0 + N),
                              ki=(1.0 + N * 0.5))
                adjustments.append(
                    f"drifting {mean_abs:.2f}m @ {avg_speed:.0f}m/s "
                    f"-> Kp Ki up")
            elif symptom == "SLOW":
                buckets.nudge(avg_speed, kp=(1.0 + N * 0.5))
                adjustments.append(
                    f"slow settle @ {avg_speed:.0f}m/s -> Kp up")
            elif symptom == "OFFSET":
                buckets.nudge(avg_speed, ki=(1.0 + N))
                adjustments.append(
                    f"steady offset {mean_cte:+.2f}m @ {avg_speed:.0f}m/s "
                    f"-> Ki up")
            # Reset the streak so we re-observe the symptom after acting.
            self._symptom_streak = 0
            self._last_symptom = None

        # 3. Driver-learning only applies when the lane is already stable.
        # Letting it fire alongside stability heuristics is what caused Kp to
        # be pushed back up on the same window it was pushed down.
        if not acted_on_symptom and symptom is None:
            if len(kp_targets) >= 6:
                target_kp = self._clamp(float(np.median(kp_targets)), *self.KP_RANGE)
                new_kp = self._blend_towards(pid.kp, target_kp,
                                             self.HUMAN_BLEND, self.KP_RANGE)
                if self._changed(pid.kp, new_kp):
                    pid.kp = new_kp
                    adjustments.append(f"driver Kp->{pid.kp:.3f}")
            elif len(suggest_ratios) >= 8:
                ratio = float(np.clip(np.median(suggest_ratios), 0.85, 1.15))
                new_kp = self._clamp(pid.kp * (1.0 + (ratio - 1.0) * 0.2),
                                     *self.KP_RANGE)
                if self._changed(pid.kp, new_kp):
                    pid.kp = new_kp
                    adjustments.append(f"driver ratio {ratio:.2f} -> Kp {pid.kp:.3f}")

            if len(kh_targets) >= 6:
                target_kh = self._clamp(float(np.median(kh_targets)), *self.KH_RANGE)
                new_kh = self._blend_towards(pid.k_heading, target_kh,
                                             self.HUMAN_BLEND, self.KH_RANGE)
                if self._changed(pid.k_heading, new_kh):
                    pid.k_heading = new_kh
                    adjustments.append(f"driver Kh->{pid.k_heading:.2f}")

        # Stability-first commit logic (matches the reference project):
        #   - Any adjustment this window -> reset streak, stay in APPLY.
        #   - No adjustment AND no active symptom -> clean window, count towards
        #     commit. Works in AUTO, MANUAL, and GUARDIAN alike.
        #   - Active symptom that hasn't yet hit SYMPTOM_HOLD -> just observing,
        #     don't reset the streak so transient noise can't keep us from
        #     committing.
        if adjustments:
            self._clean_count = 0
            self._phase = "APPLY"
            self._last_detail = adjustments[0]
            self.last_status = (f"AUTOTUNE: {' | '.join(adjustments[:2])} | "
                                f"{gains_txt}")
            print(f"[AUTOTUNE] {self.last_status}")
            return

        if symptom is None:
            self._clean_count += 1
            if buckets is not None:
                buckets.mark_clean(avg_speed)
                buckets.save()       # persist the clean-window credit
            self._phase = "VERIFY"
            self._last_detail = (f"stable {self._clean_count}/{self.COMMIT_WINDOWS} "
                                  f"@ {avg_speed:.0f}m/s")
            self.last_status = (
                f"AUTOTUNE: stable {self._clean_count}/{self.COMMIT_WINDOWS} | "
                f"{gains_txt}")
            if self._clean_count >= self.COMMIT_WINDOWS:
                self._commit()
        else:
            self._phase = "WATCH"
            self._last_detail = f"watching {symptom.lower()}"
            self.last_status = (
                f"AUTOTUNE: watching {symptom.lower()} "
                f"{self._symptom_streak}/{self.SYMPTOM_HOLD} | {gains_txt}")

    def _commit(self):
        pid = self._pid
        print("\n[AUTOTUNE] DONE - gains converged:")
        print(f"  Kp={pid.kp:.4f}  Ki={pid.ki:.4f}  Kd={pid.kd:.4f}  Kh={pid.k_heading:.3f}")
        print("  Auto-applying and saving tuned gains.")
        self.last_status = (
            f"AUTOTUNE DONE  Kp={pid.kp:.3f} Ki={pid.ki:.4f} "
            f"Kd={pid.kd:.3f} Kh={pid.k_heading:.2f}")
        self._phase = "DONE"
        self._last_detail = "applied"
        self.is_tuning = False
        if self._callback:
            self._callback(pid.kp, pid.ki, pid.kd)

    def _manual_sample_count(self):
        count = 0
        for sample in self._history:
            driver_steer = sample["driver_steer"]
            if driver_steer is None or sample["mode"] not in ("MANUAL", "GUARDIAN"):
                continue
            cte_eff = self._cte_after_deadband(self._pid, sample["cte"])
            if (abs(driver_steer) >= self.MIN_DRIVER_STEER and
                    (abs(cte_eff) >= self.MIN_CTE_LEARN or
                     abs(sample["heading"]) >= self.MIN_HEADING_LEARN)):
                count += 1
        return count

    @staticmethod
    def _changed(old, new):
        return abs(new - old) >= max(0.003, abs(old) * 0.04)

    @staticmethod
    def _clamp(v, lo, hi):
        return max(min(v, hi), lo)

    @staticmethod
    def _blend_towards(current, target, alpha, limits):
        lo, hi = limits
        return PassiveTuner._clamp(current + alpha * (target - current), lo, hi)

    @staticmethod
    def _cte_after_deadband(pid, cte):
        if abs(cte) < pid.dead_band:
            return 0.0
        return math.copysign(abs(cte) - pid.dead_band, cte)


class ZieglerNicholsTuner:
    """
    Relay-feedback (Astrom-Hagglund) Ziegler-Nichols auto-tuner.

    While active, overrides PID.compute() output with a bang-bang relay:
        u = +RELAY_D   when CTE > +HYST
        u = -RELAY_D   when CTE < -HYST
        u = hold       inside the hysteresis band

    The closed-loop plant enters a sustained limit cycle whose amplitude a
    and period Tu identify the ultimate gain via the describing-function:
        Ku = 4 * RELAY_D / (pi * a)
    Classic Ziegler-Nichols PID rules then give:
        Kp = 0.6 * Ku
        Ti = Tu / 2    ->  Ki = Kp / Ti
        Td = Tu / 8    ->  Kd = Kp * Td

    Only engage in AUTO on a straight, flat stretch of road. The tuner aborts
    if |CTE| exceeds ABORT_CTE or TIMEOUT_SEC elapses without enough cycles.
    """

    RELAY_D     = 0.25     # relay amplitude (normalised steer)
    HYST        = 0.05     # metres of CTE hysteresis around zero
    MIN_SPEED   = 3.0      # m/s
    ABORT_CTE   = 2.0      # metres - abort if car gets this far off lane
    MIN_CYCLES  = 6        # full oscillation cycles to accept identification
    TIMEOUT_SEC = 45.0
    TRANSIENT_HALFCYCLES = 2   # discard first few half-cycles as transient

    KP_RANGE = (0.005, 0.60)
    KI_RANGE = (0.000, 0.050)
    KD_RANGE = (0.010, 1.200)

    def __init__(self):
        self.is_tuning    = False
        self._pid         = None
        self._callback    = None
        self._relay_sign  = +1
        self._t_start     = 0.0
        self._peaks       = []     # list of (t, peak_cte, sign_of_halfcycle)
        self._cur_peak_cte = 0.0
        self.last_status  = ""
        self._phase       = "IDLE"
        self._last_detail = ""

    def attach(self, pid):
        self._pid = pid

    def start(self, callback=None):
        if self._pid is None:
            return
        self.is_tuning     = True
        self._callback     = callback
        self._relay_sign   = +1
        self._t_start      = time.monotonic()
        self._peaks        = []
        self._cur_peak_cte = 0.0
        self._phase        = "RELAY"
        self._last_detail  = "forcing oscillation"
        self.last_status   = "ZN-TUNE: relay engaged"
        print("\n[ZN-AUTOTUNE] Relay-feedback tuning started.")
        print(f"  Relay amplitude d = {self.RELAY_D:.2f}, hysteresis = {self.HYST:.2f} m.")
        print(f"  Straight road, speed >= {self.MIN_SPEED:.0f} m/s.")
        print(f"  Needs {self.MIN_CYCLES} clean cycles; timeout {self.TIMEOUT_SEC:.0f}s.")
        print("  Press Z again to cancel.")

    def cancel(self):
        if self.is_tuning:
            print("[ZN-AUTOTUNE] Cancelled.")
        self.is_tuning   = False
        self._phase      = "IDLE"
        self.last_status = ""

    def hud_state(self):
        if not self.is_tuning or self._pid is None:
            return None
        pid    = self._pid
        cycles = len(self._peaks) // 2
        elapsed = time.monotonic() - self._t_start
        return {
            "active": True,
            "phase":  self._phase,
            "detail": self._last_detail,
            "status": self.last_status,
            "window_progress":  float(np.clip(elapsed / self.TIMEOUT_SEC, 0.0, 1.0)),
            "sample_count":     cycles,
            "sample_target":    self.MIN_CYCLES,
            "sample_progress":  float(np.clip(cycles / float(self.MIN_CYCLES), 0.0, 1.0)),
            "stable_count":     0,
            "stable_target":    1,
            "stable_progress":  0.0,
            "kp": pid.kp, "ki": pid.ki, "kd": pid.kd, "kh": pid.k_heading,
        }

    def compute_relay(self, cte_m, speed_ms):
        """
        Called by PID.compute() each frame while tuning. Returns the relay
        steering command that replaces normal PID output. Returns None when
        identification completes or the run aborts - PID should then fall
        through to its normal compute path.
        """
        now = time.monotonic()

        # ── Safety aborts ────────────────────────────────────────────────
        if abs(cte_m) > self.ABORT_CTE:
            print(f"[ZN-AUTOTUNE] ABORT: |CTE|={abs(cte_m):.2f}m > {self.ABORT_CTE:.1f}m")
            self.cancel()
            return None
        if (now - self._t_start) > self.TIMEOUT_SEC:
            print(f"[ZN-AUTOTUNE] TIMEOUT after {self.TIMEOUT_SEC:.0f}s - "
                  f"captured {len(self._peaks)//2} cycles. Aborting.")
            self.cancel()
            return None
        if speed_ms < self.MIN_SPEED:
            self._last_detail = f"speed {speed_ms:.1f} < {self.MIN_SPEED:.1f} m/s"
            self.last_status  = f"ZN-TUNE: {self._last_detail}"
            return 0.0   # hold steering at centre until car is moving

        # ── Relay with hysteresis ─────────────────────────────────────────
        # CTE sign convention (geometry.py): +cte => car LEFT of centre,
        # steer RIGHT (+) to correct. So u = sign(cte) * RELAY_D.
        if cte_m > self.HYST:
            new_sign = +1
        elif cte_m < -self.HYST:
            new_sign = -1
        else:
            new_sign = self._relay_sign

        # A relay flip closes a half-cycle. Record its peak.
        if new_sign != self._relay_sign:
            self._peaks.append((now, self._cur_peak_cte, self._relay_sign))
            self._cur_peak_cte = 0.0
            self._relay_sign   = new_sign

        # Track extremum inside the current half-cycle.
        if abs(cte_m) > abs(self._cur_peak_cte):
            self._cur_peak_cte = float(cte_m)

        cycles = len(self._peaks) // 2
        self._last_detail = f"cycle {cycles}/{self.MIN_CYCLES}"
        self.last_status  = f"ZN-TUNE: {self._last_detail}  relay={new_sign:+d}"

        # Enough cycles?  (2*MIN_CYCLES half-cycles, plus the transient we discard.)
        if len(self._peaks) >= 2 * self.MIN_CYCLES + self.TRANSIENT_HALFCYCLES:
            self._identify_and_commit()
            return None

        return new_sign * self.RELAY_D

    def _identify_and_commit(self):
        peaks = self._peaks[self.TRANSIENT_HALFCYCLES:]
        if len(peaks) < 4:
            print("[ZN-AUTOTUNE] Not enough clean peaks - aborting.")
            self.cancel()
            return

        amps = [abs(p[1]) for p in peaks]
        a    = float(np.mean(amps))

        # Period = time between successive same-sign half-cycle ends.
        times_pos = [p[0] for p in peaks if p[2] == +1]
        times_neg = [p[0] for p in peaks if p[2] == -1]
        periods = []
        for ts in (times_pos, times_neg):
            for i in range(1, len(ts)):
                periods.append(ts[i] - ts[i - 1])
        if not periods or a < 1e-4:
            print(f"[ZN-AUTOTUNE] Degenerate oscillation (a={a:.3f}, "
                  f"n_periods={len(periods)}) - aborting.")
            self.cancel()
            return

        Tu = float(np.median(periods))
        Ku = 4.0 * self.RELAY_D / (math.pi * a)

        # Classic Ziegler-Nichols PID rules
        Kp = 0.6 * Ku
        Ti = Tu / 2.0
        Td = Tu / 8.0
        Ki = Kp / max(Ti, 1e-3)
        Kd = Kp * Td

        Kp = float(np.clip(Kp, *self.KP_RANGE))
        Ki = float(np.clip(Ki, *self.KI_RANGE))
        Kd = float(np.clip(Kd, *self.KD_RANGE))

        pid = self._pid
        pid.kp = Kp
        pid.ki = Ki
        pid.kd = Kd

        print("\n[ZN-AUTOTUNE] IDENTIFIED:")
        print(f"  Ku = {Ku:.4f}   Tu = {Tu:.3f} s   amplitude = {a:.3f} m")
        print(f"  ZN classic PID:  Kp = {Kp:.4f}   Ki = {Ki:.4f}   Kd = {Kd:.4f}")

        self.last_status  = (f"ZN DONE  Ku={Ku:.2f} Tu={Tu:.2f}s  "
                             f"Kp={Kp:.3f} Ki={Ki:.4f} Kd={Kd:.3f}")
        self._phase       = "DONE"
        self._last_detail = "applied"
        self.is_tuning    = False
        if self._callback:
            self._callback(Kp, Ki, Kd)


class SignalFilter:
    """Light EMA filter for heading signal only.

    CTE is passed through unfiltered — filtering CTE introduces phase lag
    at zero-crossings that makes the controller steer the wrong way when
    the car crosses the lane centre.  The heading signal is anticipatory
    (look-ahead) so moderate filtering is safe and helps smooth the noisy
    polynomial derivative.
    """

    def __init__(self, alpha_heading=0.50):
        self.alpha_heading = alpha_heading
        self._heading = None

    def filter(self, cte_m, heading_rad):
        if self._heading is None:
            self._heading = heading_rad
        else:
            self._heading = (self.alpha_heading * heading_rad
                             + (1.0 - self.alpha_heading) * self._heading)
        return cte_m, self._heading

    def reset(self):
        self._heading = None


class StanleyController:
    """
    Stanley geometric steering controller.

    Uses arctan-saturated cross-track correction plus heading feed-forward.
    Sign convention matches this project: positive CTE = car LEFT of centre,
    positive output = steer RIGHT.
    """

    def __init__(self,
                 k_base=1.80,
                 h_base=1.10,
                 ki=0.012,
                 ks=0.3,
                 v_ref=10.0,
                 v_min=1.5,
                 cte_deadband=0.0,
                 max_steer=0.9,
                 max_rate=0.12,
                 heading_clip=0.5,
                 integral_cap=0.50):
        self.k_base = k_base
        self.h_base = h_base
        self.ki = ki
        self.ks = ks   # soft-deadening term (0.5m = highly sensitive at low speed)
        self.v_ref = v_ref
        self.v_min = v_min
        self.cte_deadband = cte_deadband
        self.max_steer = max_steer
        self.max_rate = max_rate
        self.heading_clip = heading_clip
        self.integral_cap = integral_cap

        self._prev_steer = 0.0
        self._integral_cte = 0.0
        self._prev_time = None

        self.last_cte_term = 0.0
        self.last_heading_term = 0.0
        self.last_integral = 0.0
        self.last_output = 0.0

    def _speed_factor(self, speed_ms):
        return float(np.clip(self.v_ref / max(speed_ms, self.v_min), 0.55, 1.0))

    def _dt(self, dt_override=None):
        if dt_override is not None:
            return max(float(dt_override), 1e-4)
        now = time.monotonic()
        dt = 0.033 if self._prev_time is None else min(now - self._prev_time, 0.15)
        self._prev_time = now
        return max(dt, 1e-4)

    def compute(self, cte_m, heading_error_rad, speed_mps, gain_mult=None,
                dt_override=None, observe_mode="AUTO"):
        """
        gain_mult: optional (m_kp, m_ki, m_kd) bucket multipliers from the
        SpeedBuckets learner. Applied on top of the base gains so the tuner
        can calm Stanley down per-speed-bucket without touching k_base itself.

        dt_override: if supplied, bypasses the wall-clock timer — used by the
        DualController substep loop that ticks the controller N times per
        camera frame with a predicted state.
        """
        speed_mps = max(speed_mps, 0.0)
        dt = self._dt(dt_override)

        mk, mi, _md = (1.0, 1.0, 1.0) if gain_mult is None else gain_mult

        # Danger-zone boost: ramp gains up as |CTE| grows.
        # Starts immediately from zero to provide continuous small corrections.
        # Boosts up to 1.5x at 0.8m, then additional boost for full lane jumps.
        danger = float(np.clip(abs(cte_m) / 0.80, 0.0, 1.0))
        # Add a secondary "wrong lane" boost
        lane_error = float(np.clip((abs(cte_m) - 1.0) / 2.5, 0.0, 1.0))
        boost  = (1.0 + 0.5 * danger) * (1.0 + 1.0 * lane_error)
        # Speed compensation: the atan(k·cte/(v+ks)) saturation in the CTE
        # term shrinks linearly with v, so without compensation the per-metre
        # correction at 30 m/s is one-third of what it is at 10 m/s. Multiply
        # k_eff by (1 + 0.04·v) so highway speeds keep meaningful centering
        # authority. Capped at 2.0× so it can't run away.
        speed_comp = float(np.clip(1.0 + 0.04 * speed_mps, 1.0, 2.0))
        k_eff = self.k_base * mk * boost * speed_comp
        # Same speed-boost on heading FF as the PID — small heading errors
        # become large lateral excursions at highway speed.
        h_speed = float(np.clip(1.0 + 0.025 * max(speed_mps - 10.0, 0.0), 1.0, 1.5))
        h_eff = self.h_base * h_speed * (1.0 + 0.3 * danger)

        h_clipped = float(np.clip(heading_error_rad,
                                  -self.heading_clip, self.heading_clip))
        heading_term = h_eff * h_clipped
        self.last_heading_term = heading_term

        # Continuous control in AUTO: disable deadband so the algo is always active.
        effective_db = self.cte_deadband if observe_mode != "AUTO" else 0.0
        if abs(cte_m) < effective_db:
            cte_eff = 0.0
        else:
            cte_eff = math.copysign(abs(cte_m) - effective_db, cte_m)
        cte_term = math.atan2(k_eff * cte_eff, speed_mps + self.ks)
        self.last_cte_term = cte_term

        if speed_mps > 0.5 and abs(self._prev_steer) < self.max_steer * 0.95:
            self._integral_cte += cte_eff * dt
        self._integral_cte = float(np.clip(self._integral_cte,
                                           -self.integral_cap, self.integral_cap))
        integral_term = (self.ki * mi) * self._integral_cte
        self.last_integral = integral_term

        raw = heading_term + cte_term + integral_term
        clamped = float(np.clip(raw, -self.max_steer, self.max_steer))

        max_change = max(self.max_rate * (dt / 0.033), 0.005)
        delta = float(np.clip(clamped - self._prev_steer, -max_change, max_change))
        final = self._prev_steer + delta
        self._prev_steer = final
        self.last_output = final
        return final

    def reset(self):
        self._prev_steer = 0.0
        self._integral_cte = 0.0
        self._prev_time = None

    def diagnostics(self):
        return (f"STANLEY  cte={self.last_cte_term:+.3f} "
                f"hdg={self.last_heading_term:+.3f} "
                f"I={self.last_integral:+.3f} out={self.last_output:+.3f}")


class PIDController:
    """
    Speed-scheduled PID with heading feed-forward and passive auto-tuning.

    Output is normalised steering in [-1, 1].
    Positive output means steer right to correct a left-of-centre drift.
    """

    def __init__(self,
                 kp=0.50,
                 ki=0.003,
                 kd=0.60,
                 k_heading=0.90,
                 v_ref=10.0,
                 v_min=1.5,
                 dead_band=0.0,
                 max_steer=0.9,
                 max_rate=0.12,
                 integral_cap=0.50,
                 buckets=None):
        self.buckets = buckets   # optional SpeedBuckets — attached by DualController
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.k_heading = k_heading

        self.v_ref = v_ref
        self.v_min = v_min

        self.dead_band = dead_band
        self.max_steer = max_steer
        self.max_rate = max_rate
        self.integral_cap = integral_cap

        self._integral = 0.0
        self._prev_cte = 0.0
        self._prev_steer = 0.0
        self._prev_time = None
        self._d_filtered = 0.0
        self._d_alpha = 0.35      # faster D-term response for crisp small corrections

        self.tuner = PassiveTuner()
        self.tuner.attach(self)

        self.zn_tuner = ZieglerNicholsTuner()
        self.zn_tuner.attach(self)

        self.last_p = 0.0
        self.last_i = 0.0
        self.last_d = 0.0
        self.last_ff = 0.0
        self.last_output = 0.0
        self.last_kp_eff = kp
        self.last_ki_eff = ki
        self.last_kd_eff = kd

    @property
    def is_tuning(self):
        return self.tuner.is_tuning or self.zn_tuner.is_tuning

    def start_autotune(self, callback=None):
        if self.zn_tuner.is_tuning:
            self.zn_tuner.cancel()
        self.tuner.start(callback=callback)

    def cancel_autotune(self):
        self.tuner.cancel()

    def start_zn_autotune(self, callback=None):
        if self.tuner.is_tuning:
            self.tuner.cancel()
        self.zn_tuner.start(callback=callback)

    def cancel_zn_autotune(self):
        self.zn_tuner.cancel()

    def autotune_status(self):
        if self.zn_tuner.is_tuning:
            return self.zn_tuner.last_status
        return self.tuner.last_status

    def autotune_hud_state(self):
        if self.zn_tuner.is_tuning:
            return self.zn_tuner.hud_state()
        return self.tuner.hud_state()

    def _dt(self, dt_override=None):
        if dt_override is not None:
            return max(float(dt_override), 1e-4)
        now = time.monotonic()
        dt = 0.033 if self._prev_time is None else min(now - self._prev_time, 0.15)
        self._prev_time = now
        return max(dt, 1e-4)

    def _speed_factor(self, speed_ms):
        # Floor at 0.55 so highway speed (30 m/s) keeps ~half of the base P
        # gain instead of collapsing to a third — without this the controller
        # has no authority to centre the car at speed.
        return float(np.clip(self.v_ref / max(speed_ms, self.v_min), 0.55, 1.0))

    def _cte_after_deadband(self, cte_m):
        if abs(cte_m) < self.dead_band:
            return 0.0
        return math.copysign(abs(cte_m) - self.dead_band, cte_m)

    def compute(self, cte_m, heading_error_rad, speed_mps,
                feed_tuner=True, driver_steer=None, observe_mode="AUTO",
                dt_override=None):
        """
        Compute PID steering command.

        `driver_steer` and `observe_mode` are optional tuner inputs. They do
        not affect the returned steering command.

        `dt_override` lets the DualController substep loop tick the PID at a
        sub-frame cadence (e.g. 4× per camera frame) with a state propagated
        by a kinematic bicycle model, which gives a higher effective control
        rate than the detector's native 30 Hz.
        """
        speed_mps = max(speed_mps, 0.0)
        dt = self._dt(dt_override)

        # Ziegler-Nichols relay tuner overrides the normal PID output while
        # active. On completion / abort it returns None and we fall through
        # to the regular controller with the newly-written gains.
        if self.zn_tuner.is_tuning:
            relay_out = self.zn_tuner.compute_relay(cte_m, speed_mps)
            if relay_out is not None:
                clamped = float(np.clip(relay_out, -self.max_steer, self.max_steer))
                self._integral   = 0.0
                self._prev_cte   = 0.0
                self._prev_steer = clamped
                self.last_output = clamped
                self.last_p = self.last_i = self.last_d = self.last_ff = 0.0
                return clamped

        if feed_tuner:
            suggest = self.suggest_steering(cte_m, heading_error_rad, speed_mps)
            self.tuner.feed(
                cte_m,
                speed_mps,
                heading_error_rad=heading_error_rad,
                driver_steer=driver_steer,
                pid_suggest=suggest,
                mode=observe_mode,
            )

        sf = self._speed_factor(speed_mps)

        # Bucket multipliers from the SpeedBuckets learner (identity until it
        # has learned anything). Keeps the tuner's per-speed learning isolated
        # from the base gains the user sets in live_tuner.
        mk, mi, md = (1.0, 1.0, 1.0)
        if self.buckets is not None:
            mk, mi, md = self.buckets.multipliers(speed_mps)

        # Damping should grow with speed, not shrink. Old code used `kd*sf`
        # which halved Kd at highway speed — the exact regime where oscillation
        # needs damping. Replace with a bounded inverse-sf boost. Capped at
        # 1.4 (was 2.5) — beyond that the D-term dominated the P/I terms at
        # high speed and either rang or got chopped by the rate limiter.
        kd_boost = float(np.clip(1.0 / max(sf, 1e-3), 1.0, 1.4))

        # Danger-zone boost: ramp Kp/Kd up as |CTE| grows.
        # Starts immediately from zero to provide continuous small corrections.
        # Boosts up to 1.5x at 0.8m, then additional boost for full lane jumps.
        danger = float(np.clip(abs(cte_m) / 0.80, 0.0, 1.0))
        # Add a secondary "wrong lane" boost
        lane_error = float(np.clip((abs(cte_m) - 1.0) / 2.5, 0.0, 1.0))
        boost  = (1.0 + 0.5 * danger) * (1.0 + 1.0 * lane_error)

        kp_eff = self.kp * sf       * mk * boost
        # Was ki * sf² — that crushed the integral at speed (sf²=0.30 at 30 m/s)
        # so steady offsets never got removed. Use sf so the integral keeps
        # working at highway speed; integral_cap and the prev_steer rail-check
        # already prevent windup.
        ki_eff = self.ki * sf       * mi
        kd_eff = self.kd * kd_boost * md * boost
        self.last_kp_eff = kp_eff
        self.last_ki_eff = ki_eff
        self.last_kd_eff = kd_eff

        # Continuous control in AUTO: disable deadband so the algo is always active.
        effective_db = self.dead_band if observe_mode != "AUTO" else 0.0
        if abs(cte_m) < effective_db:
            cte_eff = 0.0
        else:
            cte_eff = math.copysign(abs(cte_m) - effective_db, cte_m)
        p = kp_eff * cte_eff

        if abs(self._prev_steer) < self.max_steer * 0.95 and speed_mps > 0.5:
            self._integral += cte_eff * dt
        self._integral = float(np.clip(self._integral, -self.integral_cap, self.integral_cap))
        i = ki_eff * self._integral

        d_raw = kd_eff * (cte_eff - self._prev_cte) / dt
        self._prev_cte = cte_eff
        self._d_filtered = (self._d_alpha * d_raw
                            + (1.0 - self._d_alpha) * self._d_filtered)
        d = self._d_filtered

        # Heading feed-forward gets a speed boost: at 30 m/s a small heading
        # error translates into much faster lateral excursion than at 10 m/s,
        # so the same kh is too soft on the highway. Scale up to ~1.4x at the
        # high end so the controller pre-acts on emerging drift.
        kh_speed = float(np.clip(1.0 + 0.025 * max(speed_mps - 10.0, 0.0), 1.0, 1.5))
        ff = self.k_heading * kh_speed * (1.0 + 0.3 * danger) * heading_error_rad

        self.last_p = p
        self.last_i = i
        self.last_d = d
        self.last_ff = ff

        raw = p + i + d + ff
        clamped = float(np.clip(raw, -self.max_steer, self.max_steer))

        max_change = max(self.max_rate * (dt / 0.033), 0.005)
        delta = float(np.clip(clamped - self._prev_steer, -max_change, max_change))
        final = self._prev_steer + delta
        self._prev_steer = final
        self.last_output = final
        return final

    def suggest_steering(self, cte_m, heading_error_rad, speed_mps):
        """Stateless P plus heading feed-forward hint."""
        speed_mps = max(speed_mps, 0.0)
        sf = self._speed_factor(speed_mps)
        cte_eff = self._cte_after_deadband(cte_m)
        p = self.kp * sf * cte_eff
        ff = self.k_heading * heading_error_rad
        return float(np.clip(p + ff, -self.max_steer, self.max_steer))

    def reset(self, reset_tuner=True):
        self._integral = 0.0
        self._prev_cte = 0.0
        self._prev_steer = 0.0
        self._prev_time = None
        self._d_filtered = 0.0
        if reset_tuner and self.tuner.is_tuning:
            self.tuner.cancel()

    def tune(self, kp=None, ki=None, kd=None, k_heading=None,
             max_steer=None, max_rate=None, dead_band=None):
        """Manual gain adjustment hook."""
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        if k_heading is not None:
            self.k_heading = k_heading
        if max_steer is not None:
            self.max_steer = max_steer
        if max_rate is not None:
            self.max_rate = max_rate
        if dead_band is not None:
            self.dead_band = dead_band

    def diagnostics(self):
        tag = " [AUTOTUNING]" if self.is_tuning else ""
        return (f"Kp={self.last_kp_eff:.3f} Ki={self.last_ki_eff:.4f} "
                f"Kd={self.last_kd_eff:.3f} Kh={self.k_heading:.2f}{tag} | "
                f"P={self.last_p:+.3f} I={self.last_i:+.3f} "
                f"D={self.last_d:+.3f} FF={self.last_ff:+.3f} | "
                f"out={self.last_output:+.3f}")


class LongitudinalController:
    """Speed governor that keeps the car within a regime the lateral
    controller can actually handle.

    Rationale
    ---------
    Lateral CTE blows up faster than linearly with speed: at 30 m/s a 0.1 rad
    heading error sweeps 3 m laterally per second; at 10 m/s only 1 m. Add
    camera latency and the lateral controller simply runs out of authority.
    The fix is to bound speed by the lateral situation:

        v_curve = sqrt(a_lat_max / max(|kappa|, eps))
        v_cte   = v_set * (1 - alpha_cte * |cte|)
        v_hdg   = v_set * (1 - alpha_hdg * |heading_err|)
        v_target = clip(min(v_set, v_curve, v_cte, v_hdg), V_MIN, v_set)

    A simple PI on (v_target - v) drives throttle/brake. Brake is engaged
    when the speed error becomes meaningfully negative or when v exceeds
    v_target by a brake threshold; otherwise we coast (throttle = brake = 0).
    """

    # ── Tunables ────────────────────────────────────────────────────────────
    V_SET_DEFAULT     = 16.0   # m/s ≈ 58 km/h — comfortable highway cruise
    V_MIN             = 4.0    # m/s — never command below walking pace
    A_LAT_MAX         = 2.0    # m/s² — comfortable lateral accel target
    ALPHA_CTE         = 0.50   # 1m of CTE shaves ~50% off v_set
    ALPHA_HDG         = 1.20   # 0.1 rad heading shaves ~12% off v_set

    # PI gains on speed (m/s error -> normalised throttle/brake [0,1])
    KP_SPEED          = 0.35
    KI_SPEED          = 0.05
    INTEGRAL_CAP      = 1.5

    # Brake band: only press brake when v exceeds v_target by this much (m/s).
    BRAKE_THRESHOLD   = 0.6
    KP_BRAKE          = 0.40   # error past brake threshold -> brake [0,1]
    BRAKE_MAX         = 0.55   # never command full slam-stop in lane keep

    # Throttle limits
    THROTTLE_MAX      = 0.65   # cap so AUTO never floors it

    def __init__(self, v_set=None):
        self.v_set = float(v_set) if v_set is not None else self.V_SET_DEFAULT
        self._integral = 0.0
        self._prev_time = None
        # Diagnostics
        self.last_v_target = 0.0
        self.last_throttle = 0.0
        self.last_brake    = 0.0
        self.last_v_err    = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_time = None
        self.last_v_target = 0.0
        self.last_throttle = 0.0
        self.last_brake    = 0.0
        self.last_v_err    = 0.0

    def set_v_set(self, v):
        self.v_set = max(self.V_MIN, float(v))

    def _dt(self):
        now = time.monotonic()
        dt = 0.033 if self._prev_time is None else min(now - self._prev_time, 0.20)
        self._prev_time = now
        return max(dt, 1e-4)

    def compute(self, speed_mps, cte_m, heading_err_rad, curvature_1pm):
        """Returns (throttle, brake) in [0,1]. Pure function of inputs and PI state."""
        dt = self._dt()
        v = max(0.0, float(speed_mps))

        # ---- Curve-aware speed limit -----------------------------------------
        kappa = abs(float(curvature_1pm))
        if kappa > 1e-4:
            v_curve = math.sqrt(self.A_LAT_MAX / kappa)
        else:
            v_curve = self.v_set

        # ---- Drift-aware speed reductions ------------------------------------
        cte_pen = max(0.0, 1.0 - self.ALPHA_CTE * abs(float(cte_m)))
        hdg_pen = max(0.0, 1.0 - self.ALPHA_HDG * abs(float(heading_err_rad)))
        v_cte = self.v_set * cte_pen
        v_hdg = self.v_set * hdg_pen

        v_target = min(self.v_set, v_curve, v_cte, v_hdg)
        v_target = float(np.clip(v_target, self.V_MIN, self.v_set))
        self.last_v_target = v_target

        # ---- PI on speed -----------------------------------------------------
        err = v_target - v        # +ve => need throttle, -ve => need brake/coast
        self.last_v_err = err

        # Anti-windup: only integrate when not braking and not throttle-saturated.
        if abs(err) < 5.0 and self.last_throttle < self.THROTTLE_MAX * 0.98 \
                and self.last_brake <= 1e-3:
            self._integral += err * dt
        self._integral = float(np.clip(self._integral,
                                       -self.INTEGRAL_CAP, self.INTEGRAL_CAP))

        u = self.KP_SPEED * err + self.KI_SPEED * self._integral

        if err < -self.BRAKE_THRESHOLD:
            # Going too fast — brake proportionally past the dead band.
            brake = float(np.clip(self.KP_BRAKE * (-err - self.BRAKE_THRESHOLD),
                                  0.0, self.BRAKE_MAX))
            throttle = 0.0
            # Bleed integral so it doesn't fight the brake when we recover.
            self._integral *= 0.85
        elif err < 0.0:
            # Mild overshoot — coast (engine drag handles it).
            throttle = 0.0
            brake = 0.0
        else:
            throttle = float(np.clip(u, 0.0, self.THROTTLE_MAX))
            brake = 0.0

        self.last_throttle = throttle
        self.last_brake    = brake
        return throttle, brake

    def diagnostics(self):
        return (f"LON v*={self.last_v_target:4.1f} err={self.last_v_err:+4.1f} "
                f"thr={self.last_throttle:.2f} brk={self.last_brake:.2f}")


class DualController:
    """Three-tier facade used by carla_main.py: MANUAL / GUARDIAN / AUTO.

    Supports three control algorithms toggled at runtime via toggle_algo:
      - "PID"     : speed-scheduled PID with heading feed-forward
      - "STANLEY" : geometric Stanley controller with arctan CTE saturation
      - "NMPC"    : linearised receding-horizon QP (modules/nmpc_controller)

    All three receive EMA-filtered, lane-jump-bridged CTE and heading.

    Substepping
    -----------
    Each call to compute() ticks the active algorithm N_SUBSTEPS times. The
    first substep uses the measured state; subsequent substeps propagate the
    state under a small-angle kinematic bicycle model driven by the
    controller's own commanded steer. Effective control rate = camera rate ×
    N_SUBSTEPS (default 30 × 4 = 120 Hz) — high enough that the PID
    derivative and the NMPC re-plan can absorb the camera's latency and
    aliasing without actually running the detector faster.

    Real-vehicle parameters used in the substep predictor (CARLA Tesla):
        WHEELBASE     = 2.875 m
        DELTA_MAX     = 0.35 rad   (effective front-tyre angle at |u|=1)

    Sign convention (matches geometry.py and PID):
        +CTE   = car is LEFT of lane centre
        +u     = steer RIGHT (corrects +CTE)
        +e_ψ   = heading error such that +u shrinks it
    Bicycle predictor (small-angle, forward Euler):
        ė_y   =  v · sin(e_ψ)
        ė_ψ   = −(v · δ_max / L) · u   −   v · κ_path     # κ_path optional
    Negative steer→heading coupling is the CARLA-right-is-positive sign flip.
    """

    # 0.70 m: guardian engages before the 0.8 m hard deviation limit so the
    # PID/Stanley/NMPC has margin to recover without crossing it.
    GUARDIAN_CTE = 0.70
    TAKEOVER_SECS = 5.0
    BLEND_FRAMES = 30

    # Substep predictor constants (kinematic bicycle).
    WHEELBASE   = 2.875    # m  — Tesla Model 3 (CARLA default)
    DELTA_MAX   = 0.35     # rad — effective front-tyre angle at |u|=1
    N_SUBSTEPS  = 4        # inner ticks per compute() call
    SUBSTEP_DT_FALLBACK = 0.033  # seconds — used on the first frame

    ALGOS = ("PID", "STANLEY", "NMPC")

    def __init__(self,
                 kp=0.50,
                 ki=0.003,
                 kd=0.60,
                 k_heading=0.90,
                 max_steer=0.9,
                 max_rate=0.12,
                 buckets_path=DEFAULT_BUCKETS_PATH):
        # Shared SpeedBuckets — one instance feeds both PID and Stanley so a
        # lesson learned in one algorithm transfers to the other at the same
        # speed (the dynamics they're correcting for are identical).
        self.buckets = SpeedBuckets(path=buckets_path)

        self.pid = PIDController(
            kp=kp,
            ki=ki,
            kd=kd,
            k_heading=k_heading,
            max_steer=max_steer,
            max_rate=max_rate,
            buckets=self.buckets,
        )
        self.stanley = StanleyController()
        self.nmpc    = NMPCController()
        self.signal_filter = SignalFilter()
        # Longitudinal governor — keeps speed inside the regime the lateral
        # controller can actually track. carla_main.py calls
        # compute_longitudinal() in GUARDIAN/AUTO and uses driver throttle
        # in MANUAL.
        self.longitudinal = LongitudinalController()

        # Lane lock: held while in GUARDIAN / AUTO so the car always returns
        # to the lane that was active when those modes were engaged.
        # The detector is frozen externally (carla_main calls freeze_ego) so
        # lane re-latching is suppressed; we just track the timeout here.
        self.lane_lock         = LaneLock()
        self._prev_drive_mode  = 0
        self.lane_lost_event   = False   # one-shot latch read by carla_main

        # Continuous reference centreline — smooths lane-identity jumps with
        # a cubic Hermite bridge before anything reaches the controllers.
        self.reference = ReferencePath()

        self._algo = "PID"

        self._state = "NORMAL"
        self._takeover_end = 0.0
        self._blend_step = 0

        self.active_mode = "MANUAL"
        self.guardian_countdown = 0.0
        self.guardian_alert_msg = ""

        self._last_pid = 0.0
        self._last_output = 0.0

        # Wall-clock tracking for substep dt.
        self._last_frame_time = None

        # HUD-readable last-bridge-state.
        self._bridging = False
        self._last_kappa = 0.0

    @property
    def algo(self):
        return self._algo

    @property
    def bridging(self):
        return self._bridging

    def toggle_algo(self):
        """Cycle PID → STANLEY → NMPC → PID. Resets the newly-selected algo."""
        old = self._algo
        idx = self.ALGOS.index(self._algo)
        self._algo = self.ALGOS[(idx + 1) % len(self.ALGOS)]
        if   self._algo == "PID":     self.pid.reset(reset_tuner=False)
        elif self._algo == "STANLEY": self.stanley.reset()
        elif self._algo == "NMPC":    self.nmpc.reset()
        self.signal_filter.reset()
        print(f"[DualCtrl] Algorithm switched: {old} -> {self._algo}")
        return self._algo

    def notify_lane_change(self):
        """Forward an external lane-identity signal into the reference bridge."""
        self.reference.notify_jump()

    def notify_lines_lost(self):
        """
        Called by the main loop when the detector returns no fits at all (even
        the stale-hold path failed). Immediately releases the lock and raises
        the one-shot alert flag. Returns True if a lock was active.
        """
        if self.lane_lock.locked:
            print("[LaneLock] ALL LINES LOST — releasing lock, handing to driver")
            self.lane_lock.release()
            self.lane_lost_event = True
            return True
        return False

    def check_stale_timeout(self, stale_secs):
        """
        Called each frame. Returns True (one-shot) if the detector has held
        stale fits beyond STALE_HANDOVER_SECS, indicating the driver should
        take over. Releases the lock on the triggering call.
        """
        if self.lane_lock.locked and self.lane_lock.check_stale_timeout(stale_secs):
            self.lane_lost_event = True
            return True
        return False

    def consume_lane_lost_event(self):
        """One-shot read: returns True once after a lines-lost event, then False."""
        ev = self.lane_lost_event
        self.lane_lost_event = False
        return ev

    def lane_lock_status(self, stale_secs=0.0):
        """HUD-readable short status string."""
        if not self.lane_lock.locked:
            return ""
        n = self.lane_lock.lanes_offset
        if stale_secs > 0.5:
            return f"LANE LOCK HOLDING {stale_secs:.1f}s"
        if n == 0:
            return "LANE LOCK"
        side = "L" if n > 0 else "R"
        return f"LANE LOCK  PULLING {abs(n)}{side}"

    # ---- Substep helpers -----------------------------------------------------

    def _frame_dt(self):
        """Wall-clock elapsed since the previous compute() call, capped."""
        now = time.monotonic()
        if self._last_frame_time is None:
            dt = self.SUBSTEP_DT_FALLBACK
        else:
            dt = min(max(now - self._last_frame_time, 1e-3), 0.15)
        self._last_frame_time = now
        return dt

    def _propagate_state(self, e_y, e_psi, u, v, kappa, dt):
        """
        Forward-Euler step of the small-angle kinematic bicycle in path frame.
        See class docstring for the sign convention. κ defaults to 0 unless
        the caller supplies a *signed* path curvature.
        """
        delta_rad = float(np.clip(u, -1.0, 1.0)) * self.DELTA_MAX
        e_y_new   = e_y   + dt * v * math.sin(e_psi)
        # Minus sign on the steering term: in our convention +u steers right,
        # which drives the heading error e_ψ *towards zero* when e_ψ > 0.
        e_psi_new = e_psi + dt * (-(v / self.WHEELBASE) * math.tan(delta_rad)
                                  - v * kappa)
        return e_y_new, e_psi_new

    def _feed_tuner(self, cte, heading, speed, driver_steer, observe_mode):
        """Shared tuner-feed for STANLEY/NMPC branches (PID feeds itself)."""
        suggest = self.pid.suggest_steering(cte, heading, speed)
        self.pid.tuner.feed(
            cte, speed,
            heading_error_rad=heading,
            driver_steer=driver_steer,
            pid_suggest=suggest,
            mode=observe_mode,
        )

    def _active_ctrl_compute(self, cte_raw, heading_raw, speed_mps,
                             curvature=0.0,
                             feed_tuner=True, driver_steer=None,
                             observe_mode="AUTO"):
        # ── Step 1: bridge lane-identity jumps. Controllers see a continuous
        # reference, never a metre-scale step when the detector re-latches.
        cte_b, heading_b, kappa, bridging = self.reference.update(
            cte_raw, heading_raw, curvature, speed_mps)
        self._bridging   = bridging
        self._last_kappa = kappa

        # ── Step 2: EMA-smooth heading (CTE passes through unfiltered — filtering
        # CTE adds phase lag exactly where we cross zero and the controller is
        # most sensitive to sign flips).
        cte_f, heading_f = self.signal_filter.filter(cte_b, heading_b)

        # ── Step 3: speed-scheduled authority. Tighter at highway speed, but
        # not so tight that the controller can't actually move the wheel.
        # Old curve (0.90→0.75 / 0.08→0.06) starved the high-speed regime of
        # both authority and slew rate at the same time gains were collapsing.
        speed_factor = float(np.clip((speed_mps - 5.0) / 35.0, 0.0, 1.0))
        max_steer = 0.92 - 0.07 * speed_factor    # 0.92 → 0.85 over 5–40 m/s
        max_rate  = 0.10 - 0.02 * speed_factor    # 0.10 → 0.08

        bucket_mult = None
        if self.pid.buckets is not None:
            bucket_mult = self.pid.buckets.multipliers(speed_mps)

        # ── Step 4: substep loop. The controller ticks N times inside one
        # camera frame; between ticks the state is propagated by the bicycle
        # predictor so PID D-term and NMPC re-planning see a fresher error
        # than the raw camera rate would allow.
        n_sub = max(1, int(self.N_SUBSTEPS))
        dt_frame = self._frame_dt()
        dt_sub   = dt_frame / n_sub

        # Per-substep authority rails. PID/Stanley already scale max_rate by
        # (dt/0.033) inside their compute(), so we just hand them the per-
        # frame value. NMPC has no internal dt scaling, so we divide by
        # n_sub here — without this the high call rate would let the wheel
        # rip through the full ±max_steer in a single frame.
        if self._algo == "STANLEY":
            self.stanley.max_steer = max_steer
            self.stanley.max_rate  = max_rate
        elif self._algo == "NMPC":
            self.nmpc.u_max  = max_steer
            self.nmpc.du_max = max_rate / float(n_sub)
        else:
            self.pid.max_steer = max_steer
            self.pid.max_rate  = max_rate

        e_y, e_psi = cte_f, heading_f
        out = self._last_output

        for step in range(n_sub):
            is_last = (step == n_sub - 1)

            if self._algo == "STANLEY":
                out = self.stanley.compute(
                    e_y, e_psi, speed_mps,
                    gain_mult=bucket_mult,
                    dt_override=dt_sub,
                    observe_mode=observe_mode,
                )
                if is_last and feed_tuner:
                    self._feed_tuner(e_y, e_psi, speed_mps,
                                     driver_steer, observe_mode)

            elif self._algo == "NMPC":
                # NMPC assumes positive u (steer right) decreases e_psi.
                # geometry.py returns positive e_psi (heading error) when pointed left.
                # NMPC needs e_psi defined as positive when pointed right. 
                # So we invert e_psi.
                out = self.nmpc.compute(
                    e_y, -e_psi, speed_mps,
                    kappa_ref=kappa,
                    u_max=max_steer, du_max=max_rate,
                )
                if is_last and feed_tuner:
                    self._feed_tuner(e_y, e_psi, speed_mps,
                                     driver_steer, observe_mode)

            else:  # PID
                out = self.pid.compute(
                    e_y, e_psi, speed_mps,
                    feed_tuner=(feed_tuner and is_last),
                    driver_steer=driver_steer if is_last else None,
                    observe_mode=observe_mode,
                    dt_override=dt_sub,
                )

            # Propagate for the next substep (skip after the last).
            if not is_last:
                e_y, e_psi = self._propagate_state(
                    e_y, e_psi, out, speed_mps, kappa, dt_sub)

        return out

    def compute(self, cte_m, heading_error_rad, speed_mps, driver_steer, drive_mode,
                curvature=0.0):
        """
        Parameters
        ----------
        cte_m, heading_error_rad : raw (unfiltered, unbridged) from geometry.py
        speed_mps : longitudinal speed
        driver_steer : raw wheel input [-1, 1]
        drive_mode : 0 MANUAL / 1 GUARDIAN / 2 AUTO
        curvature : optional signed path curvature (1/m). If left at 0, the
                    NMPC runs without curvature feed-forward (reactive only).
        """
        now = time.monotonic()

        # ── Lane-lock state machine ──────────────────────────────────────────
        # Engage on any MANUAL→G/A transition; re-snap on every such edge so
        # each fresh engagement locks the lane the car is currently in.
        # Release on return to MANUAL.
        if drive_mode in (1, 2) and self._prev_drive_mode == 0:
            self.lane_lock.engage(cte_m)
        elif drive_mode == 0 and self._prev_drive_mode != 0:
            if self.lane_lock.locked:
                print("[LaneLock] Released — MANUAL mode")
            self.lane_lock.release()
        self._prev_drive_mode = drive_mode

        # Layer 2: CTE offset correction. Even when the detector is frozen
        # (Layer 1), a jump can slip through. apply() keeps the locked CTE
        # continuous and always pointing back to the engaged lane.
        # In MANUAL mode cte_m passes straight through (apply() is a no-op).
        cte_for_ctrl = self.lane_lock.apply(cte_m) if drive_mode in (1, 2) else cte_m

        if drive_mode == 0:
            self._state = "NORMAL"
            self.active_mode = "MANUAL"
            self.guardian_countdown = 0.0
            self.guardian_alert_msg = ""
            self._active_ctrl_compute(
                cte_m, heading_error_rad, speed_mps,
                curvature=curvature,
                feed_tuner=True, driver_steer=driver_steer,
                observe_mode="MANUAL",
            )
            output = driver_steer

        elif drive_mode == 1:
            output = self._guardian_compute(
                cte_for_ctrl, heading_error_rad, speed_mps, driver_steer, now,
                curvature=curvature)

        elif drive_mode == 2:
            self._state = "NORMAL"
            self.guardian_countdown = 0.0
            self.guardian_alert_msg = ""
            ctrl_out = self._active_ctrl_compute(
                cte_for_ctrl, heading_error_rad, speed_mps,
                curvature=curvature,
                feed_tuner=True, driver_steer=None,
                observe_mode="AUTO",
            )
            self._last_pid = ctrl_out
            self.active_mode = self._algo
            output = ctrl_out

        else:
            output = driver_steer

        self._last_output = float(np.clip(output, -1.0, 1.0))
        return self._last_output

    def _guardian_compute(self, cte_m, heading_error_rad, speed_mps,
                          driver_steer, now, curvature=0.0):
        if self._state == "NORMAL" and abs(cte_m) > self.GUARDIAN_CTE:
            self.pid.reset(reset_tuner=False)
            self.stanley.reset()
            self.nmpc.reset()
            self.signal_filter.reset()
            self._state = "TAKEOVER"
            self._takeover_end = now + self.TAKEOVER_SECS
            print(f"[Guardian] TAKEOVER - CTE={abs(cte_m):.2f}m  "
                  f"(threshold {self.GUARDIAN_CTE:.1f}m), "
                  f"holding {self.TAKEOVER_SECS:.0f}s")

        if self._state == "TAKEOVER":
            remaining = self._takeover_end - now
            if remaining <= 0.0:
                self._state = "BLEND_OUT"
                self._blend_step = 0
                print("[Guardian] Timer expired - handing back to driver.")
            else:
                self.guardian_countdown = remaining
                self.guardian_alert_msg = (
                    f"GUARDIAN ACTIVE  -  returning control in {remaining:.1f}s")
            self.active_mode = "GRD-ACTIVE"
            ctrl_out = self._active_ctrl_compute(
                cte_m, heading_error_rad, speed_mps,
                curvature=curvature,
                feed_tuner=False,
            )
            self._last_pid = ctrl_out
            return ctrl_out

        if self._state == "BLEND_OUT":
            ctrl_out = self._active_ctrl_compute(
                cte_m, heading_error_rad, speed_mps,
                curvature=curvature,
                feed_tuner=False,
            )
            self._last_pid = ctrl_out

            t = self._blend_step / max(self.BLEND_FRAMES, 1)
            output = (1.0 - t) * ctrl_out + t * driver_steer
            self._blend_step += 1
            self.active_mode = "GRD-BLEND"
            self.guardian_countdown = 0.0
            secs_left = (self.BLEND_FRAMES - self._blend_step) / 30.0
            self.guardian_alert_msg = (
                f"RETURNING CONTROL IN {max(secs_left, 0.0):.1f}s  - TAKE THE WHEEL")
            if self._blend_step >= self.BLEND_FRAMES:
                self._state = "NORMAL"
                self.guardian_alert_msg = ""
                print("[Guardian] Control returned to driver.")
            return output

        self.active_mode = "MANUAL"
        self.guardian_countdown = 0.0
        self.guardian_alert_msg = ""
        self._active_ctrl_compute(
            cte_m, heading_error_rad, speed_mps,
            curvature=curvature,
            feed_tuner=True, driver_steer=driver_steer,
            observe_mode="GUARDIAN",
        )
        return driver_steer

    def suggest_steering(self, cte_m, speed_mps, heading_error_rad=0.0):
        return self.pid.suggest_steering(cte_m, heading_error_rad, speed_mps)

    def compute_longitudinal(self, speed_mps, cte_m, heading_err_rad,
                              curvature_1pm=0.0):
        """Returns (throttle, brake) for AUTO/GUARDIAN. Pass current measured
        CTE (post-lock-offset is fine; magnitude is what matters) and the
        signed lane curvature from geometry.compute_signed_curvature."""
        return self.longitudinal.compute(
            speed_mps, cte_m, heading_err_rad, curvature_1pm)

    def set_cruise_speed(self, v_mps):
        """Adjust the AUTO/GUARDIAN cruise target (m/s)."""
        self.longitudinal.set_v_set(v_mps)

    def reset(self):
        self.pid.reset()
        self.stanley.reset()
        self.nmpc.reset()
        self.signal_filter.reset()
        self.reference.reset()
        self.lane_lock.release()
        self.longitudinal.reset()
        self._prev_drive_mode = 0
        self.lane_lost_event = False
        self._state = "NORMAL"
        self._blend_step = 0
        self.guardian_countdown = 0.0
        self.guardian_alert_msg = ""
        self._last_frame_time = None
        print("[DualCtrl] Reset.")

    def diagnostics(self):
        if   self._algo == "STANLEY": ctrl_diag = self.stanley.diagnostics()
        elif self._algo == "NMPC":    ctrl_diag = self.nmpc.diagnostics()
        else:                          ctrl_diag = self.pid.diagnostics()
        ref_diag = self.reference.diagnostics()
        return (f"[{self.active_mode}]  "
                f"{self._algo}:{self._last_pid:+.3f}  "
                f"out:{self._last_output:+.3f}  | "
                f"{ctrl_diag}  | {ref_diag}")

    def autotune_status(self):
        return self.pid.autotune_status()

    def autotune_hud_state(self):
        return self.pid.autotune_hud_state()

    @property
    def is_tuning(self):
        return self.pid.is_tuning

    def start_autotune(self, callback=None):
        self.pid.start_autotune(callback=callback)

    def cancel_autotune(self):
        self.pid.cancel_autotune()

    def start_zn_autotune(self, callback=None):
        self.pid.start_zn_autotune(callback=callback)

    def cancel_zn_autotune(self):
        self.pid.cancel_zn_autotune()
