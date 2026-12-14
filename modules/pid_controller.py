"""
pid_controller.py
==================
Speed-scheduled PID steering controller with a passive background auto-tuner.

AUTO-TUNER: PASSIVE GRADIENT DESCENT
Every WINDOW_SEC seconds (default 3s) the tuner analyses the CTE history
collected during normal driving and measures three symptoms:

  OSCILLATING  -- too many zero crossings per second  -> reduce Kp, Ki
  OVERSHOOT    -- second CTE peak > 35% of first peak -> reduce Kp, increase Kd
  DRIFTING     -- large mean |CTE|, barely crossing   -> increase Kp, Ki
  SLOW SETTLE  -- CTE decreasing but slowly           -> nudge Kp up
  OFFSET       -- steady-state bias                   -> nudge Ki up

Each symptom applies an 8% nudge in the right direction.
After 4 consecutive clean windows the tuner commits and stops.
The car never oscillates deliberately -- it just watches normal driving.
"""

import math
import time
import collections


class PassiveTuner:
    WINDOW_SEC     = 3.0
    NUDGE          = 0.08
    COMMIT_WINDOWS = 4
    KP_RANGE = (0.005, 0.60)
    KI_RANGE = (0.000, 0.050)
    KD_RANGE = (0.010, 2.000)

    def __init__(self):
        self.is_tuning    = False
        self._callback    = None
        self._history     = collections.deque()
        self._window_start= 0.0
        self._clean_count = 0
        self.last_status  = ""
        self._pid         = None

    def attach(self, pid):
        self._pid = pid

    def start(self, callback=None):
        self.is_tuning     = True
        self._callback     = callback
        self._history.clear()
        self._window_start = time.monotonic()
        self._clean_count  = 0
        self.last_status   = "AUTOTUNE: watching..."
        print("\n[AUTOTUNE] Passive tuner started. Just drive normally.")
        print("  Analyses CTE every 3s and nudges gains automatically.")
        print("  Press C to cancel.")

    def cancel(self):
        self.is_tuning   = False
        self.last_status = ""
        print("[AUTOTUNE] Cancelled.")

    def feed(self, cte, speed_ms):
        if not self.is_tuning or speed_ms < 1.0:
            return
        now = time.monotonic()
        self._history.append((now, cte))
        cutoff = now - self.WINDOW_SEC
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
        if (now - self._window_start) >= self.WINDOW_SEC:
            self._window_start = now
            self._analyse()

    def _analyse(self):
        if len(self._history) < 10:
            self.last_status = "AUTOTUNE: need more data, keep driving..."
            return

        ctes = [c for _, c in self._history]
        n    = len(ctes)
        pid  = self._pid

        # Zero crossings per second
        crossings = sum(1 for i in range(1, n) if ctes[i-1] * ctes[i] < 0)
        cross_hz  = crossings / self.WINDOW_SEC

        # Peaks between crossings
        peaks = []
        cur_peak = ctes[0]
        for i in range(1, n):
            if abs(ctes[i]) > abs(cur_peak):
                cur_peak = ctes[i]
            if ctes[i-1] * ctes[i] < 0:
                peaks.append(abs(cur_peak))
                cur_peak = ctes[i]

        mean_abs = sum(abs(c) for c in ctes) / n
        mean_cte = sum(ctes) / n
        overshoot = (peaks[1] / peaks[0]) if len(peaks) >= 2 and peaks[0] > 0.01 else 0.0

        symptoms = []

        if cross_hz > 1.2:
            pid.kp = self._clamp(pid.kp * (1 - self.NUDGE),       *self.KP_RANGE)
            pid.ki = self._clamp(pid.ki * (1 - self.NUDGE),       *self.KI_RANGE)
            symptoms.append(f"oscillating {cross_hz:.1f}Hz -> Kp Ki down")

        elif overshoot > 0.35:
            pid.kp = self._clamp(pid.kp * (1 - self.NUDGE * 0.5), *self.KP_RANGE)
            pid.kd = self._clamp(pid.kd * (1 + self.NUDGE),       *self.KD_RANGE)
            symptoms.append(f"overshoot {overshoot:.2f} -> Kp down Kd up")

        elif mean_abs > 0.25 and cross_hz < 0.1:
            pid.kp = self._clamp(pid.kp * (1 + self.NUDGE),       *self.KP_RANGE)
            pid.ki = self._clamp(pid.ki * (1 + self.NUDGE * 0.5), *self.KI_RANGE)
            symptoms.append(f"drifting {mean_abs:.2f}m -> Kp Ki up")

        elif mean_abs > 0.10 and 0.0 < cross_hz < 0.3:
            pid.kp = self._clamp(pid.kp * (1 + self.NUDGE * 0.5), *self.KP_RANGE)
            symptoms.append(f"slow settle -> Kp up")

        elif abs(mean_cte) > 0.15 and cross_hz < 0.05:
            pid.ki = self._clamp(pid.ki * (1 + self.NUDGE),       *self.KI_RANGE)
            symptoms.append(f"steady offset {mean_cte:+.2f}m -> Ki up")

        if symptoms:
            self._clean_count = 0
            self.last_status  = (f"AUTOTUNE: {' | '.join(symptoms)} | "
                                 f"Kp={pid.kp:.3f} Ki={pid.ki:.4f} Kd={pid.kd:.3f}")
            print(f"[AUTOTUNE] {self.last_status}")
        else:
            self._clean_count += 1
            self.last_status   = (f"AUTOTUNE: stable {self._clean_count}/{self.COMMIT_WINDOWS} | "
                                  f"Kp={pid.kp:.3f} Ki={pid.ki:.4f} Kd={pid.kd:.3f}")
            if self._clean_count >= self.COMMIT_WINDOWS:
                self._commit()

    def _commit(self):
        pid = self._pid
        print(f"\n[AUTOTUNE] DONE -- gains converged:")
        print(f"  Kp={pid.kp:.4f}  Ki={pid.ki:.4f}  Kd={pid.kd:.4f}")
        print("  Press S in the main window to save.")
        self.last_status = (f"AUTOTUNE DONE  Kp={pid.kp:.3f} Ki={pid.ki:.4f} "
                            f"Kd={pid.kd:.3f}  -- press S to save")
        self.is_tuning = False
        if self._callback:
            self._callback(pid.kp, pid.ki, pid.kd)

    @staticmethod
    def _clamp(v, lo, hi):
        return max(min(v, hi), lo)


class PIDController:
    """
    Speed-scheduled PID with passive background auto-tuner.
    compute(cte, speed_ms) -- call every frame.
    """

    def __init__(self,
                 kp           = 0.12,
                 ki           = 0.0015,
                 kd           = 0.38,
                 v_ref        = 10.0,
                 v_min        = 3.0,
                 dead_band    = 0.02,
                 max_steer    = 0.9,
                 max_rate     = 0.08,
                 integral_cap = 0.4):

        self.kp           = kp
        self.ki           = ki
        self.kd           = kd
        self.v_ref        = v_ref
        self.v_min        = v_min
        self.dead_band    = dead_band
        self.max_steer    = max_steer
        self.max_rate     = max_rate
        self.integral_cap = integral_cap

        self._integral    = 0.0
        self._prev_cte    = 0.0
        self._prev_steer  = 0.0
        self._prev_time   = None

        self.tuner        = PassiveTuner()
        self.tuner.attach(self)

        self.last_p       = 0.0
        self.last_i       = 0.0
        self.last_d       = 0.0
        self.last_output  = 0.0
        self.last_kp_eff  = kp
        self.last_ki_eff  = ki
        self.last_kd_eff  = kd

    @property
    def is_tuning(self):
        return self.tuner.is_tuning

    def start_autotune(self, callback=None):
        self.tuner.start(callback=callback)

    def cancel_autotune(self):
        self.tuner.cancel()

    def _dt(self):
        now = time.monotonic()
        dt  = 0.033 if self._prev_time is None else min(now - self._prev_time, 0.15)
        self._prev_time = now
        return max(dt, 1e-4)

    def _sf(self, speed_ms):
        return max(min(self.v_ref / max(speed_ms, self.v_min), 1.0), 0.25)

    def compute(self, cte, speed_ms):
        speed_ms = max(speed_ms, 0.0)
        dt       = self._dt()

        # Passive tuner observes -- never changes what we return
        self.tuner.feed(cte, speed_ms)

        sf = self._sf(speed_ms)
        # Danger-zone boost: ramp gains up to 2.2x as |CTE| grows from 0.3 m
        # to 0.8 m. Keeps tracking inside the ±0.5 m band; oscillation ok.
        danger = max(0.0, min(1.0, (abs(cte) - 0.30) / 0.50))
        boost  = 1.0 + 0.5 * danger
        kp_eff = self.kp * sf * boost
        ki_eff = self.ki * sf * sf
        kd_eff = self.kd * sf * boost
        self.last_kp_eff = kp_eff
        self.last_ki_eff = ki_eff
        self.last_kd_eff = kd_eff

        # Dead-band
        cte_eff = (math.copysign(abs(cte) - self.dead_band, cte)
                   if abs(cte) >= self.dead_band else 0.0)

        # P
        p = kp_eff * cte_eff

        # I with anti-windup
        if abs(self._prev_steer) < self.max_steer * 0.95 and speed_ms > 0.5:
            self._integral += cte_eff * dt
        self._integral = max(min(self._integral, self.integral_cap), -self.integral_cap)
        i = ki_eff * self._integral

        # D on measurement (no derivative kick)
        d = kd_eff * (cte_eff - self._prev_cte) / dt
        self._prev_cte = cte_eff

        self.last_p = p
        self.last_i = i
        self.last_d = d

        clamped = max(min(p + i + d, self.max_steer), -self.max_steer)

        max_change = max(self.max_rate * (dt / 0.033), 0.005)
        final = self._prev_steer + max(min(clamped - self._prev_steer,
                                           max_change), -max_change)
        self._prev_steer = final
        self.last_output = final
        return final

    def suggest_steering(self, cte, speed_ms):
        """Stateless recommendation for the HUD ghost needle."""
        speed_ms = max(speed_ms, 0.0)
        sf = self._sf(speed_ms)
        cte_eff = (math.copysign(abs(cte) - self.dead_band, cte) 
                   if abs(cte) >= self.dead_band else 0.0)
        
        # Calculate just the Proportional term for a quick stateless suggestion
        p_term = self.kp * sf * cte_eff
        return float(max(min(p_term, self.max_steer), -self.max_steer))
    
    def reset(self):
        self._integral   = 0.0
        self._prev_cte   = 0.0
        self._prev_steer = 0.0
        self._prev_time  = None
        if self.tuner.is_tuning:
            self.tuner.cancel()

    def tune(self, kp=None, ki=None, kd=None, max_steer=None,
             max_rate=None, dead_band=None):
        if kp        is not None: self.kp        = kp
        if ki        is not None: self.ki        = ki
        if kd        is not None: self.kd        = kd
        if max_steer is not None: self.max_steer = max_steer
        if max_rate  is not None: self.max_rate  = max_rate
        if dead_band is not None: self.dead_band = dead_band

    def diagnostics(self):
        tag = " [AUTOTUNING]" if self.is_tuning else ""
        return (f"Kp={self.last_kp_eff:.3f} Ki={self.last_ki_eff:.4f} "
                f"Kd={self.last_kd_eff:.3f}{tag} | "
                f"P={self.last_p:+.3f} I={self.last_i:+.3f} "
                f"D={self.last_d:+.3f} | out={self.last_output:+.3f}")

    def autotune_status(self):
        return self.tuner.last_status
