"""
nmpc_controller.py  —  Linearised Receding-Horizon MPC for Lane Keeping
========================================================================

A third lane controller sitting alongside the existing PID and Stanley
implementations in `adaptive_controller.py`. Pure numpy; no CasADi / cvxpy /
acados dependencies.

Model
-----
Kinematic bicycle in the path (Frenet-like) frame, small-angle linearised:

    ė_y   =  v · sin(e_ψ)           ≈  v · e_ψ
    ė_ψ   =  (v / L) · tan(δ)       ≈  (v / L) · (δ_max · u)   −  v · κ_ref

    State  x   =  [ e_y , e_ψ ]           — cross-track, heading error
    Input  u   ∈  [−1, +1]                 — normalised steering command
    Output κ_ref                           — lane tangent curvature (from geometry)

Physical constants (Tesla Model 3 in CARLA, tuned like a real car):

    L        = 2.875 m    wheelbase
    δ_max    = 0.35 rad   effective front-tyre angle at full steer command
                          (CARLA gears normalised [-1,1] down to roughly this
                          range — empirically verified by logging {u → yaw-rate}.
                          A real Model 3 has ±0.70 rad front-wheel authority
                          but the linearised bicycle only tracks the portion
                          the controller actually commands in lane keeping.)

Discretisation (explicit Euler, sample time dt = 0.05 s → 20 Hz plan rate):

    A(v) = ⎡ 1   v·dt ⎤     B(v) = ⎡       0         ⎤     d(v, κ) = ⎡     0        ⎤
           ⎣ 0    1   ⎦            ⎣ v·dt·(δ_max/L)  ⎦              ⎣ −v·dt·κ_ref  ⎦

Horizon N = 20 steps → 1 s look-ahead. On a highway at 25 m/s that covers
25 m, slightly beyond the detector's reliable polynomial extrapolation
distance. Longer horizons buy nothing on lane keeping and start amplifying
model error.

Cost
----

    J  =  Σ_{k=1}^{N}  x_kᵀ Q x_k   +   Σ_{k=0}^{N-1} [ r_u · u_k² + r_du · (u_k − u_{k-1})² ]
          + x_Nᵀ Q_N x_N

Defaults (tuned to real-car feel, see comments below):

    Q    = diag( 8.0 , 3.0 )   — weight CTE ~3× heading, matching driver priority
    Q_N  = 4 · Q               — mild terminal weight keeps trajectories settled
    r_u  = 0.80                — penalise absolute steer (discourages wandering)
    r_du = 2.00                — penalise rate (keeps the wheel civilised)

Solve
-----
Condensed QP form: substitute x_k = Φ_k x_0 + Σ_{i<k} Ψ_{k,i}(B u_i + d_i).
Cost in u becomes  H u + fᵀ u + const   with symmetric PD Hessian H. The
unconstrained minimiser is

    u* = −H⁻¹ f        (one np.linalg.solve, ~ 20 µs for N = 20).

Hard bounds (|u_k| ≤ u_max, |u_k − u_{k-1}| ≤ Δu_max) are enforced post-hoc
by clamping the first control step — the conservative "clamped LQR" pattern
used in production lateral controllers (Apollo, Autoware classical). Because
r_du is meaningful in the cost, the unconstrained optimum rarely violates
the rate bound anyway; the clamp is a safety rail, not the primary shaper.

Why not a full QP solver?
-------------------------
Lane keeping is well-behaved: the plant is nearly linear over the operating
envelope, the state is only 2-dimensional, and the active constraint is
almost always the steering-rate limit which clamping handles exactly. A
constrained QP would buy us ≤ 1–2 cm of CTE at the cost of a build-time
dependency on a native solver. The condensed LQR is the right engineering
trade-off for a project that runs on Windows and wants zero-install.
"""

from __future__ import annotations

import math
import time

import numpy as np


class NMPCController:
    # ---- Tunables (real-car flavoured) --------------------------------------

    N        = 20          # horizon steps
    DT       = 0.05        # planner sample time (s)  →  1 s look-ahead
    L        = 2.875       # wheelbase (m) — Tesla Model 3 / CARLA default
    DELTA_MAX = 0.35       # effective front-tyre rad at u = ±1

    # Cost weights, tuned to real-car feel
    # ------------------------------------
    # An unconstrained LQR optimum that swings the wheel faster than the
    # rate clamp will pass causes ringing — the clamp introduces phase lag
    # the planner doesn't account for. So we keep r_du heavy enough that
    # the *plan itself* is rate-civilised, not just the post-clip first
    # step. Production lateral controllers (Apollo, Autoware) sit in the
    # same neighbourhood: q_y ≈ 3–6, r_du ≈ 5–10.
    # Balanced for tight tracking (|CTE| ≤ 0.5 m) with damped oscillation.
    Q_Y      = 14.0        # CTE weight — strong but not dominant
    Q_PSI    = 2.5         # heading weight
    QN_MULT  = 6.0         # terminal multiplier
    R_U      = 0.50        # absolute-steer cost
    R_DU     = 3.50        # steering-rate cost — damps oscillation

    U_MAX_DEFAULT    = 0.90   # clipped at compute time per DualController auth
    DU_MAX_DEFAULT   = 0.07   # normalised per-call rate. Caller is expected
                              # to scale this down when ticking faster than
                              # 30 Hz (DualController does this for substeps).

    # Speed floor for the linearisation. Below this the bicycle model is
    # degenerate (B row vanishes → infinite sensitivity) so we clamp v up.
    V_MIN_LINEARISE = 2.0

    def __init__(self,
                 q_y=None, q_psi=None, qn_mult=None,
                 r_u=None, r_du=None,
                 u_max=None, du_max=None):
        self.q_y     = self.Q_Y     if q_y     is None else float(q_y)
        self.q_psi   = self.Q_PSI   if q_psi   is None else float(q_psi)
        self.qn_mult = self.QN_MULT if qn_mult is None else float(qn_mult)
        self.r_u     = self.R_U     if r_u     is None else float(r_u)
        self.r_du    = self.R_DU    if r_du    is None else float(r_du)
        self.u_max   = self.U_MAX_DEFAULT  if u_max  is None else float(u_max)
        self.du_max  = self.DU_MAX_DEFAULT if du_max is None else float(du_max)

        # Controller state
        self._prev_u = 0.0
        self._prev_time = None

        # Diagnostics (read by DualController.diagnostics())
        self.last_u_plan    = np.zeros(self.N)
        self.last_e_y_plan  = np.zeros(self.N + 1)
        self.last_output    = 0.0
        self.last_solve_ms  = 0.0
        self.last_kappa_ref = 0.0
        self.last_v_used    = 0.0

    # ---- State housekeeping --------------------------------------------------

    def reset(self):
        self._prev_u = 0.0
        self._prev_time = None
        self.last_u_plan   = np.zeros(self.N)
        self.last_e_y_plan = np.zeros(self.N + 1)
        self.last_output   = 0.0

    # ---- Internal builders ---------------------------------------------------

    def _dynamics(self, v):
        """
        Discrete linearised bicycle matrices at speed v.

        Sign of the input coupling: this project follows CARLA's convention
        where +u steers the front wheels to the RIGHT, which in the standard
        automotive frame (ψ counter-clockwise positive) is a *negative* yaw
        rate. With e_ψ := ψ_vehicle − ψ_path, ė_ψ = ψ̇_v − v·κ_p, and
        ψ̇_v = (v/L)·tan(δ) where δ = −u·δ_max, so:

            ė_ψ = −(v · δ_max / L) · u − v · κ_p

        Hence b_psi enters B with a NEGATIVE sign. Getting this wrong yields
        a controller that confidently steers the wrong way.
        """
        dt = self.DT
        A = np.array([[1.0, v * dt],
                      [0.0, 1.0   ]])
        b_psi = -v * dt * (self.DELTA_MAX / self.L)   # see docstring above
        B = np.array([[0.0], [b_psi]])
        return A, B

    def _condense(self, A, B, d_vec):
        """
        Build the condensed matrices such that
            X = Φ · x0  +  Ψ · u  +  Δ
        with X = [x_1; x_2; ...; x_N] ∈ R^{2N}.
        """
        N = self.N
        # Powers of A up to A^N (cached here, N=20 so cheap).
        A_pow = [np.eye(2)]
        for _ in range(N):
            A_pow.append(A @ A_pow[-1])

        Phi = np.zeros((2 * N, 2))
        Psi = np.zeros((2 * N, N))
        Del = np.zeros((2 * N,))

        for k in range(N):
            Phi[2 * k:2 * k + 2, :] = A_pow[k + 1]
            for i in range(k + 1):
                Psi[2 * k:2 * k + 2, i:i + 1] = A_pow[k - i] @ B

        # Disturbance accumulates the same way as B·u=const since d is constant
        # over the horizon under the assumption κ_ref doesn't change much over
        # 1 s — reasonable for lane curvature at highway speeds.
        acc = np.zeros(2)
        for k in range(N):
            acc = A @ acc + d_vec
            Del[2 * k:2 * k + 2] = acc

        return Phi, Psi, Del

    def _cost(self, q_y_override=None, q_psi_override=None):
        """Stage + terminal Q̄ and R̄ and rate operator D_rate."""
        N = self.N
        q_y   = self.q_y   if q_y_override   is None else float(q_y_override)
        q_psi = self.q_psi if q_psi_override is None else float(q_psi_override)
        Q_stage = np.diag([q_y, q_psi])
        Qbar = np.kron(np.eye(N), Q_stage)
        Qbar[-2:, -2:] = self.qn_mult * Q_stage        # terminal boost

        R_u = self.r_u * np.eye(N)

        # Rate operator: (D_rate u)_i = u_i − u_{i-1}, u_{-1} = _prev_u
        D_rate = np.eye(N) - np.eye(N, k=-1)
        return Qbar, R_u, D_rate

    # ---- Public compute ------------------------------------------------------

    def compute(self, e_y, e_psi, v, kappa_ref=0.0,
                u_max=None, du_max=None):
        """
        Run one NMPC optimisation. Returns u0 ∈ [−u_max, +u_max].

        Parameters
        ----------
        e_y : float      cross-track error (m)  — sign convention: + = left
        e_psi : float    heading error (rad)   — lane tangent minus vehicle
        v : float        speed (m/s)
        kappa_ref : float  lane curvature (1/m, signed). +ve bends away from
                           the image right-hand side (matches geometry.py).
        """
        t0 = time.perf_counter()

        v_eff = max(float(v), self.V_MIN_LINEARISE)
        u_cap = self.u_max  if u_max  is None else float(u_max)
        du_cap = self.du_max if du_max is None else float(du_max)

        A, B = self._dynamics(v_eff)
        # Disturbance injects the lane's own yaw-rate demand: a corner with
        # curvature κ_ref at speed v needs yaw-rate v·κ_ref just to stay on
        # the path. Expressed as an offset in the e_ψ equation.
        d_vec = np.array([0.0, -v_eff * self.DT * float(kappa_ref)])

        Phi, Psi, Del = self._condense(A, B, d_vec)

        # Danger-zone boost: as |e_y| approaches the 0.8 m hard deviation
        # limit, scale the CTE weight up (up to 3x) so the plan trades any
        # amount of steering effort for staying inside the band.
        danger = float(np.clip((abs(float(e_y)) - 0.30) / 0.50, 0.0, 1.0))
        # Speed boost: at higher speed a given CTE is more dangerous (smaller
        # time-to-departure), so weight it more heavily even before the
        # danger-zone kicks in. Up to 1.5x at 30 m/s.
        speed_w = float(np.clip(1.0 + 0.025 * max(v_eff - 10.0, 0.0), 1.0, 1.5))
        q_y_eff   = self.q_y   * speed_w * (1.0 + 1.0 * danger)   # up to ~3x worst case
        q_psi_eff = self.q_psi * speed_w * (1.0 + 0.5 * danger)
        Qbar, R_u, D_rate = self._cost(q_y_override=q_y_eff,
                                       q_psi_override=q_psi_eff)

        x0 = np.array([float(e_y), float(e_psi)])
        X_const = Phi @ x0 + Del                      # (2N,)

        # rate_offset[0] = _prev_u so first rate error is (u_0 − u_prev).
        rate_offset = np.zeros(self.N)
        rate_offset[0] = self._prev_u

        H = Psi.T @ Qbar @ Psi + R_u + self.r_du * (D_rate.T @ D_rate)
        f = Psi.T @ Qbar @ X_const - self.r_du * (D_rate.T @ rate_offset)

        # Symmetrise H against FP drift before solve.
        H = 0.5 * (H + H.T)

        try:
            u_plan = -np.linalg.solve(H, f)
        except np.linalg.LinAlgError:
            # Extremely rare — only if the plant went singular. Fall back to
            # a rate-limited hold so the car doesn't jolt.
            u_plan = np.full(self.N, self._prev_u)

        u0 = float(u_plan[0])
        # Hard constraints on the command we actually emit.
        u0 = max(self._prev_u - du_cap, min(self._prev_u + du_cap, u0))
        u0 = max(-u_cap, min(u_cap, u0))

        self._prev_u = u0
        self.last_u_plan    = u_plan
        # Reconstruct predicted state trajectory for HUD / debug.
        X_full = X_const + Psi @ u_plan
        e_y_plan = [x0[0]] + X_full[0::2].tolist()
        self.last_e_y_plan  = np.asarray(e_y_plan)
        self.last_output    = u0
        self.last_solve_ms  = (time.perf_counter() - t0) * 1e3
        self.last_kappa_ref = float(kappa_ref)
        self.last_v_used    = v_eff
        return u0

    # ---- HUD / diagnostics ---------------------------------------------------

    def diagnostics(self):
        return (f"NMPC  u0={self.last_output:+.3f}  "
                f"|e_y_plan|max={np.max(np.abs(self.last_e_y_plan)):.2f}m  "
                f"κ_ref={self.last_kappa_ref:+.4f}  "
                f"solve={self.last_solve_ms:4.1f}ms")
