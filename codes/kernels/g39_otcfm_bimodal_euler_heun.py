"""G39 (Ch35): 1D bimodal +8/-8 OT-CFM analytic velocity, Euler vs Heun ODE, Sway Sampling & Dual-CFG.

Pure-NumPy standalone teaching kernel demonstrating:
1. Exact closed-form OT-CFM marginal velocity field ``u_tau(x)`` transporting
   ``N(0, sigma0^2)`` to a symmetric bimodal target ``0.5 * N(+mu, sigma1^2) + 0.5 * N(-mu, sigma1^2)``
   with ``mu = 8.0`` (at ``tau = 0, x = 0``, exact ``u_0(0) = 0.0``).
2. Explicit Euler (1 NFE/step) vs 2nd-order Heun (2 NFE/step) ODE solvers:
   - Analytic check ``x'(tau) = 2*tau`` on ``[0, 1]``: 1-step Euler error ``1.0`` vs Heun ``0.0``.
   - Equal-NFE benchmark (``NFE in {4, 8, 16}``) on bimodal OT-CFM: Heun strictly beats Euler.
3. Sway Sampling time warping ``f(u; s) = u + s * (cos(pi/2 * u) - 1 + u)`` monotonicity
   boundary ``s in [-1, 2/(pi - 2) ~= 1.751938]``.
4. Dual-CFG velocity combination ``v_dual = v_uncond + w_a*(v_a - v_uncond) + w_b*(v_ab - v_a)``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

SWAY_S_MIN = -1.0
SWAY_S_MAX = float(2.0 / (np.pi - 2.0))  # ~= 1.7519383938841085


def otcfm_bimodal_velocity(
    x: np.ndarray | float,
    tau: float,
    mu: float = 8.0,
    sigma0: float = 1.0,
    sigma1: float = 0.0,
) -> np.ndarray:
    """Exact analytic OT-CFM marginal velocity ``u_tau(x)`` for symmetric bimodal ``+mu/-mu``.

    Source: ``x_0 ~ N(0, sigma0^2)``.
    Target: ``x_1 ~ 0.5 * N(+mu, sigma1^2) + 0.5 * N(-mu, sigma1^2)`` (Dirac peaks when ``sigma1=0``).
    Linear OT path: ``x_tau = (1 - tau) * x_0 + tau * x_1``, with marginal component variance
    ``sigma_tau^2 = (1 - tau)^2 * sigma0^2 + tau^2 * sigma1^2``.

    Closed form:
        ``m_post = mu * tanh((tau * mu * x) / sigma_tau^2)``
        ``u_tau(x) = m_post + ((tau * sigma1^2 - (1 - tau) * sigma0^2) / sigma_tau^2) * (x - tau * m_post)``
    When ``sigma1 == 0``, this simplifies identically to:
        ``u_tau(x) = (mu * tanh(tau * mu * x / ((1 - tau)^2 * sigma0^2)) - x) / (1 - tau)``.
    At ``tau = 0, x = 0``, ``u_0(0) == 0.0`` exactly.
    """
    t = float(tau)
    if not (0.0 <= t <= 1.0):
        raise ValueError(f"tau must lie in [0, 1], got {t}.")
    x_arr = np.asarray(x, dtype=np.float64)
    s0_sq = float(sigma0) ** 2
    s1_sq = float(sigma1) ** 2
    var_t = ((1.0 - t) ** 2) * s0_sq + (t**2) * s1_sq

    if var_t <= 1e-18:
        # Degenerate limit at tau = 1 when sigma1 == 0: particles sit at +/-mu with zero velocity.
        m_post = float(mu) * np.sign(x_arr)
        return np.zeros_like(x_arr, dtype=np.float64) + 0.0 * m_post

    logit = np.clip((t * float(mu) * x_arr) / var_t, -50.0, 50.0)
    m_post = float(mu) * np.tanh(logit)
    coeff = (t * s1_sq - (1.0 - t) * s0_sq) / var_t
    return m_post + coeff * (x_arr - t * m_post)


def ode_integrate_euler(
    velocity_fn: Callable[[np.ndarray, float], np.ndarray],
    x0: np.ndarray | float,
    t_grid: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Integrate ``dx/dtau = velocity_fn(x, tau)`` with explicit Euler (1 NFE/step)."""
    t_arr = np.asarray(t_grid, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("t_grid must be a 1-D array with at least 2 time points.")
    x = np.array(x0, dtype=np.float64, copy=True)
    nfe = 0
    for i in range(t_arr.size - 1):
        dt = float(t_arr[i + 1] - t_arr[i])
        v = np.asarray(velocity_fn(x, float(t_arr[i])), dtype=np.float64)
        nfe += 1
        x = x + dt * v
    return x, nfe


def ode_integrate_heun(
    velocity_fn: Callable[[np.ndarray, float], np.ndarray],
    x0: np.ndarray | float,
    t_grid: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Integrate ``dx/dtau = velocity_fn(x, tau)`` with 2nd-order Heun (2 NFE/step)."""
    t_arr = np.asarray(t_grid, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("t_grid must be a 1-D array with at least 2 time points.")
    x = np.array(x0, dtype=np.float64, copy=True)
    nfe = 0
    for i in range(t_arr.size - 1):
        t0 = float(t_arr[i])
        t1 = float(t_arr[i + 1])
        dt = t1 - t0
        k1 = np.asarray(velocity_fn(x, t0), dtype=np.float64)
        x_pred = x + dt * k1
        k2 = np.asarray(velocity_fn(x_pred, t1), dtype=np.float64)
        nfe += 2
        x = x + 0.5 * dt * (k1 + k2)
    return x, nfe


def ode_integrate_rk4(
    velocity_fn: Callable[[np.ndarray, float], np.ndarray],
    x0: np.ndarray | float,
    t_grid: np.ndarray,
) -> np.ndarray:
    """High-accuracy 4th-order Runge-Kutta reference integrator."""
    t_arr = np.asarray(t_grid, dtype=np.float64)
    x = np.array(x0, dtype=np.float64, copy=True)
    for i in range(t_arr.size - 1):
        t0 = float(t_arr[i])
        dt = float(t_arr[i + 1] - t0)
        k1 = np.asarray(velocity_fn(x, t0), dtype=np.float64)
        k2 = np.asarray(velocity_fn(x + 0.5 * dt * k1, t0 + 0.5 * dt), dtype=np.float64)
        k3 = np.asarray(velocity_fn(x + 0.5 * dt * k2, t0 + 0.5 * dt), dtype=np.float64)
        k4 = np.asarray(velocity_fn(x + dt * k3, t0 + dt), dtype=np.float64)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


def sway_sampling_schedule(
    num_steps: int,
    s: float = -0.5,
    t_end: float = 1.0,
) -> dict[str, object]:
    """Compute F5-TTS Sway Sampling time schedule and analytical monotonicity diagnostics.

    Formula on ``u in [0, 1]``:
        ``f(u; s) = u + s * (cos(pi/2 * u) - 1 + u)``
        ``f'(u; s) = 1 + s * (1 - (pi/2) * sin(pi/2 * u))``
    Monotonically non-decreasing on ``[0, 1]`` iff ``-1 <= s <= 2/(pi - 2) ~= 1.751938``.
    """
    n = int(num_steps)
    if n < 1:
        raise ValueError("num_steps must be >= 1.")
    u = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)
    f_u = u + float(s) * (np.cos(0.5 * np.pi * u) - 1.0 + u)
    # f'(u; s) = 1 + s*(1 - (pi/2)*sin(pi/2*u)) is monotone in u on [0, 1],
    # so its exact global minimum occurs at the endpoints u=0 or u=1.
    df_0 = 1.0 + float(s)
    df_1 = 1.0 + float(s) * (1.0 - 0.5 * np.pi)
    min_deriv = float(min(df_0, df_1))
    is_monotone = bool(min_deriv >= -1e-12 and np.all(np.diff(f_u) >= -1e-12))

    return {
        "s": float(s),
        "s_min": SWAY_S_MIN,
        "s_max": SWAY_S_MAX,
        "u": u,
        "t_grid": f_u * float(t_end),
        "min_derivative": min_deriv,
        "is_monotone": is_monotone,
    }


def dual_cfg_velocity(
    v_uncond: np.ndarray | float,
    v_cond_a: np.ndarray | float,
    v_cond_ab: np.ndarray | float,
    w_a: float,
    w_b: float,
) -> np.ndarray:
    """Compute Dual-CFG guided velocity combining two hierarchical conditions.

    Formula:
        ``v_dual = v_uncond + w_a * (v_cond_a - v_uncond) + w_b * (v_cond_ab - v_cond_a)``

    Degenerate limits:
    - ``w_a = w_b = 0`` -> ``v_uncond``
    - ``w_a = w_b = 1`` -> ``v_cond_ab``
    - ``w_a = w_b = w`` -> standard single-CFG ``v_uncond + w * (v_cond_ab - v_uncond)``.
    """
    vu = np.asarray(v_uncond, dtype=np.float64)
    va = np.asarray(v_cond_a, dtype=np.float64)
    vab = np.asarray(v_cond_ab, dtype=np.float64)
    return vu + float(w_a) * (va - vu) + float(w_b) * (vab - va)


def run_demo() -> dict[str, object]:
    """Run Ch35 bimodal OT-CFM u_0(0)=0, x'=2*tau 1-step check, equal-NFE 4/8/16, Sway & Dual-CFG."""
    # 1. Analytic symmetry check u_0(0) = 0
    u0_zero = float(otcfm_bimodal_velocity(0.0, 0.0, mu=8.0, sigma0=1.0, sigma1=0.0))

    # 2. Analytic ODE test x'(tau) = 2*tau, x(0)=0 -> x(1)=1.0
    quad_fn = lambda _x, tau: np.asarray(2.0 * tau, dtype=np.float64)
    x_euler_1, _ = ode_integrate_euler(quad_fn, 0.0, np.array([0.0, 1.0]))
    x_heun_1, _ = ode_integrate_heun(quad_fn, 0.0, np.array([0.0, 1.0]))

    # 3. Equal-NFE comparison (NFE = 4, 8, 16) on bimodal +8/-8 OT-CFM (smooth sigma1=0.5)
    x0_batch = np.array([-1.5, -0.5, 0.4, 1.2], dtype=np.float64)
    vel_fn = lambda x, tau: otcfm_bimodal_velocity(x, tau, mu=8.0, sigma0=1.0, sigma1=0.5)
    ref_grid = np.linspace(0.0, 1.0, 51, dtype=np.float64)
    x_ref = ode_integrate_rk4(vel_fn, x0_batch, ref_grid)

    equal_nfe: dict[int, dict[str, float]] = {}
    for nfe in (4, 8, 16):
        euler_grid = np.linspace(0.0, 1.0, nfe + 1, dtype=np.float64)
        heun_grid = np.linspace(0.0, 1.0, nfe // 2 + 1, dtype=np.float64)
        xe, nfe_e = ode_integrate_euler(vel_fn, x0_batch, euler_grid)
        xh, nfe_h = ode_integrate_heun(vel_fn, x0_batch, heun_grid)
        equal_nfe[nfe] = {
            "euler_nfe": float(nfe_e),
            "heun_nfe": float(nfe_h),
            "euler_mae": float(np.mean(np.abs(xe - x_ref))),
            "heun_mae": float(np.mean(np.abs(xh - x_ref))),
        }

    # 4. Sway sampling boundary checks
    sway_ok = sway_sampling_schedule(10, s=1.75)
    sway_bad_low = sway_sampling_schedule(10, s=-1.2)
    sway_bad_high = sway_sampling_schedule(10, s=1.80)

    # 5. Dual-CFG sanity
    v_dual = dual_cfg_velocity(
        np.array([0.0, 1.0]), np.array([1.0, 2.0]), np.array([3.0, 5.0]), w_a=1.5, w_b=2.0
    )

    return {
        "kernel_id": "G39",
        "u0_at_zero": u0_zero,
        "quad_1step_euler_err": abs(float(x_euler_1) - 1.0),
        "quad_1step_heun_err": abs(float(x_heun_1) - 1.0),
        "equal_nfe_errors": equal_nfe,
        "sway_s_max": SWAY_S_MAX,
        "sway_1p75_monotone": bool(sway_ok["is_monotone"]),
        "sway_neg1p2_monotone": bool(sway_bad_low["is_monotone"]),
        "sway_1p80_monotone": bool(sway_bad_high["is_monotone"]),
        "dual_cfg_sample": [float(v) for v in v_dual],
    }


if __name__ == "__main__":
    print(run_demo())
