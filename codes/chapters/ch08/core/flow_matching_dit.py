"""Chapter 8 pure-NumPy numerical core: DiT AdaLN-Zero, OT-CFM vs. v-prediction,
Dual-CFG, timing conditioning, masked-ODE audio inpainting, and REPA alignment.

Every public kernel maps directly to numbered equations and sections in Chapter 8
(``chapters/08_music-sfx-av-generation.md`` §8.1–§8.2):
  1. §8.1.3 Eq. (8-1)–(8-2): AdaLN-Zero DiT modulation, zero-init identity & Jacobian
     [Exact Algorithm].
  2. §8.1.3 Eq. (8-3)–(8-4): Cosine VP schedule & closed-form v-prediction inversion
     [Exact Algorithm].
  3. §8.1.3 Eq. (8-5)–(8-6): OT-CFM straight-line interpolation, geometric tortuosity /
     Rectified-Flow curvature, and Euler/Midpoint ODE comparison [Exact Algorithm /
     Mechanistic Toy].
  4. §8.1.3 Eq. (8-7): Sequential Dual-CFG velocity decomposition & clipping Pareto audit
     [Exact Algorithm / Mechanistic Toy].
  5. §8.1.3 Eq. (8-8)–(8-9): Masked-ODE audio inpainting clamping & REPA intermediate
     representation cosine alignment loss + analytical gradients [Exact Algorithm].
  6. §8.2.1 Eq. (8-10)–(8-11): Long-form 96-bar musical beat-drift random walk vs. hybrid
     DiT metrical anchoring [Mechanistic Toy].

All functions run deterministically on CPU with zero GPU or deep-learning framework
dependencies, following global notation N1-N9 (flow time tau in [0, 1], discrete
frame step t, guidance weights w_cfg / (w_1, w_2), binary mask m_bin).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Helpers & input validation
# ---------------------------------------------------------------------------

def _as_finite_float_array(arr: np.ndarray | list | float, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    out = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite numbers")
    return out


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU / Swish activation x * sigmoid(x), numerically stable.

    Implements Ch 8 §8.1.3 Eq. (8-1) conditioning nonlinearity.
    Epistemic badge: [Exact Algorithm].
    """
    arr = _as_finite_float_array(x, "x")  # (...)
    # Split positive/negative branches to avoid exp(large positive) overflow.
    pos = arr >= 0.0
    sig = np.empty_like(arr)
    sig[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    sig[~pos] = exp_x / (1.0 + exp_x)
    return arr * sig  # (...)


def layer_norm_no_affine(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Parameter-free LayerNorm along the last axis (DiT AdaLN-Zero base norm).

    Implements Ch 8 §8.1.3 Eq. (8-2) affine-free normalization before AdaLN modulation.
    Epistemic badge: [Exact Algorithm].
    """
    arr = _as_finite_float_array(x, "x")  # (..., D)
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and strictly positive")
    mean = np.mean(arr, axis=-1, keepdims=True)  # (..., 1)
    var = np.mean((arr - mean) ** 2, axis=-1, keepdims=True)  # (..., 1)
    return (arr - mean) / np.sqrt(var + eps)  # (..., D)


# ---------------------------------------------------------------------------
# 1. Sinusoidal Timestep & Stable-Audio Timing Conditioning Embedders
# ---------------------------------------------------------------------------

def sinusoidal_timestep_embedding(
    tau: float | np.ndarray,
    dim: int,
    max_period: float = 10000.0,
) -> np.ndarray:
    """Continuous flow-time tau in [0, 1] Fourier embedding of shape (..., dim).

    Implements Ch 8 §8.1.3 DiT continuous flow-time conditioning input.
    Epistemic badge: [Exact Algorithm].
    """
    if not isinstance(dim, int) or dim < 2 or dim % 2 != 0:
        raise ValueError("dim must be an even integer >= 2")
    if max_period <= 1.0 or not math.isfinite(max_period):
        raise ValueError("max_period must be finite and > 1")
    t_arr = _as_finite_float_array(tau, "tau")  # (...)
    scalar = t_arr.ndim == 0
    t_flat = np.atleast_1d(t_arr)  # (...,)
    half = dim // 2
    freqs = np.exp(-math.log(max_period) * np.arange(half, dtype=np.float64) / max(half, 1))  # (dim/2,)
    # Scale [0, 1] flow time by 1000 so low/high frequencies span meaningful phase ranges
    args = (t_flat[..., None] * 1000.0) * freqs  # (..., dim/2)
    emb = np.concatenate([np.cos(args), np.sin(args)], axis=-1)  # (..., dim)
    return emb[0] if scalar else emb


def timing_conditioning_embed(
    seconds_start: float,
    seconds_total: float,
    window_seconds: float | None = None,
    dim: int = 32,
    max_seconds: float = 512.0,
) -> dict[str, np.ndarray | float]:
    """Stable Audio style timing conditioning embedding for (seconds_start, seconds_total).

    Implements Ch 8 §8.1.4 & §8.2.2 Stable Audio duration/position disambiguation.
    Epistemic badge: [Exact Algorithm].

    Maps normalized start time, total duration, and relative progress into a smooth
    concatenated Fourier feature vector so a fixed-window DiT distinguishes intro,
    chorus, and outro positions and terminates cleanly at seconds_total.
    """
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 4 or dim % 4 != 0:
        raise ValueError("dim must be a multiple of 4 and >= 4")
    if not (math.isfinite(seconds_start) and math.isfinite(seconds_total) and math.isfinite(max_seconds)):
        raise ValueError("timing arguments must be finite")
    if seconds_start < 0.0 or seconds_total <= 0.0 or seconds_start >= seconds_total:
        raise ValueError("require 0 <= seconds_start < seconds_total")
    if max_seconds <= 0.0:
        raise ValueError("max_seconds must be > 0")

    win_s = seconds_total - seconds_start if window_seconds is None else float(window_seconds)
    if win_s <= 0.0 or not math.isfinite(win_s):
        raise ValueError("window_seconds must be finite and > 0")

    seconds_end = min(seconds_start + win_s, seconds_total)
    norm_start = min(seconds_start / max_seconds, 1.0)
    norm_total = min(seconds_total / max_seconds, 1.0)
    progress_start = seconds_start / seconds_total
    progress_end = seconds_end / seconds_total

    quarter = dim // 4
    # Reuse Fourier basis on the 4 normalized scalar coordinates (exact quarter dims each)
    def _fourier(val: float, d_sub: int) -> np.ndarray:
        h = d_sub // 2
        parts: list[np.ndarray] = []
        if h > 0:
            freqs = (2.0 ** np.arange(h, dtype=np.float64)) * math.pi
            parts.extend([np.sin(val * freqs), np.cos(val * freqs)])
        if d_sub % 2 == 1:
            parts.append(np.array([val], dtype=np.float64))
        return np.concatenate(parts)

    vec = np.concatenate([
        _fourier(norm_start, quarter),
        _fourier(norm_total, quarter),
        _fourier(progress_start, quarter),
        _fourier(progress_end, quarter),
    ])
    return {
        "embedding": vec,
        "norm_start": float(norm_start),
        "norm_total": float(norm_total),
        "progress_start": float(progress_start),
        "progress_end": float(progress_end),
        "remaining_seconds": float(max(seconds_total - seconds_end, 0.0)),
    }


# ---------------------------------------------------------------------------
# 2. AdaLN-Zero DiT Block Modulation (gamma, beta, alpha)
# ---------------------------------------------------------------------------

def adaln_zero_modulate(
    h_norm: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """Apply AdaLN scale-shift: (1 + gamma) * h_norm + beta.

    Implements Ch 8 §8.1.3 Eq. (8-2) affine modulation centered at identity (gamma=0 -> scale 1).
    Epistemic badge: [Exact Algorithm].
    """
    hn = _as_finite_float_array(h_norm, "h_norm")  # (T, D)
    g = _as_finite_float_array(gamma, "gamma")  # (1, D) or (D,)
    b = _as_finite_float_array(beta, "beta")  # (1, D) or (D,)
    return (1.0 + g) * hn + b  # (T, D)


def adaln_zero_split_params(
    c_emb: np.ndarray,
    w_mod: np.ndarray,
    b_mod: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (gamma1, beta1, alpha1, gamma2, beta2, alpha2) from conditioning vector.

    Implements Ch 8 §8.1.3 Eq. (8-1) MLP projection from conditioning c_emb.
    Epistemic badge: [Exact Algorithm].

    Shapes:
        c_emb: (D_c,)
        w_mod: (6 * D, D_c)
        b_mod: (6 * D,)
    """
    c = _as_finite_float_array(c_emb, "c_emb")  # (D_c,)
    w = _as_finite_float_array(w_mod, "w_mod")  # (6*D, D_c)
    b = _as_finite_float_array(b_mod, "b_mod")  # (6*D,)
    if c.ndim != 1 or w.ndim != 2 or b.ndim != 1:
        raise ValueError("c_emb must be 1D, w_mod 2D, b_mod 1D")
    if w.shape[1] != c.shape[0] or w.shape[0] != b.shape[0] or b.shape[0] % 6 != 0:
        raise ValueError("shape mismatch in AdaLN-Zero projection")
    raw = w @ silu(c) + b  # (6*D,)
    d = b.shape[0] // 6
    chunks = np.split(raw, 6)
    assert all(ch.shape == (d,) for ch in chunks)
    return chunks[0], chunks[1], chunks[2], chunks[3], chunks[4], chunks[5]


def adaln_zero_dit_block(
    x: np.ndarray,
    c_emb: np.ndarray,
    w_mod: np.ndarray,
    b_mod: np.ndarray,
    attn_fn: Callable[[np.ndarray], np.ndarray],
    ffn_fn: Callable[[np.ndarray], np.ndarray],
    eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Execute one DiT AdaLN-Zero block on token matrix x of shape (T, D).

    Implements Ch 8 §8.1.3 Eq. (8-1)–(8-2).
    Epistemic badge: [Exact Algorithm].

    Equations:
        h1 = (1 + gamma1) * LN(x) + beta1
        y  = x + alpha1 * Attn(h1)
        h2 = (1 + gamma2) * LN(y) + beta2
        z  = y + alpha2 * FFN(h2)

    When w_mod = 0 and b_mod = 0 (AdaLN-Zero initialization), gamma = beta = alpha = 0
    so z == x identically regardless of attn_fn and ffn_fn weights.
    """
    x_arr = _as_finite_float_array(x, "x")  # (T, D)
    if x_arr.ndim != 2:
        raise ValueError("x must have shape (T, D)")
    g1, b1, a1, g2, b2, a2 = adaln_zero_split_params(c_emb, w_mod, b_mod)
    if g1.shape[0] != x_arr.shape[1]:
        raise ValueError("AdaLN parameter dim must match x.shape[1]")

    # Broadcast (1, D) parameters across all T sequence tokens.
    h1 = adaln_zero_modulate(layer_norm_no_affine(x_arr, eps=eps), g1[None, :], b1[None, :])  # (T, D)
    attn_out = _as_finite_float_array(attn_fn(h1), "attn_out")  # (T, D)
    y = x_arr + a1[None, :] * attn_out  # (T, D); zero-init alpha1 makes block an exact identity

    h2 = adaln_zero_modulate(layer_norm_no_affine(y, eps=eps), g2[None, :], b2[None, :])  # (T, D)
    ffn_out = _as_finite_float_array(ffn_fn(h2), "ffn_out")  # (T, D)
    z = y + a2[None, :] * ffn_out  # (T, D)

    return {
        "out": z,
        "mid": y,
        "h1": h1,
        "h2": h2,
        "gamma1": g1,
        "beta1": b1,
        "alpha1": a1,
        "gamma2": g2,
        "beta2": b2,
        "alpha2": a2,
    }


def adaln_zero_block_jacobian_wrt_input(
    x: np.ndarray,
    c_emb: np.ndarray,
    w_mod: np.ndarray,
    b_mod: np.ndarray,
    attn_fn: Callable[[np.ndarray], np.ndarray],
    ffn_fn: Callable[[np.ndarray], np.ndarray],
    eps_fd: float = 1e-6,
) -> np.ndarray:
    """Central finite-difference Jacobian dz/dx flattened to (T*D, T*D) for toy checks.

    Implements Ch 8 §8.1.3 Eq. (8-2) zero-init gradient highway audit (dz/dx == I).
    Epistemic badge: [Exact Algorithm].
    """
    x_arr = _as_finite_float_array(x, "x")
    n = x_arr.size
    jac = np.zeros((n, n), dtype=np.float64)
    for idx in range(n):
        dx = np.zeros_like(x_arr)
        dx.flat[idx] = eps_fd
        zp = adaln_zero_dit_block(x_arr + dx, c_emb, w_mod, b_mod, attn_fn, ffn_fn)["out"]
        zm = adaln_zero_dit_block(x_arr - dx, c_emb, w_mod, b_mod, attn_fn, ffn_fn)["out"]
        jac[:, idx] = ((zp - zm) / (2.0 * eps_fd)).ravel()
    return jac


# ---------------------------------------------------------------------------
# 3. v-Prediction LDM vs. OT-CFM Rectified Flow & Straightness Curvature
# ---------------------------------------------------------------------------

def cosine_diffusion_schedule(tau: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Variance-preserving trigonometric schedule in noise->data flow time tau in [0, 1].

    Implements Ch 8 §8.1.3 Eq. (8-3) unit-circle schedule.
    Epistemic badge: [Exact Algorithm].

    alpha(tau) = sin(pi/2 * tau), sigma(tau) = cos(pi/2 * tau),
    satisfying alpha^2 + sigma^2 = 1, alpha(0)=0, sigma(0)=1 (pure noise),
    alpha(1)=1, sigma(1)=0 (clean latent).
    """
    t = _as_finite_float_array(tau, "tau")
    if np.any(t < 0.0) or np.any(t > 1.0):
        raise ValueError("tau must lie in [0, 1]")
    angle = 0.5 * math.pi * t
    return np.sin(angle), np.cos(angle)


def v_prediction_forward_and_inverse(
    z_1: np.ndarray,
    eps: np.ndarray,
    tau: float,
) -> dict[str, np.ndarray | float]:
    """Compute v-prediction latent, target velocity, and exact closed-form inversion.

    Implements Ch 8 §8.1.3 Eq. (8-3)–(8-4).
    Epistemic badge: [Exact Algorithm].

    Under alpha^2 + sigma^2 = 1:
        z_tau = alpha * z_1 + sigma * eps
        v_tau = alpha * eps - sigma * z_1
    Inverse recovery (orthogonal 2x2 rotation avoids 1/alpha blowup at low SNR):
        z_1_hat = alpha * z_tau - sigma * v_tau
        eps_hat = sigma * z_tau + alpha * v_tau
    """
    z1 = _as_finite_float_array(z_1, "z_1")
    e = _as_finite_float_array(eps, "eps")
    if z1.shape != e.shape:
        raise ValueError("z_1 and eps must have identical shape")
    alpha_arr, sigma_arr = cosine_diffusion_schedule(tau)
    alpha = float(alpha_arr)
    sigma = float(sigma_arr)
    z_tau = alpha * z1 + sigma * e
    v_target = alpha * e - sigma * z1
    z1_rec = alpha * z_tau - sigma * v_target
    eps_rec = sigma * z_tau + alpha * v_target
    # SNR = alpha^2 / sigma^2 (capped safely near boundaries)
    snr = (alpha * alpha) / max(sigma * sigma, 1e-18)
    return {
        "alpha": alpha,
        "sigma": sigma,
        "snr": float(snr),
        "z_tau": z_tau,
        "v_target": v_target,
        "z1_recovered": z1_rec,
        "eps_recovered": eps_rec,
        "z1_recon_err": float(np.max(np.abs(z1_rec - z1))),
        "eps_recon_err": float(np.max(np.abs(eps_rec - e))),
    }


def ot_cfm_interpolate_and_velocity(
    z_0: np.ndarray,
    z_1: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """OT-CFM straight-line interpolation z_tau = (1 - tau) z_0 + tau z_1 and u_tau = z_1 - z_0.

    Implements Ch 8 §8.1.3 Eq. (8-5).
    Epistemic badge: [Exact Algorithm].
    """
    if not math.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError("tau must be finite and in [0, 1]")
    z0 = _as_finite_float_array(z_0, "z_0")
    z1 = _as_finite_float_array(z_1, "z_1")
    if z0.shape != z1.shape:
        raise ValueError("z_0 and z_1 must have identical shape")
    return (1.0 - tau) * z0 + tau * z1, z1 - z0


def path_straightness_curvature(
    trajectory: np.ndarray,
    dt: float | None = None,
) -> dict[str, float]:
    """Compute geometric path straightness & Rectified Flow curvature metrics.

    Implements Ch 8 §8.1.3 Eq. (8-6) tortuosity rho_len and RF curvature.
    Epistemic badge: [Exact Algorithm].

    Args:
        trajectory: Array of shape (N + 1, ...) containing states z_{tau_0} .. z_{tau_N}.
        dt: Optional uniform time step (defaults to 1 / N).

    Returns:
        - path_length: Sum of step Euclidean lengths.
        - chord_length: Direct Euclidean distance ||z_N - z_0||_2.
        - tortuosity: path length divided by nonzero chord length. A path
          returning to its start raises ValueError because this ratio is undefined.
        - rf_curvature: Mean squared deviation from the time-averaged velocity,
          strictly 0.0 for constant-velocity OT-CFM straight lines.
        - normalized_curvature: rf_curvature / max(||avg_vel||^2, 1e-12).
    """
    traj = _as_finite_float_array(trajectory, "trajectory")
    if traj.ndim < 2 or traj.shape[0] < 2:
        raise ValueError("trajectory must have shape (N + 1, ...) with N >= 1")
    n_steps = traj.shape[0] - 1
    step_dt = (1.0 / n_steps) if dt is None else float(dt)
    if step_dt <= 0.0 or not math.isfinite(step_dt):
        raise ValueError("dt must be finite and > 0")

    flat = traj.reshape(traj.shape[0], -1)
    diffs = np.diff(flat, axis=0)
    step_norms = np.linalg.norm(diffs, axis=1)
    path_length = float(np.sum(step_norms))
    chord_vec = flat[-1] - flat[0]
    chord_length = float(np.linalg.norm(chord_vec))
    if chord_length == 0.0:
        raise ValueError("tortuosity requires distinct endpoints (nonzero chord)")
    tortuosity = path_length / chord_length

    total_time = n_steps * step_dt
    vels = diffs / step_dt
    avg_vel = chord_vec / total_time
    vel_dev_sq = np.sum((vels - avg_vel[None, :]) ** 2, axis=1)
    rf_curvature = float(np.mean(vel_dev_sq))
    norm_curv = rf_curvature / max(float(np.sum(avg_vel ** 2)), 1e-12)

    return {
        "path_length": path_length,
        "chord_length": chord_length,
        "tortuosity": float(tortuosity),
        "rf_curvature": rf_curvature,
        "normalized_curvature": float(norm_curv),
    }


def integrate_ode_trajectory(
    z_0: np.ndarray,
    velocity_fn: Callable[[np.ndarray, float], np.ndarray],
    n_steps: int = 16,
    method: str = "midpoint",
) -> np.ndarray:
    """Integrate dz/dtau = v(z, tau) from tau=0 to tau=1 using Euler or Midpoint (RK2).

    Implements Ch 8 §8.1.3 & §8.4.2 ODE solver backbone (returns shape (n_steps+1, *z_0.shape)).
    Epistemic badge: [Exact Algorithm].
    """
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("n_steps must be an integer >= 1")
    if method not in ("euler", "midpoint"):
        raise ValueError("method must be 'euler' or 'midpoint'")
    z = _as_finite_float_array(z_0, "z_0").copy()
    dt = 1.0 / n_steps
    traj = np.empty((n_steps + 1, *z.shape), dtype=np.float64)
    traj[0] = z
    for s in range(n_steps):
        tau = s * dt
        v1 = _as_finite_float_array(velocity_fn(z, tau), "v1")
        if method == "euler":
            z = z + dt * v1
        else:
            z_mid = z + 0.5 * dt * v1
            v2 = _as_finite_float_array(velocity_fn(z_mid, tau + 0.5 * dt), "v2")
            z = z + dt * v2
        traj[s + 1] = z
    return traj


def compare_otcfm_vs_curved_vp_ode(
    z_0: np.ndarray,
    z_1: np.ndarray,
    step_counts: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> dict[str, dict]:
    """Compare OT-CFM straight velocity vs. curved trigonometric VP velocity field.

    Implements Ch 8 §8.1.3 Eq. (8-5)–(8-6) straightness vs. curvature truncation experiment.
    Epistemic badge: [Mechanistic Toy] (analytic trigonometric arc with mild off-arc feedback).

    The exact curved VP trajectory is:
        z_exact(tau) = cos(pi/2 * tau) * z_0 + sin(pi/2 * tau) * z_1
    whose autonomous-in-endpoint analytical velocity field is:
        dz/dtau = (pi/2) * (-sin(pi/2 * tau) * z_0 + cos(pi/2 * tau) * z_1)
    expressed as a state-feedback velocity field via exact endpoint elimination
    plus a deterministic curvature term so Euler/Midpoint integration errors
    genuinely reflect ODE truncation along curved manifolds.
    """
    z0 = _as_finite_float_array(z_0, "z_0")
    z1 = _as_finite_float_array(z_1, "z_1")
    if z0.shape != z1.shape:
        raise ValueError("z_0 and z_1 must have identical shape")

    # Exact OT-CFM constant velocity
    def v_ot(_z: np.ndarray, _tau: float) -> np.ndarray:
        return z1 - z0

    # Curved trigonometric VP velocity field with mild off-arc error amplification
    # along the exact arc z_star(tau) = cos(pi/2*tau) z0 + sin(pi/2*tau) z1
    def z_curved_exact(tau: float) -> np.ndarray:
        a = 0.5 * math.pi * tau
        return math.cos(a) * z0 + math.sin(a) * z1

    def v_curved(z: np.ndarray, tau: float) -> np.ndarray:
        a = 0.5 * math.pi * tau
        v_arc = 0.5 * math.pi * (-math.sin(a) * z0 + math.cos(a) * z1)
        # Gentle tangential/normal state coupling vanishes on exact arc, amplifies off-arc drift
        return v_arc + 0.35 * (z - z_curved_exact(tau))

    # Fine reference trajectories (N=256) for geometric straightness metrics
    ot_fine = integrate_ode_trajectory(z0, v_ot, n_steps=256, method="midpoint")
    vp_fine = integrate_ode_trajectory(z0, v_curved, n_steps=256, method="midpoint")

    results: dict[str, dict] = {
        "ot_metrics": path_straightness_curvature(ot_fine),
        "curved_metrics": path_straightness_curvature(vp_fine),
        "errors_by_steps": {},
    }
    for n in step_counts:
        ot_eu = integrate_ode_trajectory(z0, v_ot, n_steps=n, method="euler")[-1]
        vp_eu = integrate_ode_trajectory(z0, v_curved, n_steps=n, method="euler")[-1]
        vp_mp = integrate_ode_trajectory(z0, v_curved, n_steps=n, method="midpoint")[-1]
        results["errors_by_steps"][int(n)] = {
            "ot_euler_err": float(np.linalg.norm(ot_eu - z1)),
            "curved_euler_err": float(np.linalg.norm(vp_eu - z1)),
            "curved_midpoint_err": float(np.linalg.norm(vp_mp - z1)),
        }
    return results


# ---------------------------------------------------------------------------
# 4. Dual-CFG Multimodal Velocity Combiner (Video + Text / Lyrics + Style)
# ---------------------------------------------------------------------------

def dual_cfg_velocity(
    v_uncond: np.ndarray,
    v_cond1_only: np.ndarray,
    v_both: np.ndarray,
    w_1: float,
    w_2: float,
) -> np.ndarray:
    """Sequential Dual-CFG velocity combiner.

    Implements Ch 8 §8.1.3 Eq. (8-7):
        v_tilde = v(null, null)
                + w_1 * (v(c_1, null) - v(null, null))
                + w_2 * (v(c_1, c_2) - v(c_1, null))
    Epistemic badge: [Exact Algorithm].

    Properties:
        - When w_1 == w_2 == w, telescopes exactly to single CFG:
          v(null, null) + w * (v(c_1, c_2) - v(null, null)).
        - When w_1 == 1 and w_2 == 1, equals v(c_1, c_2) identically.
        - Costs 3 forward evaluations (NFE) per ODE step vs. 2 for standard CFG.
    """
    if not (math.isfinite(w_1) and math.isfinite(w_2)):
        raise ValueError("guidance weights w_1, w_2 must be finite")
    vu = _as_finite_float_array(v_uncond, "v_uncond")
    v1 = _as_finite_float_array(v_cond1_only, "v_cond1_only")
    v12 = _as_finite_float_array(v_both, "v_both")
    if not (vu.shape == v1.shape == v12.shape):
        raise ValueError("velocity arrays must have identical shape")
    return vu + w_1 * (v1 - vu) + w_2 * (v12 - v1)


def dual_cfg_pareto_audit(
    v_uncond: np.ndarray,
    v_cond1_only: np.ndarray,
    v_both: np.ndarray,
    w1_grid: list[float] | np.ndarray,
    w2_grid: list[float] | np.ndarray,
    clip_radius: float = 3.5,
) -> list[dict[str, float]]:
    """Sweep (w_1, w_2) to measure directional adherence vs. clipping distortion.

    Implements Ch 8 §8.1.3 Eq. (8-7) saturation cliff audit.
    Epistemic badge: [Mechanistic Toy] (spherical clip-radius proxy for VAE latent overflow).

    Simulates the well-known CFG over-saturation / distortion cliff: moderate guidance
    increases alignment with both modality delta directions, whereas excessive guidance
    pushes latent magnitude past clip_radius, inducing clipping distortion.
    """
    vu = _as_finite_float_array(v_uncond, "v_uncond")
    v1 = _as_finite_float_array(v_cond1_only, "v_cond1_only")
    v12 = _as_finite_float_array(v_both, "v_both")
    d1 = v1 - vu
    d2 = v12 - v1
    d1_unit = d1 / (float(np.linalg.norm(d1)) + 1e-12)
    d2_unit = d2 / (float(np.linalg.norm(d2)) + 1e-12)

    records: list[dict[str, float]] = []
    for w1 in w1_grid:
        for w2 in w2_grid:
            vt = dual_cfg_velocity(vu, v1, v12, float(w1), float(w2))
            raw_norm = float(np.linalg.norm(vt))
            # Soft/hard saturation proxy mimicking VAE latent range overflow
            if raw_norm > clip_radius:
                vt_clipped = vt * (clip_radius / raw_norm)
            else:
                vt_clipped = vt
            clip_distortion = float(np.linalg.norm(vt - vt_clipped))
            align_1 = float(np.dot(vt_clipped, d1_unit))
            align_2 = float(np.dot(vt_clipped, d2_unit))
            records.append({
                "w_1": float(w1),
                "w_2": float(w2),
                "raw_norm": raw_norm,
                "clip_distortion": clip_distortion,
                "align_mod1": align_1,
                "align_mod2": align_2,
            })
    return records


# ---------------------------------------------------------------------------
# 5. Audio Inpainting Masked-ODE Trajectory Solver
# ---------------------------------------------------------------------------

def masked_ode_inpaint(
    z_known: np.ndarray,
    mask_gen: np.ndarray,
    z_0: np.ndarray,
    velocity_fn: Callable[[np.ndarray, float, np.ndarray, np.ndarray], np.ndarray],
    n_steps: int = 16,
    method: str = "midpoint",
) -> dict[str, np.ndarray | float]:
    """Masked-ODE audio inpainting / DAW repainting solver along flow time tau in [0, 1].

    Implements Ch 8 §8.1.3 Eq. (8-8) exact bridge clamping on unmasked frames.
    Epistemic badge: [Exact Algorithm].

    Args:
        z_known: Clean reference latent of shape (T, D).
        mask_gen: Binary mask m_bin of shape (T,) or (T, 1) where 1 = generate/inpaint
            and 0 = known unmasked context clamped along exact OT-CFM bridge.
        z_0: Initial Gaussian noise of shape (T, D).
        velocity_fn: Callable(z_tau, tau, z_known, m_bin) -> predicted velocity (T, D).
        n_steps: Number of ODE steps.
        method: 'euler' or 'midpoint'.
    """
    zk = _as_finite_float_array(z_known, "z_known")
    z0 = _as_finite_float_array(z_0, "z_0")
    m = _as_finite_float_array(mask_gen, "mask_gen")
    if zk.ndim != 2 or z0.shape != zk.shape:
        raise ValueError("z_known and z_0 must have identical 2D shape (T, D)")
    if m.ndim == 1 and m.shape[0] == zk.shape[0]:
        m = m[:, None]
    elif m.shape != (zk.shape[0], 1):
        raise ValueError("mask_gen must have shape (T,) or (T, 1)")
    if not np.all((m == 0.0) | (m == 1.0)):
        raise ValueError("mask_gen must be binary (0 or 1)")
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if method not in ("euler", "midpoint"):
        raise ValueError("method must be 'euler' or 'midpoint'")

    dt = 1.0 / n_steps
    z = z0.copy()
    traj = np.empty((n_steps + 1, *zk.shape), dtype=np.float64)
    traj[0] = z

    def _clamp_known(state: np.ndarray, tau_val: float) -> np.ndarray:
        known_bridge = (1.0 - tau_val) * z0 + tau_val * zk
        return m * state + (1.0 - m) * known_bridge

    for s in range(n_steps):
        tau = s * dt
        z_in = _clamp_known(z, tau)
        v1 = _as_finite_float_array(velocity_fn(z_in, tau, zk, m), "v1")
        if method == "euler":
            z_next = z_in + dt * v1
        else:
            z_mid = _clamp_known(z_in + 0.5 * dt * v1, tau + 0.5 * dt)
            v2 = _as_finite_float_array(velocity_fn(z_mid, tau + 0.5 * dt, zk, m), "v2")
            z_next = z_in + dt * v2
        z = _clamp_known(z_next, (s + 1) * dt)
        traj[s + 1] = z

    unmasked_idx = (m[:, 0] == 0.0)
    unmasked_err = float(np.max(np.abs(z[unmasked_idx] - zk[unmasked_idx]))) if np.any(unmasked_idx) else 0.0
    return {
        "z_final": z,
        "trajectory": traj,
        "unmasked_max_err": unmasked_err,
    }


# ---------------------------------------------------------------------------
# 6. REPA Intermediate Representation Alignment Loss & Music Drift Model
# ---------------------------------------------------------------------------

def repa_cosine_alignment_loss(
    h_hidden: np.ndarray,
    y_teacher: np.ndarray,
    w_proj: np.ndarray,
    b_proj: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict[str, np.ndarray | float]:
    """REPA frame-wise negative cosine alignment loss + exact gradients w.r.t. projector.

    Implements Ch 8 §8.1.3 Eq. (8-9).
    Epistemic badge: [Exact Algorithm].

    Used in HunyuanVideo-Foley (against ATST-Frame) and ACE-Step (against MERT/m-HuBERT):
        p_t = h_t @ W_proj^T + b_proj
        L_REPA = -(1/T) * sum_t <p_t, y_t> / (||p_t||_2 * ||y_t||_2)
    """
    h = _as_finite_float_array(h_hidden, "h_hidden")  # (T, D_h)
    y = _as_finite_float_array(y_teacher, "y_teacher")  # (T, D_y)
    w = _as_finite_float_array(w_proj, "w_proj")  # (D_y, D_h)
    if h.ndim != 2 or y.ndim != 2 or w.ndim != 2:
        raise ValueError("h_hidden, y_teacher, w_proj must be 2D")
    t_len, d_h = h.shape
    d_y = y.shape[1]
    if y.shape[0] != t_len or w.shape != (d_y, d_h):
        raise ValueError("shape mismatch in REPA inputs")
    b = np.zeros(d_y, dtype=np.float64) if b_proj is None else _as_finite_float_array(b_proj, "b_proj")  # (D_y,)
    if b.shape != (d_y,):
        raise ValueError("b_proj must have shape (D_y,)")

    p = h @ w.T + b[None, :]  # (T, D_y)
    p_norm = np.sqrt(np.sum(p * p, axis=1, keepdims=True) + eps)  # (T, 1)
    y_norm = np.sqrt(np.sum(y * y, axis=1, keepdims=True) + eps)  # (T, 1)
    p_hat = p / p_norm  # (T, D_y)
    y_hat = y / y_norm  # (T, D_y)

    cos_sim = np.sum(p_hat * y_hat, axis=1)  # (T,)
    loss = float(-np.mean(cos_sim))

    # Tangent projection removes component parallel to p_hat, matching hypersphere geometry.
    grad_p = -(y_hat - cos_sim[:, None] * p_hat) / (t_len * p_norm)  # (T, D_y)
    grad_w = grad_p.T @ h  # (D_y, D_h)
    grad_b = np.sum(grad_p, axis=0)  # (D_y,)
    grad_h = grad_p @ w  # (T, D_h)

    return {
        "loss": loss,
        "mean_cosine": float(np.mean(cos_sim)),
        "frame_cosines": cos_sim,
        "grad_w": grad_w,
        "grad_b": grad_b,
        "grad_h": grad_h,
    }


def music_longform_drift_simulate(
    n_bars: int = 96,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    ar_jitter_ms: float = 14.0,
    ar_bias_ms: float = 2.5,
    hybrid_sigma_ms: float = 12.0,
    n_trials: int = 64,
    seed: int = 808,
) -> dict[str, np.ndarray | float]:
    """Compare long-form rhythmic phase drift: open-loop AR vs. hybrid LM+DiT anchor.

    Implements Ch 8 §8.2.1 Eq. (8-11) biased random-walk beat drift vs. stationary grid.
    Epistemic badge: [Mechanistic Toy] (stochastic timing walk with exact closed-form RMS).

    - Open-loop AR accumulates step-to-step timing error like a biased random walk:
      E[e_b^2] = (b * ar_bias_ms)^2 + b * ar_jitter_ms^2.
    - Hybrid structural planner + Flow-Matching DiT anchors every phrase/bar to a global
      metrical grid, keeping bar-level timing error stationary O(hybrid_sigma_ms).
    """
    if n_bars < 1 or n_trials < 1 or bpm <= 0.0 or beats_per_bar < 1:
        raise ValueError("invalid musical horizon parameters")
    rng = np.random.default_rng(seed)
    bars = np.arange(1, n_bars + 1, dtype=np.float64)
    bar_dur_s = (60.0 / bpm) * beats_per_bar
    times_s = bars * bar_dur_s

    ar_steps = rng.normal(loc=ar_bias_ms, scale=ar_jitter_ms, size=(n_trials, n_bars))
    ar_cum = np.cumsum(ar_steps, axis=1)
    ar_rms = np.sqrt(np.mean(ar_cum ** 2, axis=0))
    ar_rms_theory = np.sqrt((bars * ar_bias_ms) ** 2 + bars * (ar_jitter_ms ** 2))

    # Anchor-reset every 8 bars (coarse structural section) with smaller bounded drift
    anchor_err = np.zeros((n_trials, n_bars), dtype=np.float64)
    for b_idx in range(n_bars):
        if b_idx % 8 == 0:
            anchor_err[:, b_idx] = rng.normal(0.0, 0.5 * ar_jitter_ms, size=n_trials)
        else:
            anchor_err[:, b_idx] = anchor_err[:, b_idx - 1] + rng.normal(
                0.3 * ar_bias_ms, 0.65 * ar_jitter_ms, size=n_trials
            )
    anchor_rms = np.sqrt(np.mean(anchor_err ** 2, axis=0))

    # Hybrid LM structural blueprint + global-grid Flow-Matching DiT (stationary error)
    hybrid_err = rng.normal(0.0, hybrid_sigma_ms, size=(n_trials, n_bars))
    hybrid_rms = np.sqrt(np.mean(hybrid_err ** 2, axis=0))

    return {
        "bars": bars,
        "times_s": times_s,
        "ar_rms_ms": ar_rms,
        "ar_rms_theory_ms": ar_rms_theory,
        "anchor_rms_ms": anchor_rms,
        "hybrid_rms_ms": hybrid_rms,
        "final_ar_rms_ms": float(ar_rms[-1]),
        "final_anchor_rms_ms": float(anchor_rms[-1]),
        "final_hybrid_rms_ms": float(hybrid_rms[-1]),
    }
