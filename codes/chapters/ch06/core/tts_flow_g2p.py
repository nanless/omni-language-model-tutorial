"""Chapter 6 pure-NumPy core (Part 2): OT-CFM 2D formant ODE integrators
(Euler & Midpoint), F5-TTS Sway Sampling, CFG & Multi-Condition CFG overshoot
probes, MaskGCT cosine unmasking schedule, Pre-TTS text hygiene sanitizer,
forbidden_tokens logits masker, and Mandarin polyphone G2P disambiguator.

Textbook Anchors:
- Ch 06 §6.2.3, Eq. (6-9)–(6-10): OT-CFM linear conditional path & masked infilling loss [Exact Algorithm]
- Ch 06 §6.2.3, Eq. (6-11)–(6-12): Closed-form curved GMM marginal velocity & Euler/Midpoint ODE [Exact Algorithm]
- Ch 06 §6.2.3, Eq. (6-13)–(6-14): F5-TTS Sway Sampling grid & strict monotonicity bound [Exact Algorithm]
- Ch 06 §6.2.3, Eq. (6-15)–(6-16): CFG & MegaTTS 3 multi-condition CFG [Exact Algorithm] & overshoot probe [Mechanistic Toy]
- Ch 06 §6.2.4 (E06-09): MaskGCT iterative cosine vs. linear unmasking schedule [Exact Algorithm]
- Ch 06 §6.3.2 (E06-10): Pre-TTS Markdown/URL/NSW hygiene sanitizer [Mechanistic Toy]
- Ch 06 §6.3.3, Eq. (6-17): Decoding-time forbidden_tokens masking & exact renormalization [Exact Algorithm]
- Ch 06 §6.3.3, Eq. (6-18): Mandarin polyphone rules [Mechanistic Toy] & g2pW candidate softmax [Exact Algorithm]

Zero GPU required; adheres to global notation N1-N8 (flow time tau in [0, 1],
CFG guidance scale w_cfg where w_cfg=0 uncond, w_cfg=1 cond, w_cfg>1 extrapolate).
"""
from __future__ import annotations

import math
import re
from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. OT-CFM Conditional Path, Masked Infilling Loss & Curved 2D Formant Flow
# ---------------------------------------------------------------------------

def ot_cfm_conditional_path(
    x0: np.ndarray,
    x1: np.ndarray,
    tau: float,
    *,
    sigma_min: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Optimal-Transport linear conditional path psi_tau(x0 | x1) & velocity u_tau.

    Textbook anchor: Ch 06 §6.2.3, Eq. (6-9) (E06-05).
    psi_tau(x0 | x1) = (1 - (1 - sigma_min) * tau) * x0 + tau * x1
    u_tau(x0 | x1)   = x1 - (1 - sigma_min) * x0
    """
    if not (0.0 <= tau <= 1.0):
        raise ValueError("flow time tau must lie in [0, 1]")
    if not (0.0 <= sigma_min < 1.0):
        raise ValueError("sigma_min must lie in [0, 1)")
    a0 = np.asarray(x0, dtype=np.float64)
    a1 = np.asarray(x1, dtype=np.float64)
    if a0.shape != a1.shape:
        raise ValueError("x0 and x1 must have identical shape")
    psi = (1.0 - (1.0 - sigma_min) * tau) * a0 + tau * a1
    vel = a1 - (1.0 - sigma_min) * a0
    return psi, vel


def ot_cfm_masked_loss(
    v_pred: np.ndarray,
    x0: np.ndarray,
    x1: np.ndarray,
    mask: np.ndarray,
    *,
    sigma_min: float = 1e-4,
) -> dict:
    """[Exact Algorithm] Masked OT-CFM speech infilling MSE loss (Voicebox / F5-TTS / CosyVoice).

    Textbook anchor: Ch 06 §6.2.3, Eq. (6-10) (E06-05).
    mask == 1 marks target frames to synthesize; mask == 0 marks unmasked prompt
    frames whose loss contribution and gradient are strictly zero.
    """
    vp = np.asarray(v_pred, dtype=np.float64)  # (T, D) predicted velocity field
    a0 = np.asarray(x0, dtype=np.float64)      # (T, D) Gaussian prior noise
    a1 = np.asarray(x1, dtype=np.float64)      # (T, D) target Mel/latent frames
    m = np.asarray(mask, dtype=np.float64)     # (T,) or (T, D) binary/soft infilling mask
    if vp.shape != a0.shape or a0.shape != a1.shape:
        raise ValueError("v_pred, x0, x1 must have identical shape")
    if m.ndim == 1 and vp.ndim == 2 and m.shape[0] == vp.shape[0]:
        m_b = m[:, None]
    elif m.shape == vp.shape:
        m_b = m
    else:
        raise ValueError("mask shape must match v_pred or its leading time axis")
    if not (0.0 <= sigma_min < 1.0):
        raise ValueError("sigma_min must lie in [0, 1)")
    if np.any((m_b < 0.0) | (m_b > 1.0)):
        raise ValueError("mask values must lie in [0, 1]")

    u_target = a1 - (1.0 - sigma_min) * a0
    diff = vp - u_target
    active_elems = float(np.sum(np.broadcast_to(m_b, vp.shape)))
    if active_elems <= 0.0:
        raise ValueError("mask must select at least one active element")

    # Weighted MSE sum(m * (v_pred - u)^2) / sum(m): exact analytic gradient matches FD for any soft mask in [0, 1]
    sq_err = m_b * (diff ** 2)
    loss = float(np.sum(sq_err) / active_elems)
    grad_v_pred = (2.0 / active_elems) * (m_b * diff)
    return {
        "loss": loss,
        "target_velocity": u_target,
        "grad_v_pred": grad_v_pred,
        "active_elements": active_elems,
    }


def sway_sampling_grid(n_steps: int, sway_coef: float = -1.0) -> np.ndarray:
    """[Exact Algorithm] F5-TTS (arXiv:2410.06885) Sway Sampling non-uniform ODE time grid.

    Textbook anchor: Ch 06 §6.2.3, Eq. (6-13)–(6-14) (E06-07).
    f_sway(u; s) = u + s * (cos(pi * u / 2) - 1 + u),  u in [0, 1].
    Non-decreasing iff f'_sway(u; s) >= 0 on [0, 1], giving s in [-1.0, 2 / (pi - 2)].
    Negative s (default s = -1.0) packs denser steps near tau = 0 where coarse
    alignment & formant structure lock in. Returns shape (n_steps + 1,).
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    upper_s = 2.0 / (math.pi - 2.0)  # ~1.751938
    if not (-1.0 <= sway_coef <= upper_s):
        raise ValueError(f"sway_coef must lie in [-1.0, {upper_s}] for monotonicity")
    u = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
    grid = u + sway_coef * (np.cos(0.5 * math.pi * u) - 1.0 + u)
    grid[0] = 0.0
    grid[-1] = 1.0
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError("Sway time grid lost floating-point resolution; reduce n_steps")
    return grid


def marginal_gmm_ot_velocity(
    x: np.ndarray,
    tau: float,
    means: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    target_std: float = 0.18,
    sigma_min: float = 1e-4,
) -> np.ndarray:
    """[Exact Algorithm] Closed-form marginal OT-CFM velocity field v_tau(x) transporting
    N(0, I) at tau=0 to a multi-modal Gaussian Mixture (e.g., 2D vowel formants)
    sum_m pi_m N(mu_m, target_std^2 I) at tau=1.

    Textbook anchor: Ch 06 §6.2.3, Eq. (6-11) (E06-06, E06-07, E06-08).
    Under linear interpolation X_tau = a_tau * X_0 + tau * X_1 with
    a_tau = 1 - (1 - sigma_min) * tau, the marginal given component m is Gaussian
    with mean (tau * mu_m) and variance s_tau^2 = a_tau^2 + (tau * target_std)^2.
    The conditional expectation E[X_1 - (1 - sigma_min) X_0 | X_tau = x, m] is exact,
    producing a genuinely curved multi-modal ODE flow for Euler vs Midpoint tests.
    """
    xv = np.asarray(x, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    if mu.ndim != 2:
        raise ValueError("means must have shape (M, D)")
    m_cnt, dim = mu.shape
    single = xv.ndim == 1
    x2 = xv[None, :] if single else xv
    if x2.ndim != 2 or x2.shape[1] != dim:
        raise ValueError("x must have shape (D,) or (B, D) matching means")

    if not (0.0 <= tau <= 1.0) or not math.isfinite(tau):
        raise ValueError("flow time tau must lie in [0, 1]")
    if target_std < 0.0 or not math.isfinite(target_std):
        raise ValueError("target_std must be finite and non-negative")
    if not (0.0 <= sigma_min < 1.0) or not math.isfinite(sigma_min):
        raise ValueError("sigma_min must lie in [0, 1)")

    if weights is None:
        pi = np.full(m_cnt, 1.0 / m_cnt, dtype=np.float64)
    else:
        pi = np.asarray(weights, dtype=np.float64)
        if pi.shape != (m_cnt,) or np.any(pi < 0.0) or float(np.sum(pi)) <= 0.0:
            raise ValueError("weights must be non-negative with positive sum")
        pi = pi / np.sum(pi)

    c = 1.0 - sigma_min
    a_tau = 1.0 - c * tau
    var_tau = a_tau ** 2 + (tau * target_std) ** 2

    diff = x2[:, None, :] - tau * mu[None, :, :]  # (B, M, D)
    sq_dist = np.sum(diff ** 2, axis=-1)  # (B, M)

    # Degenerate zero-variance Dirac endpoint guard (tau == 1, target_std == 0, sigma_min == 0):
    # posterior collapses onto nearest active mode(s) and E[X_0 | X_1=x, m] = 0, E[X_1 | X_1=x, m] = mu_m.
    if var_tau <= 1e-30:
        active_m = pi > 0.0
        masked_sq = np.where(active_m[None, :], sq_dist, np.inf)
        min_sq = np.min(masked_sq, axis=1, keepdims=True)
        is_min = active_m[None, :] & (masked_sq <= min_sq + 1e-12)
        post = np.where(is_min, pi[None, :], 0.0)
        post /= np.sum(post, axis=1, keepdims=True)
        v_marg = post @ mu
        return v_marg[0] if single else v_marg

    # Log Bayes posteriors log p(m | X_tau = x): shape (B, M)
    active_m = pi > 0.0
    log_pi = np.where(active_m, np.log(np.where(active_m, pi, 1.0)), -np.inf)
    log_w = log_pi[None, :] - 0.5 * sq_dist / var_tau
    log_w -= np.max(log_w, axis=1, keepdims=True)
    post = np.where(active_m[None, :], np.exp(np.where(active_m[None, :], log_w, 0.0)), 0.0)
    post /= np.sum(post, axis=1, keepdims=True)  # (B, M)

    # Exact E[X_1 | X_tau=x, m] and E[X_0 | X_tau=x, m] for Gaussian pair (X_0, X_1)
    # Cov(X_1, X_tau) = tau * target_std^2, Cov(X_0, X_tau) = a_tau
    e_x1 = mu[None, :, :] + (tau * (target_std ** 2) / var_tau) * diff
    e_x0 = (a_tau / var_tau) * diff
    v_comp = e_x1 - c * e_x0  # (B, M, D)
    v_marg = np.sum(post[:, :, None] * v_comp, axis=1)  # (B, D)
    return v_marg[0] if single else v_marg


def integrate_ode_trajectory(
    velocity_fn: Callable[[np.ndarray, float], np.ndarray],
    x0: np.ndarray,
    tau_grid: np.ndarray,
    *,
    method: str = "euler",
    cfg_factor: int = 1,
) -> dict:
    """[Exact Algorithm] Integrate dx/dtau = velocity_fn(x, tau) over tau_grid via Euler or RK2 Midpoint.

    Textbook anchor: Ch 06 §6.2.3, Eq. (6-12) (E06-06, E06-07).

    Args:
        velocity_fn: Callable (x, tau) -> velocity matching x.shape.
        x0: Initial state at tau_grid[0], shape (D,) or (B, D).
        tau_grid: Monotonic 1D grid of length N+1 from 0 to 1.
        method: 'euler' (O(h), 1 eval/step) or 'midpoint' (O(h^2), 2 evals/step).
        cfg_factor: 1 for unguided / CFG-distilled, 2 for standard two-pass CFG.
    """
    grid = np.asarray(tau_grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) < -1e-12):
        raise ValueError("tau_grid must be non-decreasing 1D array with >= 2 points")
    if method not in ("euler", "midpoint"):
        raise ValueError("method must be 'euler' or 'midpoint'")
    if cfg_factor < 1:
        raise ValueError("cfg_factor must be >= 1")

    n_steps = grid.size - 1
    x = np.asarray(x0, dtype=np.float64).copy()
    traj = np.empty((n_steps + 1, *x.shape), dtype=np.float64)
    traj[0] = x
    evals = 0

    for k in range(n_steps):
        tau_k = float(grid[k])
        dt = float(grid[k + 1] - grid[k])
        if method == "euler":
            v1 = np.asarray(velocity_fn(x, tau_k), dtype=np.float64)
            x = x + dt * v1
            evals += 1
        else:
            v1 = np.asarray(velocity_fn(x, tau_k), dtype=np.float64)
            x_mid = x + 0.5 * dt * v1
            v_mid = np.asarray(velocity_fn(x_mid, tau_k + 0.5 * dt), dtype=np.float64)
            x = x + dt * v_mid
            evals += 2
        traj[k + 1] = x

    return {
        "trajectory": traj,
        "endpoint": traj[-1],
        "n_steps": n_steps,
        "base_nfe": evals,
        "total_nfe": evals * cfg_factor,
    }


# ---------------------------------------------------------------------------
# 2. Classifier-Free Guidance (CFG), Multi-Condition CFG & Overshoot Probe
# ---------------------------------------------------------------------------

def cfg_guided_velocity(
    v_cond: np.ndarray,
    v_uncond: np.ndarray,
    w_cfg: float,
) -> np.ndarray:
    """[Exact Algorithm] Global textbook CFG convention (Ch 06 §6.2.3, Eq. 6-15; N5):
      v_tilde = (1 - w_cfg) * v_uncond + w_cfg * v_cond
              = v_uncond + w_cfg * (v_cond - v_uncond).
    w_cfg = 0 -> unconditional; w_cfg = 1 -> standard conditional; w_cfg > 1 -> extrapolate.
    """
    vc = np.asarray(v_cond, dtype=np.float64)
    vu = np.asarray(v_uncond, dtype=np.float64)
    if vc.shape != vu.shape:
        raise ValueError("v_cond and v_uncond must have identical shape")
    return vu + float(w_cfg) * (vc - vu)


def multi_condition_cfg_velocity(
    v_uncond: np.ndarray,
    v_txt_only: np.ndarray,
    v_txt_spk: np.ndarray,
    w_txt: float,
    w_spk: float,
) -> np.ndarray:
    """[Exact Algorithm] MegaTTS 3 (arXiv:2502.18924) factorized multi-condition CFG velocity.

    Textbook anchor: Ch 06 §6.2.3, Eq. (6-16) (E06-08).
      v_tilde = v(0,0) + w_txt * (v(c_txt, 0) - v(0,0))
                       + w_spk * (v(c_txt, c_spk) - v(c_txt, 0)).
    """
    v0 = np.asarray(v_uncond, dtype=np.float64)
    vt = np.asarray(v_txt_only, dtype=np.float64)
    vts = np.asarray(v_txt_spk, dtype=np.float64)
    if not (v0.shape == vt.shape == vts.shape):
        raise ValueError("all velocity arrays must share identical shape")
    return v0 + float(w_txt) * (vt - v0) + float(w_spk) * (vts - vt)


def cfg_overshoot_probe(
    x0: np.ndarray,
    target_mean: np.ndarray,
    uncond_means: np.ndarray,
    w_values: Sequence[float],
    *,
    n_steps: int = 16,
    target_std: float = 0.22,
    cond_blur: float = 0.35,
    clip_radius: float = 1.65,
    method: str = "midpoint",
) -> list[dict]:
    """[Mechanistic Toy] Sweep w_cfg on a 2D formant GMM OT-CFM problem to quantify under-guidance,
    sweet-spot convergence, and high-w overshoot / spectral clipping distortion.

    Textbook anchor: Ch 06 §6.2.3, Eq. (6-15) (E06-08).
    Models realistic conditional ambiguity: conditional distribution places
    (1 - cond_blur) mass on the sharp target formant `target_mean` and
    `cond_blur` mass on the unconditional multi-vowel prior `uncond_means`.
    Consequently:
      - w_cfg = 0: drifts to unconditional vowel mixture (no lexical control)
      - w_cfg = 1: under-guided (pulled partway toward unconditional blur)
      - w_cfg ~ 2.5-3.0: cancels blur and lands sharply on target_mean
      - w_cfg = 8.0: over-extrapolates past target_mean into clipping saturation.
    """
    if not (0.0 <= cond_blur < 1.0):
        raise ValueError("cond_blur must lie in [0, 1)")
    x0_arr = np.asarray(x0, dtype=np.float64)
    tgt = np.asarray(target_mean, dtype=np.float64)
    u_means = np.asarray(uncond_means, dtype=np.float64)
    grid = sway_sampling_grid(n_steps, sway_coef=-1.0)

    cond_means = np.vstack([tgt[None, :], u_means])
    u_count = u_means.shape[0]
    cond_weights = np.concatenate(
        [[1.0 - cond_blur], np.full(u_count, cond_blur / u_count, dtype=np.float64)]
    )

    results: list[dict] = []
    for w in w_values:
        w_f = float(w)

        def _vel(x: np.ndarray, tau: float) -> np.ndarray:
            v_c = marginal_gmm_ot_velocity(
                x, tau, cond_means, weights=cond_weights, target_std=target_std
            )
            v_u = marginal_gmm_ot_velocity(x, tau, u_means, target_std=target_std)
            return cfg_guided_velocity(v_c, v_u, w_f)

        ode = integrate_ode_trajectory(_vel, x0_arr, grid, method=method, cfg_factor=2)
        end = ode["endpoint"]
        traj = ode["trajectory"]

        dist_to_target = float(np.linalg.norm(end - tgt))
        end_norm = float(np.linalg.norm(end))
        tgt_norm = float(np.linalg.norm(tgt)) + 1e-12
        radial_overshoot = max(0.0, end_norm - tgt_norm)
        energy_ratio_db = 20.0 * math.log10(max(end_norm, 1e-12) / tgt_norm)

        radii = np.linalg.norm(traj, axis=-1)
        clip_fraction = float(np.mean(radii > clip_radius))
        peak_radius = float(np.max(radii))

        results.append(
            {
                "w_cfg": w_f,
                "endpoint": end,
                "trajectory": traj,
                "dist_to_target": dist_to_target,
                "radial_overshoot": radial_overshoot,
                "energy_ratio_db": float(energy_ratio_db),
                "peak_radius": peak_radius,
                "clip_fraction": clip_fraction,
                "total_nfe": ode["total_nfe"],
            }
        )
    return results


def maskgct_iterative_unmask_schedule(
    seq_len: int,
    n_rounds: int = 8,
    *,
    schedule: str = "cosine",
) -> dict:
    """[Exact Algorithm] Conceptual MaskGCT (arXiv:2409.00750) parallel mask-and-predict unmasking schedule.

    Textbook anchor: Ch 06 §6.2.4 (E06-09).
    At round r = 1..R, remaining masked fraction follows:
      cosine:  gamma(r/R) = cos(pi * r / (2 * R))
      linear:  gamma(r/R) = 1 - r / R
    (Full discrete diffusion score/ELBO theory is covered in Chapter 16.)
    """
    if seq_len < 1 or n_rounds < 1:
        raise ValueError("seq_len and n_rounds must be >= 1")
    if schedule not in ("cosine", "linear"):
        raise ValueError("schedule must be 'cosine' or 'linear'")

    masked_counts: list[int] = [seq_len]
    unmasked_per_round: list[int] = []
    for r in range(1, n_rounds + 1):
        frac = r / n_rounds
        gamma = math.cos(0.5 * math.pi * frac) if schedule == "cosine" else (1.0 - frac)
        remain = 0 if r == n_rounds else int(round(seq_len * max(0.0, gamma)))
        remain = min(remain, masked_counts[-1])
        unmasked_per_round.append(masked_counts[-1] - remain)
        masked_counts.append(remain)

    return {
        "schedule": schedule,
        "seq_len": seq_len,
        "n_rounds": n_rounds,
        "masked_counts": masked_counts,
        "unmasked_per_round": unmasked_per_round,
        "final_masked": masked_counts[-1],
    }


# ---------------------------------------------------------------------------
# 3. Pre-TTS Text Hygiene Sanitizer, forbidden_tokens Mask & Polyphone G2P
# ---------------------------------------------------------------------------

_FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n.*?```", re.S)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_URL_RE = re.compile(r"https?://(?:www\.)?([A-Za-z0-9.-]+)(?:/[^\s\)\]]*)?")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_DATE_ISO_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_USD_RE = re.compile(r"\$([0-9][0-9,]*(?:\.[0-9]+)?)")
_CNY_RE = re.compile(r"¥([0-9][0-9,]*(?:\.[0-9]+)?)")
_PCT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)%")
_VER_RE = re.compile(r"\bv(\d+)\.(\d+)\b", re.I)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.M)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.M)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$", re.M)
_NON_SPEAKABLE_RE = re.compile(r"[`#*_~|\[\]{}<>\\^]")

_ZH_DIGITS = "零一二三四五六七八九"


def _int_to_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_zh(-n)
    units = [("", 1), ("十", 10), ("百", 100), ("千", 1000), ("万", 10000)]
    if n >= 10000:
        hi, lo = divmod(n, 10000)
        lo_str = "" if lo == 0 else (("零" if lo < 1000 else "") + _int_to_zh(lo))
        return _int_to_zh(hi) + "万" + lo_str
    parts: list[str] = []
    zero_pending = False
    for unit_char, val in reversed(units[:4]):
        digit, n = divmod(n, val)
        if digit == 0:
            if parts:
                zero_pending = True
        else:
            if zero_pending:
                parts.append("零")
                zero_pending = False
            if not (digit == 1 and unit_char == "十" and not parts):
                parts.append(_ZH_DIGITS[digit])
            parts.append(unit_char)
    return "".join(parts)


def _num_str_to_zh(num_str: str) -> str:
    clean = num_str.replace(",", "")
    if "." in clean:
        ip, fp = clean.split(".", 1)
        fp_zh = "".join(_ZH_DIGITS[int(ch)] for ch in fp)
        return f"{_int_to_zh(int(ip))}点{fp_zh}"
    return _int_to_zh(int(clean))


def sanitize_pre_tts_text(raw_text: str, *, lang: str = "zh") -> dict:
    """[Mechanistic Toy] Sanitize raw LLM written/Markdown output into speakable text for streaming TTS.

    Textbook anchor: Ch 06 §6.3.2 (E06-10).
    Strips fenced code, markdown formatting, table pipes, raw URLs, and expands
    Non-Standard Words (dates, currencies, percentages, versions).
    """
    if lang not in ("zh", "en"):
        raise ValueError("lang must be 'zh' or 'en'")

    raw_non_speakable = len(_NON_SPEAKABLE_RE.findall(raw_text))
    text = raw_text
    counts = {
        "code_blocks": 0,
        "urls": 0,
        "dates": 0,
        "currencies": 0,
        "percentages": 0,
        "versions": 0,
        "markdown_lines": 0,
    }

    # 1. Fenced code blocks -> spoken summary placeholder
    def _rep_code(_m: re.Match) -> str:
        counts["code_blocks"] += 1
        return "（此处省略一段代码）" if lang == "zh" else " (code snippet omitted) "

    text = _FENCED_CODE_RE.sub(_rep_code, text)

    # 2. Markdown table separator rows -> drop
    text, n_sep = _TABLE_SEP_RE.subn("", text)
    counts["markdown_lines"] += n_sep

    # 3. Markdown links [label](url) -> keep spoken label
    def _rep_mdlink(m: re.Match) -> str:
        counts["urls"] += 1
        return m.group(1)

    text = _MD_LINK_RE.sub(_rep_mdlink, text)

    # 4. Bare URLs -> verbalized domain
    def _rep_url(m: re.Match) -> str:
        counts["urls"] += 1
        dom = m.group(1).replace(".", "点" if lang == "zh" else " dot ")
        return f"网站 {dom}" if lang == "zh" else f"website {dom}"

    text = _URL_RE.sub(_rep_url, text)

    # 5. ISO dates YYYY-MM-DD
    def _rep_date(m: re.Match) -> str:
        counts["dates"] += 1
        y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
        if lang == "zh":
            y_zh = "".join(_ZH_DIGITS[int(ch)] for ch in y)
            return f"{y_zh}年{_int_to_zh(mo)}月{_int_to_zh(d)}日"
        return f"{y} month {mo} day {d}"

    text = _DATE_ISO_RE.sub(_rep_date, text)

    # 6. Currencies ($ and ¥)
    def _rep_usd(m: re.Match) -> str:
        counts["currencies"] += 1
        return (f"{_num_str_to_zh(m.group(1))}美元" if lang == "zh"
                else f"{m.group(1).replace(',', '')} dollars")

    def _rep_cny(m: re.Match) -> str:
        counts["currencies"] += 1
        return (f"{_num_str_to_zh(m.group(1))}元" if lang == "zh"
                else f"{m.group(1).replace(',', '')} yuan")

    text = _USD_RE.sub(_rep_usd, text)
    text = _CNY_RE.sub(_rep_cny, text)

    # 7. Percentages & version strings
    def _rep_pct(m: re.Match) -> str:
        counts["percentages"] += 1
        return (f"百分之{_num_str_to_zh(m.group(1))}" if lang == "zh"
                else f"{m.group(1)} percent")

    def _rep_ver(m: re.Match) -> str:
        counts["versions"] += 1
        return (f"第{_int_to_zh(int(m.group(1)))}点{_int_to_zh(int(m.group(2)))}版"
                if lang == "zh" else f"version {m.group(1)} point {m.group(2)}")

    text = _PCT_RE.sub(_rep_pct, text)
    text = _VER_RE.sub(_rep_ver, text)

    # 8. Inline code, headings, bullets, bold/italic/pipes
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text, n_h = _HEADING_RE.subn("", text)
    text, n_b = _BULLET_RE.subn("", text)
    counts["markdown_lines"] += n_h + n_b
    text = text.replace("|", "，" if lang == "zh" else ", ")
    text = _NON_SPEAKABLE_RE.sub("", text)

    # Collapse whitespace into clean pauses
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    joiner = "。" if lang == "zh" else ". "
    spoken = ""
    for ln in lines:
        if spoken and spoken[-1] not in "。！？.!?，,":
            spoken += joiner
        spoken += ln
    spoken = re.sub(r"[ \t]{2,}", " ", spoken).strip()
    residual_non_speakable = len(_NON_SPEAKABLE_RE.findall(spoken))

    return {
        "spoken_text": spoken,
        "counts": counts,
        "raw_non_speakable_glyphs": raw_non_speakable,
        "residual_non_speakable_glyphs": residual_non_speakable,
        "glyph_reduction_ratio": (
            1.0 - residual_non_speakable / raw_non_speakable if raw_non_speakable > 0 else 1.0
        ),
    }


def apply_forbidden_tokens_mask(
    logits: np.ndarray,
    forbidden_ids: Sequence[int],
    *,
    temperature: float = 1.0,
) -> dict:
    """[Exact Algorithm] Decoding-time forbidden_tokens logits processor (MiniCPM-o 4.5 / vLLM pattern).

    Textbook anchor: Ch 06 §6.3.3, Eq. (6-17) (E06-11).
    Sets logits[k] = -inf for every k in forbidden_ids before softmax, proving:
      P_masked(k) = 0                         for k in forbidden_ids
      P_masked(k) = P_raw(k) / (1 - P_forbid) for k not in forbidden_ids.
    """
    z = np.asarray(logits, dtype=np.float64)  # (V,) unnormalized decoding logits
    if z.ndim != 1 or z.size < 2 or not np.all(np.isfinite(z)):
        raise ValueError("logits must be a finite 1D vector of length >= 2")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and strictly positive")

    forbid_set = set(int(i) for i in forbidden_ids)
    for idx in forbid_set:
        if not (0 <= idx < z.size):
            raise ValueError(f"forbidden token id {idx} out of bounds [0, {z.size})")
    if len(forbid_set) >= z.size:
        raise ValueError("cannot mask all vocabulary tokens to -inf")

    # Subtract max BEFORE dividing by temperature to prevent overflow/NaN at tiny temperature
    raw_max = float(np.max(z))
    with np.errstate(over="ignore", under="ignore"):
        raw_shift = (z - raw_max) / temperature
        raw_exp = np.exp(raw_shift)
    raw_sum = float(np.sum(raw_exp))
    probs_raw = raw_exp / raw_sum
    log_p_raw = raw_shift - math.log(raw_sum)
    forbid_mass = float(sum(probs_raw[i] for i in forbid_set))

    masked_logits = z.copy()
    for idx in forbid_set:
        masked_logits[idx] = -np.inf

    allowed = np.isfinite(masked_logits)
    m_max = float(np.max(masked_logits[allowed]))
    with np.errstate(over="ignore", under="ignore"):
        m_shift = np.where(
            allowed,
            (np.where(allowed, masked_logits, m_max) - m_max) / temperature,
            -np.inf,
        )
        m_exp = np.where(allowed, np.exp(m_shift), 0.0)
    probs_masked = m_exp / float(np.sum(m_exp))

    # Closed-form renormalization verification in log space (avoids 1 - forbid_mass
    # cancellation and raw probability underflow when forbidden logits dominate)
    log_p_allowed = log_p_raw[allowed]
    if np.any(np.isfinite(log_p_allowed)):
        la_max = float(np.max(log_p_allowed))
        with np.errstate(over="ignore", under="ignore"):
            la_exp = np.exp(log_p_allowed - la_max)
        log_allowed_mass = la_max + math.log(float(np.sum(la_exp)))
        expected_allowed = np.exp(log_p_allowed - log_allowed_mass)
    else:
        expected_allowed = probs_masked[allowed]
    renorm_err = float(np.max(np.abs(probs_masked[allowed] - expected_allowed)))
    forbid_leak = float(sum(probs_masked[i] for i in forbid_set))

    return {
        "masked_logits": masked_logits,
        "probs_raw": probs_raw,
        "probs_masked": probs_masked,
        "forbidden_mass_before": forbid_mass,
        "forbidden_mass_after": forbid_leak,
        "renorm_identity_err": renorm_err,
    }


# Compact curated Mandarin polyphone lexicon (rule disambiguator + g2pW candidate mask)
POLYPHONE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "行": ("xíng", "háng"),
    "长": ("cháng", "zhǎng"),
    "重": ("zhòng", "chóng"),
    "乐": ("lè", "yuè"),
    "数": ("shù", "shǔ"),
    "还": ("hái", "huán"),
    "为": ("wéi", "wèi"),
    "发": ("fā", "fà"),
}

_POLYPHONE_WORD_RULES: dict[str, dict[str, str]] = {
    "行": {
        "银行": "háng", "行业": "háng", "同行": "háng", "排行": "háng", "行列": "háng",
        "行数": "háng", "一行": "háng", "发行": "xíng", "行为": "xíng", "执行": "xíng",
        "行走": "xíng", "并行": "xíng", "运行": "xíng", "可行": "xíng",
    },
    "长": {
        "校长": "zhǎng", "成长": "zhǎng", "增长": "zhǎng", "部长": "zhǎng", "院长": "zhǎng",
        "长度": "cháng", "长远": "cháng", "漫长": "cháng", "长文": "cháng", "时长": "cháng",
    },
    "重": {
        "重复": "chóng", "重新": "chóng", "重建": "chóng", "重叠": "chóng", "重采样": "chóng",
        "重要": "zhòng", "权重": "zhòng", "严重": "zhòng", "重点": "zhòng", "加重": "zhòng",
    },
    "乐": {
        "音乐": "yuè", "乐器": "yuè", "乐队": "yuè", "乐曲": "yuè", "配乐": "yuè",
        "快乐": "lè", "乐观": "lè", "娱乐": "lè", "欢乐": "lè",
    },
    "数": {
        "数一数": "shǔ", "数数": "shǔ", "数不清": "shǔ",
        "数据": "shù", "数字": "shù", "参数": "shù", "函数": "shù", "对数": "shù",
    },
    "还": {
        "归还": "huán", "还原": "huán", "偿还": "huán", "退还": "huán",
        "还是": "hái", "还有": "hái", "还要": "hái", "还能": "hái",
    },
    "为": {
        "因为": "wèi", "为了": "wèi", "为何": "wèi",
        "作为": "wéi", "成为": "wéi", "认为": "wéi", "行为": "wéi",
    },
    "发": {
        "头发": "fà", "白发": "fà", "理发": "fà", "毛发": "fà",
        "发声": "fā", "发布": "fā", "开发": "fā", "发送": "fā",
    },
}

_INLINE_PINYIN_RE = re.compile(r"([\u4e00-\u9fff])\[([a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ1-5]+)\]")


def disambiguate_mandarin_polyphones(text: str) -> dict:
    """[Mechanistic Toy] Resolve Mandarin polyphones using context lexicon rules plus deterministic
    inline Pinyin inpainting overrides (e.g., '这个行[háng]业' or '重[zhòng]庆').

    Textbook anchor: Ch 06 §6.3.2–§6.3.3 (E06-12, E06-13).
    Supports CosyVoice 3 / IndexTTS hybrid grapheme + inline Pinyin override syntax.
    """
    overrides: dict[int, str] = {}
    clean_chars: list[str] = []
    pos = 0
    while pos < len(text):
        m = _INLINE_PINYIN_RE.match(text, pos)
        if m:
            idx = len(clean_chars)
            clean_chars.append(m.group(1))
            overrides[idx] = m.group(2)
            pos = m.end()
        else:
            clean_chars.append(text[pos])
            pos += 1
    clean_text = "".join(clean_chars)

    resolved: list[dict] = []
    for idx, ch in enumerate(clean_text):
        if idx in overrides:
            resolved.append(
                {
                    "index": idx,
                    "char": ch,
                    "pinyin": overrides[idx],
                    "source": "inline_override",
                    "matched_word": None,
                }
            )
            continue
        if ch not in POLYPHONE_CANDIDATES:
            continue

        rules = _POLYPHONE_WORD_RULES.get(ch, {})
        matched_word: str | None = None
        chosen = POLYPHONE_CANDIDATES[ch][0]  # default reading
        # Longest-window contextual match around idx (up to 3-char words)
        for span_len in (3, 2):
            for start in range(max(0, idx - span_len + 1), min(len(clean_text) - span_len + 1, idx + 1)):
                cand_word = clean_text[start : start + span_len]
                if cand_word in rules:
                    chosen = rules[cand_word]
                    matched_word = cand_word
                    break
            if matched_word is not None:
                break

        resolved.append(
            {
                "index": idx,
                "char": ch,
                "pinyin": chosen,
                "source": "context_rule" if matched_word else "default_prior",
                "matched_word": matched_word,
            }
        )

    return {
        "clean_text": clean_text,
        "resolved": resolved,
        "n_polyphones": len(resolved),
        "n_overrides": sum(1 for r in resolved if r["source"] == "inline_override"),
    }


def g2pw_candidate_weighted_softmax(
    logits: np.ndarray,
    candidate_mask: np.ndarray,
    prior_weights: np.ndarray | None = None,
) -> dict:
    """[Exact Algorithm] g2pW (arXiv:2203.10430) conditional weighted softmax over valid readings.

    Textbook anchor: Ch 06 §6.3.3, Eq. (6-18) (E06-12).
    Restricts probability mass strictly to valid candidate pronunciations of the
    target grapheme (`candidate_mask == 1`), assigning exact zero probability to
    all invalid phonemes outside that character's pronunciation set.
    """
    z = np.asarray(logits, dtype=np.float64)   # (V_phon,) global phoneme logits
    mask = np.asarray(candidate_mask, dtype=bool)  # (V_phon,) valid-reading mask for grapheme c_i
    if z.ndim != 1 or mask.shape != z.shape or not np.any(mask) or not np.all(np.isfinite(z)):
        raise ValueError("logits and candidate_mask must be matching finite 1D arrays with >=1 True")
    if prior_weights is None:
        w = np.ones_like(z)
    else:
        w = np.asarray(prior_weights, dtype=np.float64)
        if w.shape != z.shape or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("prior_weights must match logits and be finite non-negative")

    # Unconstrained softmax (baseline that can hallucinate impossible readings)
    z_shift = z - float(np.max(z))
    p_unconstrained = np.exp(z_shift) / float(np.sum(np.exp(z_shift)))

    # Candidate-masked weighted softmax (g2pW eq.): ignore w == 0 candidates in m_max shift
    active = mask & (w > 0.0)
    if not np.any(active):
        raise ValueError("positive weight required on at least one valid candidate")
    log_terms = np.where(active, z + np.log(np.where(active, w, 1.0)), -np.inf)
    m_max = float(np.max(log_terms[active]))
    numer = np.where(active, np.exp(np.where(active, log_terms - m_max, 0.0)), 0.0)
    denom = float(np.sum(numer))
    p_g2pw = numer / denom

    return {
        "probs_unconstrained": p_unconstrained,
        "probs_g2pw": p_g2pw,
        "pred_unconstrained": int(np.argmax(p_unconstrained)),
        "pred_g2pw": int(np.argmax(p_g2pw)),
        "invalid_mass_unconstrained": float(np.sum(p_unconstrained[~mask])),
        "invalid_mass_g2pw": float(np.sum(p_g2pw[~mask])),
    }
