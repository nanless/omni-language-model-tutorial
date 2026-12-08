"""Pure-NumPy zero-GPU algorithmic core for Chapter 15:
Tokenizer-Free Continuous Latent Audio LMs & Absorbing-Mask Discrete Diffusion LMs.

Covers:
  1. Continuous latent AR NLL (diagonal / isotropic Gaussian) & MELLE Spectrogram Flux Loss
  2. Exposure-bias drift vs. sigma-VAE fixed-variance noise injection & Lyapunov stability
  3. Microsoft VibeVoice 7.5 Hz stride chain & 90-minute 64k context horizon arithmetic
  4. Kyutai CALM / Pocket-TTS Lagrangian Self-Distillation (LSD) 1-step flow map vs. CFM
  5. OpenBMB VoxCPM2 asymmetric 16 kHz -> 48 kHz AudioVAE V2 & semi-discrete FSQ calculator
  6. Absorbing-mask discrete diffusion schedules (linear / cosine), forward corruption,
     continuous-time ELBO exactness check, parallel confidence/entropy unmasking & editing
  7. Block Diffusion streaming KV cache & TTFA vs. full-sequence diffusion and pure AR
  8. VRPO (Variance-Reduced Preference Optimization) DPO-ELBO loss, exact analytical
     gradients, optimal budget allocation (n_mask=1) & antithetic variance reduction
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# 1. Discrete VQ ceiling vs. Continuous AR Gaussian NLL & MELLE Flux Loss
# ---------------------------------------------------------------------------


def discrete_vs_continuous_capacity_budget(
    sample_rate: int = 24000,
    frame_rate_hz: float = 12.5,
    n_codebooks: int = 8,
    codebook_size: int = 2048,
    cont_latent_dim: int = 32,
    latent_snr_db: float = 20.0,
    duration_s: float = 10.0,
) -> dict[str, float | int]:
    """Compare discrete multi-codebook RVQ bitrate/delay overhead against a
    continuous Gaussian latent stream at the same frame rate.
    """
    if sample_rate <= 0 or frame_rate_hz <= 0.0:
        raise ValueError("sample_rate and frame_rate_hz must be positive")
    if n_codebooks < 1 or codebook_size < 2 or cont_latent_dim < 1:
        raise ValueError("invalid codebook or latent dimension")

    n_frames = int(round(duration_s * frame_rate_hz))
    bits_per_code = math.log2(codebook_size)
    discrete_bits_per_frame = n_codebooks * bits_per_code
    discrete_bitrate_bps = frame_rate_hz * discrete_bits_per_frame
    # Delay-pattern latency overhead: (Q - 1) extra frame steps
    delay_pattern_extra_steps = n_codebooks - 1
    delay_pattern_lag_ms = delay_pattern_extra_steps * (1000.0 / frame_rate_hz)
    # Flattened sequence length vs. continuous 1-vector-per-frame sequence length
    flattened_tokens = n_frames * n_codebooks
    # Shannon Gaussian channel capacity per continuous latent frame:
    # (D / 2) * log2(1 + SNR_linear)
    snr_linear = 10.0 ** (latent_snr_db / 10.0)
    cont_bits_per_frame = 0.5 * cont_latent_dim * math.log2(1.0 + snr_linear)
    cont_capacity_bps = frame_rate_hz * cont_bits_per_frame
    return {
        "compression_ratio": sample_rate / frame_rate_hz,
        "n_frames": n_frames,
        "discrete_bits_per_frame": discrete_bits_per_frame,
        "discrete_bitrate_bps": discrete_bitrate_bps,
        "delay_pattern_extra_steps": delay_pattern_extra_steps,
        "delay_pattern_lag_ms": delay_pattern_lag_ms,
        "flattened_token_count": flattened_tokens,
        "continuous_frame_count": n_frames,
        "continuous_bits_per_frame": cont_bits_per_frame,
        "continuous_capacity_bps": cont_capacity_bps,
        "capacity_ratio_cont_to_disc": cont_capacity_bps / discrete_bitrate_bps,
    }


def gaussian_ar_nll_and_kl(
    z_target: np.ndarray,
    mu: np.ndarray,
    log_var: np.ndarray,
    prior_std: float = 1.0,
) -> dict[str, float | np.ndarray]:
    """Exact diagonal Gaussian AR negative log-likelihood and prior KL divergence.

    Inputs have shape (..., D). When log_var is constant across dimensions, this
    reduces identically to isotropic Gaussian NLL:
        0.5 * D * ln(2*pi*sigma^2) + ||z - mu||_2^2 / (2*sigma^2).
    """
    z_t = np.asarray(z_target, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    lv = np.asarray(log_var, dtype=np.float64)
    if z_t.shape != m.shape or z_t.shape != lv.shape:
        raise ValueError("z_target, mu, and log_var must share identical shapes")
    if prior_std <= 0.0:
        raise ValueError("prior_std must be positive")

    var = np.exp(lv)
    nll_elem = 0.5 * (math.log(2.0 * math.pi) + lv + ((z_t - m) ** 2) / var)
    nll_per_frame = np.sum(nll_elem, axis=-1)

    prior_var = prior_std * prior_std
    log_prior_var = math.log(prior_var)
    kl_elem = 0.5 * (log_prior_var - lv + (var + m * m) / prior_var - 1.0)
    kl_per_frame = np.sum(kl_elem, axis=-1)

    return {
        "nll_per_frame": nll_per_frame,
        "mean_nll": float(np.mean(nll_per_frame)),
        "kl_per_frame": kl_per_frame,
        "mean_kl": float(np.mean(kl_per_frame)),
        "mse": float(np.mean((z_t - m) ** 2)),
    }


def melle_composite_loss(
    y_gt: np.ndarray,
    y_pre: np.ndarray,
    y_post: np.ndarray,
    mu: np.ndarray,
    log_var: np.ndarray,
    *,
    stop_logits: np.ndarray | None = None,
    stop_targets: np.ndarray | None = None,
    lam_kl: float = 0.01,
    lam_flux: float = 0.5,
) -> dict[str, float]:
    """Compute MELLE (arXiv:2407.08551) composite training objective:
        L = L_reg + lam_kl * L_KL + lam_flux * L_flux + L_stop
    where L_flux = -mean_{t>=1} ||y_pre[t] - y_gt[t-1]||_1 penalizes frame stagnation
    (copying previous ground-truth frame y_gt[t-1]).
    """
    gt = np.asarray(y_gt, dtype=np.float64)
    pre = np.asarray(y_pre, dtype=np.float64)
    post = np.asarray(y_post, dtype=np.float64)
    if gt.ndim != 2 or pre.shape != gt.shape or post.shape != gt.shape:
        raise ValueError("y_gt, y_pre, and y_post must share 2D shape (T, D)")
    if gt.shape[0] < 2:
        raise ValueError("sequence length T must be >= 2 for spectrogram flux loss")

    l1_reg = float(np.mean(np.sum(np.abs(post - gt), axis=-1)))
    l2_reg = float(np.mean(np.sum((post - gt) ** 2, axis=-1)))
    l_reg = l1_reg + l2_reg

    gauss = gaussian_ar_nll_and_kl(gt, mu, log_var, prior_std=1.0)
    l_kl = float(gauss["mean_kl"])

    # MELLE Spectrogram Flux Loss: -mean_{t=1..T-1} ||gamma_t - y_{t-1}^{gt}||_1
    flux_diffs = np.sum(np.abs(pre[1:] - gt[:-1]), axis=-1)
    l_flux = -float(np.mean(flux_diffs))
    if l_flux == 0.0:
        l_flux = 0.0

    l_stop = 0.0
    if stop_logits is not None and stop_targets is not None:
        sl = np.asarray(stop_logits, dtype=np.float64)
        st = np.asarray(stop_targets, dtype=np.float64)
        # Numerically stable binary cross-entropy: max(x, 0) - x*y + log(1 + exp(-|x|))
        bce = np.maximum(sl, 0.0) - sl * st + np.log1p(np.exp(-np.abs(sl)))
        l_stop = float(np.mean(bce))

    total = l_reg + lam_kl * l_kl + lam_flux * l_flux + l_stop
    return {
        "l_reg": l_reg,
        "l1_reg": l1_reg,
        "l2_reg": l2_reg,
        "l_kl": l_kl,
        "l_flux": l_flux,
        "l_stop": l_stop,
        "total_loss": total,
    }


# ---------------------------------------------------------------------------
# 2. sigma-VAE Fixed-Variance Noise Injection, Exposure-Bias Stability & VibeVoice
# ---------------------------------------------------------------------------


def sigma_vae_encode(
    mu_clean: np.ndarray,
    c_sigma: float,
    rng: np.random.Generator,
    *,
    per_frame_random_scale: bool = True,
) -> dict[str, np.ndarray | float]:
    """VibeVoice / LatentLM sigma-VAE encoding:
        sigma ~ |N(0, C_sigma^2)| (or constant C_sigma), z_t = mu_t + sigma * eps.
    Prevents encoder variance collapse (sigma_phi -> 0) and builds an explicit noise
    margin around the acoustic latent manifold.
    """
    mu = np.asarray(mu_clean, dtype=np.float64)
    if c_sigma < 0.0:
        raise ValueError("c_sigma must be non-negative")
    eps = rng.standard_normal(mu.shape)
    if per_frame_random_scale:
        scale_shape = (*mu.shape[:-1], 1) if mu.ndim >= 2 else mu.shape
        sigma = np.abs(rng.normal(0.0, c_sigma, size=scale_shape))
    else:
        sigma = np.full((*mu.shape[:-1], 1) if mu.ndim >= 2 else mu.shape, c_sigma, dtype=np.float64)
    z_noisy = mu + sigma * eps

    sig_var = float(np.var(mu))
    noise_var = float(np.mean((z_noisy - mu) ** 2))
    snr = sig_var / max(noise_var, 1e-12)
    # Gaussian channel capacity per dimension in bits: 0.5 * log2(1 + SNR)
    cap_bits_per_dim = 0.5 * math.log2(1.0 + snr) if noise_var > 0.0 else float("inf")
    return {
        "z_noisy": z_noisy,
        "sigma": sigma,
        "signal_var": sig_var,
        "noise_var": noise_var,
        "latent_snr_db": 10.0 * math.log10(max(snr, 1e-12)),
        "capacity_bits_per_dim": cap_bits_per_dim,
    }


def continuous_ar_exposure_bias_rollout(
    z_true: np.ndarray,
    *,
    transition_a: float = 0.96,
    feedback_gain: float = 0.08,
    sigma_train_inj: float = 0.0,
    step_noise_std: float = 0.035,
    n_trials: int = 32,
    seed: int = 1503,
) -> dict[str, np.ndarray | float | bool]:
    """Simulate open-loop continuous AR rollout error dynamics with vs. without
    sigma-VAE training noise injection.

    True latent trajectory satisfies z_{t+1} = a * z_t + u_t with signal variance sigma_z^2.
    Under teacher forcing without noise injection (sigma_train_inj = 0), small off-manifold
    deviations trigger an unregularized positive feedback gain eta, giving closed-loop error
    multiplier lambda_cl = a + eta (> 1 -> exponential exposure-bias blowup).

    Training with sigma-VAE noise variance sigma_inj^2 induces Wiener / ridge shrinkage
    factor gamma = sigma_z^2 / (sigma_z^2 + sigma_inj^2), contracting the closed-loop
    error eigenvalue to lambda_cl = gamma * (a + eta) while introducing bounded single-step
    shrinkage bias (1 - gamma) * a * z_t.
    """
    zt = np.asarray(z_true, dtype=np.float64)
    if zt.ndim != 2 or zt.shape[0] < 4:
        raise ValueError("z_true must be 2D (T, D) with T >= 4")
    if sigma_train_inj < 0.0:
        raise ValueError("sigma_train_inj must be non-negative")

    t_steps, dim = zt.shape
    sigma_z2 = float(np.mean(zt ** 2)) + 1e-12
    shrink_gamma = sigma_z2 / (sigma_z2 + sigma_train_inj * sigma_train_inj)
    lambda_cl = shrink_gamma * (transition_a + feedback_gain)
    # Analytical Lyapunov stability boundary: lambda_cl < 1
    crit_sigma = math.sqrt(sigma_z2 * max(transition_a + feedback_gain - 1.0, 0.0))

    # True innovations u_t = z_{t+1} - a * z_t
    u_true = zt[1:] - transition_a * zt[:-1]
    rng = np.random.default_rng(seed)

    rollouts = np.zeros((n_trials, t_steps, dim), dtype=np.float64)
    rollouts[:, 0, :] = zt[0]
    for t in range(t_steps - 1):
        err_t = rollouts[:, t, :] - zt[t]
        # Closed-loop predictor: exact shrunk transition on state + true innovation
        # plus bounded per-step prediction noise
        eps_step = rng.normal(0.0, step_noise_std, size=(n_trials, dim))
        pred_next = (
            zt[t + 1]
            + lambda_cl * err_t
            - (1.0 - shrink_gamma) * transition_a * zt[t] * 0.15
            + eps_step
        )
        # Soft numerical guard against float overflow in unstable regime
        rollouts[:, t + 1, :] = np.clip(pred_next, -50.0, 50.0)

    errors = rollouts - zt[None, :, :]
    rms_by_step = np.sqrt(np.mean(errors ** 2, axis=(0, 2)))
    # Channel capacity per dim at injected training noise (for posterior-collapse check)
    cap_bits_per_dim = (
        0.5 * math.log2(1.0 + sigma_z2 / (sigma_train_inj ** 2))
        if sigma_train_inj > 0.0
        else float("inf")
    )
    return {
        "lambda_closed_loop": float(lambda_cl),
        "shrink_gamma": float(shrink_gamma),
        "lyapunov_stable": bool(lambda_cl < 1.0),
        "critical_sigma_min": float(crit_sigma),
        "rms_by_step": rms_by_step,
        "early_rms": float(np.mean(rms_by_step[: max(2, t_steps // 6)])),
        "final_rms": float(rms_by_step[-1]),
        "mean_trajectory": np.mean(rollouts, axis=0),
        "sample_trajectory": rollouts[0],
        "capacity_bits_per_dim": float(cap_bits_per_dim),
    }


def vibevoice_stride_and_horizon(
    sample_rate: int = 24000,
    strides: tuple[int, ...] = (8, 5, 5, 4, 2, 2),
    context_tokens: int = 65536,
    text_overhead_fraction: float = 0.20,
) -> dict[str, float | int]:
    """Exact stride-chain arithmetic and 64k context duration horizon for
    Microsoft VibeVoice (arXiv:2508.19205) vs. 12.5 Hz Mimi & 50 Hz EnCodec.
    """
    comp = 1
    for s in strides:
        if s < 1:
            raise ValueError("all stride factors must be >= 1")
        comp *= s
    frame_rate = sample_rate / comp
    frame_ms = 1000.0 / frame_rate
    audio_budget_tokens = int(math.floor(context_tokens * (1.0 - text_overhead_fraction)))
    max_minutes_vibevoice = (audio_budget_tokens / frame_rate) / 60.0
    frames_90min = int(round(90.0 * 60.0 * frame_rate))
    # Comparisons on identical audio token budget
    max_minutes_mimi_12p5hz_1stream = (audio_budget_tokens / 12.5) / 60.0
    max_minutes_encodec_50hz_flat8 = (audio_budget_tokens / (50.0 * 8.0)) / 60.0
    return {
        "compression_ratio": comp,
        "frame_rate_hz": frame_rate,
        "frame_duration_ms": frame_ms,
        "frames_for_90min": frames_90min,
        "audio_budget_tokens_at_64k": audio_budget_tokens,
        "max_minutes_vibevoice_7p5hz": max_minutes_vibevoice,
        "max_minutes_12p5hz_single_stream": max_minutes_mimi_12p5hz_1stream,
        "max_minutes_50hz_8rvq_flat": max_minutes_encodec_50hz_flat8,
    }


# ---------------------------------------------------------------------------
# 3. Kyutai CALM & Pocket-TTS: LSD 1-Step Flow Map vs. Multi-Step CFM
# ---------------------------------------------------------------------------


def _lsd_rotational_flow_map(
    x_src: np.ndarray,
    tau_src: float,
    tau_dst: float,
    z_target: np.ndarray,
    omega: float,
) -> np.ndarray:
    """Exact analytical two-time flow map X_{tau_src, tau_dst}(x_src) for a curved
    harmonic velocity field driving any state along a smooth rotating spiral toward z_target:
        dx/dtau = (z_target - x) / (1 - tau + eps_reg)  -- regularized linear-rotational flow.
    Specifically, let R(theta) be block-2D rotation by angle theta = omega * tau, and
    define the exact invertible trajectory:
        x(tau) = z_target + (1 - tau) * R(omega * tau) (x_0 - z_target)  [Wait: linear radial + swirl!]
    Wait: since R(omega*tau) is orthogonal and (1 - tau) vanishes at tau=1, for tau_src < 1:
        x(tau_dst) = z_target + ((1 - tau_dst)/(1 - tau_src)) * R(omega*(tau_dst - tau_src)) (x_src - z_target)
    satisfies EXACT semigroup property X_{mid,dst}(X_{src,mid}(x)) == X_{src,dst}(x)
    and exact boundary X_{0,1}(eps0) == z_target in ONE step!
    """
    x = np.asarray(x_src, dtype=np.float64)
    z = np.asarray(z_target, dtype=np.float64)
    if x.shape != z.shape or x.ndim != 1 or (x.size % 2 != 0):
        raise ValueError("x_src and z_target must be 1D vectors of even dimension")
    if not (0.0 <= tau_src < 1.0) or not (0.0 <= tau_dst <= 1.0):
        raise ValueError("require 0 <= tau_src < 1 and 0 <= tau_dst <= 1")

    ratio = (1.0 - tau_dst) / (1.0 - tau_src)
    dtheta = omega * (tau_dst - tau_src)
    c, s = math.cos(dtheta), math.sin(dtheta)
    diff = x - z
    rot = np.empty_like(diff)
    rot[0::2] = c * diff[0::2] - s * diff[1::2]
    rot[1::2] = s * diff[0::2] + c * diff[1::2]
    return z + ratio * rot


def _lsd_instantaneous_velocity(
    x_tau: np.ndarray,
    tau: float,
    z_target: np.ndarray,
    omega: float,
) -> np.ndarray:
    """Exact instantaneous Lagrangian drift b_tau(x_tau) = d/dtau X_{0,tau}(x_0)
    corresponding to _lsd_rotational_flow_map.
    Differentiating x(tau) = z + (1 - tau) R(omega * tau)(x_0 - z):
        b_tau(x) = -(x - z) / (1 - tau) + omega * J (x - z),
    where J rotates each 2D pair by +90 deg: (u, v) -> (-v, u).
    For tau very close to 1, we clip denominator cleanly for ODE integration.
    """
    diff = x_tau - z_target
    denom = max(1.0 - tau, 1e-12)
    j_diff = np.empty_like(diff)
    j_diff[0::2] = -diff[1::2]
    j_diff[1::2] = diff[0::2]
    return (-diff / denom) + omega * j_diff


def lsd_flow_map_vs_cfm(
    z_target: np.ndarray,
    eps0: np.ndarray,
    *,
    omega: float = 2.4,
    cfm_steps: tuple[int, ...] = (1, 2, 4, 8, 16),
    temp_scale: float = 0.7,
    cfg_weight: float = 2.0,
) -> dict:
    """Compare Kyutai CALM / LSD (arXiv:2505.18825, arXiv:2509.06926) 1-step flow map
    against multi-step CFM Euler and Midpoint ODE solvers on a curved flow trajectory.
    """
    z = np.asarray(z_target, dtype=np.float64)
    e0 = np.asarray(eps0, dtype=np.float64)
    if z.shape != e0.shape or z.ndim != 1 or z.size % 2 != 0:
        raise ValueError("z_target and eps0 must be 1D even-dimensional vectors")

    # 1. Exact 1-step LSD flow-map jump from tau_src=0 to tau_dst=1
    z_lsd_1step = _lsd_rotational_flow_map(e0, 0.0, 1.0, z, omega)
    lsd_1step_err = float(np.linalg.norm(z_lsd_1step - z))

    # 2. Semigroup self-consistency check: X_{0, 0.8}(e0) == X_{0.35, 0.8}(X_{0, 0.35}(e0))
    x_direct = _lsd_rotational_flow_map(e0, 0.0, 0.8, z, omega)
    x_mid = _lsd_rotational_flow_map(e0, 0.0, 0.35, z, omega)
    x_composed = _lsd_rotational_flow_map(x_mid, 0.35, 0.8, z, omega)
    semigroup_err = float(np.linalg.norm(x_direct - x_composed))

    # 3. Lagrangian PDE residual: || d/dtau_dst X_{0, tau}(e0) - b_tau(X_{0, tau}(e0)) ||
    tau_probe = 0.45
    h_fd = 1e-6
    x_plus = _lsd_rotational_flow_map(e0, 0.0, tau_probe + h_fd, z, omega)
    x_minus = _lsd_rotational_flow_map(e0, 0.0, tau_probe - h_fd, z, omega)
    dx_dtau_num = (x_plus - x_minus) / (2.0 * h_fd)
    x_probe = _lsd_rotational_flow_map(e0, 0.0, tau_probe, z, omega)
    b_probe = _lsd_instantaneous_velocity(x_probe, tau_probe, z, omega)
    lagrangian_pde_err = float(np.linalg.norm(dx_dtau_num - b_probe))

    # 4. Multi-step CFM Euler & Midpoint ODE integration along the curved velocity field
    # Use smooth finite velocity along exact trajectory:
    # dx/dtau = -R(omega*tau)(e0 - z) + omega*(1 - tau)*J*R(omega*tau)(e0 - z)
    def exact_v_along_path(x_cur: np.ndarray, tau: float) -> np.ndarray:
        # Express exact velocity as state-dependent feedback plus swirl so Euler drift shows clearly
        if tau >= 1.0 - 1e-9:
            return np.zeros_like(x_cur)
        return _lsd_instantaneous_velocity(x_cur, tau, z, omega)

    cfm_errors: dict[int, dict[str, float]] = {}
    for n_steps in cfm_steps:
        dt = 1.0 / n_steps
        x_eu = e0.copy()
        x_mp = e0.copy()
        for s in range(n_steps):
            tau_cur = s * dt
            # Euler step
            x_eu = x_eu + dt * exact_v_along_path(x_eu, tau_cur)
            # Midpoint (RK2) step
            k1 = exact_v_along_path(x_mp, tau_cur)
            k2 = exact_v_along_path(x_mp + 0.5 * dt * k1, tau_cur + 0.5 * dt)
            x_mp = x_mp + dt * k2
        cfm_errors[n_steps] = {
            "euler_err": float(np.linalg.norm(x_eu - z)),
            "midpoint_err": float(np.linalg.norm(x_mp - z)),
        }

    # 5. Pocket-TTS Gaussian temperature prior scaling & Latent CFG
    temp_std = math.sqrt(temp_scale)
    e_scaled = temp_std * e0
    # Unconditional target (zero-mean prior) vs conditional target z
    z_uncond = np.zeros_like(z)
    v_uncond = _lsd_instantaneous_velocity(e_scaled, 0.25, z_uncond, omega)
    v_cond = _lsd_instantaneous_velocity(e_scaled, 0.25, z, omega)
    v_cfg = v_uncond + cfg_weight * (v_cond - v_uncond)

    # 6. CPU Real-Time Factor (RTF) budget for Pocket-TTS (12.5 Hz = 80 ms frame)
    # Assume 1-step MLP head takes ~2.0 ms + backbone ~11.0 ms = 13.0 ms/frame (~6.15x RT)
    # vs. 16-step CFG CFM head (32 NFE * 2.0 ms = 64.0 ms + 11.0 ms = 75.0 ms/frame)
    frame_ms = 80.0
    backbone_ms = 11.0
    head_nfe_ms = 2.0
    rtf_lsd_1step = (backbone_ms + 1.0 * head_nfe_ms) / frame_ms
    rtf_cfm_16step_cfg = (backbone_ms + 32.0 * head_nfe_ms) / frame_ms

    return {
        "lsd_1step_err": lsd_1step_err,
        "semigroup_err": semigroup_err,
        "lagrangian_pde_err": lagrangian_pde_err,
        "cfm_errors": cfm_errors,
        "temp_std": temp_std,
        "cfg_velocity_norm": float(np.linalg.norm(v_cfg)),
        "rtf_lsd_1step": rtf_lsd_1step,
        "rtfx_lsd_1step": 1.0 / rtf_lsd_1step,
        "rtf_cfm_16step_cfg": rtf_cfm_16step_cfg,
        "rtfx_cfm_16step_cfg": 1.0 / rtf_cfm_16step_cfg,
        "speedup_ratio": rtf_cfm_16step_cfg / rtf_lsd_1step,
    }


# ---------------------------------------------------------------------------
# 4. OpenBMB VoxCPM2: Asymmetric 16 kHz -> 48 kHz AudioVAE V2 & FSQ
# ---------------------------------------------------------------------------


def asymmetric_vae_bandwidth_calculator(
    fs_in: int = 16000,
    fs_out: int = 48000,
    enc_strides: tuple[int, ...] = (2, 5, 8, 8),
    dec_strides: tuple[int, ...] = (8, 6, 5, 2, 2, 2),
    patch_size: int = 4,
    latent_dim: int = 64,
    fsq_dim: int = 512,
    fsq_levels: int = 9,
) -> dict[str, float | int]:
    """Verify OpenBMB VoxCPM2 (arXiv:2606.06928) asymmetric AudioVAE V2 stride chain,
    16 kHz -> 48 kHz bandwidth extension ratio, 6.25 Hz LocEnc patch rate, and
    semi-discrete 512-d L=9 FSQ bottleneck capacity.
    """
    r_enc = 1
    for s in enc_strides:
        r_enc *= s
    r_dec = 1
    for s in dec_strides:
        r_dec *= s

    latent_rate_in = fs_in / r_enc
    reconstructed_fs_out = latent_rate_in * r_dec
    if abs(reconstructed_fs_out - fs_out) > 1e-6:
        raise ValueError("encoder/decoder stride chain does not match fs_in -> fs_out")

    asymmetry_ratio = r_dec / r_enc
    nyquist_in_khz = (fs_in / 2.0) / 1000.0
    nyquist_out_khz = (fs_out / 2.0) / 1000.0
    lm_patch_rate_hz = latent_rate_in / patch_size
    fsq_bits_per_patch = fsq_dim * math.log2(fsq_levels)
    fsq_bitrate_bps = lm_patch_rate_hz * fsq_bits_per_patch
    # Continuous fp16 raw latent storage bitrate for comparison
    cont_fp16_bps = latent_rate_in * latent_dim * 16.0
    return {
        "r_enc": r_enc,
        "r_dec": r_dec,
        "latent_rate_hz": latent_rate_in,
        "lm_patch_rate_hz": lm_patch_rate_hz,
        "patch_duration_ms": 1000.0 / lm_patch_rate_hz,
        "asymmetry_ratio": asymmetry_ratio,
        "nyquist_in_khz": nyquist_in_khz,
        "nyquist_out_khz": nyquist_out_khz,
        "bandwidth_extension_khz": nyquist_out_khz - nyquist_in_khz,
        "fsq_half_bound": fsq_levels // 2,
        "fsq_bits_per_patch": fsq_bits_per_patch,
        "fsq_bitrate_bps": fsq_bitrate_bps,
        "cont_fp16_bps": cont_fp16_bps,
    }


def voxcpm_fsq_quantize_ste(h: np.ndarray, levels: int = 9) -> dict[str, np.ndarray | float]:
    """Semi-discrete FSQ bottleneck: q = round(floor(L/2) * tanh(h)) with STE identity."""
    x = np.asarray(h, dtype=np.float64)
    if levels < 3 or levels % 2 == 0:
        raise ValueError("VoxCPM2 FSQ uses an odd integer number of levels >= 3 (e.g., L=9)")
    half = float(levels // 2)
    bounded = half * np.tanh(x)
    q = np.round(bounded)
    # Straight-Through Estimator forward value equals q, backward gradient flows through bounded
    q_ste = bounded + (q - bounded)
    unique_used = int(np.unique(q).size)
    return {
        "q": q,
        "q_ste": q_ste,
        "quant_mse": float(np.mean((q - bounded) ** 2)),
        "unique_levels_used": unique_used,
    }


# ---------------------------------------------------------------------------
# 5. Absorbing-Mask Discrete Diffusion: Schedule, Forward Corruption, ELBO, Unmasking
# ---------------------------------------------------------------------------


def absorbing_mask_schedule(
    tau: float | np.ndarray,
    schedule: str = "linear",
) -> dict[str, np.ndarray | float]:
    """Compute survival probability alpha_tau, derivative d(alpha_tau)/dtau, and
    continuous-time absorbing-mask ELBO weight w(tau) = -alpha'_tau / (1 - alpha_tau)
    at diffusion time tau in (0, 1].
    """
    is_scalar = np.ndim(tau) == 0
    t_arr = np.asarray(tau, dtype=np.float64)
    if np.any((t_arr <= 0.0) | (t_arr > 1.0)):
        raise ValueError("diffusion time tau must lie in (0, 1]")

    if schedule == "linear":
        alpha = 1.0 - t_arr
        alpha_prime = -np.ones_like(t_arr)
    elif schedule == "cosine":
        # alpha_tau = cos(pi/2 * tau), smoothly decreasing from 1 at tau=0 to 0 at tau=1
        alpha = np.cos(0.5 * math.pi * t_arr)
        alpha_prime = -0.5 * math.pi * np.sin(0.5 * math.pi * t_arr)
    elif schedule == "cosine_sq":
        # alpha_tau = cos^2(pi/2 * tau) = 0.5 * (1 + cos(pi * tau))
        c = np.cos(0.5 * math.pi * t_arr)
        s = np.sin(0.5 * math.pi * t_arr)
        alpha = c * c
        alpha_prime = -math.pi * c * s
    else:
        raise ValueError(f"unsupported schedule: {schedule}")

    mask_prob = 1.0 - alpha
    elbo_weight = (-alpha_prime) / np.maximum(mask_prob, 1e-12)
    if is_scalar:
        return {
            "alpha": float(alpha),
            "mask_prob": float(mask_prob),
            "alpha_prime": float(alpha_prime),
            "elbo_weight": float(elbo_weight),
        }
    return {
        "alpha": alpha,
        "mask_prob": mask_prob,
        "alpha_prime": alpha_prime,
        "elbo_weight": elbo_weight,
    }


def absorbing_forward_corrupt(
    x0: np.ndarray,
    tau: float,
    mask_id: int,
    rng: np.random.Generator,
    schedule: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """Sample x_tau ~ q(x_tau | x_0) where each token independently survives with
    probability alpha_tau and transitions to absorbing state mask_id with prob 1 - alpha_tau.
    """
    clean = np.asarray(x0, dtype=np.int64)
    sched = absorbing_mask_schedule(tau, schedule=schedule)
    mask_prob = float(sched["mask_prob"])
    u = rng.random(clean.shape)
    is_masked = u < mask_prob
    x_tau = np.where(is_masked, mask_id, clean)
    return x_tau, is_masked


def exact_vs_elbo_toy_mdm(
    p_joint: np.ndarray,
    schedule: str = "linear",
    n_quad: int = 400,
) -> dict[str, float]:
    """Verify continuous-time absorbing-mask ELBO tightness on a tractable 2-token
    correlated joint distribution p(x_1, x_2).

    Proves two foundational Gate-3 identities numerically:
      1. For the Bayes-optimal denoiser p*(x_{0,i} | x_tau), the continuous-time
         absorbing-mask ELBO equals the exact joint entropy H(X_1, X_2) with ZERO gap
         for ANY valid monotone schedule alpha_tau (linear, cosine, cosine_sq)!
      2. For a factorized suboptimal model q(x_1, x_2) = p(x_1) p(x_2) ignoring
         token coupling, the ELBO strictly upper-bounds H(X_1, X_2) by the exact
         mutual information I(X_1; X_2) > 0!
    """
    p = np.asarray(p_joint, dtype=np.float64)
    if p.ndim != 2 or np.any(p < 0.0) or not math.isclose(float(np.sum(p)), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("p_joint must be a valid 2D probability distribution summing to 1")

    def _ent(probs: np.ndarray) -> float:
        nz = probs[probs > 1e-15]
        return float(-np.sum(nz * np.log(nz)))

    p1 = np.sum(p, axis=1)
    p2 = np.sum(p, axis=0)
    h_joint = _ent(p)
    h1 = _ent(p1)
    h2 = _ent(p2)
    h_1_given_2 = h_joint - h2
    h_2_given_1 = h_joint - h1
    mutual_info = h1 + h2 - h_joint

    # Numerical quadrature of continuous-time ELBO integral over tau in (0, 1)
    # Using Gauss-Legendre quadrature mapped to (0, 1) for machine-precision integration
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    taus = 0.5 * (nodes + 1.0)
    w_quad = 0.5 * weights
    sched = absorbing_mask_schedule(taus, schedule=schedule)
    alpha = np.asarray(sched["alpha"], dtype=np.float64)
    mask_p = np.asarray(sched["mask_prob"], dtype=np.float64)
    w_tau = np.asarray(sched["elbo_weight"], dtype=np.float64)

    # Expected masked cross-entropy at diffusion time tau:
    # - Only token 1 masked: prob mask_p * alpha -> H(X_1 | X_2)
    # - Only token 2 masked: prob alpha * mask_p -> H(X_2 | X_1)
    # - Both masked:         prob mask_p^2       -> H(X_1) + H(X_2)
    integrand_bayes = w_tau * (
        mask_p * alpha * (h_1_given_2 + h_2_given_1) + (mask_p ** 2) * (h1 + h2)
    )
    elbo_bayes = float(np.sum(w_quad * integrand_bayes))

    # Suboptimal factorized model q(x_{0,i} | x_tau) = p(x_i) (ignores unmasked neighbor)
    integrand_fact = w_tau * (
        mask_p * alpha * (h1 + h2) + (mask_p ** 2) * (h1 + h2)
    )
    elbo_factorized = float(np.sum(w_quad * integrand_fact))

    return {
        "exact_nll_h_joint": h_joint,
        "mutual_info_nats": mutual_info,
        "elbo_bayes_optimal": elbo_bayes,
        "bayes_elbo_gap": abs(elbo_bayes - h_joint),
        "elbo_factorized": elbo_factorized,
        "factorized_excess_over_h_joint": elbo_factorized - h_joint,
        "expected_excess_mi": mutual_info,
    }


def _coupled_bidirectional_logits(
    x_cur: np.ndarray,
    target_tokens: np.ndarray,
    vocab_size: int,
    mask_id: int,
    *,
    coupling_strength: float = 2.8,
    base_signal: float = 1.15,
    edit_anchor_boost: float = 1.0,
) -> np.ndarray:
    """Structured bidirectional denoiser logits for a length-L sequence.

    Captures the key physical mechanism of discrete diffusion over audio/speech tokens:
    when immediate neighbors (i-1, i+1) are ALREADY unmasked, bidirectional attention
    strongly sharpens the conditional distribution at masked position i via local
    acoustic-phonetic continuity. When neighbors are still [MASK], the marginal
    distribution is flatter and has higher entropy/error if unmasked prematurely.
    """
    seq_len = x_cur.size
    logits = np.zeros((seq_len, vocab_size), dtype=np.float64)
    # Mild position-varying base cue (simulating global text/audio prompt conditioning)
    # Positions with clearer global cues (e.g., vowel nuclei) naturally have higher confidence
    pos = np.arange(seq_len, dtype=np.float64)
    base_mod = base_signal * (0.75 + 0.5 * np.abs(np.sin(0.65 * pos + 0.3)))

    for i in range(seq_len):
        tgt = int(target_tokens[i])
        # Weak confusion to adjacent acoustic cluster (tgt +/- 1 mod V)
        logits[i, (tgt + 1) % vocab_size] += 0.55
        logits[i, (tgt - 1) % vocab_size] += 0.45

        neighbor_support = 0.0
        for nb in (i - 1, i + 1):
            if 0 <= nb < seq_len and x_cur[nb] != mask_id:
                if x_cur[nb] == target_tokens[nb]:
                    neighbor_support += 1.0
                else:
                    # Corrupted neighbor biases prediction slightly toward neighbor's error
                    err_shift = (int(x_cur[nb]) - int(target_tokens[nb])) % vocab_size
                    logits[i, (tgt + err_shift) % vocab_size] += 0.65
        logits[i, tgt] += base_mod[i] + edit_anchor_boost * coupling_strength * neighbor_support
    return logits


def discrete_diffusion_iterative_unmask(
    target_tokens: np.ndarray,
    vocab_size: int,
    mask_id: int,
    n_steps: int,
    *,
    schedule: str = "cosine",
    strategy: str = "confidence",
    temperature: float = 0.45,
    coupling_strength: float = 2.8,
    position_penalty_gamma: float = 0.0,
    tail_start: int = 100,
    edit_mask: np.ndarray | None = None,
    seed: int = 1509,
) -> dict:
    """Run parallel absorbing-mask discrete diffusion reverse unmasking over n_steps.

    Supports:
      - strategy: "confidence" (top-K max prob), "entropy" (Omni-Diffusion -H_i), "random"
      - temperature: sampling temperature (> 0; lower values concentrate on high-prob modes)
      - position_penalty_gamma: Omni-Diffusion tail penalty preventing boundary-inward seams
      - edit_mask: boolean mask (True = regenerate span, False = keep frozen context as in LLaDA-TTS)
    """
    tgt = np.asarray(target_tokens, dtype=np.int64)
    seq_len = tgt.size
    if n_steps < 1 or vocab_size < 2 or temperature <= 0.0:
        raise ValueError("n_steps must be >= 1, vocab_size >= 2, and temperature > 0")

    rng = np.random.default_rng(seed)
    if edit_mask is None:
        active_mask = np.ones(seq_len, dtype=bool)
        x = np.full(seq_len, mask_id, dtype=np.int64)
    else:
        active_mask = np.asarray(edit_mask, dtype=bool)
        if active_mask.shape != tgt.shape:
            raise ValueError("edit_mask must match target_tokens shape")
        x = np.where(active_mask, mask_id, tgt).copy()

    total_to_unmask = int(np.sum(active_mask))
    unmask_order = np.full(seq_len, -1, dtype=np.int64)
    step_history: list[dict[str, float | int]] = []

    for s in range(n_steps):
        masked_idx = np.flatnonzero(x == mask_id)
        if masked_idx.size == 0:
            break

        # Target remaining masked count after step s -> s+1 under chosen schedule
        if s == n_steps - 1:
            target_remaining = 0
        else:
            tau_next = 1.0 - (s + 1) / n_steps
            sched_next = absorbing_mask_schedule(tau_next, schedule=schedule)
            target_remaining = int(round(total_to_unmask * float(sched_next["mask_prob"])))
            target_remaining = min(target_remaining, masked_idx.size - 1)
        k_unmask = max(1, masked_idx.size - target_remaining)

        logits = _coupled_bidirectional_logits(
            x, tgt, vocab_size, mask_id, coupling_strength=coupling_strength
        )
        m_logits = logits[masked_idx]
        # Raw distribution for entropy/confidence scoring; temperature-scaled for sampling
        raw_shift = m_logits - np.max(m_logits, axis=-1, keepdims=True)
        raw_probs = np.exp(raw_shift)
        raw_probs /= np.sum(raw_probs, axis=-1, keepdims=True)

        samp_shift = (m_logits / temperature) - np.max(m_logits / temperature, axis=-1, keepdims=True)
        samp_probs = np.exp(samp_shift)
        samp_probs /= np.sum(samp_probs, axis=-1, keepdims=True)

        # Sample candidate tokens from temperature-scaled categorical distribution
        cdf = np.cumsum(samp_probs, axis=-1)
        cdf[:, -1] = 1.0
        u = rng.random(masked_idx.size)[:, None]
        cands = np.argmax(cdf >= u, axis=-1)

        if strategy == "confidence":
            scores = raw_probs[np.arange(masked_idx.size), cands]
        elif strategy == "entropy":
            entropy = -np.sum(raw_probs * np.log(np.maximum(raw_probs, 1e-12)), axis=-1)
            scores = -entropy
        elif strategy == "random":
            scores = rng.random(masked_idx.size)
        else:
            raise ValueError(f"unsupported unmasking strategy: {strategy}")

        # Omni-Diffusion position penalty on tail positions >= tail_start
        if position_penalty_gamma > 0.0:
            penalty = np.where(
                masked_idx >= tail_start,
                position_penalty_gamma * (masked_idx / max(float(seq_len), 1.0)),
                0.0,
            )
            scores = scores - penalty

        keep_local = np.argsort(-scores)[:k_unmask]
        chosen_pos = masked_idx[keep_local]
        x[chosen_pos] = cands[keep_local]
        unmask_order[chosen_pos] = s

        step_history.append(
            {
                "step": s + 1,
                "unmasked_this_step": int(chosen_pos.size),
                "remaining_masked": int(np.sum(x == mask_id)),
                "mean_confidence": float(np.mean(raw_probs[keep_local, cands[keep_local]])),
            }
        )

    active_idx = np.flatnonzero(active_mask)
    token_acc = float(np.mean(x[active_idx] == tgt[active_idx])) if active_idx.size else 1.0
    # Local transition coherence: fraction of adjacent pairs inside active span matching true delta
    if seq_len >= 2:
        true_diff = (tgt[1:] - tgt[:-1]) % vocab_size
        pred_diff = (x[1:] - x[:-1]) % vocab_size
        transition_acc = float(np.mean(pred_diff == true_diff))
    else:
        transition_acc = 1.0
    outside_changes = int(np.sum(x[~active_mask] != tgt[~active_mask])) if np.any(~active_mask) else 0
    return {
        "tokens": x,
        "token_accuracy": token_acc,
        "token_error_rate": 1.0 - token_acc,
        "transition_accuracy": transition_acc,
        "outside_changes": outside_changes,
        "unmask_order": unmask_order,
        "step_history": step_history,
    }


def llada_tts_edit_span_mask(
    seq_len: int,
    word_start: int,
    word_end: int,
    *,
    mode: str = "substitution",
    margin_sub: int = 5,
    margin_ins_del: int = 3,
) -> np.ndarray:
    """Build LLaDA-TTS (arXiv:2603.26364) zero-shot word editing mask with boundary
    transition margins: C=5 tokens on each side for substitution, S=3 for insertion/deletion.
    """
    if not (0 <= word_start < word_end <= seq_len):
        raise ValueError("require 0 <= word_start < word_end <= seq_len")
    margin = margin_sub if mode == "substitution" else margin_ins_del
    left = max(0, word_start - margin)
    right = min(seq_len, word_end + margin)
    mask = np.zeros(seq_len, dtype=bool)
    mask[left:right] = True
    return mask


# ---------------------------------------------------------------------------
# 6. Block Diffusion Streaming KV Cache & TTFA vs. Full-Sequence Diffusion
# ---------------------------------------------------------------------------


def block_diffusion_streaming_metrics(
    seq_len: int = 128,
    block_size: int = 16,
    steps_per_block: int = 4,
    full_diff_steps: int = 32,
    frame_rate_hz: float = 12.5,
    prompt_len: int = 32,
    step_ms_base: float = 4.0,
    attn_quad_coeff_ms: float = 0.0004,
) -> dict[str, float | int | bool]:
    """Compare Time-to-First-Audio (TTFA), total latency, KV-cache reuse, and
    attention pair count across:
      - Full-sequence discrete diffusion (no KV cache, must finish all L tokens)
      - Block Diffusion (causal KV cache across blocks, bidirectional inside block B)
      - Pure Autoregressive baseline (B=1, steps_per_block=1)
    """
    if seq_len < 1 or block_size < 1 or steps_per_block < 1 or full_diff_steps < 1:
        raise ValueError("sequence, block, and step parameters must be >= 1")

    n_blocks = int(math.ceil(seq_len / block_size))

    # 1. Full-sequence diffusion: every step attends bidirectionally over (prompt_len + seq_len)^2
    full_ctx = prompt_len + seq_len
    full_attn_pairs_per_step = full_ctx * full_ctx
    full_total_attn_pairs = full_diff_steps * full_attn_pairs_per_step
    full_step_ms = step_ms_base + attn_quad_coeff_ms * full_attn_pairs_per_step
    full_total_ms = full_diff_steps * full_step_ms
    full_ttfa_ms = full_total_ms  # Cannot emit first audio frame until full sequence finishes

    # 2. Block Diffusion: for block b (0..n_blocks-1), finalized prefix length is P_b = prompt + b*B,
    # active block size is B_b <= B. Active queries (B_b) attend to cached prefix (P_b) + active block (B_b):
    # attention pairs per denoising step = B_b * (P_b + B_b) -- strictly reusing cached K/V for P_b!
    blk_total_attn_pairs = 0
    blk_total_ms = 0.0
    blk_ttfa_ms = 0.0
    for b in range(n_blocks):
        b_len = min(block_size, seq_len - b * block_size)
        prefix_len = prompt_len + b * block_size
        pairs_step = b_len * (prefix_len + b_len)
        blk_total_attn_pairs += steps_per_block * pairs_step
        b_ms = steps_per_block * (step_ms_base + attn_quad_coeff_ms * pairs_step)
        blk_total_ms += b_ms
        if b == 0:
            # First playable audio chunk emitted immediately once block 0 finishes denoising
            blk_ttfa_ms = b_ms + (b_len / frame_rate_hz) * 0.0

    # 3. Pure AR baseline (B=1, S_blk=1, KV cached)
    ar_total_attn_pairs = sum(1 * (prompt_len + t + 1) for t in range(seq_len))
    ar_ttfa_ms = step_ms_base + attn_quad_coeff_ms * (prompt_len + 1)
    ar_total_ms = sum(step_ms_base + attn_quad_coeff_ms * (prompt_len + t + 1) for t in range(seq_len))

    return {
        "n_blocks": n_blocks,
        "block_audio_ms": (block_size / frame_rate_hz) * 1000.0,
        "full_diff_ttfa_ms": full_ttfa_ms,
        "full_diff_total_ms": full_total_ms,
        "full_diff_attn_pairs": full_total_attn_pairs,
        "block_diff_ttfa_ms": blk_ttfa_ms,
        "block_diff_total_ms": blk_total_ms,
        "block_diff_attn_pairs": blk_total_attn_pairs,
        "ar_ttfa_ms": ar_ttfa_ms,
        "ar_total_ms": ar_total_ms,
        "ar_attn_pairs": ar_total_attn_pairs,
        "ttfa_speedup_block_vs_full": full_ttfa_ms / blk_ttfa_ms,
        "attn_flops_reduction_block_vs_full": full_total_attn_pairs / blk_total_attn_pairs,
    }


# ---------------------------------------------------------------------------
# 7. VRPO: Variance-Reduced Preference Optimization for Discrete Diffusion ELBO
# ---------------------------------------------------------------------------


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def vrpo_elbo_dpo_loss_and_grad(
    theta_logits_w: np.ndarray,
    theta_logits_l: np.ndarray,
    ref_logits_w: np.ndarray,
    ref_logits_l: np.ndarray,
    targets_w: np.ndarray,
    targets_l: np.ndarray,
    taus: np.ndarray,
    mask_w: np.ndarray,
    mask_l: np.ndarray,
    *,
    beta: float = 0.1,
    schedule: str = "linear",
) -> dict[str, float | np.ndarray]:
    """Compute discrete-diffusion DPO-ELBO loss and exact analytical gradients
    w.r.t. policy logits (theta_logits_w, theta_logits_l).

    Parameters
    ----------
    theta_logits_w, ref_logits_w : (N_mc, L, V)
        Policy and reference denoiser logits for preferred response y_w across N_mc
        Monte Carlo mask realizations.
    theta_logits_l, ref_logits_l : (N_mc, L, V)
        Policy and reference denoiser logits for dispreferred response y_l.
    targets_w, targets_l : (L,) int
        Ground-truth token IDs for y_w and y_l.
    taus : (N_mc,) float in (0, 1]
        Diffusion timesteps for each MC realization.
    mask_w, mask_l : (N_mc, L) bool
        Indicator I[y_{tau,i} == [MASK]] for each MC realization.
    """
    tw = np.asarray(theta_logits_w, dtype=np.float64)
    tl = np.asarray(theta_logits_l, dtype=np.float64)
    rw = np.asarray(ref_logits_w, dtype=np.float64)
    rl = np.asarray(ref_logits_l, dtype=np.float64)
    yw = np.asarray(targets_w, dtype=np.int64)
    yl = np.asarray(targets_l, dtype=np.int64)
    tau_arr = np.asarray(taus, dtype=np.float64)
    mw = np.asarray(mask_w, dtype=np.float64)
    ml = np.asarray(mask_l, dtype=np.float64)

    n_mc, seq_len, vocab = tw.shape
    if tl.shape != tw.shape or rw.shape != tw.shape or rl.shape != tw.shape:
        raise ValueError("all logit tensors must share shape (N_mc, L, V)")
    if mw.shape != (n_mc, seq_len) or ml.shape != (n_mc, seq_len) or tau_arr.shape != (n_mc,):
        raise ValueError("mask shapes must be (N_mc, L) and taus must be (N_mc,)")

    w_tau = np.asarray(absorbing_mask_schedule(tau_arr, schedule=schedule)["elbo_weight"], dtype=np.float64)

    lsm_tw = _log_softmax(tw)
    lsm_tl = _log_softmax(tl)
    lsm_rw = _log_softmax(rw)
    lsm_rl = _log_softmax(rl)

    idx_l = np.arange(seq_len)
    # Per-sample MC ELBO estimate B_hat = w(tau) * sum_i I[mask] * log p(y_i | x_tau)
    lp_tw = lsm_tw[:, idx_l, yw]
    lp_tl = lsm_tl[:, idx_l, yl]
    lp_rw = lsm_rw[:, idx_l, yw]
    lp_rl = lsm_rl[:, idx_l, yl]

    elbo_tw_samples = w_tau * np.sum(mw * lp_tw, axis=-1)
    elbo_tl_samples = w_tau * np.sum(ml * lp_tl, axis=-1)
    elbo_rw_samples = w_tau * np.sum(mw * lp_rw, axis=-1)
    elbo_rl_samples = w_tau * np.sum(ml * lp_rl, axis=-1)

    b_tw = float(np.mean(elbo_tw_samples))
    b_tl = float(np.mean(elbo_tl_samples))
    b_rw = float(np.mean(elbo_rw_samples))
    b_rl = float(np.mean(elbo_rl_samples))

    margin = (b_tw - b_rw) - (b_tl - b_rl)
    z_val = beta * margin
    # -log(sigma(z)) = log(1 + exp(-z)) stably
    loss = float(np.logaddexp(0.0, -z_val))
    sig_neg = _sigmoid(-z_val)  # 1 - sigma(z)

    # Exact analytical gradients:
    # dL / d(b_tw) = -beta * (1 - sigma(z)), dL / d(b_tl) = +beta * (1 - sigma(z))
    # d(log_softmax(u)[y]) / du_v = I[v == y] - softmax(u)[v]
    probs_tw = np.exp(lsm_tw)
    probs_tl = np.exp(lsm_tl)

    one_hot_w = np.zeros_like(probs_tw)
    one_hot_w[:, idx_l, yw] = 1.0
    one_hot_l = np.zeros_like(probs_tl)
    one_hot_l[:, idx_l, yl] = 1.0

    coeff_w = (-beta * sig_neg / n_mc) * (w_tau[:, None] * mw)[:, :, None]
    coeff_l = (+beta * sig_neg / n_mc) * (w_tau[:, None] * ml)[:, :, None]

    grad_tw = coeff_w * (one_hot_w - probs_tw)
    grad_tl = coeff_l * (one_hot_l - probs_tl)

    return {
        "loss": loss,
        "elbo_theta_w": b_tw,
        "elbo_theta_l": b_tl,
        "elbo_ref_w": b_rw,
        "elbo_ref_l": b_rl,
        "elbo_margin": margin,
        "grad_theta_w": grad_tw,
        "grad_theta_l": grad_tl,
    }


def vrpo_variance_reduction_audit(
    seq_len: int = 16,
    vocab_size: int = 8,
    budget_n: int = 8,
    beta: float = 0.25,
    n_trials: int = 240,
    seed: int = 1513,
) -> dict[str, float]:
    """Empirically verify VRPO (DIFFA-2, arXiv:2601.23161) variance and Jensen-bias
    reduction under a fixed forward-pass budget N = n_tau * n_mask = budget_n:

      1. Naive allocation: (n_tau = 1, n_mask = budget_n)
      2. Optimal VRPO allocation: (n_tau = budget_n, n_mask = 1)
      3. VRPO Optimal + Antithetic Sampling: pair (tau_k, 1 - tau_k) and (u_k, 1 - u_k)

    For each scheme, compares the variance of the MC ELBO preference margin and the
    Jensen bias |E[L_hat] - L_exact| induced by passing noisy ELBOs through -log sigma(.).
    """
    if budget_n < 2 or budget_n % 2 != 0:
        raise ValueError("budget_n must be an even integer >= 2 for antithetic pairing")

    rng_setup = np.random.default_rng(seed)
    # Construct position-dependent log-likelihood gap Delta_i(tau) between policy and ref.
    # Crucially, in real MDMs, policy advantage grows when MORE context is visible
    # (low tau -> easier denoising with strong policy advantage; high tau -> noisier).
    # Hence the conditional ELBO margin g(tau) varies strongly with tau!
    pos_w = rng_setup.uniform(0.08, 0.22, size=seq_len)
    pos_l = rng_setup.uniform(-0.18, -0.04, size=seq_len)

    def _mc_margin(taus: np.ndarray, masks_w: np.ndarray, masks_l: np.ndarray) -> float:
        # Weight w(tau) = 1 / tau under linear schedule alpha_tau = 1 - tau.
        # Per-token log-prob ratio depends monotonically on (1 - tau):
        # at small tau (high context visibility), policy improvement over ref is sharper.
        context_vis = (1.0 - taus)[:, None]  # (N_mc, 1)
        delta_w_tok = pos_w[None, :] * (0.35 + 1.3 * context_vis)
        delta_l_tok = pos_l[None, :] * (0.35 + 1.3 * context_vis)
        w_tau = 1.0 / taus
        # Per-realization ELBO ratio difference
        r_w = w_tau * np.sum(masks_w * delta_w_tok, axis=-1)
        r_l = w_tau * np.sum(masks_l * delta_l_tok, axis=-1)
        return float(np.mean(r_w - r_l))

    # Exact analytical expectation over tau ~ U(0, 1] and mask ~ Bernoulli(tau):
    # E_mask[w(tau) * sum_i I[mask] * delta_i(tau)] = (1/tau) * tau * sum_i delta_i(tau)
    # = sum_i delta_i(tau) = sum(pos_w - pos_l) * (0.35 + 1.3 * (1 - tau)).
    # Integrating over tau in [0, 1]: E[1 - tau] = 0.5 -> factor = 0.35 + 0.65 = 1.0!
    exact_margin = float(np.sum(pos_w - pos_l)) * (0.35 + 1.3 * 0.5)
    exact_loss = float(np.logaddexp(0.0, -beta * exact_margin))

    rng = np.random.default_rng(seed + 100)
    margins_naive = np.empty(n_trials, dtype=np.float64)
    margins_opt = np.empty(n_trials, dtype=np.float64)
    margins_anti = np.empty(n_trials, dtype=np.float64)

    eps_tau = 0.02  # Truncated away from 0 to avoid singular 1/tau blowup (standard in MDM training)
    # Recompute exact margin on [eps_tau, 1.0] so bias measurement matches sampling support exactly!
    mean_vis = 1.0 - 0.5 * (eps_tau + 1.0)
    exact_margin = float(np.sum(pos_w - pos_l)) * (0.35 + 1.3 * mean_vis)
    exact_loss = float(np.logaddexp(0.0, -beta * exact_margin))

    half_n = budget_n // 2
    for tr in range(n_trials):
        # 1. Naive: n_tau = 1, n_mask = budget_n
        t1 = rng.uniform(eps_tau, 1.0)
        taus_1 = np.full(budget_n, t1, dtype=np.float64)
        mw_1 = rng.random((budget_n, seq_len)) < taus_1[:, None]
        ml_1 = rng.random((budget_n, seq_len)) < taus_1[:, None]
        margins_naive[tr] = _mc_margin(taus_1, mw_1, ml_1)

        # 2. Optimal VRPO allocation: n_tau = budget_n, n_mask = 1
        taus_opt = rng.uniform(eps_tau, 1.0, size=budget_n)
        mw_opt = rng.random((budget_n, seq_len)) < taus_opt[:, None]
        ml_opt = rng.random((budget_n, seq_len)) < taus_opt[:, None]
        margins_opt[tr] = _mc_margin(taus_opt, mw_opt, ml_opt)

        # 3. VRPO Optimal + Antithetic Pairing:
        # Pair tau_k and (1 + eps_tau - tau_k) symmetric on [eps_tau, 1.0],
        # and share complementary uniform mask draws (u, 1 - u) across the pair!
        t_half = rng.uniform(eps_tau, 1.0, size=half_n)
        t_pair = (1.0 + eps_tau) - t_half
        taus_anti = np.concatenate([t_half, t_pair], axis=0)
        u_w = rng.random((half_n, seq_len))
        u_l = rng.random((half_n, seq_len))
        mw_anti = np.concatenate([u_w < t_half[:, None], (1.0 - u_w) < t_pair[:, None]], axis=0)
        ml_anti = np.concatenate([u_l < t_half[:, None], (1.0 - u_l) < t_pair[:, None]], axis=0)
        margins_anti[tr] = _mc_margin(taus_anti, mw_anti, ml_anti)

    def _stats(arr: np.ndarray) -> tuple[float, float]:
        losses = np.logaddexp(0.0, -beta * arr)
        return float(np.var(arr)), abs(float(np.mean(losses)) - exact_loss)

    var_naive, bias_naive = _stats(margins_naive)
    var_opt, bias_opt = _stats(margins_opt)
    var_anti, bias_anti = _stats(margins_anti)

    # Also compute single-pair antithetic correlation rho directly
    t_h = rng.uniform(eps_tau, 1.0, size=400)
    t_p = (1.0 + eps_tau) - t_h
    uw = rng.random((400, seq_len))
    ul = rng.random((400, seq_len))
    m_pos = np.array([
        _mc_margin(np.array([t_h[k]]), (uw[k:k + 1] < t_h[k]), (ul[k:k + 1] < t_h[k]))
        for k in range(400)
    ])
    m_neg = np.array([
        _mc_margin(np.array([t_p[k]]), ((1.0 - uw[k:k + 1]) < t_p[k]), ((1.0 - ul[k:k + 1]) < t_p[k]))
        for k in range(400)
    ])
    anti_corr = float(np.corrcoef(m_pos, m_neg)[0, 1])

    return {
        "exact_margin": exact_margin,
        "exact_dpo_loss": exact_loss,
        "var_naive_1x8": var_naive,
        "var_optimal_8x1": var_opt,
        "var_vrpo_antithetic": var_anti,
        "var_reduction_opt_vs_naive": var_naive / max(var_opt, 1e-12),
        "var_reduction_anti_vs_naive": var_naive / max(var_anti, 1e-12),
        "var_reduction_anti_vs_opt": var_opt / max(var_anti, 1e-12),
        "antithetic_pair_corr": anti_corr,
        "jensen_bias_naive": bias_naive,
        "jensen_bias_opt": bias_opt,
        "jensen_bias_anti": bias_anti,
    }
