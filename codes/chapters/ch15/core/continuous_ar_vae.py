"""Chapter 15 continuous-latent AR, sigma-VAE, VibeVoice, CALM/LSD & VoxCPM2 kernels.

Textbook anchors:
    - Chapter 15 §15.1.1: Discrete RVQ vs. continuous Gaussian latent capacity — Eq. (15-1)
    - Chapter 15 §15.1.2: Diagonal/isotropic Gaussian AR NLL, KL & MELLE flux — Eq. (15-2)–(15-4)
    - Chapter 15 §15.2.1 & §15.4.3: sigma-VAE, Lyapunov stability & VibeVoice — Eq. (15-5)–(15-6), (15-26)–(15-27)
    - Chapter 15 §15.2.2: Kyutai CALM / Pocket-TTS LSD 1-step flow map vs. CFM — Eq. (15-8)–(15-11)
    - Chapter 15 §15.2.3: OpenBMB VoxCPM2 asymmetric 16->48 kHz AudioVAE V2 & FSQ — Eq. (15-12)

Epistemic classification:
    - [Exact Algorithm] Capacity budget, Gaussian NLL/KL, MELLE loss, sigma-VAE encode,
      VibeVoice/VoxCPM2 stride arithmetic, FSQ-STE, LSD semigroup/PDE verification.
    - [Mechanistic Toy] `continuous_ar_exposure_bias_rollout`, Pocket-TTS RTF model.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "asymmetric_vae_bandwidth_calculator",
    "continuous_ar_exposure_bias_rollout",
    "discrete_vs_continuous_capacity_budget",
    "gaussian_ar_nll_and_kl",
    "lsd_flow_map_vs_cfm",
    "melle_composite_loss",
    "sigma_vae_encode",
    "vibevoice_stride_and_horizon",
    "voxcpm_fsq_quantize_ste",
]

# ---------------------------------------------------------------------------
# 1. Discrete VQ ceiling vs. Continuous AR Gaussian NLL & MELLE Flux (§15.1)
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
    """[Exact Algorithm] Compare RVQ bitrate/delay overhead vs. continuous latent capacity (Eq. 15-1)."""
    if sample_rate <= 0 or frame_rate_hz <= 0.0:
        raise ValueError("sample_rate and frame_rate_hz must be positive")
    if n_codebooks < 1 or codebook_size < 2 or cont_latent_dim < 1:
        raise ValueError("invalid codebook or latent dimension")

    n_frames = int(round(duration_s * frame_rate_hz))
    bits_per_code = math.log2(codebook_size)
    discrete_bits_per_frame = n_codebooks * bits_per_code
    discrete_bitrate_bps = frame_rate_hz * discrete_bits_per_frame
    delay_pattern_extra_steps = n_codebooks - 1  # (Q - 1) causal stagger frames
    delay_pattern_lag_ms = delay_pattern_extra_steps * (1000.0 / frame_rate_hz)
    flattened_tokens = n_frames * n_codebooks
    # Shannon Gaussian channel capacity per frame: (D/2) * log2(1 + SNR_linear)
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
    prior_mean: float | np.ndarray = 0.0,
) -> dict[str, float | np.ndarray]:
    """[Exact Algorithm] Diagonal Gaussian AR NLL & prior KL on (..., D) tensors (§15.1.2, Eq. 15-2–3).

    Why: MELLE (arXiv:2407.08551, §3.3) does *not* use the Kingma-Welling standard-normal prior;
    it sets p(z_t) = N(y_t, I), i.e. a per-frame prior mean equal to the current ground-truth Mel
    frame. `prior_mean=None`-style zero centering would make the KL nonzero for perfectly matched
    means, so the prior centre must stay explicit here.
    """
    z_t = np.asarray(z_target, dtype=np.float64)  # (..., D)
    m = np.asarray(mu, dtype=np.float64)          # (..., D)
    lv = np.asarray(log_var, dtype=np.float64)    # (..., D)
    if z_t.shape != m.shape or z_t.shape != lv.shape:
        raise ValueError("z_target, mu, and log_var must share identical shapes")
    if prior_std <= 0.0:
        raise ValueError("prior_std must be positive")

    var = np.exp(lv)  # (..., D)
    nll_elem = 0.5 * (math.log(2.0 * math.pi) + lv + ((z_t - m) ** 2) / var)
    nll_per_frame = np.sum(nll_elem, axis=-1)  # (...,)

    p_mean = np.asarray(prior_mean, dtype=np.float64)
    if p_mean.ndim > 0 and p_mean.shape != z_t.shape:
        raise ValueError("prior_mean must be scalar or share the (..., D) shape of z_target")

    prior_var = prior_std * prior_std
    log_prior_var = math.log(prior_var)
    # Eq. (15-3): KL(N(mu, diag(var)) || N(p_mean, prior_var * I)); MELLE takes p_mean = y_t, prior_var = 1.
    kl_elem = 0.5 * (log_prior_var - lv + (var + (m - p_mean) ** 2) / prior_var - 1.0)
    kl_per_frame = np.sum(kl_elem, axis=-1)  # (...,)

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
    """[Exact Algorithm] MELLE (2407.08551) composite loss with Spectrogram Flux (§15.1.2, Eq. 15-4).

    All Mel/latent tensors have shape (T, D). `y_pre` is the pre-refinement prediction y' (gamma),
    `y_post` the post-net output y'', `mu`/`log_var` the diagonal Gaussian head on the latent side.

    Three paper-faithful points (arXiv:2407.08551 §3.3, Eqs. (5)-(9)):
      1. L_reg covers BOTH branches y' and y'' (Eq. 6), not only the refined frame.
      2. L_flux acts on the Gaussian mean mu, not on the Mel prediction y' (Eq. 8).
      3. The KL prior is N(y_t, I) (Eq. 7), so `mu == y_gt` with unit variance is the zero point.

    Normalization: the paper writes raw sums over t; here every per-frame term is averaged over
    time (sum_t -> mean_t) so the three terms share one scale, i.e. lam_kl/lam_flux are effectively
    scaled by T / (T-1). Reported numbers are therefore "per-frame mean" quantities.
    """
    gt = np.asarray(y_gt, dtype=np.float64)      # (T, D)
    pre = np.asarray(y_pre, dtype=np.float64)    # (T, D)
    post = np.asarray(y_post, dtype=np.float64)  # (T, D)
    if gt.ndim != 2 or pre.shape != gt.shape or post.shape != gt.shape:
        raise ValueError("y_gt, y_pre, and y_post must share 2D shape (T, D)")
    if gt.shape[0] < 2:
        raise ValueError("sequence length T must be >= 2 for spectrogram flux loss")

    # Eq. (6): L1 + L2 on the pre-refinement prediction AND on the post-net output.
    l1_reg = float(np.mean(np.sum(np.abs(pre - gt), axis=-1)))
    l2_reg = float(np.mean(np.sum((pre - gt) ** 2, axis=-1)))
    l1_reg_post = float(np.mean(np.sum(np.abs(post - gt), axis=-1)))
    l2_reg_post = float(np.mean(np.sum((post - gt) ** 2, axis=-1)))
    l_reg = l1_reg + l2_reg + l1_reg_post + l2_reg_post

    # Eq. (7): prior p(z_t) = N(y_t, I) — centre the KL on the current ground-truth Mel frame.
    gauss = gaussian_ar_nll_and_kl(gt, mu, log_var, prior_std=1.0, prior_mean=gt)
    l_kl = float(gauss["mean_kl"])

    # Eq. (8): flux acts on the Gaussian MEAN mu_t vs. the previous ground-truth frame y_{t-1};
    # negative L1 change rewards dynamic motion and punishes frame copying.
    mu_arr = np.asarray(mu, dtype=np.float64)
    if mu_arr.shape != gt.shape:
        raise ValueError("mu must share the (T, D) shape of y_gt for the spectrogram flux loss")
    flux_diffs = np.sum(np.abs(mu_arr[1:] - gt[:-1]), axis=-1)  # (T-1,)
    l_flux = -float(np.mean(flux_diffs))
    if l_flux == 0.0:
        l_flux = 0.0

    l_stop = 0.0
    if stop_logits is not None and stop_targets is not None:
        sl = np.asarray(stop_logits, dtype=np.float64)
        st = np.asarray(stop_targets, dtype=np.float64)
        # Overflow-safe binary cross-entropy: max(x, 0) - x*y + log(1 + exp(-|x|))
        bce = np.maximum(sl, 0.0) - sl * st + np.log1p(np.exp(-np.abs(sl)))
        l_stop = float(np.mean(bce))

    total = l_reg + lam_kl * l_kl + lam_flux * l_flux + l_stop
    return {
        "l_reg": l_reg,
        "l1_reg": l1_reg,
        "l2_reg": l2_reg,
        "l1_reg_post": l1_reg_post,
        "l2_reg_post": l2_reg_post,
        "l_kl": l_kl,
        "l_flux": l_flux,
        "l_stop": l_stop,
        "total_loss": total,
    }


# ---------------------------------------------------------------------------
# 2. sigma-VAE Noise Injection, Exposure-Bias Stability & VibeVoice (§15.2.1)
# ---------------------------------------------------------------------------


def sigma_vae_encode(
    mu_clean: np.ndarray,
    c_sigma: float,
    rng: np.random.Generator,
    *,
    per_frame_random_scale: bool = True,
) -> dict[str, np.ndarray | float]:
    """[Exact Algorithm] sigma-VAE encoding z_t = mu_t + |sigma| * eps (§15.2.1, Eq. 15-5).

    Why: fixing or sampling noise scale externally prevents encoder variance collapse (sigma -> 0).
    """
    mu = np.asarray(mu_clean, dtype=np.float64)  # (..., D)
    if c_sigma < 0.0:
        raise ValueError("c_sigma must be non-negative")
    eps = rng.standard_normal(mu.shape)  # (..., D)
    scale_shape = (*mu.shape[:-1], 1) if mu.ndim >= 2 else mu.shape
    if per_frame_random_scale:
        sigma = np.abs(rng.normal(0.0, c_sigma, size=scale_shape))
    else:
        sigma = np.full(scale_shape, c_sigma, dtype=np.float64)
    z_noisy = mu + sigma * eps  # (..., D)

    sig_var = float(np.var(mu))
    noise_var = float(np.mean((z_noisy - mu) ** 2))
    snr = sig_var / max(noise_var, 1e-12)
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
    """[Mechanistic Toy] Open-loop continuous AR rollout with vs. without sigma-VAE (§15.2.1, Eq. 15-26–27).

    Wiener shrinkage gamma = sigma_z^2 / (sigma_z^2 + sigma_inj^2) contracts the closed-loop
    error eigenvalue lambda_cl = gamma * (a + eta) below 1 once sigma_inj > critical_sigma_min.
    """
    zt = np.asarray(z_true, dtype=np.float64)  # (T, D)
    if zt.ndim != 2 or zt.shape[0] < 4:
        raise ValueError("z_true must be 2D (T, D) with T >= 4")
    if sigma_train_inj < 0.0:
        raise ValueError("sigma_train_inj must be non-negative")

    t_steps, dim = zt.shape
    sigma_z2 = float(np.mean(zt ** 2)) + 1e-12
    shrink_gamma = sigma_z2 / (sigma_z2 + sigma_train_inj * sigma_train_inj)
    lambda_cl = shrink_gamma * (transition_a + feedback_gain)
    # Analytical Lyapunov stability lower bound: lambda_cl < 1 (Eq. 15-26)
    crit_sigma = math.sqrt(sigma_z2 * max(transition_a + feedback_gain - 1.0, 0.0))

    _u_true = zt[1:] - transition_a * zt[:-1]  # (T-1, D) true innovations
    rng = np.random.default_rng(seed)

    rollouts = np.zeros((n_trials, t_steps, dim), dtype=np.float64)  # (B, T, D)
    rollouts[:, 0, :] = zt[0]
    for t in range(t_steps - 1):
        err_t = rollouts[:, t, :] - zt[t]  # (B, D)
        eps_step = rng.normal(0.0, step_noise_std, size=(n_trials, dim))  # (B, D)
        pred_next = (
            zt[t + 1]
            + lambda_cl * err_t
            - (1.0 - shrink_gamma) * transition_a * zt[t] * 0.15
            + eps_step
        )
        # Why: clip prevents float64 overflow when lambda_cl > 1 diverges over long rollouts.
        rollouts[:, t + 1, :] = np.clip(pred_next, -50.0, 50.0)

    errors = rollouts - zt[None, :, :]  # (B, T, D)
    rms_by_step = np.sqrt(np.mean(errors ** 2, axis=(0, 2)))  # (T,)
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
    """[Exact Algorithm] VibeVoice (2508.19205) stride chain & 64k duration horizon (§15.2.1, Eq. 15-6)."""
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
# 3. Kyutai CALM & Pocket-TTS: LSD 1-Step Flow Map vs. Multi-Step CFM (§15.2.2)
# ---------------------------------------------------------------------------


def _lsd_rotational_flow_map(
    x_src: np.ndarray,
    tau_src: float,
    tau_dst: float,
    z_target: np.ndarray,
    omega: float,
) -> np.ndarray:
    """Exact two-time spiral flow map X_{tau_src, tau_dst}(x_src) on (D,) even vectors (Eq. 15-8, 15-10).

    Satisfies exact semigroup X_{mid,dst}(X_{src,mid}(x)) == X_{src,dst}(x) and X_{0,1}(e0) == z_target.
    """
    x = np.asarray(x_src, dtype=np.float64)    # (D,)
    z = np.asarray(z_target, dtype=np.float64)  # (D,)
    if x.shape != z.shape or x.ndim != 1 or (x.size % 2 != 0):
        raise ValueError("x_src and z_target must be 1D vectors of even dimension")
    if not (0.0 <= tau_src < 1.0) or not (0.0 <= tau_dst <= 1.0):
        raise ValueError("require 0 <= tau_src < 1 and 0 <= tau_dst <= 1")

    ratio = (1.0 - tau_dst) / (1.0 - tau_src)
    dtheta = omega * (tau_dst - tau_src)
    c, s = math.cos(dtheta), math.sin(dtheta)
    diff = x - z  # (D,)
    rot = np.empty_like(diff)
    rot[0::2] = c * diff[0::2] - s * diff[1::2]
    rot[1::2] = s * diff[0::2] + c * diff[1::2]
    return z + ratio * rot  # (D,)


def _lsd_instantaneous_velocity(
    x_tau: np.ndarray,
    tau: float,
    z_target: np.ndarray,
    omega: float,
) -> np.ndarray:
    """Instantaneous Lagrangian drift b_tau(x) = -(x-z)/(1-tau) + omega*J*(x-z) (Eq. 15-8)."""
    diff = x_tau - z_target  # (D,)
    denom = max(1.0 - tau, 1e-12)
    j_diff = np.empty_like(diff)
    j_diff[0::2] = -diff[1::2]
    j_diff[1::2] = diff[0::2]
    return (-diff / denom) + omega * j_diff  # (D,)


def lsd_flow_map_vs_cfm(
    z_target: np.ndarray,
    eps0: np.ndarray,
    *,
    omega: float = 2.4,
    cfm_steps: tuple[int, ...] = (1, 2, 4, 8, 16),
    temp_scale: float = 0.7,
    cfg_weight: float = 2.0,
) -> dict:
    """[Exact Algorithm / Mechanistic Toy] Kyutai CALM LSD 1-step map vs. CFM Euler/Midpoint (§15.2.2).

    Anchors: Chapter 15 §15.2.2, Eq. (15-8)–(15-11).
    """
    z = np.asarray(z_target, dtype=np.float64)  # (D,)
    e0 = np.asarray(eps0, dtype=np.float64)     # (D,)
    if z.shape != e0.shape or z.ndim != 1 or z.size % 2 != 0:
        raise ValueError("z_target and eps0 must be 1D even-dimensional vectors")

    # 1. Exact 1-step LSD flow-map jump from tau_src=0 to tau_dst=1
    z_lsd_1step = _lsd_rotational_flow_map(e0, 0.0, 1.0, z, omega)
    lsd_1step_err = float(np.linalg.norm(z_lsd_1step - z))

    # 2. Semigroup self-consistency check: X_{0, 0.8}(e0) == X_{0.35, 0.8}(X_{0, 0.35}(e0)) (Eq. 15-10)
    x_direct = _lsd_rotational_flow_map(e0, 0.0, 0.8, z, omega)
    x_mid = _lsd_rotational_flow_map(e0, 0.0, 0.35, z, omega)
    x_composed = _lsd_rotational_flow_map(x_mid, 0.35, 0.8, z, omega)
    semigroup_err = float(np.linalg.norm(x_direct - x_composed))

    # 3. Lagrangian PDE residual via central finite difference at tau=0.45
    tau_probe = 0.45
    h_fd = 1e-6
    x_plus = _lsd_rotational_flow_map(e0, 0.0, tau_probe + h_fd, z, omega)
    x_minus = _lsd_rotational_flow_map(e0, 0.0, tau_probe - h_fd, z, omega)
    dx_dtau_num = (x_plus - x_minus) / (2.0 * h_fd)
    x_probe = _lsd_rotational_flow_map(e0, 0.0, tau_probe, z, omega)
    b_probe = _lsd_instantaneous_velocity(x_probe, tau_probe, z, omega)
    lagrangian_pde_err = float(np.linalg.norm(dx_dtau_num - b_probe))

    # 4. Multi-step CFM Euler & Midpoint (RK2) ODE integration along curved spiral velocity field
    def exact_v_along_path(x_cur: np.ndarray, tau: float) -> np.ndarray:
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
            x_eu = x_eu + dt * exact_v_along_path(x_eu, tau_cur)
            k1 = exact_v_along_path(x_mp, tau_cur)
            k2 = exact_v_along_path(x_mp + 0.5 * dt * k1, tau_cur + 0.5 * dt)
            x_mp = x_mp + dt * k2
        cfm_errors[n_steps] = {
            "euler_err": float(np.linalg.norm(x_eu - z)),
            "midpoint_err": float(np.linalg.norm(x_mp - z)),
        }

    # 5. Pocket-TTS Gaussian temperature prior scaling & Latent CFG (Eq. 15-11)
    temp_std = math.sqrt(temp_scale)
    e_scaled = temp_std * e0
    z_uncond = np.zeros_like(z)
    v_uncond = _lsd_instantaneous_velocity(e_scaled, 0.25, z_uncond, omega)
    v_cond = _lsd_instantaneous_velocity(e_scaled, 0.25, z, omega)
    v_cfg = v_uncond + cfg_weight * (v_cond - v_uncond)

    # 6. CPU Real-Time Factor (RTF) budget for Pocket-TTS (12.5 Hz = 80 ms frame)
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
# 4. OpenBMB VoxCPM2: Asymmetric 16->48 kHz AudioVAE V2 & FSQ (§15.2.3)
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
    """[Exact Algorithm] VoxCPM2 (2606.06928) asymmetric AudioVAE V2 & 512-d FSQ (§15.2.3, Eq. 15-12)."""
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
    """[Exact Algorithm] Semi-discrete FSQ bottleneck q = round(floor(L/2) * tanh(h)) with STE (§15.2.3)."""
    x = np.asarray(h, dtype=np.float64)  # (..., D)
    if levels < 3 or levels % 2 == 0:
        raise ValueError("VoxCPM2 FSQ uses an odd integer number of levels >= 3 (e.g., L=9)")
    half = float(levels // 2)
    bounded = half * np.tanh(x)          # (..., D) in (-half, +half)
    q = np.round(bounded)                # (..., D) integer grid in [-half, +half]
    # Straight-Through Estimator: forward equals q while autodiff gradient flows through bounded
    q_ste = bounded + (q - bounded)
    unique_used = int(np.unique(q).size)
    return {
        "q": q,
        "q_ste": q_ste,
        "quant_mse": float(np.mean((q - bounded) ** 2)),
        "unique_levels_used": unique_used,
    }
