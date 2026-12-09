"""Chapter 8 pure-NumPy numerical core: Audio-Visual DeSync estimator, Scaled RoPE,
Audio Sink Token, Meta SAM Audio dual-stem DAC-VAE energy conservation & SI-SDR,
CLAP/SAJ best-of-k candidate reranking, and closed-form Fréchet distance (FAD).

Every public kernel maps directly to numbered equations and sections in Chapter 8
(``chapters/08_music-sfx-av-generation.md`` §8.3–§8.4):
  1. §8.3.1 Eq. (8-12)–(8-15): Log-spectral-flux onset envelope, normalized cross-correlation
     DeSync lag estimator, parabolic sub-frame interpolation & ITU-R BT.1359 window
     [Exact Algorithm].
  2. §8.3.1 & §8.3.3 Eq. (8-16): Heterogeneous-rate Scaled RoPE phase alignment & Identity-RoPE
     Audio Sink Token attention [Exact Algorithm].
  3. §8.4.2–§8.4.3 Eq. (8-17)–(8-21): Meta SAM Audio 25 Hz DAC-VAE dual-stem packing/unpacking,
     exact scale-invariant SI-SDR, linear conservation projection & audit [Exact Algorithm],
     plus 16-step Midpoint CFG dual-stem ODE sampler [Mechanistic Toy].
  4. §8.4.3 Eq. (8-22) & Metric Box #3: CLAP+SAJ best-of-k candidate reranking & closed-form
     Gaussian Fréchet Audio Distance (FAD) [Exact Algorithm].
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from codes.chapters.ch00.core.math_foundations import stft_1d
from codes.chapters.ch08.core.flow_matching_dit import integrate_ode_trajectory


def _as_finite_float_array(arr: np.ndarray | list | float, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    out = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite numbers")
    return out


# ---------------------------------------------------------------------------
# 1. Audio-Visual Cross-Correlation Onset DeSync Estimator (ms)
# ---------------------------------------------------------------------------

def compute_onset_envelope(
    signal: np.ndarray,
    sample_rate: int,
    frame_rate_hz: float = 100.0,
    n_fft: int = 512,
) -> np.ndarray:
    """Half-wave rectified log-spectral flux onset envelope at frame_rate_hz.

    Implements Ch 8 §8.3.1 Eq. (8-13).
    Epistemic badge: [Exact Algorithm].
    """
    sig = _as_finite_float_array(signal, "signal")  # (N_samples,)
    if sig.ndim != 1 or sig.size < n_fft:
        raise ValueError("signal must be 1D with length >= n_fft")
    if sample_rate <= 0 or frame_rate_hz <= 0.0:
        raise ValueError("sample_rate and frame_rate_hz must be positive")

    hop = max(1, int(round(sample_rate / frame_rate_hz)))
    # Pad half a window on both sides so frame index ell aligns centered on ell * hop
    pad = n_fft // 2
    padded = np.pad(sig, (pad, pad), mode="constant")  # (N_samples + n_fft,)
    spec = stft_1d(padded, n_fft=n_fft, hop_length=hop)  # (F, T)
    # Log compression prevents a single loud low-frequency mode from drowning crisp attack transients.
    log_mag = np.log1p(10.0 * np.abs(spec))  # (F, T)
    diff = np.diff(log_mag, axis=1, prepend=log_mag[:, :1])  # (F, T)
    flux = np.mean(np.maximum(diff, 0.0), axis=0)  # (T,)
    return flux


def estimate_av_desync_ms(
    visual_onset_env: np.ndarray,
    audio_onset_env: np.ndarray,
    frame_rate_hz: float = 100.0,
    max_lag_ms: float = 400.0,
    sub_sample_parabolic: bool = True,
) -> dict[str, np.ndarray | float | bool]:
    """Estimate signed audio-minus-video lag in milliseconds via normalized cross-correlation.

    Implements Ch 8 §8.3.1 Eq. (8-12), (8-14), and (8-15).
    Epistemic badge: [Exact Algorithm].

    Convention:
        offset_ms > 0  ==> audio is LATE (arrives after visual impact)
        offset_ms < 0  ==> audio is EARLY (arrives before visual impact)
        ITU-R BT.1359 / human perceptual tolerance: [-45 ms, +125 ms]
        Tight Foley production target: |offset_ms| <= 50 ms
    """
    v = _as_finite_float_array(visual_onset_env, "visual_onset_env")
    a = _as_finite_float_array(audio_onset_env, "audio_onset_env")
    if v.ndim != 1 or a.ndim != 1:
        raise ValueError("visual_onset_env and audio_onset_env must be 1D")
    if frame_rate_hz <= 0.0 or max_lag_ms <= 0.0:
        raise ValueError("frame_rate_hz and max_lag_ms must be > 0")

    n = min(v.size, a.size)
    if n < 4:
        raise ValueError("onset envelopes must have length >= 4")
    v = v[:n] - np.mean(v[:n])
    a = a[:n] - np.mean(a[:n])
    v_norm = float(np.linalg.norm(v))
    a_norm = float(np.linalg.norm(a))
    if v_norm < 1e-12 or a_norm < 1e-12:
        raise ValueError("onset envelopes must have non-zero variance")

    max_lag_frames = min(n - 2, int(math.ceil(max_lag_ms * frame_rate_hz / 1000.0)))
    lags = np.arange(-max_lag_frames, max_lag_frames + 1, dtype=int)
    corr = np.empty(lags.size, dtype=np.float64)
    denom = v_norm * a_norm

    # Positive lag k means audio(t + k) correlates with visual(t) -> audio delayed by +k frames
    for idx, k in enumerate(lags):
        if k >= 0:
            corr[idx] = float(np.dot(v[: n - k], a[k:n])) / denom
        else:
            corr[idx] = float(np.dot(v[-k:n], a[: n + k])) / denom

    best_i = int(np.argmax(corr))
    best_lag_f = float(lags[best_i])
    peak_val = float(corr[best_i])

    if sub_sample_parabolic and 0 < best_i < lags.size - 1:
        y_m, y_0, y_p = corr[best_i - 1], corr[best_i], corr[best_i + 1]
        denom_p = (y_m - 2.0 * y_0 + y_p)
        if abs(denom_p) > 1e-15:
            delta = 0.5 * (y_m - y_p) / denom_p
            if abs(delta) <= 0.5:
                best_lag_f += float(delta)

    ms_per_frame = 1000.0 / frame_rate_hz
    offset_ms = best_lag_f * ms_per_frame
    lags_ms = lags.astype(np.float64) * ms_per_frame
    in_human = (-45.0 <= offset_ms <= 125.0)
    in_foley = (abs(offset_ms) <= 50.0)

    return {
        "offset_ms": float(offset_ms),
        "abs_desync_ms": float(abs(offset_ms)),
        "peak_corr": peak_val,
        "within_human_tolerance": bool(in_human),
        "within_foley_target": bool(in_foley),
        "lags_ms": lags_ms,
        "corr_curve": corr,
    }


# ---------------------------------------------------------------------------
# 2. Scaled RoPE for Heterogeneous AV Frame Rates & Audio Sink Token
# ---------------------------------------------------------------------------

def scaled_rope_av_phase_alignment(
    audio_fps: float,
    video_fps: float,
    dim: int,
    real_time_s: float,
    base: float = 10000.0,
) -> dict[str, float]:
    """Verify Scaled RoPE phase alignment between heterogeneous video & audio clocks.

    Implements Ch 8 §8.3.1 Eq. (8-16).
    Epistemic badge: [Exact Algorithm].

    For a shared physical wall-clock timestamp real_time_s:
        video token index  p_v = video_fps * real_time_s
        audio token index  p_a = audio_fps * real_time_s
    Scaling audio rotary frequencies by (video_fps / audio_fps) gives:
        theta_a * p_a = (theta_v * video_fps / audio_fps) * (audio_fps * real_time_s)
                      = theta_v * p_v
    resulting in exact zero phase mismatch at any wall-clock time.
    """
    if audio_fps <= 0.0 or video_fps <= 0.0 or dim < 2 or dim % 2 != 0:
        raise ValueError("invalid audio_fps, video_fps, or even dim")
    half = dim // 2
    theta_v = base ** (-2.0 * np.arange(half, dtype=np.float64) / dim)
    theta_a_scaled = theta_v * (video_fps / audio_fps)

    p_v = video_fps * real_time_s
    p_a = audio_fps * real_time_s

    phase_v = theta_v * p_v
    phase_a_unscaled = theta_v * p_a
    phase_a_scaled = theta_a_scaled * p_a

    # Wrap angle difference to [-pi, pi]
    def _max_wrapped_err(a: np.ndarray, b: np.ndarray) -> float:
        diff = np.angle(np.exp(1j * (a - b)))
        return float(np.max(np.abs(diff)))

    return {
        "scaled_max_phase_err_rad": _max_wrapped_err(phase_a_scaled, phase_v),
        "unscaled_max_phase_err_rad": _max_wrapped_err(phase_a_unscaled, phase_v),
        "rate_ratio": float(audio_fps / video_fps),
        "video_pos": float(p_v),
        "audio_pos": float(p_a),
    }


def audio_sink_token_attention(
    q: np.ndarray,
    k_content: np.ndarray,
    v_content: np.ndarray,
    k_sink: np.ndarray | None = None,
    v_sink: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Single-head scaled dot-product attention with optional Identity-RoPE Audio Sink Token.

    Implements Ch 8 §8.3.3 streaming Audio Sink Token attention absorption.
    Epistemic badge: [Exact Algorithm].

    When content audio keys have weak alignment with query q (e.g., silence or off-screen
    segments), standard softmax forces 100% weight onto noisy tokens; prepending a zero-
    rotation sink key k_sink with near-zero value v_sink absorbs surplus probability mass.
    """
    q_arr = _as_finite_float_array(q, "q")  # (L_q, D)
    kc = _as_finite_float_array(k_content, "k_content")  # (L_k, D)
    vc = _as_finite_float_array(v_content, "v_content")  # (L_k, D_v)
    if q_arr.ndim != 2 or kc.ndim != 2 or vc.ndim != 2:
        raise ValueError("q, k_content, v_content must be 2D (L, D)")
    d = q_arr.shape[1]
    if kc.shape[1] != d or vc.shape[0] != kc.shape[0]:
        raise ValueError("dimension mismatch in attention inputs")

    if k_sink is not None and v_sink is not None:
        ks = _as_finite_float_array(k_sink, "k_sink").reshape(1, d)  # (1, D)
        vs = _as_finite_float_array(v_sink, "v_sink").reshape(1, vc.shape[1])  # (1, D_v)
        k_all = np.concatenate([ks, kc], axis=0)  # (L_k + 1, D)
        v_all = np.concatenate([vs, vc], axis=0)  # (L_k + 1, D_v)
        has_sink = True
    else:
        k_all, v_all = kc, vc
        has_sink = False

    logits = (q_arr @ k_all.T) / math.sqrt(d)  # (L_q, L_all)
    logits = logits - np.max(logits, axis=-1, keepdims=True)  # max-shift prevents exp overflow
    weights = np.exp(logits)  # (L_q, L_all)
    weights /= np.sum(weights, axis=-1, keepdims=True)
    out = weights @ v_all  # (L_q, D_v)
    sink_mass = float(np.mean(weights[:, 0])) if has_sink else 0.0
    content_mass = float(np.mean(np.sum(weights[:, 1:], axis=1))) if has_sink else 1.0
    return {
        "out": out,
        "weights": weights,
        "mean_sink_mass": sink_mass,
        "mean_content_mass": content_mass,
        "out_norm": float(np.linalg.norm(out)),
    }


# ---------------------------------------------------------------------------
# 3. SI-SDR, Meta SAM Audio Dual-Stem DAC-VAE Packing & Energy Conservation
# ---------------------------------------------------------------------------

def si_sdr_db(
    reference: np.ndarray,
    estimate: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Exact Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB.

    Implements Ch 8 §8.4.3 Eq. (8-19)–(8-20).
    Epistemic badge: [Exact Algorithm].

    Zero-mean convention (standard in BSS/separation benchmarks) ensures DC offset
    invariance and strict scale invariance: SI-SDR(s, c * s_hat) == SI-SDR(s, s_hat)
    for any non-zero c. A zero / constant estimate returns -inf.
    """
    ref = _as_finite_float_array(reference, "reference").ravel()
    est = _as_finite_float_array(estimate, "estimate").ravel()
    if ref.shape != est.shape or ref.size == 0:
        raise ValueError("reference and estimate must be non-empty arrays of identical length")
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and strictly positive")

    ref_zm = ref - np.mean(ref)
    est_zm = est - np.mean(est)
    ref_norm = float(np.linalg.norm(ref_zm))
    if ref_norm * ref_norm < eps:
        raise ValueError("reference signal has near-zero energy")

    est_norm = float(np.linalg.norm(est_zm))
    if est_norm == 0.0:
        return -float("inf")

    # Normalize both zero-mean signals to unit L2 norm BEFORE projection so
    # SI-SDR is strictly scale-invariant across arbitrary magnitudes (e.g. 1e-6 * ref).
    ref_hat = ref_zm / ref_norm
    est_hat = est_zm / est_norm
    alpha = float(np.dot(est_hat, ref_hat))
    s_target = alpha * ref_hat
    e_noise = est_hat - s_target
    target_power = float(np.dot(s_target, s_target))
    noise_power = float(np.dot(e_noise, e_noise))
    if target_power == 0.0:
        return -float("inf")
    return float(10.0 * math.log10(target_power / max(noise_power, eps)))


def dac_vae_dual_stem_pack(z_tgt: np.ndarray, z_res: np.ndarray) -> np.ndarray:
    """Pack SAM Audio target + residual 25 Hz DAC-VAE latents: (T, D) + (T, D) -> (T, 2D).

    Implements Ch 8 §8.4.2 Eq. (8-17) channel concatenation x_1 = [z_tgt || z_res].
    Epistemic badge: [Exact Algorithm].
    """
    zt = _as_finite_float_array(z_tgt, "z_tgt")  # (T, D)
    zr = _as_finite_float_array(z_res, "z_res")  # (T, D)
    if zt.ndim != 2 or zr.shape != zt.shape:
        raise ValueError("z_tgt and z_res must have identical 2D shape (T, D)")
    return np.concatenate([zt, zr], axis=-1)  # (T, 2D)


def dac_vae_dual_stem_unpack(x_concat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack SAM Audio concatenated latent (T, 2D) -> (z_tgt (T, D), z_res (T, D)).

    Implements Ch 8 §8.4.2 Eq. (8-17) inverse split.
    Epistemic badge: [Exact Algorithm].
    """
    xc = _as_finite_float_array(x_concat, "x_concat")  # (T, 2D)
    if xc.ndim != 2 or xc.shape[1] % 2 != 0:
        raise ValueError("x_concat must have 2D shape (T, 2D)")
    d = xc.shape[1] // 2
    return xc[:, :d], xc[:, d:]  # (T, D), (T, D)


def project_mixture_consistent_dual_stem(
    mixture: np.ndarray,
    est_tgt: np.ndarray,
    est_res: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project unconstrained dual-stem estimates onto exact linear conservation s_tgt + s_res = mix.

    Implements Ch 8 §8.4.3 Eq. (8-21) minimum-L2 projection onto the mixture hyperplane.
    Epistemic badge: [Exact Algorithm].
    """
    mix = _as_finite_float_array(mixture, "mixture")  # (...)
    st = _as_finite_float_array(est_tgt, "est_tgt")  # (...)
    sr = _as_finite_float_array(est_res, "est_res")  # (...)
    if not (mix.shape == st.shape == sr.shape):
        raise ValueError("mixture, est_tgt, est_res must share identical shape")
    # Splitting the conservation residual 50/50 minimizes ||s_t' - s_t||^2 + ||s_r' - s_r||^2.
    delta = mix - (st + sr)
    return st + 0.5 * delta, sr + 0.5 * delta


def dual_stem_energy_conservation_audit(
    mixture: np.ndarray,
    est_tgt: np.ndarray,
    est_res: np.ndarray,
    ref_tgt: np.ndarray | None = None,
    ref_res: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Audit SAM Audio dual-stem waveform/latent mixture conservation, bleed, and SI-SDR.

    Implements Ch 8 §8.4.3 Eq. (8-19)–(8-21).
    Epistemic badge: [Exact Algorithm].
    """
    mix = _as_finite_float_array(mixture, "mixture").ravel()
    st = _as_finite_float_array(est_tgt, "est_tgt").ravel()
    sr = _as_finite_float_array(est_res, "est_res").ravel()
    if not (mix.shape == st.shape == sr.shape):
        raise ValueError("mixture, est_tgt, est_res must have identical length")

    recon_mix = st + sr
    cons_err_vec = mix - recon_mix
    mix_norm = float(np.linalg.norm(mix)) + eps
    cons_rel_l2 = float(np.linalg.norm(cons_err_vec)) / mix_norm
    cons_snr_db = float(10.0 * math.log10((float(np.dot(mix, mix)) + eps) / (float(np.dot(cons_err_vec, cons_err_vec)) + eps)))

    e_mix = float(np.dot(mix, mix)) + eps
    e_tgt = float(np.dot(st, st))
    e_res = float(np.dot(sr, sr))
    cross_term = 2.0 * float(np.dot(st, sr))
    energy_balance_ratio = (e_tgt + e_res + cross_term) / e_mix

    report: dict[str, float] = {
        "consistency_rel_l2": cons_rel_l2,
        "consistency_snr_db": cons_snr_db,
        "energy_balance_ratio": float(energy_balance_ratio),
        "target_energy_frac": float(e_tgt / e_mix),
        "residual_energy_frac": float(e_res / e_mix),
    }
    if ref_tgt is not None:
        rt = _as_finite_float_array(ref_tgt, "ref_tgt").ravel()
        sisdr_mix = si_sdr_db(rt, mix, eps=eps)
        sisdr_tgt = si_sdr_db(rt, st, eps=eps)
        report["mix_sisdr_db"] = sisdr_mix
        report["target_sisdr_db"] = sisdr_tgt
        report["target_sisdri_db"] = float(sisdr_tgt - sisdr_mix)
    if ref_res is not None:
        rr = _as_finite_float_array(ref_res, "ref_res").ravel()
        report["residual_sisdr_db"] = si_sdr_db(rr, sr, eps=eps)
        # Bleed-through of residual into estimated target (projection energy ratio)
        rr_norm_sq = float(np.dot(rr, rr)) + eps
        bleed_coeff = float(np.dot(st, rr)) / rr_norm_sq
        report["residual_bleed_ratio"] = float((bleed_coeff ** 2 * rr_norm_sq) / (e_tgt + eps))
    return report


def encode_span_anchor_prompts(
    n_frames: int,
    frame_rate_hz: float,
    spans_sec: Sequence[tuple[float, float]],
    embed_dim: int = 16,
) -> dict[str, np.ndarray | int]:
    """Encode Meta SAM Audio frame-level temporal span prompts ('+' active vs '<sil>').

    Implements Ch 8 §8.4.2 temporal span conditioning channel.
    Epistemic badge: [Exact Algorithm].
    """
    if n_frames < 1 or frame_rate_hz <= 0.0 or embed_dim < 2:
        raise ValueError("invalid span prompt parameters")
    frame_times = (np.arange(n_frames, dtype=np.float64) + 0.5) / frame_rate_hz
    active = np.zeros(n_frames, dtype=int)
    for start_s, end_s in spans_sec:
        if end_s < start_s:
            raise ValueError("span end_s must be >= start_s")
        active[(frame_times >= start_s) & (frame_times <= end_s)] = 1

    # Deterministic orthogonal-like anchor embeddings for '+' (1) and '<sil>' (0)
    emb = np.zeros((n_frames, embed_dim), dtype=np.float64)
    pos_vec = np.ones(embed_dim, dtype=np.float64) / math.sqrt(embed_dim)
    sil_vec = np.where(np.arange(embed_dim) % 2 == 0, 1.0, -1.0) / math.sqrt(embed_dim)
    emb[active == 1] = pos_vec
    emb[active == 0] = sil_vec
    return {
        "active_mask": active,
        "n_active_frames": int(np.sum(active)),
        "embeddings": emb,
    }


def sam_audio_dual_stem_ode_sample(
    z_tgt_true: np.ndarray,
    z_res_true: np.ndarray,
    z_0_dual: np.ndarray,
    n_steps: int = 16,
    cfg_scale: float = 3.0,
    method: str = "midpoint",
    curvature_eps: float = 0.25,
) -> dict[str, np.ndarray | float]:
    """Toy 16-step Midpoint ODE sampler simulating SAM Audio [target || residual] CFG flow.

    Implements Ch 8 §8.4.2 Eq. (8-17)–(8-18) dual-stem flow sampling & NFE accounting.
    Epistemic badge: [Mechanistic Toy] (analytic curved velocity field around OT-CFM bridge).

    Uses a mild nonlinear velocity perturbation (curvature_eps) around the OT-CFM
    conditional field so step-count & Euler-vs-Midpoint accuracy differences are faithful.
    """
    x1 = dac_vae_dual_stem_pack(z_tgt_true, z_res_true)
    x0 = _as_finite_float_array(z_0_dual, "z_0_dual")
    if x0.shape != x1.shape:
        raise ValueError("z_0_dual must match packed shape (T, 2D)")
    # Unconditional target drifts toward symmetric 50/50 mixture split; conditional steers cleanly
    d = x1.shape[1] // 2
    z_avg = 0.5 * (z_tgt_true + z_res_true)
    x1_uncond = dac_vae_dual_stem_pack(z_avg, z_avg)

    def v_cfg(x_cur: np.ndarray, tau: float) -> np.ndarray:
        x_lin_c = (1.0 - tau) * x0 + tau * x1
        x_lin_u = (1.0 - tau) * x0 + tau * x1_uncond
        # Zero-mean curved path: z_exact(tau) = x_lin_c + amp * sin^2(pi * tau) * roll(x1 - x0)
        # Derivative d/dtau [sin^2(pi*tau)] = pi * sin(2*pi*tau), integrating cleanly to 0 at tau=1
        swirl = curvature_eps * math.pi * math.sin(2.0 * math.pi * tau) * np.roll(x1 - x0, shift=1, axis=-1)
        z_arc_c = x_lin_c + curvature_eps * (math.sin(math.pi * tau) ** 2) * np.roll(x1 - x0, shift=1, axis=-1)
        v_c = (x1 - x0) + swirl + 0.5 * (x_cur - z_arc_c)
        v_u = (x1_uncond - x0) + 0.5 * swirl + 0.5 * (x_cur - x_lin_u)
        scale_eff = 1.0 + 0.04 * (cfg_scale - 1.0)
        return v_u + scale_eff * (v_c - v_u)

    traj = integrate_ode_trajectory(x0, v_cfg, n_steps=n_steps, method=method)
    z_tgt_est, z_res_est = dac_vae_dual_stem_unpack(traj[-1])
    rmse = float(np.sqrt(np.mean((traj[-1] - x1) ** 2)))
    return {
        "z_tgt_est": z_tgt_est,
        "z_res_est": z_res_est,
        "x_final": traj[-1],
        "latent_rmse": rmse,
        "nfe": n_steps * (2 if method == "midpoint" else 1) * 2,  # *2 for CFG cond+uncond
    }


# ---------------------------------------------------------------------------
# 4. Candidate Reranking Selector (CLAP + SAM-Audio-Judge top-k)
# ---------------------------------------------------------------------------

def rerank_candidates_clap_saj(
    candidate_embeds: np.ndarray,
    prompt_embed: np.ndarray,
    saj_scores: np.ndarray,
    w_clap: float = 0.5,
    w_saj: float = 0.5,
    top_k: int = 1,
    eps: float = 1e-12,
) -> dict[str, np.ndarray | int | float]:
    """Rank k separation/generation candidates via combined CLAP cosine + SAJ judge score.

    Implements Ch 8 §8.4.3 Eq. (8-22) test-time Best-of-k reranking.
    Epistemic badge: [Exact Algorithm].

    Args:
        candidate_embeds: Shape (K, D) audio embeddings for K stochastic candidates.
        prompt_embed: Shape (D,) text/visual prompt embedding.
        saj_scores: Shape (K,) perceptual judge scores (e.g. SAM-Audio-Judge in [0, 1] or z-scored).
        w_clap, w_saj: Non-negative fusion weights.
        top_k: Number of top candidates to return.
    """
    cands = _as_finite_float_array(candidate_embeds, "candidate_embeds")
    prompt = _as_finite_float_array(prompt_embed, "prompt_embed")
    saj = _as_finite_float_array(saj_scores, "saj_scores")
    if cands.ndim != 2 or prompt.ndim != 1 or saj.ndim != 1:
        raise ValueError("invalid dimensions for candidate reranking")
    k_num, d = cands.shape
    if prompt.shape[0] != d or saj.shape[0] != k_num:
        raise ValueError("candidate count or embedding dimension mismatch")
    if not isinstance(top_k, int) or not (1 <= top_k <= k_num):
        raise ValueError("top_k must satisfy 1 <= top_k <= K")
    if w_clap < 0.0 or w_saj < 0.0 or (w_clap + w_saj) <= 0.0:
        raise ValueError("weights must be non-negative with positive sum")

    c_norm = np.linalg.norm(cands, axis=1) + eps
    p_norm = float(np.linalg.norm(prompt)) + eps
    clap_cos = (cands @ prompt) / (c_norm * p_norm)

    # Normalize each axis to comparable scale if k > 1, else keep raw
    total_w = w_clap + w_saj
    combined = (w_clap * clap_cos + w_saj * saj) / total_w
    order = np.argsort(-combined, kind="mergesort")
    top_indices = order[:top_k]

    return {
        "clap_scores": clap_cos,
        "saj_scores": saj,
        "combined_scores": combined,
        "ranked_indices": order,
        "top_indices": top_indices,
        "best_index": int(top_indices[0]),
        "best_score": float(combined[top_indices[0]]),
        "mean_score": float(np.mean(combined)),
        "rerank_gain": float(combined[top_indices[0]] - np.mean(combined)),
    }


# ---------------------------------------------------------------------------
# 5. Closed-Form Fréchet Gaussian Distance (Mathematical Core of FAD)
# ---------------------------------------------------------------------------

def frechet_gaussian_distance(
    mu_r: np.ndarray,
    cov_r: np.ndarray,
    mu_g: np.ndarray,
    cov_g: np.ndarray,
) -> float:
    """Exact Fréchet distance between N(mu_r, cov_r) and N(mu_g, cov_g).

    Implements Ch 8 §8.3 / Minimal Operational Metric Box #3 closed-form FAD:
        d_F^2 = ||mu_r - mu_g||_2^2 + Tr(cov_r + cov_g - 2 (cov_r^{1/2} cov_g cov_r^{1/2})^{1/2})
    Epistemic badge: [Exact Algorithm].

    Uses symmetric eigendecomposition so the PSD matrix square root stays real and stable.
    """
    mr = _as_finite_float_array(mu_r, "mu_r").ravel()  # (D,)
    mg = _as_finite_float_array(mu_g, "mu_g").ravel()  # (D,)
    cr = _as_finite_float_array(cov_r, "cov_r")  # (D, D)
    cg = _as_finite_float_array(cov_g, "cov_g")  # (D, D)
    d = mr.size
    if mg.size != d or cr.shape != (d, d) or cg.shape != (d, d):
        raise ValueError("mean/covariance shape mismatch")

    # Symmetrize covariances and compute Tr((C_r^{1/2} C_g C_r^{1/2})^{1/2}) via eigh so no complex drift occurs.
    cr_sym = 0.5 * (cr + cr.T)  # (D, D)
    cg_sym = 0.5 * (cg + cg.T)  # (D, D)
    evals_r, evecs_r = np.linalg.eigh(cr_sym)
    if np.min(evals_r) < -1e-9:
        raise ValueError("cov_r must be positive semi-definite")
    evals_g_check = np.linalg.eigvalsh(cg_sym)
    if np.min(evals_g_check) < -1e-9:
        raise ValueError("cov_g must be positive semi-definite")

    sqrt_r = (evecs_r * np.sqrt(np.maximum(evals_r, 0.0))) @ evecs_r.T
    inner = sqrt_r @ cg_sym @ sqrt_r
    inner = 0.5 * (inner + inner.T)
    evals_in = np.linalg.eigvalsh(inner)
    tr_covmean = float(np.sum(np.sqrt(np.maximum(evals_in, 0.0))))

    diff = mr - mg
    dist_sq = float(np.dot(diff, diff) + np.trace(cr_sym) + np.trace(cg_sym) - 2.0 * tr_covmean)
    return float(max(dist_sq, 0.0))
