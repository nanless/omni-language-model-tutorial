"""Chapter 18 core sub-module 2: Avatar rendering stability, barge-in & AV perception.

Textbook anchor: Chapter 18 §18.2.2–17.2.4 (Eq. 18-8..17-11) & §18.3 (Eq. 18-12..17-14)
  - §18.2.2: Long-horizon AR error random-walk drift vs. Dual-Anchor Temporal Forcing
    stationary variance bound (Eq. 18-8..17-10)
  - §18.2.4: Full-duplex barge-in speaking-to-listening motion cross-fade (Eq. 18-11) and
    causal prosody-driven dyadic backchannel listener head-nodding
  - §18.3.1: Multi-face Active Speaker Detection (ASD) Bayesian log-odds fusion (Eq. 18-12)
  - §18.3.2: Audio-Visual ASR noise resilience and homophene viseme ambiguity floor (Eq. 18-13..17-14)

Epistemic classification:
  - [Exact Algorithm]: barge_in_motion_crossfade, av_asd_fusion_score
  - [Mechanistic Toy]: dual_anchor_drift_simulation, dyadic_listener_backchannel_response
  - [Stylized Curve]: av_asr_noise_resilience

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from codes.chapters.ch18.core.multiclock_sync import _as_finite_array, _require_finite_scalar

__all__ = [
    "av_asd_fusion_score",
    "av_asr_noise_resilience",
    "barge_in_motion_crossfade",
    "dual_anchor_drift_simulation",
    "dyadic_listener_backchannel_response",
]


def dual_anchor_drift_simulation(
    n_frames: int,
    *,
    step_sigma: float = 0.025,
    anchor_alpha: float = 0.18,
    dim: int = 8,
    n_trials: int = 64,
    seed: int = 1704,
) -> dict:
    """[Mechanistic Toy] Open-loop AR drift vs. Dual-Anchor Temporal Forcing stability.

    Textbook anchor: Ch 18 §18.2.2, Eq. (18-8)–(18-10), Experiment E18-04.
    Open-loop AR error random walk e_{t+1} = e_t + eps_t diverges as sigma * sqrt(t),
    whereas dual-anchor contraction e_{t+1} = (1 - alpha) e_t + eps_t converges to the
    exact stationary floor sigma / sqrt(1 - (1 - alpha)^2).
    """
    if not isinstance(n_frames, int) or n_frames < 2:
        raise ValueError("n_frames must be an integer >= 2")
    sigma = _require_finite_scalar(step_sigma, "step_sigma", min_val=0.0, strict_min=True)
    alpha = _require_finite_scalar(anchor_alpha, "anchor_alpha", min_val=0.0, strict_min=True)
    if alpha >= 1.0:
        raise ValueError("anchor_alpha must be in (0, 1)")

    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, size=(n_trials, n_frames, dim))  # (B, T, D)

    # Eq. (18-8): open-loop AR accumulates identity/pose error without restoring force.
    e_ar = np.cumsum(eps, axis=1)  # (B, T, D)
    ar_rms_curve = np.sqrt(np.mean(e_ar ** 2, axis=(0, 2)))  # (T,)

    # Eq. (18-9): dual-anchor contraction pulls latent state back toward identity reference.
    decay = 1.0 - alpha
    e_da = np.zeros_like(eps)  # (B, T, D)
    state = np.zeros((n_trials, dim), dtype=np.float64)  # (B, D)
    for t in range(n_frames):
        state = decay * state + eps[:, t, :]
        e_da[:, t, :] = state
    da_rms_curve = np.sqrt(np.mean(e_da ** 2, axis=(0, 2)))  # (T,)

    # Eq. (18-10): closed-form geometric series variance bound vs. empirical Monte Carlo curves.
    t_grid = np.arange(1, n_frames + 1, dtype=np.float64)  # (T,)
    theory_ar_rms = sigma * np.sqrt(t_grid)
    theory_da_asymp_rms = sigma / math.sqrt(1.0 - decay ** 2)
    theory_da_curve = theory_da_asymp_rms * np.sqrt(1.0 - decay ** (2.0 * t_grid))

    return {
        "n_frames": n_frames,
        "ar_rms_curve": ar_rms_curve,
        "dual_anchor_rms_curve": da_rms_curve,
        "theory_ar_final_rms": float(theory_ar_rms[-1]),
        "theory_da_asymp_rms": theory_da_asymp_rms,
        "theory_da_final_rms": float(theory_da_curve[-1]),
        "ar_final_rms": float(ar_rms_curve[-1]),
        "dual_anchor_final_rms": float(da_rms_curve[-1]),
        "drift_reduction_ratio": float(ar_rms_curve[-1] / max(da_rms_curve[-1], 1e-12)),
    }


def barge_in_motion_crossfade(
    speaking_traj: np.ndarray,
    listening_traj: np.ndarray,
    *,
    interrupt_frame: int,
    fps: float = 25.0,
    fade_ms: float = 120.0,
    lookahead_frames: int = 8,
    mode: str = "damped_cosine",
) -> dict:
    """[Exact Algorithm] Blend speaking viseme trajectory into listening pose on barge-in.

    Textbook anchor: Ch 18 §18.2.4, Eq. (18-11), Experiment E18-05.
    Modes:
      - "hard_drop":     instant switch at interrupt_frame (violent jaw snap-freeze jerk)
      - "drain_queue":   drains lookahead_frames after audio flush (uncanny silent mouthing)
      - "damped_cosine": C1-smooth raised-cosine blend over fade_ms avoiding both artifacts
    """
    spk = _as_finite_array(speaking_traj, "speaking_traj", ndim=2)  # (T, D)
    lst = _as_finite_array(listening_traj, "listening_traj", ndim=2)  # (T, D)
    if spk.shape != lst.shape:
        raise ValueError("speaking_traj and listening_traj must share shape (T, D)")
    t_len = spk.shape[0]
    if not (1 <= interrupt_frame < t_len - 1):
        raise ValueError("interrupt_frame must lie strictly inside (0, T-1)")
    fps = _require_finite_scalar(fps, "fps", min_val=0.0, strict_min=True)
    fade_ms = _require_finite_scalar(fade_ms, "fade_ms", min_val=0.0)
    if mode not in ("hard_drop", "drain_queue", "damped_cosine"):
        raise ValueError(f"Unsupported mode: {mode}")

    frame_ms = 1000.0 / fps
    out = np.empty_like(spk)  # (T, D)
    out[:interrupt_frame] = spk[:interrupt_frame]

    if mode == "hard_drop":
        out[interrupt_frame:] = lst[interrupt_frame:]
        silent_mouthing_ms = 0.0
        fade_frames = 0
    elif mode == "drain_queue":
        drain_end = min(t_len, interrupt_frame + lookahead_frames)
        out[interrupt_frame:drain_end] = spk[interrupt_frame:drain_end]
        out[drain_end:] = lst[drain_end:]
        silent_mouthing_ms = (drain_end - interrupt_frame) * frame_ms
        fade_frames = 0
    else:  # damped_cosine
        fade_frames = max(1, int(round(fade_ms / frame_ms)))
        fade_end = min(t_len, interrupt_frame + fade_frames)
        k_actual = fade_end - interrupt_frame
        # Eq. (18-11): raised cosine strictly inside (0, 1) eliminates endpoint velocity spikes.
        u = np.linspace(1.0 / (k_actual + 1), k_actual / (k_actual + 1), k_actual)  # (K,)
        w = 0.5 * (1.0 - np.cos(np.pi * u))[:, None]  # (K, 1)
        out[interrupt_frame:fade_end] = (1.0 - w) * spk[interrupt_frame:fade_end] + w * lst[interrupt_frame:fade_end]
        out[fade_end:] = lst[fade_end:]
        silent_mouthing_ms = 0.5 * k_actual * frame_ms

    vel = np.linalg.norm(np.diff(out, axis=0), axis=-1)  # (T-1,)
    acc = np.linalg.norm(np.diff(out, n=2, axis=0), axis=-1)  # (T-2,)
    win_start = max(0, interrupt_frame - 1)
    win_end_v = min(vel.size, interrupt_frame + max(lookahead_frames, fade_frames) + 2)
    win_end_a = min(acc.size, interrupt_frame + max(lookahead_frames, fade_frames) + 1)

    return {
        "mode": mode,
        "trajectory": out,
        "fade_frames": fade_frames,
        "silent_mouthing_ms": silent_mouthing_ms,
        "peak_transition_velocity": float(np.max(vel[win_start:win_end_v])),
        "peak_transition_acceleration": float(np.max(acc[win_start:win_end_a])),
    }


def dyadic_listener_backchannel_response(
    user_rms_env: np.ndarray,
    user_phrase_boundaries: np.ndarray,
    *,
    fps: float = 25.0,
    reaction_lag_ms: float = 200.0,
    nod_tau_ms: float = 280.0,
) -> dict:
    """[Mechanistic Toy] Causal prosody-driven listener head-nod vs. dead-eye loop.

    Textbook anchor: Ch 18 §18.2.4, Experiment E18-05.
    Why strictly causal convolution (mode='full'[:T]): listener animations cannot react
    to future user speech bursts; even 1 frame of symmetric smoothing leaks future audio.
    """
    rms = _as_finite_array(user_rms_env, "user_rms_env", ndim=1)  # (T,)
    bounds = _as_finite_array(user_phrase_boundaries, "user_phrase_boundaries", ndim=1)  # (T,)
    if rms.shape != bounds.shape:
        raise ValueError("user_rms_env and user_phrase_boundaries must match in length")
    fps = _require_finite_scalar(fps, "fps", min_val=0.0, strict_min=True)
    lag_frames = max(0, int(round(reaction_lag_ms * fps / 1000.0)))
    tau_frames = max(1.0, nod_tau_ms * fps / 1000.0)

    t_len = rms.size
    # Critically damped second-order causal impulse h[n] = (n/tau) * exp(1 - n/tau).
    k_len = int(round(5.0 * tau_frames)) + 1
    n_idx = np.arange(k_len, dtype=np.float64)  # (K,)
    kernel = (n_idx / tau_frames) * np.exp(1.0 - n_idx / tau_frames)

    drive = np.zeros(t_len, dtype=np.float64)  # (T,)
    if lag_frames < t_len:
        drive[lag_frames:] = bounds[: t_len - lag_frames]
    nod_dyadic = np.convolve(drive, kernel, mode="full")[:t_len]  # (T,)
    # Strictly causal 3-tap RMS entrainment (never peeks at future frames).
    nod_dyadic = nod_dyadic + 0.15 * np.convolve(
        rms, np.ones(3, dtype=np.float64) / 3.0, mode="full"
    )[:t_len]

    # Dead-eye periodic 3 s idle loop completely decoupled from user prosody.
    t_sec = np.arange(t_len, dtype=np.float64) / fps  # (T,)
    nod_loop = 0.25 * np.sin(2.0 * np.pi * t_sec / 3.0)

    def _corr_at_lag(x: np.ndarray, y: np.ndarray, lag: int) -> float:
        xs = x[: x.size - lag] if lag > 0 else x
        ys = y[lag:] if lag > 0 else y
        xs = xs - np.mean(xs)
        ys = ys - np.mean(ys)
        denom = float(np.linalg.norm(xs) * np.linalg.norm(ys))
        return float(np.dot(xs, ys) / denom) if denom > 1e-12 else 0.0

    max_eval_lag = min(t_len // 3, int(round(0.6 * fps)))
    dyadic_corrs = [_corr_at_lag(bounds, nod_dyadic, lag) for lag in range(max_eval_lag + 1)]
    loop_corrs = [_corr_at_lag(bounds, nod_loop, lag) for lag in range(max_eval_lag + 1)]

    return {
        "nod_dyadic": nod_dyadic,
        "nod_static_loop": nod_loop,
        "dyadic_peak_corr": float(max(dyadic_corrs)),
        "dyadic_peak_lag_ms": float(int(np.argmax(dyadic_corrs)) * 1000.0 / fps),
        "static_loop_peak_corr": float(max(loop_corrs)),
    }


def av_asd_fusion_score(
    audio_vad_prob: float,
    face_lip_corrs: np.ndarray,
    *,
    temperature: float = 0.20,
) -> dict:
    """[Exact Algorithm] Bayesian log-odds Active Speaker Detection across M visible faces.

    Textbook anchor: Ch 18 §18.3.1, Eq. (18-12), Experiment E18-06.
    Audio-only VAD splits probability uniformly (1/M) across faces; temperature-scaled
    softmax over audio-lip correlations concentrates attribution on the true speaker.
    """
    p_vad = _require_finite_scalar(audio_vad_prob, "audio_vad_prob", min_val=0.0)
    if p_vad > 1.0:
        raise ValueError("audio_vad_prob must be in [0, 1]")
    corrs = _as_finite_array(face_lip_corrs, "face_lip_corrs", ndim=1)  # (M,)
    if corrs.size < 1:
        raise ValueError("face_lip_corrs must have at least 1 face")
    temp = _require_finite_scalar(temperature, "temperature", min_val=0.0, strict_min=True)

    m_faces = corrs.size
    audio_only_posterior = np.full(m_faces, p_vad / m_faces, dtype=np.float64)  # (M,)

    # Eq. (18-12): max-shifted softmax prevents overflow at low temperatures.
    logits = corrs / temp
    logits -= np.max(logits)
    vis_weights = np.exp(logits)
    vis_weights /= np.sum(vis_weights)
    av_posterior = p_vad * vis_weights  # (M,)

    h_audio_only = math.log2(m_faces)
    h_av = float(-np.sum(vis_weights * np.log2(np.clip(vis_weights, 1e-12, 1.0))))
    info_gain_bits = h_audio_only - h_av

    return {
        "n_faces": m_faces,
        "audio_only_posterior": audio_only_posterior,
        "av_posterior": av_posterior,
        "selected_face": int(np.argmax(av_posterior)),
        "selected_confidence": float(np.max(av_posterior)),
        "attribution_info_gain_bits": info_gain_bits,
    }


def av_asr_noise_resilience(
    snr_db_grid: Iterable[float],
    *,
    viseme_homophene_floor: float = 0.36,
    audio_floor: float = 0.03,
    snr_mid_db: float = -2.0,
    slope: float = 0.30,
) -> dict:
    """[Stylized Curve] Audio-Only vs. Audio-Visual ASR WER across SNR + homophene floor.

    Textbook anchor: Ch 18 §18.3.2, Eq. (18-13)–(18-14), Experiment E18-06.
    As SNR -> -inf, audio-only WER -> 1.0 while AV-ASR saturates at the lip-reading
    viseme homophene floor (e.g., /p, b, m/ share identical visible lip closures).
    """
    snrs = _as_finite_array(list(snr_db_grid), "snr_db_grid", ndim=1)  # (G,)
    p_v = _require_finite_scalar(viseme_homophene_floor, "viseme_homophene_floor", min_val=0.0, strict_min=True)
    p_a0 = _require_finite_scalar(audio_floor, "audio_floor", min_val=0.0)
    snr_mid = _require_finite_scalar(snr_mid_db, "snr_mid_db")
    k_slope = _require_finite_scalar(slope, "slope", min_val=0.0, strict_min=True)
    if not (p_a0 < p_v < 1.0):
        raise ValueError("Must satisfy 0 <= audio_floor < viseme_homophene_floor < 1")

    # Clip exponent argument to avoid float64 overflow on extreme test SNRs (+/- 10000 dB).
    exp_arg = np.clip(k_slope * (snrs - snr_mid), -500.0, 500.0)  # (G,)
    p_exc = 1.0 / (1.0 + np.exp(exp_arg))  # (G,)
    # Eq. (18-13): bounded logistic curves interpolating between clean and noise-limit floors.
    wer_audio = p_a0 + (1.0 - p_a0) * p_exc  # (G,)
    wer_av = p_a0 + (p_v - p_a0) * p_exc  # (G,)

    # Eq. (18-14): closed-form effective SNR gain at target WER = 20%.
    target_wer = 0.20
    if target_wer <= p_a0:
        snr_req_audio = float("inf")
        snr_req_av = float("inf")
        effective_snr_gain_db = 0.0
    else:
        q_a = (target_wer - p_a0) / (1.0 - p_a0)
        snr_req_audio = snr_mid + math.log((1.0 - q_a) / q_a) / k_slope
        if p_v <= target_wer:
            snr_req_av = float("-inf")
            effective_snr_gain_db = float("inf")
        else:
            q_av = (target_wer - p_a0) / (p_v - p_a0)
            snr_req_av = snr_mid + math.log((1.0 - q_av) / q_av) / k_slope
            effective_snr_gain_db = snr_req_audio - snr_req_av

    return {
        "snr_db": snrs,
        "wer_audio_only": wer_audio,
        "wer_av_fusion": wer_av,
        "viseme_homophene_floor": p_v,
        "snr_req_20pct_audio_db": snr_req_audio,
        "snr_req_20pct_av_db": snr_req_av,
        "effective_snr_gain_20pct_db": effective_snr_gain_db,
    }
