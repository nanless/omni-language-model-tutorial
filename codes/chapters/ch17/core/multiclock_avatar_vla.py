"""Chapter 17 pure-NumPy core: multi-clock audio-driven synchronization interfaces.

Covers six coupled subsystems taught in chapters/17_embodied-av-avatars-gui-agents.md:
1. ITU-R BT.1359 / EBU R37 asymmetric lip-sync tolerance, SyncNet LSE-D / LSE-C,
   and Avatar Worker RTP/PTS re-muxing delay alignment.
2. Multi-clock scheduling, crystal oscillator ppm drift, causal ZOH vs. linear
   resampling across heterogeneous rates (16 kHz / 12.5 Hz / 25 Hz / 90 Hz / 50 Hz),
   and dual-anchor long-horizon diffusion drift stabilization.
3. Full-duplex listener-speaker avatar state blending during barge-in and
   prosody-driven dyadic backchannel animation.
4. Audio-Visual Active Speaker Detection (ASD) log-odds fusion and AV-ASR
   noise resilience with homophene/viseme visual ambiguity floor.
5. Real-time camera/screen adaptive frame throttling and Voice-to-GUI asynchronous
   dispatch, mid-trajectory barge-in rollback, and irreversible confirmation gate.
6. Embodied Audio-VLA contact-acoustic slip/impact transient detection, VoiceGuard
   safety-critical stopping-distance kinematics, SocialVLA paralinguistic gateway,
   and smart-glasses hybrid edge-cloud power budgeting.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def _require_finite_scalar(val: float, name: str, *, min_val: float | None = None, strict_min: bool = False) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}")
        if not strict_min and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}")
    return f


def _as_finite_array(arr, name: str, *, ndim: int | None = None) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite real values")
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {x.shape}")
    return x


# ---------------------------------------------------------------------------
# 1. ITU-R BT.1359 / EBU R37 Lip-Sync Window, SyncNet LSE-D/C & PTS Re-Mux
# ---------------------------------------------------------------------------

def evaluate_lipsync_window(sync_lead_ms: float) -> dict:
    """Evaluate asymmetric audio-visual lip-sync tolerance under ITU-R BT.1359 / EBU R37.

    Sign convention (ITU-R BT.1359 / EBU R37 lead convention):
        sync_lead_ms = t_video - t_audio  (ms)
        sync_lead_ms > 0  ==> audio LEADS video (audio arrives early)
        sync_lead_ms < 0  ==> audio LAGS video  (audio arrives late)
        audio_lag_ms = -sync_lead_ms = Delta_AV (Chapter 8 Eq. (8-12) convention)

    Asymmetric perceptual bounds:
        - Tight close-up talking-avatar window (EBU R37 / ITU-R BT.1359 prod): [-60, +40] ms
        - General broadcast detectability (ITU-R BT.1359-1):                  [-125, +45] ms
        - General broadcast acceptability (ITU-R BT.1359-1):                  [-185, +90] ms
    """
    lead = _require_finite_scalar(sync_lead_ms, "sync_lead_ms")
    in_tight = -60.0 <= lead <= 40.0
    in_detect = -125.0 <= lead <= 45.0
    in_accept = -185.0 <= lead <= 90.0

    # Positive margin means inside tight window; negative means overshoot outside bound.
    margin_tight = min(40.0 - lead, lead - (-60.0))
    margin_detect = min(45.0 - lead, lead - (-125.0))

    if in_tight:
        status = "imperceptible_tight"
    elif in_detect:
        status = "detectable_closeup_lead" if lead > 40.0 else "detectable_closeup_lag"
    elif in_accept:
        status = "noticeable_acceptable_lead" if lead > 45.0 else "noticeable_acceptable_lag"
    else:
        status = "unacceptable_desync_lead" if lead > 90.0 else "unacceptable_desync_lag"

    return {
        "sync_lead_ms": lead,
        "audio_lag_ms": -lead,
        "in_tight_window": in_tight,
        "in_bt1359_detectability": in_detect,
        "in_bt1359_acceptability": in_accept,
        "margin_to_tight_ms": margin_tight,
        "margin_to_detect_ms": margin_detect,
        "status": status,
    }


def syncnet_lse_metrics(
    audio_emb: np.ndarray,
    video_emb: np.ndarray,
    *,
    fps: float = 25.0,
    max_shift_frames: int = 12,
    l2_normalize: bool = False,
) -> dict:
    """Compute SyncNet Lip Sync Error Distance (LSE-D), Confidence (LSE-C), and sync offset.

    For integer candidate shifts s in [-max_shift_frames, +max_shift_frames]:
        d(s) = mean_{t in overlap} || v[t] - a[t + s] ||_2

    Sign convention:
        If audio is delayed (lags video) by +k frames (a[t + k] matches v[t]),
        minimum distance occurs at shift s* = +k, corresponding to:
            audio_lag_ms  = +k * (1000 / fps)
            sync_lead_ms  = -k * (1000 / fps)
    """
    a = _as_finite_array(audio_emb, "audio_emb", ndim=2)
    v = _as_finite_array(video_emb, "video_emb", ndim=2)
    fps = _require_finite_scalar(fps, "fps", min_val=0.0, strict_min=True)
    if a.shape != v.shape:
        raise ValueError(f"audio_emb {a.shape} and video_emb {v.shape} must share shape (T, D)")
    t_len = a.shape[0]
    if max_shift_frames < 1 or max_shift_frames >= t_len - 1:
        raise ValueError("max_shift_frames must satisfy 1 <= max_shift_frames < T - 1")

    if l2_normalize:
        a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
        v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

    shifts = np.arange(-max_shift_frames, max_shift_frames + 1, dtype=int)
    dists = np.empty(shifts.size, dtype=np.float64)
    for idx, s in enumerate(shifts):
        if s >= 0:
            v_slice = v[: t_len - s]
            a_slice = a[s:]
        else:
            v_slice = v[-s:]
            a_slice = a[: t_len + s]
        frame_dists = np.linalg.norm(v_slice - a_slice, axis=-1)
        dists[idx] = float(np.mean(frame_dists))

    best_idx = int(np.argmin(dists))
    best_shift = int(shifts[best_idx])
    lse_d = float(dists[best_idx])
    median_dist = float(np.median(dists))
    mean_dist = float(np.mean(dists))
    lse_c = median_dist - lse_d
    lse_c_mean = mean_dist - lse_d

    # Sub-frame parabolic refinement around interior minimum of d(s)
    # (Skip when d(s*) hits the exact non-negative zero floor.)
    sub_delta = 0.0
    if 0 < best_idx < shifts.size - 1 and lse_d > 1e-12:
        y_m, y_0, y_p = dists[best_idx - 1], dists[best_idx], dists[best_idx + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if abs(denom) > 1e-12:
            sub_delta = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))

    refined_shift_frames = best_shift + sub_delta
    frame_ms = 1000.0 / fps
    estimated_audio_lag_ms = refined_shift_frames * frame_ms
    estimated_sync_lead_ms = -estimated_audio_lag_ms

    return {
        "shifts": shifts,
        "distances": dists,
        "best_shift_frames": best_shift,
        "refined_shift_frames": refined_shift_frames,
        "lse_d": lse_d,
        "lse_c": lse_c,
        "lse_c_mean": lse_c_mean,
        "median_distance": median_dist,
        "estimated_audio_lag_ms": estimated_audio_lag_ms,
        "estimated_sync_lead_ms": estimated_sync_lead_ms,
        "window_eval": evaluate_lipsync_window(estimated_sync_lead_ms),
    }


def audio_visual_mux_pts_plan(
    *,
    tts_first_chunk_ms: float,
    avatar_render_ms: float,
    lookahead_frames: int,
    video_fps: float = 25.0,
    transport_jitter_ms: float = 15.0,
) -> dict:
    """Compare raw TTS publishing vs. Avatar-Worker shared-PTS audio re-muxing.

    When TTS publishes directly while the Avatar Worker needs lookahead co-articulation
    frames plus GPU render time, audio arrives early by (lookahead_ms + avatar_render_ms),
    violating the +40 ms audio-lead bound. Delaying the audio track inside the Avatar
    Worker to share the rendered video PTS collapses skew to <= 0.5 frame quantization.
    """
    tts_ms = _require_finite_scalar(tts_first_chunk_ms, "tts_first_chunk_ms", min_val=0.0)
    render_ms = _require_finite_scalar(avatar_render_ms, "avatar_render_ms", min_val=0.0)
    fps = _require_finite_scalar(video_fps, "video_fps", min_val=0.0, strict_min=True)
    jitter_ms = _require_finite_scalar(transport_jitter_ms, "transport_jitter_ms", min_val=0.0)
    if not isinstance(lookahead_frames, int) or lookahead_frames < 0:
        raise ValueError("lookahead_frames must be a non-negative integer")

    frame_ms = 1000.0 / fps
    lookahead_ms = lookahead_frames * frame_ms
    video_extra_delay_ms = lookahead_ms + render_ms

    # Un-muxed: audio published at tts_ms, video arrives at tts_ms + video_extra_delay_ms
    # sync_lead_ms = t_video - t_audio = +video_extra_delay_ms (audio early!)
    unmuxed_sync_lead_ms = video_extra_delay_ms
    unmuxed_eval = evaluate_lipsync_window(unmuxed_sync_lead_ms)

    # PTS re-muxed: audio held by video_extra_delay_ms; residual skew bounded by half video frame
    muxed_audio_hold_ms = video_extra_delay_ms
    muxed_max_quant_skew_ms = 0.5 * frame_ms
    muxed_eval = evaluate_lipsync_window(muxed_max_quant_skew_ms)

    return {
        "frame_ms": frame_ms,
        "lookahead_ms": lookahead_ms,
        "video_extra_delay_ms": video_extra_delay_ms,
        "unmuxed_sync_lead_ms": unmuxed_sync_lead_ms,
        "unmuxed_in_tight_window": unmuxed_eval["in_tight_window"],
        "unmuxed_status": unmuxed_eval["status"],
        "muxed_audio_hold_ms": muxed_audio_hold_ms,
        "muxed_max_quant_skew_ms": muxed_max_quant_skew_ms,
        "muxed_in_tight_window": muxed_eval["in_tight_window"],
        "unmuxed_audio_ttfa_ms": tts_ms + jitter_ms,
        "muxed_av_ttfa_ms": tts_ms + muxed_audio_hold_ms + jitter_ms,
    }


# ---------------------------------------------------------------------------
# 2. Multi-Clock Scheduler, Resampling & Dual-Anchor Long-Horizon Drift
# ---------------------------------------------------------------------------

def multiclock_schedule_timeline(
    duration_s: float,
    clock_rates_hz: dict[str, float],
    clock_ppm_drift: dict[str, float] | None = None,
    reference_clock: str | None = None,
) -> dict:
    """Analyze heterogeneous clock tick budgets, ZOH staleness, and SRO crystal drift."""
    dur = _require_finite_scalar(duration_s, "duration_s", min_val=0.0, strict_min=True)
    if not clock_rates_hz:
        raise ValueError("clock_rates_hz must be non-empty")

    ref_name = reference_clock if reference_clock is not None else next(iter(clock_rates_hz))
    if ref_name not in clock_rates_hz:
        raise ValueError(f"reference_clock {ref_name!r} not in clock_rates_hz")

    drift_map = clock_ppm_drift or {}
    ref_ppm = _require_finite_scalar(drift_map.get(ref_name, 0.0), f"ppm[{ref_name}]")
    ref_rate = _require_finite_scalar(clock_rates_hz[ref_name], f"rate[{ref_name}]", min_val=0.0, strict_min=True)

    clocks_summary: dict[str, dict] = {}
    for name, rate in clock_rates_hz.items():
        r = _require_finite_scalar(rate, f"rate[{name}]", min_val=0.0, strict_min=True)
        ppm = _require_finite_scalar(drift_map.get(name, 0.0), f"ppm[{name}]")
        period_ms = 1000.0 / r
        rms_stale_ms = period_ms / math.sqrt(12.0)
        rel_ppm = ppm - ref_ppm
        drift_ms = dur * rel_ppm * 1e-3  # seconds * ppm * 1e-6 * 1e3 ms/s
        clocks_summary[name] = {
            "rate_hz": r,
            "period_ms": period_ms,
            "zoh_worst_staleness_ms": period_ms,
            "zoh_rms_staleness_ms": rms_stale_ms,
            "ticks_over_duration": int(round(dur * r)),
            "ratio_to_reference": r / ref_rate,
            "relative_ppm": rel_ppm,
            "cumulative_drift_ms": drift_ms,
        }

    return {
        "duration_s": dur,
        "reference_clock": ref_name,
        "clocks": clocks_summary,
    }


def causal_linear_clock_resample(
    src_values: np.ndarray,
    src_rate_hz: float,
    dst_times_s: np.ndarray,
    *,
    mode: str = "causal_zoh",
) -> dict:
    """Resample a low-rate stream (e.g. 25 Hz lip motion) onto target timestamps (e.g. 90 Hz 3DGS).

    Supported modes:
        - "causal_zoh":       Zero-Order Hold using floor(t * f_src); 0 ms lookahead,
                              average group delay = 0.5 / f_src.
        - "causal_foh":       Causal First-Order Hold extrapolating from (k-1, k);
                              0 ms lookahead, can overshoot on sharp reversals.
        - "lookahead_linear": Linear interpolation between (k, k+1); requires 1 future
                              source frame (lookahead = 1000 / f_src ms), 0 phase bias.
    """
    src = _as_finite_array(src_values, "src_values", ndim=1)
    dst_t = _as_finite_array(dst_times_s, "dst_times_s", ndim=1)
    f_src = _require_finite_scalar(src_rate_hz, "src_rate_hz", min_val=0.0, strict_min=True)
    if src.size < 2:
        raise ValueError("src_values must have at least 2 samples")
    if mode not in ("causal_zoh", "causal_foh", "lookahead_linear"):
        raise ValueError(f"Unsupported resampling mode: {mode}")

    pos = dst_t * f_src
    k = np.floor(pos).astype(int)
    frac = pos - k
    n = src.size

    if mode == "causal_zoh":
        idx = np.clip(k, 0, n - 1)
        out = src[idx].copy()
        lookahead_ms = 0.0
        mean_delay_ms = 500.0 / f_src
    elif mode == "causal_foh":
        k0 = np.clip(k, 0, n - 1)
        km = np.clip(k - 1, 0, n - 1)
        slope = src[k0] - src[km]
        # Zero slope at k == 0 where no past difference exists
        slope = np.where(k <= 0, 0.0, slope)
        out = src[k0] + frac * slope
        lookahead_ms = 0.0
        mean_delay_ms = 0.0
    else:  # lookahead_linear
        k0 = np.clip(k, 0, n - 1)
        k1 = np.clip(k + 1, 0, n - 1)
        w = np.where(k >= n - 1, 0.0, np.clip(frac, 0.0, 1.0))
        out = (1.0 - w) * src[k0] + w * src[k1]
        lookahead_ms = 1000.0 / f_src
        mean_delay_ms = 0.0

    max_step_jump = float(np.max(np.abs(np.diff(out)))) if out.size > 1 else 0.0
    return {
        "mode": mode,
        "values": out,
        "lookahead_ms": lookahead_ms,
        "mean_group_delay_ms": mean_delay_ms,
        "max_step_jump": max_step_jump,
    }


def dual_anchor_drift_simulation(
    n_frames: int,
    *,
    step_sigma: float = 0.025,
    anchor_alpha: float = 0.18,
    dim: int = 8,
    n_trials: int = 64,
    seed: int = 1704,
) -> dict:
    """Simulate open-loop AR avatar error drift vs. dual-anchor temporal forcing.

    Open-loop AR error evolves as:
        e_{t+1} = e_t + eps_t,  eps_t ~ N(0, sigma^2 I_D)
        => E[||e_t||^2 / D] = t * sigma^2   (unbounded sqrt(t) RMSE growth!)

    Dual-anchor temporal forcing (Live Avatar / AvatarForcing 2603.14331) pulls
    each streaming block toward the identity reference anchor with strength alpha:
        e_{t+1} = (1 - alpha) e_t + eps_t
        => E[||e_t||^2 / D] -> sigma^2 / (1 - (1 - alpha)^2)   (bounded stationary floor!)
    """
    if not isinstance(n_frames, int) or n_frames < 2:
        raise ValueError("n_frames must be an integer >= 2")
    sigma = _require_finite_scalar(step_sigma, "step_sigma", min_val=0.0, strict_min=True)
    alpha = _require_finite_scalar(anchor_alpha, "anchor_alpha", min_val=0.0, strict_min=True)
    if alpha >= 1.0:
        raise ValueError("anchor_alpha must be in (0, 1)")

    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, size=(n_trials, n_frames, dim))

    # Open-loop AR cumulative sum
    e_ar = np.cumsum(eps, axis=1)
    ar_rms_curve = np.sqrt(np.mean(e_ar ** 2, axis=(0, 2)))

    # Dual-anchor damped recurrence
    decay = 1.0 - alpha
    e_da = np.zeros_like(eps)
    state = np.zeros((n_trials, dim), dtype=np.float64)
    for t in range(n_frames):
        state = decay * state + eps[:, t, :]
        e_da[:, t, :] = state
    da_rms_curve = np.sqrt(np.mean(e_da ** 2, axis=(0, 2)))

    t_grid = np.arange(1, n_frames + 1, dtype=np.float64)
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


# ---------------------------------------------------------------------------
# 3. Full-Duplex Avatar Barge-In Motion Cross-Fade & Dyadic Backchanneling
# ---------------------------------------------------------------------------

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
    """Blend speaking viseme trajectory into listening pose on user barge-in.

    Modes:
        - "hard_drop":     Immediate switch at interrupt_frame (jaw snap-freeze jerk!).
        - "drain_queue":   Continue playing lookahead_frames after audio flush (silent mouthing!).
        - "damped_cosine": C1-smooth raised-cosine cross-fade over fade_ms.
    """
    spk = _as_finite_array(speaking_traj, "speaking_traj", ndim=2)
    lst = _as_finite_array(listening_traj, "listening_traj", ndim=2)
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
    out = np.empty_like(spk)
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
        # Raised cosine ramp strictly inside (0, 1] over k_actual transition steps
        u = np.linspace(1.0 / (k_actual + 1), k_actual / (k_actual + 1), k_actual)
        w = 0.5 * (1.0 - np.cos(np.pi * u))[:, None]
        out[interrupt_frame:fade_end] = (1.0 - w) * spk[interrupt_frame:fade_end] + w * lst[interrupt_frame:fade_end]
        out[fade_end:] = lst[fade_end:]
        silent_mouthing_ms = 0.5 * k_actual * frame_ms  # effective weighted decay tail

    # Kinematics around transition window [interrupt_frame-1, min(T, interrupt_frame + max(lookahead_frames, 6) + 2)]
    vel = np.linalg.norm(np.diff(out, axis=0), axis=-1)
    acc = np.linalg.norm(np.diff(out, n=2, axis=0), axis=-1)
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
    """Generate causal prosody-driven listener head-nod trajectory vs. static dead-eye loop."""
    rms = _as_finite_array(user_rms_env, "user_rms_env", ndim=1)
    bounds = _as_finite_array(user_phrase_boundaries, "user_phrase_boundaries", ndim=1)
    if rms.shape != bounds.shape:
        raise ValueError("user_rms_env and user_phrase_boundaries must match in length")
    fps = _require_finite_scalar(fps, "fps", min_val=0.0, strict_min=True)
    lag_frames = max(0, int(round(reaction_lag_ms * fps / 1000.0)))
    tau_frames = max(1.0, nod_tau_ms * fps / 1000.0)

    t_len = rms.size
    # Causal second-order damped nod impulse kernel h[n] = (n/tau) * exp(1 - n/tau)
    k_len = int(round(5.0 * tau_frames)) + 1
    n_idx = np.arange(k_len, dtype=np.float64)
    kernel = (n_idx / tau_frames) * np.exp(1.0 - n_idx / tau_frames)

    # Shift boundary triggers causally by reaction_lag_ms
    drive = np.zeros(t_len, dtype=np.float64)
    if lag_frames < t_len:
        drive[lag_frames:] = bounds[: t_len - lag_frames]
    nod_dyadic = np.convolve(drive, kernel, mode="full")[:t_len]
    # Subtle micro-nod entrainment to user RMS envelope
    nod_dyadic = nod_dyadic + 0.15 * np.convolve(rms, np.ones(3) / 3.0, mode="same")

    # Dead-eye periodic 3 s loop completely decoupled from user prosody
    t_sec = np.arange(t_len, dtype=np.float64) / fps
    nod_loop = 0.25 * np.sin(2.0 * np.pi * t_sec / 3.0)

    def _corr_at_lag(x: np.ndarray, y: np.ndarray, lag: int) -> float:
        xs = x[: x.size - lag] if lag > 0 else x
        ys = y[lag:] if lag > 0 else y
        xs = xs - np.mean(xs)
        ys = ys - np.mean(ys)
        denom = float(np.linalg.norm(xs) * np.linalg.norm(ys))
        return float(np.dot(xs, ys) / denom) if denom > 1e-12 else 0.0

    # Peak cross-correlation over [0, 600 ms] causal lag
    max_eval_lag = min(t_len // 3, int(round(0.6 * fps)))
    dyadic_corrs = [_corr_at_lag(bounds, nod_dyadic, l) for l in range(max_eval_lag + 1)]
    loop_corrs = [_corr_at_lag(bounds, nod_loop, l) for l in range(max_eval_lag + 1)]

    return {
        "nod_dyadic": nod_dyadic,
        "nod_static_loop": nod_loop,
        "dyadic_peak_corr": float(max(dyadic_corrs)),
        "dyadic_peak_lag_ms": float(int(np.argmax(dyadic_corrs)) * 1000.0 / fps),
        "static_loop_peak_corr": float(max(loop_corrs)),
    }


# ---------------------------------------------------------------------------
# 4. Audio-Visual Perception: Active Speaker Detection (ASD) & AV-ASR
# ---------------------------------------------------------------------------

def av_asd_fusion_score(
    audio_vad_prob: float,
    face_lip_corrs: np.ndarray,
    *,
    temperature: float = 0.20,
) -> dict:
    """Bayesian log-odds Active Speaker Detection across M visible faces.

    Audio-only VAD assigns uniform posterior 1/M across M faces when active.
    Fusing per-face audio-lip envelope correlation c_m via softmax posterior
    identifies the active speaker sharply even in multi-person scenes.
    """
    p_vad = _require_finite_scalar(audio_vad_prob, "audio_vad_prob", min_val=0.0)
    if p_vad > 1.0:
        raise ValueError("audio_vad_prob must be in [0, 1]")
    corrs = _as_finite_array(face_lip_corrs, "face_lip_corrs", ndim=1)
    if corrs.size < 1:
        raise ValueError("face_lip_corrs must have at least 1 face")
    temp = _require_finite_scalar(temperature, "temperature", min_val=0.0, strict_min=True)

    m_faces = corrs.size
    audio_only_posterior = np.full(m_faces, p_vad / m_faces, dtype=np.float64)

    logits = corrs / temp
    logits -= np.max(logits)
    vis_weights = np.exp(logits)
    vis_weights /= np.sum(vis_weights)
    av_posterior = p_vad * vis_weights

    # Entropy reduction (bits) of speaker attribution given speech is active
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
    """Model Audio-Only ASR vs. Audio-Visual ASR phoneme error rate across SNR.

    Under conditionally independent acoustic error p_A(SNR) and visual viseme
    confusion p_V (bounded below by homophene ambiguity, e.g. /p, b, m/):
        p_A(SNR) = audio_floor + (1 - audio_floor) / (1 + exp(slope * (SNR - snr_mid)))
        p_AV(SNR) = p_A(SNR) * p_V / (p_A(SNR) * p_V + (1 - p_A(SNR)) * (1 - p_V) * gamma + ...)
    Here we use exact independent-error conjunction with realistic partial correlation
    rho_err in [0, 1):
        p_AV(SNR) = p_A(SNR) * (viseme_homophene_floor + (1 - viseme_homophene_floor) * rho)
    Wait: simpler and exact Bayesian log-odds / independent channel upper bound:
        Since a phoneme fails in AV-ASR when BOTH audio fails AND lip-reading cannot
        disambiguate (homophene collision probability p_V):
            WER_AV(SNR) = audio_floor + (WER_A(SNR) - audio_floor) * p_V_eff
        Wait: at SNR -> -inf (pure noise), WER_A -> 1.0 and WER_AV -> p_V (exact homophene floor!).
        At SNR -> +inf (clean), WER_A -> audio_floor and WER_AV -> audio_floor!
    Let's enforce exact analytical boundaries:
        p_excess(SNR) = 1 / (1 + exp(slope * (SNR - snr_mid)))
        WER_A(SNR)  = audio_floor + (1 - audio_floor) * p_excess(SNR)
        WER_AV(SNR) = audio_floor + (viseme_homophene_floor - audio_floor) * p_excess(SNR)
                      when visual channel is clean, yielding exact limits:
                      SNR -> -inf ==> WER_A -> 1.0, WER_AV -> viseme_homophene_floor!
                      SNR -> +inf ==> WER_A -> audio_floor, WER_AV -> audio_floor!
    And compute effective SNR gain at target WER = 0.20 (20%):
        SNR_gain_db = SNR_A(WER=0.20) - SNR_AV(WER=0.20).
    """
    snrs = _as_finite_array(list(snr_db_grid), "snr_db_grid", ndim=1)
    p_v = _require_finite_scalar(viseme_homophene_floor, "viseme_homophene_floor", min_val=0.0, strict_min=True)
    p_a0 = _require_finite_scalar(audio_floor, "audio_floor", min_val=0.0)
    if not (p_a0 < p_v < 1.0):
        raise ValueError("Must satisfy 0 <= audio_floor < viseme_homophene_floor < 1")

    p_exc = 1.0 / (1.0 + np.exp(slope * (snrs - snr_mid_db)))
    wer_audio = p_a0 + (1.0 - p_a0) * p_exc
    wer_av = p_a0 + (p_v - p_a0) * p_exc

    # Exact closed-form SNR required to achieve target_wer = 0.20 (20%)
    target_wer = 0.20
    q_a = (target_wer - p_a0) / (1.0 - p_a0)
    q_av = (target_wer - p_a0) / (p_v - p_a0)
    snr_req_audio = snr_mid_db + math.log((1.0 - q_a) / q_a) / slope
    snr_req_av = snr_mid_db + math.log((1.0 - q_av) / q_av) / slope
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


# ---------------------------------------------------------------------------
# 5. Real-Time Camera / Screen Throttling & Voice-to-GUI Dispatch / Rollback
# ---------------------------------------------------------------------------

def adaptive_vision_token_budget(
    duration_s: float,
    *,
    active_ratio: float = 0.25,
    active_fps: float = 1.0,
    idle_fps: float = 0.3,
    naive_fps: float = 1.0,
    tokens_per_frame: int = 258,
    price_per_1m_vision_tokens_usd: float = 1.0,
) -> dict:
    """Compute vision token savings from LiveKit-style adaptive 1.0 / 0.3 FPS throttling."""
    dur = _require_finite_scalar(duration_s, "duration_s", min_val=0.0, strict_min=True)
    ratio = _require_finite_scalar(active_ratio, "active_ratio", min_val=0.0)
    if ratio > 1.0:
        raise ValueError("active_ratio must be in [0, 1]")
    a_fps = _require_finite_scalar(active_fps, "active_fps", min_val=0.0, strict_min=True)
    i_fps = _require_finite_scalar(idle_fps, "idle_fps", min_val=0.0)
    n_fps = _require_finite_scalar(naive_fps, "naive_fps", min_val=0.0, strict_min=True)
    price = _require_finite_scalar(price_per_1m_vision_tokens_usd, "price_per_1m_vision_tokens_usd", min_val=0.0)

    eff_fps = ratio * a_fps + (1.0 - ratio) * i_fps
    adaptive_frames = dur * eff_fps
    naive_frames = dur * n_fps
    adaptive_tokens = adaptive_frames * tokens_per_frame
    naive_tokens = naive_frames * tokens_per_frame
    reduction_pct = 100.0 * (1.0 - adaptive_tokens / naive_tokens)

    return {
        "effective_fps": eff_fps,
        "adaptive_frames": adaptive_frames,
        "naive_frames": naive_frames,
        "adaptive_tokens": adaptive_tokens,
        "naive_tokens": naive_tokens,
        "token_reduction_pct": reduction_pct,
        "adaptive_cost_usd": adaptive_tokens * price / 1e6,
        "naive_cost_usd": naive_tokens * price / 1e6,
    }


def voice_gui_dispatch_and_rollback(
    steps: list[dict],
    *,
    barge_in_time_s: float | None = None,
    confirmation_granted: bool = False,
) -> dict:
    """Simulate a Voice-to-GUI trajectory with hybrid DOM/pixel grounding, barge-in & gate.

    Each step dict specifies:
        - "name": str
        - "grounding": "dom" | "pixel"
        - "latency_s": float  (> 0)
        - "irreversible": bool (default False)
        - "reversible_state_mutation": bool (default True)
    """
    t_cursor = 0.0
    executed: list[str] = []
    rolled_back: list[str] = []
    cancelled: list[str] = []
    blocked_confirmation: list[str] = []
    dom_latency_s = 0.0
    pixel_latency_s = 0.0
    state = "COMPLETED"

    for idx, step in enumerate(steps):
        name = str(step["name"])
        grounding = str(step.get("grounding", "dom"))
        lat = _require_finite_scalar(step["latency_s"], f"step[{idx}].latency_s", min_val=0.0, strict_min=True)
        irreversible = bool(step.get("irreversible", False))

        # Check barge-in interruption before or during step execution
        if barge_in_time_s is not None and t_cursor + lat >= barge_in_time_s:
            # Cancel current in-flight step and all subsequent steps; rollback speculative reversible edits
            cancelled = [str(s["name"]) for s in steps[idx:]]
            rolled_back = [
                str(s["name"])
                for s in steps[:idx]
                if bool(s.get("reversible_state_mutation", True)) and not bool(s.get("irreversible", False))
            ]
            t_cursor = max(t_cursor, float(barge_in_time_s))
            state = "INTERRUPTED_AND_ROLLED_BACK"
            break

        # Mandatory spoken confirmation gate before any irreversible state mutation
        if irreversible and not confirmation_granted:
            blocked_confirmation = [name]
            cancelled = [str(s["name"]) for s in steps[idx + 1 :]]
            state = "AWAITING_VOICE_CONFIRMATION"
            break

        t_cursor += lat
        executed.append(name)
        if grounding == "dom":
            dom_latency_s += lat
        else:
            pixel_latency_s += lat

    return {
        "final_state": state,
        "elapsed_s": t_cursor,
        "executed_steps": executed,
        "rolled_back_steps": rolled_back,
        "cancelled_steps": cancelled,
        "blocked_confirmation_steps": blocked_confirmation,
        "dom_latency_s": dom_latency_s,
        "pixel_latency_s": pixel_latency_s,
    }


# ---------------------------------------------------------------------------
# 6. Embodied Audio-VLA: Contact Acoustics, VoiceGuard Brake & Smart Glasses
# ---------------------------------------------------------------------------

def contact_acoustic_transient_detector(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: float = 10.0,
    hop_ms: float = 5.0,
    hf_cutoff_hz: float = 2000.0,
    z_thresh: float = 5.0,
) -> dict:
    """Causal contact-microphone impact/slip detector rejecting low-frequency motor hum.

    1. STFT with causal short frame (10 ms / 5 ms hop -> 10 ms framing delay).
    2. Isolates high-frequency contact band (f >= hf_cutoff_hz) to suppress geared
       robot motor hum (< 1 kHz).
    3. Computes frame high-frequency RMS energy and robust causal z-score against
       the initial baseline segment (median / MAD).
    4. Segments active transient events and classifies each event by excess kurtosis
       and duration into 'impact_click' (sharp snap-fit) vs. 'frictional_slip'
       (sustained broadband scrape).
    """
    sig = _as_finite_array(signal, "signal", ndim=1)
    n_fft = max(32, int(round(sample_rate * frame_ms / 1000.0)))
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    if sig.size < n_fft:
        raise ValueError("signal shorter than one analysis frame")

    n_frames = 1 + (sig.size - n_fft) // hop
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    hf_mask = freqs >= hf_cutoff_hz
    lf_mask = (freqs > 0.0) & (freqs < hf_cutoff_hz)
    if not np.any(hf_mask):
        raise ValueError("hf_cutoff_hz exceeds Nyquist frequency")

    hf_energy = np.empty(n_frames, dtype=np.float64)
    lf_energy = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        frame = sig[i * hop : i * hop + n_fft] * win
        mag2 = np.abs(np.fft.rfft(frame)) ** 2
        hf_energy[i] = float(np.mean(mag2[hf_mask]))
        lf_energy[i] = float(np.mean(mag2[lf_mask])) + 1e-18

    hf_db = 10.0 * np.log10(hf_energy + 1e-18)
    # Causal baseline from first 25% of frames (at least 10 frames)
    n_base = max(10, min(n_frames // 4, 80))
    base = hf_db[:n_base]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    sigma_rob = max(1.4826 * mad, 0.25)
    z_scores = (hf_db - med) / sigma_rob

    active = z_scores >= z_thresh
    # Group contiguous active frames (bridging 1-frame dips)
    bridged = active.copy()
    for i in range(1, n_frames - 1):
        if not bridged[i] and bridged[i - 1] and bridged[i + 1]:
            bridged[i] = True

    events: list[dict] = []
    i = 0
    while i < n_frames:
        if bridged[i]:
            start = i
            while i < n_frames and bridged[i]:
                i += 1
            end = i  # exclusive
            dur_ms = (end - start) * hop_ms
            s0 = start * hop
            s1 = min(sig.size, (end - 1) * hop + n_fft)
            # High-pass segment via FFT for kurtosis classification
            seg = sig[s0:s1]
            spec = np.fft.rfft(seg)
            seg_freqs = np.fft.rfftfreq(seg.size, d=1.0 / sample_rate)
            spec[seg_freqs < hf_cutoff_hz] = 0.0
            seg_hf = np.fft.irfft(spec, n=seg.size)
            var = float(np.mean(seg_hf ** 2)) + 1e-18
            kurt = float(np.mean(seg_hf ** 4) / (var ** 2))
            label = "impact_click" if (dur_ms <= 60.0 and kurt >= 5.0) else "frictional_slip"
            events.append({
                "start_s": start * hop / sample_rate,
                "end_s": ((end - 1) * hop + n_fft) / sample_rate,
                "duration_ms": dur_ms,
                "peak_z": float(np.max(z_scores[start:end])),
                "hf_kurtosis": kurt,
                "event_type": label,
            })
        else:
            i += 1

    # Full-band SNR vs HF-band SNR gain against motor hum
    hum_ratio_db = float(10.0 * np.log10(np.mean(lf_energy[:n_base]) / (np.mean(hf_energy[:n_base]) + 1e-18)))

    return {
        "frame_times_s": (np.arange(n_frames) * hop) / sample_rate,
        "hf_db": hf_db,
        "z_scores": z_scores,
        "baseline_median_db": med,
        "baseline_sigma_db": sigma_rob,
        "hum_rejection_db": hum_ratio_db,
        "events": events,
    }


def voiceguard_brake_distance_budget(
    *,
    v0_mps: float,
    a_brake_mps2: float,
    t_audio_frame_ms: float = 20.0,
    t_detect_ms: float = 35.0,
    t_bus_ms: float = 10.0,
    t_llm_ms: float = 0.0,
    t_action_chunk_residual_ms: float = 0.0,
    safety_clearance_m: float = 0.15,
) -> dict:
    """Exact physical stopping-distance budget for VoiceGuard vs. chunk-blocked VLA.

    Kinematics:
        t_react = (t_audio_frame + t_detect + t_bus + t_llm + t_action_chunk_residual) / 1000
        d_react = v0 * t_react
        d_decel = v0^2 / (2 * a_brake)
        d_stop  = d_react + d_decel

    Maximum safe speed satisfying d_stop(v) <= safety_clearance_m:
        v_max = a_brake * (sqrt(t_react^2 + 2 * d_clear / a_brake) - t_react)
    """
    v0 = _require_finite_scalar(v0_mps, "v0_mps", min_val=0.0)
    a = _require_finite_scalar(a_brake_mps2, "a_brake_mps2", min_val=0.0, strict_min=True)
    tf = _require_finite_scalar(t_audio_frame_ms, "t_audio_frame_ms", min_val=0.0)
    td = _require_finite_scalar(t_detect_ms, "t_detect_ms", min_val=0.0)
    tb = _require_finite_scalar(t_bus_ms, "t_bus_ms", min_val=0.0)
    tl = _require_finite_scalar(t_llm_ms, "t_llm_ms", min_val=0.0)
    tc = _require_finite_scalar(t_action_chunk_residual_ms, "t_action_chunk_residual_ms", min_val=0.0)
    d_clear = _require_finite_scalar(safety_clearance_m, "safety_clearance_m", min_val=0.0, strict_min=True)

    t_react_ms = tf + td + tb + tl + tc
    t_react_s = t_react_ms / 1000.0
    d_react_m = v0 * t_react_s
    d_decel_m = (v0 ** 2) / (2.0 * a)
    d_stop_m = d_react_m + d_decel_m
    v_max_mps = a * (math.sqrt(t_react_s ** 2 + 2.0 * d_clear / a) - t_react_s)

    return {
        "t_react_ms": t_react_ms,
        "t_react_s": t_react_s,
        "d_react_m": d_react_m,
        "d_decel_m": d_decel_m,
        "d_stop_m": d_stop_m,
        "safety_clearance_m": d_clear,
        "clearance_margin_m": d_clear - d_stop_m,
        "safe": d_stop_m <= d_clear + 1e-12,
        "v_max_safe_mps": v_max_mps,
    }


def social_vla_failure_gateway(
    p_gasp_stream: np.ndarray,
    p_visual_recoil_stream: np.ndarray,
    p_verbal_stop_stream: np.ndarray,
    *,
    frame_ms: float = 40.0,
    llr_threshold: float = 3.5,
    prior_fail: float = 0.05,
) -> dict:
    """SocialVLA policy-agnostic causal Bayesian gateway fusing paralinguistic + visual + verbal cues.

    Computes cumulative frame log-odds of human-observed manipulation failure from three
    causal channels and fires a VLA hold as soon as LLR crosses llr_threshold.
    """
    pg = np.clip(_as_finite_array(p_gasp_stream, "p_gasp_stream", ndim=1), 1e-4, 1.0 - 1e-4)
    pv = np.clip(_as_finite_array(p_visual_recoil_stream, "p_visual_recoil_stream", ndim=1), 1e-4, 1.0 - 1e-4)
    ps = np.clip(_as_finite_array(p_verbal_stop_stream, "p_verbal_stop_stream", ndim=1), 1e-4, 1.0 - 1e-4)
    if not (pg.shape == pv.shape == ps.shape):
        raise ValueError("All three probability streams must share shape (T,)")
    fms = _require_finite_scalar(frame_ms, "frame_ms", min_val=0.0, strict_min=True)

    def _logit(p: np.ndarray) -> np.ndarray:
        return np.log(p / (1.0 - p))

    base_logit = math.log(prior_fail / (1.0 - prior_fail))
    # Independent likelihood ratio combination (subtracting duplicate priors)
    fused_llr = (_logit(pg) - base_logit) + (_logit(pv) - base_logit) + (_logit(ps) - base_logit)
    verbal_only_llr = _logit(ps) - base_logit

    fused_hits = np.flatnonzero(fused_llr >= llr_threshold)
    verbal_hits = np.flatnonzero(verbal_only_llr >= llr_threshold)

    fused_trigger_ms = float(fused_hits[0] * fms) if fused_hits.size > 0 else None
    verbal_trigger_ms = float(verbal_hits[0] * fms) if verbal_hits.size > 0 else None
    latency_saved_ms = (
        verbal_trigger_ms - fused_trigger_ms
        if (fused_trigger_ms is not None and verbal_trigger_ms is not None)
        else None
    )

    return {
        "fused_llr": fused_llr,
        "verbal_only_llr": verbal_only_llr,
        "fused_trigger_ms": fused_trigger_ms,
        "verbal_only_trigger_ms": verbal_trigger_ms,
        "latency_saved_ms": latency_saved_ms,
    }


def smart_glasses_edge_cloud_energy_budget(
    *,
    battery_mah: float = 200.0,
    voltage_v: float = 3.85,
    base_system_mw: float = 160.0,
    edge_front_end_mw: float = 45.0,
    cloud_av_radio_mw: float = 1450.0,
    cloud_duty_cycle: float = 0.08,
    thermal_cap_mw: float = 800.0,
) -> dict:
    """Power, thermal-envelope, and battery endurance budget for smart-glasses edge-cloud handoff."""
    mah = _require_finite_scalar(battery_mah, "battery_mah", min_val=0.0, strict_min=True)
    volt = _require_finite_scalar(voltage_v, "voltage_v", min_val=0.0, strict_min=True)
    p_base = _require_finite_scalar(base_system_mw, "base_system_mw", min_val=0.0)
    p_edge = _require_finite_scalar(edge_front_end_mw, "edge_front_end_mw", min_val=0.0)
    p_cloud = _require_finite_scalar(cloud_av_radio_mw, "cloud_av_radio_mw", min_val=0.0)
    duty = _require_finite_scalar(cloud_duty_cycle, "cloud_duty_cycle", min_val=0.0)
    if duty > 1.0:
        raise ValueError("cloud_duty_cycle must be in [0, 1]")
    t_cap = _require_finite_scalar(thermal_cap_mw, "thermal_cap_mw", min_val=0.0, strict_min=True)

    energy_mwh = mah * volt
    always_on_mw = p_base + p_edge + p_cloud
    gated_mw = p_base + p_edge + duty * p_cloud

    always_on_min = 60.0 * energy_mwh / always_on_mw
    gated_min = 60.0 * energy_mwh / gated_mw

    return {
        "battery_mwh": energy_mwh,
        "always_on_power_mw": always_on_mw,
        "gated_power_mw": gated_mw,
        "always_on_runtime_min": always_on_min,
        "gated_runtime_min": gated_min,
        "runtime_multiplier_x": gated_min / always_on_min,
        "always_on_within_thermal": always_on_mw <= t_cap,
        "gated_within_thermal": gated_mw <= t_cap,
    }
