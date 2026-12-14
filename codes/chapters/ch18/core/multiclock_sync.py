"""Chapter 18 core sub-module 1: Multi-clock sync, EBU R37 / ITU-R BT.1359-1, SyncNet & PTS muxing.

Textbook anchor: Chapter 18 §18.1.1 (Eq. 18-1..18-3) & §18.2.1 (Eq. 18-4..18-7)
  - §18.1.1: Heterogeneous clock ppm drift, ZOH/FOH/lookahead-linear resampling,
    and Avatar Worker shared-PTS audio hold re-muxing (Eq. 18-1..18-3)
  - §18.2.1: EBU R37 [-60, +40] ms & ITU-R BT.1359-1 [-125, +45] ms asymmetric lip-sync
    windows (positive = audio leads video) and SyncNet LSE-D / LSE-C estimation (Eq. 18-4..18-7)

Epistemic classification:
  - [Exact Algorithm]: evaluate_lipsync_window, syncnet_lse_metrics,
    audio_visual_mux_pts_plan, multiclock_schedule_timeline, causal_linear_clock_resample

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "audio_visual_mux_pts_plan",
    "causal_linear_clock_resample",
    "evaluate_lipsync_window",
    "multiclock_schedule_timeline",
    "syncnet_lse_metrics",
]


def _require_finite_scalar(
    val: float,
    name: str,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate that a numeric parameter is finite and satisfies an optional lower bound."""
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
    """Convert input to finite float64 ndarray and enforce optional rank."""
    x = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite real values")
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {x.shape}")
    return x


def evaluate_lipsync_window(sync_lead_ms: float) -> dict:
    """[Exact Algorithm] Asymmetric lip-sync tolerance under EBU R37 & ITU-R BT.1359-1.

    Textbook anchor: Ch 18 §18.2.1, Eq. (18-4), Experiment E18-01 & Fig. 78.

    Unified positive audio-lead sign convention (Ch 8 Eq. 8-12 & Ch 18 Eq. 18-4):
        sync_lead_ms = Delta_AV = t_video - t_audio  (ms)
        sync_lead_ms > 0  ==> audio LEADS video (physically unnatural -> EBU R37 +40 ms / BT.1359-1 +45 ms cap)
        sync_lead_ms < 0  ==> audio LAGS video  (natural acoustic propagation -> EBU R37 -60 ms / BT.1359-1 -125 ms cap)
        audio_lag_ms = -sync_lead_ms = t_audio - t_video (positive when audio lags video)
    """
    lead = _require_finite_scalar(sync_lead_ms, "sync_lead_ms")
    # Eq. (18-4): EBU R37 [-60, +40] ms broadcast/close-up band vs. ITU-R BT.1359-1 [-125, +45] / [-185, +90] ms.
    in_tight = -60.0 <= lead <= 40.0
    in_detect = -125.0 <= lead <= 45.0
    in_accept = -185.0 <= lead <= 90.0

    # Positive margin means inside window; negative means overshoot past nearest edge.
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
        "in_ebu_r37_tight_window": in_tight,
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
    """[Exact Algorithm] Compute SyncNet LSE-D, LSE-C, and sub-frame parabolic sync offset.

    Textbook anchor: Ch 18 §18.2.1, Eq. (18-5)–(18-7), Experiment E18-02.
    For candidate shifts s in [-max_shift_frames, +max_shift_frames]:
        d(s) = mean_{t in overlap} || v[t] - a[t + s] ||_2
    If audio lags video by +k frames (a[t + k] matches v[t]), minimum occurs at s* = +k,
    giving audio_lag_ms = +k * (1000 / fps) and sync_lead_ms = -k * (1000 / fps).
    """
    a = _as_finite_array(audio_emb, "audio_emb", ndim=2)  # (T, D)
    v = _as_finite_array(video_emb, "video_emb", ndim=2)  # (T, D)
    fps = _require_finite_scalar(fps, "fps", min_val=0.0, strict_min=True)
    if a.shape != v.shape:
        raise ValueError(f"audio_emb {a.shape} and video_emb {v.shape} must share shape (T, D)")
    t_len = a.shape[0]
    if max_shift_frames < 1 or max_shift_frames >= t_len - 1:
        raise ValueError("max_shift_frames must satisfy 1 <= max_shift_frames < T - 1")

    if l2_normalize:
        a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)  # (T, D)
        v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)  # (T, D)

    shifts = np.arange(-max_shift_frames, max_shift_frames + 1, dtype=int)  # (2*S+1,)
    dists = np.empty(shifts.size, dtype=np.float64)  # (2*S+1,)
    for idx, s in enumerate(shifts):
        if s >= 0:
            v_slice = v[: t_len - s]  # (T-s, D)
            a_slice = a[s:]  # (T-s, D)
        else:
            v_slice = v[-s:]  # (T+s, D)
            a_slice = a[: t_len + s]  # (T+s, D)
        # Eq. (18-5): mean L2 distance over overlapping frame pairs.
        frame_dists = np.linalg.norm(v_slice - a_slice, axis=-1)  # (T_ovlp,)
        dists[idx] = float(np.mean(frame_dists))

    best_idx = int(np.argmin(dists))
    best_shift = int(shifts[best_idx])
    lse_d = float(dists[best_idx])
    median_dist = float(np.median(dists))
    mean_dist = float(np.mean(dists))
    # Eq. (18-6): confidence margin between median misaligned distance and best-shift minimum.
    lse_c = median_dist - lse_d
    lse_c_mean = mean_dist - lse_d

    # Eq. (18-7): sub-frame parabolic interpolation around interior minimum (skip exact zero floor).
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
    """[Exact Algorithm] Compare raw TTS publish vs. Avatar-Worker shared-PTS audio hold.

    Textbook anchor: Ch 18 §18.1.1, Eq. (18-3), Experiment E18-01 & Fig. 78.
    Why hold audio: publishing TTS directly while the avatar buffers co-articulation
    lookahead + GPU render makes audio arrive early by > +40 ms (breaching EBU R37 [-60, +40] ms
    and ITU-R BT.1359-1 +45 ms audio-lead limits); holding audio to share video PTS caps skew to <= 0.5 frame.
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

    # Un-muxed: audio arrives early by +video_extra_delay_ms -> sync_lead > 0 violation!
    unmuxed_sync_lead_ms = video_extra_delay_ms
    unmuxed_eval = evaluate_lipsync_window(unmuxed_sync_lead_ms)

    # Eq. (18-3): optimal audio hold tau_hold* = L_la / f_v + tau_ren leaves <= 0.5 frame quant skew.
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


def multiclock_schedule_timeline(
    duration_s: float,
    clock_rates_hz: dict[str, float],
    clock_ppm_drift: dict[str, float] | None = None,
    reference_clock: str | None = None,
) -> dict:
    """[Exact Algorithm] Analyze heterogeneous clock tick budgets, ZOH staleness & SRO drift.

    Textbook anchor: Ch 18 §18.1.1, Eq. (18-1), Experiment E18-03 & Fig. 79.
    For uniform phase, RMS age is T_k / sqrt(3), jitter std is T_k / sqrt(12).
    """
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
        rms_stale_ms = period_ms / math.sqrt(3.0)
        rel_ppm = ppm - ref_ppm
        # Eq. (18-1): cumulative relative oscillator drift T * (eps_k - eps_ref) * 1e-6 s -> ms.
        drift_ms = dur * rel_ppm * 1e-3
        clocks_summary[name] = {
            "rate_hz": r,
            "period_ms": period_ms,
            "zoh_worst_staleness_ms": period_ms,
            "zoh_mean_staleness_ms": period_ms / 2.0,
            "zoh_std_staleness_ms": period_ms / math.sqrt(12.0),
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
    """[Exact Algorithm] Resample a low-rate stream (e.g. 25 Hz) onto target timestamps (e.g. 90 Hz).

    Textbook anchor: Ch 18 §18.1.1, Eq. (18-2), Experiment E18-03.
    Modes:
      - "causal_zoh":       0 ms lookahead, mean delay = 0.5 / f_src (staircase jumps)
      - "causal_foh":       0 ms lookahead, linear past extrapolation (zero lag on ramps)
      - "lookahead_linear": 1-frame lookahead (1000 / f_src ms), smooth zero-phase interp
    """
    src = _as_finite_array(src_values, "src_values", ndim=1)  # (T_src,)
    dst_t = _as_finite_array(dst_times_s, "dst_times_s", ndim=1)  # (T_dst,)
    f_src = _require_finite_scalar(src_rate_hz, "src_rate_hz", min_val=0.0, strict_min=True)
    if src.size < 2:
        raise ValueError("src_values must have at least 2 samples")
    if mode not in ("causal_zoh", "causal_foh", "lookahead_linear"):
        raise ValueError(f"Unsupported resampling mode: {mode}")

    pos = dst_t * f_src  # (T_dst,)
    k = np.floor(pos).astype(int)  # (T_dst,)
    frac = pos - k  # (T_dst,) in [0, 1)
    n = src.size

    if mode == "causal_zoh":
        idx = np.clip(k, 0, n - 1)
        out = src[idx].copy()  # (T_dst,)
        lookahead_ms = 0.0
        mean_delay_ms = 500.0 / f_src
    elif mode == "causal_foh":
        k0 = np.clip(k, 0, n - 1)
        km = np.clip(k - 1, 0, n - 1)
        slope = src[k0] - src[km]
        slope = np.where(k <= 0, 0.0, slope)  # no past sample before k=0
        out = src[k0] + frac * slope  # (T_dst,)
        lookahead_ms = 0.0
        mean_delay_ms = 0.0
    else:  # lookahead_linear
        k0 = np.clip(k, 0, n - 1)
        k1 = np.clip(k + 1, 0, n - 1)
        w = np.where(k >= n - 1, 0.0, np.clip(frac, 0.0, 1.0))
        out = (1.0 - w) * src[k0] + w * src[k1]  # (T_dst,)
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
