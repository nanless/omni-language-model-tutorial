"""G22 (Ch15): Symmetric RoPE long-CoT attention dilution, reinjection & 12.5->100 Hz crop_and_zoom.

Implements:
1. Physics-symmetric 1D RoPE relative-distance kernel
   ``K_rope(Delta) = (2 / d_head) * sum_{j=0}^{d_head/2 - 1} cos(Delta * theta_j)``,
   verifying exact even symmetry ``K_rope(Delta) == K_rope(-Delta)``.
2. Long-CoT audio attention dilution simulation (``k = 10 -> 400`` thinking
   tokens) comparing baseline (no reinjection, zero bias) against periodic
   audio anchor reinjection + audio attention bias recovery.
3. Local high-rate re-listening ``crop_and_zoom_resample`` (``12.5 Hz -> 100 Hz``,
   i.e. ``80 ms -> 10 ms`` frame width) resolving sub-80 ms short transients /
   double-taps that collapse into a single smeared bin at 12.5 Hz.
4. Dynamic frame merging with exact physical timestamp conservation
   ``t_k = sum_{j < k} dt_j`` and ``sum(dt_merged) == sum(dt_raw)``.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def rope_distance_kernel(
    deltas: np.ndarray | float,
    *,
    d_head: int = 128,
    base: float = 10000.0,
) -> np.ndarray:
    """Symmetric RoPE expected inner-product kernel ``(2/d) * sum_j cos(Delta * theta_j)``."""
    if d_head <= 0 or d_head % 2 != 0:
        raise ValueError("d_head must be a positive even integer")
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError("base must be finite and positive")

    d_arr = np.asarray(deltas, dtype=np.float64)
    if not np.all(np.isfinite(d_arr)):
        raise ValueError("deltas must contain finite values")

    j = np.arange(d_head // 2, dtype=np.float64)
    inv_freq = base ** (-2.0 * j / float(d_head))
    return np.mean(np.cos(d_arr[..., None] * inv_freq), axis=-1)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v)


def simulate_rope_attention_dilution(
    cot_steps: Sequence[int] = (10, 50, 100, 200, 400),
    *,
    n_audio_tokens: int = 32,
    d_head: int = 128,
    base: float = 10000.0,
    logit_scale: float = 4.0,
    reinject_period: int = 64,
    reinject_tokens: int = 8,
    audio_bias: float = 1.2,
) -> dict[str, object]:
    """Simulate RoPE long-CoT audio attention dilution & periodic reinjection recovery.

    At reasoning step ``k``, the query at position ``p_q = n_audio + k`` attends to:
    - Original audio tokens at positions ``0 .. n_audio - 1`` (distance ``k+1 .. k+n_audio``),
    - Thinking tokens at positions ``n_audio .. n_audio + k - 1`` (distance ``1 .. k``).
    With periodic reinjection, every ``reinject_period`` thinking steps a compact
    block of ``reinject_tokens`` audio anchors is re-injected near the current
    position, resetting relative RoPE distance and adding ``audio_bias``.
    """
    steps = [int(k) for k in cot_steps]
    if not steps or any(k < 1 for k in steps):
        raise ValueError("cot_steps must contain positive integers")
    if n_audio_tokens < 1 or reinject_period < 1 or reinject_tokens < 1:
        raise ValueError("n_audio_tokens, reinject_period, and reinject_tokens must be >= 1")

    max_k = max(steps)
    max_reinj_blocks = max_k // reinject_period
    max_dist = n_audio_tokens + max_k + max_reinj_blocks * reinject_tokens
    # Precompute exact RoPE distance kernel for all integer distances 0..max_dist once
    kernel_lut = rope_distance_kernel(
        np.arange(max_dist + 1, dtype=np.float64), d_head=d_head, base=base
    )

    baseline_shares: list[float] = []
    reinject_shares: list[float] = []
    reinject_no_bias_shares: list[float] = []

    for k in steps:
        # Baseline: original audio at [0, N_a), CoT tokens at [N_a, N_a + k)
        p_q_base = n_audio_tokens + k
        d_aud_base = p_q_base - np.arange(n_audio_tokens, dtype=np.int64)
        d_cot_base = p_q_base - (n_audio_tokens + np.arange(k, dtype=np.int64))

        logits_aud_base = logit_scale * kernel_lut[d_aud_base]
        logits_cot_base = logit_scale * kernel_lut[d_cot_base]
        weights_base = _softmax_1d(np.concatenate([logits_aud_base, logits_cot_base]))
        baseline_shares.append(float(np.sum(weights_base[:n_audio_tokens])))

        # Periodic reinjection: interleave reinject_tokens audio anchors every reinject_period CoT tokens
        audio_positions: list[int] = list(range(n_audio_tokens))
        cot_positions: list[int] = []
        cursor = n_audio_tokens
        for step_idx in range(1, k + 1):
            cot_positions.append(cursor)
            cursor += 1
            if step_idx % reinject_period == 0:
                audio_positions.extend(range(cursor, cursor + reinject_tokens))
                cursor += reinject_tokens

        p_q_re = cursor
        d_aud_re = p_q_re - np.asarray(audio_positions, dtype=np.int64)
        d_cot_re = p_q_re - np.asarray(cot_positions, dtype=np.int64)

        logits_aud_nobias = logit_scale * kernel_lut[d_aud_re]
        logits_cot_re = logit_scale * kernel_lut[d_cot_re]

        w_re_nobias = _softmax_1d(np.concatenate([logits_aud_nobias, logits_cot_re]))
        reinject_no_bias_shares.append(float(np.sum(w_re_nobias[: len(audio_positions)])))

        w_re_bias = _softmax_1d(np.concatenate([logits_aud_nobias + audio_bias, logits_cot_re]))
        reinject_shares.append(float(np.sum(w_re_bias[: len(audio_positions)])))

    # Symmetry check on RoPE distance kernel
    probe_deltas = np.array([1.0, 10.0, 64.0, 200.0, 400.0])
    sym_err = float(
        np.max(
            np.abs(
                rope_distance_kernel(probe_deltas, d_head=d_head, base=base)
                - rope_distance_kernel(-probe_deltas, d_head=d_head, base=base)
            )
        )
    )

    return {
        "cot_steps": steps,
        "baseline_audio_share": baseline_shares,
        "reinject_only_audio_share": reinject_no_bias_shares,
        "reinject_plus_bias_audio_share": reinject_shares,
        "rope_symmetry_error": sym_err,
    }


def _frame_rms_envelope(
    signal: np.ndarray,
    sr: int,
    frame_hz: float,
    t_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute non-overlapping frame RMS envelope at ``frame_hz``."""
    step_samples = max(1, int(round(sr / frame_hz)))
    n_frames = len(signal) // step_samples
    if n_frames < 1:
        raise ValueError("Signal segment is shorter than one analysis frame")
    trimmed = signal[: n_frames * step_samples].reshape(n_frames, step_samples)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    dt = np.full(n_frames, step_samples / float(sr), dtype=np.float64)
    times = t_offset + (np.arange(n_frames, dtype=np.float64) + 0.5) * dt
    return times, dt, rms


def _count_local_peaks(values: np.ndarray, threshold: float) -> list[int]:
    peaks: list[int] = []
    n = len(values)
    for i in range(n):
        if values[i] <= threshold:
            continue
        left_ok = (i == 0) or (values[i] >= values[i - 1])
        right_ok = (i == n - 1) or (values[i] > values[i + 1])
        if left_ok and right_ok:
            peaks.append(i)
    return peaks


def _median_1d(values: np.ndarray) -> float:
    s = np.sort(values)
    n = s.size
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def crop_and_zoom_resample(
    signal: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    *,
    coarse_hz: float = 12.5,
    fine_hz: float = 100.0,
) -> dict[str, object]:
    """Coarse ``12.5 Hz`` scan vs. local ``100 Hz`` crop-and-zoom re-listening.

    Args:
        signal: 1D waveform array sampled at ``sr`` Hz.
        sr: Sampling rate in Hz (e.g. ``16000``).
        t_start, t_end: Crop window bounds in seconds.
        coarse_hz: Global coarse encoder frame rate (default ``12.5`` Hz = ``80 ms``).
        fine_hz: Local zoomed frame rate (default ``100.0`` Hz = ``10 ms``).
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 1 or sig.size == 0 or not np.all(np.isfinite(sig)):
        raise ValueError("signal must be a non-empty finite 1D array")
    if sr <= 0 or coarse_hz <= 0.0 or fine_hz <= coarse_hz:
        raise ValueError("Require sr > 0 and fine_hz > coarse_hz > 0")

    duration = sig.size / float(sr)
    if not (0.0 <= t_start < t_end <= duration + 1e-9):
        raise ValueError(f"Crop window [{t_start}, {t_end}] out of [0, {duration}]")

    c_times, c_dt, c_rms = _frame_rms_envelope(sig, sr, coarse_hz, t_offset=0.0)
    i0 = int(round(t_start * sr))
    i1 = min(sig.size, int(round(t_end * sr)))
    crop = sig[i0:i1]
    f_times, f_dt, f_rms = _frame_rms_envelope(crop, sr, fine_hz, t_offset=i0 / float(sr))

    # Measure peak-to-median contrast & resolved transient peaks inside crop window
    in_crop_mask = (c_times >= t_start) & (c_times <= t_end)
    c_crop_rms = c_rms[in_crop_mask] if np.any(in_crop_mask) else c_rms

    c_floor = _median_1d(c_rms) + 1e-12
    f_floor = _median_1d(f_rms) + 1e-12
    c_peak = float(np.max(c_crop_rms))
    f_peak = float(np.max(f_rms))

    c_thresh = 0.5 * (c_peak + c_floor)
    f_thresh = 0.5 * (f_peak + f_floor)
    c_peaks = _count_local_peaks(c_crop_rms, c_thresh)
    f_peaks = _count_local_peaks(f_rms, f_thresh)

    return {
        "coarse_hz": float(coarse_hz),
        "fine_hz": float(fine_hz),
        "zoom_factor": float(fine_hz / coarse_hz),
        "coarse_times": c_times,
        "coarse_dt": c_dt,
        "coarse_rms": c_rms,
        "fine_times": f_times,
        "fine_dt": f_dt,
        "fine_rms": f_rms,
        "coarse_peak_rms": c_peak,
        "fine_peak_rms": f_peak,
        "coarse_contrast_ratio": c_peak / c_floor,
        "fine_contrast_ratio": f_peak / f_floor,
        "coarse_resolved_peaks": len(c_peaks),
        "fine_resolved_peaks": len(f_peaks),
    }


def dynamic_frame_merge(
    features: np.ndarray,
    dt_frames: np.ndarray,
    *,
    similarity_threshold: float = 0.95,
) -> dict[str, object]:
    """Merge adjacent similar frames while strictly conserving ``t_k = sum_{j < k} dt_j``.

    Consecutive frames whose cosine similarity with the current group's anchor
    exceeds ``similarity_threshold`` are merged via duration-weighted averaging;
    their durations sum exactly so every boundary timestamp and total duration
    are conserved.
    """
    feat = np.asarray(features, dtype=np.float64)
    dt = np.asarray(dt_frames, dtype=np.float64)
    if feat.ndim != 2 or feat.shape[0] == 0:
        raise ValueError("features must be a non-empty 2D array (T, D)")
    if dt.shape != (feat.shape[0],) or np.any(dt <= 0.0) or not np.all(np.isfinite(dt)):
        raise ValueError("dt_frames must be positive finite 1D array matching features length")
    if not np.all(np.isfinite(feat)):
        raise ValueError("features must be finite")

    norms = np.linalg.norm(feat, axis=1)
    merged_feats: list[np.ndarray] = []
    merged_dts: list[float] = []
    group_sizes: list[int] = []

    g_anchor = feat[0]
    g_anchor_norm = norms[0]
    g_weighted_sum = feat[0] * dt[0]
    g_dt = float(dt[0])
    g_count = 1

    for idx in range(1, feat.shape[0]):
        denom = g_anchor_norm * norms[idx]
        if denom == 0.0:
            cos_sim = 1.0 if (g_anchor_norm == 0.0 and norms[idx] == 0.0) else 0.0
        else:
            cos_sim = float(np.dot(g_anchor, feat[idx]) / denom)

        if cos_sim >= similarity_threshold:
            g_weighted_sum = g_weighted_sum + feat[idx] * dt[idx]
            g_dt += float(dt[idx])
            g_count += 1
        else:
            merged_feats.append(g_weighted_sum / g_dt)
            merged_dts.append(g_dt)
            group_sizes.append(g_count)
            g_anchor = feat[idx]
            g_anchor_norm = norms[idx]
            g_weighted_sum = feat[idx] * dt[idx]
            g_dt = float(dt[idx])
            g_count = 1

    merged_feats.append(g_weighted_sum / g_dt)
    merged_dts.append(g_dt)
    group_sizes.append(g_count)

    dt_out = np.asarray(merged_dts, dtype=np.float64)
    t_ends = np.cumsum(dt_out)
    t_starts = np.concatenate([[0.0], t_ends[:-1]])
    total_raw = float(np.sum(dt))
    total_merged = float(np.sum(dt_out))

    return {
        "merged_features": np.vstack(merged_feats),
        "merged_dt": dt_out,
        "t_starts": t_starts,
        "t_ends": t_ends,
        "group_sizes": group_sizes,
        "compression_ratio": float(feat.shape[0] / float(dt_out.size)),
        "total_duration_raw": total_raw,
        "total_duration_merged": total_merged,
        "duration_conservation_error": abs(total_raw - total_merged),
    }


def run_demo() -> dict[str, object]:
    """Run deterministic G22 demo: RoPE dilution/reinjection, crop_and_zoom & timestamp merge."""
    # 1. RoPE long-CoT dilution k = 10 -> 400 and reinjection recovery
    dil = simulate_rope_attention_dilution(cot_steps=(10, 50, 100, 200, 400))

    # 2. 12.5 Hz -> 100 Hz crop_and_zoom on a 1.0 s signal containing two 12 ms transients
    # separated by 30 ms (both fall inside a single 80 ms coarse bin at 12.5 Hz!)
    sr = 16000
    t = np.arange(sr, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(22)
    sig = rng.normal(0.0, 0.02, size=sr)
    pulse1 = (t >= 0.410) & (t < 0.422)
    pulse2 = (t >= 0.452) & (t < 0.464)
    sig[pulse1] += 1.0 * np.sin(2.0 * math.pi * 1800.0 * t[pulse1])
    sig[pulse2] += 1.0 * np.sin(2.0 * math.pi * 1800.0 * t[pulse2])

    cz = crop_and_zoom_resample(sig, sr, t_start=0.32, t_end=0.64, coarse_hz=12.5, fine_hz=100.0)

    # 3. Dynamic frame merge with mixed coarse (80 ms) + zoomed (10 ms) durations
    # 4 identical static frames (80 ms) + 4 distinct transient frames (10 ms) + 4 static (80 ms)
    v_static_a = np.array([1.0, 0.0, 0.0, 0.0])
    v_static_b = np.array([0.0, 0.0, 0.0, 1.0])
    feats = np.vstack(
        [
            np.tile(v_static_a, (4, 1)),
            np.eye(4, dtype=np.float64),
            np.tile(v_static_b, (4, 1)),
        ]
    )
    dts = np.array([0.08] * 4 + [0.01] * 4 + [0.08] * 4, dtype=np.float64)
    merged = dynamic_frame_merge(feats, dts, similarity_threshold=0.95)

    return {
        "kernel_id": "G22",
        "rope_symmetry_error": dil["rope_symmetry_error"],
        "baseline_audio_share_k10": round(dil["baseline_audio_share"][0], 4),
        "baseline_audio_share_k400": round(dil["baseline_audio_share"][-1], 4),
        "reinject_plus_bias_share_k400": round(dil["reinject_plus_bias_audio_share"][-1], 4),
        "coarse_12p5hz_resolved_peaks": cz["coarse_resolved_peaks"],
        "fine_100hz_resolved_peaks": cz["fine_resolved_peaks"],
        "coarse_contrast_ratio": round(float(cz["coarse_contrast_ratio"]), 3),
        "fine_contrast_ratio": round(float(cz["fine_contrast_ratio"]), 3),
        "merged_frame_count": int(merged["merged_dt"].size),
        "duration_conservation_error": float(merged["duration_conservation_error"]),
    }


if __name__ == "__main__":
    print(run_demo())
