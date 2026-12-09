"""Chapter 4 core module 2: 3D TMRoPE, 40 ms AV block scheduler & ARIA alignment.

Pedagogical Map (Ch 04 §4.3.2 & §4.4.3, ``chapters/04_multistream-omni-architectures.md``):
- §4.3.2 (Eq. 4-20..4-22): 1D RoPE, 3D Time-Aligned Multimodal RoPE (TMRoPE) with
  ``[16, 24, 24]`` split-rotation verifying 1D degeneration for text ``(n, n, n)``,
  norm preservation, and 3D relative-offset invariance; plus the 40 ms wall-clock
  2-second chronological audio-video interleaved block scheduler.
- §4.4.3 (Eq. 4-31): ARIA (Adaptive Rate Interleave Alignment, Qwen3.5-Omni) prefix
  ratio monitor vs. fixed ``m:n`` interleaving overshoot & trailing-tail comparison.

Epistemic Layer:
- ``[Exact Algorithm]`` across all rotary transforms, wall-clock schedulers, and ARIA prefix monitors.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. 3D TMRoPE [16, 24, 24] Split-Rotation
# ---------------------------------------------------------------------------

def rope_1d_vector(x: np.ndarray, pos: int | float, base: float = 10000.0) -> np.ndarray:
    """[Exact Algorithm] Standard 1D RoPE on vector ``x (..., d_h)`` (Ch 04 §4.3.2, Eq. 4-20 baseline)."""
    v = np.asarray(x, dtype=np.float64)
    if v.ndim < 1 or v.shape[-1] % 2 != 0 or v.shape[-1] == 0:
        raise ValueError("last dimension of x must be a positive even integer")
    if not np.all(np.isfinite(v)):
        raise ValueError("x must contain finite real numbers")
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError("base must be finite and positive")

    d_h = v.shape[-1]
    pair_idx = np.arange(0, d_h, 2, dtype=np.float64)
    inv_freq = 1.0 / (base ** (pair_idx / d_h))
    angles = float(pos) * inv_freq
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    out = np.empty_like(v)
    out[..., 0::2] = v[..., 0::2] * cos_a - v[..., 1::2] * sin_a
    out[..., 1::2] = v[..., 0::2] * sin_a + v[..., 1::2] * cos_a
    return out


def tmrope_3d_rotate(
    x: np.ndarray,
    pos_3d: tuple[int | float, int | float, int | float] | np.ndarray,
    mrope_section: tuple[int, int, int] = (16, 24, 24),
    base: float = 10000.0,
) -> np.ndarray:
    """[Exact Algorithm] 3D TMRoPE ``[16, 24, 24]`` split-rotation on ``x (..., d_h)`` (Ch 04 §4.3.2, Eq. 4-20 & 4-22).

    Partitions ``d_h // 2`` frequency pairs into ``(s_t, s_h, s_w)``; when
    ``p_t == p_h == p_w == n`` (text or audio), this degenerates identically to 1D RoPE.
    """
    v = np.asarray(x, dtype=np.float64)
    if v.ndim < 1 or v.shape[-1] % 2 != 0 or v.shape[-1] == 0:
        raise ValueError("last dimension of x must be a positive even integer")
    if not np.all(np.isfinite(v)):
        raise ValueError("x must contain finite real numbers")
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError("base must be finite and positive")

    sec = tuple(int(s) for s in mrope_section)
    if len(sec) != 3 or any(s <= 0 for s in sec):
        raise ValueError("mrope_section must be 3 positive integers (s_t, s_h, s_w)")
    d_h = v.shape[-1]
    if sum(sec) != d_h // 2:
        raise ValueError(
            f"sum(mrope_section)={sum(sec)} must equal d_h // 2 = {d_h // 2}"
        )

    p = np.asarray(pos_3d, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("pos_3d must be a finite 3-tuple (p_t, p_h, p_w)")

    pair_idx = np.arange(0, d_h, 2, dtype=np.float64)
    inv_freq = 1.0 / (base ** (pair_idx / d_h))

    pos_per_pair = np.concatenate([
        np.full(sec[0], p[0], dtype=np.float64),
        np.full(sec[1], p[1], dtype=np.float64),
        np.full(sec[2], p[2], dtype=np.float64),
    ])
    angles = pos_per_pair * inv_freq
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    out = np.empty_like(v)
    out[..., 0::2] = v[..., 0::2] * cos_a - v[..., 1::2] * sin_a
    out[..., 1::2] = v[..., 0::2] * sin_a + v[..., 1::2] * cos_a
    return out


# ---------------------------------------------------------------------------
# 2. 40 ms Wall-Clock & 2-Second Chronological AV Block Scheduler
# ---------------------------------------------------------------------------

def wallclock_tick_id(timestamp_sec: float, tick_ms: float = 40.0, offset: int = 0) -> int:
    """[Exact Algorithm] Causal TMRoPE wall-clock floor tick ``floor(tau / tick_ms) + offset`` (Ch 04 §4.3.2, Eq. 4-21)."""
    if not math.isfinite(timestamp_sec) or timestamp_sec < 0.0:
        raise ValueError("timestamp_sec must be finite and non-negative")
    if not math.isfinite(tick_ms) or tick_ms <= 0.0:
        raise ValueError("tick_ms must be finite and positive")
    # Small epsilon prevents IEEE-754 floor boundary jitter on exact multiples (e.g. 0.12 / 0.04 = 2.9999999999999996)
    return int(math.floor((timestamp_sec * 1000.0) / tick_ms + 1e-9)) + int(offset)


def schedule_2s_av_blocks(
    duration_sec: float,
    *,
    audio_hz: float = 25.0,
    video_fps: float = 2.0,
    patch_grid: tuple[int, int] = (4, 4),
    block_sec: float = 2.0,
    tick_ms: float = 40.0,
    start_offset: int = 0,
) -> dict[str, object]:
    """[Exact Algorithm] Chronological 2-second AV block TMRoPE scheduler (Ch 04 §4.3.2, Eq. 4-21).

    Emits ``[vid_blk_0, aud_blk_0, vid_blk_1, aud_blk_1, ...]`` and measures exact 1D
    sequential index gap vs. 3D TMRoPE wall-clock tick skew between co-occurring AV pairs.
    """
    if duration_sec <= 0.0 or not math.isfinite(duration_sec):
        raise ValueError("duration_sec must be finite and positive")
    if audio_hz <= 0.0 or video_fps <= 0.0 or block_sec <= 0.0 or tick_ms <= 0.0:
        raise ValueError("rates, block_sec, and tick_ms must be positive")
    grid_h, grid_w = patch_grid
    if grid_h < 1 or grid_w < 1:
        raise ValueError("patch_grid dimensions must be >= 1")

    n_blocks = int(math.ceil(duration_sec / block_sec - 1e-9))
    n_aud_total = int(round(duration_sec * audio_hz))
    n_vid_frames = int(round(duration_sec * video_fps))

    aud_times = np.arange(n_aud_total, dtype=np.float64) / audio_hz
    vid_times = np.arange(n_vid_frames, dtype=np.float64) / video_fps

    stream: list[dict[str, object]] = []
    seq_idx = 0
    for blk in range(n_blocks):
        t_start = blk * block_sec
        t_end = min((blk + 1) * block_sec, duration_sec)
        # Video frames inside current 2s block
        for vf_idx, tau_v in enumerate(vid_times):
            if t_start - 1e-9 <= tau_v < t_end - 1e-9:
                pt = wallclock_tick_id(float(tau_v), tick_ms=tick_ms, offset=start_offset)
                for r in range(grid_h):
                    for c in range(grid_w):
                        stream.append({
                            "seq_idx_1d": seq_idx,
                            "block_idx": blk,
                            "modality": "video",
                            "frame_idx": vf_idx,
                            "timestamp_sec": float(tau_v),
                            "pos_3d": (pt, r, c),
                        })
                        seq_idx += 1
        # Audio tokens inside current 2s block
        for af_idx, tau_a in enumerate(aud_times):
            if t_start - 1e-9 <= tau_a < t_end - 1e-9:
                pt = wallclock_tick_id(float(tau_a), tick_ms=tick_ms, offset=start_offset)
                stream.append({
                    "seq_idx_1d": seq_idx,
                    "block_idx": blk,
                    "modality": "audio",
                    "frame_idx": af_idx,
                    "timestamp_sec": float(tau_a),
                    "pos_3d": (pt, pt, pt),
                })
                seq_idx += 1

    # Measure alignment between every video frame (patch (0,0)) and the nearest-timestamp audio token
    audio_items = [item for item in stream if item["modality"] == "audio"]
    max_tmrope_tick_skew = 0
    max_1d_index_gap = 0
    matched_pairs: list[dict[str, object]] = []
    if audio_items:
        for item in stream:
            if item["modality"] == "video" and item["pos_3d"][1] == 0 and item["pos_3d"][2] == 0:
                pt = int(item["pos_3d"][0])
                tau_v = float(item["timestamp_sec"])
                a_match = min(
                    audio_items,
                    key=lambda a: (
                        round(abs(float(a["timestamp_sec"]) - tau_v), 12),
                        abs(int(a["pos_3d"][0]) - pt),
                        int(a["seq_idx_1d"]),
                    ),
                )
                gap_1d = abs(int(a_match["seq_idx_1d"]) - int(item["seq_idx_1d"]))
                skew_3d = abs(int(a_match["pos_3d"][0]) - pt)
                max_1d_index_gap = max(max_1d_index_gap, gap_1d)
                max_tmrope_tick_skew = max(max_tmrope_tick_skew, skew_3d)
                matched_pairs.append({
                    "timestamp_sec": item["timestamp_sec"],
                    "tmrope_tick": pt,
                    "audio_timestamp_sec": a_match["timestamp_sec"],
                    "audio_tmrope_tick": int(a_match["pos_3d"][0]),
                    "video_seq_1d": item["seq_idx_1d"],
                    "audio_seq_1d": a_match["seq_idx_1d"],
                    "gap_1d_tokens": gap_1d,
                    "gap_tmrope_ticks": skew_3d,
                })

    return {
        "n_blocks": n_blocks,
        "total_tokens": len(stream),
        "n_audio_tokens": n_aud_total,
        "n_video_frames": n_vid_frames,
        "n_video_tokens": n_vid_frames * grid_h * grid_w,
        "max_1d_index_gap": max_1d_index_gap,
        "max_tmrope_tick_skew": max_tmrope_tick_skew,
        "matched_pairs": matched_pairs,
        "stream": stream,
    }


# ---------------------------------------------------------------------------
# 3. ARIA: Adaptive Rate Interleave Alignment (Qwen3.5-Omni, arXiv:2604.15804)
# ---------------------------------------------------------------------------

def aria_interleave(
    text_tokens: Sequence[object],
    speech_frames: Sequence[object],
) -> dict[str, object]:
    """[Exact Algorithm] Adaptive Rate Interleave Alignment (ARIA) scheduler (Ch 04 §4.4.3, Eq. 4-31; arXiv:2604.15804).

    Enforces ``(N_speech(prefix) + 1) / N_text(prefix) <= R_global`` at every step so the
    Talker speech stream never outruns the Thinker text stream.
    """
    n_txt = len(text_tokens)
    n_sp = len(speech_frames)
    if n_txt == 0 and n_sp == 0:
        return {
            "sequence": [],
            "global_ratio": 0.0,
            "max_prefix_ratio": 0.0,
            "prefix_invariant_holds": True,
            "max_speech_burst": 0,
            "ratio_trace": [],
        }
    if n_txt == 0:
        seq = [("speech", s) for s in speech_frames]
        return {
            "sequence": seq,
            "global_ratio": float("inf"),
            "max_prefix_ratio": float("inf"),
            "prefix_invariant_holds": True,
            "max_speech_burst": n_sp,
            "ratio_trace": [],
        }

    r_global = n_sp / float(n_txt)
    seq: list[tuple[str, object]] = []
    ratio_trace: list[float] = []
    i_txt, i_sp = 0, 0
    cur_sp_burst = 0
    max_sp_burst = 0
    tol = 1e-12

    while i_txt < n_txt or i_sp < n_sp:
        if i_sp < n_sp and i_txt > 0 and ((i_sp + 1) / float(i_txt)) <= r_global + tol:
            seq.append(("speech", speech_frames[i_sp]))
            i_sp += 1
            cur_sp_burst += 1
            max_sp_burst = max(max_sp_burst, cur_sp_burst)
        elif i_txt < n_txt:
            seq.append(("text", text_tokens[i_txt]))
            i_txt += 1
            cur_sp_burst = 0
        else:
            seq.append(("speech", speech_frames[i_sp]))
            i_sp += 1
            cur_sp_burst += 1
            max_sp_burst = max(max_sp_burst, cur_sp_burst)
        if i_txt > 0:
            ratio_trace.append(i_sp / float(i_txt))

    max_prefix = max(ratio_trace) if ratio_trace else 0.0
    invariant_ok = max_prefix <= r_global + 1e-9
    return {
        "sequence": seq,
        "global_ratio": r_global,
        "max_prefix_ratio": max_prefix,
        "prefix_invariant_holds": invariant_ok,
        "max_speech_burst": max_sp_burst,
        "ratio_trace": ratio_trace,
    }


def compare_aria_vs_fixed_interleave(
    n_text_tokens: int,
    n_speech_frames: int,
    fixed_text_chunk: int = 1,
    fixed_speech_chunk: int = 2,
) -> dict[str, float | int | bool]:
    """[Exact Algorithm] Compare ARIA vs fixed m:n interleaving overshoot & trailing tail (Ch 04 §4.4.3, Eq. 4-31)."""
    if n_text_tokens < 1 or n_speech_frames < 1:
        raise ValueError("n_text_tokens and n_speech_frames must be >= 1")
    if fixed_text_chunk < 1 or fixed_speech_chunk < 1:
        raise ValueError("fixed chunk sizes must be >= 1")

    r_global = n_speech_frames / float(n_text_tokens)
    aria_res = aria_interleave(list(range(n_text_tokens)), list(range(n_speech_frames)))

    # Trailing speech after last text token in ARIA
    aria_seq = aria_res["sequence"]
    last_txt_aria = max(idx for idx, (kind, _) in enumerate(aria_seq) if kind == "text")
    aria_tail = len(aria_seq) - 1 - last_txt_aria

    # Simulate fixed ratio interleaving
    fixed_seq: list[tuple[str, int]] = []
    it, is_ = 0, 0
    max_fixed_ratio = 0.0
    while it < n_text_tokens or is_ < n_speech_frames:
        for _ in range(fixed_text_chunk):
            if it < n_text_tokens:
                fixed_seq.append(("text", it))
                it += 1
                max_fixed_ratio = max(max_fixed_ratio, is_ / float(it))
        for _ in range(fixed_speech_chunk):
            if is_ < n_speech_frames:
                fixed_seq.append(("speech", is_))
                is_ += 1
                if it > 0:
                    max_fixed_ratio = max(max_fixed_ratio, is_ / float(it))

    last_txt_fixed = max(idx for idx, (kind, _) in enumerate(fixed_seq) if kind == "text")
    fixed_tail = len(fixed_seq) - 1 - last_txt_fixed

    return {
        "global_ratio": r_global,
        "fixed_ratio": fixed_speech_chunk / float(fixed_text_chunk),
        "aria_max_prefix_ratio": float(aria_res["max_prefix_ratio"]),
        "aria_max_overshoot": max(0.0, float(aria_res["max_prefix_ratio"]) - r_global),
        "aria_trailing_speech_tail": int(aria_tail),
        "aria_invariant_holds": bool(aria_res["prefix_invariant_holds"]),
        "fixed_max_prefix_ratio": max_fixed_ratio,
        "fixed_max_overshoot": max(0.0, max_fixed_ratio - r_global),
        "fixed_trailing_speech_tail": int(fixed_tail),
    }
