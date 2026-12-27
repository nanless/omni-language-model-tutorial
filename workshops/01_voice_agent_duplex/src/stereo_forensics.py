"""Workshop 1: Real-WAV dual-channel single-clock forensics & ERLE/grey-zone gate.

Loads real speech WAV clips from the repository audio directory, aligns user
uplink (Ch0) and assistant downlink (Ch1) on a single 16 kHz clock, records
overlapping turns in the 300-400 ms grey zone to disk for manual review, and
enforces fail-closed ERLE >= 20 dB and prefix-cache >= 80% gates.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from workshops.conftest import read_wav_mono, read_wav_stereo, resolve_wav, write_wav_pcm16


def _frame_rms_db(signal: np.ndarray, hop_samples: int) -> np.ndarray:
    n_frames = len(signal) // hop_samples
    frames = signal[: n_frames * hop_samples].reshape(n_frames, hop_samples)
    mean_square = np.mean(frames * frames, axis=1) + 1e-12
    return 20.0 * np.log10(np.sqrt(mean_square))


def _active_segments(
    active_mask: np.ndarray,
    hop_ms: float,
    merge_gap_ms: float = 120.0,
) -> list[tuple[float, float]]:
    """Convert frame mask into contiguous (start_ms, end_ms) intervals, bridging micro-pauses."""
    raw: list[tuple[float, float]] = []
    start_idx: int | None = None
    for idx, is_active in enumerate(active_mask):
        if is_active and start_idx is None:
            start_idx = idx
        elif not is_active and start_idx is not None:
            raw.append((start_idx * hop_ms, idx * hop_ms))
            start_idx = None
    if start_idx is not None:
        raw.append((start_idx * hop_ms, len(active_mask) * hop_ms))

    if not raw:
        return []
    merged: list[tuple[float, float]] = [raw[0]]
    for st, ed in raw[1:]:
        prev_st, prev_ed = merged[-1]
        if st - prev_ed <= merge_gap_ms:
            merged[-1] = (prev_st, ed)
        else:
            merged.append((st, ed))
    return merged


def _window_mask(
    n_frames: int,
    hop_ms: float,
    windows_ms: list[tuple[float, float]],
) -> np.ndarray:
    centers = (np.arange(n_frames) + 0.5) * hop_ms
    mask = np.zeros(n_frames, dtype=bool)
    for start_ms, end_ms in windows_ms:
        mask |= (centers >= start_ms) & (centers < end_ms)
    return mask


def _extract_voiced_excerpt(wav: np.ndarray, sample_rate: int, duration_s: float, target_rms: float = 0.18) -> np.ndarray:
    """Slice a continuous voiced segment from a real speech clip and normalize RMS."""
    n_need = int(round(duration_s * sample_rate))
    hop = int(0.02 * sample_rate)
    db = _frame_rms_db(wav, hop)
    # Find the highest-energy contiguous window of length n_need
    need_frames = max(1, n_need // hop)
    if len(db) <= need_frames:
        seg = np.resize(wav, n_need).copy()
    else:
        csum = np.cumsum(np.insert(10.0 ** (db / 10.0), 0, 0.0))
        energies = csum[need_frames:] - csum[:-need_frames]
        best_f = int(np.argmax(energies))
        start = best_f * hop
        seg = wav[start : start + n_need].copy()
        if len(seg) < n_need:
            seg = np.pad(seg, (0, n_need - len(seg)))
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    seg = seg * (target_rms / rms)
    # Apply 10 ms linear fade to prevent boundary clicks.
    fade = min(int(0.01 * sample_rate), len(seg) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade)
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
    return np.clip(seg, -0.95, 0.95)


def build_real_wav_stereo_call(
    *,
    user_wav_name: str = "zh_female_clean.wav",
    agent_wav_name: str = "en_female_clean.wav",
    echo_residual_gain: float = 0.028,
    pre_aec_echo_gain: float = 0.36,
    include_grey_zone: bool = False,
) -> tuple[np.ndarray, int, np.ndarray, list[tuple[float, float]], dict[str, str]]:
    """Assemble a single-clock 16 kHz stereo call using real downloaded speech WAVs.

    Ch0 = post-AEC user uplink; Ch1 = assistant downlink playback.
    ``pre_aec_echo`` is the aligned pre-AEC microphone echo reference.
    """
    user_path = resolve_wav(user_wav_name)
    agent_path = resolve_wav(agent_wav_name)
    user_raw, sr_u = read_wav_mono(user_path)
    agent_raw, sr_a = read_wav_mono(agent_path)
    if sr_u != sr_a:
        raise ValueError(f"Sample rate mismatch: {sr_u} vs {sr_a}")
    sr = sr_u

    total_s = 7.6 if include_grey_zone else 6.2
    n_samples = int(round(total_s * sr))
    stereo = np.zeros((n_samples, 2), dtype=np.float64)

    def place(ch: int, start_s: float, clip: np.ndarray) -> None:
        st = int(round(start_s * sr))
        ed = min(n_samples, st + len(clip))
        stereo[st:ed, ch] += clip[: ed - st]

    # Turn 1: user speaks [0.20, 1.20]s -> agent replies [1.46, 2.86]s (V2V = 260 ms)
    place(0, 0.20, _extract_voiced_excerpt(user_raw, sr, 1.00, target_rms=0.20))
    agent_turn1 = _extract_voiced_excerpt(agent_raw, sr, 1.40, target_rms=0.20)
    place(1, 1.46, agent_turn1)

    # Short backchannel "uh-huh" [2.00, 2.22]s (220 ms); agent keeps talking through 2.86 s
    place(0, 2.00, _extract_voiced_excerpt(user_raw, sr, 0.22, target_rms=0.18))

    # Turn 2: agent speaks [3.20, 4.16]s, user barges in [4.00, 4.70]s (700 ms -> stop delay = 160 ms)
    place(1, 3.20, _extract_voiced_excerpt(agent_raw, sr, 0.96, target_rms=0.20))
    place(0, 4.00, _extract_voiced_excerpt(user_raw, sr, 0.70, target_rms=0.20))
    # Post-barge-in reply [4.94, 5.74]s (V2V = 240 ms)
    place(1, 4.94, _extract_voiced_excerpt(agent_raw, sr, 0.80, target_rms=0.20))

    if include_grey_zone:
        # Optional 350 ms overlapping grey-zone probe at [6.20, 6.55]s during agent [6.00, 6.64]s,
        # followed by a distinct agent response at [6.84, 7.44]s (V2V = 280 ms).
        place(1, 6.00, _extract_voiced_excerpt(agent_raw, sr, 0.64, target_rms=0.20))
        place(0, 6.20, _extract_voiced_excerpt(user_raw, sr, 0.35, target_rms=0.20))
        place(1, 6.84, _extract_voiced_excerpt(agent_raw, sr, 0.60, target_rms=0.20))

    # Inject aligned acoustic echo leakage from Ch1 playback into Ch0 (post-AEC residual)
    # and record synchronized pre-AEC microphone echo reference.
    pre_aec_echo = stereo[:, 1] * float(pre_aec_echo_gain)
    stereo[:, 0] = np.clip(stereo[:, 0] + stereo[:, 1] * float(echo_residual_gain), -1.0, 1.0)

    # Independently annotated far-end solo windows (user silent, agent active)
    solo_windows = [(1500.0, 1940.0), (2320.0, 2800.0)]
    sources = {"user_wav": str(user_path), "agent_wav": str(agent_path)}
    return stereo, sr, pre_aec_echo, solo_windows, sources


def handoff_gate(user_ends_ms: list[float], reply_starts_ms: list[float]) -> dict[str, Any]:
    """FIFO handoff matching with strict linear percentiles and fail-closed checks."""
    ends, replies = list(user_ends_ms), list(reply_starts_ms)
    if any(
        isinstance(t, (bool, np.bool_))
        or not isinstance(t, (int, float, np.integer, np.floating))
        or not np.isfinite(t)
        or t < 0
        for t in ends + replies
    ):
        return {
            "expected": len(ends),
            "paired": 0,
            "late": 0,
            "missing": len(ends),
            "failed_percentiles": ["p50", "p95", "p99"],
            "error": "invalid_timestamp",
            "v2v_ms": dict.fromkeys(("p50", "p95", "p99")),
            "passed": False,
        }
    starts = iter(sorted(replies))
    start = next(starts, None)
    gaps: list[float] = []
    missing = 0
    late = 0
    for end in sorted(ends):
        while start is not None and start < end:
            start = next(starts, None)
        if start is None:
            missing += 1
            continue
        gap = float(start - end)
        gaps.append(gap)
        late += int(gap > 2500.0)
        start = next(starts, None)
    limits = {"p50": 320.0, "p95": 400.0, "p99": 550.0}
    ranks = np.percentile(gaps, [50, 95, 99], method="linear") if gaps else [None, None, None]
    failed = [k for k, v in zip(limits, ranks) if v is None or float(v) > limits[k]]
    return {
        "expected": len(gaps) + missing,
        "paired": len(gaps),
        "late": late,
        "missing": missing,
        "failed_percentiles": failed,
        "v2v_ms": {k: None if v is None else round(float(v), 1) for k, v in zip(limits, ranks)},
        "passed": not (failed or missing or late),
    }


def audit_samples(
    wav: np.ndarray,
    sample_rate: int,
    usage: list[dict[str, int]],
    minutes: float,
    solo_windows_ms: list[tuple[float, float]] | None = None,
    price_in_per_m: float = 32.0,
    price_cache_per_m: float = 0.40,
    price_out_per_m: float = 64.0,
    *,
    pre_aec_echo: np.ndarray | None = None,
    grey_zone_out: Path | None = None,
    sources: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit single-clock stereo audio (Ch0=user, Ch1=agent), ERLE, grey-zone, and cache."""
    if wav.ndim != 2 or wav.shape[1] != 2 or not np.isfinite(wav).all():
        raise ValueError("Expected finite (samples, 2) audio")
    if sample_rate <= 0 or sample_rate % 50 != 0 or not np.isfinite(minutes) or minutes <= 0:
        raise ValueError("Need integral 20 ms frames and positive billing duration")

    hop_ms = 20.0
    hop_samples = int(sample_rate * 0.02)
    user_db = _frame_rms_db(wav[:, 0], hop_samples)
    agent_db = _frame_rms_db(wav[:, 1], hop_samples)
    user_active = user_db > -34.0
    agent_active = agent_db > -34.0
    user_segments = _active_segments(user_active, hop_ms)
    agent_segments = _active_segments(agent_active, hop_ms)

    user_ends: list[float] = []
    barge_in_stop_ms: list[float] = []
    backchannel_count = 0
    backchannel_false_stops = 0
    grey_zone_events: list[dict[str, Any]] = []

    for user_start_ms, user_end_ms in user_segments:
        utterance_ms = user_end_ms - user_start_ms
        overlapping_agent_ends = [
            agent_end_ms
            for agent_start_ms, agent_end_ms in agent_segments
            if agent_start_ms < user_start_ms < agent_end_ms
        ]

        is_backchannel = bool(overlapping_agent_ends) and (150.0 <= utterance_ms <= 300.0)
        is_grey_zone = bool(overlapping_agent_ends) and (300.0 < utterance_ms < 400.0)
        is_true_barge_in = bool(overlapping_agent_ends) and (utterance_ms >= 400.0)

        if is_backchannel:
            backchannel_count += 1
            remaining_agent_ms = overlapping_agent_ends[0] - user_start_ms
            if remaining_agent_ms < 400.0:
                backchannel_false_stops += 1
            continue

        if is_grey_zone:
            grey_zone_events.append(
                {
                    "user_start_ms": round(user_start_ms, 1),
                    "user_end_ms": round(user_end_ms, 1),
                    "duration_ms": round(utterance_ms, 1),
                    "overlapping_agent_end_ms": round(overlapping_agent_ends[0], 1),
                    "reason": "300_400ms_overlap_ambiguous_requires_human_or_semantic_review",
                }
            )
            user_ends.append(user_end_ms)
            continue

        if is_true_barge_in:
            stop_delay_ms = max(0.0, overlapping_agent_ends[0] - user_start_ms)
            barge_in_stop_ms.append(stop_delay_ms)

        user_ends.append(user_end_ms)

    grey_zone_artifact: str | None = None
    if grey_zone_out is not None and grey_zone_events:
        grey_zone_out.parent.mkdir(parents=True, exist_ok=True)
        grey_zone_out.write_text(
            json.dumps(
                {
                    "schema": "ws01_grey_zone_v1",
                    "count": len(grey_zone_events),
                    "events": grey_zone_events,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        grey_zone_artifact = str(grey_zone_out)

    handoff = handoff_gate(user_ends, [start for start, _ in agent_segments])

    solo = agent_active & _window_mask(len(agent_db), hop_ms, solo_windows_ms or [])
    erle_db: float | None = None
    playback_ratio_db: float | None = None
    if np.any(solo):
        samples = wav[: len(solo) * hop_samples].reshape(-1, hop_samples, 2)[solo]
        residual = float(np.mean(samples[..., 0] ** 2))
        playback = float(np.mean(samples[..., 1] ** 2))
        if residual > 0 and playback > 0:
            playback_ratio_db = float(10.0 * np.log10(playback / residual))
            if pre_aec_echo is not None:
                ref = np.asarray(pre_aec_echo, dtype=np.float64)
                if ref.shape != (len(wav),) or not np.isfinite(ref).all():
                    raise ValueError("Expected aligned pre-AEC microphone echo")
                before = ref[: len(solo) * hop_samples].reshape(-1, hop_samples)[solo]
                power = float(np.mean(before**2))
                if power > 0:
                    erle_db = float(10.0 * np.log10(power / residual))

    valid_usage = (
        isinstance(usage, list)
        and bool(usage)
        and all(
            isinstance(t, dict)
            and all(
                type(t.get(k)) is int and t[k] >= 0
                for k in ("prompt_tokens", "cached_tokens", "output_tokens")
            )
            and t["cached_tokens"] <= t["prompt_tokens"]
            for t in usage
        )
    )
    cache_hit_ratio: float | None = None
    cost_per_min_usd: float | None = None
    if valid_usage:
        prompt = sum(t["prompt_tokens"] for t in usage)
        cached = sum(t["cached_tokens"] for t in usage)
        output = sum(t["output_tokens"] for t in usage)
        if prompt > 0:
            cache_hit_ratio = cached / float(prompt)
            cost_per_min_usd = (
                (prompt - cached) * price_in_per_m
                + cached * price_cache_per_m
                + output * price_out_per_m
            ) / (1e6 * minutes)

    stop_p95 = (
        float(np.percentile(barge_in_stop_ms, 95, method="linear"))
        if barge_in_stop_ms
        else None
    )
    fir = backchannel_false_stops / float(backchannel_count) if backchannel_count else None
    gates = {
        "handoff": handoff["passed"],
        "barge": None if stop_p95 is None else stop_p95 <= 250.0,
        "backchannel": None if fir is None else fir < 0.05,
        "aec": None if erle_db is None else erle_db >= 20.0,
        "cache": None if cache_hit_ratio is None else cache_hit_ratio >= 0.80,
    }
    passed = all(v is True for v in gates.values())
    return {
        "sources": sources or {},
        "handoff": handoff,
        "v2v_ms": handoff["v2v_ms"],
        "gates": gates,
        "barge_count": len(barge_in_stop_ms),
        "backchannel_count": backchannel_count,
        "grey_zone_count": len(grey_zone_events),
        "grey_zone_events": grey_zone_events,
        "grey_zone_artifact": grey_zone_artifact,
        "barge_stop_p95_ms": None if stop_p95 is None else round(stop_p95, 1),
        "backchannel_fir": None if fir is None else round(fir, 4),
        "playback_residual_db": None if playback_ratio_db is None else round(playback_ratio_db, 2),
        "erle_db": None if erle_db is None else round(erle_db, 2),
        "cache_hit_ratio": None if cache_hit_ratio is None else round(cache_hit_ratio, 4),
        "cost_per_min_usd": None if cost_per_min_usd is None else round(cost_per_min_usd, 4),
        "passed": passed,
        "validation": {
            "simulation": {
                "passed": passed,
                "device": "CPU",
                "sample_rate": sample_rate,
                "clock": "single_16khz_wav_index",
                "faults": sum(v is False for v in gates.values()),
            },
            "hardware_playback": "unverified",
            "human_conversation": "unverified",
            "assistive_technology": "unverified",
        },
    }


def audit_stereo_call(
    wav_path: str | Path,
    usage: list[dict[str, int]],
    minutes: float,
    solo_windows_ms: list[tuple[float, float]] | None = None,
    *,
    pre_aec_echo: np.ndarray | None = None,
    grey_zone_out: Path | None = None,
) -> dict[str, Any]:
    wav, sr = read_wav_stereo(wav_path)
    return audit_samples(
        wav,
        sr,
        usage,
        minutes,
        solo_windows_ms=solo_windows_ms,
        pre_aec_echo=pre_aec_echo,
        grey_zone_out=grey_zone_out,
    )


def save_real_wav_stereo_call(wav_path: Path, **kwargs: Any) -> tuple[np.ndarray, list[tuple[float, float]], dict[str, str]]:
    stereo, sr, pre_aec, windows, sources = build_real_wav_stereo_call(**kwargs)
    write_wav_pcm16(wav_path, stereo, sr)
    return pre_aec, windows, sources


if __name__ == "__main__":
    usage = [
        {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
        {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
        {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
    ]
    stereo, sr, pre_aec, windows, sources = build_real_wav_stereo_call(include_grey_zone=True)
    ok_rep = audit_samples(stereo, sr, usage, 1.0, windows, pre_aec_echo=pre_aec, sources=sources)
    bad_stereo, sr, bad_pre, windows, sources = build_real_wav_stereo_call(echo_residual_gain=0.10)
    bad_rep = audit_samples(bad_stereo, sr, usage, 1.0, windows, pre_aec_echo=bad_pre, sources=sources)
    assert ok_rep["passed"] is True
    assert ok_rep["grey_zone_count"] == 1
    assert bad_rep["passed"] is False and bad_rep["gates"]["aec"] is False
    print(json.dumps({"passing_report": ok_rep, "erle_blocked_report": bad_rep}, indent=2, ensure_ascii=False))
