"""G13: Whisper 30s Sliding Window, Seek State Machine & Three-Gate Temperature Fallback.

Pure-NumPy / stdlib zero-GPU teaching kernel modeling OpenAI Whisper's long-form decoding:
- 30s mel window (N_FRAMES = 3000 at 100 Hz; timestamp precision 0.02 s = 2 frames).
- Seek advancement state machine:
  1. Unclosed trailing sentence ending with single timestamp <|26.50|> on a 42s audio
     advances seek to 2650 frames so the next window re-decodes the truncated utterance.
  2. Window with zero closed segments or zero timestamp delta forces a full 3000-frame
     advance (delta_seek = 0 deadlock guard).
- Three-gate hallucination detector & temperature fallback schedule:
  - Gate 1: zlib compression ratio CR > 2.4 (e.g., 12x repetition loop).
  - Gate 2: average log-probability avg_lp < -1.0.
  - Gate 3: no_speech_prob > 0.6 (combined with avg_lp < -1.0 triggers silence skip).
  - When fallback raises temperature >= condition_temp_threshold (0.5) or CR > 2.4 triggers
    recovery, cuts off condition_on_previous_text to prevent hallucination poisoning.
"""

from __future__ import annotations

import json
import zlib
from typing import Callable, Mapping, Sequence

import numpy as np

FRAMES_PER_SECOND = 100
WINDOW_SECONDS = 30.0
WINDOW_FRAMES = 3000
TIMESTAMP_STEP_FRAMES = 2  # 0.02 s per Whisper timestamp token

DEFAULT_TEMPERATURES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def compute_compression_ratio(text: str) -> float:
    """Compute Whisper's zlib compression ratio: len(utf8_bytes) / len(zlib.compress(utf8_bytes))."""
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    compressed = zlib.compress(raw)
    return float(len(raw) / len(compressed))


def seconds_to_frames(seconds: float) -> int:
    """Convert timestamp seconds to 100 Hz mel frame index (rounded to 2-frame Whisper grid)."""
    raw_frames = int(round(float(seconds) * FRAMES_PER_SECOND))
    return int(round(raw_frames / TIMESTAMP_STEP_FRAMES) * TIMESTAMP_STEP_FRAMES)


def evaluate_three_gates(
    text: str,
    avg_logprob: float,
    no_speech_prob: float,
    compression_ratio_threshold: float = 2.4,
    logprob_threshold: float = -1.0,
    no_speech_threshold: float = 0.6,
) -> dict[str, object]:
    """Evaluate Whisper's three anti-hallucination quality gates.

    Returns:
        Dictionary with individual gate flags, exact metrics, and action:
        - "skip_silence": no_speech_prob > 0.6 and avg_logprob < -1.0
        - "fallback_temp": CR > 2.4 or avg_logprob < -1.0 (or no_speech_prob > 0.6 with high CR)
        - "accept": all quality gates passed
    """
    cr = compute_compression_ratio(text)
    cr_failed = bool(cr > compression_ratio_threshold)
    avg_lp_failed = bool(avg_logprob < logprob_threshold)
    no_speech_high = bool(no_speech_prob > no_speech_threshold)

    if no_speech_high and avg_lp_failed:
        action = "skip_silence"
        needs_fallback = False
    elif cr_failed or avg_lp_failed:
        action = "fallback_temp"
        needs_fallback = True
    else:
        action = "accept"
        needs_fallback = False

    return {
        "compression_ratio": cr,
        "avg_logprob": float(avg_logprob),
        "no_speech_prob": float(no_speech_prob),
        "cr_failed": cr_failed,
        "avg_lp_failed": avg_lp_failed,
        "no_speech_high": no_speech_high,
        "needs_fallback": needs_fallback,
        "action": action,
    }


def decode_window_with_fallback(
    window_decoder: Callable[[float, bool], Mapping[str, object]],
    condition_on_previous_text: bool = True,
    temperatures: Sequence[float] = DEFAULT_TEMPERATURES,
    compression_ratio_threshold: float = 2.4,
    logprob_threshold: float = -1.0,
    no_speech_threshold: float = 0.6,
    reset_condition_temp: float = 0.5,
) -> dict[str, object]:
    """Decode one 30s window with temperature fallback and context-poisoning cutoff.

    Args:
        window_decoder: Callable(temperature, use_prev_context) returning dict with:
            text, avg_logprob, no_speech_prob, closed_segments, trailing_open_timestamp.
        condition_on_previous_text: Whether prior window text may be fed as prompt.
        temperatures: Ascending temperature schedule.
        reset_condition_temp: Temperature at or above which next-window conditioning is cut off.

    Returns:
        Selected decode result, temperature trace, and next_condition_on_previous_text flag.
    """
    if not temperatures:
        raise ValueError("temperatures must be non-empty")

    attempts: list[dict[str, object]] = []
    chosen: Mapping[str, object] | None = None
    chosen_gates: dict[str, object] | None = None
    chosen_temp = float(temperatures[-1])
    cr_triggered_any = False

    for temp in temperatures:
        t_val = float(temp)
        out = window_decoder(t_val, condition_on_previous_text)
        gates = evaluate_three_gates(
            text=str(out["text"]),
            avg_logprob=float(out["avg_logprob"]),
            no_speech_prob=float(out["no_speech_prob"]),
            compression_ratio_threshold=compression_ratio_threshold,
            logprob_threshold=logprob_threshold,
            no_speech_threshold=no_speech_threshold,
        )
        if gates["cr_failed"]:
            cr_triggered_any = True
        attempts.append(
            {
                "temperature": t_val,
                "compression_ratio": gates["compression_ratio"],
                "avg_logprob": gates["avg_logprob"],
                "no_speech_prob": gates["no_speech_prob"],
                "action": gates["action"],
            }
        )
        chosen = out
        chosen_gates = gates
        chosen_temp = t_val
        if not gates["needs_fallback"]:
            break

    assert chosen is not None and chosen_gates is not None
    # Cut off previous-text conditioning if temperature escalated >= reset_condition_temp
    # or if CR hallucination fallback was triggered.
    cut_condition = bool(chosen_temp >= reset_condition_temp or cr_triggered_any)
    next_condition = False if cut_condition else condition_on_previous_text

    return {
        "selected_temperature": chosen_temp,
        "used_condition_on_previous_text": condition_on_previous_text,
        "next_condition_on_previous_text": next_condition,
        "condition_cutoff_triggered": cut_condition,
        "text": str(chosen["text"]),
        "closed_segments": list(chosen.get("closed_segments", [])),
        "trailing_open_timestamp": chosen.get("trailing_open_timestamp", None),
        "gates": chosen_gates,
        "attempts": attempts,
    }


def advance_seek(
    seek: int,
    total_frames: int,
    closed_segments: Sequence[tuple[float, float]],
    trailing_open_timestamp: float | None = None,
    window_frames: int = WINDOW_FRAMES,
) -> dict[str, object]:
    """Advance the Whisper seek frame pointer with anti-deadlock (delta_seek == 0) protection.

    Rules:
    - If there is an unclosed trailing utterance starting at `trailing_open_timestamp > 0`,
      advance by `seconds_to_frames(trailing_open_timestamp)` so the next window begins
      cleanly at the cut sentence boundary (e.g. <|26.50|> -> delta=2650).
    - Else if there are closed segments ending at `last_end > 0` strictly inside the window
      and remaining audio exceeds the window, advance by `window_frames` (or `last_end` if
      explicitly truncated). When no unclosed sentence exists, full window advance is standard.
    - If computed `delta_seek <= 0` (e.g., no closed segments and trailing timestamp is None or 0),
      force advance by `min(window_frames, total_frames - seek)` to prevent infinite delta_seek=0 loop.
    """
    if seek < 0 or seek >= total_frames:
        raise ValueError(f"seek={seek} out of valid range [0, {total_frames - 1}]")

    remaining = total_frames - seek
    current_span = min(window_frames, remaining)
    forced_advance = False
    reason = ""

    if trailing_open_timestamp is not None:
        ts_frames = seconds_to_frames(trailing_open_timestamp)
        if 0 < ts_frames < current_span:
            delta_seek = ts_frames
            reason = "realign_to_trailing_open_timestamp"
        elif ts_frames <= 0:
            # Deadlock guard: trailing timestamp at 0.00 would yield delta_seek=0.
            delta_seek = current_span
            forced_advance = True
            reason = "forced_full_window_prevent_zero_delta"
        else:
            delta_seek = current_span
            reason = "full_window_advance"
    elif closed_segments:
        last_end_frames = seconds_to_frames(max(end for _, end in closed_segments))
        if last_end_frames <= 0:
            delta_seek = current_span
            forced_advance = True
            reason = "forced_full_window_prevent_zero_delta"
        else:
            delta_seek = current_span
            reason = "all_segments_closed_advance_window"
    else:
        # No closed segments and no valid trailing timestamp: force full window push.
        delta_seek = current_span
        forced_advance = True
        reason = "no_closed_segments_forced_advance"

    next_seek = min(seek + delta_seek, total_frames)
    actual_delta = next_seek - seek
    assert actual_delta > 0, "Seek state machine must strictly advance (delta_seek > 0)"

    return {
        "prev_seek": int(seek),
        "next_seek": int(next_seek),
        "delta_seek": int(actual_delta),
        "forced_advance": forced_advance,
        "reason": reason,
    }


def run_longform_seek_simulation(
    total_seconds: float,
    window_provider: Callable[[int, float, bool], Mapping[str, object]],
    window_frames: int = WINDOW_FRAMES,
) -> dict[str, object]:
    """Run the complete multi-window Whisper seek + fallback state machine until EOF."""
    total_frames = seconds_to_frames(total_seconds)
    seek = 0
    condition_prev = True
    windows_log: list[dict[str, object]] = []
    all_segments: list[dict[str, object]] = []
    max_iters = int(np.ceil(total_frames / max(1, TIMESTAMP_STEP_FRAMES))) + 5

    iters = 0
    while seek < total_frames:
        iters += 1
        if iters > max_iters:
            raise RuntimeError("Seek loop exceeded safety bound")

        cur_seek = seek
        dec = decode_window_with_fallback(
            window_decoder=lambda temp, cond, s=cur_seek: window_provider(s, temp, cond),
            condition_on_previous_text=condition_prev,
        )

        # Record accepted closed segments mapped to global timeline.
        if dec["gates"]["action"] != "skip_silence":  # type: ignore[index]
            offset_sec = cur_seek / FRAMES_PER_SECOND
            for seg_start, seg_end in dec["closed_segments"]:  # type: ignore[union-attr]
                all_segments.append(
                    {
                        "start": round(offset_sec + float(seg_start), 2),
                        "end": round(offset_sec + float(seg_end), 2),
                        "text": dec["text"],
                    }
                )

        adv = advance_seek(
            seek=cur_seek,
            total_frames=total_frames,
            closed_segments=dec["closed_segments"],  # type: ignore[arg-type]
            trailing_open_timestamp=dec["trailing_open_timestamp"],  # type: ignore[arg-type]
            window_frames=window_frames,
        )
        windows_log.append(
            {
                "seek_before": cur_seek,
                "seek_after": adv["next_seek"],
                "delta_seek": adv["delta_seek"],
                "forced_advance": adv["forced_advance"],
                "advance_reason": adv["reason"],
                "selected_temperature": dec["selected_temperature"],
                "condition_before": dec["used_condition_on_previous_text"],
                "condition_after": dec["next_condition_on_previous_text"],
                "action": dec["gates"]["action"],  # type: ignore[index]
                "compression_ratio": dec["gates"]["compression_ratio"],  # type: ignore[index]
            }
        )
        seek = int(adv["next_seek"])
        condition_prev = bool(dec["next_condition_on_previous_text"])

    return {
        "total_frames": total_frames,
        "num_windows": len(windows_log),
        "final_seek": seek,
        "windows": windows_log,
        "segments": all_segments,
    }


def run_demo() -> dict:
    """Demonstrate 42s <|26.50|> seek=2650, 12x repetition CR>2.4 fallback, and delta=0 guard."""
    # Scenario 1: 42s audio with truncated sentence starting at <|26.50|> in window 1.
    def provider_42s(seek: int, temp: float, cond: bool) -> Mapping[str, object]:
        if seek == 0:
            return {
                "text": "Good morning everyone, welcome to the speech architecture lecture.",
                "avg_logprob": -0.25,
                "no_speech_prob": 0.05,
                "closed_segments": [(0.0, 26.50)],
                "trailing_open_timestamp": 26.50,
            }
        # Window 2 starts at seek=2650 (26.50s) and finishes the remaining 15.50s cleanly.
        return {
            "text": "In the second half we derive CTC forward-backward and TDT skipping.",
            "avg_logprob": -0.22,
            "no_speech_prob": 0.04,
            "closed_segments": [(0.0, 15.50)],
            "trailing_open_timestamp": None,
        }

    sim_42s = run_longform_seek_simulation(42.0, provider_42s)

    # Scenario 2: 12x repetition loop triggering CR > 2.4 -> temperature fallback + cutoff.
    repeated_12x = "Thank you for watching. " * 12

    def provider_repeat(temp: float, cond: bool) -> Mapping[str, object]:
        if temp < 0.6:
            return {
                "text": repeated_12x,
                "avg_logprob": -0.45,
                "no_speech_prob": 0.12,
                "closed_segments": [(0.0, 29.0)],
                "trailing_open_timestamp": None,
            }
        return {
            "text": "Thank you for joining today's acoustic modeling seminar.",
            "avg_logprob": -0.38,
            "no_speech_prob": 0.08,
            "closed_segments": [(0.0, 12.4)],
            "trailing_open_timestamp": None,
        }

    repeat_res = decode_window_with_fallback(provider_repeat, condition_on_previous_text=True)

    # Scenario 3: No closed segments / zero timestamp -> forced full-window push (no delta=0 loop).
    deadlock_guard = advance_seek(
        seek=0,
        total_frames=4500,
        closed_segments=[],
        trailing_open_timestamp=0.0,
    )

    return {
        "kernel_id": "G13",
        "title": "Whisper 30s Seek State Machine & Three-Gate Hallucination Fallback",
        "scenario_42s_truncated": {
            "total_frames": sim_42s["total_frames"],
            "window1_next_seek": sim_42s["windows"][0]["seek_after"],  # type: ignore[index]
            "expected_seek": 2650,
            "num_windows": sim_42s["num_windows"],
            "final_seek": sim_42s["final_seek"],
        },
        "scenario_12x_repetition_fallback": {
            "repeat_count": 12,
            "initial_compression_ratio": repeat_res["attempts"][0]["compression_ratio"],  # type: ignore[index]
            "selected_temperature": repeat_res["selected_temperature"],
            "next_condition_on_previous_text": repeat_res["next_condition_on_previous_text"],
            "condition_cutoff_triggered": repeat_res["condition_cutoff_triggered"],
            "num_attempts": len(repeat_res["attempts"]),  # type: ignore[arg-type]
        },
        "scenario_zero_delta_guard": deadlock_guard,
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
