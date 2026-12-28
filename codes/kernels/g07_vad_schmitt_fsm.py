"""G07 (Ch03): Four-State Schmitt-Trigger Hysteresis VAD State Machine.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Explicit 4-state finite state machine: ``SILENCE``, ``MAYBE_SPEECH``,
   ``SPEECH``, and ``HANGOVER``.
2. Dual-threshold hysteresis (``theta_on > theta_off``) coupled with
   ``min_speech_frames``, ``min_silence_frames``, and symmetric ``pad_frames``
   guard bands with overlap merging.
3. Rejection of brief transient spikes, preservation of weak in-word syllables
   between ``theta_off`` and ``theta_on``, and bridging of brief intra-utterance
   pauses shorter than ``min_silence_frames``.
"""
from __future__ import annotations

import numpy as np

SILENCE = "SILENCE"
MAYBE_SPEECH = "MAYBE_SPEECH"
SPEECH = "SPEECH"
HANGOVER = "HANGOVER"


def schmitt_vad_fsm(
    probs: np.ndarray,
    *,
    theta_on: float = 0.50,
    theta_off: float = 0.35,
    min_speech_frames: int = 3,
    min_silence_frames: int = 5,
    pad_frames: int = 1,
) -> dict:
    """Run 4-state Schmitt-trigger hysteresis VAD over a 1D frame probability sequence.

    Parameters
    ----------
    probs : np.ndarray
        1D sequence of frame-level speech probabilities in ``[0, 1]``.
    theta_on : float
        Upper onset threshold to enter/continue ``MAYBE_SPEECH`` from ``SILENCE``.
    theta_off : float
        Lower release threshold (``<= theta_on``) keeping ``SPEECH`` active or
        recovering from ``HANGOVER``.
    min_speech_frames : int
        Minimum consecutive frames ``>= theta_on`` required to promote
        ``MAYBE_SPEECH`` into ``SPEECH``.
    min_silence_frames : int
        Minimum consecutive frames ``< theta_off`` required to terminate
        ``HANGOVER`` back to ``SILENCE``.
    pad_frames : int
        Number of guard frames prepended and appended to each confirmed segment
        (clamped to ``[0, len(probs)]`` and merged if overlapping).
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or not np.all(np.isfinite(p)):
        raise ValueError("probs must be a finite 1D array")
    if not (0.0 <= theta_off <= theta_on <= 1.0):
        raise ValueError("require 0.0 <= theta_off <= theta_on <= 1.0")
    if min_speech_frames < 1 or min_silence_frames < 1 or pad_frames < 0:
        raise ValueError("require min_speech_frames >= 1, min_silence_frames >= 1, pad_frames >= 0")

    n_frames = int(p.size)
    states: list[str] = []
    raw_segments: list[tuple[int, int]] = []

    state = SILENCE
    onset_start = -1
    speech_run = 0
    silence_run = 0
    last_active_frame = -1

    for idx in range(n_frames):
        val = float(p[idx])

        if state == SILENCE:
            if val >= theta_on:
                onset_start = idx
                speech_run = 1
                if speech_run >= min_speech_frames:
                    state = SPEECH
                    last_active_frame = idx
                else:
                    state = MAYBE_SPEECH

        elif state == MAYBE_SPEECH:
            if val >= theta_on:
                speech_run += 1
                if speech_run >= min_speech_frames:
                    state = SPEECH
                    last_active_frame = idx
            else:
                state = SILENCE
                onset_start = -1
                speech_run = 0

        elif state == SPEECH:
            if val >= theta_off:
                last_active_frame = idx
            else:
                silence_run = 1
                if silence_run >= min_silence_frames:
                    raw_segments.append((onset_start, last_active_frame + 1))
                    state = SILENCE
                    onset_start = -1
                    speech_run = 0
                    silence_run = 0
                    last_active_frame = -1
                else:
                    state = HANGOVER

        elif state == HANGOVER:
            if val >= theta_off:
                state = SPEECH
                silence_run = 0
                last_active_frame = idx
            else:
                silence_run += 1
                if silence_run >= min_silence_frames:
                    raw_segments.append((onset_start, last_active_frame + 1))
                    state = SILENCE
                    onset_start = -1
                    speech_run = 0
                    silence_run = 0
                    last_active_frame = -1

        states.append(state)

    # Flush an active utterance still open at end-of-stream.
    if state in (SPEECH, HANGOVER) and onset_start >= 0 and last_active_frame >= onset_start:
        raw_segments.append((onset_start, last_active_frame + 1))

    # Apply symmetric pad_frames and merge overlapping/adjacent intervals.
    padded: list[tuple[int, int]] = []
    for s, e in raw_segments:
        ps = max(0, s - pad_frames)
        pe = min(n_frames, e + pad_frames)
        if padded and ps <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], pe))
        else:
            padded.append((ps, pe))

    speech_mask = np.zeros(n_frames, dtype=bool)
    for s, e in padded:
        speech_mask[s:e] = True

    state_counts = {
        SILENCE: sum(1 for st in states if st == SILENCE),
        MAYBE_SPEECH: sum(1 for st in states if st == MAYBE_SPEECH),
        SPEECH: sum(1 for st in states if st == SPEECH),
        HANGOVER: sum(1 for st in states if st == HANGOVER),
    }

    return {
        "states": states,
        "raw_segments": [[int(s), int(e)] for s, e in raw_segments],
        "segments": [[int(s), int(e)] for s, e in padded],
        "speech_mask": speech_mask,
        "state_counts": state_counts,
    }


def run_demo() -> dict:
    """Run deterministic G07 4-state Schmitt VAD demo with spike, dip, and pause."""
    # Timeline (32 frames):
    # [0..2]: silence
    # [3..4]: 2-frame transient click (0.85, 0.80) -> enters MAYBE_SPEECH, rejected (< 3 frames)
    # [5..7]: silence
    # [8..12]: onset speech (>= 0.50 for 5 frames) -> MAYBE_SPEECH -> SPEECH
    # [13..14]: weak syllable (0.42, 0.40, between theta_off=0.35 and theta_on=0.50) -> stays SPEECH!
    # [15..17]: 3-frame intra-word pause (0.10) -> HANGOVER (< min_silence=5)
    # [18..21]: resumed speech (0.75) -> recovers to SPEECH without splitting
    # [22..26]: 5-frame trailing silence (0.05) -> 4 HANGOVER + 1 SILENCE closes utterance
    # [27..31]: trailing silence
    probs = np.array(
        [
            0.05, 0.08, 0.10,
            0.85, 0.80,
            0.05, 0.08, 0.10,
            0.65, 0.78, 0.82, 0.75, 0.70,
            0.42, 0.40,
            0.10, 0.12, 0.09,
            0.75, 0.82, 0.78, 0.68,
            0.05, 0.04, 0.06, 0.05, 0.03,
            0.04, 0.05, 0.04, 0.03, 0.02,
        ],
        dtype=np.float64,
    )
    res = schmitt_vad_fsm(
        probs,
        theta_on=0.50,
        theta_off=0.35,
        min_speech_frames=3,
        min_silence_frames=5,
        pad_frames=1,
    )

    return {
        "kernel_id": "G07",
        "num_frames": int(probs.size),
        "raw_segments": res["raw_segments"],
        "padded_segments": res["segments"],
        "state_counts": res["state_counts"],
        "spike_rejected": bool(not res["speech_mask"][3] and not res["speech_mask"][4]),
        "pause_bridged_single_segment": bool(len(res["raw_segments"]) == 1),
    }


__all__ = [
    "SILENCE",
    "MAYBE_SPEECH",
    "SPEECH",
    "HANGOVER",
    "schmitt_vad_fsm",
    "run_demo",
]
