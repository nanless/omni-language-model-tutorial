"""G03 (Ch02): Dual-Crystal Sampling Rate Offset (SRO) Drift & Linear ASRC Compensation.

Pure-NumPy, offline, deterministic teaching kernel demonstrating:
1. Exact clock-drift accounting between two unsynchronized crystal oscillators:
   ``48000 Hz vs 48003 Hz`` (``62.5 ppm``) over ``3 min (180 s)`` drifts by
   ``540`` samples (``11.25 ms``), equivalent to ``180`` filter taps at ``16 kHz``.
2. Time-domain SRO simulation on a multi-tone reference signal and piecewise-linear
   asynchronous sample-rate conversion (ASRC) compensation restoring phase alignment.
"""
from __future__ import annotations

import math
import numpy as np


def simulate_sro_drift(
    fs_nominal: float = 48000.0,
    fs_actual: float = 48003.0,
    duration_s: float = 180.0,
    target_aec_fs: float = 16000.0,
    *,
    probe_samples: int = 2048,
    probe_start_sample: int = 0,
    probe_freqs_hz: tuple[float, ...] = (440.0, 1100.0, 2350.0),
) -> dict:
    """Compute exact SRO clock-drift quantities and synthesize a short drifted probe signal.

    Parameters
    ----------
    fs_nominal : float
        Nominal playback/reference sampling rate in Hz (e.g. ``48000.0``).
    fs_actual : float
        Actual capture crystal sampling rate in Hz (e.g. ``48003.0``).
    duration_s : float
        Elapsed session duration in seconds for cumulative drift accounting (e.g. ``180.0``).
    target_aec_fs : float
        Downstream AEC operating sample rate in Hz (e.g. ``16000.0``).
    probe_samples : int
        Number of samples for the short waveform probe used to verify ASRC compensation.
    probe_start_sample : int
        Global sample index ``n0 >= 0`` at which the probe window begins (models
        accumulated drift ``rel_drift * n0`` mid-session without allocating minutes of PCM).
    probe_freqs_hz : tuple[float, ...]
        Multi-tone frequencies (Hz) for the continuous-time reference signal.
    """
    if fs_nominal <= 0.0 or fs_actual <= 0.0 or duration_s < 0.0 or target_aec_fs <= 0.0:
        raise ValueError("sample rates must be > 0 and duration_s >= 0")
    if probe_samples < 16 or probe_start_sample < 0:
        raise ValueError("probe_samples must be >= 16 and probe_start_sample >= 0")

    rel_drift = (fs_actual - fs_nominal) / fs_nominal
    sro_ppm = rel_drift * 1e6
    drift_samples_nominal = (fs_actual - fs_nominal) * duration_s
    drift_seconds = drift_samples_nominal / fs_nominal
    drift_ms = drift_seconds * 1000.0
    drift_taps_target_fs = drift_seconds * target_aec_fs

    # Synthesize extra tail samples on the drifted stream so linear ASRC stays
    # strictly inside bounds for all nominal indices probe_start_sample + 0..probe_samples-1.
    initial_offset = rel_drift * probe_start_sample
    extra = max(16, int(math.ceil(abs(initial_offset) + abs(rel_drift) * probe_samples)) + 4)
    n_nom = probe_start_sample + np.arange(probe_samples, dtype=np.float64)
    n_act = probe_start_sample + np.arange(probe_samples + extra, dtype=np.float64)
    t_nom = n_nom / fs_nominal
    t_act = n_act / fs_actual

    amps = np.linspace(0.5, 0.25, len(probe_freqs_hz), dtype=np.float64)
    ref = np.zeros_like(t_nom)
    drifted = np.zeros_like(t_act)
    for amp, freq in zip(amps, probe_freqs_hz):
        ref += amp * np.sin(2.0 * np.pi * freq * t_nom)
        drifted += amp * np.sin(2.0 * np.pi * freq * t_act)

    return {
        "fs_nominal": float(fs_nominal),
        "fs_actual": float(fs_actual),
        "duration_s": float(duration_s),
        "target_aec_fs": float(target_aec_fs),
        "sro_ppm": float(sro_ppm),
        "drift_samples_nominal": float(drift_samples_nominal),
        "drift_ms": float(drift_ms),
        "drift_taps_target_fs": float(drift_taps_target_fs),
        "initial_offset_samples": float(initial_offset),
        "reference_signal": ref,
        "drifted_signal": drifted,
    }


def linear_asrc_compensate(
    drifted_signal: np.ndarray,
    sro_ppm: float,
    *,
    output_length: int | None = None,
    initial_offset_samples: float = 0.0,
) -> np.ndarray:
    """Compensate SRO clock drift via piecewise-linear asynchronous resampling (ASRC).

    A signal sampled at ``fs_actual = fs_nominal * (1 + sro_ppm * 1e-6)`` is evaluated at
    nominal sample times ``t_n = n / fs_nominal`` via fractional indices
    ``u_n = (1 + sro_ppm * 1e-6) * n + initial_offset_samples``.
    """
    x = np.asarray(drifted_signal, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("drifted_signal must be a finite 1D array of length >= 2")
    if not math.isfinite(sro_ppm) or not math.isfinite(initial_offset_samples):
        raise ValueError("sro_ppm and initial_offset_samples must be finite")

    step = 1.0 + sro_ppm * 1e-6
    if step <= 0.0:
        raise ValueError("invalid sro_ppm yielding non-positive resampling ratio")

    n_out = x.size if output_length is None else int(output_length)
    if n_out < 1:
        raise ValueError("output_length must be >= 1")

    u = step * np.arange(n_out, dtype=np.float64) + initial_offset_samples
    # Clamp fractional indices to valid [0, len(x) - 1] interval so boundary never produces NaN.
    u_clamped = np.clip(u, 0.0, float(x.size - 1))
    k0 = np.floor(u_clamped).astype(np.intp)
    k0 = np.minimum(k0, x.size - 2)
    alpha = u_clamped - k0
    return (1.0 - alpha) * x[k0] + alpha * x[k0 + 1]


def run_demo() -> dict:
    """Run deterministic G03 48000 vs 48003 Hz (62.5 ppm) SRO drift & ASRC demo."""
    # Evaluate a 2048-sample probe window taken at t = 10 s (480,000 samples elapsed -> 30 samples drift).
    sim = simulate_sro_drift(
        fs_nominal=48000.0,
        fs_actual=48003.0,
        duration_s=180.0,
        target_aec_fs=16000.0,
        probe_samples=2048,
        probe_start_sample=480000,
    )
    ref = sim["reference_signal"]
    drifted = sim["drifted_signal"]
    comp = linear_asrc_compensate(
        drifted,
        sro_ppm=sim["sro_ppm"],
        output_length=ref.size,
        initial_offset_samples=sim["initial_offset_samples"],
    )

    sig_pow = float(np.mean(ref ** 2))
    err_uncomp = float(np.mean((ref - drifted[: ref.size]) ** 2))
    err_comp = float(np.mean((ref - comp) ** 2))

    erle_uncomp_db = 10.0 * math.log10(sig_pow / max(err_uncomp, 1e-18))
    erle_comp_db = 10.0 * math.log10(sig_pow / max(err_comp, 1e-18))

    return {
        "kernel_id": "G03",
        "sro_ppm": round(sim["sro_ppm"], 6),
        "drift_samples_3min_48k": round(sim["drift_samples_nominal"], 6),
        "drift_ms_3min": round(sim["drift_ms"], 6),
        "drift_taps_3min_16k": round(sim["drift_taps_target_fs"], 6),
        "erle_uncompensated_db": round(erle_uncomp_db, 4),
        "erle_asrc_compensated_db": round(erle_comp_db, 4),
        "erle_gain_db": round(erle_comp_db - erle_uncomp_db, 4),
    }


__all__ = ["simulate_sro_drift", "linear_asrc_compensate", "run_demo"]
