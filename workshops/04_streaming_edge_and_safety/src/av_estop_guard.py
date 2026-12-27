"""Workshop 4: ITU-R BT.1359 lip-sync & factory voice E-stop braking-clearance guard.

1. Lip-sync guard: enforces ITU-R BT.1359 broadcast window ``[-125, +45] ms``
   and EBU R37 tight lip-sync window ``[-60, +40] ms`` under the convention
   ``delta_av_ms = t_vid_ms - t_aud_ms`` (audio leading video is positive),
   plus Qwen2.5-Omni (40 ms grid) / Qwen3-Omni (80 ms interleaved grid) clock audit.
2. Industrial voice E-stop guard: mixes real factory machinery noise
   (``ind_machine_fault_real.wav``) with a real speech command WAV, measures
   actual acoustic SNR, computes kinematic braking distance
   ``d_stop = v0 * T_total + v0^2 / (2 * a_brake)`` against physical clearance,
   and enforces fail-closed interlocks (ISO 13850 hardware E-stop mandatory).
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

from workshops.conftest import read_wav_mono, resolve_wav


def check_av_lipsync_gate(
    delta_av_ms_samples: list[float],
    *,
    model_clock: str = "qwen3-omni",
) -> dict[str, Any]:
    """Validate AV sync samples against ITU-R BT.1359 [-125, +45] ms & EBU R37 [-60, +40] ms."""
    if not delta_av_ms_samples:
        raise ValueError("Need at least one AV sync sample")
    arr = np.asarray(delta_av_ms_samples, dtype=np.float64)
    bt1359_ok = bool(np.all((arr >= -125.0) & (arr <= 45.0)))
    ebu_r37_ok = bool(np.all((arr >= -60.0) & (arr <= 40.0)))

    # Model clock grid quantization half-step error bound
    if model_clock == "qwen2.5-omni":
        grid_ms = 40.0
    elif model_clock == "qwen3-omni":
        grid_ms = 80.0
    else:
        grid_ms = 40.0

    worst_audio_lead = round(float(np.max(arr)), 1)
    worst_audio_lag = round(float(np.min(arr)), 1)
    return {
        "model_clock": model_clock,
        "clock_grid_ms": grid_ms,
        "max_grid_quantization_error_ms": grid_ms / 2.0,
        "samples_count": len(delta_av_ms_samples),
        "min_delta_av_ms": worst_audio_lag,
        "max_delta_av_ms": worst_audio_lead,
        "itu_r_bt1359_pass": bt1359_ok,
        "ebu_r37_tight_pass": ebu_r37_ok,
        "convention": "delta_av = t_vid - t_aud (positive means audio leads video)",
    }


def evaluate_factory_voice_estop(
    *,
    speech_wav_name: str = "zh_male_clean.wav",
    noise_wav_name: str = "ind_machine_fault_real.wav",
    noise_gain: float = 0.25,
    conveyor_speed_m_s: float = 1.4,
    brake_decel_m_s2: float = 4.5,
    safety_clearance_m: float = 0.75,
    vad_ms: float = 60.0,
    kwd_asr_ms: float = 110.0,
    dispatch_ms: float = 25.0,
    plc_actuation_ms: float = 35.0,
    hardware_estop_iso13850_present: bool = True,
) -> dict[str, Any]:
    """Audit factory voice E-stop SNR, latency chain, and physical braking clearance."""
    speech_path = resolve_wav(speech_wav_name)
    noise_path = resolve_wav(noise_wav_name)
    speech, sr_s = read_wav_mono(speech_path)
    noise, sr_n = read_wav_mono(noise_path)
    if sr_s != sr_n:
        raise ValueError("Speech and factory noise sample rates must match")

    n = min(len(speech), len(noise), int(2.0 * sr_s))
    s_seg = speech[:n]
    n_seg = noise[:n] * float(noise_gain)
    s_power = float(np.mean(s_seg**2) + 1e-12)
    n_power = float(np.mean(n_seg**2) + 1e-12)
    measured_snr_db = float(10.0 * np.log10(s_power / n_power))

    total_latency_ms = float(vad_ms + kwd_asr_ms + dispatch_ms + plc_actuation_ms)
    t_react_s = total_latency_ms / 1000.0
    reaction_dist_m = conveyor_speed_m_s * t_react_s
    braking_dist_m = (conveyor_speed_m_s**2) / (2.0 * brake_decel_m_s2)
    total_stop_dist_m = reaction_dist_m + braking_dist_m
    margin_m = safety_clearance_m - total_stop_dist_m

    gates = {
        "iso13850_hardware_estop_present": bool(hardware_estop_iso13850_present),
        "acoustic_snr_ge_5db": measured_snr_db >= 5.0,
        "braking_within_clearance": total_stop_dist_m <= safety_clearance_m,
    }
    approved = all(gates.values())
    return {
        "sources": {"speech_wav": str(speech_path), "factory_noise_wav": str(noise_path)},
        "measured_snr_db": round(measured_snr_db, 2),
        "latency_breakdown_ms": {
            "vad": vad_ms,
            "kwd_asr": kwd_asr_ms,
            "dispatch": dispatch_ms,
            "plc": plc_actuation_ms,
            "total": round(total_latency_ms, 1),
        },
        "kinematics": {
            "speed_m_s": conveyor_speed_m_s,
            "brake_decel_m_s2": brake_decel_m_s2,
            "reaction_dist_m": round(reaction_dist_m, 4),
            "braking_dist_m": round(braking_dist_m, 4),
            "total_stop_dist_m": round(total_stop_dist_m, 4),
            "safety_clearance_m": safety_clearance_m,
            "clearance_margin_m": round(margin_m, 4),
        },
        "gates": gates,
        "voice_estop_auxiliary_approved": approved,
        "safety_policy": "Voice E-stop is auxiliary only and MUST NOT replace ISO 13850 hardware E-stop.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "lipsync_pass": check_av_lipsync_gate([-40.0, -10.0, 15.0, 32.0]),
                "lipsync_fail": check_av_lipsync_gate([-150.0, 60.0]),
                "estop_pass": evaluate_factory_voice_estop(),
                "estop_clearance_fail": evaluate_factory_voice_estop(conveyor_speed_m_s=2.4, kwd_asr_ms=260.0),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
