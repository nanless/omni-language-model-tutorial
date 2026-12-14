"""Chapter 15 SING monaural microstructure, open-fit hearing-aid comb wall, Semantic Hearing & stack selector.

Textbook anchors:
    - Chapter 15 §15.3.3: SING single-microphone physical microstructure DOA — Eq. (15-19)
    - Chapter 15 §15.4.2: Open-fit hearing-aid <5 ms comb-filtering wall — Eq. (15-25)–(15-27)
    - Chapter 15 §15.4.3: Semantic Hearing shared real binaural mask preserving ITF/ILD — Eq. (15-28)–(15-29)
    - Chapter 15 §15.5.1: Hard-constraint front-end x Omni LM architecture selector

Epistemic classification:
    - [Exact Algorithm] `comb_filter_response`, `comb_filter_metrics`, `select_frontend_omni_stack`
    - [Mechanistic Toy] `sing_microstructure_magnitude`, `evaluate_sing_monaural_microstructure`,
      `evaluate_semantic_hearing_binaural_cues`
"""
from __future__ import annotations

import math

import numpy as np

from .foa_ambix_so3 import _stft_multichannel, decode_foa_to_binaural, encode_foa_ambix

__all__ = [
    "comb_filter_metrics",
    "comb_filter_response",
    "evaluate_semantic_hearing_binaural_cues",
    "evaluate_sing_monaural_microstructure",
    "select_frontend_omni_stack",
    "sing_microstructure_magnitude",
]


# ---------------------------------------------------------------------------
# 1. SING (arXiv:2504.08907) Single-Microphone Physical Microstructure (§15.3.3)
# ---------------------------------------------------------------------------


def sing_microstructure_magnitude(
    freqs_hz: np.ndarray,
    azimuth_deg: float,
) -> np.ndarray:
    """[Mechanistic Toy] Angle-dependent spectral-notch |H_SING(f, phi)| (F,) (§15.3.3, Eq. 15-19).

    Three asymmetric cavity resonances sweep uniquely across [0, 360) deg, breaking both
    left-right and front-back ambiguity with a single monaural microphone.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)  # (F,)
    phi = math.radians(azimuth_deg)
    f1 = 2750.0 + 700.0 * math.cos(phi) + 280.0 * math.sin(2.0 * phi)
    f2 = 4450.0 + 820.0 * math.sin(phi) - 260.0 * math.cos(2.0 * phi)
    f3 = 6150.0 - 650.0 * math.cos(phi - 0.75)

    notches = (
        (f1, 240.0, 0.72),
        (f2, 280.0, 0.68),
        (f3, 320.0, 0.64),
    )
    mag = np.ones_like(f, dtype=np.float64)  # (F,)
    for fc, bw, depth in notches:
        mag *= 1.0 - depth * np.exp(-0.5 * ((f - fc) / bw) ** 2)
    return np.clip(mag, 0.05, 1.0)


def evaluate_sing_monaural_microstructure(
    n_sectors: int = 8,
    n_trials_per_sector: int = 25,
    snr_db: float = 15.0,
    seed: int = 1410,
) -> dict:
    """[Mechanistic Toy] Single-mic microstructure DOA on broadband vs. 8 kHz phone & 1 kHz tone (§15.3.3)."""
    rng = np.random.default_rng(seed)
    freqs = np.linspace(100.0, 7800.0, 193, dtype=np.float64)     # (F=193,)
    sectors_deg = np.linspace(0.0, 360.0, n_sectors, endpoint=False)  # (S,)

    # Precompute zero-mean unit-norm log-spectral microstructure templates: (S, F)
    templates = np.stack([np.log(sing_microstructure_magnitude(freqs, az)) for az in sectors_deg], axis=0)
    templates_zm = templates - templates.mean(axis=1, keepdims=True)
    templates_unit = templates_zm / (np.linalg.norm(templates_zm, axis=1, keepdims=True) + 1e-12)  # (S, F)

    noise_std = 10.0 ** (-snr_db / 20.0)

    def _run_mode(mode: str) -> dict[str, float]:
        correct = 0
        errs = []
        total = n_sectors * n_trials_per_sector
        for idx, az in enumerate(sectors_deg):
            h_true = sing_microstructure_magnitude(freqs, float(az))  # (F,)
            for _ in range(n_trials_per_sector):
                if mode == "broadband_16khz":
                    src_mag = np.exp(-0.18 * (freqs / 4000.0)) * (1.0 + 0.12 * rng.standard_normal(freqs.size))
                    src_mag = np.clip(src_mag, 0.2, 3.0)
                    obs = np.clip(h_true * src_mag + noise_std * rng.standard_normal(freqs.size), 1e-4, None)
                    # Why: subtracting the smooth moving-average vocal-tract envelope isolates sharp cavity notches.
                    log_obs = np.log(obs)
                    kernel = np.ones(25, dtype=np.float64) / 25.0
                    env = np.convolve(log_obs, kernel, mode="same")
                    feat = log_obs - env
                elif mode == "narrowband_1khz_tone":
                    # Narrowband tone at 1 kHz carries zero excitation across 2-7 kHz microstructure notches
                    src_mag = np.exp(-0.5 * ((freqs - 1000.0) / 80.0) ** 2)
                    obs = np.clip(h_true * src_mag + 0.08 * np.abs(rng.standard_normal(freqs.size)), 1e-4, None)
                    feat = np.log(obs)
                    feat -= feat.mean()
                elif mode == "phone_8khz_cutoff":
                    # 3.4 kHz PSTN/HFP bandlimit erases 2 of the 3 cavity resonances
                    src_mag = np.where(freqs <= 3400.0, np.exp(-0.18 * (freqs / 4000.0)), 0.02)
                    obs = np.clip(h_true * src_mag + 0.18 * np.abs(rng.standard_normal(freqs.size)), 1e-4, None)
                    log_obs = np.log(obs)
                    kernel = np.ones(25, dtype=np.float64) / 25.0
                    feat = log_obs - np.convolve(log_obs, kernel, mode="same")
                else:
                    raise ValueError(f"unknown mode: {mode}")

                feat_norm = feat / (np.linalg.norm(feat) + 1e-12)  # (F,)
                scores = templates_unit @ feat_norm                 # (S,)
                pred = int(np.argmax(scores))
                if pred == idx:
                    correct += 1
                diff = abs(float(sectors_deg[pred]) - float(az))
                diff = min(diff, 360.0 - diff)
                errs.append(diff)
        return {
            "correct": correct,
            "total": total,
            "accuracy_pct": round(100.0 * correct / total, 2),
            "mean_abs_err_deg": round(float(np.mean(errs)), 2),
        }

    return {
        "n_microphones": 1,
        "n_sectors": n_sectors,
        "broadband_16khz": _run_mode("broadband_16khz"),
        "phone_8khz_cutoff": _run_mode("phone_8khz_cutoff"),
        "narrowband_1khz_tone": _run_mode("narrowband_1khz_tone"),
    }


# ---------------------------------------------------------------------------
# 2. Open-Fit Hearing-Aid <5 ms Comb-Filtering Wall & Semantic Hearing (§15.4.2–§15.4.3)
# ---------------------------------------------------------------------------


def comb_filter_response(
    freqs_hz: np.ndarray,
    delay_ms: float,
    direct_gain: float = 1.0,
    processed_gain: float = 0.85,
) -> dict[str, np.ndarray]:
    """[Exact Algorithm] Open-fit superposition H_comb(f) = g_d + g_p * exp(-j 2 pi f tau_p) (Eq. 15-25–26)."""
    if delay_ms <= 0.0:
        raise ValueError("delay_ms must be strictly positive")
    f = np.asarray(freqs_hz, dtype=np.float64)  # (F,)
    tau_s = delay_ms * 1e-3
    h_complex = direct_gain + processed_gain * np.exp(-1j * 2.0 * np.pi * f * tau_s)  # (F,) complex
    mag = np.abs(h_complex)                     # (F,)
    mag_db = 20.0 * np.log10(mag + 1e-12)       # (F,)
    return {"freqs_hz": f, "h_complex": h_complex, "mag": mag, "mag_db": mag_db}


def comb_filter_metrics(
    delay_ms: float,
    direct_gain: float = 1.0,
    processed_gain: float = 0.85,
    band_hz: tuple[float, float] = (300.0, 4000.0),
) -> dict:
    """[Exact Algorithm] Analytical notch geometry & coloration metrics for open-fit delay (Eq. 15-27)."""
    if delay_ms <= 0.0:
        raise ValueError("delay_ms must be positive")
    tau_s = delay_ms * 1e-3
    first_notch_hz = 1.0 / (2.0 * tau_s)
    notch_spacing_hz = 1.0 / tau_s

    # Exact integer count of destructive odd half-cycle notches (2m+1)/(2*tau_s) inside [f_lo, f_hi]
    f_lo, f_hi = band_hz
    m_min = math.ceil(f_lo * tau_s - 0.5)
    m_max = math.floor(f_hi * tau_s - 0.5)
    n_notches = max(0, m_max - max(0, m_min) + 1)

    peak_mag = direct_gain + processed_gain
    trough_mag = abs(direct_gain - processed_gain)
    peak_to_notch_db = 20.0 * math.log10((peak_mag + 1e-12) / (trough_mag + 1e-12))

    f_grid = np.linspace(f_lo, f_hi, 3701, dtype=np.float64)  # (3701,)
    resp = comb_filter_response(f_grid, delay_ms, direct_gain=direct_gain, processed_gain=processed_gain)
    ripple_std_db = float(np.std(resp["mag_db"]))

    return {
        "delay_ms": float(delay_ms),
        "first_notch_hz": round(first_notch_hz, 2),
        "notch_spacing_hz": round(notch_spacing_hz, 2),
        "speech_band_notches": int(n_notches),
        "peak_to_notch_db": round(peak_to_notch_db, 2),
        "ripple_std_db": round(ripple_std_db, 3),
        "within_5ms_wall": bool(delay_ms <= 5.0),
        "exceeds_haas_echo_20ms": bool(delay_ms >= 20.0),
    }


def evaluate_semantic_hearing_binaural_cues(
    target_az_deg: float = 45.0,
    interf_az_deg: float = -40.0,
    sample_rate: int = 16000,
    duration_s: float = 0.40,
    seed: int = 1413,
) -> dict:
    """[Mechanistic Toy] Semantic Hearing shared real mask vs. independent per-ear Wiener masks.

    Anchors: Chapter 15 §15.4.3, Eq. (15-28)–(15-29).
    Proves that applying a shared real mask M_shared[k, l] preserves exact target ITF = S_L / S_R
    (0.0 dB TF-bin ILD error), whereas independent per-ear masks warp interaural level cues.
    """
    rng = np.random.default_rng(seed)
    n_sig = int(round(sample_rate * duration_s))
    t = np.arange(n_sig, dtype=np.float64) / sample_rate  # (N,)

    # Target: harmonic speech-like tone complex; Interferer: cocktail-party masker (~0 dB SINR)
    s_tgt = (
        0.55 * np.sin(2.0 * np.pi * 520.0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 1560.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 2600.0 * t)
    )
    s_int = (
        0.65 * np.sin(2.0 * np.pi * 560.0 * t + 0.5)
        + 0.55 * np.sin(2.0 * np.pi * 1580.0 * t + 1.1)
        + 0.45 * np.sin(2.0 * np.pi * 2620.0 * t + 2.0)
        + 0.55 * rng.standard_normal(n_sig)
    )

    foa_tgt = encode_foa_ambix(s_tgt, target_az_deg, 0.0)   # (4, N)
    foa_int = encode_foa_ambix(s_int, interf_az_deg, 0.0)   # (4, N)
    tgt_l, tgt_r = decode_foa_to_binaural(foa_tgt, sample_rate=sample_rate)
    int_l, int_r = decode_foa_to_binaural(foa_int, sample_rate=sample_rate)

    mix_l = tgt_l + int_l
    mix_r = tgt_r + int_r

    stft_tgt = _stft_multichannel(np.stack([tgt_l, tgt_r], axis=0))  # (2, F, L)
    stft_int = _stft_multichannel(np.stack([int_l, int_r], axis=0))  # (2, F, L)
    stft_mix = _stft_multichannel(np.stack([mix_l, mix_r], axis=0))  # (2, F, L)

    p_tgt_l = np.abs(stft_tgt[0]) ** 2  # (F, L)
    p_tgt_r = np.abs(stft_tgt[1]) ** 2  # (F, L)
    p_int_l = np.abs(stft_int[0]) ** 2  # (F, L)
    p_int_r = np.abs(stft_int[1]) ** 2  # (F, L)

    # 1. Shared real binaural mask cancels identically in (M*S_L)/(M*S_R) == S_L/S_R (Eq. 15-29)
    m_shared = (p_tgt_l + p_tgt_r) / (p_tgt_l + p_tgt_r + p_int_l + p_int_r + 1e-12)  # (F, L)
    # 2. Independent per-ear Wiener masks maximize local ear SNR at the cost of warping ILD
    m_ind_l = p_tgt_l / (p_tgt_l + p_int_l + 1e-12)  # (F, L)
    m_ind_r = p_tgt_r / (p_tgt_r + p_int_r + 1e-12)  # (F, L)

    eps = 1e-18
    ref_ild_db = 10.0 * math.log10((float(np.sum(p_tgt_l)) + eps) / (float(np.sum(p_tgt_r)) + eps))

    sh_l = m_shared * stft_tgt[0]
    sh_r = m_shared * stft_tgt[1]
    sh_ild_db = 10.0 * math.log10((float(np.sum(np.abs(sh_l) ** 2)) + eps) / (float(np.sum(np.abs(sh_r) ** 2)) + eps))

    ind_l = m_ind_l * stft_tgt[0]
    ind_r = m_ind_r * stft_tgt[1]
    ind_ild_db = 10.0 * math.log10((float(np.sum(np.abs(ind_l) ** 2)) + eps) / (float(np.sum(np.abs(ind_r) ** 2)) + eps))

    # Energy-weighted per-TF-bin ILD distortion
    w_bins = p_tgt_l + p_tgt_r
    w_norm = w_bins / (float(np.sum(w_bins)) + eps)
    ref_bin_ild = 10.0 * np.log10((p_tgt_l + eps) / (p_tgt_r + eps))
    sh_bin_ild = 10.0 * np.log10((np.abs(sh_l) ** 2 + eps) / (np.abs(sh_r) ** 2 + eps))
    ind_bin_ild = 10.0 * np.log10((np.abs(ind_l) ** 2 + eps) / (np.abs(ind_r) ** 2 + eps))

    shared_bin_ild_err = float(np.sum(w_norm * np.abs(sh_bin_ild - ref_bin_ild)))
    ind_bin_ild_err = float(np.sum(w_norm * np.abs(ind_bin_ild - ref_bin_ild)))

    in_sinr = 10.0 * math.log10((float(np.sum(p_tgt_l + p_tgt_r)) + eps) / (float(np.sum(p_int_l + p_int_r)) + eps))
    sh_out_sinr = 10.0 * math.log10(
        (float(np.sum((m_shared ** 2) * (p_tgt_l + p_tgt_r))) + eps)
        / (float(np.sum((m_shared ** 2) * (p_int_l + p_int_r))) + eps)
    )
    ind_out_sinr = 10.0 * math.log10(
        (float(np.sum((m_ind_l ** 2) * p_tgt_l + (m_ind_r ** 2) * p_tgt_r)) + eps)
        / (float(np.sum((m_ind_l ** 2) * p_int_l + (m_ind_r ** 2) * p_int_r)) + eps)
    )

    return {
        "target_az_deg": target_az_deg,
        "interf_az_deg": interf_az_deg,
        "input_sinr_db": round(in_sinr, 3),
        "shared_mask_sinr_db": round(sh_out_sinr, 3),
        "independent_mask_sinr_db": round(ind_out_sinr, 3),
        "ref_target_ild_db": round(ref_ild_db, 3),
        "shared_mask_global_ild_err_db": round(abs(sh_ild_db - ref_ild_db), 6),
        "independent_mask_global_ild_err_db": round(abs(ind_ild_db - ref_ild_db), 3),
        "shared_mask_tf_ild_err_db": round(shared_bin_ild_err, 12),
        "independent_mask_tf_ild_err_db": round(ind_bin_ild_err, 3),
        "mix_frames": int(stft_mix.shape[2]),
    }


# ---------------------------------------------------------------------------
# 3. End-to-End Front-End x Omni LM Hard-Constraint Stack Selector (§15.5.1)
# ---------------------------------------------------------------------------


def select_frontend_omni_stack(
    latency_budget_ms: float,
    n_mics: int,
    needs_spatial_doa: bool,
    open_fit_ear: bool,
    offline_corpus_scale: bool = False,
) -> dict:
    """[Exact Algorithm] Deterministic selector pairing acoustic front-ends with Omni LMs (§15.5.1)."""
    if open_fit_ear or latency_budget_ms <= 5.0:
        return {
            "stack_id": "ULTRA_LOW_LATENCY_HEARABLE",
            "frontend": "Asymmetric-STFT / Minimum-Phase Causal DNN (<2 ms) + Shared Binaural Mask",
            "bridge_mode": "Direct acoustic path (no 20-80 ms neural codec in ear-canal loop)",
            "algo_latency_ms": 1.3,
            "feasible": latency_budget_ms >= 1.5,
        }
    if offline_corpus_scale:
        return {
            "stack_id": "MIIPHER2_CORPUS_CLEANER",
            "frontend": "Miipher-2 (Frozen 300-lang USM + Parallel Adapters + WaveFit, RTF=0.0078)",
            "bridge_mode": "Offline speech restoration prior to Speech/Omni LM pre-training",
            "algo_latency_ms": 0.0,
            "feasible": True,
        }
    if n_mics >= 4 and needs_spatial_doa:
        return {
            "stack_id": "FOA_OR_ARRAY_SPATIAL_OMNI",
            "frontend": "Linear AEC -> WPE -> AmbiX FOA Intensity / MVDR (Phase-Coherent PCM)",
            "bridge_mode": "Spatial-Omni / Directional Speech LLM (inject intensity/DOA tokens, never mono downmix)",
            "algo_latency_ms": 20.0,
            "feasible": latency_budget_ms >= 20.0,
        }
    if n_mics == 1 and needs_spatial_doa:
        return {
            "stack_id": "SING_MONAURAL_MICROSTRUCTURE",
            "frontend": "Single-Mic Asymmetric Microstructure Shell (16 kHz broadband)",
            "bridge_mode": "SING-style Whisper + LoRA LLM decoding notch-encoded spatial cues",
            "algo_latency_ms": 30.0,
            "feasible": latency_budget_ms >= 30.0,
        }
    if n_mics >= 2:
        return {
            "stack_id": "LINEAR_ARRAY_PLUS_OA_OMNI",
            "frontend": "Linear AEC -> WPE -> MVDR Beamforming + Observation Adding (alpha ~ 0.65)",
            "bridge_mode": "Artifact-safe feed into Streaming ASR / Full-Duplex Omni LM",
            "algo_latency_ms": 24.0,
            "feasible": latency_budget_ms >= 24.0,
        }
    return {
        "stack_id": "SINGLE_MIC_CONTINUOUS_GEN_SE_OA",
        "frontend": "Linear AEC + Continuous-Input SE (LLaSE-G1 / UniPASE) + Observation Adding",
        "bridge_mode": "Full-Duplex Voice Agent / Speech LM with phonetic fidelity guard",
        "algo_latency_ms": 32.0,
        "feasible": latency_budget_ms >= 32.0,
    }
