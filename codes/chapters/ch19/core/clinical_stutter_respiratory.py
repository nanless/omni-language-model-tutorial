"""Chapter 19 core sub-module 2: Accessibility (stuttering, dysarthria) & clinical audio.

Textbook anchor: Chapter 19 §19.1 (Eq. 19-1 through Eq. 19-5), Experiments E19-01..E19-04
  - §19.1.3 Eq. (19-1)–(19-2): Log-normal stuttering silent-block VAD cutoff tail
    probability and syntactic/SED-aware adaptive patient-hangover rescue
  - §19.1.3 Eq. (19-3): Dysarthric triangular Vowel Space Area (VSA), Formant
    Centralization Ratio (FCR), and Whisper 30 s fixed-chunk truncation audit
  - §19.1.2–19.1.3 Eq. (19-4)–(19-5): Exact ROC-AUC / McClish pAUC, respiratory
    cough vs. wheeze biomarkers, and simulated clinical device-confounding shortcut

Epistemic classification:
  - [Exact Algorithm]: roc_auc_exact, analytical_vad_cutoff_prob,
    vowel_space_area_and_fcr, whisper_chunk_truncation_audit, respiratory_acoustic_features
  - [Mechanistic Toy]: stuttering_vad_cutoff_simulator, clinical_confounding_shortcut_sim

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

__all__ = [
    "analytical_vad_cutoff_prob",
    "clinical_confounding_shortcut_sim",
    "respiratory_acoustic_features",
    "roc_auc_exact",
    "stuttering_vad_cutoff_simulator",
    "vowel_space_area_and_fcr",
    "whisper_chunk_truncation_audit",
]


def roc_auc_exact(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    max_fpr: float = 1.0,
) -> dict[str, float]:
    """[Exact Algorithm] Exact trapezoidal ROC-AUC and DCASE-style McClish partial AUC.

    Textbook anchor: Ch 19 §19.1.3 Eq. (19-4) & §19.3.3 (DCASE pAUC@0.1).
    Grouping exact score ties into single ROC steps guarantees exact 0.5 AUC on ties.
    """
    y = np.asarray(y_true, dtype=np.int64)  # (N,)
    s = np.asarray(scores, dtype=np.float64)  # (N,)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size or y.size < 2:
        raise ValueError("y_true and scores must be 1D arrays of equal length >= 2")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    if not (0.0 < max_fpr <= 1.0):
        raise ValueError("max_fpr must be in (0, 1]")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0 or (n_pos + n_neg) != y.size:
        raise ValueError("y_true must be binary {0, 1} with both classes present")

    order = np.argsort(-s, kind="mergesort")  # (N,)
    s_sorted = s[order]
    y_sorted = y[order]

    distinct_idx = np.where(np.diff(s_sorted) != 0.0)[0]
    end_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted == 1)[end_idx].astype(np.float64)  # (U,)
    fps = np.cumsum(y_sorted == 0)[end_idx].astype(np.float64)  # (U,)

    fpr = np.r_[0.0, fps / float(n_neg)]  # (U+1,)
    tpr = np.r_[0.0, tps / float(n_pos)]  # (U+1,)

    # Eq. (19-4): exact Mann-Whitney / trapezoidal area under ROC.
    full_auc = float(np.trapezoid(tpr, fpr))

    if max_fpr >= 1.0 - 1e-15:
        pauc_raw_norm = full_auc
        pauc_mcclish = full_auc
    else:
        # Linearly interpolate exact ROC height at FPR = max_fpr before McClish normalization.
        idx_stop = int(np.searchsorted(fpr, max_fpr, side="right"))
        fpr_sub = fpr[:idx_stop].tolist()
        tpr_sub = tpr[:idx_stop].tolist()
        if fpr_sub[-1] < max_fpr:
            f0_x, f1_x = fpr[idx_stop - 1], fpr[idx_stop]
            t0_y, t1_y = tpr[idx_stop - 1], tpr[idx_stop]
            frac = (max_fpr - f0_x) / max(f1_x - f0_x, 1e-15)
            tpr_interp = t0_y + frac * (t1_y - t0_y)
            fpr_sub.append(max_fpr)
            tpr_sub.append(tpr_interp)
        area_p = float(np.trapezoid(np.asarray(tpr_sub), np.asarray(fpr_sub)))
        pauc_raw_norm = area_p / max_fpr
        min_area = 0.5 * (max_fpr ** 2)
        max_area = max_fpr
        pauc_mcclish = 0.5 * (1.0 + (area_p - min_area) / (max_area - min_area))

    return {
        "auc": full_auc,
        "pauc_raw_norm": float(pauc_raw_norm),
        "pauc_mcclish": float(pauc_mcclish),
    }


def analytical_vad_cutoff_prob(
    hangover_ms: float,
    mu_log: float = 6.75,
    sigma_log: float = 0.45,
) -> float:
    """[Exact Algorithm] Tail probability P(T_block > hangover_ms) for log-normal blocks.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-1), Experiment E19-01 & Fig. 81.
    """
    if hangover_ms <= 0.0 or sigma_log <= 0.0:
        raise ValueError("hangover_ms and sigma_log must be strictly positive")
    z = (math.log(hangover_ms) - mu_log) / (sigma_log * math.sqrt(2.0))
    return 0.5 * math.erfc(z)


def stuttering_vad_cutoff_simulator(
    block_durations_ms: Iterable[float],
    continuation_probs: Iterable[float],
    disfluency_scores: Iterable[float],
    *,
    default_hangover_ms: float = 600.0,
    adaptive_base_ms: float = 600.0,
    adaptive_max_extra_ms: float = 1400.0,
    sed_gain: float = 0.5,
) -> dict[str, float | int]:
    """[Mechanistic Toy] Default acoustic VAD vs. syntactic/SED adaptive hangover rescue.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-2), Experiment E19-01 & Fig. 81.
    Why gate by p_cont * (1 + sed_gain * s_disf): extends patience only during mid-clause
    stuttering blocks while keeping fluent turn-end latency near adaptive_base_ms.
    """
    blocks = np.asarray(list(block_durations_ms), dtype=np.float64)  # (N,)
    p_cont = np.asarray(list(continuation_probs), dtype=np.float64)  # (N,)
    s_disf = np.asarray(list(disfluency_scores), dtype=np.float64)  # (N,)
    if not (blocks.ndim == 1 and blocks.shape == p_cont.shape == s_disf.shape and blocks.size > 0):
        raise ValueError("inputs must be non-empty 1D sequences of equal length")
    if np.any(blocks < 0.0) or np.any((p_cont < 0.0) | (p_cont > 1.0)) or np.any((s_disf < 0.0) | (s_disf > 1.0)):
        raise ValueError("blocks >= 0 and probabilities/scores must be in [0, 1]")

    default_cutoffs = blocks > default_hangover_ms  # (N,) bool
    # Eq. (19-2): adaptive hangover expands up to adaptive_max_extra_ms during incomplete blocks.
    gate = np.clip(p_cont * (1.0 + sed_gain * s_disf), 0.0, 1.0)  # (N,)
    adaptive_hangover = adaptive_base_ms + adaptive_max_extra_ms * gate  # (N,)
    adaptive_cutoffs = blocks > adaptive_hangover  # (N,) bool

    fluent_end_hangover_ms = adaptive_base_ms + adaptive_max_extra_ms * 0.05

    n_default_cut = int(np.sum(default_cutoffs))
    n_adapt_cut = int(np.sum(adaptive_cutoffs))
    rescued = max(0, n_default_cut - n_adapt_cut)

    return {
        "n_blocks": int(blocks.size),
        "default_cutoff_count": n_default_cut,
        "default_cutoff_rate": float(n_default_cut / blocks.size),
        "adaptive_cutoff_count": n_adapt_cut,
        "adaptive_cutoff_rate": float(n_adapt_cut / blocks.size),
        "rescued_fraction_of_cutoffs": float(rescued / max(n_default_cut, 1)),
        "mean_adaptive_hangover_ms": float(np.mean(adaptive_hangover)),
        "fluent_turn_end_hangover_ms": float(fluent_end_hangover_ms),
    }


def vowel_space_area_and_fcr(
    f1_a: float,
    f2_a: float,
    f1_i: float,
    f2_i: float,
    f1_u: float,
    f2_u: float,
) -> dict[str, float]:
    """[Exact Algorithm] Triangular Vowel Space Area (VSA, Hz^2) & Formant Centralization Ratio.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-3), Experiment E19-02.
    In dysarthria, corner vowels /a, i, u/ shrink toward neutral schwa, collapsing VSA
    and pushing FCR toward its degenerate limit 2.0.
    """
    vals = (f1_a, f2_a, f1_i, f2_i, f1_u, f2_u)
    if any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError("all formant frequencies must be finite and positive")

    # Eq. (19-3): shoelace triangle area in the (F1, F2) plane and Sapir FCR ratio.
    vsa_hz2 = 0.5 * abs(
        f1_i * (f2_a - f2_u) + f1_a * (f2_u - f2_i) + f1_u * (f2_i - f2_a)
    )
    fcr = (f2_u + f2_a + f1_i + f1_u) / (f2_i + f1_a)
    return {
        "vsa_hz2": float(vsa_hz2),
        "fcr": float(fcr),
    }


def whisper_chunk_truncation_audit(
    n_words: int,
    speaking_rate_wpm: float,
    chunk_sec: float = 30.0,
) -> dict[str, float | bool]:
    """[Exact Algorithm] Fixed 30 s Whisper encoder window truncation audit for slow speech.

    Textbook anchor: Ch 19 §19.1.2, Experiment E19-02.
    """
    if n_words <= 0 or speaking_rate_wpm <= 0.0 or chunk_sec <= 0.0:
        raise ValueError("n_words, speaking_rate_wpm, and chunk_sec must be positive")
    utterance_sec = 60.0 * n_words / speaking_rate_wpm
    truncated = utterance_sec > chunk_sec
    lost_fraction = max(0.0, (utterance_sec - chunk_sec) / utterance_sec)
    return {
        "utterance_sec": float(utterance_sec),
        "exceeds_chunk": bool(truncated),
        "truncated_fraction": float(lost_fraction),
    }


def respiratory_acoustic_features(
    signal: np.ndarray,
    sample_rate: int = 16000,
) -> dict[str, float]:
    """[Exact Algorithm] Interpretable acoustic probes separating dry cough vs. tonal wheeze.

    Textbook anchor: Ch 19 §19.1.2, Experiment E19-04.
    Dry cough is broadband & impulsive (high excess kurtosis + high spectral flatness),
    whereas expiratory wheeze is continuous & narrowband (high tonal peak-to-median dB).
    """
    x = np.asarray(signal, dtype=np.float64)  # (N,)
    if x.ndim != 1 or x.size < 256:
        raise ValueError("signal must be 1D with length >= 256")
    x_zm = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x_zm ** 2))) + 1e-12
    peak = float(np.max(np.abs(x_zm))) + 1e-12
    crest_factor = peak / rms
    kurtosis_excess = float(np.mean((x_zm / rms) ** 4) - 3.0)

    win = np.hanning(x_zm.size)  # (N,)
    spec = np.abs(np.fft.rfft(x_zm * win)) ** 2 + 1e-18  # (F,)
    freqs = np.fft.rfftfreq(x_zm.size, d=1.0 / sample_rate)  # (F,)
    # Clinical respiratory band [100, 4000] Hz excludes DC rumble and HF mic hiss.
    band = (freqs >= 100.0) & (freqs <= 4000.0)
    p_band = spec[band]
    f_band = freqs[band]

    spectral_flatness = float(np.exp(np.mean(np.log(p_band))) / np.mean(p_band))
    spectral_centroid_hz = float(np.sum(f_band * p_band) / np.sum(p_band))
    tonal_peak_to_median_db = float(10.0 * np.log10(np.max(p_band) / (np.median(p_band) + 1e-18)))

    return {
        "rms": rms,
        "crest_factor": crest_factor,
        "excess_kurtosis": kurtosis_excess,
        "spectral_flatness": spectral_flatness,
        "spectral_centroid_hz": spectral_centroid_hz,
        "tonal_peak_to_median_db": tonal_peak_to_median_db,
    }


def clinical_confounding_shortcut_sim(
    n_train: int = 400,
    n_test: int = 400,
    bio_effect: float = 0.55,
    confound_prob: float = 0.90,
    device_shift: float = 3.2,
    ridge_lambda: float = 1.0,
    seed: int = 1806,
) -> dict[str, float]:
    """[Mechanistic Toy] Simulated clinical audio device-confounding shortcut and orthogonal deconfounding.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-4)–(19-5), Experiment E19-03 & Fig. 81.
    When disease correlates with recording hardware in train/val splits, a naive classifier
    achieves inflated random-split AUC (>0.85) via microphone shortcuts and collapses under
    device-balanced or device-inverted cohorts; within-class orthogonal residualization
    removes the estimated device direction and tests transfer across simulated cohorts.
    """
    if not (0.5 <= confound_prob <= 0.99):
        raise ValueError("confound_prob must be in [0.5, 0.99]")
    rng = np.random.default_rng(seed)

    def _sample_cohort(n: int, p_dev_given_pos: float, p_dev_given_neg: float):
        y = np.zeros(n, dtype=np.int64)  # (N,)
        y[n // 2 :] = 1
        dev = np.zeros(n, dtype=np.int64)  # (N,)
        for idx in range(n):
            p_d = p_dev_given_pos if y[idx] == 1 else p_dev_given_neg
            dev[idx] = 1 if rng.random() < p_d else 0
        bio_dir = np.array([1.0, 0.7, -0.5, 0.4], dtype=np.float64)
        bio_dir /= np.linalg.norm(bio_dir)
        dev_dir = np.array([1.0, -0.8, 0.6, -0.5], dtype=np.float64)
        dev_dir /= np.linalg.norm(dev_dir)

        z_bio = rng.standard_normal((n, 4)) + ((2 * y - 1)[:, None] * (0.5 * bio_effect)) * bio_dir[None, :]  # (N, 4)
        z_dev = rng.standard_normal((n, 4)) + ((2 * dev - 1)[:, None] * (0.5 * device_shift)) * dev_dir[None, :]  # (N, 4)
        x = np.concatenate([z_bio, z_dev], axis=1)  # (N, 8)
        return x, y, dev

    x_tr, y_tr, d_tr = _sample_cohort(n_train, confound_prob, 1.0 - confound_prob)
    x_te_conf, y_te_conf, _ = _sample_cohort(n_test, confound_prob, 1.0 - confound_prob)
    x_te_bal, y_te_bal, d_te_bal = _sample_cohort(n_test, 0.5, 0.5)
    x_te_inv, y_te_inv, _ = _sample_cohort(n_test, 1.0 - confound_prob, confound_prob)

    def _fit_ridge_clf(x_mat: np.ndarray, y_vec: np.ndarray) -> tuple[np.ndarray, float]:
        y_pm = 2.0 * y_vec - 1.0
        mu = np.mean(x_mat, axis=0)
        xc = x_mat - mu
        d_dim = xc.shape[1]
        w = np.linalg.solve(xc.T @ xc + ridge_lambda * np.eye(d_dim), xc.T @ y_pm)  # (D,)
        return w, float(np.dot(mu, w))

    # 1. Naive ridge classifier latches onto the strong device_shift axis.
    w_naive, b_naive = _fit_ridge_clf(x_tr, y_tr)
    auc_conf_random = roc_auc_exact(y_te_conf, x_te_conf @ w_naive - b_naive)["auc"]
    auc_deconf_balanced = roc_auc_exact(y_te_bal, x_te_bal @ w_naive - b_naive)["auc"]
    auc_device_inverted = roc_auc_exact(y_te_inv, x_te_inv @ w_naive - b_naive)["auc"]
    auc_device_leakage = roc_auc_exact(d_te_bal, x_te_bal @ w_naive - b_naive)["auc"]

    # 2. Eq. (19-5): estimate pure device axis within each class so disease signal is not cancelled.
    v_within = 0.5 * (
        (np.mean(x_tr[(d_tr == 1) & (y_tr == 1)], axis=0) - np.mean(x_tr[(d_tr == 0) & (y_tr == 1)], axis=0))
        + (np.mean(x_tr[(d_tr == 1) & (y_tr == 0)], axis=0) - np.mean(x_tr[(d_tr == 0) & (y_tr == 0)], axis=0))
    )  # (8,)
    u_dev = v_within / (np.linalg.norm(v_within) + 1e-12)
    proj_orth = np.eye(x_tr.shape[1]) - np.outer(u_dev, u_dev)  # (8, 8)

    w_deconf, b_deconf = _fit_ridge_clf(x_tr @ proj_orth, y_tr)
    auc_deconf_proj_random = roc_auc_exact(y_te_conf, (x_te_conf @ proj_orth) @ w_deconf - b_deconf)["auc"]
    auc_deconf_proj_leak = roc_auc_exact(d_te_bal, (x_te_bal @ proj_orth) @ w_deconf - b_deconf)["auc"]
    auc_deconf_proj_balanced = roc_auc_exact(y_te_bal, (x_te_bal @ proj_orth) @ w_deconf - b_deconf)["auc"]
    auc_deconf_proj_inverted = roc_auc_exact(y_te_inv, (x_te_inv @ proj_orth) @ w_deconf - b_deconf)["auc"]

    return {
        "naive_spurious_auc_random_split": auc_conf_random,
        "naive_auc_balanced_deconfounded": auc_deconf_balanced,
        "naive_auc_device_inverted_site": auc_device_inverted,
        "naive_device_leakage_auc": auc_device_leakage,
        "deconfounded_auc_random_split": auc_deconf_proj_random,
        "deconfounded_device_leakage_auc": auc_deconf_proj_leak,
        "deconfounded_auc_balanced": auc_deconf_proj_balanced,
        "deconfounded_auc_device_inverted": auc_deconf_proj_inverted,
        "spurious_inflation_gap": auc_conf_random - auc_deconf_balanced,
    }
