"""Chapter 18 pure-NumPy core kernel: four domain-shift axes beyond clean speech (zero GPU).

Implements deterministic, closed-form and lightweight numerical models for:
1. Axis 1 (Tonal & Code-Switching): Mandarin 4-tone f0 contour synthesis, speaker-normalized
   semitone projection, low-bitrate semantic K-means tone collapse vs ToneUnit FSQ /
   residual pitch recovery, BPE token fertility, CMI, and monolingual LID prior drift.
2. Axis 2 (Accessibility & Clinical Biomarkers): Stuttering silent-block / prolongation
   VAD premature-cutoff simulation & adaptive patient-hangover rescue, dysarthric Vowel
   Space Area (VSA) & Formant Centralization Ratio (FCR), Whisper 30 s chunk truncation,
   respiratory cough vs wheeze acoustic probes, and Coppock (2024) recording-device / SNR
   confounding shortcut simulator (spurious vs de-confounded ROC-AUC).
3. Axis 3 (Neuro/Silent Speech & Articulatory Coding): 80 ms causal streaming ECoG
   brain-to-voice latency decomposition, SPARC smooth acoustic-to-articulatory inverse
   mapping (AAI), and SPARC (50 Hz) vs Sylber 2.0 (4.5 Hz) sequence/bitrate budgets.
4. Axis 4 (Bioacoustics & Industrial Acoustics): HTK Mel high-frequency resolution
   coarsening, Nyquist aliasing foldover, Perch 2.0 fine-grained prototype transfer
   ("The Bittern Lesson"), rolling-bearing BPFO kinematics & Hilbert envelope-spectrum
   detection, and DCASE Task 2 Mahalanobis / PCA-autoencoder anomaly detection under
   machine domain shift + dual-mic noise-aware projection.

Global notation follows Appendix A (N1-N9): fundamental pitch is f_0 (Hz), sampling
rate is f_s (Hz), and frame/token rate is f_r (Hz).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


# ===========================================================================
# Shared Metric Primitive: Exact ROC-AUC & Partial AUC (pAUC)
# ===========================================================================

def roc_auc_exact(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    max_fpr: float = 1.0,
) -> dict[str, float]:
    """Compute exact trapezoidal ROC-AUC and DCASE-style partial AUC on FPR in [0, max_fpr].

    Returns:
        auc: Full ROC-AUC in [0, 1].
        pauc_raw_norm: Integral of TPR over [0, max_fpr] divided by max_fpr, in [0, 1].
        pauc_mcclish: Standardized McClish pAUC in [0, 1] (random=0.5, perfect=1.0).
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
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

    # Sort descending by score; group exact ties into single ROC steps
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Distinct threshold endpoints
    distinct_idx = np.where(np.diff(s_sorted) != 0.0)[0]
    end_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted == 1)[end_idx].astype(np.float64)
    fps = np.cumsum(y_sorted == 0)[end_idx].astype(np.float64)

    fpr = np.r_[0.0, fps / float(n_neg)]
    tpr = np.r_[0.0, tps / float(n_pos)]

    full_auc = float(np.trapezoid(tpr, fpr))

    if max_fpr >= 1.0 - 1e-15:
        pauc_raw_norm = full_auc
        pauc_mcclish = full_auc
    else:
        # Truncate ROC curve linearly at exact FPR = max_fpr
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


# ===========================================================================
# Axis 1: Tonal Languages (Mandarin f_0 Collapse, ToneUnit FSQ) & Code-Switching
# ===========================================================================

def hz_to_semitones(f0_hz: np.ndarray | float, f_ref_hz: float = 160.0) -> np.ndarray:
    """Convert fundamental pitch f_0 (Hz) to speaker-normalized semitones relative to f_ref_hz."""
    if f_ref_hz <= 0.0 or not math.isfinite(f_ref_hz):
        raise ValueError("f_ref_hz must be finite and positive")
    arr = np.asarray(f0_hz, dtype=np.float64)
    if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("f0_hz must be finite and strictly positive")
    return 12.0 * np.log2(arr / f_ref_hz)


def semitones_to_hz(semitones: np.ndarray | float, f_ref_hz: float = 160.0) -> np.ndarray:
    """Inverse of hz_to_semitones: recover f_0 (Hz) from relative semitones."""
    if f_ref_hz <= 0.0 or not math.isfinite(f_ref_hz):
        raise ValueError("f_ref_hz must be finite and positive")
    arr = np.asarray(semitones, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("semitones must be finite")
    return f_ref_hz * (2.0 ** (arr / 12.0))


def mandarin_four_tone_f0_contours(
    n_frames: int = 40,
    f_ref_hz: float = 160.0,
) -> dict[str, dict[str, np.ndarray | float]]:
    """Synthesize canonical Mandarin 4-tone f_0 contours (Chao 55, 35, 214, 51).

    Contour polynomial shapes are defined directly in speaker-relative semitones so
    transposing f_ref_hz across male/female speakers leaves normalized contours invariant.
    """
    if n_frames < 5:
        raise ValueError("n_frames must be >= 5")
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    uc = u - 0.5  # Centered time in [-0.5, 0.5]

    # Exact smooth Chao 5-level semitone contours relative to f_ref_hz
    contours_st = {
        "T1_55": np.full(n_frames, 7.0, dtype=np.float64),
        "T2_35": 1.5 + 5.5 * (u ** 1.15),
        "T3_214": -1.0 - 11.0 * u + 16.0 * (u ** 2),  # dips to -2.89 st near u=0.34, rises to +4.0 st
        "T4_51": 7.2 - 10.2 * (u ** 0.90),
    }

    # Orthogonal degree-2 polynomial basis on [-0.5, 0.5] for interpretable [mean, slope, curv]
    p0 = np.ones(n_frames, dtype=np.float64)
    p1 = uc
    p2 = uc ** 2 - float(np.mean(uc ** 2))

    result: dict[str, dict[str, np.ndarray | float]] = {}
    for name, st in contours_st.items():
        f0_hz = semitones_to_hz(st, f_ref_hz=f_ref_hz)
        mean_st = float(np.mean(st))
        slope_st = float(np.dot(st, p1) / np.dot(p1, p1))
        curv_st = float(np.dot(st, p2) / np.dot(p2, p2))
        result[name] = {
            "semitones": st,
            "f0_hz": f0_hz,
            "mean_st": mean_st,
            "slope_st": slope_st,
            "curv_st": curv_st,
            "descriptors": np.array([mean_st, slope_st, curv_st], dtype=np.float64),
        }
    return result


def fsq_quantize_vector(
    x: np.ndarray,
    levels: tuple[int, ...] = (5, 5, 5),
    scale: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Finite Scalar Quantization (FSQ): bounded projection onto uniform per-channel scalar grids.

    Maps each dimension onto [-1, 1], rounds to L_d symmetric levels, and rescales back to
    physical units with guaranteed bounded error <= scale_d / (L_d - 1) inside [-scale, scale].
    Returns (quantized_x_in_original_scale, flat_code_indices).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(levels):
        raise ValueError("x must have shape (N, len(levels))")
    sc = np.asarray(scale, dtype=np.float64)
    if np.any(sc <= 0.0):
        raise ValueError("scale must be positive")

    lvl = np.asarray(levels, dtype=np.float64)
    if np.any(lvl < 2):
        raise ValueError("each FSQ level must be >= 2")

    # Smooth bounded projection into [-1, 1] via clipped linear scaling (exact error bound)
    z_norm = np.clip(arr / sc, -1.0, 1.0)
    half_span = (lvl - 1.0) / 2.0
    int_bins = np.round((z_norm + 1.0) * half_span)
    int_bins = np.clip(int_bins, 0.0, lvl - 1.0)
    z_hat = (int_bins / half_span) - 1.0
    x_hat = z_hat * sc

    # Mixed-radix flat index
    strides = np.cumprod([1] + list(levels[:-1]))
    codes = np.sum(int_bins.astype(np.int64) * strides[None, :], axis=1)
    return x_hat, codes


def _deterministic_kmeans(
    features: np.ndarray,
    k: int,
    n_iters: int = 25,
    seed: int = 1802,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy deterministic k-means with k-means++ initialization."""
    x = np.asarray(features, dtype=np.float64)
    n_samples = x.shape[0]
    if k < 1 or k > n_samples:
        raise ValueError("k must satisfy 1 <= k <= n_samples")
    rng = np.random.default_rng(seed)

    # k-means++ seeding
    centroids = np.empty((k, x.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = x[first_idx]
    for c_idx in range(1, k):
        dists = np.min(
            np.sum((x[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=2),
            axis=1,
        )
        total_d = float(np.sum(dists))
        if total_d <= 1e-15:
            centroids[c_idx] = x[int(rng.integers(0, n_samples))]
        else:
            probs = dists / total_d
            centroids[c_idx] = x[int(rng.choice(n_samples, p=probs))]

    labels = np.zeros(n_samples, dtype=np.int64)
    for _ in range(n_iters):
        d2 = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centroids[j] = np.mean(x[mask], axis=0)
    return centroids, labels


def _descriptors_to_contour_st(desc: np.ndarray, n_frames: int = 40) -> np.ndarray:
    """Reconstruct smooth semitone f_0 contour from [mean_st, slope_st, curv_st] descriptors."""
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    uc = u - 0.5
    p2 = uc ** 2 - float(np.mean(uc ** 2))
    # desc shape (N, 3) -> output (N, n_frames)
    return desc[:, 0:1] + desc[:, 1:2] * uc[None, :] + desc[:, 2:3] * p2[None, :]


def simulate_tonal_quantization_collapse(
    n_per_tone: int = 30,
    f_ref_hz: float = 160.0,
    n_semantic_clusters: int = 4,
    pitch_weight_semantic: float = 0.05,
    fsq_levels: tuple[int, int, int] = (5, 5, 5),
    n_residual_codes: int = 16,
    seed: int = 1802,
) -> dict[str, float | int]:
    """Compare Mandarin 4-tone f_0 preservation across three speech tokenization schemes:

    1. Coarse English-centric semantic K-means (segmental formant variance dominates distance)
    2. ToneUnit-style FSQ pitch-supervised bottleneck
    3. Two-stage segmental + residual f_0 VQ (arXiv:2604.07467 mitigation)
    """
    rng = np.random.default_rng(seed)
    n_frames = 40
    base = mandarin_four_tone_f0_contours(n_frames=n_frames, f_ref_hz=f_ref_hz)
    tone_names = ("T1_55", "T2_35", "T3_214", "T4_51")
    proto_desc = np.stack([base[t]["descriptors"] for t in tone_names], axis=0)  # (4, 3)

    all_seg = []
    all_desc = []
    all_contours = []
    all_labels = []
    for t_idx, name in enumerate(tone_names):
        d0 = base[name]["descriptors"]
        for _ in range(n_per_tone):
            # High-variance speaker/coarticulation segmental features (6 dims, e.g. MFCC/formants)
            # Independent of lexical tone!
            spk_cluster = int(rng.integers(0, 4))
            spk_offset = np.zeros(6, dtype=np.float64)
            spk_offset[spk_cluster % 6] = 4.2
            spk_offset[(spk_cluster + 2) % 6] = -3.8
            seg = spk_offset + rng.normal(0.0, 0.75, size=6)

            # Natural per-utterance pitch jitter around canonical tone prototype
            desc_noisy = d0 + np.array([
                rng.normal(0.0, 0.55),
                rng.normal(0.0, 0.90),
                rng.normal(0.0, 1.40),
            ])
            contour_noisy = _descriptors_to_contour_st(desc_noisy[None, :], n_frames=n_frames)[0]
            all_seg.append(seg)
            all_desc.append(desc_noisy)
            all_contours.append(contour_noisy)
            all_labels.append(t_idx)

    seg_arr = np.asarray(all_seg, dtype=np.float64)          # (N, 6)
    desc_arr = np.asarray(all_desc, dtype=np.float64)        # (N, 3)
    contours_true = np.asarray(all_contours, dtype=np.float64)  # (N, 40)
    y_true = np.asarray(all_labels, dtype=np.int64)

    # Normalize pitch descriptors for Euclidean comparison
    desc_std = np.array([4.5, 8.0, 12.0], dtype=np.float64)
    desc_norm = desc_arr / desc_std[None, :]
    proto_norm = proto_desc / desc_std[None, :]

    def _classify_from_desc(rec_desc: np.ndarray) -> float:
        rec_n = rec_desc / desc_std[None, :]
        d2 = np.sum((rec_n[:, None, :] - proto_norm[None, :, :]) ** 2, axis=2)
        pred = np.argmin(d2, axis=1)
        return float(np.mean(pred == y_true))

    # Scheme 1: Coarse semantic K-means (segmental features dominate pitch by 1 / pitch_weight)
    sem_feats = np.concatenate([seg_arr, pitch_weight_semantic * desc_norm], axis=1)
    sem_centroids, sem_codes = _deterministic_kmeans(sem_feats, k=n_semantic_clusters, seed=seed)
    # Reconstruct pitch descriptors from cluster mean (what decoder sees from semantic code alone)
    rec_desc_sem = (sem_centroids[sem_codes, 6:] / max(pitch_weight_semantic, 1e-9)) * desc_std[None, :]
    rec_contours_sem = _descriptors_to_contour_st(rec_desc_sem, n_frames=n_frames)
    sem_rmse_st = float(np.sqrt(np.mean((rec_contours_sem - contours_true) ** 2)))
    sem_acc = _classify_from_desc(rec_desc_sem)
    # Measure f_0 dynamic range collapse ratio (std of reconstructed vs true)
    sem_var_retained = float(np.var(rec_contours_sem) / (np.var(contours_true) + 1e-12))

    # Scheme 2: ToneUnit FSQ pitch-supervised bottleneck (bounded scalar quantization on pitch dims)
    fsq_scale = np.array([9.0, 14.0, 20.0], dtype=np.float64)
    rec_desc_fsq, fsq_codes = fsq_quantize_vector(desc_arr, levels=fsq_levels, scale=fsq_scale)
    rec_contours_fsq = _descriptors_to_contour_st(rec_desc_fsq, n_frames=n_frames)
    fsq_rmse_st = float(np.sqrt(np.mean((rec_contours_fsq - contours_true) ** 2)))
    fsq_acc = _classify_from_desc(rec_desc_fsq)
    fsq_used_codes = int(np.unique(fsq_codes).size)

    # Scheme 3: Residual Pitch VQ (stage-1 coarse semantic + stage-2 residual f_0 codebook)
    residual_desc = desc_arr - rec_desc_sem
    res_norm = residual_desc / desc_std[None, :]
    res_centroids, res_codes = _deterministic_kmeans(res_norm, k=n_residual_codes, seed=seed + 17)
    rec_desc_rvq = rec_desc_sem + res_centroids[res_codes] * desc_std[None, :]
    rec_contours_rvq = _descriptors_to_contour_st(rec_desc_rvq, n_frames=n_frames)
    rvq_rmse_st = float(np.sqrt(np.mean((rec_contours_rvq - contours_true) ** 2)))
    rvq_acc = _classify_from_desc(rec_desc_rvq)

    return {
        "n_utterances": int(y_true.size),
        "semantic_f0_rmse_st": sem_rmse_st,
        "semantic_tone_acc": sem_acc,
        "semantic_f0_var_retained": sem_var_retained,
        "toneunit_fsq_f0_rmse_st": fsq_rmse_st,
        "toneunit_fsq_tone_acc": fsq_acc,
        "toneunit_fsq_active_codes": fsq_used_codes,
        "residual_vq_f0_rmse_st": rvq_rmse_st,
        "residual_vq_tone_acc": rvq_acc,
    }


def code_switching_fertility_and_lid_drift(
    acoustic_ll_en: float = -1.2,
    acoustic_ll_zh_homophone: float = -2.6,
    lm_prior_en_under_zh_lid: float = -5.4,
    lm_prior_zh_under_zh_lid: float = -1.4,
    lm_prior_en_under_lal: float = -2.1,
    lm_prior_zh_under_lal: float = -2.4,
    lm_weight: float = 0.65,
) -> dict[str, float | bool | dict[str, float]]:
    """Compute BPE fertility mismatch, Code-Mixing Index (CMI), and monolingual LID prior drift.

    Demonstrates:
    - Why non-Latin / low-resource scripts suffer BPE token fertility inflation relative to
      English, distorting audio-to-text token rate ratios in S2S LMs.
    - How a monolingual matrix-language LID prior overrides a cleaner English acoustic match
      (forcing phonetic homophone substitution), and how frame-level Language Alignment Loss
      (LAL) restores the true code-switched word.
    """
    # Representative BPE fertility (subword tokens per word/character-word) for a 4.0 s utterance
    # Spoken rate ~ 3.0 words/s -> 12 lexical words over 4.0 s (50 frames at 12.5 Hz speech codec)
    duration_s = 4.0
    speech_tokens_12p5hz = duration_s * 12.5  # 50 tokens
    fertility_table = {
        "english_mono": 1.25,          # 12 words -> 15 BPE tokens
        "mandarin_mono": 1.75,         # 12 words -> 21 BPE tokens
        "zh_en_codeswitch": 1.95,      # boundary fragmentation across scripts
        "low_resource_yoruba": 3.80,   # heavy byte/diacritic fragmentation -> 45.6 BPE tokens
    }
    audio_to_text_ratios = {
        lang: round(speech_tokens_12p5hz / (12.0 * fert), 4)
        for lang, fert in fertility_table.items()
    }

    # Code-Mixing Index (CMI) for "我们 明天 sync 一下 这个 PR 的 timeline" (8 tokens: 5 ZH, 3 EN)
    n_zh, n_en = 5, 3
    n_tot = n_zh + n_en
    cmi_zh_en = 100.0 * (1.0 - max(n_zh, n_en) / float(n_tot))  # 37.5%
    cmi_mono = 100.0 * (1.0 - 8.0 / 8.0)                         # 0.0%

    # Autoregressive decoder score: s(y) = log P_ac(y|X) + gamma * log P_LM(y|y_<t, LID)
    score_en_mono_lid = acoustic_ll_en + lm_weight * lm_prior_en_under_zh_lid
    score_zh_mono_lid = acoustic_ll_zh_homophone + lm_weight * lm_prior_zh_under_zh_lid
    mono_lid_picks_correct_en = score_en_mono_lid > score_zh_mono_lid

    score_en_lal = acoustic_ll_en + lm_weight * lm_prior_en_under_lal
    score_zh_lal = acoustic_ll_zh_homophone + lm_weight * lm_prior_zh_under_lal
    lal_picks_correct_en = score_en_lal > score_zh_lal

    return {
        "fertility_ratio_yoruba_vs_en": fertility_table["low_resource_yoruba"] / fertility_table["english_mono"],
        "audio_to_text_token_ratio_12p5hz": audio_to_text_ratios,
        "cmi_zh_en_percent": cmi_zh_en,
        "cmi_mono_percent": cmi_mono,
        "mono_lid_score_en": score_en_mono_lid,
        "mono_lid_score_zh_homophone": score_zh_mono_lid,
        "mono_lid_margin_en_minus_zh": score_en_mono_lid - score_zh_mono_lid,
        "mono_lid_correct": bool(mono_lid_picks_correct_en),
        "lal_score_en": score_en_lal,
        "lal_score_zh_homophone": score_zh_lal,
        "lal_margin_en_minus_zh": score_en_lal - score_zh_lal,
        "lal_correct": bool(lal_picks_correct_en),
    }


# ===========================================================================
# Axis 2: Accessibility (Stuttering VAD / Dysarthria) & Clinical Confounding
# ===========================================================================

def analytical_vad_cutoff_prob(
    hangover_ms: float,
    mu_log: float = 6.75,
    sigma_log: float = 0.45,
) -> float:
    """Analytical tail probability P(T_block > hangover_ms) for log-normal stuttering blocks."""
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
    """Compare default acoustic VAD vs syntactic/disfluency-aware adaptive hangover rescue.

    Adaptive hangover expands patience when an utterance is syntactically incomplete
    (high continuation_prob) and/or stuttering event detector flags tension/prolongation,
    while staying near adaptive_base_ms at fluent turn endings (low continuation_prob).
    """
    blocks = np.asarray(list(block_durations_ms), dtype=np.float64)
    p_cont = np.asarray(list(continuation_probs), dtype=np.float64)
    s_disf = np.asarray(list(disfluency_scores), dtype=np.float64)
    if not (blocks.ndim == 1 and blocks.shape == p_cont.shape == s_disf.shape and blocks.size > 0):
        raise ValueError("inputs must be non-empty 1D sequences of equal length")
    if np.any(blocks < 0.0) or np.any((p_cont < 0.0) | (p_cont > 1.0)) or np.any((s_disf < 0.0) | (s_disf > 1.0)):
        raise ValueError("blocks >= 0 and probabilities/scores must be in [0, 1]")

    default_cutoffs = blocks > default_hangover_ms
    gate = np.clip(p_cont * (1.0 + sed_gain * s_disf), 0.0, 1.0)
    adaptive_hangover = adaptive_base_ms + adaptive_max_extra_ms * gate
    adaptive_cutoffs = blocks > adaptive_hangover

    # Fluent turn-end latency check (when p_cont = 0.05, s_disf = 0.0)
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
    """Compute acoustic triangular Vowel Space Area (VSA, Hz^2) and Formant Centralization Ratio (FCR).

    Corner vowels /a/, /i/, /u/ define the (F1, F2) articulatory working space.
    In dysarthria, vowels centralize toward neutral schwa, shrinking VSA and elevating FCR.
    """
    vals = (f1_a, f2_a, f1_i, f2_i, f1_u, f2_u)
    if any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError("all formant frequencies must be finite and positive")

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
    """Audit fixed 30 s encoder window overflow for slowed dysarthric / stuttered speech."""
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
    """Extract interpretable acoustic biomarkers separating impulsive dry cough vs tonal wheeze."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < 256:
        raise ValueError("signal must be 1D with length >= 256")
    x_zm = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x_zm ** 2))) + 1e-12
    peak = float(np.max(np.abs(x_zm))) + 1e-12
    crest_factor = peak / rms
    kurtosis_excess = float(np.mean((x_zm / rms) ** 4) - 3.0)

    win = np.hanning(x_zm.size)
    spec = np.abs(np.fft.rfft(x_zm * win)) ** 2 + 1e-18
    freqs = np.fft.rfftfreq(x_zm.size, d=1.0 / sample_rate)
    # Focus on audible clinical band [100, 4000] Hz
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
    """Reproduce the Coppock et al. (2024) clinical audio shortcut-learning confounding trap.

    Each recording carries:
    - 4 weak physiological biomarker dimensions (true mean shift = bio_effect)
    - 4 strong recording-device / ambient-SNR dimensions (mean shift = device_shift by hardware)

    When training/validation splits correlate disease with device (confound_prob = 0.85),
    a naive classifier scores spurious high AUC (>0.88) on random splits by memorizing device
    signatures, then collapses on device-disjoint / balanced test cohorts. Residualizing out
    the device subspace restores calibrated biomarker generalization.
    """
    if not (0.5 <= confound_prob <= 0.99):
        raise ValueError("confound_prob must be in [0.5, 0.99]")
    rng = np.random.default_rng(seed)

    def _sample_cohort(n: int, p_dev_given_pos: float, p_dev_given_neg: float):
        y = np.zeros(n, dtype=np.int64)
        y[n // 2 :] = 1
        dev = np.zeros(n, dtype=np.int64)
        for idx in range(n):
            p_d = p_dev_given_pos if y[idx] == 1 else p_dev_given_neg
            dev[idx] = 1 if rng.random() < p_d else 0
        # 4 true physiological dims + 4 hardware/SNR confounder dims
        bio_dir = np.array([1.0, 0.7, -0.5, 0.4], dtype=np.float64)
        bio_dir /= np.linalg.norm(bio_dir)
        dev_dir = np.array([1.0, -0.8, 0.6, -0.5], dtype=np.float64)
        dev_dir /= np.linalg.norm(dev_dir)

        z_bio = rng.standard_normal((n, 4)) + ((2 * y - 1)[:, None] * (0.5 * bio_effect)) * bio_dir[None, :]
        z_dev = rng.standard_normal((n, 4)) + ((2 * dev - 1)[:, None] * (0.5 * device_shift)) * dev_dir[None, :]
        # Mix both subspaces via an orthogonal rotation so naive classifiers cannot trivially tell axes apart
        x = np.concatenate([z_bio, z_dev], axis=1)
        return x, y, dev

    # Confounded training set & confounded random test split (same device-disease bias)
    x_tr, y_tr, d_tr = _sample_cohort(n_train, confound_prob, 1.0 - confound_prob)
    x_te_conf, y_te_conf, _ = _sample_cohort(n_test, confound_prob, 1.0 - confound_prob)
    # De-confounded balanced test split (device independent of disease: 0.5 / 0.5)
    x_te_bal, y_te_bal, d_te_bal = _sample_cohort(n_test, 0.5, 0.5)
    # Device-inverted hospital shift (new hospital uses opposite microphone hardware!)
    x_te_inv, y_te_inv, _ = _sample_cohort(n_test, 1.0 - confound_prob, confound_prob)

    def _fit_ridge_clf(x_mat: np.ndarray, y_vec: np.ndarray) -> tuple[np.ndarray, float]:
        y_pm = 2.0 * y_vec - 1.0
        mu = np.mean(x_mat, axis=0)
        xc = x_mat - mu
        d_dim = xc.shape[1]
        w = np.linalg.solve(xc.T @ xc + ridge_lambda * np.eye(d_dim), xc.T @ y_pm)
        return w, float(np.dot(mu, w))

    # 1. Naive classifier trained on confounded data
    w_naive, b_naive = _fit_ridge_clf(x_tr, y_tr)
    auc_conf_random = roc_auc_exact(y_te_conf, x_te_conf @ w_naive - b_naive)["auc"]
    auc_deconf_balanced = roc_auc_exact(y_te_bal, x_te_bal @ w_naive - b_naive)["auc"]
    auc_device_inverted = roc_auc_exact(y_te_inv, x_te_inv @ w_naive - b_naive)["auc"]

    # Audit how strongly naive classifier scores leak device identity on balanced test set
    auc_device_leakage = roc_auc_exact(d_te_bal, x_te_bal @ w_naive - b_naive)["auc"]

    # 2. De-confounded classifier: project out estimated device-shift axis (group-mean residualization)
    mu_d1 = np.mean(x_tr[d_tr == 1], axis=0)
    mu_d0 = np.mean(x_tr[d_tr == 0], axis=0)
    v_dev_est = mu_d1 - mu_d0
    # More accurate: orthogonalize against device vector estimated within each class!
    v_within = 0.5 * (
        (np.mean(x_tr[(d_tr == 1) & (y_tr == 1)], axis=0) - np.mean(x_tr[(d_tr == 0) & (y_tr == 1)], axis=0))
        + (np.mean(x_tr[(d_tr == 1) & (y_tr == 0)], axis=0) - np.mean(x_tr[(d_tr == 0) & (y_tr == 0)], axis=0))
    )
    u_dev = v_within / (np.linalg.norm(v_within) + 1e-12)
    proj_orth = np.eye(x_tr.shape[1]) - np.outer(u_dev, u_dev)

    w_deconf, b_deconf = _fit_ridge_clf(x_tr @ proj_orth, y_tr)
    auc_deconf_proj_balanced = roc_auc_exact(y_te_bal, (x_te_bal @ proj_orth) @ w_deconf - b_deconf)["auc"]
    auc_deconf_proj_inverted = roc_auc_exact(y_te_inv, (x_te_inv @ proj_orth) @ w_deconf - b_deconf)["auc"]

    return {
        "naive_spurious_auc_random_split": auc_conf_random,
        "naive_auc_balanced_deconfounded": auc_deconf_balanced,
        "naive_auc_device_inverted_site": auc_device_inverted,
        "naive_device_leakage_auc": auc_device_leakage,
        "deconfounded_auc_balanced": auc_deconf_proj_balanced,
        "deconfounded_auc_device_inverted": auc_deconf_proj_inverted,
        "spurious_inflation_gap": auc_conf_random - auc_deconf_balanced,
    }


# ===========================================================================
# Axis 3: Neuro / Silent Speech (80 ms ECoG) & Articulatory Kinematics (SPARC/Sylber)
# ===========================================================================

def ecog_streaming_latency_budget(
    increment_ms: float = 80.0,
    encoder_ms: float = 28.0,
    transducer_ms: float = 22.0,
    vocoder_ms: float = 45.0,
    playback_buf_ms: float = 35.0,
    utterance_dur_ms: float = 3500.0,
    hearing_aid_wall_ms: float = 5.0,
) -> dict[str, float | bool]:
    """Compare 80 ms causal streaming ECoG brain-to-voice latency vs utterance-level batching."""
    vals = (increment_ms, encoder_ms, transducer_ms, vocoder_ms, playback_buf_ms, utterance_dur_ms)
    if any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError("all latency components must be finite and positive")

    streaming_onset_ms = increment_ms + encoder_ms + transducer_ms + vocoder_ms + playback_buf_ms
    utterance_batch_ms = utterance_dur_ms + encoder_ms + transducer_ms + vocoder_ms + playback_buf_ms
    compute_step_ms = encoder_ms + transducer_ms + vocoder_ms
    rtf_causal = compute_step_ms / increment_ms

    return {
        "streaming_onset_ms": float(streaming_onset_ms),
        "utterance_batch_ms": float(utterance_batch_ms),
        "latency_reduction_ratio": float(utterance_batch_ms / streaming_onset_ms),
        "causal_step_rtf": float(rtf_causal),
        "sub_1s_streaming": bool(streaming_onset_ms < 1000.0),
        "exceeds_hearing_aid_wall_ratio": float(streaming_onset_ms / hearing_aid_wall_ms),
    }


def articulatory_inverse_mapping(
    y_obs: np.ndarray,
    forward_matrix: np.ndarray,
    lambda_kin: float = 0.5,
) -> dict[str, np.ndarray | float]:
    """Exact Tikhonov-smooth Acoustic-to-Articulatory Inversion (AAI) solver (SPARC prior).

    Minimizes over trajectory U of shape (T, M):
        sum_t ||A u_t - y_t||_2^2 + lambda_kin * sum_{t=1}^{T-2} ||u_{t+1} - 2 u_t + u_{t-1}||_2^2

    Solved exactly in O(T^2 M + T M^3) via symmetric eigendecomposition of the temporal
    second-difference smoothness operator L = D_2^T D_2.
    """
    y = np.asarray(y_obs, dtype=np.float64)
    a_mat = np.asarray(forward_matrix, dtype=np.float64)
    if y.ndim != 2 or a_mat.ndim != 2 or y.shape[1] != a_mat.shape[0]:
        raise ValueError("y_obs (T, D) and forward_matrix (D, M) shapes incompatible")
    if lambda_kin < 0.0 or not math.isfinite(lambda_kin):
        raise ValueError("lambda_kin must be finite and >= 0")

    t_steps = y.shape[0]
    m_art = a_mat.shape[1]
    if t_steps < 3:
        raise ValueError("require at least T >= 3 frames for second-difference kinematics")

    # Build temporal second-difference matrix D_2 of shape (T-2, T)
    d2 = np.zeros((t_steps - 2, t_steps), dtype=np.float64)
    idx = np.arange(t_steps - 2)
    d2[idx, idx] = 1.0
    d2[idx, idx + 1] = -2.0
    d2[idx, idx + 2] = 1.0
    lap = d2.T @ d2  # Symmetric PSD (T, T)

    # Eigendecompose lap = Q diag(eig) Q^T
    eigvals, q_mat = np.linalg.eigh(lap)
    eigvals = np.maximum(eigvals, 0.0)

    # Transform RHS B = Y A into temporal eigenbasis: B_tilde = Q^T (Y A)
    ata = a_mat.T @ a_mat  # (M, M)
    rhs_tilde = q_mat.T @ (y @ a_mat)  # (T, M)
    u_tilde = np.empty((t_steps, m_art), dtype=np.float64)
    eye_m = np.eye(m_art, dtype=np.float64)
    eps_num = 1e-12
    for t_i in range(t_steps):
        mat_i = ata + (lambda_kin * eigvals[t_i] + eps_num) * eye_m
        u_tilde[t_i] = np.linalg.solve(mat_i, rhs_tilde[t_i])

    u_hat = q_mat @ u_tilde

    # Compute exact first-order optimality residual ||(U A^T - Y) A + lambda_kin L U||_F
    grad_residual = (u_hat @ a_mat.T - y) @ a_mat + lambda_kin * (lap @ u_hat)
    data_loss = float(np.sum((u_hat @ a_mat.T - y) ** 2))
    smooth_loss = float(np.sum((d2 @ u_hat) ** 2))

    return {
        "u_hat": u_hat,
        "data_loss": data_loss,
        "smoothness_energy": smooth_loss,
        "total_objective": data_loss + lambda_kin * smooth_loss,
        "kkt_grad_norm": float(np.linalg.norm(grad_residual)),
    }


def articulatory_rate_comparison(duration_s: float = 60.0) -> dict[str, dict[str, float]]:
    """Compare sequence length and bitrate across PCM, SSL, SPARC (50 Hz), Mimi, and Sylber 2.0."""
    if duration_s <= 0.0 or not math.isfinite(duration_s):
        raise ValueError("duration_s must be positive")
    specs = {
        "pcm_16khz_16bit": {"frame_rate_hz": 16000.0, "bps": 256000.0, "tokens_or_frames": duration_s * 16000.0},
        "log_mel_100hz": {"frame_rate_hz": 100.0, "bps": 100.0 * 80 * 16.0, "tokens_or_frames": duration_s * 100.0},
        "ssl_hubert_50hz": {"frame_rate_hz": 50.0, "bps": 50.0 * 9.0, "tokens_or_frames": duration_s * 50.0},
        # SPARC: 12-14 EMA channels + 3 source tracks @ 50 Hz (continuous ~5-15 Hz band-limited)
        "sparc_50hz_14ch": {"frame_rate_hz": 50.0, "bps": 50.0 * 17 * 8.0, "tokens_or_frames": duration_s * 50.0},
        # Mimi default 8 codebooks @ 12.5 Hz (1.10 kbps)
        "mimi_12p5hz_8cb": {"frame_rate_hz": 12.5, "bps": 1100.0, "tokens_or_frames": duration_s * 12.5},
        # Sylber 2.0: ~4.5 Hz syllabic articulatory coding (~10-12 bit effective syllabic units)
        "sylber2_4p5hz_syllabic": {"frame_rate_hz": 4.5, "bps": 4.5 * 12.0, "tokens_or_frames": duration_s * 4.5},
    }
    return specs


# ===========================================================================
# Axis 4: Bioacoustics (Mel Coarsening, Aliasing, Perch 2.0) & Industrial DCASE
# ===========================================================================

def htk_hz_to_mel(freq_hz: np.ndarray | float) -> np.ndarray:
    """Standard HTK Mel scale m(f) = 2595 log10(1 + f / 700)."""
    f = np.asarray(freq_hz, dtype=np.float64)
    if np.any(f < 0.0) or not np.all(np.isfinite(f)):
        raise ValueError("freq_hz must be finite and >= 0")
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_local_bandwidth_hz(
    freq_hz: np.ndarray | float,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    """Analytical local frequency width (Hz per Mel bin) df/dm * delta_m for an HTK Mel bank."""
    if n_mels < 2 or f_max <= f_min or f_min < 0.0:
        raise ValueError("invalid Mel bank parameters")
    f = np.asarray(freq_hz, dtype=np.float64)
    if np.any(f < 0.0) or not np.all(np.isfinite(f)):
        raise ValueError("freq_hz must be finite and >= 0")
    delta_m = float((htk_hz_to_mel(f_max) - htk_hz_to_mel(f_min)) / (n_mels + 1))
    return (math.log(10.0) / 2595.0) * (700.0 + f) * delta_m


def nyquist_foldover_hz(freq_hz: float, sample_rate_hz: float) -> float:
    """Exact aliased frequency f_alias = |f - f_s * round(f / f_s)| in [0, f_s / 2]."""
    if freq_hz < 0.0 or sample_rate_hz <= 0.0 or not (math.isfinite(freq_hz) and math.isfinite(sample_rate_hz)):
        raise ValueError("freq_hz >= 0 and sample_rate_hz > 0 must be finite")
    return float(abs(freq_hz - sample_rate_hz * round(freq_hz / sample_rate_hz)))


def perch_prototype_transfer_sim(
    n_seen_species: int = 48,
    n_unseen_taxa: int = 6,
    embed_dim: int = 16,
    coarse_rank: int = 2,
    shots_per_class: int = 5,
    n_query_per_class: int = 25,
    seed: int = 1812,
) -> dict[str, float | int]:
    """Simulate 'The Bittern Lesson' (Perch 2.0, arXiv:2508.04665 / 2512.03219).

    Compares few-shot prototype transfer to unseen out-of-distribution marine taxa using:
    - Fine-grained multi-species supervised backbone (spans all acoustic dimensions cleanly)
    - Coarse binary/broad-class backbone (collapses unused acoustic dimensions into low rank)
    """
    rng = np.random.default_rng(seed)

    # Ground-truth acoustic prototypes of unseen marine taxa spread isotropically in R^{embed_dim}
    raw_proto = rng.standard_normal((n_unseen_taxa, embed_dim))
    marine_protos = raw_proto / (np.linalg.norm(raw_proto, axis=1, keepdims=True) + 1e-12) * 2.2

    # Fine-grained multi-species supervision preserves near-orthogonal full-rank projection
    q_fine, _ = np.linalg.qr(rng.standard_normal((embed_dim, embed_dim)))
    # Effective rank metric (Shannon spectral entropy / participation ratio)
    sv_fine = np.ones(embed_dim, dtype=np.float64) * (1.0 - 0.15 / math.sqrt(n_seen_species))

    # Coarse broad-class training preserves only `coarse_rank` directions, attenuating the rest
    sv_coarse = np.full(embed_dim, 0.08, dtype=np.float64)
    sv_coarse[:coarse_rank] = 1.0
    proj_fine = q_fine @ np.diag(sv_fine) @ q_fine.T
    proj_coarse = q_fine @ np.diag(sv_coarse) @ q_fine.T

    def _eval_few_shot(proj: np.ndarray, noise_std: float = 0.45) -> float:
        support_means = np.zeros((n_unseen_taxa, embed_dim), dtype=np.float64)
        q_feats = []
        q_labels = []
        for c_idx in range(n_unseen_taxa):
            sup_raw = marine_protos[c_idx][None, :] + rng.normal(0.0, noise_std, size=(shots_per_class, embed_dim))
            sup_emb = sup_raw @ proj.T + rng.normal(0.0, 0.08, size=(shots_per_class, embed_dim))
            support_means[c_idx] = np.mean(sup_emb, axis=0)

            qry_raw = marine_protos[c_idx][None, :] + rng.normal(0.0, noise_std, size=(n_query_per_class, embed_dim))
            qry_emb = qry_raw @ proj.T + rng.normal(0.0, 0.08, size=(n_query_per_class, embed_dim))
            q_feats.append(qry_emb)
            q_labels.extend([c_idx] * n_query_per_class)

        q_mat = np.concatenate(q_feats, axis=0)
        y_q = np.asarray(q_labels, dtype=np.int64)
        # Cosine nearest-prototype classifier
        qn = q_mat / (np.linalg.norm(q_mat, axis=1, keepdims=True) + 1e-12)
        pn = support_means / (np.linalg.norm(support_means, axis=1, keepdims=True) + 1e-12)
        preds = np.argmax(qn @ pn.T, axis=1)
        return float(np.mean(preds == y_q))

    acc_fine = _eval_few_shot(proj_fine)
    acc_coarse = _eval_few_shot(proj_coarse)

    # Participation ratio effective rank: (sum s_i^2)^2 / sum s_i^4
    erank_fine = float((np.sum(sv_fine ** 2) ** 2) / np.sum(sv_fine ** 4))
    erank_coarse = float((np.sum(sv_coarse ** 2) ** 2) / np.sum(sv_coarse ** 4))

    return {
        "n_seen_species": int(n_seen_species),
        "n_unseen_taxa": int(n_unseen_taxa),
        "fine_grained_effective_rank": erank_fine,
        "coarse_effective_rank": erank_coarse,
        "fine_grained_unseen_acc": acc_fine,
        "coarse_unseen_acc": acc_coarse,
        "transfer_gain_pp": 100.0 * (acc_fine - acc_coarse),
    }


def bearing_bpfo_hz(
    n_balls: int,
    shaft_hz: float,
    ball_diam_mm: float,
    pitch_diam_mm: float,
    contact_angle_deg: float = 0.0,
) -> float:
    """Ball Pass Frequency Outer-race (BPFO) kinematic formula in Hz."""
    if n_balls < 3 or shaft_hz <= 0.0 or ball_diam_mm <= 0.0 or pitch_diam_mm <= ball_diam_mm:
        raise ValueError("invalid bearing geometry parameters")
    phi = math.radians(contact_angle_deg)
    return 0.5 * n_balls * shaft_hz * (1.0 - (ball_diam_mm / pitch_diam_mm) * math.cos(phi))


def synthesize_bearing_signal(
    n_samples: int,
    sample_rate: int = 16000,
    *,
    shaft_hz: float = 30.0,
    bpfo_hz: float = 107.325,
    resonance_hz: float = 3400.0,
    fault_severity: float = 0.0,
    seed: int = 1813,
) -> np.ndarray:
    """Synthesize healthy (fault_severity=0) or outer-race faulty rolling-bearing audio."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate

    # Healthy rotating shaft harmonics + smooth broadband mechanical floor
    base = (
        0.24 * np.sin(2.0 * math.pi * shaft_hz * t)
        + 0.14 * np.sin(2.0 * math.pi * 2.0 * shaft_hz * t + 0.4)
        + 0.08 * np.sin(2.0 * math.pi * 3.0 * shaft_hz * t + 1.1)
        + 0.06 * np.sin(2.0 * math.pi * 420.0 * t + 0.7)
        + 0.065 * rng.standard_normal(n_samples)
    )
    if fault_severity <= 0.0:
        return base

    # Faulty bearing: periodic impulsive impacts at 1/bpfo_hz exciting high-freq housing resonance
    sig = base.copy()
    period_s = 1.0 / bpfo_hz
    imp_len = int(round(0.008 * sample_rate))  # 8 ms damped ring-down per strike
    t_imp = np.arange(imp_len, dtype=np.float64) / sample_rate
    decay = np.exp(-t_imp / 0.0014)
    # Multi-harmonic resonant carrier excited by each ball strike
    strike_wave = decay * (
        np.sin(2.0 * math.pi * resonance_hz * t_imp)
        + 0.45 * np.sin(2.0 * math.pi * (resonance_hz + 850.0) * t_imp + 0.5)
    )

    k = 0
    while True:
        # Slight realistic ball-slip jitter (+/- 0.25 ms)
        t0 = k * period_s + rng.normal(0.0, 0.00018)
        s0 = int(round(t0 * sample_rate))
        if s0 >= n_samples:
            break
        if s0 >= 0:
            s1 = min(n_samples, s0 + imp_len)
            amp = fault_severity * (0.85 + 0.30 * rng.random())
            sig[s0:s1] += amp * strike_wave[: s1 - s0]
        k += 1
    return sig


def envelope_spectrum_bpfo_probe(
    signal: np.ndarray,
    sample_rate: int = 16000,
    bpfo_hz: float = 107.325,
    band_low_hz: float = 2000.0,
    band_high_hz: float = 6500.0,
) -> dict[str, float]:
    """Pure-NumPy bandpass Hilbert analytic envelope spectrum detector for bearing BPFO."""
    x = np.asarray(signal, dtype=np.float64)
    n = x.size
    if x.ndim != 1 or n < 512:
        raise ValueError("signal must be 1D with length >= 512")

    # Analytic signal restricted to structural resonance band [band_low_hz, band_high_hz]
    spec_full = np.fft.fft(x)
    freqs_full = np.fft.fftfreq(n, d=1.0 / sample_rate)
    analytic_mask = np.zeros(n, dtype=np.float64)
    pos_band = (freqs_full >= band_low_hz) & (freqs_full <= band_high_hz)
    analytic_mask[pos_band] = 2.0
    analytic_sig = np.fft.ifft(spec_full * analytic_mask)
    env = np.abs(analytic_sig)
    env -= float(np.mean(env))

    # Envelope magnitude spectrum
    env_win = env * np.hanning(n)
    env_pow = np.abs(np.fft.rfft(env_win)) ** 2 + 1e-18
    env_freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    # Measure SNR around 1x BPFO and 2x BPFO relative to local median [40, 400] Hz
    search_mask = (env_freqs >= 40.0) & (env_freqs <= 400.0)
    if np.any(search_mask):
        floor_med = float(np.median(env_pow[search_mask])) + 1e-18
    else:
        floor_med = float(np.median(env_pow[1:] if env_pow.size > 1 else env_pow)) + 1e-18

    df_hz = sample_rate / float(n)

    def _peak_around(target_hz: float, tol_hz: float = 4.0) -> tuple[float, float]:
        eff_tol = max(tol_hz, 0.5 * df_hz + 1e-9)
        m = np.abs(env_freqs - target_hz) <= eff_tol
        if not np.any(m):
            nearest = int(np.argmin(np.abs(env_freqs - target_hz)))
            peak_val = float(env_pow[nearest])
            peak_f = float(env_freqs[nearest])
            return peak_f, float(10.0 * np.log10(peak_val / floor_med))
        idx_local = int(np.argmax(env_pow[m]))
        peak_val = float(env_pow[m][idx_local])
        peak_f = float(env_freqs[m][idx_local])
        return peak_f, float(10.0 * np.log10(peak_val / floor_med))

    f1_est, snr1_db = _peak_around(bpfo_hz)
    _, snr2_db = _peak_around(2.0 * bpfo_hz)

    x_zm = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x_zm ** 2))) + 1e-12
    kurt = float(np.mean((x_zm / rms) ** 4) - 3.0)

    return {
        "detected_bpfo_hz": f1_est,
        "bpfo_1x_snr_db": snr1_db,
        "bpfo_2x_snr_db": snr2_db,
        "waveform_excess_kurtosis": kurt,
    }


def dcase_domain_shift_anomaly_eval(
    n_src_train: int = 240,
    n_tgt_adapt: int = 16,
    n_test_per_class: int = 100,
    dim: int = 12,
    ae_rank: int = 4,
    domain_shift_norm: float = 3.4,
    fault_shift_norm: float = 1.65,
    reg_eps: float = 0.05,
    seed: int = 1814,
) -> dict[str, float]:
    """DCASE Task 2 First-Shot UASD benchmark under machine domain shift + dual-mic noise awareness.

    Evaluates regularized Mahalanobis distance and PCA-autoencoder reconstruction error on:
    1. Source-domain normal vs fault
    2. Target-domain shifted normal vs fault (unadapted -> domain shift inflates normal scores!)
    3. Target-domain shifted normal vs fault WITH few-shot target-normal adaptation
    4. DCASE 2026 two-channel near-field/far-field noise-aware ambient subspace cancellation
    """
    if dim < 4:
        raise ValueError("dim must be >= 4")
    ae_rank_eff = max(1, min(ae_rank, dim - 1))
    rng = np.random.default_rng(seed)

    # Correlated normal operating covariance (anisotropic acoustic embedding)
    q_basis, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    base_eigs = np.array([1.8, 1.4, 1.1, 0.9, 0.35, 0.30, 0.25, 0.22, 0.18, 0.16, 0.14, 0.12], dtype=np.float64)
    if dim == 12:
        eig_norm = base_eigs
        idx_dom = (2, 5)
        idx_fault = (8, 10)
        idx_amb = (6, 9)
    else:
        if dim < base_eigs.size:
            eig_norm = np.geomspace(1.8, 0.12, dim)
        else:
            extra = np.geomspace(0.11, 0.05, dim - base_eigs.size)
            eig_norm = np.concatenate([base_eigs, extra])
        idx_dom = (min(1, dim - 1), min(dim // 2, dim - 1))
        idx_fault = (max(dim - 2, 0), dim - 1)
        idx_amb = (min(max(dim // 2, 1), dim - 1), max(dim - 3, 0))
    cov_true = q_basis @ np.diag(eig_norm ** 2) @ q_basis.T
    chol = q_basis @ np.diag(eig_norm)

    # Domain shift vector lies mostly in high-variance operating subspace + moderate off-subspace;
    # Fault vector lies predominantly in low-variance orthogonal structural-fault subspace!
    u_dom = q_basis[:, idx_dom[0]] * 0.55 + q_basis[:, idx_dom[1]] * 0.835
    u_dom /= np.linalg.norm(u_dom)
    delta_dom = domain_shift_norm * u_dom

    u_fault = q_basis[:, idx_fault[0]] * 0.72 + q_basis[:, idx_fault[1]] * 0.694
    u_fault /= np.linalg.norm(u_fault)
    delta_fault = fault_shift_norm * u_fault

    # Ambient factory noise vector for DCASE 2026 dual-mic test (observed via far-field mic)
    u_amb = q_basis[:, idx_amb[0]] * 0.80 + q_basis[:, idx_amb[1]] * 0.60
    u_amb /= np.linalg.norm(u_amb)

    mu_src_true = np.zeros(dim, dtype=np.float64)
    mu_tgt_true = delta_dom

    x_src_train = mu_src_true + rng.standard_normal((n_src_train, dim)) @ chol.T
    x_tgt_adapt = mu_tgt_true + rng.standard_normal((n_tgt_adapt, dim)) @ chol.T

    # Source-domain test set
    x_src_norm = mu_src_true + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    x_src_anom = mu_src_true + delta_fault + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    y_test = np.r_[np.zeros(n_test_per_class, dtype=np.int64), np.ones(n_test_per_class, dtype=np.int64)]
    x_src_test = np.vstack([x_src_norm, x_src_anom])

    # Target-domain test set (machine load/RPM shifted by delta_dom)
    x_tgt_norm = mu_tgt_true + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    x_tgt_anom = mu_tgt_true + delta_fault + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    x_tgt_test = np.vstack([x_tgt_norm, x_tgt_anom])

    # Fit source Mahalanobis model
    mu_src = np.mean(x_src_train, axis=0)
    xc_src = x_src_train - mu_src
    cov_src = (xc_src.T @ xc_src) / max(n_src_train - 1, 1) + reg_eps * np.eye(dim)
    inv_cov_src = np.linalg.inv(cov_src)

    def _mahal(x_mat: np.ndarray, mu: np.ndarray, inv_c: np.ndarray) -> np.ndarray:
        diff = x_mat - mu[None, :]
        return np.sum((diff @ inv_c) * diff, axis=1)

    # Fit linear PCA autoencoder (rank = ae_rank_eff) on source normal data
    _, _, vt_src = np.linalg.svd(xc_src, full_matrices=False)
    basis_ae = vt_src[:ae_rank_eff].T  # (dim, ae_rank_eff)

    def _ae_recon_err(x_mat: np.ndarray, mu: np.ndarray) -> np.ndarray:
        diff = x_mat - mu[None, :]
        recon = (diff @ basis_ae) @ basis_ae.T
        return np.sum((diff - recon) ** 2, axis=1)

    # 1. Source domain performance (Mahalanobis & AE)
    m_src_scores = _mahal(x_src_test, mu_src, inv_cov_src)
    ae_src_scores = _ae_recon_err(x_src_test, mu_src)
    res_src_m = roc_auc_exact(y_test, m_src_scores, max_fpr=0.1)
    res_src_ae = roc_auc_exact(y_test, ae_src_scores, max_fpr=0.1)

    # 2. Target domain under unadapted source model (mixed source+target scoring scenario)
    # Standard DCASE mixed-domain test evaluates normal+anomaly pooled across source+target OR target shift
    # Also compute exact Mahalanobis inflation on target normals vs source normals!
    m_tgt_unadapt_scores = _mahal(x_tgt_test, mu_src, inv_cov_src)
    ae_tgt_unadapt_scores = _ae_recon_err(x_tgt_test, mu_src)
    # Mixed source+target pool (critical DCASE reality: one shared threshold for both domains!)
    x_mixed_test = np.vstack([x_src_norm, x_tgt_norm, x_src_anom, x_tgt_anom])
    y_mixed_test = np.r_[np.zeros(2 * n_test_per_class, dtype=np.int64), np.ones(2 * n_test_per_class, dtype=np.int64)]
    m_mixed_unadapt = _mahal(x_mixed_test, mu_src, inv_cov_src)
    ae_mixed_unadapt = _ae_recon_err(x_mixed_test, mu_src)
    res_mixed_m_unadapt = roc_auc_exact(y_mixed_test, m_mixed_unadapt, max_fpr=0.1)
    res_mixed_ae_unadapt = roc_auc_exact(y_mixed_test, ae_mixed_unadapt, max_fpr=0.1)

    # Analytical domain-shift inflation penalty delta^T Sigma^{-1} delta
    analytic_inflation = float(delta_dom @ inv_cov_src @ delta_dom)
    empirical_inflation = float(
        np.mean(_mahal(x_tgt_norm, mu_src, inv_cov_src)) - np.mean(_mahal(x_src_norm, mu_src, inv_cov_src))
    )

    # 3. Target-adapted minimum-distance Mahalanobis (dual-center source + few-shot target mean)
    mu_tgt = np.mean(x_tgt_adapt, axis=0)
    m_mixed_adapt = np.minimum(
        _mahal(x_mixed_test, mu_src, inv_cov_src),
        _mahal(x_mixed_test, mu_tgt, inv_cov_src),
    )
    ae_mixed_adapt = np.minimum(
        _ae_recon_err(x_mixed_test, mu_src),
        _ae_recon_err(x_mixed_test, mu_tgt),
    )
    res_mixed_m_adapt = roc_auc_exact(y_mixed_test, m_mixed_adapt, max_fpr=0.1)
    res_mixed_ae_adapt = roc_auc_exact(y_mixed_test, ae_mixed_adapt, max_fpr=0.1)

    # 4. DCASE 2026 Dual-Mic Noise-Aware evaluation: heavy ambient factory noise bursts
    amb_amp = rng.normal(0.0, 2.8, size=(x_src_test.shape[0], 1))
    x_near_noisy = x_src_test + amb_amp * u_amb[None, :]
    # Far-field reference microphone captures correlated ambient factory noise (with mild sensor noise)
    x_far_ref = amb_amp * u_amb[None, :] + rng.normal(0.0, 0.25, size=x_src_test.shape)
    res_single_mic_noisy = roc_auc_exact(y_test, _mahal(x_near_noisy, mu_src, inv_cov_src), max_fpr=0.1)
    # Noise-aware linear reference subtraction (adaptive Wiener gain along ambient axis)
    w_cancel = float(np.sum(x_near_noisy * x_far_ref) / (np.sum(x_far_ref ** 2) + 1e-12))
    x_dual_clean = x_near_noisy - w_cancel * x_far_ref
    res_dual_mic_clean = roc_auc_exact(y_test, _mahal(x_dual_clean, mu_src, inv_cov_src), max_fpr=0.1)

    return {
        "src_mahal_auc": res_src_m["auc"],
        "src_mahal_pauc01": res_src_m["pauc_mcclish"],
        "src_ae_auc": res_src_ae["auc"],
        "mixed_unadapt_mahal_auc": res_mixed_m_unadapt["auc"],
        "mixed_unadapt_mahal_pauc01": res_mixed_m_unadapt["pauc_mcclish"],
        "mixed_unadapt_ae_auc": res_mixed_ae_unadapt["auc"],
        "mixed_adapt_mahal_auc": res_mixed_m_adapt["auc"],
        "mixed_adapt_mahal_pauc01": res_mixed_m_adapt["pauc_mcclish"],
        "mixed_adapt_ae_auc": res_mixed_ae_adapt["auc"],
        "analytic_mahal_shift_inflation": analytic_inflation,
        "empirical_mahal_shift_inflation": empirical_inflation,
        "tgt_unadapt_mahal_auc": roc_auc_exact(y_test, m_tgt_unadapt_scores, max_fpr=0.1)["auc"],
        "tgt_unadapt_ae_auc": roc_auc_exact(y_test, ae_tgt_unadapt_scores, max_fpr=0.1)["auc"],
        "dcase26_single_mic_noisy_pauc01": res_single_mic_noisy["pauc_mcclish"],
        "dcase26_dual_mic_clean_pauc01": res_dual_mic_clean["pauc_mcclish"],
    }
