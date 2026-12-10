"""Chapter 19 core sub-module 1: Tonal languages (f_0 collapse, ToneUnit FSQ) & code-switching.

Textbook anchor: Chapter 19 §19.1 (Eq. 19-1 through Eq. 19-5), Experiments E19-01..E19-03
  - §19.1.3 Eq. (19-1)–(19-2): Speaker-normalized semitone f_0 projection and orthogonal
    [mean, slope, curvature] Chao 4-tone polynomial descriptors
  - §19.1.3 Eq. (19-3)–(19-4): Coarse semantic K-means tonal collapse vs. ToneUnit FSQ
    bounded scalar quantization and two-stage residual pitch VQ
  - §19.1.3 Eq. (19-5): BPE token fertility, Code-Mixing Index (CMI), and monolingual
    LID prior drift vs. Language Alignment Loss (LAL)

Epistemic classification:
  - [Exact Algorithm]: hz_to_semitones, semitones_to_hz, mandarin_four_tone_f0_contours,
    fsq_quantize_vector, _deterministic_kmeans, _descriptors_to_contour_st
  - [Mechanistic Toy]: simulate_tonal_quantization_collapse,
    code_switching_fertility_and_lid_drift

Global notation follows Appendix A (N1-N9): pitch f_0 (Hz), sample rate f_s, frame rate f_r.
Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "code_switching_fertility_and_lid_drift",
    "fsq_quantize_vector",
    "hz_to_semitones",
    "mandarin_four_tone_f0_contours",
    "semitones_to_hz",
    "simulate_tonal_quantization_collapse",
]


def hz_to_semitones(f0_hz: np.ndarray | float, f_ref_hz: float = 160.0) -> np.ndarray:
    """[Exact Algorithm] Convert f_0 (Hz) to speaker-normalized semitones relative to f_ref_hz.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-1), Experiment E19-01.
    Why log2 semitones: multiplicative male/female speaker pitch shifts cancel cleanly.
    """
    if f_ref_hz <= 0.0 or not math.isfinite(f_ref_hz):
        raise ValueError("f_ref_hz must be finite and positive")
    arr = np.asarray(f0_hz, dtype=np.float64)
    if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("f0_hz must be finite and strictly positive")
    return 12.0 * np.log2(arr / f_ref_hz)


def semitones_to_hz(semitones: np.ndarray | float, f_ref_hz: float = 160.0) -> np.ndarray:
    """[Exact Algorithm] Inverse of hz_to_semitones: recover f_0 (Hz) from relative semitones.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-1), Experiment E19-01.
    """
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
    """[Exact Algorithm] Canonical Mandarin 4-tone f_0 contours (Chao 55, 35, 214, 51).

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-1)–(19-2), Experiment E19-01 & Fig. 80.
    Defined directly in speaker-relative semitones so changing f_ref_hz across speakers
    leaves normalized contours and [mean, slope, curvature] descriptors strictly invariant.
    """
    if n_frames < 5:
        raise ValueError("n_frames must be >= 5")
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)  # (T,)
    uc = u - 0.5  # (T,) centered time in [-0.5, 0.5]

    contours_st = {
        "T1_55": np.full(n_frames, 7.0, dtype=np.float64),
        "T2_35": 1.5 + 5.5 * (u ** 1.15),
        "T3_214": -1.0 - 11.0 * u + 16.0 * (u ** 2),  # dips to -2.89 st near u=0.34, rises to +4.0 st
        "T4_51": 7.2 - 10.2 * (u ** 0.90),
    }

    # Eq. (19-2): orthogonal degree-2 polynomial basis on [-0.5, 0.5] decouples level, slope, and dip.
    p1 = uc  # (T,)
    p2 = uc ** 2 - float(np.mean(uc ** 2))  # (T,)

    result: dict[str, dict[str, np.ndarray | float]] = {}
    for name, st in contours_st.items():
        f0_hz = semitones_to_hz(st, f_ref_hz=f_ref_hz)  # (T,)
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
    """[Exact Algorithm] Finite Scalar Quantization (FSQ) onto uniform per-channel grids.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-4), Experiment E19-02.
    Guarantees bounded worst-case rounding error <= scale_d / (L_d - 1) on [-scale, scale]
    without any learnable codebook susceptible to dead-code collapse.
    """
    arr = np.asarray(x, dtype=np.float64)  # (N, D)
    if arr.ndim != 2 or arr.shape[1] != len(levels):
        raise ValueError("x must have shape (N, len(levels))")
    sc = np.asarray(scale, dtype=np.float64)
    if np.any(sc <= 0.0):
        raise ValueError("scale must be positive")

    lvl = np.asarray(levels, dtype=np.float64)  # (D,)
    if np.any(lvl < 2):
        raise ValueError("each FSQ level must be >= 2")

    # Eq. (19-4): clip to [-1, 1], quantize to L_d symmetric bins, and rescale back.
    z_norm = np.clip(arr / sc, -1.0, 1.0)  # (N, D)
    half_span = (lvl - 1.0) / 2.0  # (D,)
    int_bins = np.round((z_norm + 1.0) * half_span)  # (N, D)
    int_bins = np.clip(int_bins, 0.0, lvl - 1.0)
    z_hat = (int_bins / half_span) - 1.0  # (N, D)
    x_hat = z_hat * sc  # (N, D)

    strides = np.cumprod([1] + list(levels[:-1]))  # (D,)
    codes = np.sum(int_bins.astype(np.int64) * strides[None, :], axis=1)  # (N,)
    return x_hat, codes


def _deterministic_kmeans(
    features: np.ndarray,
    k: int,
    n_iters: int = 25,
    seed: int = 1802,
) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Pure-NumPy deterministic k-means with k-means++ seeding.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-3) (VQ distortion objective).
    """
    x = np.asarray(features, dtype=np.float64)  # (N, D)
    n_samples = x.shape[0]
    if k < 1 or k > n_samples:
        raise ValueError("k must satisfy 1 <= k <= n_samples")
    rng = np.random.default_rng(seed)

    centroids = np.empty((k, x.shape[1]), dtype=np.float64)  # (K, D)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = x[first_idx]
    for c_idx in range(1, k):
        dists = np.min(
            np.sum((x[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=2),
            axis=1,
        )  # (N,)
        total_d = float(np.sum(dists))
        if total_d <= 1e-15:
            centroids[c_idx] = x[int(rng.integers(0, n_samples))]
        else:
            probs = dists / total_d
            centroids[c_idx] = x[int(rng.choice(n_samples, p=probs))]

    labels = np.zeros(n_samples, dtype=np.int64)  # (N,)
    for _ in range(n_iters):
        d2 = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)  # (N, K)
        new_labels = np.argmin(d2, axis=1)  # (N,)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centroids[j] = np.mean(x[mask], axis=0)
    return centroids, labels


def _descriptors_to_contour_st(desc: np.ndarray, n_frames: int = 40) -> np.ndarray:
    """[Exact Algorithm] Reconstruct semitone f_0 contour (N, T) from [mean, slope, curv].

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-2).
    """
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)  # (T,)
    uc = u - 0.5
    p2 = uc ** 2 - float(np.mean(uc ** 2))
    return desc[:, 0:1] + desc[:, 1:2] * uc[None, :] + desc[:, 2:3] * p2[None, :]  # (N, T)


def simulate_tonal_quantization_collapse(
    n_per_tone: int = 30,
    f_ref_hz: float = 160.0,
    n_semantic_clusters: int = 4,
    pitch_weight_semantic: float = 0.05,
    fsq_levels: tuple[int, int, int] = (5, 5, 5),
    n_residual_codes: int = 16,
    seed: int = 1802,
) -> dict[str, float | int]:
    """[Mechanistic Toy] Compare Mandarin 4-tone preservation across 3 tokenization schemes.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-3)–(19-4), Experiment E19-02 & Fig. 80.
    1. Coarse English-centric semantic K-means (segmental variance overwhelms lexical pitch)
    2. ToneUnit-style FSQ pitch-supervised bottleneck (bounded scalar quantization)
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
            # High-variance segmental/speaker features (6D) independent of lexical tone.
            spk_cluster = int(rng.integers(0, 4))
            spk_offset = np.zeros(6, dtype=np.float64)
            spk_offset[spk_cluster % 6] = 4.2
            spk_offset[(spk_cluster + 2) % 6] = -3.8
            seg = spk_offset + rng.normal(0.0, 0.75, size=6)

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

    seg_arr = np.asarray(all_seg, dtype=np.float64)  # (N, 6)
    desc_arr = np.asarray(all_desc, dtype=np.float64)  # (N, 3)
    contours_true = np.asarray(all_contours, dtype=np.float64)  # (N, 40)
    y_true = np.asarray(all_labels, dtype=np.int64)  # (N,)

    desc_std = np.array([4.5, 8.0, 12.0], dtype=np.float64)
    desc_norm = desc_arr / desc_std[None, :]  # (N, 3)
    proto_norm = proto_desc / desc_std[None, :]  # (4, 3)

    def _classify_from_desc(rec_desc: np.ndarray) -> float:
        rec_n = rec_desc / desc_std[None, :]
        d2 = np.sum((rec_n[:, None, :] - proto_norm[None, :, :]) ** 2, axis=2)  # (N, 4)
        pred = np.argmin(d2, axis=1)
        return float(np.mean(pred == y_true))

    # Scheme 1: Coarse semantic K-means spends all centroids on segmental speaker clusters.
    sem_feats = np.concatenate([seg_arr, pitch_weight_semantic * desc_norm], axis=1)  # (N, 9)
    sem_centroids, sem_codes = _deterministic_kmeans(sem_feats, k=n_semantic_clusters, seed=seed)
    rec_desc_sem = (sem_centroids[sem_codes, 6:] / max(pitch_weight_semantic, 1e-9)) * desc_std[None, :]
    rec_contours_sem = _descriptors_to_contour_st(rec_desc_sem, n_frames=n_frames)  # (N, 40)
    sem_rmse_st = float(np.sqrt(np.mean((rec_contours_sem - contours_true) ** 2)))
    sem_acc = _classify_from_desc(rec_desc_sem)
    sem_var_retained = float(np.var(rec_contours_sem) / (np.var(contours_true) + 1e-12))

    # Scheme 2: ToneUnit FSQ pitch-supervised bottleneck prevents centroid averaging collapse.
    fsq_scale = np.array([9.0, 14.0, 20.0], dtype=np.float64)
    rec_desc_fsq, fsq_codes = fsq_quantize_vector(desc_arr, levels=fsq_levels, scale=fsq_scale)
    rec_contours_fsq = _descriptors_to_contour_st(rec_desc_fsq, n_frames=n_frames)  # (N, 40)
    fsq_rmse_st = float(np.sqrt(np.mean((rec_contours_fsq - contours_true) ** 2)))
    fsq_acc = _classify_from_desc(rec_desc_fsq)
    fsq_used_codes = int(np.unique(fsq_codes).size)

    # Scheme 3: Residual pitch VQ quantizes the f_0 residual left behind by semantic clustering.
    residual_desc = desc_arr - rec_desc_sem  # (N, 3)
    res_norm = residual_desc / desc_std[None, :]
    res_centroids, res_codes = _deterministic_kmeans(res_norm, k=n_residual_codes, seed=seed + 17)
    rec_desc_rvq = rec_desc_sem + res_centroids[res_codes] * desc_std[None, :]
    rec_contours_rvq = _descriptors_to_contour_st(rec_desc_rvq, n_frames=n_frames)  # (N, 40)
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
    """[Mechanistic Toy] BPE fertility mismatch, Code-Mixing Index (CMI) & LID prior drift.

    Textbook anchor: Ch 19 §19.1.3, Eq. (19-5), Experiment E19-03 & Fig. 80b.
    Demonstrates non-Latin BPE fertility inflation and how a monolingual matrix-language
    LID prior overrides cleaner acoustics unless mitigated by frame-level LAL.
    """
    duration_s = 4.0
    speech_tokens_12p5hz = duration_s * 12.5  # 50 tokens at f_r = 12.5 Hz
    fertility_table = {
        "english_mono": 1.25,
        "mandarin_mono": 1.75,
        "zh_en_codeswitch": 1.95,
        "low_resource_yoruba": 3.80,
    }
    # Eq. (19-5): audio-to-text token ratio rho_a/t = f_r / (r_w * Phi_L).
    audio_to_text_ratios = {
        lang: round(speech_tokens_12p5hz / (12.0 * fert), 4)
        for lang, fert in fertility_table.items()
    }

    # Eq. (19-5): Code-Mixing Index for "我们 明天 sync 一下 这个 PR 的 timeline" (5 ZH, 3 EN).
    n_zh, n_en = 5, 3
    n_tot = n_zh + n_en
    cmi_zh_en = 100.0 * (1.0 - max(n_zh, n_en) / float(n_tot))  # 37.5%
    cmi_mono = 100.0 * (1.0 - 8.0 / 8.0)  # 0.0%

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
