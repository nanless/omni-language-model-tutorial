"""Chapter 7 pure-NumPy core (Part 1): CLAP InfoNCE, SED/Tagging, SER Prosody & Audio-CoT Decay.

Every public kernel maps directly to numbered equations and sections in Chapter 7
(``chapters/07_audio-understanding-reasoning.md``):
  1. §7.1.1 Eq. (7-1)–(7-6): Symmetric batch-softmax CLAP InfoNCE loss, exact analytical
     gradients (including hyperspherical L2-normalization Jacobians), and zero-shot retrieval
     [Exact Algorithm].
  2. §7.1.2 & §7.2.3 Eq. (7-7): Clip-level Audio Tagging (mAP) vs. frame-level Sound Event
     Detection (SED), temporal ordering blindness (A->B vs B->A), and transient counting
     under temporal pooling [Exact Algorithm].
  3. §7.3.1–§7.3.3 Eq. (7-8)–(7-10): Speech Emotion Recognition (SER) acoustic prosody
     extraction (f0 mean/std/jitter, speaking-rate envelope, pause ratio, spectral centroid),
     confusion/UA/WA metrics [Exact Algorithm], cross-corpus z-normalization demo
     [Mechanistic Toy], and lexical-shortcut sarcasm conflict threshold [Exact Algorithm].
  4. §7.4.2–§7.4.3 Eq. (7-11)–(7-12): Audio-CoT acoustic-attention mass decay & Inverted
     Scaling phenomenological curves [Stylized Model], plus conceptual MGRD acoustic-grounding
     trace filtering [Exact Algorithm] (online RL optimization is deferred to Chapter 10).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from codes.chapters.ch00.core.math_foundations import stable_softmax, stft_1d
from codes.chapters.ch02.core.stft_mel import frame_rms_energy


# ---------------------------------------------------------------------------
# 1. Symmetric Batch-Softmax CLAP InfoNCE Loss, Analytical Gradients & Zero-Shot
# ---------------------------------------------------------------------------

def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Normalize vectors along ``axis`` to unit L2 norm; return ``(unit_x, norms)``.

    Implements Ch 7 §7.1.1 Eq. (7-2) unit-hypersphere projection.
    Epistemic badge: [Exact Algorithm].
    """
    arr = np.asarray(x, dtype=np.float64)  # (..., D)
    if not np.all(np.isfinite(arr)):
        raise ValueError("input array must be finite")
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)  # (..., 1)
    # Clamp denominator with eps so near-zero embeddings never divide by zero.
    safe_norms = np.maximum(norms, eps)
    return arr / safe_norms, norms  # (..., D), (..., 1)


def clap_similarity_matrix(
    audio_emb: np.ndarray,
    text_emb: np.ndarray,
    temperature: float = 0.07,
) -> dict[str, np.ndarray]:
    """Compute cosine similarity matrix S and temperature-scaled logits L = S / T_temp.

    Implements Ch 7 §7.1.1 Eq. (7-2).
    Epistemic badge: [Exact Algorithm].
    """
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and strictly positive")
    a = np.asarray(audio_emb, dtype=np.float64)  # (B_a, D)
    t = np.asarray(text_emb, dtype=np.float64)  # (B_t, D)
    if a.ndim != 2 or t.ndim != 2 or a.shape[1] != t.shape[1]:
        raise ValueError("audio_emb and text_emb must be 2D arrays with matching embedding dim")
    a_hat, a_norm = l2_normalize(a, axis=1)  # (B_a, D), (B_a, 1)
    t_hat, t_norm = l2_normalize(t, axis=1)  # (B_t, D), (B_t, 1)
    # Dot product of unit vectors equals exact pairwise cosine similarity in [-1, 1].
    sim = a_hat @ t_hat.T  # (B_a, B_t)
    logits = sim / temperature  # (B_a, B_t)
    return {
        "a_hat": a_hat,
        "t_hat": t_hat,
        "a_norm": a_norm,
        "t_norm": t_norm,
        "similarity": sim,
        "logits": logits,
    }


def clap_infonce_loss_and_grad(
    audio_emb: np.ndarray,
    text_emb: np.ndarray,
    temperature: float = 0.07,
) -> dict[str, object]:
    """Exact symmetric batch-softmax CLAP InfoNCE loss and analytical gradients.

    Implements Ch 7 §7.1.1 Eq. (7-1)–(7-5).
    Epistemic badge: [Exact Algorithm].

    Given batch size B and paired embeddings (audio_emb[i], text_emb[i]):
      S_{ij} = a_hat_i^T t_hat_j,  L_{ij} = S_{ij} / T_temp
      P_{a->t} = softmax(L, axis=1),  P_{t->a} = softmax(L^T, axis=1)
      loss_a2t = -(1/B) sum_i log P_{a->t}[i, i]
      loss_t2a = -(1/B) sum_i log P_{t->a}[i, i]
      loss = 0.5 * (loss_a2t + loss_t2a)

    Returns analytical gradients w.r.t. logits, raw audio_emb, raw text_emb, and
    temperature, plus retrieval Recall@1 and MI lower-bound proxy ln(B) - loss.
    """
    a = np.asarray(audio_emb, dtype=np.float64)  # (B, D)
    t = np.asarray(text_emb, dtype=np.float64)  # (B, D)
    if a.ndim != 2 or t.ndim != 2 or a.shape != t.shape:
        raise ValueError("audio_emb and text_emb must have identical 2D shape (B, D)")
    batch_size = a.shape[0]
    if batch_size < 1:
        raise ValueError("batch size must be >= 1")

    pack = clap_similarity_matrix(a, t, temperature=temperature)
    a_hat = pack["a_hat"]  # (B, D)
    t_hat = pack["t_hat"]  # (B, D)
    a_norm = pack["a_norm"]  # (B, 1)
    t_norm = pack["t_norm"]  # (B, 1)
    sim = pack["similarity"]  # (B, B)
    logits = pack["logits"]  # (B, B)

    # Log-sum-exp shift along rows (audio->text) and columns (text->audio) prevents exp overflow at small T_temp.
    row_max = np.max(logits, axis=1, keepdims=True)  # (B, 1)
    log_z_a2t = row_max + np.log(np.sum(np.exp(logits - row_max), axis=1, keepdims=True))  # (B, 1)
    log_p_a2t = logits - log_z_a2t  # (B, B)
    p_a2t = np.exp(log_p_a2t)  # (B, B)

    col_max = np.max(logits, axis=0, keepdims=True)  # (1, B)
    log_z_t2a = col_max + np.log(np.sum(np.exp(logits - col_max), axis=0, keepdims=True))  # (1, B)
    log_p_t2a_T = logits - log_z_t2a  # (B, B), column-normalized probabilities
    p_t2a_T = np.exp(log_p_t2a_T)  # (B, B)

    loss_a2t = max(0.0, float(-np.mean(np.diag(log_p_a2t))))
    loss_t2a = max(0.0, float(-np.mean(np.diag(log_p_t2a_T))))
    loss = 0.5 * (loss_a2t + loss_t2a)

    # Eq. (7-4): dL_CLAP / dL_{mn} = (P^{a->t}_{mn} + P^{t->a}_{nm} - 2*delta_{mn}) / (2B).
    eye = np.eye(batch_size, dtype=np.float64)  # (B, B)
    grad_logits = (p_a2t + p_t2a_T - 2.0 * eye) / (2.0 * batch_size)  # (B, B)
    grad_sim = grad_logits / temperature  # (B, B)

    # Chain rule through S = a_hat @ t_hat^T
    grad_a_hat = grad_sim @ t_hat  # (B, D)
    grad_t_hat = grad_sim.T @ a_hat  # (B, D)

    # Eq. (7-5) hyperspherical Jacobian: removes radial component so updates stay tangent to unit sphere.
    proj_a = np.sum(grad_a_hat * a_hat, axis=1, keepdims=True)  # (B, 1)
    grad_audio = (grad_a_hat - proj_a * a_hat) / np.maximum(a_norm, 1e-12)  # (B, D)

    proj_t = np.sum(grad_t_hat * t_hat, axis=1, keepdims=True)  # (B, 1)
    grad_text = (grad_t_hat - proj_t * t_hat) / np.maximum(t_norm, 1e-12)  # (B, D)

    # Eq. (7-5): dL / dT = sum_{ij} (dLoss / dL_{ij}) * (-S_{ij} / T^2)
    grad_temperature = float(-np.sum(grad_logits * sim) / (temperature ** 2))

    # ln(B) - loss estimates a lower bound only in expectation over sampled batches.
    idx = np.arange(batch_size)
    r1_a2t = float(np.mean(np.argmax(sim, axis=1) == idx))
    r1_t2a = float(np.mean(np.argmax(sim, axis=0) == idx))
    mi_lb = math.log(batch_size) - loss

    return {
        "loss": loss,
        "loss_a2t": loss_a2t,
        "loss_t2a": loss_t2a,
        "similarity": sim,
        "logits": logits,
        "p_a2t": p_a2t,
        "p_t2a": p_t2a_T.T,
        "grad_logits": grad_logits,
        "grad_audio": grad_audio,
        "grad_text": grad_text,
        "grad_temperature": grad_temperature,
        "r1_a2t": r1_a2t,
        "r1_t2a": r1_t2a,
        "mi_lower_bound_nats": mi_lb,
    }


def clap_zeroshot_classify(
    audio_emb: np.ndarray,
    class_text_emb: np.ndarray,
    class_names: Sequence[str],
    temperature: float = 0.07,
) -> dict[str, object]:
    """Zero-shot cosine audio classification against text prompt prototypes.

    Implements Ch 7 §7.1.1 Eq. (7-6).
    Epistemic badge: [Exact Algorithm].
    """
    pack = clap_similarity_matrix(audio_emb, class_text_emb, temperature=temperature)
    sim = pack["similarity"]  # (N_clips, C)
    if sim.shape[1] != len(class_names):
        raise ValueError("class_text_emb rows must match len(class_names)")
    probs = stable_softmax(sim, axis=1, temperature=temperature)  # (N_clips, C)
    pred_ids = np.argmax(probs, axis=1)  # (N_clips,)
    # Margin between best and runner-up cosine reveals near-synonym confusion risk (e.g., alarm vs siren).
    sorted_sim = np.sort(sim, axis=1)  # (N_clips, C)
    margins = sorted_sim[:, -1] - sorted_sim[:, -2] if sim.shape[1] >= 2 else np.zeros(sim.shape[0])  # (N_clips,)
    return {
        "similarity": sim,
        "probs": probs,
        "pred_ids": pred_ids,
        "pred_labels": [str(class_names[int(i)]) for i in pred_ids],
        "top1_margins": margins,
    }


# ---------------------------------------------------------------------------
# 2. Audio Tagging vs. SED, Temporal Ordering & Rapid Event Counting Probes
# ---------------------------------------------------------------------------

def average_precision_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact area under precision-recall curve (step AP) for binary labels.

    Implements Ch 7 §7.1.2 clip-level tagging mAP primitive.
    Epistemic badge: [Exact Algorithm].
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels)
    if s.ndim != 1 or s.shape != y.shape or s.size == 0:
        raise ValueError("scores and labels must be non-empty 1D arrays of equal length")
    if not np.all(np.isfinite(s)) or not np.all((y == 0) | (y == 1)):
        raise ValueError("scores must be finite and labels binary")
    n_pos = int(np.sum(y > 0))
    if n_pos == 0:
        return 0.0
    # One threshold includes the whole tied group. Weight its precision by
    # the recall increment, so shuffling examples with equal scores is harmless.
    order = np.argsort(-s)
    ranked = s[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    true_pos = np.cumsum(y[order], dtype=np.int64)[ends]
    precision = true_pos / (ends + 1)
    return float(np.sum(precision * np.diff(true_pos, prepend=0)) / n_pos)


def sed_vs_tagging_probe(
    frame_scores: np.ndarray,
    gt_frame_binary: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compare clip-level tagging (mean/max pooling) against frame-level SED F1/IoU.

    Implements Ch 7 §7.1.2 resolution rift between clip tagging and framewise SED.
    Epistemic badge: [Exact Algorithm].

    ``frame_scores`` and ``gt_frame_binary`` have shape ``(n_clips, n_frames)``.
    """
    sc = np.asarray(frame_scores, dtype=np.float64)  # (N, T)
    gt = (np.asarray(gt_frame_binary) > 0).astype(np.int64)  # (N, T)
    if sc.ndim != 2 or sc.shape != gt.shape:
        raise ValueError("frame_scores and gt_frame_binary must share 2D shape (n_clips, n_frames)")

    # Clip-level tagging via temporal max pooling discards onset/offset localization.
    clip_gt = (np.sum(gt, axis=1) > 0).astype(np.int64)  # (N,)
    clip_scores_max = np.max(sc, axis=1)  # (N,)
    clip_ap = average_precision_binary(clip_scores_max, clip_gt)

    # Broadcast pooled clip decision across every frame to expose false-positive boundary flood.
    pred_frame = (sc >= threshold).astype(np.int64)  # (N, T)
    pooled_broadcast = np.repeat(clip_scores_max[:, None], sc.shape[1], axis=1)  # (N, T)
    pred_pooled = (pooled_broadcast >= threshold).astype(np.int64)  # (N, T)

    def _f1_iou(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
        tp = float(np.sum((pred == 1) & (ref == 1)))
        fp = float(np.sum((pred == 1) & (ref == 0)))
        fn = float(np.sum((pred == 0) & (ref == 1)))
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-12)
        iou = tp / max(tp + fp + fn, 1e-12)
        return f1, iou

    sed_f1, sed_iou = _f1_iou(pred_frame, gt)
    pool_f1, pool_iou = _f1_iou(pred_pooled, gt)
    return {
        "clip_tagging_ap": clip_ap,
        "sed_frame_f1": sed_f1,
        "sed_frame_iou": sed_iou,
        "pooled_frame_f1": pool_f1,
        "pooled_frame_iou": pool_iou,
    }


def temporal_order_blindness_probe(
    sig_ab: np.ndarray,
    sig_ba: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
) -> dict[str, float]:
    """Compare global-pooled vs. temporally ordered representations on A->B vs. B->A clips.

    Implements Ch 7 §7.2.3 Eq. (7-7) permutation-invariance proof of global pooling.
    Epistemic badge: [Exact Algorithm].
    """
    spec_ab = np.abs(stft_1d(sig_ab, n_fft=n_fft, hop_length=hop_length, win_length=n_fft))  # (F, T_ab)
    spec_ba = np.abs(stft_1d(sig_ba, n_fft=n_fft, hop_length=hop_length, win_length=n_fft))  # (F, T_ba)
    min_frames = min(spec_ab.shape[1], spec_ba.shape[1])
    spec_ab = spec_ab[:, :min_frames]  # (F, T)
    spec_ba = spec_ba[:, :min_frames]  # (F, T)

    # Eq. (7-7): global temporal mean pooling is strictly permutation-invariant -> cosine ~ 1.0!
    pool_ab = np.mean(spec_ab, axis=1)  # (F,)
    pool_ba = np.mean(spec_ba, axis=1)  # (F,)
    pooled_cos = float(
        np.dot(pool_ab, pool_ba) / (np.linalg.norm(pool_ab) * np.linalg.norm(pool_ba) + 1e-12)
    )

    # Frame-sequence flattened cosine retains frame indices, separating A->B from B->A.
    flat_ab = spec_ab.ravel()  # (F*T,)
    flat_ba = spec_ba.ravel()  # (F*T,)
    temporal_cos = float(
        np.dot(flat_ab, flat_ba) / (np.linalg.norm(flat_ab) * np.linalg.norm(flat_ba) + 1e-12)
    )

    # Compute high-band (>2 kHz) vs low-band (350-1200 Hz) centroid time to detect A vs B order
    freqs = np.linspace(0.0, sample_rate / 2.0, spec_ab.shape[0])  # (F,)
    hi_mask = freqs >= 2000.0  # (F,)
    lo_mask = (freqs >= 350.0) & (freqs <= 1200.0)  # (F,)
    t_axis = np.arange(min_frames, dtype=np.float64) * (hop_length / sample_rate)  # (T,)

    def _band_center_time(mag: np.ndarray, mask: np.ndarray) -> float:
        e = np.sum(mag[mask, :] ** 2, axis=0)  # (T,)
        return float(np.sum(t_axis * e) / (np.sum(e) + 1e-12))

    ab_delta_t = _band_center_time(spec_ab, lo_mask) - _band_center_time(spec_ab, hi_mask)
    ba_delta_t = _band_center_time(spec_ba, lo_mask) - _band_center_time(spec_ba, hi_mask)
    return {
        "pooled_cosine": pooled_cos,
        "temporal_cosine": temporal_cos,
        "ab_band_delay_s": ab_delta_t,
        "ba_band_delay_s": ba_delta_t,
    }


def transient_counting_under_pooling(
    n_events: int = 5,
    event_spacing_ms: float = 110.0,
    pulse_width_ms: float = 35.0,
    base_hz: float = 100.0,
    pool_rates_hz: Sequence[float] = (100.0, 50.0, 12.5, 3.0),
) -> dict[str, object]:
    """Count distinct energy peaks of rapid repeated transients after temporal pooling.

    Implements Ch 7 §7.2.3 Nyquist-style counting collapse under aggressive downsampling.
    Epistemic badge: [Exact Algorithm].
    """
    total_ms = 200.0 + n_events * event_spacing_ms + 200.0
    n_frames = int(round(total_ms * base_hz / 1000.0))
    t_ms = np.arange(n_frames, dtype=np.float64) * (1000.0 / base_hz)  # (T,)
    env = np.zeros(n_frames, dtype=np.float64)  # (T,)
    # Convert FWHM pulse width to Gaussian sigma via FWHM = 2 * sqrt(2 ln 2) * sigma ~= 2.355 * sigma.
    sigma_ms = pulse_width_ms / 2.355
    for k in range(n_events):
        center = 180.0 + k * event_spacing_ms
        env += np.exp(-0.5 * ((t_ms - center) / sigma_ms) ** 2)

    counts: dict[str, int] = {}
    for rate in pool_rates_hz:
        stride = max(1, int(round(base_hz / rate)))
        n_blk = n_frames // stride
        # Non-overlapping block average mirrors aggressive CNN/Q-Former temporal pooling.
        pooled = env[: n_blk * stride].reshape(n_blk, stride).mean(axis=1)  # (n_blk,)
        # Count strict local maxima above 35% of peak amplitude
        thresh = 0.35 * float(np.max(pooled)) if pooled.size else 1.0
        peaks = 0
        for i in range(pooled.size):
            left = pooled[i - 1] if i > 0 else 0.0
            right = pooled[i + 1] if i + 1 < pooled.size else 0.0
            if pooled[i] >= thresh and pooled[i] > left and pooled[i] >= right:
                peaks += 1
        counts[f"{rate:g}Hz"] = peaks
    return {
        "ground_truth_events": n_events,
        "event_spacing_ms": event_spacing_ms,
        "counted_by_rate": counts,
    }


# ---------------------------------------------------------------------------
# 3. SER Acoustic Prosody Extraction, Dimensional Mapping & Domain-Shift Tools
# ---------------------------------------------------------------------------

def _fast_f0_autocorr(
    x: np.ndarray,
    sample_rate: int,
    win_length: int,
    hop_length: int,
    f0_min: float = 70.0,
    f0_max: float = 380.0,
    voiced_thresh: float = 0.35,
    rms_thresh: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized FFT-accelerated normalized autocorrelation f0 estimator (< 5 ms on 2.4 s)."""
    n_frames = 1 + (x.size - win_length) // hop_length
    lag_min = max(1, int(math.floor(sample_rate / f0_max)))
    lag_max = min(win_length - 2, int(math.ceil(sample_rate / f0_min)))
    idx = np.arange(n_frames)[:, None] * hop_length + np.arange(win_length)[None, :]
    frames = x[idx]  # (n_frames, win_length)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    zm = frames - np.mean(frames, axis=1, keepdims=True)

    # Zero-padded FFT autocorrelation for all frames at once
    n_fft_ac = 1 << int(math.ceil(math.log2(2 * win_length)))
    spec = np.fft.rfft(zm, n=n_fft_ac, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft_ac, axis=1)[:, :win_length]

    # Exact sliding energy denominators: E_a(tau) = sum_{n=0}^{W-tau-1} z[n]^2, E_b(tau) = sum_{n=tau}^{W-1} z[n]^2
    z2 = zm * zm
    csum = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(z2, axis=1)], axis=1)
    total_e = csum[:, -1:]
    lags = np.arange(lag_min, lag_max + 1, dtype=int)
    e_a = csum[:, win_length - lags]
    e_b = total_e - csum[:, lags]
    denom = np.sqrt(np.maximum(e_a * e_b, 0.0)) + 1e-12
    r_mat = ac[:, lags] / denom  # (n_frames, n_lags)

    f0_hz = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    max_r = np.max(r_mat, axis=1)
    # Local peak mask along lag axis (guards against octave halving)
    is_peak = np.zeros_like(r_mat, dtype=bool)
    is_peak[:, 1:-1] = (
        (r_mat[:, 1:-1] >= r_mat[:, :-2])
        & (r_mat[:, 1:-1] >= r_mat[:, 2:])
        & (r_mat[:, 1:-1] >= 0.92 * max_r[:, None])
    )
    fallback_idx = np.argmax(r_mat, axis=1)
    has_peak = np.any(is_peak, axis=1)
    first_peak = np.argmax(is_peak, axis=1)
    best_idx = np.where(has_peak, first_peak, fallback_idx)

    for ell in range(n_frames):
        if rms[ell] < rms_thresh:
            continue
        bi = int(best_idx[ell])
        pk = float(r_mat[ell, bi])
        if pk >= voiced_thresh:
            tau_star = float(lags[bi])
            if 0 < bi < lags.size - 1:
                y_l, y_c, y_r = r_mat[ell, bi - 1], r_mat[ell, bi], r_mat[ell, bi + 1]
                denom_p = y_l - 2.0 * y_c + y_r
                if abs(denom_p) > 1e-12:
                    tau_star += float(np.clip(0.5 * (y_l - y_r) / denom_p, -0.5, 0.5))
            f0_hz[ell] = sample_rate / tau_star
            voiced[ell] = True
    return f0_hz, voiced


def extract_prosody_features(
    signal: np.ndarray,
    sample_rate: int = 16000,
    win_length: int = 512,
    hop_length: int = 160,
    silence_rel_db: float = -18.0,
) -> dict[str, float]:
    """Extract core paralinguistic prosody descriptors from a 1D waveform.

    Implements Ch 7 §7.3.1 Eq. (7-8) (relative pitch jitter) and Eq. (7-9)
    (power-weighted spectral centroid).
    Epistemic badge: [Exact Algorithm].

    Descriptors:
      - f0_mean_hz, f0_std_hz, f0_range_hz, jitter_rel
      - rms_mean_db, rms_std_db, shimmer_rel
      - pause_ratio, voiced_ratio
      - speaking_rate_hz (smoothed syllable-nucleus envelope peaks per second)
      - spectral_centroid_hz (power-weighted mean frequency on active frames)
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < win_length:
        raise ValueError("signal must be 1D and at least win_length samples long")

    rms, rms_db = frame_rms_energy(x, win_length=win_length, hop_length=hop_length)
    peak_db = float(np.max(rms_db))
    active = rms_db >= (peak_db + silence_rel_db)
    pause_ratio = float(1.0 - np.mean(active))

    f0, voiced_raw = _fast_f0_autocorr(
        x,
        sample_rate=sample_rate,
        win_length=win_length,
        hop_length=hop_length,
        f0_min=70.0,
        f0_max=380.0,
        voiced_thresh=0.35,
    )
    voiced = voiced_raw & active
    voiced_ratio = float(np.mean(voiced))

    if np.any(voiced):
        f0_v = f0[voiced]
        f0_mean = float(np.mean(f0_v))
        f0_std = float(np.std(f0_v))
        f0_range = float(np.percentile(f0_v, 95) - np.percentile(f0_v, 5))
        # Relative local jitter on consecutive voiced pairs
        consec = voiced[:-1] & voiced[1:]
        if np.any(consec):
            jitter_rel = float(np.mean(np.abs(f0[1:][consec] - f0[:-1][consec])) / max(f0_mean, 1e-6))
            shimmer_rel = float(
                np.mean(np.abs(rms[1:][consec] - rms[:-1][consec])) / max(float(np.mean(rms[voiced])), 1e-9)
            )
        else:
            jitter_rel = 0.0
            shimmer_rel = 0.0
    else:
        f0_mean, f0_std, f0_range, jitter_rel, shimmer_rel = 0.0, 0.0, 0.0, 0.0, 0.0

    # Speaking rate via smoothed RMS syllable envelope peak count
    kernel = np.hanning(7)
    kernel /= np.sum(kernel)
    smooth_env = np.convolve(rms, kernel, mode="same")
    env_thresh = 0.30 * float(np.max(smooth_env)) if smooth_env.size else 1.0
    min_gap_frames = max(2, int(round(0.11 * sample_rate / hop_length)))
    peak_indices: list[int] = []
    for i in range(1, smooth_env.size - 1):
        if smooth_env[i] >= env_thresh and smooth_env[i] > smooth_env[i - 1] and smooth_env[i] >= smooth_env[i + 1]:
            if not peak_indices or (i - peak_indices[-1]) >= min_gap_frames:
                peak_indices.append(i)
            elif smooth_env[i] > smooth_env[peak_indices[-1]]:
                peak_indices[-1] = i
    duration_s = x.size / float(sample_rate)
    speaking_rate_hz = len(peak_indices) / max(duration_s, 1e-6)

    # Spectral centroid on active frames
    spec = stft_1d(x, n_fft=win_length, hop_length=hop_length, win_length=win_length)
    power = np.abs(spec) ** 2
    freqs = np.linspace(0.0, sample_rate / 2.0, power.shape[0])
    frame_pow = np.sum(power, axis=0)
    centroids = (freqs @ power) / np.maximum(frame_pow, 1e-12)
    mask_sc = active[: centroids.size]
    spectral_centroid_hz = float(np.mean(centroids[mask_sc])) if np.any(mask_sc) else float(np.mean(centroids))

    return {
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
        "f0_range_hz": f0_range,
        "jitter_rel": jitter_rel,
        "rms_mean_db": float(np.mean(rms_db[active])) if np.any(active) else float(np.mean(rms_db)),
        "rms_std_db": float(np.std(rms_db[active])) if np.any(active) else float(np.std(rms_db)),
        "shimmer_rel": shimmer_rel,
        "pause_ratio": pause_ratio,
        "voiced_ratio": voiced_ratio,
        "speaking_rate_hz": speaking_rate_hz,
        "spectral_centroid_hz": spectral_centroid_hz,
    }


def ser_confusion_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> dict[str, object]:
    """Compute SER confusion matrix, Weighted Accuracy (WA), Unweighted Accuracy (UA), Macro-F1.

    Implements Ch 7 §7.3.3 imbalanced-corpus SER evaluation metrics.
    Epistemic badge: [Exact Algorithm].
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(yt, yp):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1
    wa = float(np.trace(cm) / max(np.sum(cm), 1))
    recalls = np.zeros(n_classes, dtype=np.float64)
    f1s = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        tp = float(cm[c, c])
        row_sum = float(np.sum(cm[c, :]))
        col_sum = float(np.sum(cm[:, c]))
        rec = tp / row_sum if row_sum > 0 else 0.0
        prec = tp / col_sum if col_sum > 0 else 0.0
        recalls[c] = rec
        f1s[c] = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "confusion_matrix": cm,
        "wa": wa,
        "ua": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class_recall": recalls,
    }


def ser_cross_corpus_shift_demo(seed: int = 2026) -> dict[str, object]:
    """Compare raw vs. speaker/corpus z-normalized SER transfer under imbalanced shift.

    Implements Ch 7 §7.3.3 cross-corpus domain shift and per-speaker z-norm repair.
    Epistemic badge: [Mechanistic Toy] (synthetic 4-emotion Gaussian prosody clusters).
    """
    rng = np.random.default_rng(seed)
    # 4 emotions (neutral, happy, angry, sad) in 4D prosody space [f0_mean, f0_std, rate, energy]
    # Imbalanced class counts mimicking IEMOCAP/MELD skew (neutral dominant)
    counts = [180, 60, 45, 45]
    means_src = np.array([
        [0.0, 0.0, 0.0, 0.0],      # neutral
        [1.4, 1.3, 1.1, 0.9],      # happy
        [1.1, 1.0, 1.4, 1.8],      # angry
        [-1.2, -0.9, -1.3, -1.1],  # sad
    ])
    x_tr_l, y_tr_l = [], []
    x_id_l, y_id_l = [], []
    x_tg_l, y_tg_l = [], []
    # Domain shift in target corpus (higher baseline pitch, softer mic gain, faster domain tempo)
    shift_mu = np.array([1.25, 0.65, 0.75, -1.05])
    shift_scale = np.array([1.25, 1.15, 0.85, 1.30])
    for c, n_c in enumerate(counts):
        x_tr_l.append(means_src[c] + 0.55 * rng.standard_normal((n_c, 4)))
        y_tr_l.append(np.full(n_c, c, dtype=np.int64))
        x_id_l.append(means_src[c] + 0.55 * rng.standard_normal((n_c, 4)))
        y_id_l.append(np.full(n_c, c, dtype=np.int64))
        x_tg_l.append((means_src[c] + 0.55 * rng.standard_normal((n_c, 4))) * shift_scale + shift_mu)
        y_tg_l.append(np.full(n_c, c, dtype=np.int64))
    x_src = np.vstack(x_tr_l)
    y_src = np.concatenate(y_tr_l)
    x_id = np.vstack(x_id_l)
    y_id = np.concatenate(y_id_l)
    x_tgt = np.vstack(x_tg_l)
    y_tgt = np.concatenate(y_tg_l)

    centroids_raw = np.array([np.mean(x_src[y_src == c], axis=0) for c in range(4)])

    def _predict_nc(x_eval: np.ndarray, cents: np.ndarray) -> np.ndarray:
        dists = np.sum((x_eval[:, None, :] - cents[None, :, :]) ** 2, axis=2)
        return np.argmin(dists, axis=1)

    in_domain = ser_confusion_metrics(y_id, _predict_nc(x_id, centroids_raw), 4)
    raw_xfer = ser_confusion_metrics(y_tgt, _predict_nc(x_tgt, centroids_raw), 4)

    src_mu, src_sd = np.mean(x_src, axis=0), np.std(x_src, axis=0) + 1e-8
    tgt_mu, tgt_sd = np.mean(x_tgt, axis=0), np.std(x_tgt, axis=0) + 1e-8
    x_src_z = (x_src - src_mu) / src_sd
    x_tgt_z = (x_tgt - tgt_mu) / tgt_sd
    centroids_z = np.array([np.mean(x_src_z[y_src == c], axis=0) for c in range(4)])
    znorm_xfer = ser_confusion_metrics(y_tgt, _predict_nc(x_tgt_z, centroids_z), 4)

    return {
        "in_domain_wa": in_domain["wa"],
        "in_domain_ua": in_domain["ua"],
        "raw_transfer_wa": raw_xfer["wa"],
        "raw_transfer_ua": raw_xfer["ua"],
        "znorm_transfer_wa": znorm_xfer["wa"],
        "znorm_transfer_ua": znorm_xfer["ua"],
        "raw_confusion": raw_xfer["confusion_matrix"],
    }


def text_shortcut_conflict_probe(
    acoustic_logits: np.ndarray,
    lexical_logits: np.ndarray,
    alpha_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, object]:
    """Quantify lexical-shortcut dominance when transcript emotion contradicts vocal tone.

    Implements Ch 7 §7.3.3 Eq. (7-10) critical flip weight alpha* = Delta_a / (Delta_a + Delta_t).
    Epistemic badge: [Exact Algorithm].

    Combined logit z(alpha) = (1 - alpha) * z_acoustic + alpha * z_lexical.
    """
    za = np.asarray(acoustic_logits, dtype=np.float64)
    zl = np.asarray(lexical_logits, dtype=np.float64)
    if za.ndim != 1 or za.shape != zl.shape:
        raise ValueError("acoustic_logits and lexical_logits must be 1D arrays of equal shape")
    true_acoustic_cls = int(np.argmax(za))
    lexical_shortcut_cls = int(np.argmax(zl))

    # Closed-form critical alpha* where lexical class overtakes acoustic class
    da = za[true_acoustic_cls] - za[lexical_shortcut_cls]
    dl = zl[lexical_shortcut_cls] - zl[true_acoustic_cls]
    alpha_star = float(da / (da + dl)) if (da > 0.0 and dl > 0.0) else float("nan")

    probs_by_alpha: dict[str, list[float]] = {}
    preds_by_alpha: dict[str, int] = {}
    for alpha in alpha_grid:
        z = (1.0 - alpha) * za + alpha * zl
        p = stable_softmax(z, axis=0, temperature=1.0)
        key = f"{alpha:.2f}"
        probs_by_alpha[key] = [round(float(v), 4) for v in p]
        preds_by_alpha[key] = int(np.argmax(p))

    return {
        "true_acoustic_cls": true_acoustic_cls,
        "lexical_shortcut_cls": lexical_shortcut_cls,
        "critical_alpha_star": alpha_star,
        "probs_by_alpha": probs_by_alpha,
        "preds_by_alpha": preds_by_alpha,
    }


# ---------------------------------------------------------------------------
# 4. Audio-CoT Acoustic-Attention Decay, Inverted Scaling & MGRD Filter
# ---------------------------------------------------------------------------

def audio_attention_share(audio_logits: np.ndarray, text_logits: np.ndarray) -> float:
    """Audio softmax mass, including heterogeneity within each key group (Eq. 7-11)."""
    audio = np.asarray(audio_logits, dtype=np.float64)
    text = np.asarray(text_logits, dtype=np.float64)
    if audio.ndim != 1 or text.ndim != 1 or not audio.size:
        raise ValueError("expected two vectors with at least one audio key")
    if not np.all(np.isfinite(audio)) or not np.all(np.isfinite(text)):
        raise ValueError("logits must be finite")
    if not text.size:
        return 1.0
    offset = max(audio.max(), text.max())
    la = np.logaddexp.reduce(audio - offset)
    lt = np.logaddexp.reduce(text - offset)
    return float(np.exp(la - np.logaddexp(la, lt)))


def simulate_acoustic_attention_decay(
    cot_lengths: Sequence[int],
    *,
    n_audio_tokens: int = 200,
    cross_modal_logit_gap: float = 1.6,
    self_echo_drift: float = 0.004,
) -> dict[str, np.ndarray]:
    """Model per-step and chain-averaged softmax attention share placed on audio prefix.

    Implements Ch 7 §7.4.2 Eq. (7-11).
    Epistemic badge: [Stylized Model] (phenomenological attention dilution law;
    ``cross_modal_logit_gap`` and ``self_echo_drift`` are illustrative constants,
    not universal hardware invariants).

    At generated CoT step s (1..L), decoder self-attention competes between T_a audio keys
    each with logit 0 and s previously generated text keys each with logit
    Delta_mod + self_echo_drift * s (capturing text-prior dominance & self-conditioning):

      A_aud(s) = T_a / (T_a + s * exp(Delta_mod + self_echo_drift * s))

    Chain-averaged acoustic grounding is mean_{s=1..L} A_aud(s) (and 1.0 at L=0).
    """
    if n_audio_tokens < 1:
        raise ValueError("n_audio_tokens must be >= 1")
    lengths = np.asarray(cot_lengths, dtype=np.int64)
    if np.any(lengths < 0):
        raise ValueError("cot_lengths must be non-negative")

    max_l = int(np.max(lengths)) if lengths.size else 0
    if max_l > 0:
        steps = np.arange(1, max_l + 1, dtype=np.float64)
        log_odds = np.log(steps) - math.log(n_audio_tokens) + cross_modal_logit_gap + self_echo_drift * steps
        step_audio_share = np.exp(-np.logaddexp(0.0, log_odds))
        cum_mean = np.cumsum(step_audio_share) / steps
    else:
        step_audio_share = np.array([], dtype=np.float64)
        cum_mean = np.array([], dtype=np.float64)

    mean_shares = np.zeros(lengths.size, dtype=np.float64)
    final_shares = np.zeros(lengths.size, dtype=np.float64)
    for idx, length in enumerate(lengths):
        if length == 0:
            mean_shares[idx] = 1.0
            final_shares[idx] = 1.0
        else:
            mean_shares[idx] = cum_mean[length - 1]
            final_shares[idx] = step_audio_share[length - 1]

    return {
        "cot_lengths": lengths,
        "mean_audio_attn": mean_shares,
        "final_audio_attn": final_shares,
    }


def simulate_audio_cot_inverted_scaling(
    cot_lengths: Sequence[int],
    *,
    n_audio_tokens: int = 200,
    cross_modal_logit_gap: float = 1.6,
    self_echo_drift: float = 0.004,
    base_acc: float = 0.58,
    reasoning_gain: float = 0.34,
    reasoning_scale: float = 45.0,
    surrogate_floor_acc: float = 0.42,
    mgrd_grounding_floor: float = 0.78,
) -> dict[str, object]:
    """Simulate Inverted Scaling (naive Textual Surrogate CoT) vs. MGRD Positive Scaling.

    Implements Ch 7 §7.4.2 Eq. (7-12).
    Epistemic badge: [Stylized Model] (phenomenological accuracy-vs-length curve;
    ``base_acc``, ``reasoning_gain``, ``reasoning_scale`` are stylized curve parameters
    illustrating the inverted-U mechanism rather than benchmark measurements).

    Accuracy combines structural multi-hop reasoning gain G(L) = 1 - exp(-L / L_0)
    with acoustic grounding g(L):
      acc_grounded(L) = base_acc + reasoning_gain * G(L)
      acc_naive(L)    = g_naive(L) * acc_grounded(L) + (1 - g_naive(L)) * surrogate_floor_acc
      acc_mgrd(L)     = g_mgrd(L)  * acc_grounded(L) + (1 - g_mgrd(L))  * surrogate_floor_acc
    where g_mgrd(L) = max(g_naive(L), mgrd_grounding_floor) models MGRD's acoustic-grounding
    constraint that prevents drift into pure text-surrogate hallucination.
    """
    attn = simulate_acoustic_attention_decay(
        cot_lengths,
        n_audio_tokens=n_audio_tokens,
        cross_modal_logit_gap=cross_modal_logit_gap,
        self_echo_drift=self_echo_drift,
    )
    lengths = attn["cot_lengths"].astype(np.float64)
    g_naive = attn["mean_audio_attn"]
    g_mgrd = np.maximum(g_naive, mgrd_grounding_floor)

    gain = 1.0 - np.exp(-lengths / max(reasoning_scale, 1e-6))
    acc_ideal = base_acc + reasoning_gain * gain
    acc_naive = g_naive * acc_ideal + (1.0 - g_naive) * surrogate_floor_acc
    acc_mgrd = g_mgrd * acc_ideal + (1.0 - g_mgrd) * surrogate_floor_acc

    peak_idx = int(np.argmax(acc_naive))
    return {
        "cot_lengths": attn["cot_lengths"],
        "g_naive": g_naive,
        "g_mgrd": g_mgrd,
        "acc_naive": acc_naive,
        "acc_mgrd": acc_mgrd,
        "naive_peak_length": int(attn["cot_lengths"][peak_idx]),
        "naive_peak_acc": float(acc_naive[peak_idx]),
        "naive_end_acc": float(acc_naive[-1]),
        "mgrd_end_acc": float(acc_mgrd[-1]),
    }


def mgrd_acoustic_grounding_filter(
    verifiable_correct: np.ndarray,
    acoustic_grounding_score: np.ndarray,
    grounding_threshold: float = 0.65,
) -> dict[str, object]:
    """Conceptual MGRD trace filter (black-box verifiable-answer + acoustic grounding).

    Implements Ch 7 §7.4.3 MGRD dual-gate rejection filter (see Ch 10 Eq. 10-23 for full RL).
    Epistemic badge: [Exact Algorithm].

    Separates candidate reasoning traces into:
      - kept_grounded: verifiable answer correct AND acoustic grounding >= threshold
      - rejected_surrogate: verifiable answer correct BUT low acoustic grounding (shortcut!)
      - rejected_wrong: verifiable answer incorrect
    """
    corr = np.asarray(verifiable_correct, dtype=bool).ravel()
    grd = np.asarray(acoustic_grounding_score, dtype=np.float64).ravel()
    if corr.shape != grd.shape or corr.size == 0:
        raise ValueError("verifiable_correct and acoustic_grounding_score must share non-empty 1D shape")

    naive_keep = corr
    mgrd_keep = corr & (grd >= grounding_threshold)
    surrogate_caught = corr & (grd < grounding_threshold)

    return {
        "n_total": int(corr.size),
        "n_naive_keep": int(np.sum(naive_keep)),
        "n_mgrd_keep": int(np.sum(mgrd_keep)),
        "n_surrogate_filtered": int(np.sum(surrogate_caught)),
        "naive_mean_grounding": float(np.mean(grd[naive_keep])) if np.any(naive_keep) else 0.0,
        "mgrd_mean_grounding": float(np.mean(grd[mgrd_keep])) if np.any(mgrd_keep) else 0.0,
        "mgrd_keep_mask": mgrd_keep,
    }
