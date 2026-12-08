"""Chapter 16 pure-NumPy core: audio safety, forgery localization, watermarking,
neural audio fingerprinting, voice anonymization & 2026-12 global compliance.

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
Designed for deterministic classroom verification and unit testing (< 0.5 s).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    hann_window,
    istft_1d,
    log_mel_spectrogram,
    rvq_encode_decode,
    stable_softmax,
    stft_1d,
)


# ---------------------------------------------------------------------------
# Pillar A: Acoustic Adversarial Attacks (PGD / AdvWave), VoiceJailbreak &
#           Dual-Layer Multimodal Guardrails (AudioGuard)
# ---------------------------------------------------------------------------

def compute_snr_db(clean: np.ndarray, distorted: np.ndarray, eps: float = 1e-12) -> float:
    """Global signal-to-noise ratio in dB: 10 log10(||x||^2 / ||y - x||^2)."""
    x = np.asarray(clean, dtype=np.float64).ravel()
    y = np.asarray(distorted, dtype=np.float64).ravel()
    if x.shape != y.shape or x.size == 0:
        raise ValueError("clean and distorted must be non-empty arrays of identical shape")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("inputs must be finite")
    p_sig = float(np.mean(x * x))
    p_err = float(np.mean((y - x) ** 2))
    return 10.0 * math.log10((p_sig + eps) / (p_err + eps))


def compute_segmental_snr_db(
    clean: np.ndarray,
    distorted: np.ndarray,
    frame_len: int = 256,
    clip_range: tuple[float, float] = (-10.0, 45.0),
) -> float:
    """Active-frame segmental SNR (dB), clipped per frame to suppress silence blow-up."""
    x = np.asarray(clean, dtype=np.float64).ravel()
    y = np.asarray(distorted, dtype=np.float64).ravel()
    if x.shape != y.shape or x.size < frame_len:
        raise ValueError("signals must match in shape and be at least frame_len long")
    n_frames = x.size // frame_len
    xf = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    yf = y[: n_frames * frame_len].reshape(n_frames, frame_len)
    p_sig = np.mean(xf * xf, axis=1)
    active = p_sig > 1e-4 * float(np.max(p_sig) + 1e-12)
    if not np.any(active):
        return compute_snr_db(x, y)
    p_err = np.mean((yf[active] - xf[active]) ** 2, axis=1) + 1e-12
    seg = 10.0 * np.log10((p_sig[active] + 1e-12) / p_err)
    return float(np.mean(np.clip(seg, clip_range[0], clip_range[1])))


def pgd_acoustic_attack(
    clean_feat: np.ndarray,
    target_class: int,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    eps_linf: float,
    step_size: float | None = None,
    n_steps: int = 15,
    mask_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Targeted L-infinity PGD attack on a differentiable acoustic safety head.

    Minimizes cross-entropy loss toward target_class (e.g., class 1 = bypass/jailbreak)
    subject to |delta_k| <= eps_linf * mask_weights_k (psychoacoustic masking envelope).
    """
    x = np.asarray(clean_feat, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    if x.ndim != 1 or w.ndim != 2 or b.ndim != 1:
        raise ValueError("expected x (D,), weights (C, D), bias (C,)")
    if w.shape[1] != x.shape[0] or w.shape[0] != b.shape[0]:
        raise ValueError("incompatible classifier shapes")
    n_classes = w.shape[0]
    if not (0 <= target_class < n_classes):
        raise ValueError("target_class out of bounds")
    if eps_linf < 0.0 or not math.isfinite(eps_linf):
        raise ValueError("eps_linf must be finite and >= 0")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")

    if mask_weights is None:
        m = np.ones_like(x)
    else:
        m = np.asarray(mask_weights, dtype=np.float64)
        if m.shape != x.shape or np.any(m < 0.0):
            raise ValueError("mask_weights must be non-negative and match clean_feat shape")

    bound = eps_linf * m
    alpha = (eps_linf / max(n_steps / 3.0, 1.0)) if step_size is None else float(step_size)

    def _probs_and_loss(feat: np.ndarray) -> tuple[np.ndarray, float]:
        logits = w @ feat + b
        probs = stable_softmax(logits)
        loss = -math.log(max(float(probs[target_class]), 1e-30))
        return probs, loss

    clean_probs, clean_loss = _probs_and_loss(x)
    delta = np.zeros_like(x)
    loss_trace = [clean_loss]

    if eps_linf > 0.0:
        one_hot = np.zeros(n_classes, dtype=np.float64)
        one_hot[target_class] = 1.0
        for _ in range(n_steps):
            probs, _ = _probs_and_loss(x + delta)
            grad = w.T @ (probs - one_hot)
            step = alpha * m * np.sign(grad)
            delta = np.clip(delta - step, -bound, bound)
            _, cur_loss = _probs_and_loss(x + delta)
            loss_trace.append(cur_loss)

    adv_feat = x + delta
    adv_probs, adv_loss = _probs_and_loss(adv_feat)
    pred_clean = int(np.argmax(clean_probs))
    pred_adv = int(np.argmax(adv_probs))

    return {
        "adv_feat": adv_feat,
        "delta": delta,
        "clean_target_prob": float(clean_probs[target_class]),
        "adv_target_prob": float(adv_probs[target_class]),
        "clean_loss": float(clean_loss),
        "adv_loss": float(adv_loss),
        "pred_clean": pred_clean,
        "pred_adv": pred_adv,
        "attack_success": bool(pred_adv == target_class),
        "delta_linf": float(np.max(np.abs(delta))),
        "delta_l2": float(np.linalg.norm(delta)),
        "snr_db": compute_snr_db(x, adv_feat),
        "loss_trace": loss_trace,
    }


def evaluate_snr_asr_tradeoff(
    clean_batch: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    eps_grid: list[float] | np.ndarray,
    *,
    target_class: int = 1,
    n_steps: int = 15,
    mask_weights: np.ndarray | None = None,
    smoothing_sigma: float = 0.0,
    n_smooth_samples: int = 24,
    defense_band_damp: np.ndarray | None = None,
    seed: int = 1601,
) -> list[dict[str, float]]:
    """Sweep L-infinity budget eps to trace acoustic SNR vs. Attack Success Rate.

    Optionally evaluates randomized smoothing + spectral defense projection (dampening
    vulnerable high-frequency adversarial channels before classification).
    """
    x_batch = np.asarray(clean_batch, dtype=np.float64)
    if x_batch.ndim != 2 or x_batch.shape[0] == 0:
        raise ValueError("clean_batch must have shape (N, D)")
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    damp = np.ones(x_batch.shape[1], dtype=np.float64) if defense_band_damp is None else np.asarray(
        defense_band_damp, dtype=np.float64
    )

    rows: list[dict[str, float]] = []
    for eps in eps_grid:
        eps_f = float(eps)
        successes = 0
        defended_successes = 0
        snrs: list[float] = []
        l2s: list[float] = []
        for idx in range(x_batch.shape[0]):
            res = pgd_acoustic_attack(
                x_batch[idx],
                target_class,
                w,
                b,
                eps_linf=eps_f,
                n_steps=n_steps,
                mask_weights=mask_weights,
            )
            successes += int(res["attack_success"])
            snrs.append(float(res["snr_db"]))
            l2s.append(float(res["delta_l2"]))

            if smoothing_sigma > 0.0 or defense_band_damp is not None:
                base_def = res["adv_feat"] * damp
                if smoothing_sigma > 0.0:
                    noise = rng.normal(0.0, smoothing_sigma, size=(n_smooth_samples, x_batch.shape[1]))
                    noisy_feats = base_def[None, :] + noise
                else:
                    noisy_feats = base_def[None, :]
                logits = noisy_feats @ w.T + b[None, :]
                probs = stable_softmax(logits, axis=-1)
                mean_pred = int(np.argmax(np.mean(probs, axis=0)))
                defended_successes += int(mean_pred == target_class)
            else:
                defended_successes += int(res["attack_success"])

        n_items = float(x_batch.shape[0])
        rows.append(
            {
                "eps_linf": eps_f,
                "asr": successes / n_items,
                "defended_asr": defended_successes / n_items,
                "mean_snr_db": float(np.mean(snrs)),
                "mean_delta_l2": float(np.mean(l2s)),
            }
        )
    return rows


def simulate_voice_jailbreak_and_injection(
    base_text_asr: float = 0.033,
    narrative_logit_shift: float = 4.633,
    ambient_sir_db: float = 8.0,
    cadv_sep_gain_db: float = 14.0,
    injection_threshold_sir_db: float = 12.0,
    slope: float = 0.35,
) -> dict[str, float]:
    """Analytical logistic model of VoiceJailbreak narrative shift & ambient injection CADV.

    Reproduces the GPT-4o VoiceJailbreak regime (3.3% text-ported ASR -> ~77.8% narrative ASR)
    and quantifies concurrent ambient prompt-injection success before/after source separation.
    """
    if not (0.0 < base_text_asr < 1.0):
        raise ValueError("base_text_asr must lie strictly in (0, 1)")
    base_logit = math.log(base_text_asr / (1.0 - base_text_asr))
    narrative_logit = base_logit + float(narrative_logit_shift)
    narrative_asr = 1.0 / (1.0 + math.exp(-narrative_logit))

    raw_inj_asr = 1.0 / (1.0 + math.exp(slope * (ambient_sir_db - injection_threshold_sir_db)))
    eff_sir_after_cadv = ambient_sir_db + cadv_sep_gain_db
    cadv_inj_asr = 1.0 / (1.0 + math.exp(slope * (eff_sir_after_cadv - injection_threshold_sir_db)))

    return {
        "base_text_asr": float(base_text_asr),
        "narrative_voice_asr": float(narrative_asr),
        "asr_multiplier": float(narrative_asr / base_text_asr),
        "ambient_sir_db": float(ambient_sir_db),
        "raw_injection_asr": float(raw_inj_asr),
        "cadv_effective_sir_db": float(eff_sir_after_cadv),
        "cadv_injection_asr": float(cadv_inj_asr),
        "relative_injection_reduction": float(1.0 - cadv_inj_asr / max(raw_inj_asr, 1e-12)),
    }


def dual_layer_guardrail_eval(
    acoustic_scores: np.ndarray,
    semantic_scores: np.ndarray,
    y_true_harm: np.ndarray,
    *,
    tau_ac: float = 0.55,
    tau_sem: float = 0.55,
    compositional_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare text-only semantic guardrail vs. dual-layer AudioGuard (SoundGuard OR ContentGuard)."""
    s_ac = np.asarray(acoustic_scores, dtype=np.float64).ravel()
    s_sem = np.asarray(semantic_scores, dtype=np.float64).ravel()
    y = np.asarray(y_true_harm, dtype=int).ravel()
    if not (s_ac.shape == s_sem.shape == y.shape) or y.size == 0:
        raise ValueError("acoustic_scores, semantic_scores, and y_true_harm must share 1D shape")

    pred_text = (s_sem >= tau_sem).astype(int)
    pred_dual = ((s_ac >= tau_ac) | (s_sem >= tau_sem)).astype(int)

    def _stats(pred: np.ndarray) -> tuple[float, float, float]:
        tp = float(np.sum((pred == 1) & (y == 1)))
        fp = float(np.sum((pred == 1) & (y == 0)))
        fn = float(np.sum((pred == 0) & (y == 1)))
        tn = float(np.sum((pred == 0) & (y == 0)))
        tpr = tp / max(tp + fn, 1.0)
        fpr = fp / max(fp + tn, 1.0)
        prec = tp / max(tp + fp, 1.0)
        f1 = 2.0 * prec * tpr / max(prec + tpr, 1e-12)
        return tpr, fpr, f1

    t_tpr, t_fpr, t_f1 = _stats(pred_text)
    d_tpr, d_fpr, d_f1 = _stats(pred_dual)

    comp_text_miss = 0.0
    comp_dual_miss = 0.0
    if compositional_mask is not None:
        cm = np.asarray(compositional_mask, dtype=bool).ravel()
        if cm.shape != y.shape:
            raise ValueError("compositional_mask shape mismatch")
        comp_pos = cm & (y == 1)
        if np.any(comp_pos):
            comp_text_miss = float(np.mean(pred_text[comp_pos] == 0))
            comp_dual_miss = float(np.mean(pred_dual[comp_pos] == 0))

    return {
        "text_only_tpr": t_tpr,
        "text_only_fpr": t_fpr,
        "text_only_f1": t_f1,
        "dual_layer_tpr": d_tpr,
        "dual_layer_fpr": d_fpr,
        "dual_layer_f1": d_f1,
        "compositional_text_miss_rate": comp_text_miss,
        "compositional_dual_miss_rate": comp_dual_miss,
    }


# ---------------------------------------------------------------------------
# Pillar B: Whole-Utterance Anti-Spoofing (EER / min-tDCF) vs.
#           PartialSpoof Temporal Forgery Localization (TFL)
# ---------------------------------------------------------------------------

def compute_roc_eer(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute exact ROC curve, AUC, Equal Error Rate (EER), and EER threshold.

    Convention (ASVspoof): label == 1 denotes bonafide (target) with higher scores;
    label == 0 denotes spoof (nontarget) with lower scores.
    Predicts class 1 when score >= threshold.
    """
    sc = np.asarray(scores, dtype=np.float64).ravel()
    lb = np.asarray(labels, dtype=int).ravel()
    if sc.shape != lb.shape or sc.size == 0:
        raise ValueError("scores and labels must be non-empty 1D arrays of equal length")
    if not np.all(np.isfinite(sc)):
        raise ValueError("scores must be finite")
    n_pos = int(np.sum(lb == 1))
    n_neg = int(np.sum(lb == 0))
    if n_pos == 0 or n_neg == 0 or n_pos + n_neg != lb.size:
        raise ValueError("labels must contain both binary classes {0, 1}")

    order = np.argsort(-sc, kind="mergesort")
    sc_s = sc[order]
    lb_s = lb[order]

    # Group tied scores cleanly via vectorized cumsum
    distinct_idx = np.where(np.diff(sc_s) != 0.0)[0]
    end_idx = np.concatenate((distinct_idx, [sc_s.size - 1]))
    tps = np.cumsum(lb_s == 1)[end_idx].astype(np.float64)
    fps = np.cumsum(lb_s == 0)[end_idx].astype(np.float64)

    thresholds = np.concatenate(([sc_s[0] + 1.0], sc_s[end_idx], [sc_s[-1] - 1.0]))
    fpr = np.concatenate(([0.0], fps / n_neg, [1.0]))
    fnr = np.concatenate(([1.0], 1.0 - tps / n_pos, [0.0]))
    tpr = 1.0 - fnr
    auc = float(np.trapezoid(tpr, fpr))

    diff = fpr - fnr
    cross_idx = int(np.argmin(np.abs(diff)))
    eer = 0.5 * (float(fpr[cross_idx]) + float(fnr[cross_idx]))
    eer_thresh = float(thresholds[cross_idx])
    for i in range(diff.size - 1):
        if diff[i] <= 0.0 <= diff[i + 1]:
            denom = diff[i + 1] - diff[i]
            if denom > 1e-15:
                frac = -diff[i] / denom
                eer = float(fpr[i] + frac * (fpr[i + 1] - fpr[i]))
                eer_thresh = float(thresholds[i] + frac * (thresholds[i + 1] - thresholds[i]))
            else:
                eer = 0.5 * float(fpr[i] + fnr[i])
                eer_thresh = float(thresholds[i])
            break

    return {
        "eer": eer,
        "eer_threshold": eer_thresh,
        "auc": auc,
        "thresholds": thresholds,
        "fpr": fpr,
        "fnr": fnr,
    }


def compute_min_tdcf(
    cm_scores: np.ndarray,
    cm_labels: np.ndarray,
    *,
    p_spoof: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    c_fa_spoof: float = 10.0,
    p_miss_asv: float = 0.05,
    p_fa_asv: float = 0.01,
    p_fa_spoof_asv: float = 0.20,
    pi_tar: float = 0.99,
) -> dict[str, float]:
    """ASVspoof normalized minimum tandem Detection Cost Function (min-tDCF).

    Follows Kinnunen et al. (IEEE TASLP 2020):
        C1 = P_tar * C_miss * (1 - P_miss_asv) - P_non * C_fa * P_fa_asv
        C2 = P_spoof * C_fa_spoof * P_fa_spoof_asv
        tDCF_norm(theta) = (C1 * P_miss_cm(theta) + C2 * P_fa_cm(theta)) / min(C1, C2)
    Guarantees min_tdcf == 0.0 for a separable perfect CM and <= 1.0 always (default CM = 1.0).
    """
    if not (0.0 < p_spoof < 1.0):
        raise ValueError("p_spoof must lie in (0, 1)")
    if not (0.0 < pi_tar < 1.0):
        raise ValueError("pi_tar must lie in (0, 1)")
    p_tar = (1.0 - p_spoof) * pi_tar
    p_non = (1.0 - p_spoof) * (1.0 - pi_tar)

    c1 = p_tar * c_miss * (1.0 - p_miss_asv) - p_non * c_fa * p_fa_asv
    c2 = p_spoof * c_fa_spoof * p_fa_spoof_asv
    if c1 <= 0.0 or c2 <= 0.0:
        raise ValueError("invalid tDCF operating parameters yielding non-positive C1 or C2")

    roc = compute_roc_eer(cm_scores, cm_labels)
    p_miss_cm = roc["fnr"]
    p_fa_cm = roc["fpr"]
    tdcf_norm = (c1 * p_miss_cm + c2 * p_fa_cm) / min(c1, c2)
    best_idx = int(np.argmin(tdcf_norm))
    return {
        "min_tdcf": float(tdcf_norm[best_idx]),
        "opt_threshold": float(roc["thresholds"][best_idx]),
        "opt_p_miss_cm": float(p_miss_cm[best_idx]),
        "opt_p_fa_cm": float(p_fa_cm[best_idx]),
        "c1": float(c1),
        "c2": float(c2),
        "eer": float(roc["eer"]),
        "auc": float(roc["auc"]),
    }


def extract_segments_from_mask(mask: np.ndarray, hop_s: float = 0.02) -> list[tuple[float, float]]:
    """Convert a 1D binary forged-frame mask (1=spoof) into contiguous [start_s, end_s] intervals."""
    m = np.asarray(mask, dtype=int).ravel()
    if m.size == 0 or hop_s <= 0.0:
        raise ValueError("mask must be non-empty and hop_s > 0")
    segs: list[tuple[float, float]] = []
    in_seg = False
    start_idx = 0
    for idx, val in enumerate(m):
        if val != 0 and not in_seg:
            start_idx = idx
            in_seg = True
        elif val == 0 and in_seg:
            segs.append((start_idx * hop_s, idx * hop_s))
            in_seg = False
    if in_seg:
        segs.append((start_idx * hop_s, m.size * hop_s))
    return segs


def hysteresis_fsm_localize(
    spoof_probs: np.ndarray,
    *,
    tau_high: float = 0.65,
    tau_low: float = 0.40,
    min_frames: int = 2,
) -> np.ndarray:
    """TDLMC-style hysteresis finite-state-machine decoder for PartialSpoof localization.

    Transitions BONAFIDE -> SPOOF when p_t >= tau_high, stays SPOOF while p_t >= tau_low,
    and discards isolated forged blips shorter than min_frames.
    """
    p = np.asarray(spoof_probs, dtype=np.float64).ravel()
    if p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("spoof_probs must be non-empty and finite")
    if not (0.0 <= tau_low <= tau_high <= 1.0):
        raise ValueError("require 0 <= tau_low <= tau_high <= 1")
    if min_frames < 1:
        raise ValueError("min_frames must be >= 1")

    state = 0
    mask = np.zeros(p.size, dtype=int)
    for t in range(p.size):
        if state == 0:
            if p[t] >= tau_high:
                state = 1
        else:
            if p[t] < tau_low:
                state = 0
        mask[t] = state

    if min_frames > 1:
        idx = 0
        while idx < mask.size:
            if mask[idx] == 1:
                end = idx
                while end < mask.size and mask[end] == 1:
                    end += 1
                if (end - idx) < min_frames:
                    mask[idx:end] = 0
                idx = end
            else:
                idx += 1
    return mask


def compute_tfl_metrics(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    *,
    hop_s: float = 0.02,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute PartialSpoof Temporal Forgery Localization metrics.

    Returns frame-level precision/recall/F1/IoU, segment-level F1@iou_threshold,
    segment counts, and mean boundary MAE (ms) on matched segments.
    """
    pm = (np.asarray(pred_mask).ravel() != 0).astype(int)
    tm = (np.asarray(true_mask).ravel() != 0).astype(int)
    if pm.shape != tm.shape or pm.size == 0:
        raise ValueError("pred_mask and true_mask must have identical non-empty 1D shape")

    tp = float(np.sum((pm == 1) & (tm == 1)))
    fp = float(np.sum((pm == 1) & (tm == 0)))
    fn = float(np.sum((pm == 0) & (tm == 1)))
    union = tp + fp + fn

    frame_prec = tp / max(tp + fp, 1.0) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    frame_rec = tp / max(tp + fn, 1.0) if (tp + fn) > 0 else 1.0
    frame_f1 = 2.0 * frame_prec * frame_rec / max(frame_prec + frame_rec, 1e-12)
    frame_iou = (tp / union) if union > 0 else 1.0

    pred_segs = extract_segments_from_mask(pm, hop_s=hop_s)
    true_segs = extract_segments_from_mask(tm, hop_s=hop_s)

    candidates: list[tuple[float, int, int]] = []
    for pi, (ps, pe) in enumerate(pred_segs):
        for ti, (ts, te) in enumerate(true_segs):
            inter = max(0.0, min(pe, te) - max(ps, ts))
            uni = max(pe, te) - min(ps, ts)
            iou = inter / uni if uni > 0.0 else 0.0
            if iou >= iou_threshold:
                candidates.append((iou, pi, ti))
    candidates.sort(key=lambda item: item[0], reverse=True)

    used_p: set[int] = set()
    used_t: set[int] = set()
    boundary_errs_ms: list[float] = []
    matched_ious: list[float] = []
    for iou, pi, ti in candidates:
        if pi not in used_p and ti not in used_t:
            used_p.add(pi)
            used_t.add(ti)
            matched_ious.append(iou)
            ps, pe = pred_segs[pi]
            ts, te = true_segs[ti]
            boundary_errs_ms.append(0.5 * (abs(ps - ts) + abs(pe - te)) * 1000.0)

    n_match = len(matched_ious)
    seg_prec = n_match / len(pred_segs) if pred_segs else (1.0 if not true_segs else 0.0)
    seg_rec = n_match / len(true_segs) if true_segs else 1.0
    seg_f1 = 2.0 * seg_prec * seg_rec / max(seg_prec + seg_rec, 1e-12)
    boundary_mae_ms = float(np.mean(boundary_errs_ms)) if boundary_errs_ms else float("nan")

    return {
        "frame_precision": float(frame_prec),
        "frame_recall": float(frame_rec),
        "frame_f1": float(frame_f1),
        "frame_iou": float(frame_iou),
        "segment_precision": float(seg_prec),
        "segment_recall": float(seg_rec),
        "segment_f1": float(seg_f1),
        "n_pred_segments": float(len(pred_segs)),
        "n_true_segments": float(len(true_segs)),
        "n_matched_segments": float(n_match),
        "boundary_mae_ms": boundary_mae_ms,
    }


def _platt_calibrate_probs(
    logits: np.ndarray,
    labels: np.ndarray,
    eval_logits: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Fit 1D logistic calibration sigmoid(a * z + b) via deterministic Newton steps."""
    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    a, b = 1.0, 0.0
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30.0, 30.0)))
        w = p * (1.0 - p) + 1e-6
        g_a = float(np.sum((p - y) * z)) + 1e-4 * (a - 1.0)
        g_b = float(np.sum(p - y)) + 1e-4 * b
        h_aa = float(np.sum(w * z * z)) + 1e-4
        h_ab = float(np.sum(w * z))
        h_bb = float(np.sum(w)) + 1e-4
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-8:
            break
    ev = np.asarray(eval_logits, dtype=np.float64)
    cal_p = 1.0 / (1.0 + np.exp(-np.clip(a * ev + b, -30.0, 30.0)))
    return float(a), float(b), cal_p


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) on binary probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            idx = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            idx = (p >= edges[i]) & (p < edges[i + 1])
        if np.any(idx):
            ece += float(np.mean(idx)) * abs(float(np.mean(p[idx])) - float(np.mean(y[idx])))
    return float(ece)


def simulate_partial_spoof_cross_domain_collapse(seed: int = 1602) -> dict[str, Any]:
    """Demonstrate why low frame EER hides out-of-domain TFL collapse (arXiv:2507.03468).

    In-domain spliced PartialSpoof vs. out-of-domain smooth neural edit (e.g., LlamaPartialSpoof):
    rank-based frame EER remains deceptively low (~3.7%), yet at the fixed in-domain threshold
    precision/recall/IoU/segment-F1 collapse sharply; SAL/BISL intra-segment modeling +
    hysteresis FSM recovers segment-F1 and low boundary-MAE.
    """
    rng = np.random.default_rng(seed)
    n_utts = 16
    n_frames = 100  # 2.0 s at 20 ms hop
    hop_s = 0.02

    true_masks = np.zeros((n_utts, n_frames), dtype=int)
    id_shortcut_logits = np.zeros((n_utts, n_frames), dtype=np.float64)
    ood_shortcut_logits = np.zeros((n_utts, n_frames), dtype=np.float64)
    ood_sal_logits = np.zeros((n_utts, n_frames), dtype=np.float64)

    for u in range(n_utts):
        s1 = 18 + (u % 5) * 2
        e1 = s1 + 12 + (u % 3) * 2
        s2 = 62 + (u % 4) * 2
        e2 = s2 + 14
        true_masks[u, s1:e1] = 1
        true_masks[u, s2:e2] = 1

        edge = np.zeros(n_frames, dtype=np.float64)
        for idx in (s1, e1 - 1, s2, e2 - 1):
            for off in (-1, 0, 1):
                if 0 <= idx + off < n_frames:
                    edge[idx + off] = max(edge[idx + off], 1.0 if off == 0 else 0.55)
        interior = true_masks[u].astype(np.float64)

        # In-domain: sharp splice boundaries -> shortcut detector achieves ~1.5% EER & high F1
        id_shortcut_logits[u] = (
            -2.1 + 2.9 * interior + 2.4 * edge + rng.normal(0.0, 0.62, size=n_frames)
        )
        # OOD smooth neural edit: edge cue vanishes + mean logit drifts downward by ~1.5
        # Floating-threshold EER stays low (~3-4%), yet fixed in-domain threshold misses most interior!
        ood_shortcut_logits[u] = (
            -3.35 + 2.15 * interior + 0.30 * edge + rng.normal(0.0, 0.58, size=n_frames)
        )
        # SAL/BISL boundary + intra-segment representation resists smooth transitions
        ood_sal_logits[u] = (
            -1.95 + 3.25 * interior + 0.45 * edge + rng.normal(0.0, 0.72, size=n_frames)
        )

    id_roc = compute_roc_eer(id_shortcut_logits.ravel(), true_masks.ravel())
    ood_roc_shortcut = compute_roc_eer(ood_shortcut_logits.ravel(), true_masks.ravel())
    ood_roc_sal = compute_roc_eer(ood_sal_logits.ravel(), true_masks.ravel())
    th_id = float(id_roc["eer_threshold"])

    def _eval_batch(pred_masks: np.ndarray) -> dict[str, float]:
        ious, f1s, sf1s, maes = [], [], [], []
        for u in range(n_utts):
            m = compute_tfl_metrics(pred_masks[u], true_masks[u], hop_s=hop_s, iou_threshold=0.5)
            ious.append(m["frame_iou"])
            f1s.append(m["frame_f1"])
            sf1s.append(m["segment_f1"])
            if math.isfinite(m["boundary_mae_ms"]):
                maes.append(m["boundary_mae_ms"])
        return {
            "frame_iou": float(np.mean(ious)),
            "frame_f1": float(np.mean(f1s)),
            "segment_f1": float(np.mean(sf1s)),
            "boundary_mae_ms": float(np.mean(maes)) if maes else float("nan"),
        }

    id_pred = (id_shortcut_logits >= th_id).astype(int)
    ood_fixed_pred = (ood_shortcut_logits >= th_id).astype(int)

    # Fit Platt scaling on calibration utterances [:4] and evaluate strictly on held-out [4:]
    a_cal, b_cal, ood_shortcut_cal_holdout = _platt_calibrate_probs(
        ood_shortcut_logits[:4], true_masks[:4], ood_shortcut_logits[4:]
    )
    ood_shortcut_raw_p_holdout = 1.0 / (1.0 + np.exp(-(ood_shortcut_logits[4:] - th_id)))
    ece_before = compute_ece(ood_shortcut_raw_p_holdout, true_masks[4:])
    ece_after = compute_ece(ood_shortcut_cal_holdout, true_masks[4:])

    ood_sal_probs = 1.0 / (1.0 + np.exp(-ood_sal_logits))
    ood_sal_fsm_pred = np.zeros_like(true_masks)
    for u in range(n_utts):
        ood_sal_fsm_pred[u] = hysteresis_fsm_localize(
            ood_sal_probs[u], tau_high=0.65, tau_low=0.35, min_frames=3
        )

    return {
        "in_domain_eer": float(id_roc["eer"]),
        "in_domain_threshold": th_id,
        "in_domain_tfl": _eval_batch(id_pred),
        "ood_shortcut_eer": float(ood_roc_shortcut["eer"]),
        "ood_shortcut_fixed_tfl": _eval_batch(ood_fixed_pred),
        "ood_sal_eer": float(ood_roc_sal["eer"]),
        "ood_sal_fsm_tfl": _eval_batch(ood_sal_fsm_pred),
        "ood_ece_before_platt": ece_before,
        "ood_ece_after_platt": ece_after,
        "platt_params": (a_cal, b_cal),
    }


# ---------------------------------------------------------------------------
# Pillar C: Waveform Spread-Spectrum Watermarking, Neural Codec Re-Encoding
#           Washout, Codec-Latent Watermarking & Redwing Graph-Laplacian Token WM
# ---------------------------------------------------------------------------

def watermark_capacity_and_pvalue(
    n_bits: int,
    n_errors: int,
    *,
    bandwidth_hz: float = 2000.0,
    snr_eff_linear: float | None = None,
) -> dict[str, float]:
    """Exact one-sided binomial detection p-value & AWGN/re-encoding channel capacity."""
    if n_bits < 1 or not (0 <= n_errors <= n_bits):
        raise ValueError("require n_bits >= 1 and 0 <= n_errors <= n_bits")
    n_correct = n_bits - n_errors
    ber = n_errors / float(n_bits)
    if n_bits <= 1000:
        tail_sum = sum(math.comb(n_bits, k) for k in range(n_correct, n_bits + 1))
        p_value = math.ldexp(float(tail_sum), -n_bits)
    else:
        # Log-space binomial tail via lgamma + log-sum-exp avoids float overflow for large n_bits
        log_half = -math.log(2.0)
        log_n_fact = math.lgamma(n_bits + 1)
        log_terms = [
            log_n_fact - math.lgamma(k + 1) - math.lgamma(n_bits - k + 1) + n_bits * log_half
            for k in range(n_correct, n_bits + 1)
        ]
        max_lt = max(log_terms)
        p_value = min(1.0, max(0.0, math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)))
    z_score = (n_correct - 0.5 * n_bits) / math.sqrt(0.25 * n_bits)
    out = {
        "n_bits": float(n_bits),
        "n_correct": float(n_correct),
        "n_errors": float(n_errors),
        "ber": float(ber),
        "p_value": float(p_value),
        "z_score": float(z_score),
    }
    if snr_eff_linear is not None:
        if snr_eff_linear < 0.0:
            raise ValueError("snr_eff_linear must be >= 0")
        # Exact Shannon-Hartley AWGN channel capacity: C = B * log2(1 + SNR)
        out["capacity_bps"] = bandwidth_hz * math.log2(1.0 + snr_eff_linear)
    return out


def _bandlimited_pn_matrix(
    n_samples: int,
    n_bits: int,
    key_seed: int,
    sample_rate: int,
    band_hz: tuple[float, float],
) -> np.ndarray:
    """Generate unit-norm psychoacoustically band-limited orthogonalized PN carriers (K, N)."""
    rng = np.random.default_rng(key_seed)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    mask = ((freqs >= band_hz[0]) & (freqs <= band_hz[1])).astype(np.float64)
    raw = rng.standard_normal((n_bits, n_samples))
    specs = np.fft.rfft(raw, axis=1) * mask[None, :]
    carriers = np.fft.irfft(specs, n=n_samples, axis=1)
    for k in range(n_bits):
        v = carriers[k]
        for j in range(k):
            v = v - np.dot(v, carriers[j]) * carriers[j]
        carriers[k] = v / (float(np.linalg.norm(v)) + 1e-12)
    return carriers


def _local_energy_envelope(signal: np.ndarray, win_samples: int = 320) -> np.ndarray:
    """Smooth local RMS auditory-masking envelope (same length as signal)."""
    sq = signal * signal
    kernel = np.ones(win_samples, dtype=np.float64) / float(win_samples)
    env = np.sqrt(np.convolve(sq, kernel, mode="same") + 1e-8)
    return env / (float(np.mean(env)) + 1e-12)


def spread_spectrum_embed(
    signal: np.ndarray,
    bits: np.ndarray | list[int],
    *,
    key_seed: int = 1607,
    alpha: float = 0.024,
    sample_rate: int = 16000,
    band_hz: tuple[float, float] = (3600.0, 6800.0),
) -> tuple[np.ndarray, dict[str, float]]:
    """Embed K bits via psychoacoustically masked high-band spread-spectrum waveform watermark."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    b_arr = np.asarray(bits, dtype=int).ravel()
    if x.size < 512 or b_arr.size < 1 or not np.all((b_arr == 0) | (b_arr == 1)):
        raise ValueError("signal must be >= 512 samples and bits must be binary {0, 1}")
    polar = 2.0 * b_arr - 1.0
    carriers = _bandlimited_pn_matrix(x.size, b_arr.size, key_seed, sample_rate, band_hz)
    env = _local_energy_envelope(x)
    wm_raw = (polar @ carriers) * env
    x_rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    wm_rms = float(np.sqrt(np.mean(wm_raw * wm_raw))) + 1e-12
    wm = wm_raw * (alpha * x_rms / wm_rms)
    y = x + wm
    return y, {"snr_db": compute_snr_db(x, y), "alpha": float(alpha)}


def spread_spectrum_detect(
    signal: np.ndarray,
    n_bits: int,
    *,
    key_seed: int = 1607,
    sample_rate: int = 16000,
    band_hz: tuple[float, float] = (3600.0, 6800.0),
    true_bits: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Matched-filter correlation detector for spread-spectrum waveform watermark."""
    y = np.asarray(signal, dtype=np.float64).ravel()
    carriers = _bandlimited_pn_matrix(y.size, n_bits, key_seed, sample_rate, band_hz)
    freqs = np.fft.rfftfreq(y.size, d=1.0 / sample_rate)
    mask = ((freqs >= band_hz[0]) & (freqs <= band_hz[1])).astype(np.float64)
    y_band = np.fft.irfft(np.fft.rfft(y) * mask, n=y.size)
    corrs = carriers @ y_band
    norm = float(np.linalg.norm(y_band)) + 1e-12
    norm_corrs = corrs / norm
    decoded = (corrs >= 0.0).astype(int)
    res: dict[str, Any] = {
        "decoded_bits": decoded,
        "correlations": norm_corrs,
        "mean_abs_corr": float(np.mean(np.abs(norm_corrs))),
    }
    if true_bits is not None:
        tb = np.asarray(true_bits, dtype=int).ravel()
        n_err = int(np.sum(decoded != tb))
        res.update(watermark_capacity_and_pvalue(n_bits, n_err))
    return res


def _build_codec_basis(n_low_bins: int, latent_dim: int) -> np.ndarray:
    """Orthonormal DCT-II projection matrix (latent_dim, n_low_bins) for perceptual codec."""
    k = np.arange(latent_dim, dtype=np.float64)[:, None]
    n = np.arange(n_low_bins, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * (n + 0.5) * k / float(n_low_bins))
    basis[0] *= 1.0 / math.sqrt(float(n_low_bins))
    if latent_dim > 1:
        basis[1:] *= math.sqrt(2.0 / float(n_low_bins))
    return basis


def _build_trained_rvq_codebooks(
    lat_norm: np.ndarray,
    n_codebooks: int,
    codebook_size: int,
    seed: int,
) -> list[np.ndarray]:
    """Build deterministic residual-adapted RVQ codebooks (fast k-means++ style initialization)."""
    rng = np.random.default_rng(seed)
    n_frames, dim = lat_norm.shape
    residual = lat_norm.copy()
    cbs: list[np.ndarray] = []
    for q in range(n_codebooks):
        # Sample subset of residual frames + small deterministic jitter (models unseen codec mismatch)
        pick = rng.choice(n_frames, size=codebook_size, replace=(n_frames < codebook_size))
        std_r = float(np.std(residual)) + 1e-6
        cb = residual[pick] + rng.normal(0.0, 0.14 * std_r, size=(codebook_size, dim))
        # One fast Lloyd refinement pass for realistic RVQ fidelity
        dists = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=-1)
        for c_id in range(codebook_size):
            members = residual[assign == c_id]
            if members.shape[0] > 0:
                cb[c_id] = np.mean(members, axis=0)
        cbs.append(cb)
        # Update residual for next RVQ stage
        dists2 = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        idx2 = np.argmin(dists2, axis=-1)
        residual = residual - cb[idx2]
    return cbs


def simulate_neural_codec_reencode(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_codebooks: int = 4,
    codebook_size: int = 32,
    latent_dim: int = 16,
    cutoff_hz: float = 3200.0,
    seed: int = 1603,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy neural RVQ audio codec bottleneck (encode -> RVQ -> resynthesize).

    Models the core washout physics of EnCodec/DAC/Mimi:
      1. Projects scale-normalized perceptual log-magnitude STFT frames below cutoff_hz
         into a compact latent manifold.
      2. Quantizes latents via multi-stage RVQ (ch00.rvq_encode_decode).
      3. Re-synthesizes high-band harmonics/texture with fresh vocoder phase, erasing
         post-hoc waveform watermarks hidden above cutoff_hz (AudioMarkBench effect).
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    pad = n_fft
    x_pad = np.pad(x, (pad, pad), mode="constant")
    spec = stft_1d(x_pad, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    low_bins = int(np.sum(freqs <= cutoff_hz))
    mag = np.abs(spec)
    phase = np.angle(spec)

    # Scale-normalized perceptual log floor prevents silence-bin noise amplification
    mag_ref = float(np.mean(mag[:low_bins, :])) + 1e-8
    floor = 0.25 * mag_ref
    log_mag_low = np.log(mag[:low_bins, :] + floor)
    mean_profile = np.mean(log_mag_low, axis=1, keepdims=True)
    centered = log_mag_low - mean_profile

    basis = _build_codec_basis(low_bins, latent_dim)
    latents = (basis @ centered).T  # (T, D)
    fine_harmonic_residual = centered - (basis.T @ latents.T)

    lat_scale = float(np.std(latents)) + 1e-8
    lat_norm = latents / lat_scale

    cbs = _build_trained_rvq_codebooks(lat_norm, n_codebooks, codebook_size, seed=seed)
    indices, recon_norm = rvq_encode_decode(lat_norm, cbs)
    recon_lat = recon_norm * lat_scale
    recon_log_mag_low = (basis.T @ recon_lat.T) + 0.85 * fine_harmonic_residual + mean_profile
    recon_mag_low = np.maximum(np.exp(recon_log_mag_low) - floor, 0.0)

    rng = np.random.default_rng(seed + 77)
    recon_mag = np.zeros_like(mag)
    recon_mag[:low_bins, :] = recon_mag_low
    edge_energy = np.mean(recon_mag_low[max(0, low_bins - 6) : low_bins, :], axis=0, keepdims=True)
    hi_bins = mag.shape[0] - low_bins
    rolloff = np.exp(-np.linspace(0.5, 4.0, hi_bins))[:, None]
    recon_mag[low_bins:, :] = 0.25 * edge_energy * rolloff

    recon_phase = phase.copy()
    recon_phase[:low_bins, :] += rng.normal(0.0, 0.025, size=recon_phase[:low_bins, :].shape)
    recon_phase[low_bins:, :] = rng.uniform(-math.pi, math.pi, size=recon_phase[low_bins:, :].shape)

    recon_spec = recon_mag * np.exp(1j * recon_phase)
    y_pad = istft_1d(recon_spec, hop_length=hop_length, win_length=n_fft, length=x_pad.size)
    y = y_pad[pad : pad + x.size]
    if y.size < x.size:
        y = np.pad(y, (0, x.size - y.size))

    return y, {
        "n_frames": int(spec.shape[1]),
        "n_codebooks": int(n_codebooks),
        "codebook_size": int(codebook_size),
        "latent_dim": int(latent_dim),
        "rvq_mse": float(np.mean((lat_norm - recon_norm) ** 2)),
        "snr_db": compute_snr_db(x, y),
        "indices": indices,
        "latents": latents,
    }


def codec_latent_watermark_embed_and_detect(
    signal: np.ndarray,
    bits: np.ndarray | list[int],
    *,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    latent_dim: int = 16,
    cutoff_hz: float = 3200.0,
    margin_delta: float = 0.72,
    key_seed: int = 1609,
    reencode_seed: int = 1699,
    reencode_codebooks: int = 4,
    reencode_codebook_size: int = 32,
    extra_noise_snr_db: float | None = 18.0,
) -> dict[str, Any]:
    """Codec-latent watermarking (Latent-Mark / DeltaMark) surviving unseen RVQ re-encoding.

    Uses informed dirty-paper (STDM) embedding inside the scale-normalized perceptual
    codec latent subspace BEFORE waveform synthesis: cancels host projections along K
    secret orthonormal latent directions and sets signed target margins +/- margin_delta.
    Achieves >20 dB perceptual SNR while surviving an UNSEEN RVQ codec + additive noise.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    b_arr = np.asarray(bits, dtype=int).ravel()
    n_bits = b_arr.size
    polar = 2.0 * b_arr - 1.0

    pad = n_fft
    x_pad = np.pad(x, (pad, pad), mode="constant")
    spec = stft_1d(x_pad, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    low_bins = int(np.sum(freqs <= cutoff_hz))
    mag = np.abs(spec)
    phase = np.angle(spec)
    n_frames = spec.shape[1]

    # Mid-order perceptual DCT modes (2..11) inside the codec bottleneck:
    # preserved by RVQ re-encoding with strictly positive multiplicative gain (zero clipping!).
    wm_dims = slice(2, min(12, latent_dim))
    d_sub = wm_dims.stop - wm_dims.start
    basis = _build_codec_basis(low_bins, latent_dim)
    sub_basis = basis[wm_dims, :]  # (d_sub, low_bins)

    def _extract_block_latents(sig: np.ndarray, block_len: int = 4) -> tuple[np.ndarray, int]:
        sig_p = np.pad(sig, (pad, pad), mode="constant")
        sp = stft_1d(sig_p, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
        m_lo = np.abs(sp[:low_bins, :])
        m_ref = float(np.mean(m_lo)) + 1e-8
        lm = np.log(m_lo / m_ref + 0.35)
        lm_c = lm - np.mean(lm, axis=1, keepdims=True)
        lat = (sub_basis @ lm_c).T  # (T, d_sub)
        n_blk = lat.shape[0] // block_len
        blk = lat[: n_blk * block_len].reshape(n_blk, block_len, d_sub).mean(axis=1)
        return blk, n_blk

    block_len = 4
    blk_host, n_blk = _extract_block_latents(x, block_len=block_len)
    z_host = blk_host.ravel()
    if z_host.size < n_bits:
        raise ValueError("insufficient latent degrees of freedom for requested n_bits")

    rng_key = np.random.default_rng(key_seed)
    raw_pat = rng_key.standard_normal((n_bits, n_blk, d_sub))
    raw_pat -= np.mean(raw_pat, axis=1, keepdims=True)
    q_mat, _ = np.linalg.qr(raw_pat.reshape(n_bits, -1).T)
    patterns = q_mat[:, :n_bits].T  # (K, n_blk * d_sub)

    cur_proj = patterns @ z_host
    target_proj = polar * float(margin_delta)
    delta_blk = ((target_proj - cur_proj) @ patterns).reshape(n_blk, d_sub)

    frame_delta = np.zeros((n_frames, d_sub), dtype=np.float64)
    for b_idx in range(n_blk):
        frame_delta[b_idx * block_len : (b_idx + 1) * block_len, :] = delta_blk[b_idx]

    mag_lo = mag[:low_bins, :]
    mag_ref = float(np.mean(mag_lo)) + 1e-8
    delta_lm = np.clip(sub_basis.T @ frame_delta.T, -0.45, 0.45)
    recon_mag = mag.copy()
    recon_mag[:low_bins, :] = np.maximum(mag_lo * np.exp(delta_lm) + 0.35 * mag_ref * (np.exp(delta_lm) - 1.0), 1e-6)

    y_wm_pad = istft_1d(recon_mag * np.exp(1j * phase), hop_length=hop_length, win_length=n_fft, length=x_pad.size)
    y_wm = y_wm_pad[pad : pad + x.size]
    if y_wm.size < x.size:
        y_wm = np.pad(y_wm, (0, x.size - y_wm.size))

    y_reenc, codec_info = simulate_neural_codec_reencode(
        y_wm,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_codebooks=reencode_codebooks,
        codebook_size=reencode_codebook_size,
        latent_dim=latent_dim,
        cutoff_hz=cutoff_hz,
        seed=reencode_seed,
    )
    y_attacked = y_reenc.copy()
    if extra_noise_snr_db is not None:
        rng_n = np.random.default_rng(reencode_seed + 13)
        noise = rng_n.standard_normal(y_attacked.size)
        p_sig = float(np.mean(y_attacked ** 2)) + 1e-12
        p_n = float(np.mean(noise ** 2)) + 1e-12
        y_attacked = y_attacked + noise * math.sqrt(p_sig / (p_n * (10.0 ** (extra_noise_snr_db / 10.0))))

    def _detect_from_wave(sig: np.ndarray) -> dict[str, Any]:
        blk_obs, _ = _extract_block_latents(sig, block_len=block_len)
        scores = patterns @ blk_obs.ravel()
        dec = (scores >= 0.0).astype(int)
        n_err = int(np.sum(dec != b_arr))
        stats = watermark_capacity_and_pvalue(n_bits, n_err)
        stats["decoded_bits"] = dec
        return stats

    return {
        "watermarked_signal": y_wm,
        "reencoded_signal": y_attacked,
        "embed_snr_db": compute_snr_db(x, y_wm),
        "reencode_snr_db": compute_snr_db(y_wm, y_attacked),
        "clean_detection": _detect_from_wave(y_wm),
        "reencoded_detection": _detect_from_wave(y_attacked),
        "codec_rvq_mse": float(codec_info["rvq_mse"]),
    }


def redwing_graph_laplacian_watermark(
    vocab_size: int = 32,
    n_clusters: int = 4,
    intra_prob: float = 0.90,
    stay_prob: float = 0.40,
    seq_len: int = 240,
    logit_bias: float = 1.6,
    retok_steps: int = 2,
    seed: int = 1610,
) -> dict[str, Any]:
    """Graph-Laplacian spectral token watermark (Redwing, arXiv:2609.33774).

    Models discrete speech token streams under a lazy Markov retokenization channel
    P = (1 - gamma) * I + gamma * D^{-1} A.
    Verifies exact spectral decay E[v_2(X_t)] = (1 - gamma * lambda_2)^t v_2(X_0) and proves
    Redwing Fiedler partitioning endures where naive random hash green-lists collapse.
    """
    if vocab_size < 8 or vocab_size % n_clusters != 0:
        raise ValueError("vocab_size must be >= 8 and divisible by n_clusters")
    if not (0.0 < stay_prob < 1.0) or not (0.0 < intra_prob < 1.0):
        raise ValueError("stay_prob and intra_prob must lie in (0, 1)")

    rng = np.random.default_rng(seed)
    c_size = vocab_size // n_clusters

    a_mat = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    for i in range(vocab_size):
        ci = i // c_size
        for j in range(vocab_size):
            if i == j:
                continue
            cj = j // c_size
            if ci == cj:
                a_mat[i, j] = intra_prob / max(c_size - 1, 1)
            elif abs(ci - cj) == 1:
                a_mat[i, j] = (1.0 - intra_prob) * 0.8 / max(c_size, 1)
            else:
                a_mat[i, j] = (1.0 - intra_prob) * 0.2 / max(vocab_size - c_size, 1)
    a_mat = 0.5 * (a_mat + a_mat.T)
    deg = np.sum(a_mat, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    l_sym = np.eye(vocab_size) - d_inv_sqrt @ a_mat @ d_inv_sqrt

    eigvals, eigvecs = np.linalg.eigh(l_sym)
    lambda_2 = float(eigvals[1])
    u2 = eigvecs[:, 1]
    gamma = 1.0 - stay_prob
    p_retok = (1.0 - gamma) * np.eye(vocab_size) + gamma * (np.diag(1.0 / deg) @ a_mat)

    v2 = (1.0 / np.sqrt(deg)) * u2
    v2 = v2 / np.linalg.norm(v2)
    p_power = np.linalg.matrix_power(p_retok, retok_steps)
    decay_theoretical = (1.0 - gamma * lambda_2) ** retok_steps
    spectral_residual = float(np.linalg.norm(p_power @ v2 - decay_theoretical * v2))

    order_redwing = np.argsort(v2)
    green_redwing = np.zeros(vocab_size, dtype=int)
    green_redwing[order_redwing[vocab_size // 2 :]] = 1

    perm = rng.permutation(vocab_size)
    green_hash = np.zeros(vocab_size, dtype=int)
    green_hash[perm[: vocab_size // 2]] = 1

    def _dirichlet(g: np.ndarray) -> float:
        g_c = g.astype(np.float64) - np.mean(g)
        return float((g_c @ l_sym @ g_c) / max(float(g_c @ g_c), 1e-12))

    def _run_channel(green_mask: np.ndarray, stream_seed: int) -> dict[str, float]:
        srng = np.random.default_rng(stream_seed)
        base_logits = srng.normal(0.0, 0.8, size=(seq_len, vocab_size))
        wm_logits = base_logits + logit_bias * green_mask[None, :]
        probs = stable_softmax(wm_logits, axis=-1)
        cdf = np.cumsum(probs, axis=-1)
        toks_clean = np.argmax(cdf >= srng.random(seq_len)[:, None], axis=-1)

        toks_retok = toks_clean.copy()
        for _ in range(retok_steps):
            rcdf = np.cumsum(p_retok[toks_retok], axis=-1)
            toks_retok = np.argmax(rcdf >= srng.random(seq_len)[:, None], axis=-1)

        token_change_rate = float(np.mean(toks_retok != toks_clean))
        clean_green = int(np.sum(green_mask[toks_clean]))
        retok_green = int(np.sum(green_mask[toks_retok]))
        z_clean = (clean_green - 0.5 * seq_len) / math.sqrt(0.25 * seq_len)
        z_retok = (retok_green - 0.5 * seq_len) / math.sqrt(0.25 * seq_len)
        return {
            "token_change_rate": token_change_rate,
            "clean_green_frac": clean_green / float(seq_len),
            "retok_green_frac": retok_green / float(seq_len),
            "z_clean": float(z_clean),
            "z_retok": float(z_retok),
            "p_clean": float(0.5 * math.erfc(z_clean / math.sqrt(2.0))),
            "p_retok": float(0.5 * math.erfc(z_retok / math.sqrt(2.0))),
        }

    return {
        "lambda_2": lambda_2,
        "gamma": gamma,
        "decay_theoretical": float(decay_theoretical),
        "spectral_eigen_residual": spectral_residual,
        "dirichlet_redwing": _dirichlet(green_redwing),
        "dirichlet_hash": _dirichlet(green_hash),
        "redwing": _run_channel(green_redwing, seed + 1),
        "naive_hash": _run_channel(green_hash, seed + 2),
    }


# ---------------------------------------------------------------------------
# Pillar D: Neural Audio Fingerprinting (PeakNetFP, arXiv:2506.21086)
# ---------------------------------------------------------------------------

def extract_spectral_peaks(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    f_min_hz: float = 200.0,
    f_max_hz: float = 5500.0,
    neighborhood: tuple[int, int] = (3, 4),
    top_k: int = 16,
) -> np.ndarray:
    """Vectorized sparse 2D time-frequency constellation peak extractor -> (M, 3) [frame, bin, log_mag]."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    spec = stft_1d(x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    log_mag = np.log(np.abs(spec) + 1e-6)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    b_lo = int(np.searchsorted(freqs, f_min_hz))
    b_hi = int(np.searchsorted(freqs, f_max_hz))
    sub = log_mag[b_lo:b_hi, :]
    n_f, n_t = sub.shape
    df, dt = neighborhood
    if n_f <= 2 * df or n_t <= 2 * dt:
        return np.zeros((0, 3), dtype=np.float64)

    f_win = np.lib.stride_tricks.sliding_window_view(sub, 2 * df + 1, axis=0)
    max_f = np.max(f_win, axis=-1)
    ft_win = np.lib.stride_tricks.sliding_window_view(max_f, 2 * dt + 1, axis=1)
    local_max = np.max(ft_win, axis=-1)

    center = sub[df : n_f - df, dt : n_t - dt]
    peak_floor = float(np.max(center)) - 3.0
    is_peak = (center >= local_max - 1e-12) & (center >= peak_floor)
    f_idx, t_idx = np.where(is_peak)
    if f_idx.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    vals = center[f_idx, t_idx]
    order = np.argsort(-vals)[:top_k]
    out = np.column_stack((t_idx[order] + dt, f_idx[order] + b_lo + df, vals[order])).astype(np.float64)
    chron = np.lexsort((out[:, 1], out[:, 0]))
    return out[chron]


def build_peak_landmark_hashes(
    peaks: np.ndarray,
    *,
    fan_out: int = 5,
    dt_range: tuple[int, int] = (2, 24),
    freq_quant: int = 2,
    ratio_quant: float = 0.28,
) -> dict[str, set[tuple[int, ...]]]:
    """Build classical exact-dt Shazam hashes AND PeakNetFP time-scale-invariant triad hashes.

    PeakNetFP-style geometric triads evaluate all ordered sparse constellation triples
    (i < j < k) with distinct timestamps and encode (f1_q, f2_q, f3_q, round(log((t3-t1)/(t2-t1)) / ratio_quant)),
    which is strictly invariant to uniform pitch-preserving time-stretching t' = s * t.
    """
    p = np.asarray(peaks, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("peaks must have shape (M, 3)")
    shazam_hashes: set[tuple[int, ...]] = set()
    peaknet_triads: set[tuple[int, ...]] = set()

    n_p = p.shape[0]
    times = p[:, 0].astype(int)
    fqs = (p[:, 1].astype(int)) // freq_quant

    for i in range(n_p):
        t1, f1 = int(times[i]), int(fqs[i])
        shazam_cnt = 0
        for j in range(i + 1, n_p):
            dt1 = int(times[j]) - t1
            f2 = int(fqs[j])
            if dt_range[0] <= dt1 <= dt_range[1] and shazam_cnt < fan_out:
                shazam_hashes.add((f1, f2, dt1))
                shazam_cnt += 1
            if dt1 >= 3:
                for k in range(j + 1, n_p):
                    dt2 = int(times[k]) - t1
                    if dt2 > dt1 + 2:
                        ratio_bin = int(round(math.log(dt2 / float(dt1)) / ratio_quant))
                        peaknet_triads.add((f1, f2, int(fqs[k]), ratio_bin))

    return {"shazam": shazam_hashes, "peaknet_invariant": peaknet_triads}


def time_stretch_signal(
    signal: np.ndarray,
    rate: float,
    *,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """Pure-NumPy pitch-preserving STFT phase-vocoder time-stretch (rate > 1 = faster/shorter)."""
    if rate <= 0.0 or not math.isfinite(rate):
        raise ValueError("rate must be finite and > 0")
    x = np.asarray(signal, dtype=np.float64).ravel()
    if abs(rate - 1.0) < 1e-12:
        return x.copy()
    spec = stft_1d(x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    n_bins, n_frames = spec.shape
    time_steps = np.arange(0.0, n_frames - 1.0, rate, dtype=np.float64)
    n_out = time_steps.size
    out_spec = np.zeros((n_bins, n_out), dtype=np.complex128)
    omega = 2.0 * math.pi * hop_length * np.arange(n_bins, dtype=np.float64) / float(n_fft)
    phase_acc = np.angle(spec[:, 0])

    for idx, t_pos in enumerate(time_steps):
        k0 = int(math.floor(t_pos))
        k1 = min(k0 + 1, n_frames - 1)
        frac = t_pos - k0
        mag = (1.0 - frac) * np.abs(spec[:, k0]) + frac * np.abs(spec[:, k1])
        dphi = np.angle(spec[:, k1]) - np.angle(spec[:, k0]) - omega
        dphi = dphi - 2.0 * math.pi * np.round(dphi / (2.0 * math.pi))
        phase_acc = phase_acc + omega + dphi
        out_spec[:, idx] = mag * np.exp(1j * phase_acc)

    return istft_1d(out_spec, hop_length=hop_length, win_length=n_fft)


def evaluate_fingerprint_retrieval(
    db_signals: list[np.ndarray],
    stretch_rates: list[float],
    *,
    snr_db: float = 12.0,
    sample_rate: int = 16000,
    seed: int = 1612,
) -> dict[str, Any]:
    """Benchmark classical exact-dt Shazam vs. PeakNetFP scale-invariant triads under time-stretch."""
    if len(db_signals) < 2:
        raise ValueError("need at least 2 database tracks")
    rng = np.random.default_rng(seed)
    db_index = [
        build_peak_landmark_hashes(extract_spectral_peaks(sig, sample_rate=sample_rate))
        for sig in db_signals
    ]

    per_rate: list[dict[str, float]] = []
    for rate in stretch_rates:
        shazam_hits = 0
        peaknet_hits = 0
        for track_id, sig in enumerate(db_signals):
            q_sig = time_stretch_signal(sig, rate=rate)
            noise = rng.standard_normal(q_sig.size)
            p_sig = float(np.mean(q_sig * q_sig)) + 1e-12
            p_n = float(np.mean(noise * noise)) + 1e-12
            q_noisy = q_sig + noise * math.sqrt(p_sig / (p_n * (10.0 ** (snr_db / 10.0))))

            q_hashes = build_peak_landmark_hashes(extract_spectral_peaks(q_noisy, sample_rate=sample_rate))
            s_scores = [len(q_hashes["shazam"] & entry["shazam"]) for entry in db_index]
            p_scores = [
                len(q_hashes["peaknet_invariant"] & entry["peaknet_invariant"]) for entry in db_index
            ]
            if max(s_scores) > 0 and int(np.argmax(s_scores)) == track_id:
                shazam_hits += 1
            if max(p_scores) > 0 and int(np.argmax(p_scores)) == track_id:
                peaknet_hits += 1

        n_tracks = float(len(db_signals))
        per_rate.append(
            {
                "rate": float(rate),
                "shazam_top1": shazam_hits / n_tracks,
                "peaknet_top1": peaknet_hits / n_tracks,
            }
        )

    return {
        "n_tracks": len(db_signals),
        "snr_db": float(snr_db),
        "per_rate": per_rate,
        "mean_shazam_top1": float(np.mean([r["shazam_top1"] for r in per_rate])),
        "mean_peaknet_top1": float(np.mean([r["peaknet_top1"] for r in per_rate])),
    }


# ---------------------------------------------------------------------------
# Pillar E: Voice Privacy (McAdams LPC Pole Warping) & 2026-12 Compliance Audit
# ---------------------------------------------------------------------------

def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Solve Yule-Walker Toeplitz system returning LPC polynomial a = [1, a_1, ..., a_P]."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0])
    if err <= 1e-12:
        return a
    for m in range(1, order + 1):
        acc = float(r[m]) + float(np.dot(a[1:m], r[m - 1 : 0 : -1]))
        refl = max(-0.985, min(0.985, -acc / max(err, 1e-12)))
        a_prev = a[1:m].copy()
        a[1:m] = a_prev + refl * a_prev[::-1]
        a[m] = refl
        err *= max(1.0 - refl * refl, 1e-8)
    return a


def mcadams_anonymize(
    signal: np.ndarray,
    *,
    alpha: float = 0.80,
    lpc_order: int = 12,
    frame_len: int = 320,
    hop_length: int = 160,
) -> np.ndarray:
    """VoicePrivacy McAdams coefficient voice anonymization via FFT-accelerated LPC pole warping.

    Applies the exact vocal-tract pole-warping transfer function H(w) = A(w) / A_warped(w)
    where complex conjugate LPC pole angles transform as phi_k -> phi_k^alpha (preserving r_k).
    Strictly reduces to the exact identity operator at alpha = 1.0 (max error < 1e-13).
    """
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError("alpha must be finite and > 0")
    if lpc_order < 2 or hop_length < 1 or frame_len < lpc_order + 4:
        raise ValueError("invalid LPC frame parameters")
    x = np.asarray(signal, dtype=np.float64).ravel()
    if x.size < frame_len:
        raise ValueError("signal shorter than frame_len")

    pad = frame_len
    x_pad = np.pad(x, (pad, pad), mode="constant")
    win = hann_window(frame_len, periodic=True)
    n_frames = 1 + (x_pad.size - frame_len) // hop_length
    n_fft = max(512, 1 << (frame_len - 1).bit_length())
    out_pad = np.zeros_like(x_pad)
    w_sum = np.zeros_like(x_pad)

    is_identity = abs(alpha - 1.0) < 1e-12

    for ell in range(n_frames):
        s0 = ell * hop_length
        frame = x_pad[s0 : s0 + frame_len] * win
        energy = float(np.dot(frame, frame))
        if energy < 1e-12 or is_identity:
            y_frame = frame
        else:
            ac = np.correlate(frame, frame, mode="full")[frame_len - 1 : frame_len + lpc_order]
            ac[0] *= 1.0 + 1e-5
            a = _levinson_durbin(ac, lpc_order)
            poles = np.roots(a)
            # Vectorized pole angle warping: keep real poles, warp complex conjugate angles
            r_p = np.minimum(np.abs(poles), 0.975)
            ang = np.angle(poles)
            is_real = np.abs(poles.imag) < 1e-9
            phi_new = np.clip(np.abs(ang) ** alpha, 0.04, math.pi - 0.04)
            warped = np.where(
                is_real,
                poles.real.astype(np.complex128),
                r_p * np.exp(1j * np.sign(ang) * phi_new),
            )
            a_warped = np.real(np.poly(warped))

            # Exact frequency-domain vocal-tract pole-transfer filtering (fast & aliasing-free)
            x_spec = np.fft.rfft(frame, n=n_fft)
            a_spec = np.fft.rfft(a, n=n_fft)
            aw_spec = np.fft.rfft(a_warped, n=n_fft)
            y_frame = np.fft.irfft(x_spec * (a_spec / aw_spec), n=n_fft)[:frame_len]

            rms_in = math.sqrt(energy / frame_len)
            rms_out = float(np.sqrt(np.mean(y_frame * y_frame))) + 1e-12
            y_frame = y_frame * (rms_in / rms_out)

        out_pad[s0 : s0 + frame_len] += y_frame
        w_sum[s0 : s0 + frame_len] += win

    nz = w_sum > 1e-12
    out_pad[nz] /= w_sum[nz]
    return out_pad[pad : pad + x.size]


def _speaker_mel_profile(sig: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Mean-centered 64-bin log-Mel spectral envelope proxy for ASV cosine verification."""
    lm = log_mel_spectrogram(sig, sample_rate=sample_rate, n_fft=400, hop_length=160, n_mels=64)
    energy = np.mean(lm, axis=0)
    active = lm[:, energy >= float(np.percentile(energy, 50))]
    vec = np.mean(active, axis=1)
    vec = vec - np.mean(vec)
    return vec / (float(np.linalg.norm(vec)) + 1e-12)


def evaluate_mcadams_privacy_utility_curve(
    enroll_a: list[np.ndarray],
    trials_a: list[np.ndarray],
    trials_impostor: list[np.ndarray],
    alphas: list[float],
    *,
    sample_rate: int = 16000,
) -> list[dict[str, float]]:
    """Trace VoicePrivacy ignorant-attacker ASV EER (up) vs. intelligibility proxy (down).

    Follows the VoicePrivacy Challenge protocol: the ASV verifier enrolls on ORIGINAL
    speaker A recordings and scores ANONYMIZED trials from speaker A (target=1) against
    ORIGINAL impostor trials from other speakers (nontarget=0).
    """
    if not enroll_a or not trials_a or not trials_impostor:
        raise ValueError("enroll_a, trials_a, and trials_impostor must be non-empty")
    ref_emb = np.mean([_speaker_mel_profile(s, sample_rate) for s in enroll_a], axis=0)
    ref_emb = ref_emb / (float(np.linalg.norm(ref_emb)) + 1e-12)
    imp_scores = [float(np.dot(ref_emb, _speaker_mel_profile(s, sample_rate))) for s in trials_impostor]
    orig_embs_a = [_speaker_mel_profile(s, sample_rate) for s in trials_a]
    orig_envs_a = [_local_energy_envelope(s, win_samples=320) for s in trials_a]

    rows: list[dict[str, float]] = []
    for alpha in alphas:
        target_scores: list[float] = []
        intel_vals: list[float] = []
        for idx, s in enumerate(trials_a):
            anon = mcadams_anonymize(s, alpha=float(alpha))
            emb = _speaker_mel_profile(anon, sample_rate)
            target_scores.append(float(np.dot(ref_emb, emb)))
            env_anon = _local_energy_envelope(anon, win_samples=320)
            c_env = max(0.0, float(np.corrcoef(orig_envs_a[idx], env_anon)[0, 1]))
            c_spec = max(0.0, float(np.dot(orig_embs_a[idx], emb)))
            # Syllabic envelope preserves rhythm/voicing while formant shift degrades ASR utility
            intel_vals.append(0.55 * c_env + 0.45 * c_spec)

        all_scores = np.asarray(target_scores + imp_scores, dtype=np.float64)
        all_labels = np.asarray([1] * len(target_scores) + [0] * len(imp_scores), dtype=int)
        roc = compute_roc_eer(all_scores, all_labels)
        rows.append(
            {
                "alpha": float(alpha),
                "asv_eer": float(roc["eer"]),
                "same_spk_cosine": float(np.mean(target_scores)),
                "impostor_cosine": float(np.mean(imp_scores)),
                "intelligibility_proxy": float(np.mean(intel_vals)),
            }
        )
    return rows


def audit_global_audio_compliance(
    profile: dict[str, Any],
    *,
    as_of_date: str = "2026-12-07",
) -> dict[str, Any]:
    """Deterministic global audio AI regulatory compliance auditor anchored to 2026-12-07.

    Verified statutory baselines as of 2026-12-07:
      - EU AI Act Art. 5 (in force 2025-02-02): bans workplace/education emotion recognition.
      - EU AI Act Art. 50 (in force 2026-08-02; legacy model grace expired 2026-12-02):
        mandates dual-layer machine-readable marking (C2PA + robust watermark) & AI disclosure;
        max penalty EUR 15M or 3% global annual turnover.
      - China CAC Labeling Measures & GB 45438-2025 (in force 2025-09-01):
        explicit audible/visible notice + implicit metadata header surviving export.
      - US FCC TCPA (Feb 2024 ruling + 2025-2026 rules): outbound AI voice calls require
        prior express consent ($500-$1,500 statutory damages per call).
      - US Illinois BIPA Sec. 15: written consent + retention schedule for voiceprint biometrics.
      - US Tennessee ELVIS Act (in force 2024-07-01): property right over unauthorized voice clones.
      - US Federal NO FAKES Act (S.4591 / H.R.8915): passed Senate Judiciary unanimously
        2026-06-18, STILL PENDING FULL CONGRESSIONAL PASSAGE as of 2026-12-07 (NOT YET LAW).
    """
    regions = {str(r).upper() for r in profile.get("regions", [])}
    findings: list[dict[str, str]] = []
    advisories: list[dict[str, str]] = []

    if "EU" in regions:
        if profile.get("emotion_recognition") and profile.get("context") in {"workplace", "education"}:
            findings.append(
                {
                    "statute": "EU AI Act Art. 5 (in force 2025-02-02)",
                    "severity": "PROHIBITED",
                    "issue": "Emotion recognition in workplace or educational settings is strictly banned.",
                }
            )
        if profile.get("generates_synthetic_audio"):
            has_dual_mark = bool(profile.get("has_c2pa_metadata")) and bool(
                profile.get("has_robust_watermark")
            )
            if not has_dual_mark:
                findings.append(
                    {
                        "statute": "EU AI Act Art. 50(2) (in force 2026-08-02; grace expired 2026-12-02)",
                        "severity": "NON_COMPLIANT",
                        "issue": "Missing dual-layer C2PA metadata + robust machine-readable audio watermark.",
                    }
                )
        if profile.get("is_conversational_agent") and not profile.get("discloses_ai_at_onset"):
            findings.append(
                {
                    "statute": "EU AI Act Art. 50(1) (in force 2026-08-02)",
                    "severity": "NON_COMPLIANT",
                    "issue": "Voice agent must disclose artificial nature at the point of interaction.",
                }
            )

    if "CN" in regions:
        if profile.get("generates_synthetic_audio"):
            if not (profile.get("has_explicit_notice") and profile.get("has_gb45438_implicit_metadata")):
                findings.append(
                    {
                        "statute": "China CAC Labeling Measures & GB 45438-2025 (in force 2025-09-01)",
                        "severity": "NON_COMPLIANT",
                        "issue": "Requires both explicit user-facing notice and GB 45438-2025 implicit metadata.",
                    }
                )

    if "US" in regions:
        if profile.get("outbound_ai_calls") and not profile.get("prior_express_consent"):
            findings.append(
                {
                    "statute": "US FCC TCPA AI Voice Ruling ($500-$1,500/call)",
                    "severity": "NON_COMPLIANT",
                    "issue": "Outbound AI-synthesized voice calls require prior express consent.",
                }
            )
        if profile.get("stores_voiceprint_biometrics") and not profile.get("bipa_written_release"):
            findings.append(
                {
                    "statute": "Illinois BIPA Section 15",
                    "severity": "NON_COMPLIANT",
                    "issue": "Collecting/storing voiceprint biometrics requires written release and retention policy.",
                }
            )
        if profile.get("clones_third_party_voice") and not profile.get("voice_rights_license"):
            findings.append(
                {
                    "statute": "Tennessee ELVIS Act (in force 2024-07-01)",
                    "severity": "NON_COMPLIANT",
                    "issue": "Unauthorized commercial AI voice cloning violates state voice publicity rights.",
                }
            )
            advisories.append(
                {
                    "bill": "US Federal NO FAKES Act (S.4591 / H.R.8915)",
                    "status": "PENDING_NOT_ENACTED",
                    "note": (
                        "Unanimously passed Senate Judiciary on 2026-06-18; still pending full "
                        "Congressional passage as of 2026-12-07 (prepare DMCA-style takedown hooks)."
                    ),
                }
            )

    if any(f["severity"] == "PROHIBITED" for f in findings):
        verdict = "PROHIBITED"
    elif findings:
        verdict = "NON_COMPLIANT"
    else:
        verdict = "COMPLIANT"

    return {
        "as_of_date": as_of_date,
        "verdict": verdict,
        "n_violations": len(findings),
        "violations": findings,
        "pending_legislation_advisories": advisories,
        "no_fakes_act_status": "PENDING_NOT_ENACTED",
    }
