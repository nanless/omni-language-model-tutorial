"""Chapter 17 core sub-module 2: Anti-spoofing EER/min-tDCF, TFL & hysteresis FSM.

Textbook anchor: Chapter 17 §17.2 (Eq. 17-5..16-12) & §17.4.2 (Eq. 17-23..16-25)
  - §17.2.2: Exact ROC/EER and ASVspoof normalized min-tDCF (Eq. 17-5..16-8)
  - §17.2.3–16.2.4: PartialSpoof Temporal Forgery Localization (TFL) frame/segment
    metrics, boundary MAE, hysteresis FSM decoding, and cross-domain collapse (Eq. 17-9..16-12)
  - §17.4.2: Out-of-domain Platt calibration & Expected Calibration Error (Eq. 17-23..16-25)

Epistemic classification:
  - [Exact Algorithm]: compute_roc_eer, compute_min_tdcf, extract_segments_from_mask,
    hysteresis_fsm_localize, compute_tfl_metrics, _platt_calibrate_probs, compute_ece
  - [Mechanistic Toy]: simulate_partial_spoof_cross_domain_collapse

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "compute_ece",
    "compute_min_tdcf",
    "compute_roc_eer",
    "compute_tfl_metrics",
    "extract_segments_from_mask",
    "hysteresis_fsm_localize",
    "simulate_partial_spoof_cross_domain_collapse",
]


def compute_roc_eer(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """[Exact Algorithm] Exact ROC curve, AUC, Equal Error Rate (EER), and threshold.

    Textbook anchor: Ch 17 §17.2.2, Eq. (17-5) & Eq. (17-6).
    ASVspoof convention: label == 1 denotes bonafide (higher score); label == 0
    denotes spoof (lower score). Predicts bonafide when score >= threshold.
    """
    sc = np.asarray(scores, dtype=np.float64).ravel()  # (N,)
    lb = np.asarray(labels, dtype=int).ravel()  # (N,)
    if sc.shape != lb.shape or sc.size == 0:
        raise ValueError("scores and labels must be non-empty 1D arrays of equal length")
    if not np.all(np.isfinite(sc)):
        raise ValueError("scores must be finite")
    n_pos = int(np.sum(lb == 1))
    n_neg = int(np.sum(lb == 0))
    if n_pos == 0 or n_neg == 0 or n_pos + n_neg != lb.size:
        raise ValueError("labels must contain both binary classes {0, 1}")

    # Stable mergesort guarantees deterministic ordering when scores tie.
    order = np.argsort(-sc, kind="mergesort")  # (N,)
    sc_s = sc[order]  # (N,)
    lb_s = lb[order]  # (N,)

    # Group tied scores into single ROC vertices so constant-score predictors yield exact AUC=0.5.
    distinct_idx = np.where(np.diff(sc_s) != 0.0)[0]
    end_idx = np.concatenate((distinct_idx, [sc_s.size - 1]))
    tps = np.cumsum(lb_s == 1)[end_idx].astype(np.float64)  # (U,)
    fps = np.cumsum(lb_s == 0)[end_idx].astype(np.float64)  # (U,)

    thresholds = np.concatenate(([sc_s[0] + 1.0], sc_s[end_idx], [sc_s[-1] - 1.0]))  # (U+2,)
    fpr = np.concatenate(([0.0], fps / n_neg, [1.0]))  # (U+2,)
    fnr = np.concatenate(([1.0], 1.0 - tps / n_pos, [0.0]))  # (U+2,)
    tpr = 1.0 - fnr  # (U+2,)
    auc = float(np.trapezoid(tpr, fpr))

    # Eq. (17-6): find exact linear interpolation crossing where FPR(theta) == FNR(theta).
    diff = fpr - fnr  # (U+2,)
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
    """[Exact Algorithm] ASVspoof normalized minimum tandem Detection Cost Function (min-tDCF).

    Textbook anchor: Ch 17 §17.2.2, Eq. (17-7) & Eq. (17-8); ASVspoof 2021 evaluation plan
    Eqs. (1)-(5) and the official eval_metrics.py `compute_tDCF`:
        C0 = P_tar * C_miss * P_miss_asv + P_non * C_fa * P_fa_asv
        C1 = P_tar * C_miss - (P_tar * C_miss * P_miss_asv + P_non * C_fa * P_fa_asv)
        C2 = P_spoof * C_fa_spoof * P_fa_spoof_asv
        tDCF(theta) = C0 + C1 * P_miss_cm(theta) + C2 * P_fa_cm(theta)
        tDCF_norm(theta) = tDCF(theta) / (C0 + min(C1, C2))

    Why C0 is retained: ASVspoof 2021 explicitly says "we retain the term C0 in the metric (it was
    discarded in 2019)". The denominator is the cost of the best non-informative CM, so
    tDCF_norm ranges over [ASV floor, 1] with ASV floor = C0 / (C0 + min(C1, C2)) for an error-free
    CM; normalizing by min(C1, C2) alone would wrongly report a perfect CM as 0.0.
    """
    if not (0.0 < p_spoof < 1.0):
        raise ValueError("p_spoof must lie in (0, 1)")
    if not (0.0 < pi_tar < 1.0):
        raise ValueError("pi_tar must lie in (0, 1)")
    p_tar = (1.0 - p_spoof) * pi_tar
    p_non = (1.0 - p_spoof) * (1.0 - pi_tar)

    # Eq. (17-7): fixed ASV-coupled tandem risk weights. C0 is the ASV floor shared by all thresholds.
    c0 = p_tar * c_miss * p_miss_asv + p_non * c_fa * p_fa_asv
    c1 = p_tar * c_miss * (1.0 - p_miss_asv) - p_non * c_fa * p_fa_asv
    c2 = p_spoof * c_fa_spoof * p_fa_spoof_asv
    if c1 <= 0.0 or c2 <= 0.0:
        raise ValueError("invalid tDCF operating parameters yielding non-positive C1 or C2")

    roc = compute_roc_eer(cm_scores, cm_labels)
    p_miss_cm = roc["fnr"]  # (U+2,)
    p_fa_cm = roc["fpr"]  # (U+2,)
    # Eq. (17-8): normalize by C0 + min(C1, C2) = cost of the best always-accept / always-reject CM.
    tdcf_default = c0 + min(c1, c2)
    tdcf_norm = (c0 + c1 * p_miss_cm + c2 * p_fa_cm) / tdcf_default  # (U+2,)
    best_idx = int(np.argmin(tdcf_norm))
    return {
        "min_tdcf": float(tdcf_norm[best_idx]),
        "opt_threshold": float(roc["thresholds"][best_idx]),
        "opt_p_miss_cm": float(p_miss_cm[best_idx]),
        "opt_p_fa_cm": float(p_fa_cm[best_idx]),
        "c0": float(c0),
        "c1": float(c1),
        "c2": float(c2),
        "asv_floor": float(c0 / tdcf_default),
        "eer": float(roc["eer"]),
        "auc": float(roc["auc"]),
    }


def extract_segments_from_mask(mask: np.ndarray, hop_s: float = 0.02) -> list[tuple[float, float]]:
    """[Exact Algorithm] Convert a 1D binary forged-frame mask into [start_s, end_s] intervals.

    Textbook anchor: Ch 17 §17.2.4, Experiment E17-05.
    """
    m = np.asarray(mask, dtype=int).ravel()  # (T,)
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
    """[Exact Algorithm] TDLMC-style hysteresis FSM decoder for PartialSpoof localization.

    Textbook anchor: Ch 17 §17.2.4, Eq. (17-12), Experiment E17-06.
    Transitions BONAFIDE -> SPOOF when p_t >= tau_high, remains SPOOF while p_t >= tau_low,
    and suppresses isolated false blips shorter than min_frames.
    Why hysteresis: a single threshold fractures noisy interior probabilities into many
    tiny fragments (chattering), destroying segment-level F1 and boundary MAE.
    """
    p = np.asarray(spoof_probs, dtype=np.float64).ravel()  # (T,)
    if p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("spoof_probs must be non-empty and finite")
    if not (0.0 <= tau_low <= tau_high <= 1.0):
        raise ValueError("require 0 <= tau_low <= tau_high <= 1")
    if min_frames < 1:
        raise ValueError("min_frames must be >= 1")

    state = 0
    mask = np.zeros(p.size, dtype=int)  # (T,)
    for t in range(p.size):
        if state == 0:
            if p[t] >= tau_high:
                state = 1
        else:
            if p[t] < tau_low:
                state = 0
        mask[t] = state

    # Discard sub-phonemic isolated forged blips shorter than min_frames.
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
    """[Exact Algorithm] PartialSpoof Temporal Forgery Localization (TFL) metrics.

    Textbook anchor: Ch 17 §17.2.4, Eq. (17-9), Eq. (17-10), Eq. (17-11).
    Returns frame-level precision/recall/F1/IoU, greedy one-to-one segment-level
    F1@iou_threshold, segment counts, and matched boundary MAE (ms).
    """
    pm = (np.asarray(pred_mask).ravel() != 0).astype(int)  # (T,)
    tm = (np.asarray(true_mask).ravel() != 0).astype(int)  # (T,)
    if pm.shape != tm.shape or pm.size == 0:
        raise ValueError("pred_mask and true_mask must have identical non-empty 1D shape")

    tp = float(np.sum((pm == 1) & (tm == 1)))
    fp = float(np.sum((pm == 1) & (tm == 0)))
    fn = float(np.sum((pm == 0) & (tm == 1)))
    union = tp + fp + fn

    # Eq. (17-9): frame-level IoU and F1 (exact 1.0 when both masks are empty).
    frame_prec = tp / max(tp + fp, 1.0) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    frame_rec = tp / max(tp + fn, 1.0) if (tp + fn) > 0 else 1.0
    frame_f1 = 2.0 * frame_prec * frame_rec / max(frame_prec + frame_rec, 1e-12)
    frame_iou = (tp / union) if union > 0 else 1.0

    pred_segs = extract_segments_from_mask(pm, hop_s=hop_s)
    true_segs = extract_segments_from_mask(tm, hop_s=hop_s)

    # Eq. (17-10): pairwise 1D temporal IoU candidates filtered at iou_threshold.
    candidates: list[tuple[float, int, int]] = []
    for pi, (ps, pe) in enumerate(pred_segs):
        for ti, (ts, te) in enumerate(true_segs):
            inter = max(0.0, min(pe, te) - max(ps, ts))
            uni = max(pe, te) - min(ps, ts)
            iou = inter / uni if uni > 0.0 else 0.0
            if iou >= iou_threshold:
                candidates.append((iou, pi, ti))
    # Greedy highest-IoU bipartite matching ensures each true segment matches at most once.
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

    # Eq. (17-11): segment-level precision, recall, and F1@tau_IoU.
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
    """[Exact Algorithm] Fit 1D logistic calibration sigmoid(a * z + b) via Newton steps.

    Textbook anchor: Ch 17 §17.4.2, Eq. (17-23) & Eq. (17-24).
    Why small L2 ridge (1e-4): prevents slope divergence on nearly separable calibration splits.
    """
    z = np.asarray(logits, dtype=np.float64).ravel()  # (N_cal,)
    y = np.asarray(labels, dtype=np.float64).ravel()  # (N_cal,)
    a, b = 1.0, 0.0
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30.0, 30.0)))  # (N_cal,)
        w = p * (1.0 - p) + 1e-6  # (N_cal,)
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
    ev = np.asarray(eval_logits, dtype=np.float64)  # arbitrary eval shape
    cal_p = 1.0 / (1.0 + np.exp(-np.clip(a * ev + b, -30.0, 30.0)))
    return float(a), float(b), cal_p


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """[Exact Algorithm] Expected Calibration Error (ECE) on binary probabilities.

    Textbook anchor: Ch 17 §17.4.2, Eq. (17-25).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)  # (N,)
    y = np.asarray(labels, dtype=np.float64).ravel()  # (N,)
    edges = np.linspace(0.0, 1.0, n_bins + 1)  # (B+1,)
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
    """[Mechanistic Toy] Show why low frame EER hides out-of-domain TFL collapse.

    Textbook anchor: Ch 17 §17.2.3 & §17.4.2, Experiments E17-06 & E17-11, Fig. 76
    (arXiv:2507.03468 mechanism).
    In-domain spliced PartialSpoof vs. out-of-domain smooth neural edit: rank-based
    frame EER stays deceptively low (~3-4%), yet at the fixed in-domain threshold
    IoU/segment-F1 collapse sharply; SAL/BISL intra-segment modeling + hysteresis FSM
    and hysteresis test localization. Separate shortcut-score Platt calibration tests ECE.
    """
    rng = np.random.default_rng(seed)
    n_utts = 16
    n_frames = 100  # 2.0 s at 20 ms hop
    hop_s = 0.02

    true_masks = np.zeros((n_utts, n_frames), dtype=int)  # (U, T)
    id_shortcut_logits = np.zeros((n_utts, n_frames), dtype=np.float64)  # (U, T)
    ood_shortcut_logits = np.zeros((n_utts, n_frames), dtype=np.float64)  # (U, T)
    ood_sal_logits = np.zeros((n_utts, n_frames), dtype=np.float64)  # (U, T)

    for u in range(n_utts):
        s1 = 18 + (u % 5) * 2
        e1 = s1 + 12 + (u % 3) * 2
        s2 = 62 + (u % 4) * 2
        e2 = s2 + 14
        true_masks[u, s1:e1] = 1
        true_masks[u, s2:e2] = 1

        edge = np.zeros(n_frames, dtype=np.float64)  # (T,)
        for idx in (s1, e1 - 1, s2, e2 - 1):
            for off in (-1, 0, 1):
                if 0 <= idx + off < n_frames:
                    edge[idx + off] = max(edge[idx + off], 1.0 if off == 0 else 0.55)
        interior = true_masks[u].astype(np.float64)  # (T,)

        # In-domain: sharp splice boundaries let shortcut detectors score ~1.5% EER & high F1.
        id_shortcut_logits[u] = (
            -2.1 + 2.9 * interior + 2.4 * edge + rng.normal(0.0, 0.62, size=n_frames)
        )
        # OOD smooth neural edit: edge cue vanishes + mean logit shifts downward by ~1.5;
        # floating-threshold EER stays low, yet the fixed in-domain threshold misses interiors!
        ood_shortcut_logits[u] = (
            -3.35 + 2.15 * interior + 0.30 * edge + rng.normal(0.0, 0.58, size=n_frames)
        )
        # SAL/BISL boundary + intra-segment representation resists smooth neural transitions.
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

    id_pred = (id_shortcut_logits >= th_id).astype(int)  # (U, T)
    ood_fixed_pred = (ood_shortcut_logits >= th_id).astype(int)  # (U, T)

    # Fit Platt scaling strictly on calibration utterances [:4] and evaluate on held-out [4:].
    a_cal, b_cal, ood_shortcut_cal_holdout = _platt_calibrate_probs(
        ood_shortcut_logits[:4], true_masks[:4], ood_shortcut_logits[4:]
    )
    ood_shortcut_raw_p_holdout = 1.0 / (1.0 + np.exp(-(ood_shortcut_logits[4:] - th_id)))
    ece_before = compute_ece(ood_shortcut_raw_p_holdout, true_masks[4:])
    ece_after = compute_ece(ood_shortcut_cal_holdout, true_masks[4:])

    ood_sal_probs = 1.0 / (1.0 + np.exp(-ood_sal_logits))  # (U, T)
    ood_sal_fsm_pred = np.zeros_like(true_masks)  # (U, T)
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
        "sal_fsm_frames": int(ood_sal_fsm_pred.size),
        "calibration_fit_frames": int(true_masks[:4].size),
        "calibration_eval_frames": int(ood_shortcut_cal_holdout.size),
        "ood_ece_before_platt": ece_before,
        "ood_ece_after_platt": ece_after,
        "platt_params": (a_cal, b_cal),
    }
