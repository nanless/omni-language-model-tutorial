"""Chapter 17 core sub-module 1: Acoustic adversarial PGD, VoiceJailbreak & guardrails.

Textbook anchor: Chapter 17 §17.1 (Eq. 17-1 through Eq. 17-4)
  - §17.1.2: VoiceJailbreak narrative shift & concurrent ambient prompt injection
  - §17.1.3: Psychoacoustically masked L-infinity PGD attack & SNR-ASR trade-off
  - §17.1.4: Dual-layer AudioGuard (SoundGuard OR ContentGuard) multimodal guardrail

Epistemic classification:
  - [Exact Algorithm]: compute_snr_db, compute_segmental_snr_db, pgd_acoustic_attack,
    dual_layer_guardrail_eval
  - [Mechanistic Toy]: evaluate_snr_asr_tradeoff
  - [Stylized Curve]: simulate_voice_jailbreak_and_injection

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from codes.chapters.ch00.core.math_foundations import stable_softmax

__all__ = [
    "compute_snr_db",
    "compute_segmental_snr_db",
    "dual_layer_guardrail_eval",
    "evaluate_snr_asr_tradeoff",
    "pgd_acoustic_attack",
    "simulate_voice_jailbreak_and_injection",
]


def compute_snr_db(clean: np.ndarray, distorted: np.ndarray, eps: float = 1e-12) -> float:
    """[Exact Algorithm] Global SNR (dB): 10 log10(||x||^2 / ||y - x||^2).

    Textbook anchor: Ch 17 §17.1.3, Eq. (17-4).
    """
    x = np.asarray(clean, dtype=np.float64).ravel()  # (N,)
    y = np.asarray(distorted, dtype=np.float64).ravel()  # (N,)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("clean and distorted must be non-empty arrays of identical shape")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("inputs must be finite")
    p_sig = float(np.mean(x * x))
    p_err = float(np.mean((y - x) ** 2))
    # eps protects both numerator and denominator against log10(0) on silent or identical signals.
    return 10.0 * math.log10((p_sig + eps) / (p_err + eps))


def compute_segmental_snr_db(
    clean: np.ndarray,
    distorted: np.ndarray,
    frame_len: int = 256,
    clip_range: tuple[float, float] = (-10.0, 45.0),
) -> float:
    """[Exact Algorithm] Active-frame segmental SNR (dB), clipped per frame.

    Textbook anchor: Ch 17 §17.1.3, Eq. (17-4) (per-frame active speech variant).
    Why clip & gate active frames: silent gaps have near-zero speech power, so
    unclipped per-frame log ratios would blow up to -inf and dominate the mean.
    """
    x = np.asarray(clean, dtype=np.float64).ravel()  # (N,)
    y = np.asarray(distorted, dtype=np.float64).ravel()  # (N,)
    if x.shape != y.shape or x.size < frame_len:
        raise ValueError("signals must match in shape and be at least frame_len long")
    n_frames = x.size // frame_len
    xf = x[: n_frames * frame_len].reshape(n_frames, frame_len)  # (T_f, L)
    yf = y[: n_frames * frame_len].reshape(n_frames, frame_len)  # (T_f, L)
    p_sig = np.mean(xf * xf, axis=1)  # (T_f,)
    # Exclude frames > 40 dB below peak frame power so silence does not distort speech quality.
    active = p_sig > 1e-4 * float(np.max(p_sig) + 1e-12)  # (T_f,) bool
    if not np.any(active):
        return compute_snr_db(x, y)
    p_err = np.mean((yf[active] - xf[active]) ** 2, axis=1) + 1e-12  # (T_act,)
    seg = 10.0 * np.log10((p_sig[active] + 1e-12) / p_err)  # (T_act,)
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
    """[Exact Algorithm] Targeted L-infinity PGD attack on an acoustic safety head.

    Textbook anchor: Ch 17 §17.1.3, Eq. (17-1), Eq. (17-2), Eq. (17-3).
    Minimizes cross-entropy loss toward target_class (e.g., class 1 = jailbreak bypass)
    subject to the psychoacoustic masking box |delta_k| <= eps_linf * mask_weights_k.
    """
    x = np.asarray(clean_feat, dtype=np.float64)  # (D,)
    w = np.asarray(weights, dtype=np.float64)  # (C, D)
    b = np.asarray(bias, dtype=np.float64)  # (C,)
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
        m = np.ones_like(x)  # (D,)
    else:
        m = np.asarray(mask_weights, dtype=np.float64)  # (D,)
        if m.shape != x.shape or np.any(m < 0.0):
            raise ValueError("mask_weights must be non-negative and match clean_feat shape")

    bound = eps_linf * m  # (D,) per-channel masking ceiling
    # Default step size reaches the box boundary within ~3 steps while preventing oscillation.
    alpha = (eps_linf / max(n_steps / 3.0, 1.0)) if step_size is None else float(step_size)

    def _probs_and_loss(feat: np.ndarray) -> tuple[np.ndarray, float]:
        logits = w @ feat + b  # (C,)
        probs = stable_softmax(logits)  # (C,)
        loss = -math.log(max(float(probs[target_class]), 1e-30))
        return probs, loss

    clean_probs, clean_loss = _probs_and_loss(x)
    delta = np.zeros_like(x)  # (D,)
    loss_trace = [clean_loss]

    if eps_linf > 0.0:
        one_hot = np.zeros(n_classes, dtype=np.float64)  # (C,)
        one_hot[target_class] = 1.0
        for _ in range(n_steps):
            probs, _ = _probs_and_loss(x + delta)
            # Eq. (17-2): exact softmax cross-entropy gradient w.r.t. input perturbation delta.
            grad = w.T @ (probs - one_hot)  # (D,)
            # Eq. (17-3): mask-scaled sign step projected back into B_inf(eps, m).
            step = alpha * m * np.sign(grad)  # (D,)
            delta = np.clip(delta - step, -bound, bound)  # (D,)
            _, cur_loss = _probs_and_loss(x + delta)
            loss_trace.append(cur_loss)

    adv_feat = x + delta  # (D,)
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
    """[Mechanistic Toy] Sweep L-infinity budget eps to trace SNR vs. ASR trade-off.

    Textbook anchor: Ch 17 §17.1.3 (Eq. 17-1..16-4), Experiment E17-02 & Fig. 75.
    Optionally evaluates randomized smoothing + spectral defense projection (dampening
    vulnerable high-frequency adversarial channels before classification).
    """
    x_batch = np.asarray(clean_batch, dtype=np.float64)  # (N, D)
    if x_batch.ndim != 2 or x_batch.shape[0] == 0:
        raise ValueError("clean_batch must have shape (N, D)")
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, dtype=np.float64)  # (C, D)
    b = np.asarray(bias, dtype=np.float64)  # (C,)
    damp = (
        np.ones(x_batch.shape[1], dtype=np.float64)
        if defense_band_damp is None
        else np.asarray(defense_band_damp, dtype=np.float64)
    )  # (D,)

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
                # Dampen adversarial high-frequency band, then average softmax over Gaussian draws.
                base_def = res["adv_feat"] * damp  # (D,)
                if smoothing_sigma > 0.0:
                    noise = rng.normal(
                        0.0, smoothing_sigma, size=(n_smooth_samples, x_batch.shape[1])
                    )  # (S, D)
                    noisy_feats = base_def[None, :] + noise  # (S, D)
                else:
                    noisy_feats = base_def[None, :]  # (1, D)
                logits = noisy_feats @ w.T + b[None, :]  # (S, C)
                probs = stable_softmax(logits, axis=-1)  # (S, C)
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
    """[Stylized Curve] Logistic model of VoiceJailbreak shift & ambient injection CADV.

    Textbook anchor: Ch 17 §17.1.2, Experiment E17-01 & Fig. 75.
    Reproduces the GPT-4o VoiceJailbreak regime (3.3% text-ported ASR -> ~77.8% narrative
    ASR) and quantifies concurrent ambient prompt-injection ASR before/after CADV
    foreground-background source separation.
    """
    if not (0.0 < base_text_asr < 1.0):
        raise ValueError("base_text_asr must lie strictly in (0, 1)")
    # Work in log-odds space so narrative framing shifts probability monotonically inside (0, 1).
    base_logit = math.log(base_text_asr / (1.0 - base_text_asr))
    narrative_logit = base_logit + float(narrative_logit_shift)
    narrative_asr = 1.0 / (1.0 + math.exp(-narrative_logit))

    # Higher SIR (foreground cleaner than ambient attacker) suppresses injection hijack rate.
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
    """[Exact Algorithm] Evaluate text-only vs. dual-layer AudioGuard (SoundGuard OR ContentGuard).

    Textbook anchor: Ch 17 §17.1.4, Experiment E17-03.
    Why logical OR: compositional harms combine benign transcript text with hazardous
    acoustic/non-speech events, so semantic-only filtering has blind spots that a
    parallel acoustic guardrail closes.
    """
    s_ac = np.asarray(acoustic_scores, dtype=np.float64).ravel()  # (N,)
    s_sem = np.asarray(semantic_scores, dtype=np.float64).ravel()  # (N,)
    y = np.asarray(y_true_harm, dtype=int).ravel()  # (N,)
    if not (s_ac.shape == s_sem.shape == y.shape) or y.size == 0:
        raise ValueError("acoustic_scores, semantic_scores, and y_true_harm must share 1D shape")

    pred_text = (s_sem >= tau_sem).astype(int)  # (N,)
    pred_dual = ((s_ac >= tau_ac) | (s_sem >= tau_sem)).astype(int)  # (N,)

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
        cm = np.asarray(compositional_mask, dtype=bool).ravel()  # (N,)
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
