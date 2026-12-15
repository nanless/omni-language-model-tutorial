"""Pure-NumPy zero-GPU curriculum, data engineering, packing & memory models (Ch. 10).

Textbook anchors: Chapter 10 (§10.1.2–§10.1.3, §10.2.1–§10.2.3, §10.5.4),
Equations (10-1)–(10-8) and (10-24).

Epistemic scope:
  - [Exact Algorithm]: Temperature-scaled multi-domain mixing (Eq. 10-2, 10-3),
    multi-stream masked cross-entropy (Eq. 10-7), Lhotse bucketing vs. FlashAttention
    `varlen` packing & zero cross-example attention leakage (Eq. 10-8), and BF16/AdamW
    distributed VRAM accounting across ZeRO-0/2/3, LoRA & MoE EP (Eq. 10-24).
  - [Mechanistic Toy]: 2-modality linear probe comparing 5 anti-forgetting defenses
    (Eq. 10-1), Emilia-Pipe 6-stage Monte Carlo wild-audio curation funnel (Eq. 10-6),
    and 3-block quadratic cross-modal gradient-norm clipping simulator (§10.5.4).
  - [Stylized Model]: Phenomenological two-state linear-relaxation ODE for Voice Tax
    text-replay retention dynamics (Eq. 10-4, 10-5).
"""
from __future__ import annotations

import math

import numpy as np


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    return np.exp(_log_softmax(logits, axis=axis))


def temperature_scaled_mix(domain_sizes: np.ndarray, t_mix: float) -> dict:
    """[Exact Algorithm] Compute temperature-scaled domain sampling probabilities p_d ~ N_d^(1 / T_mix) (Ch. 10 §10.1.3, Eq. 10-2–10-3).

    Why log-space stabilization: raising billion-token corpus counts directly to (1 / T_mix)
    risks float overflow/underflow at extreme temperatures; subtracting max(ln N_d / T_mix) is exact.

    Parameters
    ----------
    domain_sizes : np.ndarray
        Positive corpus sizes (tokens or hours) per domain, shape (D,).
    t_mix : float
        Mixing temperature T_mix > 0. T_mix = 1 yields natural proportions;
        T_mix -> inf approaches uniform 1/D; T_mix -> 0+ concentrates on argmax(N_d).
    """
    sizes = np.asarray(domain_sizes, dtype=np.float64)  # (D,)
    if sizes.ndim != 1 or sizes.size == 0 or not np.isfinite(sizes).all() or np.any(sizes <= 0.0):
        raise ValueError("domain_sizes must be a 1D array of strictly positive numbers.")
    if not t_mix > 0.0:
        raise ValueError("t_mix must be strictly positive.")

    natural_probs = sizes / np.sum(sizes)
    # Subtract before division so every maximum keeps weight one even at tiny T.
    logs = np.log(sizes)
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp((logs - np.max(logs)) / float(t_mix))
    probs = weights / np.sum(weights)

    rel_oversample = probs / natural_probs
    entropy_nats = float(-np.sum(probs * np.log(np.clip(probs, 1e-30, 1.0))))
    uniform_entropy = math.log(float(sizes.size))
    min_idx = int(np.argmin(sizes))
    max_idx = int(np.argmax(sizes))

    return {
        "t_mix": float(t_mix),
        "natural_probs": natural_probs,
        "probs": probs,
        "rel_oversample": rel_oversample,
        "entropy_nats": entropy_nats,
        "uniform_entropy_nats": uniform_entropy,
        "low_resource_boost": float(rel_oversample[min_idx]),
        "dominant_share": float(probs[max_idx]),
        "l1_to_uniform": float(np.sum(np.abs(probs - 1.0 / sizes.size))),
    }


def voice_tax_replay_retention(
    replay_ratios: np.ndarray,
    n_steps: int = 1000,
    text_base_acc: float = 0.78,
    text_floor_acc: float = 0.30,
    audio_ceiling_acc: float = 0.86,
    gamma_forget: float = 0.0024,
    gamma_restore: float = 0.0060,
    gamma_audio: float = 0.0048,
) -> dict:
    """[Stylized Model] Closed-form two-state continual-pretraining forgetting vs. text-replay ODE (Ch. 10 §10.1.3, Eq. 10-4–10-5).

    Phenomenological relaxation model capturing the empirical Pareto knee around rho_txt ~ 0.3–0.5:
        dr_txt/ds = -gamma_forget * (1 - rho) * (r_txt - r_min)
                    + gamma_restore * rho * (1 - r_txt),   r_txt(0) = 1.
    Audio capability grows with audio update share (1 - rho):
        a_aud(S) = 1 - exp(-gamma_audio * (1 - rho) * S).
    """
    rhos = np.asarray(replay_ratios, dtype=np.float64)  # (R,)
    if np.any((rhos < 0.0) | (rhos > 1.0)):
        raise ValueError("replay_ratios must lie in [0, 1].")
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative.")

    r_min = text_floor_acc / text_base_acc
    lam_f = gamma_forget * (1.0 - rhos)
    lam_r = gamma_restore * rhos
    lam_tot = lam_f + lam_r

    # Exact closed-form stationary retention and step-S solution
    r_eq = np.where(lam_tot > 0.0, (lam_r + lam_f * r_min) / np.maximum(lam_tot, 1e-30), 1.0)
    r_txt = r_eq + (1.0 - r_eq) * np.exp(-lam_tot * float(n_steps))
    text_acc = text_base_acc * r_txt

    audio_progress = 1.0 - np.exp(-gamma_audio * (1.0 - rhos) * float(n_steps))
    audio_acc = audio_ceiling_acc * audio_progress

    voice_tax_drop = text_base_acc - text_acc
    denom = text_acc + audio_acc
    joint_harmonic = np.where(denom > 0.0, 2.0 * text_acc * audio_acc / np.maximum(denom, 1e-30), 0.0)
    best_idx = int(np.argmax(joint_harmonic))

    return {
        "replay_ratios": rhos,
        "text_retention": r_txt,
        "text_acc": text_acc,
        "audio_acc": audio_acc,
        "voice_tax_drop": voice_tax_drop,
        "joint_harmonic": joint_harmonic,
        "optimal_replay_ratio": float(rhos[best_idx]),
        "optimal_joint_score": float(joint_harmonic[best_idx]),
    }


def molora_activation_distill_compare(
    d_model: int = 8,
    n_classes: int = 4,
    n_steps: int = 80,
    lr: float = 0.15,
    replay_ratio: float = 0.50,
    lora_rank: int = 2,
    salmonn_discount: float = 0.35,
    kl_weight: float = 0.85,
    seed: int = 2026,
) -> dict:
    """[Mechanistic Toy] Compare five anti-forgetting defenses on a 2-modality linear probe (Ch. 10 §10.1.2, Eq. 10-1).

    Why a modality-rotated linear probe exposes forgetting: audio features undergo a systematic
    orthogonal rotation + gain shift relative to text features, so naive audio-only SGD overwrites
    text hyperplanes unless protected by replay, routed frozen-backbone LoRA, scale-discounted
    activation tuning, or frozen-teacher KL context distillation.
    Evaluates:
      1. naive_full_ft: Full weight updates on audio-only task (severe text forgetting)
      2. text_replay_50: Full weight updates mixing 50% text replay + 50% audio
      3. molora_frozen: Strictly frozen base text weights + routed audio LoRA (Phi-4-Multimodal)
      4. salmonn_act_tune: Shared LoRA overfitted to short audio task, restored by scale discount
         + short activation-tuning regularization steps (SALMONN Stage 3)
      5. self_gen_kl_distill: Audio branch trained via KL context distillation to match frozen
         text-LLM logits (DiVA / DeSTA2.5-Audio)
    """
    rng = np.random.default_rng(seed)
    # Construct correlated text and audio feature distributions sharing a common semantic core
    w_base = rng.normal(0.0, 0.9, size=(d_model, n_classes))  # (D, C)
    n_eval = 160
    x_txt = rng.normal(0.0, 1.0, size=(n_eval, d_model))  # (N_eval, D)
    p_txt_teacher = _softmax(x_txt @ w_base, axis=1)
    y_txt = np.argmax(p_txt_teacher, axis=1)

    # Audio features have a systematic modality rotation + gain shift relative to text features
    q_rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_model, d_model)))
    # Partial shift blending identity and orthogonal rotation so modalities interfere
    m_shift = 0.55 * np.eye(d_model) + 0.835 * q_rot
    x_aud = x_txt @ m_shift
    # Ground-truth audio task targets: partly aligned with base text semantics, partly short-task bias
    w_aud_true = np.linalg.solve(m_shift, w_base)
    p_aud_true = _softmax(x_aud @ w_aud_true, axis=1)
    y_aud = np.argmax(p_aud_true, axis=1)

    def _ce_loss_and_grad(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        probs = _softmax(x @ w, axis=1)
        n = x.shape[0]
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))))
        grad_logits = probs.copy()
        grad_logits[np.arange(n), y] -= 1.0
        grad_logits /= float(n)
        return loss, x.T @ grad_logits

    def _kl_div(p_ref: np.ndarray, logits_cur: np.ndarray) -> tuple[float, np.ndarray]:
        log_q = _log_softmax(logits_cur, axis=1)
        q = np.exp(log_q)
        kl = float(np.mean(np.sum(p_ref * (np.log(np.clip(p_ref, 1e-12, 1.0)) - log_q), axis=1)))
        grad_logits = (q - p_ref) / float(p_ref.shape[0])
        return kl, grad_logits

    def _eval_pair(w_for_txt: np.ndarray, w_for_aud: np.ndarray) -> dict:
        txt_logits = x_txt @ w_for_txt
        aud_logits = x_aud @ w_for_aud
        txt_acc = float(np.mean(np.argmax(txt_logits, axis=1) == y_txt))
        aud_acc = float(np.mean(np.argmax(aud_logits, axis=1) == y_aud))
        txt_kl, _ = _kl_div(p_txt_teacher, txt_logits)
        # Cross-modal consistency: KL(p_txt_teacher || p_audio_model)
        xmod_kl, _ = _kl_div(p_txt_teacher, aud_logits)
        return {
            "text_acc": txt_acc,
            "audio_acc": aud_acc,
            "text_kl_drift": txt_kl,
            "cross_modal_kl": xmod_kl,
        }

    # 1. Naive Full FT (audio-only updates overwrite text weights)
    w_naive = w_base.copy()
    for _ in range(n_steps):
        _, g_aud = _ce_loss_and_grad(w_naive, x_aud, y_aud)
        w_naive = w_naive - lr * g_aud
    res_naive = _eval_pair(w_naive, w_naive)

    # 2. 50% Text Replay Full FT
    w_replay = w_base.copy()
    for _ in range(n_steps):
        _, g_aud = _ce_loss_and_grad(w_replay, x_aud, y_aud)
        _, g_txt = _ce_loss_and_grad(w_replay, x_txt, y_txt)
        w_replay = w_replay - lr * ((1.0 - replay_ratio) * g_aud + replay_ratio * g_txt)
    res_replay = _eval_pair(w_replay, w_replay)

    # 3. MoLoRA Frozen Backbone (routed audio adapter; text path uses strictly frozen w_base)
    a_mat = rng.normal(0.0, 0.05, size=(d_model, lora_rank))
    b_mat = np.zeros((lora_rank, n_classes), dtype=np.float64)
    for _ in range(n_steps):
        w_eff = w_base + a_mat @ b_mat
        _, g_w = _ce_loss_and_grad(w_eff, x_aud, y_aud)
        g_a = g_w @ b_mat.T
        g_b = a_mat.T @ g_w
        a_mat = a_mat - (lr * 1.4) * g_a
        b_mat = b_mat - (lr * 1.4) * g_b
    w_molora_aud = w_base + a_mat @ b_mat
    res_molora = _eval_pair(w_base, w_molora_aud)

    # 4. SALMONN Activation Tuning (shared LoRA overfitted to audio, then scale-discounted + 12-step act tune)
    delta_overfit = w_naive - w_base
    # Discount LoRA scale -> generate self-regularized pseudo-targets -> 12-step activation tuning
    w_disc = w_base + salmonn_discount * delta_overfit
    p_emergent = _softmax(x_txt @ w_disc, axis=1)
    delta_act = delta_overfit.copy()
    for _ in range(12):
        w_cur = w_base + delta_act
        _, g_kl_txt = _kl_div(p_emergent, x_txt @ w_cur)
        _, g_aud = _ce_loss_and_grad(w_cur, x_aud, y_aud)
        delta_act = delta_act - (lr * 3.5) * (0.80 * (x_txt.T @ g_kl_txt) + 0.20 * g_aud)
    w_salmonn = w_base + delta_act
    res_salmonn = _eval_pair(w_salmonn, w_salmonn)

    # 5. Self-Generated KL Context Distillation (DiVA / DeSTA2.5-Audio):
    # Frozen text backbone + trainable audio projector P_proj matching p_txt_teacher via KL
    p_proj = np.eye(d_model, dtype=np.float64)
    for _ in range(n_steps):
        logits_aud = (x_aud @ p_proj) @ w_base
        _, g_logits = _kl_div(p_txt_teacher, logits_aud)
        g_proj = x_aud.T @ (g_logits @ w_base.T)
        p_proj = p_proj - (lr * kl_weight * 0.45) * g_proj
    w_distill_aud = p_proj @ w_base
    res_distill = _eval_pair(w_base, w_distill_aud)

    return {
        "base_text_acc": float(np.mean(np.argmax(x_txt @ w_base, axis=1) == y_txt)),
        "naive_full_ft": res_naive,
        "text_replay_50": res_replay,
        "molora_frozen": res_molora,
        "salmonn_act_tune": res_salmonn,
        "self_gen_kl_distill": res_distill,
    }


def emilia_quality_funnel_sim(
    n_clips: int = 4000,
    dnsmos_threshold: float = 3.0,
    snr_threshold_db: float = 10.0,
    max_wer: float = 0.25,
    min_dur_s: float = 3.0,
    max_dur_s: float = 30.0,
    seed: int = 2026,
) -> dict:
    """[Mechanistic Toy] Simulate the 6-stage Emilia-Pipe wild audio curation funnel (Ch. 10 §10.2.1, Eq. 10-6).

    Stages mirror arXiv:2407.05361:
      0. Raw crawled wild podcasts/web audio
      1. Format standardization (24 kHz mono WAV; drops corrupt/truncated files)
      2. Source separation (BGM removal lifts SNR & DNSMOS for music-backed clips)
      3. Speaker diarization (drops heavily overlapped multi-speaker segments)
      4. Fine-grained VAD segmentation (retains 3 s <= duration <= 30 s)
      5. WhisperX batched ASR & text filtering (drops repetition loops / WER > max_wer)
      6. DNSMOS >= dnsmos_threshold & SNR >= snr_threshold_db acoustic quality gate
    """
    rng = np.random.default_rng(seed)

    # Latent clip categories: 0=clean_speech (32%), 1=bgm_speech (24%), 2=overlap (16%),
    # 3=noisy_low_snr (16%), 4=asr_halluc_or_corrupt (12%)
    probs = np.array([0.32, 0.24, 0.16, 0.16, 0.12], dtype=np.float64)
    cats = rng.choice(5, size=n_clips, p=probs)

    durations_s = np.clip(rng.lognormal(mean=2.35, sigma=0.72, size=n_clips), 0.8, 65.0)
    corrupt = (cats == 4) & (rng.random(n_clips) < 0.35)

    # Raw acoustic quality before source separation
    raw_snr = np.zeros(n_clips, dtype=np.float64)
    raw_dnsmos = np.zeros(n_clips, dtype=np.float64)
    raw_wer = np.zeros(n_clips, dtype=np.float64)
    diar_purity = np.zeros(n_clips, dtype=np.float64)

    for c, snr_m, snr_s, mos_m, mos_s, wer_m, wer_s, pur_m in (
        (0, 21.0, 3.5, 3.65, 0.28, 0.07, 0.04, 0.96),
        (1, 7.5, 3.0, 2.55, 0.30, 0.14, 0.06, 0.92),
        (2, 13.0, 3.5, 2.75, 0.32, 0.32, 0.10, 0.54),
        (3, 4.5, 3.2, 2.15, 0.35, 0.38, 0.12, 0.86),
        (4, 15.0, 4.0, 3.10, 0.35, 0.58, 0.16, 0.88),
    ):
        m = cats == c
        raw_snr[m] = rng.normal(snr_m, snr_s, size=int(np.sum(m)))
        raw_dnsmos[m] = np.clip(rng.normal(mos_m, mos_s, size=int(np.sum(m))), 1.0, 4.5)
        raw_wer[m] = np.clip(rng.normal(wer_m, wer_s, size=int(np.sum(m))), 0.0, 1.0)
        diar_purity[m] = np.clip(rng.normal(pur_m, 0.08, size=int(np.sum(m))), 0.2, 1.0)

    # Ground-truth "high-utility training clip" indicator (clean or successfully separated BGM speech)
    # after BGM removal; observed DNSMOS is a realistic noisy proxy (+/- 0.18 MOS) of true quality
    sep_snr = raw_snr.copy()
    sep_true_mos = raw_dnsmos.copy()
    bgm_mask = cats == 1
    sep_snr[bgm_mask] += rng.normal(10.5, 2.0, size=int(np.sum(bgm_mask)))
    sep_true_mos[bgm_mask] = np.clip(
        sep_true_mos[bgm_mask] + rng.normal(0.82, 0.18, size=int(np.sum(bgm_mask))), 1.0, 4.5
    )
    sep_dnsmos = np.clip(sep_true_mos + rng.normal(0.0, 0.18, size=n_clips), 1.0, 4.5)

    truly_clean = (~corrupt) & np.isin(cats, [0, 1]) & (sep_true_mos >= 3.0) & (raw_wer <= 0.25)

    # Apply progressive 6-stage masks
    s0 = np.ones(n_clips, dtype=bool)
    s1 = s0 & (~corrupt)
    # Stage 2 (source separation) drops clips that remain unseparably degraded (SNR < 2 dB)
    s2 = s1 & (sep_snr >= 2.0)
    # Stage 3 (diarization) enforces single-speaker purity >= 0.80
    s3 = s2 & (diar_purity >= 0.80)
    # Stage 4 (VAD segmentation) keeps utterances in [min_dur_s, max_dur_s]
    s4 = s3 & (durations_s >= min_dur_s) & (durations_s <= max_dur_s)
    # Stage 5 (WhisperX ASR + repetition filtering)
    s5 = s4 & (raw_wer <= max_wer)
    # Stage 6 (DNSMOS & SNR acoustic gate)
    s6 = s5 & (sep_dnsmos >= dnsmos_threshold) & (sep_snr >= snr_threshold_db)

    stages = [
        ("S0_raw", s0, raw_dnsmos, raw_snr),
        ("S1_standardize", s1, raw_dnsmos, raw_snr),
        ("S2_separation", s2, sep_dnsmos, sep_snr),
        ("S3_diarization", s3, sep_dnsmos, sep_snr),
        ("S4_vad_3_30s", s4, sep_dnsmos, sep_snr),
        ("S5_asr_wer", s5, sep_dnsmos, sep_snr),
        ("S6_dnsmos_snr", s6, sep_dnsmos, sep_snr),
    ]

    total_hours = float(np.sum(durations_s) / 3600.0)
    stage_stats = []
    for name, mask, mos_arr, snr_arr in stages:
        cnt = int(np.sum(mask))
        hrs = float(np.sum(durations_s[mask]) / 3600.0)
        purity = float(np.mean(truly_clean[mask])) if cnt > 0 else 0.0
        mean_mos = float(np.mean(mos_arr[mask])) if cnt > 0 else 0.0
        mean_snr = float(np.mean(snr_arr[mask])) if cnt > 0 else 0.0
        mean_wer = float(np.mean(raw_wer[mask])) if cnt > 0 else 0.0
        stage_stats.append(
            {
                "stage": name,
                "clips": cnt,
                "clip_survival": cnt / float(n_clips),
                "hours": hrs,
                "hour_survival": hrs / total_hours,
                "clean_precision": purity,
                "noise_contamination": 1.0 - purity,
                "mean_dnsmos": mean_mos,
                "mean_snr_db": mean_snr,
                "mean_wer": mean_wer,
            }
        )

    final = stage_stats[-1]
    raw = stage_stats[0]
    return {
        "n_clips": n_clips,
        "total_raw_hours": total_hours,
        "final_retained_hours": final["hours"],
        "hour_retention_ratio": final["hour_survival"],
        "raw_clean_precision": raw["clean_precision"],
        "final_clean_precision": final["clean_precision"],
        "raw_noise_contamination": raw["noise_contamination"],
        "final_noise_contamination": final["noise_contamination"],
        "raw_mean_dnsmos": raw["mean_dnsmos"],
        "final_mean_dnsmos": final["mean_dnsmos"],
        "final_mean_wer": final["mean_wer"],
        "stages": stage_stats,
    }


def emilia_threshold_sweep(
    thresholds: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0),
    n_clips: int = 4000,
    seed: int = 2026,
) -> dict:
    """[Mechanistic Toy] Sweep Emilia-Pipe DNSMOS threshold to expose the yield vs. purity frontier (Ch. 10 §10.2.1, Eq. 10-6)."""
    rows = []
    for thr in thresholds:
        res = emilia_quality_funnel_sim(n_clips=n_clips, dnsmos_threshold=float(thr), seed=seed)
        rows.append(
            {
                "dnsmos_threshold": float(thr),
                "clips": res["stages"][-1]["clips"],
                "hour_retention_ratio": res["hour_retention_ratio"],
                "final_clean_precision": res["final_clean_precision"],
                "final_noise_contamination": res["final_noise_contamination"],
                "final_mean_dnsmos": res["final_mean_dnsmos"],
            }
        )
    return {"thresholds": list(thresholds), "rows": rows}


def multistream_ce_loss_masked(
    logits_txt: np.ndarray,
    targets_txt: np.ndarray,
    pad_mask_txt: np.ndarray,
    logits_rvq: np.ndarray,
    targets_rvq: np.ndarray,
    alpha_txt: float = 1.0,
    alpha_sem: float = 10.0,
    alpha_aco: float = 1.0,
    pad_weight: float = 0.5,
    audio_loss_enabled: bool = True,
) -> dict:
    """[Exact Algorithm] Multi-stream masked cross-entropy — Moshi weighting & MiMo stage masking (Ch. 10 §10.2.2, Eq. 10-7).

    Why semantic codebook gets 10x weight & text padding gets 0.5x weight: semantic RVQ-0 carries
    lexical/phonetic content while acoustic residuals RVQ-1..7 outnumber it 7:1; without 10x upweighting,
    acoustic texture gradients drown out semantic alignment.

    Parameters
    ----------
    logits_txt : np.ndarray, shape (T, V_txt)
        Inner Monologue / text stream logits.
    targets_txt : np.ndarray, shape (T,)
        Target text token indices.
    pad_mask_txt : np.ndarray, shape (T,)
        Boolean mask where True marks a text padding/silence token (down-weighted by pad_weight).
    logits_rvq : np.ndarray, shape (Q, T, V_aud)
        Q RVQ codebook logits (q=0 is semantic codebook; q>=1 are acoustic residuals).
    targets_rvq : np.ndarray, shape (Q, T)
        Target RVQ token indices.
    audio_loss_enabled : bool
        If False, enforces MiMo-Audio Stage-1 understanding mask (zero audio loss & zero audio grad).
    """
    t_len = int(targets_txt.shape[0])
    q_cnt = int(targets_rvq.shape[0])

    logp_txt = _log_softmax(logits_txt, axis=-1)
    nll_txt = -logp_txt[np.arange(t_len), targets_txt]
    txt_weights = np.where(np.asarray(pad_mask_txt, dtype=bool), pad_weight, 1.0)
    txt_weight_sum = float(np.sum(txt_weights))
    loss_txt_weighted = float(np.sum(txt_weights * nll_txt) / txt_weight_sum) if txt_weight_sum > 0.0 else 0.0

    logp_rvq = _log_softmax(logits_rvq, axis=-1)
    per_q_losses = np.zeros(q_cnt, dtype=np.float64)
    for q in range(q_cnt):
        per_q_losses[q] = float(np.mean(-logp_rvq[q, np.arange(t_len), targets_rvq[q]]))

    q_weights = np.array([alpha_sem] + [alpha_aco] * (q_cnt - 1), dtype=np.float64)
    if not audio_loss_enabled:
        q_weights = np.zeros_like(q_weights)

    loss_sem = float(per_q_losses[0])
    loss_aco_mean = float(np.mean(per_q_losses[1:])) if q_cnt > 1 else 0.0
    q_weight_sum = float(np.sum(q_weights))
    loss_audio_weighted = (
        float(np.sum(q_weights * per_q_losses) / q_weight_sum)
        if audio_loss_enabled and q_weight_sum > 0.0
        else 0.0
    )

    # Exact Eq. (10-7) normalized multi-stream cross-entropy with joint weight denominator Z_w
    num_txt = float(alpha_txt) * float(np.sum(txt_weights * nll_txt))
    den_txt = float(alpha_txt) * txt_weight_sum
    num_aud = float(t_len) * float(np.sum(q_weights * per_q_losses)) if audio_loss_enabled else 0.0
    den_aud = float(t_len) * q_weight_sum if audio_loss_enabled else 0.0
    z_w = den_txt + den_aud
    total_loss = (num_txt + num_aud) / z_w if z_w > 0.0 else 0.0

    sem_grad_share = (
        float(q_weights[0] / q_weight_sum)
        if audio_loss_enabled and q_weight_sum > 0.0
        else 0.0
    )

    return {
        "loss_txt_weighted": loss_txt_weighted,
        "loss_sem_raw": loss_sem,
        "loss_aco_raw": loss_aco_mean,
        "loss_audio_weighted": loss_audio_weighted,
        "total_loss": float(total_loss),
        "sem_weight_share": sem_grad_share,
        "audio_loss_enabled": bool(audio_loss_enabled),
    }


def lhotse_dynamic_bucket_and_varlen(
    durations_s: np.ndarray,
    token_rate_hz: float = 12.5,
    fixed_batch_size: int = 16,
    max_duration_s: float = 120.0,
    pack_context_tokens: int = 2048,
    n_buckets: int = 8,
) -> dict:
    """[Exact Algorithm] Naive Fixed-Batch Padding vs. Lhotse DynamicCutSampler vs. FlashAttention varlen (Ch. 10 §10.2.3, Eq. 10-8).

    Why varlen beats naive padding quadratically: speech clip lengths are heavily right-skewed
    (1 s–45 s), so padding every batch to max(L) inflates O(L^2) self-attention FLOPs by >3x,
    whereas `cu_seqlens` block-diagonal packing eliminates both pad waste and cross-example leakage.
    """
    durs = np.asarray(durations_s, dtype=np.float64)  # (N_clips,)
    if durs.ndim != 1 or durs.size == 0 or not np.isfinite(durs).all() or np.any(durs <= 0.0):
        raise ValueError("durations_s must be a 1D array of positive durations.")
    for count in (pack_context_tokens, fixed_batch_size, n_buckets):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("packing capacity, batch size and bucket count must be positive integers")
    if not math.isfinite(token_rate_hz) or token_rate_hz <= 0.0 or not max_duration_s > 0.0:
        raise ValueError("token rate and duration budget must be positive")
    # All three strategies must process the same complete sequences.
    lengths = np.ceil(durs * float(token_rate_hz))
    if np.any(lengths > pack_context_tokens) or np.any(durs > max_duration_s):
        raise ValueError("split overlong clips before comparing packing strategies")
    seq_lens = np.maximum(1, lengths.astype(np.int64))
    total_real_tokens = int(np.sum(seq_lens))

    # 1. Naive fixed-size random batches padded to batch max
    naive_padded_tokens = 0
    naive_attn_ops = 0
    naive_batches = 0
    for start in range(0, seq_lens.size, fixed_batch_size):
        batch = seq_lens[start : start + fixed_batch_size]
        max_l = int(np.max(batch))
        naive_padded_tokens += int(batch.size) * max_l
        naive_attn_ops += int(batch.size) * (max_l * max_l)
        naive_batches += 1
    naive_pad_waste = 1.0 - total_real_tokens / float(naive_padded_tokens)

    # 2. Lhotse DynamicCutSampler: quantile duration buckets + max_duration_s budget per batch
    edges = np.quantile(durs, np.linspace(0.0, 1.0, n_buckets + 1))
    edges[-1] += 1e-9
    bucket_ids = np.clip(np.searchsorted(edges, durs, side="right") - 1, 0, n_buckets - 1)

    lhotse_padded_tokens = 0
    lhotse_attn_ops = 0
    lhotse_batches = 0
    for b in range(n_buckets):
        idx = np.where(bucket_ids == b)[0]
        if idx.size == 0:
            continue
        cur_lens: list[int] = []
        cur_dur = 0.0
        for i in idx:
            di = float(durs[i])
            li = int(seq_lens[i])
            if cur_lens and (cur_dur + di > max_duration_s):
                ml = max(cur_lens)
                lhotse_padded_tokens += len(cur_lens) * ml
                lhotse_attn_ops += len(cur_lens) * (ml * ml)
                lhotse_batches += 1
                cur_lens = []
                cur_dur = 0.0
            cur_lens.append(li)
            cur_dur += di
        if cur_lens:
            ml = max(cur_lens)
            lhotse_padded_tokens += len(cur_lens) * ml
            lhotse_attn_ops += len(cur_lens) * (ml * ml)
            lhotse_batches += 1
    lhotse_pad_waste = 1.0 - total_real_tokens / float(lhotse_padded_tokens)

    # 3. FlashAttention varlen (cu_seqlens) First-Fit-Decreasing bin packing into pack_context_tokens
    sorted_lens = np.sort(seq_lens)[::-1]
    bins_rem: list[int] = []
    bins_seqs: list[list[int]] = []
    for li in sorted_lens:
        length = int(li)
        placed = False
        for b_idx, rem in enumerate(bins_rem):
            if rem >= length:
                bins_rem[b_idx] -= length
                bins_seqs[b_idx].append(length)
                placed = True
                break
        if not placed:
            bins_rem.append(pack_context_tokens - length)
            bins_seqs.append([length])

    varlen_capacity_tokens = len(bins_seqs) * pack_context_tokens
    varlen_real_tokens = sum(sum(s) for s in bins_seqs)
    varlen_pad_waste = 1.0 - varlen_real_tokens / float(varlen_capacity_tokens)
    # Exact block-diagonal attention only computes sum(L_i^2) per packed container (zero cross-doc ops!)
    varlen_attn_ops = sum(sum(l_i * l_i for l_i in b_seq) for b_seq in bins_seqs)

    # Explicit block-diagonal mask leakage verification on the first packed container
    sample_lens = bins_seqs[0][: min(4, len(bins_seqs[0]))]
    cu_seqlens = np.concatenate(([0], np.cumsum(sample_lens))).astype(np.int64)
    total_s = int(cu_seqlens[-1])
    doc_ids = np.zeros(total_s, dtype=np.int64)
    for d_idx in range(len(sample_lens)):
        doc_ids[cu_seqlens[d_idx] : cu_seqlens[d_idx + 1]] = d_idx
    block_mask = (doc_ids[:, None] == doc_ids[None, :]) & (
        np.arange(total_s)[:, None] >= np.arange(total_s)[None, :]
    )
    # Synthetic positive attention scores masked by block_mask
    raw_scores = np.ones((total_s, total_s), dtype=np.float64)
    masked_scores = np.where(block_mask, raw_scores, -1e9)
    attn_probs = _softmax(masked_scores, axis=-1)
    cross_doc_mask = doc_ids[:, None] != doc_ids[None, :]
    cross_example_leakage = float(np.sum(attn_probs[cross_doc_mask]))

    return {
        "total_real_tokens": total_real_tokens,
        "naive_batches": naive_batches,
        "naive_pad_waste": float(naive_pad_waste),
        "naive_utilization": float(1.0 - naive_pad_waste),
        "lhotse_batches": lhotse_batches,
        "lhotse_pad_waste": float(lhotse_pad_waste),
        "lhotse_utilization": float(1.0 - lhotse_pad_waste),
        "varlen_containers": len(bins_seqs),
        "varlen_pad_waste": float(varlen_pad_waste),
        "varlen_utilization": float(1.0 - varlen_pad_waste),
        "attn_flop_speedup_lhotse_vs_naive": float(naive_attn_ops / max(lhotse_attn_ops, 1)),
        "attn_flop_speedup_varlen_vs_naive": float(naive_attn_ops / max(varlen_attn_ops, 1)),
        "cross_example_leakage": cross_example_leakage,
        "sample_cu_seqlens": cu_seqlens.tolist(),
    }


def distributed_memory_budget(
    n_params_b: float,
    seq_len: int = 8192,
    batch_size: int = 1,
    n_layers: int = 32,
    d_model: int = 4096,
    n_gpus: int = 4,
    zero_stage: int = 2,
    ep_size: int = 1,
    expert_param_frac: float = 0.0,
    use_lora: bool = False,
    lora_param_frac: float = 0.015,
    act_checkpoint: bool = True,
) -> dict:
    """[Exact Algorithm] Per-GPU BF16 + FP32-AdamW training memory budget in GiB (Ch. 10 §10.5.4, Eq. 10-24).

    Standard mixed-precision AdamW static floor (bytes/param):
      - BF16 weights:       2 bytes
      - BF16 gradients:     2 bytes
      - FP32 AdamW states: 12 bytes (4 master + 4 m + 4 v)
      - Total static:      16 bytes/param (7B -> 112 GB = 104.31 GiB total)
    """
    if n_params_b <= 0.0 or n_gpus < 1 or ep_size < 1:
        raise ValueError("Invalid parameter count or GPU/EP topology.")
    if zero_stage not in (0, 1, 2, 3):
        raise ValueError("zero_stage must be one of {0, 1, 2, 3}.")

    gib = float(1024**3)
    total_params = float(n_params_b) * 1e9
    non_expert_params = total_params * (1.0 - expert_param_frac)
    expert_params_per_ep = total_params * expert_param_frac / float(ep_size)
    rank_local_params = non_expert_params + expert_params_per_ep

    dp_size = max(1, n_gpus // ep_size)
    if use_lora:
        trainable_params = rank_local_params * lora_param_frac
    else:
        trainable_params = rank_local_params

    # Static bytes before ZeRO sharding across data-parallel group
    w_bytes = 2.0 * rank_local_params
    g_bytes = 2.0 * trainable_params
    opt_bytes = 12.0 * trainable_params

    if zero_stage == 1:
        opt_bytes /= float(dp_size)
    elif zero_stage == 2:
        g_bytes /= float(dp_size)
        opt_bytes /= float(dp_size)
    elif zero_stage == 3:
        w_bytes /= float(dp_size)
        g_bytes /= float(dp_size)
        opt_bytes /= float(dp_size)

    # Activation memory estimate (BF16): full ~ 34*B*S*d*L bytes; checkpointed ~ 2*B*S*d*L + 1 layer peak
    if act_checkpoint:
        act_bytes = float(batch_size * seq_len * d_model) * (2.0 * n_layers + 34.0)
    else:
        act_bytes = float(batch_size * seq_len * d_model) * (34.0 * n_layers)

    weights_gib = w_bytes / gib
    grads_gib = g_bytes / gib
    opt_gib = opt_bytes / gib
    act_gib = act_bytes / gib
    total_gib = weights_gib + grads_gib + opt_gib + act_gib

    return {
        "weights_gib": weights_gib,
        "grads_gib": grads_gib,
        "opt_gib": opt_gib,
        "act_gib": act_gib,
        "total_gib": total_gib,
        "static_decimal_gb_total": 16.0 * total_params / 1e9,
        "zero3_audio_head_caution": bool(zero_stage == 3),
    }


def cross_modal_grad_clip_sim(
    n_steps: int = 40,
    lr_projector: float = 0.08,
    lr_encoder: float = 0.015,
    lr_llm: float = 0.004,
    max_grad_norm: float = 12.0,
    seed: int = 2026,
) -> dict:
    """[Mechanistic Toy] Stage-1/2 cross-modal gradient norm imbalance & global clipping stability (Ch. 10 §10.5.4).

    Why differential learning rates are essential: randomly initialized audio projectors need large
    LRs on flat curvature (`h_proj=4`), whereas pretrained LLM weights sit in steep valleys (`h_llm=180`)
    where a shared projector LR causes immediate loss explosion.
    """
    rng = np.random.default_rng(seed)
    # Three coupled parameter blocks: randomly init projector (large init error, low curvature),
    # pretrained encoder (medium curvature), pretrained LLM (steep curvature, sensitive to large LR)
    w_proj_u, w_enc_u, w_llm_u = 3.5, 1.0, 0.25
    w_proj_b, w_enc_b, w_llm_b = 3.5, 1.0, 0.25

    h_proj, h_enc, h_llm = 4.0, 35.0, 180.0
    init_loss = 0.5 * (h_proj * w_proj_b**2 + h_enc * w_enc_b**2 + h_llm * w_llm_b**2)
    max_update_ratio_unbal = 0.0
    max_update_ratio_bal = 0.0
    clipped_steps = 0

    for _ in range(n_steps):
        noise = rng.normal(0.0, 0.15, size=3)
        # Unbalanced single high LR (lr_projector everywhere) with no clipping
        gp_u = h_proj * w_proj_u + noise[0]
        ge_u = h_enc * w_enc_u + noise[1]
        gl_u = h_llm * w_llm_u + noise[2]
        w_proj_u -= lr_projector * gp_u
        w_enc_u -= lr_projector * ge_u
        w_llm_u -= lr_projector * gl_u
        max_update_ratio_unbal = max(max_update_ratio_unbal, abs(lr_projector * gl_u))

        # Balanced component-specific LRs + global gradient norm clipping max_grad_norm
        gp_b = h_proj * w_proj_b + noise[0]
        ge_b = h_enc * w_enc_b + noise[1]
        gl_b = h_llm * w_llm_b + noise[2]
        gnorm = math.sqrt(gp_b * gp_b + ge_b * ge_b + gl_b * gl_b)
        scale = 1.0
        if gnorm > max_grad_norm:
            scale = max_grad_norm / gnorm
            clipped_steps += 1
        w_proj_b -= lr_projector * (scale * gp_b)
        w_enc_b -= lr_encoder * (scale * ge_b)
        w_llm_b -= lr_llm * (scale * gl_b)
        max_update_ratio_bal = max(max_update_ratio_bal, abs(lr_llm * scale * gl_b))

    loss_unbal = 0.5 * (h_proj * w_proj_u**2 + h_enc * w_enc_u**2 + h_llm * w_llm_u**2)
    loss_bal = 0.5 * (h_proj * w_proj_b**2 + h_enc * w_enc_b**2 + h_llm * w_llm_b**2)

    return {
        "init_loss": float(init_loss),
        "unbalanced_final_loss": float(loss_unbal),
        "balanced_final_loss": float(loss_bal),
        "unbalanced_diverged": bool(loss_unbal > 1e6 or not math.isfinite(loss_unbal)),
        "clipped_steps": clipped_steps,
        "max_llm_step_unbal": float(max_update_ratio_unbal),
        "max_llm_step_bal": float(max_update_ratio_bal),
    }
