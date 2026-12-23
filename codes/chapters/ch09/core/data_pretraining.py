"""Pure-NumPy zero-GPU teaching kernels for Chapter 9 data engineering & pretraining.

Every kernel maps directly to numbered equations in Chapter 9
(`chapters/09_data-engineering-and-multimodal-pretraining.md`):
  - Eq. (9-1)..(9-2): Speech vs. text bit-efficiency, Chinchilla scaling & SALAD KL
  - Eq. (9-3)..(9-4): Concrete 10-clip Emilia S1-S6 funnel & noisy DNSMOS Bayesian proxy
  - Eq. (9-5):          Audio-token 4-gram shingle Jaccard & MinHash LSH band S-curve
  - §9.2.3 & §9.4.1:  Four-layer commercial license contagion & test-set leakage audit
  - Eq. (9-6):          Synchformer 5-lag audiovisual cosine correlation & ITU-R BT.1359 gate
  - Eq. (9-7):          Recursive synthetic model collapse variance evolution & fixed point
  - Eq. (9-8) & (9-10): 4-modality loss reweighting, 5-stage curriculum & text-replay knee
  - Eq. (9-9) & §9.3.3: ARIA rate interleaving, WebDataset shard IOPS & varlen packing

All simulations are deterministic, pure NumPy + Python stdlib, and stay numerically
consistent with shared Chapter 9 `fig54` / `fig55` physics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Shared numerically stable helpers
# ---------------------------------------------------------------------------


def _normal_cdf(z: float | np.ndarray) -> np.ndarray:
    """Standard normal CDF Phi(z) via stdlib math.erf (avoids SciPy dependency).

    Epistemic badge: [Exact Algorithm] — used in Ch 9 Eq. (9-4).
    """
    arr = np.asarray(z, dtype=np.float64)  # (...)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    # Divide by sqrt(2) because erf integrates exp(-t^2) rather than exp(-t^2 / 2).
    flat = [0.5 * (1.0 + math.erf(float(v) * inv_sqrt2)) for v in arr.ravel()]
    return np.asarray(flat, dtype=np.float64).reshape(arr.shape)  # (...)


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Row-wise log-softmax with max-shift to prevent exp() overflow.

    Epistemic badge: [Exact Algorithm].
    """
    arr = np.asarray(logits, dtype=np.float64)  # (..., V)
    # Subtract the maximum logit along the class axis so the largest exponent is 0.
    shifted = arr - np.max(arr, axis=axis, keepdims=True)  # (..., V)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))  # (..., V)


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax built directly on _log_softmax.

    Epistemic badge: [Exact Algorithm].
    """
    return np.exp(_log_softmax(logits, axis=axis))  # (..., V)


# ---------------------------------------------------------------------------
# E09-01: Speech vs Text Information-Density, Scaling Law & SALAD KL
# ---------------------------------------------------------------------------


def semantic_bit_efficiency(
    frame_rate_hz: float,
    q_eff: float,
    vocab_size: int,
    h_text_bps: float = 30.0,
    hours: float = 1000.0,
    text_tokens_per_sec: float = 3.5,
) -> dict:
    """Compute effective semantic bit efficiency and stream token volume.

    Implements Ch 9 Eq. (9-1):
        eta_sem = H_text / (f_r * Q_eff * log2(V))

    Epistemic badge: [Exact Algorithm].

    Parameters
    ----------
    frame_rate_hz : float
        Codec frame rate f_r in Hz (e.g., 12.5 Hz for Mimi, 50.0 Hz for high-rate RVQ).
    q_eff : float
        Effective number of codebook streams predicted autoregressively.
    vocab_size : int
        Single-codebook vocabulary size V (must be >= 2 so log2(V) > 0).
    h_text_bps : float
        Semantic entropy rate of spoken text in bits/sec (~25-35 bit/s for English).
    hours : float
        Audio duration in hours for concrete token-count budgeting.
    text_tokens_per_sec : float
        Reference spoken text subword rate (~3.5 subwords/s for conversational English).
    """
    if frame_rate_hz <= 0.0 or q_eff <= 0.0 or vocab_size < 2 or h_text_bps <= 0.0 or hours <= 0.0:
        raise ValueError("frame_rate_hz, q_eff, h_text_bps, hours must be > 0 and vocab_size >= 2.")

    bits_per_token = math.log2(float(vocab_size))
    tokens_per_sec = float(frame_rate_hz) * float(q_eff)
    codec_bps = tokens_per_sec * bits_per_token
    # Semantic efficiency measures what fraction of codec bandwidth actually carries syntax/meaning.
    eta_sem = float(h_text_bps) / codec_bps
    dilution_factor = 1.0 / eta_sem
    token_inflation_vs_text = tokens_per_sec / float(text_tokens_per_sec)

    total_seconds = 3600.0 * float(hours)
    stream_tokens = total_seconds * tokens_per_sec
    text_tokens = total_seconds * float(text_tokens_per_sec)

    return {
        "frame_rate_hz": float(frame_rate_hz),
        "q_eff": float(q_eff),
        "vocab_size": int(vocab_size),
        "bits_per_token": bits_per_token,
        "tokens_per_sec": tokens_per_sec,
        "codec_bps": codec_bps,
        "h_text_bps": float(h_text_bps),
        "eta_sem": eta_sem,
        "dilution_factor": dilution_factor,
        "token_inflation_vs_text": token_inflation_vs_text,
        "hours": float(hours),
        "stream_tokens": stream_tokens,
        "text_tokens_equivalent": text_tokens,
    }


def chinchilla_compute_optimal(
    compute_flops: float,
    e_irred: float = 1.69,
    a_coeff: float = 406.4,
    b_coeff: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
    dilution_factor: float = 1.0,
) -> dict:
    """Solve compute-optimal (N*, D*) under C = 6*N*D for Ch 9 Eq. (9-1).

    Minimizes L(N, D) = E + A * N^(-alpha) + B * (D / kappa)^(-beta) subject to
    6 * N * D = C, where kappa >= 1 is the raw-to-semantic token dilution factor
    (1.0 for clean text; 1 / eta_sem for raw acoustic token streams).

    Epistemic badge: [Exact Algorithm] (closed-form KKT optimum; scaling exponents
    from Hoffmann et al. 2022 serve as a [Mechanistic Toy] baseline for speech dilution).
    """
    if compute_flops <= 0.0 or dilution_factor < 1.0:
        raise ValueError("compute_flops must be > 0 and dilution_factor >= 1.0.")
    if a_coeff <= 0.0 or b_coeff <= 0.0 or alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Scaling coefficients and exponents must be strictly positive.")

    # Inflating B by kappa^beta encodes that kappa raw audio tokens carry 1 semantic unit.
    b_eff = float(b_coeff) * (float(dilution_factor) ** float(beta))
    exp_sum = float(alpha) + float(beta)
    a_exp = float(beta) / exp_sum
    b_exp = float(alpha) / exp_sum
    # G balances marginal parameter gain (alpha*A*N^-alpha) against marginal data gain (beta*B*D^-beta).
    g_ratio = ((float(alpha) * float(a_coeff)) / (float(beta) * b_eff)) ** (1.0 / exp_sum)

    c_over_6 = float(compute_flops) / 6.0
    n_opt = g_ratio * (c_over_6 ** a_exp)
    d_opt = (1.0 / g_ratio) * (c_over_6 ** b_exp)
    d_semantic_opt = d_opt / float(dilution_factor)

    param_term = float(a_coeff) * (n_opt ** (-float(alpha)))
    data_term = b_eff * (d_opt ** (-float(beta)))
    loss_opt = float(e_irred) + param_term + data_term

    # KKT stationarity requires alpha * A * N^(-alpha) == beta * B_eff * D^(-beta).
    kkt_residual = abs(float(alpha) * param_term - float(beta) * data_term)
    # Matching the exact same excess loss as text scales total FLOPs linearly with kappa.
    equal_loss_compute_multiplier = float(dilution_factor)

    return {
        "compute_flops": float(compute_flops),
        "dilution_factor": float(dilution_factor),
        "n_opt": n_opt,
        "d_opt": d_opt,
        "d_semantic_opt": d_semantic_opt,
        "tokens_per_param": d_opt / n_opt,
        "loss_opt": loss_opt,
        "excess_loss": loss_opt - float(e_irred),
        "kkt_residual": kkt_residual,
        "equal_loss_compute_multiplier": equal_loss_compute_multiplier,
    }


def salad_kl_alignment_objective(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    target_ids: np.ndarray,
    lambda_ce: float = 0.25,
) -> dict:
    """Compute SALAD cross-modal forward-KL + CE loss and exact student gradients.

    Implements Ch 9 Eq. (9-2):
        L_SALAD(theta) = E[ D_KL(p_LLM(. | x_t) || p_theta(. | x_a)) + lambda_ce * L_CE ]

    Epistemic badge: [Exact Algorithm].

    Parameters
    ----------
    teacher_logits : np.ndarray, shape (B, V)
        Frozen text-LLM logits evaluated on the ground-truth transcript x_t.
    student_logits : np.ndarray, shape (B, V)
        Trainable audio-conditioned model logits evaluated on audio input x_a.
    target_ids : np.ndarray, shape (B,)
        Ground-truth next-token class indices y for supervised CE.
    lambda_ce : float
        Weight balancing sparse one-hot CE against dense forward-KL teacher geometry.
    """
    t_logits = np.asarray(teacher_logits, dtype=np.float64)  # (B, V)
    s_logits = np.asarray(student_logits, dtype=np.float64)  # (B, V)
    targets = np.asarray(target_ids, dtype=np.int64)  # (B,)
    if t_logits.ndim != 2 or s_logits.shape != t_logits.shape:
        raise ValueError("teacher_logits and student_logits must share 2D shape (B, V).")
    if targets.shape != (t_logits.shape[0],):
        raise ValueError("target_ids must have shape (B,).")

    batch_size = t_logits.shape[0]
    log_p_teacher = _log_softmax(t_logits, axis=-1)  # (B, V)
    p_teacher = np.exp(log_p_teacher)  # (B, V)
    log_q_student = _log_softmax(s_logits, axis=-1)  # (B, V)
    q_student = np.exp(log_q_student)  # (B, V)

    # Forward KL forces the audio student to cover every plausible continuation of the text teacher.
    kl_per_sample = np.sum(p_teacher * (log_p_teacher - log_q_student), axis=-1)  # (B,)
    ce_per_sample = -log_q_student[np.arange(batch_size), targets]  # (B,)

    kl_loss = float(np.mean(kl_per_sample))
    ce_loss = float(np.mean(ce_per_sample))
    total_loss = kl_loss + float(lambda_ce) * ce_loss

    # Analytical logit gradients: d(KL)/dz_s = (q - p_t)/B and d(CE)/dz_s = (q - one_hot)/B.
    one_hot = np.zeros_like(q_student)  # (B, V)
    one_hot[np.arange(batch_size), targets] = 1.0
    grad_kl = (q_student - p_teacher) / float(batch_size)  # (B, V)
    grad_ce = (q_student - one_hot) / float(batch_size)  # (B, V)
    grad_total = grad_kl + float(lambda_ce) * grad_ce  # (B, V)

    # Teacher entropy in bits quantifies the "dark knowledge" absent from sparse one-hot targets.
    teacher_entropy_bits = float(np.mean(-np.sum(p_teacher * log_p_teacher, axis=-1)) / math.log(2.0))

    return {
        "kl_loss": kl_loss,
        "ce_loss": ce_loss,
        "total_loss": total_loss,
        "lambda_ce": float(lambda_ce),
        "teacher_entropy_bits": teacher_entropy_bits,
        "grad_student_logits": grad_total,
    }


# ---------------------------------------------------------------------------
# E09-02: 10-Clip Concrete Emilia S1-S6 Funnel & Noisy DNSMOS Proxy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WildAudioClip:
    """Single wild audio clip traced step-by-step through Emilia-Pipe S1..S6."""

    clip_id: str
    description: str
    duration_s: float
    clipping_pct: float
    has_bgm: bool
    raw_snr_db: float
    sep_snr_db: float
    raw_dnsmos: float
    sep_dnsmos: float
    diar_overlap: float
    wer: float
    truly_clean: bool


# Deterministic 10-clip teaching batch totaling 180.0 s (0.0500 h) where every stage S1..S6
# fires on at least one concrete failure mode while S2 rescues BGM-backed spontaneous speech.
DEFAULT_TEN_WILD_CLIPS: tuple[WildAudioClip, ...] = (
    WildAudioClip("C01", "Corrupt/clipped MP3", 15.0, 0.45, False, 18.0, 18.0, 3.40, 3.40, 0.04, 0.08, False),
    WildAudioClip("C02", "BGM podcast (S2 rescue)", 20.0, 0.02, True, 6.5, 18.0, 2.45, 3.45, 0.05, 0.09, True),
    WildAudioClip("C03", "Unseparable concert", 16.0, 0.05, True, -4.0, 1.2, 1.50, 1.95, 0.10, 0.62, False),
    WildAudioClip("C04", "Crosstalk 2-host talk", 22.0, 0.01, False, 16.5, 16.5, 2.90, 2.90, 0.42, 0.34, False),
    WildAudioClip("C05", "Short cough fragment", 2.0, 0.00, False, 19.0, 19.0, 3.30, 3.30, 0.02, 0.12, False),
    WildAudioClip("C06", "Subway noisy speech", 20.0, 0.03, False, 10.5, 10.5, 2.25, 2.25, 0.06, 0.21, False),
    WildAudioClip("C07", "Borderline reverb room", 20.0, 0.02, False, 11.5, 11.5, 2.78, 2.78, 0.04, 0.18, False),
    WildAudioClip("C08", "Whisper halluc. loop", 20.0, 0.01, False, 17.0, 17.0, 3.35, 3.35, 0.03, 0.55, False),
    WildAudioClip("C09", "Expressive warm voice", 21.0, 0.01, False, 18.5, 18.5, 3.20, 3.20, 0.03, 0.06, True),
    WildAudioClip("C10", "Studio clean lecture", 24.0, 0.00, False, 24.0, 24.0, 3.85, 3.85, 0.01, 0.04, True),
)


def emilia_ten_clip_funnel(
    clips: Sequence[WildAudioClip] = DEFAULT_TEN_WILD_CLIPS,
    dnsmos_threshold: float = 3.0,
    snr_threshold_db: float = 10.0,
    max_clipping_pct: float = 0.10,
    min_sep_snr_db: float = 2.0,
    max_diar_overlap: float = 0.20,
    min_dur_s: float = 3.0,
    max_dur_s: float = 30.0,
    max_wer: float = 0.25,
) -> dict:
    """Trace concrete wild audio clips step-by-step through Emilia-Pipe S1..S6.

    Implements Ch 9 Eq. (9-3) exact multiplicative duration funnel:
        H_clean = H_0 * prod_{k=1}^6 r_k,   Contam_6 = 1 - (1/|S_6|) sum_{i in S_6} c_i

    Epistemic badge: [Exact Algorithm] on [Mechanistic Toy] concrete 10-clip batch.
    """
    if len(clips) == 0:
        raise ValueError("clips must be non-empty.")

    n_clips = len(clips)
    durs = np.array([c.duration_s for c in clips], dtype=np.float64)  # (N_clips,)
    clipping = np.array([c.clipping_pct for c in clips], dtype=np.float64)  # (N_clips,)
    raw_snr = np.array([c.raw_snr_db for c in clips], dtype=np.float64)  # (N_clips,)
    sep_snr = np.array([c.sep_snr_db for c in clips], dtype=np.float64)  # (N_clips,)
    raw_mos = np.array([c.raw_dnsmos for c in clips], dtype=np.float64)  # (N_clips,)
    sep_mos = np.array([c.sep_dnsmos for c in clips], dtype=np.float64)  # (N_clips,)
    overlap = np.array([c.diar_overlap for c in clips], dtype=np.float64)  # (N_clips,)
    wer = np.array([c.wer for c in clips], dtype=np.float64)  # (N_clips,)
    truly_clean = np.array([c.truly_clean for c in clips], dtype=bool)  # (N_clips,)

    # Production stage order matches Ch 9 §9.3.1: cheap acoustic gate (S5) precedes heavy ASR (S6).
    s0 = np.ones(n_clips, dtype=bool)  # (N_clips,)
    s1 = s0 & (clipping < float(max_clipping_pct))  # (N_clips,)
    s2 = s1 & (sep_snr >= float(min_sep_snr_db))  # (N_clips,)
    s3 = s2 & (overlap <= float(max_diar_overlap))  # (N_clips,)
    s4 = s3 & (durs >= float(min_dur_s)) & (durs <= float(max_dur_s))  # (N_clips,)
    s5 = s4 & (sep_mos >= float(dnsmos_threshold)) & (sep_snr >= float(snr_threshold_db))  # (N_clips,)
    s6 = s5 & (wer <= float(max_wer))  # (N_clips,)

    stage_defs = [
        ("S0_raw", s0, raw_mos, raw_snr),
        ("S1_standardize", s1, raw_mos, raw_snr),
        ("S2_separation", s2, sep_mos, sep_snr),
        ("S3_diarization", s3, sep_mos, sep_snr),
        ("S4_vad_3_30s", s4, sep_mos, sep_snr),
        ("S5_dnsmos_snr", s5, sep_mos, sep_snr),
        ("S6_asr_wer", s6, sep_mos, sep_snr),
    ]

    total_sec = float(np.sum(durs))
    total_hours = total_sec / 3600.0
    total_clean = int(np.sum(truly_clean))

    stage_stats: list[dict] = []
    stage_pass_ratios: list[float] = []
    prev_sec = total_sec
    for idx, (name, mask, mos_arr, snr_arr) in enumerate(stage_defs):
        kept_cnt = int(np.sum(mask))
        kept_sec = float(np.sum(durs[mask]))
        kept_hrs = kept_sec / 3600.0
        # Conditional stage pass ratio r_k = H_k / H_{k-1} directly enters Eq. (9-3).
        cond_ratio = (kept_sec / prev_sec) if (idx > 0 and prev_sec > 0.0) else 1.0
        if idx > 0:
            stage_pass_ratios.append(cond_ratio)
        prev_sec = kept_sec

        tp = int(np.sum(mask & truly_clean))
        precision = (tp / float(kept_cnt)) if kept_cnt > 0 else 0.0
        recall = (tp / float(total_clean)) if total_clean > 0 else 0.0
        contam = (1.0 - precision) if kept_cnt > 0 else 0.0
        stage_stats.append(
            {
                "stage": name,
                "clips_kept": kept_cnt,
                "clip_survival": kept_cnt / float(n_clips),
                "kept_seconds": kept_sec,
                "kept_hours": kept_hrs,
                "hour_survival": kept_sec / total_sec,
                "conditional_pass_ratio": cond_ratio,
                "precision": precision,
                "recall": recall,
                "contamination": contam,
                "mean_dnsmos": float(np.mean(mos_arr[mask])) if kept_cnt > 0 else 0.0,
                "mean_snr_db": float(np.mean(snr_arr[mask])) if kept_cnt > 0 else 0.0,
            }
        )

    # Record the exact stage where each clip exits (or KEEP if it survives S6).
    clip_traces: list[dict] = []
    masks_seq = [s1, s2, s3, s4, s5, s6]
    stage_labels = ["S1_clip", "S2_sep", "S3_diar", "S4_vad", "S5_mos_snr", "S6_asr"]
    for i, clip in enumerate(clips):
        fate = "KEEP"
        for lbl, m in zip(stage_labels, masks_seq):
            if not bool(m[i]):
                fate = f"DROP@{lbl}"
                break
        clip_traces.append(
            {
                "clip_id": clip.clip_id,
                "description": clip.description,
                "duration_s": clip.duration_s,
                "has_bgm": clip.has_bgm,
                "raw_snr_db": clip.raw_snr_db,
                "sep_snr_db": clip.sep_snr_db,
                "raw_dnsmos": clip.raw_dnsmos,
                "sep_dnsmos": clip.sep_dnsmos,
                "diar_overlap": clip.diar_overlap,
                "wer": clip.wer,
                "truly_clean": clip.truly_clean,
                "fate": fate,
            }
        )

    # Verify multiplicative product identity H_0 * prod(r_k) == H_clean.
    product_retention = float(np.prod(stage_pass_ratios))
    final = stage_stats[-1]
    f1_score = (
        (2.0 * final["precision"] * final["recall"]) / (final["precision"] + final["recall"])
        if (final["precision"] + final["recall"]) > 0.0
        else 0.0
    )

    return {
        "dnsmos_threshold": float(dnsmos_threshold),
        "raw_seconds": total_sec,
        "raw_hours": total_hours,
        "kept_seconds": final["kept_seconds"],
        "kept_hours": final["kept_hours"],
        "hour_survival": final["hour_survival"],
        "product_retention_check": product_retention,
        "product_identity_err": abs(total_hours * product_retention - final["kept_hours"]),
        "stage_pass_ratios": stage_pass_ratios,
        "final_clips_kept": final["clips_kept"],
        "final_precision": final["precision"],
        "final_recall": final["recall"],
        "final_f1": f1_score,
        "final_contamination": final["contamination"],
        "stages": stage_stats,
        "clip_traces": clip_traces,
    }


def emilia_ten_clip_threshold_sweep(
    thresholds: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0),
    clips: Sequence[WildAudioClip] = DEFAULT_TEN_WILD_CLIPS,
) -> dict:
    """Sweep DNSMOS threshold tau across the 10-clip batch to expose yield vs. precision/recall.

    Implements Ch 9 Eq. (9-3)..(9-4) threshold trade-off trace.
    Epistemic badge: [Exact Algorithm].
    """
    rows = []
    for thr in thresholds:
        res = emilia_ten_clip_funnel(clips=clips, dnsmos_threshold=float(thr))
        rows.append(
            {
                "dnsmos_threshold": float(thr),
                "clips_kept": res["final_clips_kept"],
                "kept_seconds": res["kept_seconds"],
                "hour_survival": res["hour_survival"],
                "precision": res["final_precision"],
                "recall": res["final_recall"],
                "f1": res["final_f1"],
                "contamination": res["final_contamination"],
            }
        )
    return {"thresholds": [float(t) for t in thresholds], "rows": rows}


def dnsmos_bayesian_proxy_curve(
    thresholds: Sequence[float] = (2.0, 2.5, 3.0, 3.5, 4.0),
    sigma_q: float = 0.18,
    clean_prior: float = 0.65,
    clean_mean_q: float = 3.55,
    clean_std_q: float = 0.28,
    noisy_mean_q: float = 2.45,
    noisy_std_q: float = 0.32,
    sample_q: float = 3.20,
) -> dict:
    """Exact Bayesian posterior precision & false-rejection curve under noisy DNSMOS proxy.

    Implements Ch 9 Eq. (9-4):
        P(q_hat >= tau | q) = Phi((q - tau) / sigma_q)
        mu_y(tau) = E[Phi((q - tau) / sigma_q) | c = y] = Phi((mu_y - tau) / sqrt(s_y^2 + sigma_q^2))
        Prec(tau) = (pi_c * mu_1(tau)) / (pi_c * mu_1(tau) + (1 - pi_c) * mu_0(tau))

    Epistemic badge: [Exact Algorithm].
    """
    if sigma_q <= 0.0 or not (0.0 < clean_prior < 1.0):
        raise ValueError("sigma_q must be > 0 and clean_prior must lie in (0, 1).")

    taus = np.asarray(thresholds, dtype=np.float64)  # (M,)
    # Exact marginalization of a Gaussian quality prior with independent N(0, sigma_q^2) proxy jitter.
    eff_std_1 = math.sqrt(clean_std_q**2 + sigma_q**2)
    eff_std_0 = math.sqrt(noisy_std_q**2 + sigma_q**2)
    mu_1 = _normal_cdf((clean_mean_q - taus) / eff_std_1)  # (M,)
    mu_0 = _normal_cdf((noisy_mean_q - taus) / eff_std_0)  # (M,)

    numer = clean_prior * mu_1  # (M,)
    denom = numer + (1.0 - clean_prior) * mu_0  # (M,)
    posterior_prec = np.where(denom > 0.0, numer / np.maximum(denom, 1e-30), 0.0)  # (M,)

    # Pointwise survival probability for a concrete expressive voice clip (e.g., q = 3.20).
    sample_pass_prob = _normal_cdf((sample_q - taus) / sigma_q)  # (M,)
    sample_false_reject = 1.0 - sample_pass_prob  # (M,)

    return {
        "thresholds": taus,
        "sigma_q": float(sigma_q),
        "clean_recall_mu1": mu_1,
        "noisy_pass_mu0": mu_0,
        "posterior_precision": posterior_prec,
        "sample_q": float(sample_q),
        "sample_pass_prob": sample_pass_prob,
        "sample_false_reject_prob": sample_false_reject,
    }


# ---------------------------------------------------------------------------
# E09-03: Audio-Token 4-Gram Shingle Jaccard & MinHash LSH Band Curve
# ---------------------------------------------------------------------------


def distinct_4gram_ratio(text: str) -> float | None:
    """Fraction of unique four-character windows in E09-11, undefined below four characters."""
    windows = len(text) - 3
    if windows <= 0:
        return None
    return len({text[i:i + 4] for i in range(windows)}) / windows


def extract_ngrams(tokens: Sequence[int], n: int = 4) -> set[tuple[int, ...]]:
    """Convert a discrete audio-token stream into its set of overlapping n-gram shingles.

    Epistemic badge: [Exact Algorithm] — preprocessing step for Ch 9 Eq. (9-5).
    """
    if n < 1:
        raise ValueError("n must be >= 1.")
    seq = tuple(int(t) for t in tokens)
    if len(seq) < n:
        return set()
    # Slide a stride-1 window so minor trimming or codec jitter only disturbs local n-grams.
    return {seq[i : i + n] for i in range(len(seq) - n + 1)}


def exact_jaccard(set_a: set, set_b: set) -> float:
    """Exact Jaccard similarity |A cap B| / |A cup B| in [0, 1].

    Epistemic badge: [Exact Algorithm].
    """
    union = set_a | set_b
    if not union:
        return 1.0
    return float(len(set_a & set_b)) / float(len(union))


def minhash_lsh_curve(
    similarities: Sequence[float] | np.ndarray,
    bands: int = 16,
    rows: int = 8,
) -> dict:
    """Evaluate exact MinHash LSH band collision S-curve and inflection threshold.

    Implements Ch 9 Eq. (9-5):
        P_hit(s; b, r) = 1 - (1 - s^r)^b,     s* approx (1 / b)^(1 / r)

    Epistemic badge: [Exact Algorithm].
    """
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in (bands, rows)):
        raise ValueError("bands and rows must be positive integers.")
    s_arr = np.asarray(similarities, dtype=np.float64)  # (M,)
    if not np.all(np.isfinite(s_arr)) or np.any((s_arr < 0.0) | (s_arr > 1.0)):
        raise ValueError("All Jaccard similarities must lie in [0, 1].")

    # All r rows in one band must match (prob s^r); hit occurs if >= 1 of b bands matches.
    p_hit = 1.0 - np.power(1.0 - np.power(s_arr, float(rows)), float(bands))  # (M,)
    s_star = (1.0 / float(bands)) ** (1.0 / float(rows))
    # Exact probability right at s* = (1/b)^(1/r) equals 1 - (1 - 1/b)^b (~ 1 - 1/e).
    p_hit_at_s_star = 1.0 - (1.0 - 1.0 / float(bands)) ** float(bands)

    return {
        "bands": int(bands),
        "rows": int(rows),
        "num_hashes": int(bands * rows),
        "similarities": s_arr,
        "p_hit": p_hit,
        "s_star": float(s_star),
        "p_hit_at_s_star": float(p_hit_at_s_star),
    }


def audio_shingle_minhash_demo(
    seq_a: Sequence[int] = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11),
    seq_b: Sequence[int] = (12, 45, 7, 99, 3, 18, 42, 7, 55, 88),
    seq_c: Sequence[int] = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19),
    ngram_n: int = 4,
    bands: int = 16,
    rows: int = 8,
    seed: int = 2026,
) -> dict:
    """Trace two concrete audio-token streams through 4-gram shingles & K=b*r MinHash LSH.

    Implements Ch 9 Eq. (9-5) both analytically and via an actual deterministic
    universal-hashing MinHash signature matrix of shape (K, 3).

    Epistemic badge: [Exact Algorithm].
    """
    shingles_a = extract_ngrams(seq_a, n=ngram_n)
    shingles_b = extract_ngrams(seq_b, n=ngram_n)
    shingles_c = extract_ngrams(seq_c, n=ngram_n)

    jaccard_ab = exact_jaccard(shingles_a, shingles_b)
    jaccard_ac = exact_jaccard(shingles_a, shingles_c)
    # Keep the fixed four sweep points separate from a caller's actual pair.
    points = [0.30, 0.75, 0.80, 0.85, jaccard_ab]
    curve_a = minhash_lsh_curve(points, bands=bands, rows=rows)
    curve_b = minhash_lsh_curve(points, bands=32, rows=4)

    # Encode each 4-gram tuple into a 31-bit integer mod (2^31 - 1) so a*x + b never overflows int64.
    prime = (1 << 31) - 1  # Mersenne prime 2^31 - 1 keeps products safely inside int64.
    k_hashes = int(bands) * int(rows)
    rng = np.random.default_rng(seed)
    a_coeff = rng.integers(1, prime - 1, size=k_hashes, dtype=np.int64)  # (K,)
    b_coeff = rng.integers(0, prime - 1, size=k_hashes, dtype=np.int64)  # (K,)

    def _shingle_id(shingle: tuple[int, ...]) -> int:
        acc = 0
        for tok in shingle:
            # Base-4099 polynomial rolling integer encoding handles standard <=4096 codec vocabs cleanly.
            acc = (acc * 4099 + int(tok) + 1) % prime
        return acc

    def _signature(shingles: set[tuple[int, ...]]) -> np.ndarray:
        if not shingles:
            return np.full(k_hashes, prime, dtype=np.int64)
        ids = np.array([_shingle_id(s) for s in sorted(shingles)], dtype=np.int64)  # (S,)
        # Evaluate all K universal hash functions over all S shingles in one broadcast matrix (K, S).
        hashed = (a_coeff[:, None] * ids[None, :] + b_coeff[:, None]) % prime  # (K, S)
        return np.min(hashed, axis=1)  # (K,)

    sig_a = _signature(shingles_a)  # (K,)
    sig_b = _signature(shingles_b)  # (K,)
    sig_c = _signature(shingles_c)  # (K,)

    est_jaccard_ab = float(np.mean(sig_a == sig_b))
    est_jaccard_ac = float(np.mean(sig_a == sig_c))

    # Reshape K = b * r signatures into (b, r) bands to test exact band-collision LSH lookup.
    bands_a = sig_a.reshape(bands, rows)  # (b, r)
    bands_b = sig_b.reshape(bands, rows)  # (b, r)
    bands_c = sig_c.reshape(bands, rows)  # (b, r)
    matched_bands_ab = int(np.sum(np.all(bands_a == bands_b, axis=1)))
    matched_bands_ac = int(np.sum(np.all(bands_a == bands_c, axis=1)))

    def summarize(curve: dict) -> dict:
        return {
            "s_star": curve["s_star"],
            "p_hit_at_s_star": curve["p_hit_at_s_star"],
            "p_hit_s030": float(curve["p_hit"][0]),
            "p_hit_s075": float(curve["p_hit"][1]),
            "p_hit_s080": float(curve["p_hit"][2]),
            "p_hit_s085": float(curve["p_hit"][3]),
            "p_hit_ab": float(curve["p_hit"][4]),
        }

    return {
        "ngram_n": int(ngram_n),
        "shingles_a_count": len(shingles_a),
        "shingles_b_count": len(shingles_b),
        "shingles_c_count": len(shingles_c),
        "intersection_ab": len(shingles_a & shingles_b),
        "union_ab": len(shingles_a | shingles_b),
        "exact_jaccard_ab": jaccard_ab,
        "exact_jaccard_ac": jaccard_ac,
        "minhash_est_jaccard_ab": est_jaccard_ab,
        "minhash_est_jaccard_ac": est_jaccard_ac,
        "matched_bands_ab": matched_bands_ab,
        "matched_bands_ac": matched_bands_ac,
        "lsh_collide_ab": bool(matched_bands_ab > 0),
        "lsh_collide_ac": bool(matched_bands_ac > 0),
        f"config_a_b{bands}_r{rows}": summarize(curve_a),
        "config_b_b32_r4": summarize(curve_b),
        "shingles_a_sorted": sorted(shingles_a),
        "shingles_b_sorted": sorted(shingles_b),
    }


# ---------------------------------------------------------------------------
# E09-04: Multimodal 4-Way Data Licensing & Contamination Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusSourceRecord:
    """Four-layer licensing & eval-overlap metadata for a pretraining audio corpus."""

    name: str
    raw_hours: float
    l1_code_license: str
    l2_teacher_license: str
    l3_audio_license: str
    l4_consent_ok: bool
    commercial_clean_fraction: float
    contagion_flag: str
    eval_overlap_clips: int
    audited_clips: int
    remediation: str


# Six-source exercise assumptions only. No live authorization or corpus access.
DEFAULT_SIX_SOURCE_MIX: tuple[CorpusSourceRecord, ...] = (
    CorpusSourceRecord(
        name="LibriSpeech",
        raw_hours=960.0,
        l1_code_license="Apache-2.0",
        l2_teacher_license="Human-LibriVox",
        l3_audio_license="CC-BY-4.0",
        l4_consent_ok=True,
        commercial_clean_fraction=1.00,
        contagion_flag="CLEAN",
        eval_overlap_clips=0,
        audited_clips=100,
        remediation="Keep train-960; strictly exclude test-clean/test-other",
    ),
    CorpusSourceRecord(
        name="Emilia",
        raw_hours=101654.0,
        l1_code_license="MIT",
        l2_teacher_license="MIT/CC-BY-4.0",
        l3_audio_license="CC-BY-NC-4.0",
        l4_consent_ok=False,
        commercial_clean_fraction=0.00,
        contagion_flag="NC_WEIGHT_CONTAGION",
        eval_overlap_clips=4,
        audited_clips=100,
        remediation="Hard-block original Emilia; swap to isolated Emilia-YODAS/ (CC-BY-4.0)",
    ),
    CorpusSourceRecord(
        name="WenetSpeech",
        raw_hours=10000.0,
        l1_code_license="Apache-2.0",
        l2_teacher_license="Weak-ASR-Subtitles",
        l3_audio_license="CC-BY-NC-4.0",
        l4_consent_ok=False,
        commercial_clean_fraction=0.00,
        contagion_flag="NC_WEIGHT_CONTAGION",
        eval_overlap_clips=3,
        audited_clips=100,
        remediation="Hard-block for commercial models; use AISHELL-1/3 or licensed ZH speech",
    ),
    CorpusSourceRecord(
        name="AudioSet",
        raw_hours=5800.0,
        l1_code_license="Apache-2.0",
        l2_teacher_license="Human-Weak-Labels",
        l3_audio_license="CC-BY-4.0-meta + YouTube-ToS",
        l4_consent_ok=False,
        commercial_clean_fraction=0.00,
        contagion_flag="TOS_AND_LINK_ROT",
        eval_overlap_clips=5,
        audited_clips=100,
        remediation="Block YouTube audio scraping; replace with CC0/CC-BY filtered Freesound",
    ),
    CorpusSourceRecord(
        name="GigaSpeech",
        raw_hours=10000.0,
        l1_code_license="Apache-2.0",
        l2_teacher_license="Forced-Alignment",
        l3_audio_license="Academic-NonCommercial",
        l4_consent_ok=False,
        commercial_clean_fraction=0.00,
        contagion_flag="NC_WEIGHT_CONTAGION",
        eval_overlap_clips=2,
        audited_clips=100,
        remediation="Hard-block for commercial weights; replace with Granary/LibriHeavy/YODAS v3",
    ),
    CorpusSourceRecord(
        name="FSD50K",
        raw_hours=108.3,
        l1_code_license="Apache-2.0",
        l2_teacher_license="Human-Verified",
        l3_audio_license="Mixed CC0/CC-BY/CC-BY-NC",
        l4_consent_ok=True,
        commercial_clean_fraction=0.78,
        contagion_flag="CONDITIONAL_STRIP_NC",
        eval_overlap_clips=1,
        audited_clips=100,
        remediation="Run per-clip license filter to strip ~22% CC-BY-NC Freesound clips",
    ),
)


def _source_decision(src: CorpusSourceRecord) -> str:
    """Check the exercise's reviewed labels before applying its retained shares."""
    if src.l4_consent_ok is not True:
        return "BLOCK"
    if not all(isinstance(tag, str) for tag in (
        src.l1_code_license, src.l2_teacher_license, src.l3_audio_license, src.contagion_flag
    )):
        return "BLOCK"
    if src.l1_code_license not in ("MIT", "Apache-2.0", "MPL-2.0"):
        return "BLOCK"
    if src.l2_teacher_license not in (
        "MIT", "Apache-2.0", "MIT/CC-BY-4.0", "CC-BY-4.0", "Human-LibriVox",
        "Human-Verified", "Whisper-Pseudo", "Community-Verified",
    ):
        return "BLOCK"
    share = src.commercial_clean_fraction
    if type(share) not in (int, float) or not 0 < share <= 1:
        return "BLOCK"
    if src.contagion_flag == "CLEAN" and share == 1 and src.eval_overlap_clips == 0:
        if src.l3_audio_license in ("CC0-1.0", "CC-BY-4.0"):
            return "PASS"
    # Only the reviewed mixed example has a known fraction after per-clip filtering.
    if (src.contagion_flag == "CONDITIONAL_STRIP_NC" and src.name == "FSD50K"
            and src.l3_audio_license == "Mixed CC0/CC-BY/CC-BY-NC" and share == 0.78):
        return "CONDITIONAL_FILTER"
    if src.contagion_flag == "CONDITIONAL_DECONTAM" and 0 < src.eval_overlap_clips < src.audited_clips:
        overlap = src.eval_overlap_clips / src.audited_clips
        allowed = tuple(f"{tag} ({overlap:.1%} eval overlap)" for tag in ("CC0-1.0", "CC-BY-4.0"))
        if src.l3_audio_license in allowed and math.isclose(share, 1 - overlap, rel_tol=1e-12):
            return "CONDITIONAL_FILTER"
    return "BLOCK"


def multimodal_license_and_contamination_audit(
    sources: Sequence[CorpusSourceRecord] = DEFAULT_SIX_SOURCE_MIX,
    speaker_cos_threshold: float = 0.75,
) -> dict:
    """Audit a 6-source multimodal mix for 4-layer license contagion & test-set leakage.

    In §9.2.3 the fourth field represents a prior consent review. This toy
    computes hours under the supplied assumptions, without verifying documents.
    In §9.4.1 held-out labels identify true leaks independently of the threshold.
    """
    if len(sources) == 0:
        raise ValueError("sources must be non-empty.")
    if not -1.0 <= speaker_cos_threshold <= 1.0:
        raise ValueError("speaker_cos_threshold must be in [-1, 1].")

    total_raw_hours = 0.0
    commercial_clean_hours = 0.0
    strictly_clean_hours = 0.0
    total_audited_clips = 0
    total_eval_overlap_clips = 0

    clean_sources: list[str] = []
    conditional_sources: list[str] = []
    blocked_sources: list[str] = []
    source_reports: list[dict] = []

    for src in sources:
        if not math.isfinite(src.raw_hours) or src.raw_hours <= 0:
            raise ValueError("raw_hours must be positive and finite.")
        if not 0 <= src.eval_overlap_clips <= src.audited_clips:
            raise ValueError("eval overlap must be within the audited clip count.")
        total_raw_hours += src.raw_hours
        decision = _source_decision(src)
        kept_hours = 0.0 if decision == "BLOCK" else src.raw_hours * src.commercial_clean_fraction
        commercial_clean_hours += kept_hours
        total_audited_clips += src.audited_clips
        total_eval_overlap_clips += src.eval_overlap_clips

        if decision == "PASS":
            clean_sources.append(src.name)
            strictly_clean_hours += src.raw_hours
        elif decision == "CONDITIONAL_FILTER":
            conditional_sources.append(src.name)
        else:
            blocked_sources.append(src.name)

        source_reports.append(
            {
                "name": src.name,
                "raw_hours": src.raw_hours,
                "l1_code": src.l1_code_license,
                "l2_teacher": src.l2_teacher_license,
                "l3_audio": src.l3_audio_license,
                "l4_consent_ok": src.l4_consent_ok,
                "contagion_flag": src.contagion_flag,
                "gate_decision": decision,
                "commercial_clean_hours": kept_hours,
                "clip_leakage_rate": src.eval_overlap_clips / float(max(src.audited_clips, 1)),
                "remediation": src.remediation,
            }
        )

    # Weight contagion is conjunctive: even 1 blocked or unfiltered NC source taints the weights.
    naive_mix_commercial_safe = (len(blocked_sources) == 0) and (len(conditional_sources) == 0)
    raw_clip_leakage_rate = total_eval_overlap_clips / float(max(total_audited_clips, 1))

    # Concrete 6-train x 3-eval speaker embedding audit showing why LSH alone misses same-speaker
    # different-utterance leaks (T0 is an exact LSH clip dup; T2 is same speaker, different text!).
    train_emb = np.array(
        [
            [0.98, 0.15, 0.10, 0.08],  # T0: matches Eval E0 (exact clip LSH + same speaker)
            [0.10, 0.95, 0.25, 0.15],  # T1: clean unique speaker
            [0.14, 0.12, 0.96, 0.21],  # T2: same speaker as Eval E1, DIFFERENT text (LSH misses!)
            [0.20, 0.25, 0.15, 0.93],  # T3: clean unique speaker
            [-0.85, 0.40, 0.25, 0.22],  # T4: clean unique speaker
            [0.35, -0.82, 0.35, 0.28],  # T5: clean unique speaker
        ],
        dtype=np.float64,
    )  # (6, 4)
    eval_emb = np.array(
        [
            [0.97, 0.18, 0.12, 0.10],  # E0: LibriSpeech / Eval anchor 0
            [0.12, 0.10, 0.97, 0.18],  # E1: Zero-shot speaker eval anchor 1
            [-0.10, -0.15, -0.20, -0.96],  # E2: Disjoint eval speaker 2
        ],
        dtype=np.float64,
    )  # (3, 4)
    train_norm = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)  # (6, 4)
    eval_norm = eval_emb / np.linalg.norm(eval_emb, axis=1, keepdims=True)  # (3, 4)
    cos_matrix = train_norm @ eval_norm.T  # (6, 3)

    max_eval_cos = np.max(cos_matrix, axis=1)  # (6,)
    lsh_clip_hit = np.array([True, False, False, False, False, False], dtype=bool)  # (6,)
    speaker_leak_hit = max_eval_cos >= float(speaker_cos_threshold)  # (6,)
    combined_decontam_drop = lsh_clip_hit | speaker_leak_hit  # (6,)

    # Residual speaker leakage if a team runs clip-level LSH only vs full LSH + speaker disjointness.
    n_train_toy = train_emb.shape[0]
    known_leaks = np.array([True, False, True, False, False, False])
    raw_toy_leak_rate = float(np.mean(known_leaks))
    lsh_only_survivors = ~lsh_clip_hit
    lsh_only_residual_leak = float(np.mean(known_leaks[lsh_only_survivors]))
    full_gate_survivors = ~combined_decontam_drop
    retained_labels = known_leaks[full_gate_survivors]
    post_full_gate_leak = float(np.mean(retained_labels)) if retained_labels.size else None

    return {
        "n_sources": len(sources),
        "total_raw_hours": total_raw_hours,
        "strictly_clean_hours": strictly_clean_hours,
        "commercial_clean_hours_after_filter": commercial_clean_hours,
        "blocked_hours": total_raw_hours - commercial_clean_hours,
        "clean_hour_fraction": commercial_clean_hours / total_raw_hours,
        "naive_mix_commercial_safe": naive_mix_commercial_safe,
        "clean_sources": clean_sources,
        "conditional_sources": conditional_sources,
        "blocked_sources": blocked_sources,
        "raw_clip_leakage_rate": raw_clip_leakage_rate,
        "speaker_cos_threshold": float(speaker_cos_threshold),
        "toy_max_eval_cos": max_eval_cos.tolist(),
        "toy_lsh_hits": lsh_clip_hit.tolist(),
        "toy_speaker_hits": speaker_leak_hit.tolist(),
        "toy_lsh_flagged_count": int(np.sum(lsh_clip_hit)),
        "toy_speaker_flagged_count": int(np.sum(speaker_leak_hit)),
        "toy_combined_flagged_count": int(np.sum(combined_decontam_drop)),
        "toy_raw_leak_rate": raw_toy_leak_rate,
        "toy_lsh_only_residual_leak_rate": lsh_only_residual_leak,
        "toy_post_full_gate_leak_rate": post_full_gate_leak,
        "toy_clean_kept_count": int(np.count_nonzero(~retained_labels)),
        "toy_total_kept_count": int(retained_labels.size),
        "toy_leaks_kept_count": int(np.count_nonzero(retained_labels)),
        "toy_total_train": n_train_toy,
        "source_reports": source_reports,
    }


# ---------------------------------------------------------------------------
# E09-05: Synchformer 5-Lag Audiovisual Alignment Filter
# ---------------------------------------------------------------------------


def synchformer_av_lag_scores(
    visual_feats: np.ndarray,
    audio_feats: np.ndarray,
    candidate_lags_ms: Sequence[int] = (-240, -120, 0, 80, 200),
    fps: float = 25.0,
    itu_min_ms: float = -45.0,
    itu_max_ms: float = 125.0,
    margin_threshold: float = 0.20,
) -> dict:
    """Compute cross-modal cosine lag curve, SyncMargin & ITU-R BT.1359 pass/reject gate.

    Implements Ch 9 Eq. (9-6):
        S(Delta_tau) = (1 / T) sum_t <v_t, a_{t + Delta_tau}> / (||v_t|| ||a_{t + Delta_tau}||)
        Delta_tau_hat = argmax S(Delta_tau)
        SyncMargin    = S(Delta_tau_hat) - median_tau S(tau)

    Cross-correlation lag uses Delta_tau = t_audio - t_video = -Delta_AV:
    positive lag means audio arrives late (Delta_tau in [-45, +125] ms), matching
    ITU-R BT.1359-1 / ITU-T J.248 Delta_AV = t_video - t_audio in [-125, +45] ms.

    Epistemic badge: [Exact Algorithm].
    """
    v = np.asarray(visual_feats, dtype=np.float64)  # (T, d)
    a = np.asarray(audio_feats, dtype=np.float64)  # (T, d)
    if v.ndim != 2 or a.shape != v.shape:
        raise ValueError("visual_feats and audio_feats must have identical 2D shape (T, d).")

    t_len = v.shape[0]
    frame_ms = 1000.0 / float(fps)
    # Unit-normalize each frame vector once so dot products directly yield cosine similarity.
    v_unit = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)  # (T, d)
    a_unit = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)  # (T, d)

    lags_ms = [int(x) for x in candidate_lags_ms]
    scores = np.zeros(len(lags_ms), dtype=np.float64)  # (L,)
    for idx, lag_ms in enumerate(lags_ms):
        shift = int(round(lag_ms / frame_ms))
        if abs(shift) >= t_len:
            raise ValueError(f"Lag {lag_ms} ms ({shift} frames) exceeds sequence length T={t_len}.")
        # Pair v_t with a_{t + shift} over the valid overlapping time indices.
        if shift >= 0:
            v_slice = v_unit[: t_len - shift]  # (T - shift, d)
            a_slice = a_unit[shift:]  # (T - shift, d)
        else:
            v_slice = v_unit[-shift:]  # (T + shift, d)
            a_slice = a_unit[: t_len + shift]  # (T + shift, d)
        scores[idx] = float(np.mean(np.sum(v_slice * a_slice, axis=1)))

    best_idx = int(np.argmax(scores))
    est_lag_ms = lags_ms[best_idx]
    peak_score = float(scores[best_idx])
    median_score = float(np.median(scores))
    sync_margin = peak_score - median_score

    in_itu_window = bool(float(itu_min_ms) <= float(est_lag_ms) <= float(itu_max_ms))
    margin_pass = bool(sync_margin >= float(margin_threshold))
    av_sync_pass = bool(in_itu_window and margin_pass)

    if av_sync_pass:
        route = "KEEP_AV_SYNC"
    elif margin_pass:
        # Strong visual-audio peak exists outside ITU window: shift audio by -est_lag_ms to salvage.
        route = "REJECT_OR_RESYNC"
    else:
        # Flat lag curve signals off-screen narration or BGM unrelated to on-screen motion.
        route = "ROUTE_AUDIO_ONLY"

    return {
        "candidate_lags_ms": lags_ms,
        "lag_scores": scores,
        "est_lag_ms": est_lag_ms,
        "est_delta_av_ms": -est_lag_ms,
        "peak_score": peak_score,
        "median_score": median_score,
        "sync_margin": sync_margin,
        "in_itu_window": in_itu_window,
        "margin_pass": margin_pass,
        "av_sync_pass": av_sync_pass,
        "route": route,
    }


def simulate_synchformer_five_lag_suite(
    candidate_lags_ms: tuple[int, ...] = (-240, -120, 0, 80, 200),
    t_frames: int = 80,
    d_feat: int = 16,
    fps: float = 25.0,
    noise_std: float = 0.35,
    margin_threshold: float = 0.20,
    seed: int = 2026,
) -> dict:
    """Simulate 5 concrete AV lag offsets plus an off-screen voiceover diagnostic clip.

    Implements Ch 9 Eq. (9-6) across lags (-240, -120, 0, +80, +200) ms at 25 fps.
    Epistemic badge: [Mechanistic Toy] stream generator + [Exact Algorithm] Synchformer gate.
    """
    rng = np.random.default_rng(seed)
    frame_ms = 1000.0 / float(fps)
    clip_results: list[dict] = []

    for true_lag_ms in candidate_lags_ms:
        shift = int(round(true_lag_ms / frame_ms))
        # Generate independent frame events so cross-correlation spikes cleanly at the true lag.
        v_raw = rng.normal(0.0, 1.0, size=(t_frames, d_feat))  # (T, d)
        a_raw = rng.normal(0.0, 1.0, size=(t_frames, d_feat))  # (T, d)
        noise = rng.normal(0.0, noise_std, size=(t_frames, d_feat))  # (T, d)

        # Place visual event v_t into audio frame t + shift so audio lags visual by +true_lag_ms.
        if shift >= 0:
            a_raw[shift:] = v_raw[: t_frames - shift] + noise[shift:]
        else:
            a_raw[: t_frames + shift] = v_raw[-shift:] + noise[: t_frames + shift]

        res = synchformer_av_lag_scores(
            v_raw,
            a_raw,
            candidate_lags_ms=candidate_lags_ms,
            fps=fps,
            margin_threshold=margin_threshold,
        )
        clip_results.append(
            {
                "clip_label": f"talker_lag_{true_lag_ms:+d}ms",
                "true_lag_ms": int(true_lag_ms),
                "est_lag_ms": res["est_lag_ms"],
                "peak_score": res["peak_score"],
                "median_score": res["median_score"],
                "sync_margin": res["sync_margin"],
                "in_itu_window": res["in_itu_window"],
                "av_sync_pass": res["av_sync_pass"],
                "route": res["route"],
                "lag_scores": [round(float(x), 4) for x in res["lag_scores"]],
            }
        )

    # Diagnostic 6th clip: uncorrelated off-screen voiceover (flat S(Delta_tau), tiny SyncMargin).
    v_off = rng.normal(0.0, 1.0, size=(t_frames, d_feat))  # (T, d)
    a_off = rng.normal(0.0, 1.0, size=(t_frames, d_feat))  # (T, d)
    off_res = synchformer_av_lag_scores(
        v_off,
        a_off,
        candidate_lags_ms=candidate_lags_ms,
        fps=fps,
        margin_threshold=margin_threshold,
    )
    offscreen_report = {
        "clip_label": "offscreen_voiceover",
        "true_lag_ms": None,
        "est_lag_ms": off_res["est_lag_ms"],
        "peak_score": off_res["peak_score"],
        "median_score": off_res["median_score"],
        "sync_margin": off_res["sync_margin"],
        "in_itu_window": off_res["in_itu_window"],
        "av_sync_pass": off_res["av_sync_pass"],
        "route": off_res["route"],
        "lag_scores": [round(float(x), 4) for x in off_res["lag_scores"]],
    }

    pass_mask = [c["av_sync_pass"] for c in clip_results]
    est_lags = [c["est_lag_ms"] for c in clip_results]
    exact_lag_recovery = all(c["est_lag_ms"] == c["true_lag_ms"] for c in clip_results)

    return {
        "candidate_lags_ms": list(candidate_lags_ms),
        "itu_window_ms": [-45, 125],
        "itu_bt1359_delta_av_window_ms": [-125, 45],
        "margin_threshold": float(margin_threshold),
        "pass_mask": pass_mask,
        "est_lags_ms": est_lags,
        "exact_lag_recovery": exact_lag_recovery,
        "n_passed_five_lags": int(sum(pass_mask)),
        "clips": clip_results,
        "offscreen_clip": offscreen_report,
    }


# ---------------------------------------------------------------------------
# E09-06: Recursive Synthetic Model Collapse Evolution & Fixed Point
# ---------------------------------------------------------------------------


def recursive_model_collapse_evolution(
    rho_reals: Sequence[float] = (0.0, 0.25, 0.50),
    n_generations: int = 10,
    sigma0_sq: float = 1.0,
    gamma_dec: float = 0.85,
    n_eff: float | None = 100.0,
) -> dict:
    """Evolve prosody variance across synthetic generations and verify fixed point.

    Implements Ch 9 Eq. (9-7):
        E[sigma_g^2] = rho_real * sigma_0^2 + (1 - rho_real) * alpha * E[sigma_{g-1}^2]
        sigma_inf^2  = (rho_real / (1 - (1 - rho_real) * alpha)) * sigma_0^2
    The two groups must have equal means. Otherwise add the between-group
    variance rho_real * (1-rho_real) * (mean_real - mean_synthetic)**2.
    For iid samples with denominator n, the expected empirical variance is
    (1 - 1/n) times population variance. Denominator n-1 removes this bias.
    Substituting n_eff is a modeling choice. alpha = gamma_dec * (1 - 1/n_eff).

    Epistemic badge: [Exact Algorithm].
    """
    if sigma0_sq <= 0.0 or not (0.0 < gamma_dec < 1.0):
        raise ValueError("sigma0_sq must be > 0 and gamma_dec must lie in (0, 1).")
    if n_eff is not None and n_eff <= 1.0:
        raise ValueError("n_eff must be > 1.0 (or None for infinite-sample limit).")
    if n_generations < 1:
        raise ValueError("n_generations must be >= 1.")

    # The toy uses denominator n before replacing n by n_eff.
    finite_sample_factor = 1.0 if n_eff is None else (1.0 - 1.0 / float(n_eff))
    alpha = float(gamma_dec) * finite_sample_factor

    trajectories: dict[str, dict] = {}
    for rho in rho_reals:
        rho_f = float(rho)
        if not (0.0 <= rho_f <= 1.0):
            raise ValueError("Each rho_real must lie in [0, 1].")

        q = (1.0 - rho_f) * alpha
        sigma_inf_sq = (rho_f / (1.0 - q)) * float(sigma0_sq)

        # Iterative step-by-step recurrence from Gen 0 to Gen n_generations.
        var_iter = np.zeros(n_generations + 1, dtype=np.float64)  # (G + 1,)
        var_iter[0] = float(sigma0_sq)
        for g in range(1, n_generations + 1):
            var_iter[g] = rho_f * float(sigma0_sq) + q * var_iter[g - 1]

        # Closed-form geometric-series trajectory sigma_inf^2 + (sigma_0^2 - sigma_inf^2) * q^g.
        gens = np.arange(n_generations + 1, dtype=np.float64)  # (G + 1,)
        var_closed = sigma_inf_sq + (float(sigma0_sq) - sigma_inf_sq) * np.power(q, gens)  # (G + 1,)

        # Verify exact fixed-point invariance and asymptotic convergence at Gen 50.
        fixed_point_residual = abs((rho_f * float(sigma0_sq) + q * sigma_inf_sq) - sigma_inf_sq)
        var_gen50 = sigma_inf_sq + (float(sigma0_sq) - sigma_inf_sq) * (q**50)

        key = f"rho_{rho_f:.2f}"
        trajectories[key] = {
            "rho_real": rho_f,
            "contraction_q": q,
            "sigma_inf_sq": sigma_inf_sq,
            "variance_by_gen": var_iter,
            "gen0_var": float(var_iter[0]),
            "gen5_var": float(var_iter[min(5, n_generations)]),
            "gen10_var": float(var_iter[n_generations]),
            "gen50_var": float(var_gen50),
            "gap_at_gen10": float(abs(var_iter[n_generations] - sigma_inf_sq)),
            "gap_at_gen50": float(abs(var_gen50 - sigma_inf_sq)),
            "closed_form_max_err": float(np.max(np.abs(var_iter - var_closed))),
            "fixed_point_residual": float(fixed_point_residual),
        }

    return {
        "sigma0_sq": float(sigma0_sq),
        "gamma_dec": float(gamma_dec),
        "n_eff": None if n_eff is None else float(n_eff),
        "alpha": alpha,
        "n_generations": int(n_generations),
        "trajectories": trajectories,
    }


# ---------------------------------------------------------------------------
# E09-07: 4-Modality Loss Weighting, 5-Stage Curriculum & Text-Replay Knee
# ---------------------------------------------------------------------------


def omni_modality_balanced_loss(
    token_losses: dict[str, np.ndarray],
    priority_weights: dict[str, float] | None = None,
    gamma: float = 0.5,
) -> dict:
    """Compute 4-modality gradient-balanced cross-entropy loss with active-modality guard.

    Implements Ch 9 Eq. (9-8):
        L_omni = sum_{m in M_act} (omega_m / (Z_omni * N_m^gamma)) * sum_{t in I_m} l_t
        Z_omni = sum_{m in M_act} omega_m * N_m^(1 - gamma)
        M_act  = {m : N_m > 0}

    Epistemic badge: [Exact Algorithm].
    """
    if not (0.0 <= float(gamma) <= 1.0):
        raise ValueError("gamma must lie in [0, 1].")

    active_mods: list[str] = []
    counts: dict[str, int] = {}
    mean_losses: dict[str, float] = {}
    unnorm_shares: dict[str, float] = {}

    for mod, losses in token_losses.items():
        arr = np.asarray(losses, dtype=np.float64).ravel()  # (N_m,)
        n_m = int(arr.size)
        counts[mod] = n_m
        # Exclude empty modalities before raising N_m to (-gamma) to avoid 0^(-gamma) singularity.
        if n_m == 0:
            mean_losses[mod] = 0.0
            unnorm_shares[mod] = 0.0
            continue
        omega_m = 1.0 if priority_weights is None else float(priority_weights.get(mod, 1.0))
        if omega_m < 0.0:
            raise ValueError(f"Priority weight for {mod} must be non-negative.")
        active_mods.append(mod)
        mean_losses[mod] = float(np.mean(arr))
        # Modality m's effective gradient quota scales as omega_m * N_m^(1 - gamma).
        unnorm_shares[mod] = omega_m * (float(n_m) ** (1.0 - float(gamma)))

    z_omni = float(sum(unnorm_shares[m] for m in active_mods))
    if z_omni <= 0.0:
        raise ValueError("At least one active modality must have positive priority weight.")

    grad_shares: dict[str, float] = {}
    total_loss = 0.0
    for mod in token_losses:
        share = unnorm_shares[mod] / z_omni if mod in active_mods else 0.0
        grad_shares[mod] = share
        total_loss += share * mean_losses[mod]

    return {
        "gamma": float(gamma),
        "active_modalities": active_mods,
        "token_counts": counts,
        "z_omni": z_omni,
        "mean_losses": mean_losses,
        "grad_shares": grad_shares,
        "total_loss": float(total_loss),
    }


def text_replay_pareto_and_bound(
    replay_ratios: Sequence[float] | np.ndarray = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0),
    n_steps: int = 1000,
    text_base_acc: float = 0.78,
    text_floor_acc: float = 0.30,
    audio_ceiling_acc: float = 0.86,
    gamma_forget: float = 0.0024,
    gamma_restore: float = 0.0060,
    gamma_audio: float = 0.0048,
    kappa_rep: float = 4.0,
    mu_iso: float = 0.0,
    g_interf_sq: float = 0.64,
    beta_anchor: float = 0.10,
    kl_anchor_nats: float = 0.05,
) -> dict:
    """Verify text-replay Voice-Tax Pareto knee (shared fig55(b) ODE) & Eq. (9-10) bound.

    Implements Ch 9 Eq. (9-10) analytical forgetting upper bound:
        Delta L_txt <= ((1 - rho_txt) / (rho_txt * kappa_rep + mu_iso)) * g_bar^2
                       + beta_anchor * D_KL(pi_theta || pi_0)
    alongside the exact linear-relaxation replay ODE shared with Ch 9 `fig55(b)` / `E10-02`.

    Epistemic badge: [Exact Algorithm] (closed-form ODE & algebraic bound) on
    [Mechanistic Toy] continual-pretraining forgetting parameters.
    """
    rhos = np.asarray(replay_ratios, dtype=np.float64)  # (R,)
    if np.any((rhos < 0.0) | (rhos > 1.0)):
        raise ValueError("replay_ratios must lie in [0, 1].")

    # Shared fig55(b) / E10-02 exact closed-form relaxation ODE guarantees 100% consistency.
    r_min = float(text_floor_acc) / float(text_base_acc)
    lam_f = float(gamma_forget) * (1.0 - rhos)  # (R,)
    lam_r = float(gamma_restore) * rhos  # (R,)
    lam_tot = lam_f + lam_r  # (R,)

    r_eq = np.where(lam_tot > 0.0, (lam_r + lam_f * r_min) / np.maximum(lam_tot, 1e-30), 1.0)  # (R,)
    r_txt = r_eq + (1.0 - r_eq) * np.exp(-lam_tot * float(n_steps))  # (R,)
    text_acc = float(text_base_acc) * r_txt  # (R,)

    audio_acc = float(audio_ceiling_acc) * (1.0 - np.exp(-float(gamma_audio) * (1.0 - rhos) * float(n_steps)))  # (R,)
    voice_tax_drop = float(text_base_acc) - text_acc  # (R,)

    denom_h = text_acc + audio_acc  # (R,)
    joint_harmonic = np.where(denom_h > 0.0, 2.0 * text_acc * audio_acc / np.maximum(denom_h, 1e-30), 0.0)  # (R,)

    # Fine 101-point sweep matches fig55(b) and E10-02 exact knee (rho* = 0.55, H* = 70.86%).
    fine_rhos = np.linspace(0.0, 1.0, 101)  # (101,)
    lf_f = float(gamma_forget) * (1.0 - fine_rhos)  # (101,)
    lr_f = float(gamma_restore) * fine_rhos  # (101,)
    lt_f = lf_f + lr_f  # (101,)
    req_f = np.where(lt_f > 0.0, (lr_f + lf_f * r_min) / np.maximum(lt_f, 1e-30), 1.0)
    t_acc_f = float(text_base_acc) * (req_f + (1.0 - req_f) * np.exp(-lt_f * float(n_steps)))
    a_acc_f = float(audio_ceiling_acc) * (1.0 - np.exp(-float(gamma_audio) * (1.0 - fine_rhos) * float(n_steps)))
    harm_f = np.where((t_acc_f + a_acc_f) > 0.0, 2.0 * t_acc_f * a_acc_f / np.maximum(t_acc_f + a_acc_f, 1e-30), 0.0)
    opt_idx = int(np.argmax(harm_f))

    # Eq. (9-10) analytical forgetting upper bound; infinity when rho=0 and mu_iso=0 (unbounded drift).
    def bound_at(ratios: np.ndarray) -> np.ndarray:
        if math.isinf(float(mu_iso)):
            return np.zeros_like(ratios)
        denom = ratios * float(kappa_rep) + float(mu_iso)
        numerator = (1.0 - ratios) * float(g_interf_sq)
        term = np.divide(numerator, denom, out=np.full_like(ratios, np.inf), where=denom > 0)
        return term + float(beta_anchor) * float(kl_anchor_nats) * (1.0 - ratios)

    drift_bound = bound_at(rhos)
    stage2_opt_rho = float(fine_rhos[opt_idx])
    stage2_bound = float(bound_at(fine_rhos[opt_idx:opt_idx + 1])[0])
    stages_1_to_3 = [
        {
            "stage": "Stage 1: Encoder-Projector Alignment",
            "llm_trainable": False,
            "mu_iso": "inf (frozen LLM)",
            "recommended_rho_txt": 0.0,
            "text_drift_bound": 0.0,
        },
        {
            "stage": "Stage 2: 4-Modality Continual Pretraining",
            "llm_trainable": True,
            "mu_iso": float(mu_iso),
            "recommended_rho_txt": stage2_opt_rho,
            "text_drift_bound": stage2_bound,
        },
        {
            "stage": "Stage 3: Talker Codec LM Pretraining",
            "llm_trainable": False,
            "mu_iso": "inf (frozen Thinker)",
            "recommended_rho_txt": 0.0,
            "text_drift_bound": 0.0,
        },
    ]

    return {
        "replay_ratios": rhos,
        "text_acc": text_acc,
        "audio_acc": audio_acc,
        "voice_tax_drop": voice_tax_drop,
        "joint_harmonic": joint_harmonic,
        "drift_bound_eq09_10": drift_bound,
        "optimal_replay_ratio": float(fine_rhos[opt_idx]),
        "optimal_joint_harmonic": float(harm_f[opt_idx]),
        "stages_1_to_3": stages_1_to_3,
    }


def five_domain_temperature_mix(
    domain_shares: Sequence[float] = (50.0, 25.0, 15.0, 8.0, 2.0),
    t_mix: float = 2.0,
) -> dict:
    """Compute temperature-scaled 5-domain corpus mix matching Ch 9 fig55(a).

    Epistemic badge: [Exact Algorithm].
    """
    sizes = np.asarray(domain_shares, dtype=np.float64)  # (D,)
    if sizes.ndim != 1 or sizes.size == 0 or np.any(sizes <= 0.0) or t_mix <= 0.0:
        raise ValueError("domain_shares must be positive 1D values and t_mix > 0.")

    natural = sizes / np.sum(sizes)  # (D,)
    log_w = np.log(sizes) / float(t_mix)  # (D,)
    # Shift log-weights by max before exponentiating to avoid numerical underflow at small T_mix.
    weights = np.exp(log_w - np.max(log_w))  # (D,)
    probs = weights / np.sum(weights)  # (D,)
    boost = probs / natural  # (D,)
    min_idx = int(np.argmin(sizes))
    return {
        "t_mix": float(t_mix),
        "natural_probs": natural,
        "probs": probs,
        "low_resource_share": float(probs[min_idx]),
        "low_resource_boost": float(boost[min_idx]),
    }


# ---------------------------------------------------------------------------
# E09-08: ARIA Rate Interleaving, WebDataset Shards & varlen Packing
# ---------------------------------------------------------------------------


def aria_interleave_schedule(
    text_chunk_lens: Sequence[int] = (4, 4, 4, 4),
    speaking_rates_tps: Sequence[float] = (5.0, 3.5, 1.5, 8.0),
    frame_rate_hz: float = 12.5,
    rho_min: float = 2.0,
    rho_max: float = 6.0,
) -> dict:
    """Compute ARIA adaptive-rate text/audio interleaving chunk lengths.

    Implements Ch 9 Eq. (9-9):
        rho_interleave(k) = clip(f_r / r_spk(k), rho_min, rho_max)
        n_aud(k)          = ceil(rho_interleave(k) * n_txt(k))

    Epistemic badge: [Exact Algorithm].
    """
    n_txt = np.asarray(text_chunk_lens, dtype=np.int64)  # (K,)
    r_spk = np.asarray(speaking_rates_tps, dtype=np.float64)  # (K,)
    if n_txt.ndim != 1 or n_txt.shape != r_spk.shape or n_txt.size == 0:
        raise ValueError("text_chunk_lens and speaking_rates_tps must be non-empty 1D arrays of equal length.")
    if np.any(n_txt < 1) or np.any(r_spk <= 0.0) or frame_rate_hz <= 0.0 or rho_min > rho_max:
        raise ValueError("Invalid ARIA chunk lengths, speaking rates, frame rate, or clip bounds.")

    raw_ratios = float(frame_rate_hz) / r_spk  # (K,)
    # Clamping prevents fast speech from swallowing text tokens (rho_min) and pauses from stalling (rho_max).
    clipped_ratios = np.clip(raw_ratios, float(rho_min), float(rho_max))  # (K,)
    n_aud_aria = np.ceil(clipped_ratios * n_txt).astype(np.int64)  # (K,)
    n_aud_unclamped = np.ceil(raw_ratios * n_txt).astype(np.int64)  # (K,)

    chunks = []
    for k in range(n_txt.size):
        chunks.append(
            {
                "chunk_idx": k,
                "n_txt": int(n_txt[k]),
                "r_spk_tps": float(r_spk[k]),
                "raw_ratio": float(raw_ratios[k]),
                "clipped_ratio": float(clipped_ratios[k]),
                "was_clamped": bool(raw_ratios[k] < rho_min or raw_ratios[k] > rho_max),
                "n_aud_aria": int(n_aud_aria[k]),
                "n_aud_unclamped": int(n_aud_unclamped[k]),
                "interleaved_block_tokens": int(n_txt[k] + n_aud_aria[k]),
                "chunk_audio_ms": float(1000.0 * n_aud_aria[k] / float(frame_rate_hz)),
            }
        )

    return {
        "frame_rate_hz": float(frame_rate_hz),
        "rho_min": float(rho_min),
        "rho_max": float(rho_max),
        "total_text_tokens": int(np.sum(n_txt)),
        "total_audio_tokens_aria": int(np.sum(n_aud_aria)),
        "total_audio_tokens_unclamped": int(np.sum(n_aud_unclamped)),
        "total_interleaved_tokens": int(np.sum(n_txt + n_aud_aria)),
        "max_chunk_wait_ms_aria": float(1000.0 * np.max(n_aud_aria) / float(frame_rate_hz)),
        "max_chunk_wait_ms_unclamped": float(1000.0 * np.max(n_aud_unclamped) / float(frame_rate_hz)),
        "chunks": chunks,
    }


def webdataset_shard_throughput(
    n_clips: int = 100_000,
    avg_clip_kb: float = 256.0,
    clips_per_shard: int = 1_000,
    posix_iops_per_file: float = 3.0,
    random_iops_cap: float = 3_000.0,
    seq_bandwidth_mb_s: float = 1_200.0,
    shard_open_ms: float = 0.5,
) -> dict:
    """Compare scattered POSIX file I/O against WebDataset/Lhotse sequential .tar shards.

    Implements Ch 9 §9.3.3 storage bottleneck analysis.
    Epistemic badge: [Exact Algorithm] analytical IOPS/bandwidth roofline model.
    """
    if n_clips < 1 or avg_clip_kb <= 0.0 or clips_per_shard < 1:
        raise ValueError("n_clips, avg_clip_kb, and clips_per_shard must be strictly positive.")
    if random_iops_cap <= 0.0 or seq_bandwidth_mb_s <= 0.0:
        raise ValueError("IOPS cap and sequential bandwidth must be strictly positive.")

    total_mb = float(n_clips) * float(avg_clip_kb) / 1024.0
    n_shards = int(math.ceil(float(n_clips) / float(clips_per_shard)))

    # Each scattered POSIX file triggers metadata open + stat + random payload read.
    posix_total_iops = float(n_clips) * float(posix_iops_per_file)
    posix_iops_time_s = posix_total_iops / float(random_iops_cap)
    seq_transfer_time_s = total_mb / float(seq_bandwidth_mb_s)
    posix_wall_time_s = max(posix_iops_time_s, seq_transfer_time_s)
    posix_eff_mb_s = total_mb / posix_wall_time_s

    # Sequential .tar shards amortize open() over clips_per_shard and saturate linear NVMe bandwidth.
    wds_metadata_ops = float(n_shards)
    wds_open_overhead_s = wds_metadata_ops * (float(shard_open_ms) / 1000.0)
    wds_wall_time_s = seq_transfer_time_s + wds_open_overhead_s
    wds_eff_mb_s = total_mb / wds_wall_time_s

    return {
        "n_clips": int(n_clips),
        "n_shards": n_shards,
        "total_dataset_mb": total_mb,
        "posix_total_iops": posix_total_iops,
        "wds_metadata_ops": wds_metadata_ops,
        "metadata_iops_reduction": posix_total_iops / wds_metadata_ops,
        "posix_wall_time_s": posix_wall_time_s,
        "wds_wall_time_s": wds_wall_time_s,
        "posix_eff_mb_s": posix_eff_mb_s,
        "wds_eff_mb_s": wds_eff_mb_s,
        "io_throughput_speedup": wds_eff_mb_s / posix_eff_mb_s,
    }


def _packed_attention_leakage(block_mask: np.ndarray, doc_ids: np.ndarray) -> float:
    """Cross-document softmax mass for the toy's two logits, 1 and -1e9."""
    # Subtracting the row maximum (1) gives weights 1 and exp(-1e9-1).
    # The latter underflows to zero in float64. Count allowed keys per row
    # instead of allocating three extra S-by-S floating point matrices.
    allowed = np.count_nonzero(block_mask, axis=1)
    if np.any(allowed == 0):
        raise ValueError("Each packed query needs at least one visible key")
    cross = doc_ids[:, None] != doc_ids[None, :]
    leaked = np.count_nonzero(block_mask & cross, axis=1)
    return float(np.sum(leaked / allowed))


def sequence_packing_and_varlen_calculator(
    durations_s: Sequence[float] | np.ndarray,
    token_rate_hz: float = 12.5,
    fixed_batch_size: int = 16,
    max_duration_s: float = 120.0,
    pack_context_tokens: int = 2048,
    n_buckets: int = 8,
) -> dict:
    """Compare fixed-batch padding, dynamic duration bucketing & varlen cu_seqlens packing.

    Implements Ch 9 §9.3.3 padding-waste & quadratic attention FLOP calculator,
    using identical physics to Ch 10 `lhotse_dynamic_bucket_and_varlen`.

    Epistemic badge: [Exact Algorithm].
    """
    durs = np.asarray(durations_s, dtype=np.float64)  # (N_clips,)
    if durs.ndim != 1 or durs.size == 0 or np.any(durs <= 0.0):
        raise ValueError("durations_s must be a non-empty 1D array of positive durations.")

    seq_lens = np.maximum(1, np.ceil(durs * float(token_rate_hz)).astype(np.int64))  # (N_clips,)
    total_real_tokens = int(np.sum(seq_lens))

    # 1. Naive fixed-batch padding: one long outlier forces every clip in the batch to pad to max_L.
    naive_padded = 0
    naive_attn_ops = 0
    for start in range(0, seq_lens.size, int(fixed_batch_size)):
        batch = seq_lens[start : start + int(fixed_batch_size)]  # (B,)
        max_l = int(np.max(batch))
        naive_padded += int(batch.size) * max_l
        naive_attn_ops += int(batch.size) * (max_l * max_l)
    naive_pad_waste = 1.0 - float(total_real_tokens) / float(naive_padded)

    # 2. Duration-aware quantile bucketing (Lhotse DynamicCutSampler style).
    eff_buckets = max(1, min(int(n_buckets), int(durs.size)))
    edges = np.quantile(durs, np.linspace(0.0, 1.0, eff_buckets + 1))  # (B_edges,)
    edges[-1] += 1e-9
    bucket_ids = np.clip(np.searchsorted(edges, durs, side="right") - 1, 0, eff_buckets - 1)  # (N_clips,)

    bucket_padded = 0
    bucket_attn_ops = 0
    for b in range(eff_buckets):
        idx = np.where(bucket_ids == b)[0]
        if idx.size == 0:
            continue
        cur_lens: list[int] = []
        cur_dur = 0.0
        for i in idx:
            di = float(durs[i])
            li = int(seq_lens[i])
            if cur_lens and (cur_dur + di > float(max_duration_s)):
                ml = max(cur_lens)
                bucket_padded += len(cur_lens) * ml
                bucket_attn_ops += len(cur_lens) * (ml * ml)
                cur_lens = []
                cur_dur = 0.0
            cur_lens.append(li)
            cur_dur += di
        if cur_lens:
            ml = max(cur_lens)
            bucket_padded += len(cur_lens) * ml
            bucket_attn_ops += len(cur_lens) * (ml * ml)
    bucket_pad_waste = 1.0 - float(total_real_tokens) / float(bucket_padded)

    # 3. First-Fit-Decreasing varlen sequence packing into fixed pack_context_tokens containers.
    sorted_lens = np.sort(seq_lens)[::-1]  # (N_clips,)
    bins_rem: list[int] = []
    bins_seqs: list[list[int]] = []
    for li in sorted_lens:
        length = int(min(int(li), int(pack_context_tokens)))
        placed = False
        for b_idx, rem in enumerate(bins_rem):
            if rem >= length:
                bins_rem[b_idx] -= length
                bins_seqs[b_idx].append(length)
                placed = True
                break
        if not placed:
            bins_rem.append(int(pack_context_tokens) - length)
            bins_seqs.append([length])

    varlen_capacity = len(bins_seqs) * int(pack_context_tokens)
    varlen_real = sum(sum(b_seq) for b_seq in bins_seqs)
    varlen_pad_waste = 1.0 - float(varlen_real) / float(varlen_capacity)
    # Block-diagonal varlen attention costs sum(L_i^2) with zero cross-document work.
    varlen_attn_ops = sum(sum(l_i * l_i for l_i in b_seq) for b_seq in bins_seqs)

    # Construct explicit cu_seqlens & verify exact zero cross-example softmax leakage on container 0.
    sample_lens = bins_seqs[0][: min(4, len(bins_seqs[0]))]
    cu_seqlens = np.concatenate(([0], np.cumsum(sample_lens))).astype(np.int64)  # (M + 1,)
    total_s = int(cu_seqlens[-1])
    doc_ids = np.zeros(total_s, dtype=np.int64)  # (S,)
    for d_idx in range(len(sample_lens)):
        doc_ids[cu_seqlens[d_idx] : cu_seqlens[d_idx + 1]] = d_idx
    # Causal + same-document block-diagonal mask isolates packed utterances mathematically.
    pos = np.arange(total_s)  # (S,)
    block_mask = (doc_ids[:, None] == doc_ids[None, :]) & (pos[:, None] >= pos[None, :])  # (S, S)
    cross_example_leakage = _packed_attention_leakage(block_mask, doc_ids)

    return {
        "n_clips": int(durs.size),
        "total_real_tokens": total_real_tokens,
        "naive_padded_tokens": int(naive_padded),
        "naive_pad_waste": float(naive_pad_waste),
        "bucket_pad_waste": float(bucket_pad_waste),
        "varlen_containers": len(bins_seqs),
        "varlen_pad_waste": float(varlen_pad_waste),
        "varlen_utilization": float(1.0 - varlen_pad_waste),
        "padding_waste_reduction_pp": float((naive_pad_waste - varlen_pad_waste) * 100.0),
        "attn_flop_speedup_bucket": float(naive_attn_ops / max(bucket_attn_ops, 1)),
        "attn_flop_speedup_varlen": float(naive_attn_ops / max(varlen_attn_ops, 1)),
        "cross_example_leakage": cross_example_leakage,
        "sample_cu_seqlens": cu_seqlens.tolist(),
    }
