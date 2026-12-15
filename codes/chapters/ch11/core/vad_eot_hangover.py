"""Pure-NumPy zero-GPU core for acoustic VAD hysteresis & hangover, semantic/prosodic
EOT endpointing, eager speculative EOT, backchannel vs barge-in classification,
NLMS acoustic echo cancellation rescue, and heard-prefix barge-in rollback.

Every public kernel maps directly to numbered equations and sections in Chapter 11
(``chapters/11_full-duplex-dialogue.md`` §11.1–§11.2):
  1. §11.2.1 Eq. (11-6): Frame acoustic VAD feature extraction & Schmitt-trigger hysteresis
     with hangover latency tax [Exact Algorithm].
  2. §11.2.2 Eq. (11-7): Semantic/prosodic adaptive EOT timeout, tie-safe ROC AUC benchmark
     [Exact Algorithm / Mechanistic Toy], and Deepgram Flux eager speculative EOT expected
     latency/compute tradeoff [Exact Algorithm].
  3. §11.1.3 Eq. (11-5): 4-class overlap acoustic-semantic discriminator (backchannel vs.
     barge-in vs. side-talk vs. ambient noise) [Exact Algorithm].
  4. §11.2.3: Normalized LMS (NLMS) Acoustic Echo Canceller with Geigel + energy double-talk
     detector (DTD) weight-freeze [Exact Algorithm], echo self-interruption simulation
     [Mechanistic Toy], and heard-prefix ``audio_end_ms`` barge-in rollback [Exact Algorithm].
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def compute_frame_vad_features(
    signal: np.ndarray,
    sample_rate: int = 16000,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> dict[str, np.ndarray]:
    """Extract deterministic acoustic VAD features (dBFS energy, ZCR, speech-band ratio).

    Implements Ch 11 §11.2.1 acoustic front-end features.
    Epistemic badge: [Exact Algorithm] (physical DSP features; logistic speech-probability
    proxy is a calibrated [Mechanistic Toy]).
    """
    x = np.asarray(signal, dtype=np.float64)  # (N_samples,)
    n_frame = int(round(sample_rate * frame_ms / 1000.0))
    n_hop = int(round(sample_rate * hop_ms / 1000.0))
    if len(x) < n_frame:
        x = np.pad(x, (0, n_frame - len(x)))
    n_frames = 1 + (len(x) - n_frame) // n_hop

    energy_db = np.empty(n_frames, dtype=np.float64)  # (T,)
    zcr = np.empty(n_frames, dtype=np.float64)  # (T,)
    speech_ratio = np.empty(n_frames, dtype=np.float64)  # (T,)
    win = np.hanning(n_frame)  # (n_frame,)
    freqs = np.fft.rfftfreq(n_frame, d=1.0 / sample_rate)  # (n_frame//2 + 1,)
    # Vocal formants concentrate in 250-3400 Hz; clicks/hiss leak outside this band.
    speech_band = (freqs >= 250.0) & (freqs <= 3400.0)

    for i in range(n_frames):
        seg = x[i * n_hop : i * n_hop + n_frame]
        rms = math.sqrt(float(np.mean(seg ** 2)) + 1e-18)
        energy_db[i] = 20.0 * math.log10(rms)
        signs = np.signbit(seg)
        zcr[i] = float(np.mean(signs[1:] != signs[:-1]))
        spec = np.abs(np.fft.rfft(seg * win)) ** 2 + 1e-18
        speech_ratio[i] = float(np.sum(spec[speech_band]) / np.sum(spec))

    # Calibrated acoustic speech probability proxy combining energy & speech-band concentration
    logit = 0.22 * (energy_db - (-32.0)) + 2.5 * (speech_ratio - 0.55) - 3.0 * np.maximum(zcr - 0.35, 0.0)
    p_speech = 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))
    return {
        "energy_db": energy_db,
        "zcr": zcr,
        "speech_band_ratio": speech_ratio,
        "p_speech": p_speech,
    }


def vad_hysteresis_hangover(
    p_speech: Sequence[float],
    *,
    thresh_high: float = 0.65,
    thresh_low: float = 0.35,
    onset_frames: int = 2,
    hangover_frames: int = 10,
    hop_ms: float = 20.0,
) -> dict[str, object]:
    """Dual-threshold Schmitt trigger VAD with onset debounce and hangover countdown.

    Implements Ch 11 §11.2.1 Eq. (11-6): Delta_hang = N_hang * H_ms.
    Epistemic badge: [Exact Algorithm].

    Prevents stop-consonant micro-pauses from fragmenting utterances, at the direct
    cost of an endpointing hangover latency tax of hangover_frames * hop_ms.
    """
    probs = np.asarray(p_speech, dtype=np.float64)
    active = np.zeros(len(probs), dtype=int)
    in_speech = False
    on_streak = 0
    hang_left = 0
    endpoint_indices: list[int] = []

    for i, p in enumerate(probs):
        if not in_speech:
            if p >= thresh_high:
                on_streak += 1
                if on_streak >= onset_frames:
                    in_speech = True
                    hang_left = hangover_frames
                    on_streak = 0
            else:
                on_streak = 0
        else:
            if p >= thresh_low:
                hang_left = hangover_frames
            else:
                if hang_left > 0:
                    hang_left -= 1
                if hang_left == 0:
                    in_speech = False
                    endpoint_indices.append(i)
        active[i] = 1 if in_speech else 0

    return {
        "active": active.tolist(),
        "endpoint_indices": endpoint_indices,
        "n_endpoints": len(endpoint_indices),
        "hangover_tax_ms": round(hangover_frames * hop_ms, 2),
        "active_fraction": round(float(np.mean(active)) if len(active) else 0.0, 4),
    }


def adaptive_eot_timeout_ms(
    p_eot: float,
    *,
    tau_min_ms: float = 180.0,
    tau_max_ms: float = 1200.0,
    gamma: float = 1.5,
) -> float:
    """Adaptive endpointing silence duration driven by semantic/prosodic EOT confidence.

    Implements Ch 11 §11.2.2 Eq. (11-7):
        tau_end(p_eot) = tau_min + (tau_max - tau_min) * (1 - p_eot)^gamma
    Epistemic badge: [Exact Algorithm].

    Degenerate limits:
      - p_eot = 1.0 (syntactically & prosodically complete) -> tau_min (~180 ms)
      - p_eot = 0.0 (mid-clause hesitation "...um...")      -> tau_max (~1200 ms)
    """
    p = min(max(float(p_eot), 0.0), 1.0)
    return float(tau_min_ms + (tau_max_ms - tau_min_ms) * ((1.0 - p) ** gamma))


def semantic_eot_decision(
    silence_ms: float,
    p_sem: float,
    p_pros: float,
    *,
    w_sem: float = 0.65,
    w_pros: float = 0.35,
    tau_min_ms: float = 180.0,
    tau_max_ms: float = 1200.0,
    gamma: float = 1.5,
) -> dict[str, float | bool]:
    """Fuse semantic completeness and prosodic finality into an EOT endpoint decision.

    Implements Ch 11 §11.2.2 Eq. (11-7) decision gate.
    Epistemic badge: [Exact Algorithm].
    """
    p_eot = min(max(w_sem * p_sem + w_pros * p_pros, 0.0), 1.0)
    tau = adaptive_eot_timeout_ms(p_eot, tau_min_ms=tau_min_ms, tau_max_ms=tau_max_ms, gamma=gamma)
    return {
        "p_eot": round(p_eot, 6),
        "adaptive_timeout_ms": round(tau, 2),
        "trigger_eot": bool(silence_ms >= tau),
        "margin_ms": round(silence_ms - tau, 2),
    }


def _compute_roc_auc(labels: np.ndarray, scores: np.ndarray) -> tuple[list[float], list[float], float]:
    """Exact tie-safe trapezoidal ROC curve and AUC in pure NumPy.

    Evaluates (FPR, TPR) only at distinct score thresholds so tied scores trace
    the exact diagonal segment (equivalent to the Mann-Whitney mid-rank U
    statistic) and are strictly invariant to input permutation.
    """
    y_arr = np.asarray(labels, dtype=int)
    s_arr = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5

    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    s_sorted = s_arr[order]

    # Retain only the last index of each tied-score block
    distinct_mask = np.concatenate([s_sorted[:-1] != s_sorted[1:], [True]])
    tps = np.cumsum(y_sorted == 1)[distinct_mask]
    fps = np.cumsum(y_sorted == 0)[distinct_mask]
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr.tolist(), tpr.tolist(), auc


def eot_timeout_summary(labels, triggered, thresholds_ms) -> dict[str, int | float | None]:
    """Configured timeouts for all completions and for triggered completions only.

    Older releases named the positive-class mean eot_mean_tp_timeout_ms.
    That quantity now lives in eot_mean_positive_timeout_ms.
    """
    positive = np.asarray(labels) == 1
    triggered = np.asarray(triggered, dtype=bool)
    timeouts = np.asarray(thresholds_ms, dtype=float)
    if positive.ndim != 1 or positive.shape != triggered.shape or positive.shape != timeouts.shape:
        raise ValueError("labels, triggered and thresholds_ms must be matching vectors")
    tp = positive & triggered

    def mean(mask):
        return round(float(timeouts[mask].mean()), 2) if mask.any() else None

    return {
        "eot_positive_count": int(positive.sum()),
        "eot_tp_count": int(tp.sum()),
        "eot_mean_positive_timeout_ms": mean(positive),
        "eot_mean_tp_timeout_ms": mean(tp),
    }


def evaluate_vad_vs_eot_roc(n_samples: int = 400, seed: int = 903) -> dict[str, object]:
    """Benchmark acoustic-only silence timer vs semantic+prosodic EOT on complete turns
    (y=1) vs mid-turn hesitations (y=0) whose pause durations heavily overlap.

    Implements Ch 11 §11.2.2 Fig. 47 ROC separation benchmark.
    Epistemic badge: [Mechanistic Toy] (synthetic overlapping pause distributions + exact ROC AUC).
    """
    rng = np.random.default_rng(seed)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])

    # Silence durations overlap strongly around 300-650 ms (making acoustic-only brittle!)
    sil_pos = np.clip(rng.normal(460.0, 140.0, size=n_pos), 120.0, 1100.0)
    sil_neg = np.clip(rng.normal(410.0, 140.0, size=n_neg), 120.0, 1100.0)
    sil_all = np.concatenate([sil_pos, sil_neg])

    # Semantic + prosodic EOT cleanly separates syntactic/pitch finality from hesitations
    p_sem_pos = np.clip(rng.normal(0.84, 0.12, size=n_pos), 0.05, 0.99)
    p_sem_neg = np.clip(rng.normal(0.22, 0.14, size=n_neg), 0.01, 0.95)
    p_pros_pos = np.clip(rng.normal(0.78, 0.15, size=n_pos), 0.05, 0.99)
    p_pros_neg = np.clip(rng.normal(0.28, 0.16, size=n_neg), 0.01, 0.95)

    p_eot_all = 0.65 * np.concatenate([p_sem_pos, p_sem_neg]) + 0.35 * np.concatenate([p_pros_pos, p_pros_neg])
    # Effective EOT decision score: silence minus adaptive threshold (higher => trigger)
    timeouts = np.array([adaptive_eot_timeout_ms(p) for p in p_eot_all])
    eot_scores = sil_all - timeouts

    _, _, auc_vad = _compute_roc_auc(labels, sil_all)
    _, _, auc_eot = _compute_roc_auc(labels, eot_scores)

    # Fixed acoustic threshold operating point at 400 ms vs adaptive EOT at score >= 0
    vad_400_pred = sil_all >= 400.0
    eot_pred = eot_scores >= 0.0
    vad_fpr_400 = float(np.mean(vad_400_pred[labels == 0]))
    vad_tpr_400 = float(np.mean(vad_400_pred[labels == 1]))
    eot_fpr = float(np.mean(eot_pred[labels == 0]))
    eot_tpr = float(np.mean(eot_pred[labels == 1]))

    # Configured thresholds, not end-to-end latency
    vad_mean_delay_ms = 400.0

    return {
        "n_samples": int(n_samples),
        "auc_acoustic_vad": round(auc_vad, 4),
        "auc_semantic_eot": round(auc_eot, 4),
        "auc_gain": round(auc_eot - auc_vad, 4),
        "vad_400ms_false_cutoff_rate": round(vad_fpr_400, 4),
        "vad_400ms_recall": round(vad_tpr_400, 4),
        "eot_false_cutoff_rate": round(eot_fpr, 4),
        "eot_recall": round(eot_tpr, 4),
        "vad_400ms_delay_ms": round(vad_mean_delay_ms, 2),
        **eot_timeout_summary(labels, eot_pred, timeouts),
    }


def speculative_eot_expected_cost(
    *,
    p_hit: float = 0.78,
    eot_confirm_extra_ms: float = 180.0,
    llm_ttft_ms: float = 200.0,
    speculative_tokens_before_cancel: int = 12,
    normal_turn_tokens: int = 60,
) -> dict[str, float]:
    """Model Deepgram Flux EagerEndOfTurn speculative LLM launch vs TurnResumed rollback.

    Implements Ch 11 §11.2.2 speculative endpointing expected-latency vs. cancel-compute ledger.
    Epistemic badge: [Exact Algorithm].

    When EagerEndOfTurn fires eot_confirm_extra_ms before final EndOfTurn:
      - With probability p_hit, user stops speaking -> perceived latency drops by
        min(eot_confirm_extra_ms, llm_ttft_ms) with zero wasted compute.
      - With probability (1 - p_hit), user resumes (TurnResumed) -> speculative
        prefill + decoding tokens are discarded, adding relative compute overhead
        (1 - p_hit) * speculative_tokens / normal_turn_tokens.
    """
    saved_on_hit_ms = min(eot_confirm_extra_ms, llm_ttft_ms)
    expected_latency_saved_ms = p_hit * saved_on_hit_ms
    wasted_compute_ratio = (1.0 - p_hit) * (speculative_tokens_before_cancel / max(normal_turn_tokens, 1))
    return {
        "p_hit": round(float(p_hit), 4),
        "saved_on_hit_ms": round(saved_on_hit_ms, 2),
        "expected_latency_saved_ms": round(expected_latency_saved_ms, 2),
        "wasted_compute_pct": round(100.0 * wasted_compute_ratio, 2),
        "net_ms_saved_per_1pct_compute": round(
            expected_latency_saved_ms / max(100.0 * wasted_compute_ratio, 1e-9), 2
        ),
    }


def classify_overlap_event(
    *,
    duration_ms: float,
    onset_slope_db_per_100ms: float,
    p_lexical_backchannel: float,
    snr_db: float,
    harmonicity: float,
) -> dict[str, object]:
    """Classify an overlapping acoustic event during system speech into 4 production classes.

    Implements Ch 11 §11.1.3 Eq. (11-5) 4-class overlap discrimination rule.
    Epistemic badge: [Exact Algorithm] (deterministic rule engine with calibrated weights):
      - ambient_noise (cough/clatter: low harmonicity) -> IGNORE
      - side_talk     (bystander speech: low near-field SNR) -> IGNORE
      - backchannel   (short, gentle onset, high backchannel lexical prior) -> CONTINUE_DUAL
      - barge_in      (sustained or sharp floor-seizing onset) -> YIELD_AND_ROLLBACK
    """
    if harmonicity < 0.35:
        return {"label": "ambient_noise", "decision": "IGNORE", "bargein_score": 0.05}
    if snr_db < 3.0:
        return {"label": "side_talk", "decision": "IGNORE", "bargein_score": 0.15}

    # Combine duration, onset sharpness, and inverse backchannel lexical probability
    dur_term = min(max((duration_ms - 250.0) / 350.0, 0.0), 1.0)
    slope_term = min(max((onset_slope_db_per_100ms - 6.0) / 14.0, 0.0), 1.0)
    lex_term = 1.0 - min(max(p_lexical_backchannel, 0.0), 1.0)
    score = 0.40 * dur_term + 0.25 * slope_term + 0.35 * lex_term

    if score >= 0.55:
        return {"label": "barge_in", "decision": "YIELD_AND_ROLLBACK", "bargein_score": round(score, 4)}
    return {"label": "backchannel", "decision": "CONTINUE_DUAL", "bargein_score": round(score, 4)}


def nlms_aec_cancel(
    mic_signal: np.ndarray,
    far_end_ref: np.ndarray,
    *,
    filter_len: int = 64,
    mu: float = 0.55,
    eps: float = 1e-4,
    dtd_enable: bool = True,
    dtd_geigel_thresh: float = 0.65,
    dtd_energy_ratio: float = 0.50,
    dtd_hangover_samples: int = 480,
) -> dict[str, object]:
    """Pure-NumPy Normalized Least Mean Squares (NLMS) Acoustic Echo Canceller
    with Geigel + near-end energy Double-Talk Detector (DTD) weight-freeze gate.

    Implements Ch 11 §11.2.3 & Ch 12 Eq. (12-12) adaptive echo cancellation.
    Epistemic badge: [Exact Algorithm].

    Models linear acoustic coupling y_echo[n] = h^T x_ref[n : n-L] and subtracts
    estimated echo from mic capture d[n] = s_near[n] + y_echo[n], yielding
    residual e[n] and Echo Return Loss Enhancement (ERLE in dB). When near-end
    speech / barge-in double-talk is detected, filter adaptation freezes across
    a hangover window so weights do not diverge on near-end speech.
    """
    d = np.asarray(mic_signal, dtype=np.float64)  # (N,)
    x = np.asarray(far_end_ref, dtype=np.float64)  # (N,)
    n = min(len(d), len(x))
    w = np.zeros(filter_len, dtype=np.float64)  # (L,) adaptive room impulse estimate
    e = np.zeros(n, dtype=np.float64)  # (N,) echo-cancelled residual
    y_hat = np.zeros(n, dtype=np.float64)  # (N,) predicted loudspeaker echo
    buf = np.zeros(filter_len, dtype=np.float64)  # (L,) tapped delay line of far-end x[n..n-L+1]
    dtd_active = np.zeros(n, dtype=bool)  # (N,) double-talk freeze mask

    alpha = 0.985
    p_d = 0.0
    p_x = 0.0
    hang = 0
    noise_floor = 1e-6

    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = x[i]
        y_i = float(np.dot(w, buf))
        y_hat[i] = y_i
        err = d[i] - y_i
        e[i] = err

        buf_energy = float(np.dot(buf, buf))
        p_d = alpha * p_d + (1.0 - alpha) * (d[i] * d[i])
        p_x = alpha * p_x + (1.0 - alpha) * (buf_energy / max(filter_len, 1))

        frozen = False
        if dtd_enable:
            max_x = float(np.max(np.abs(buf)))
            geigel_hit = abs(d[i]) > max(dtd_geigel_thresh * max_x, 0.02)
            energy_hit = (p_d > max(dtd_energy_ratio * p_x, noise_floor)) and (p_d > 4e-4)
            if geigel_hit or energy_hit:
                hang = dtd_hangover_samples
            if hang > 0:
                frozen = True
                hang -= 1
        dtd_active[i] = frozen

        if not frozen:
            denom = buf_energy + eps
            w += (mu * err / denom) * buf

    # Steady-state ERLE over the second half of an echo-only calibration region
    return {
        "residual": e,
        "estimated_echo": y_hat,
        "weights": w,
        "dtd_active": dtd_active,
        "dtd_freeze_fraction": round(float(np.mean(dtd_active)) if n > 0 else 0.0, 4),
    }


def simulate_echo_self_interruption(
    sample_rate: int = 16000,
    duration_s: float = 1.60,
    echo_delay_samples: int = 18,
    echo_gain: float = 0.42,
    bargein_start_s: float = 1.05,
    seed: int = 907,
) -> dict[str, object]:
    """Demonstrate loudspeaker echo triggering false VAD self-barge-in without AEC,
    and NLMS AEC eliminating self-echo (>20 dB ERLE) while preserving genuine barge-in.

    Implements Ch 11 §11.2.3 echo self-interruption vs. AEC rescue experiment.
    Epistemic badge: [Mechanistic Toy] (3-tap linear room impulse response + exact NLMS AEC).
    """
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed)

    # Far-end system speech plays across [0.05, 1.55] s (rich broadband + speech harmonics)
    far = np.zeros(n, dtype=np.float64)
    s0, s1 = int(0.05 * sample_rate), int(1.55 * sample_rate)
    t_sp = t[s0:s1]
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.5 * t_sp) ** 2
    far_core = (
        0.45 * np.sin(2.0 * np.pi * 220.0 * t_sp)
        + 0.30 * np.sin(2.0 * np.pi * 660.0 * t_sp)
        + 0.22 * np.sin(2.0 * np.pi * 1320.0 * t_sp)
        + 0.18 * rng.standard_normal(s1 - s0)
    )
    far[s0:s1] = 0.55 * env * far_core / (np.max(np.abs(far_core)) + 1e-12)

    # Linear room impulse response (direct reflection + two late taps)
    h_room = np.zeros(48, dtype=np.float64)
    h_room[echo_delay_samples] = echo_gain
    h_room[echo_delay_samples + 7] = -0.35 * echo_gain
    h_room[echo_delay_samples + 15] = 0.18 * echo_gain
    echo = np.convolve(far, h_room)[:n]

    # Genuine near-end user barge-in starts at bargein_start_s
    near = np.zeros(n, dtype=np.float64)
    b0, b1 = int(bargein_start_s * sample_rate), int(1.48 * sample_rate)
    t_b = t[b0:b1]
    near[b0:b1] = 0.50 * (
        0.55 * np.sin(2.0 * np.pi * 130.0 * t_b)
        + 0.35 * np.sin(2.0 * np.pi * 390.0 * t_b)
        + 0.25 * np.sin(2.0 * np.pi * 910.0 * t_b)
    ) * np.hanning(b1 - b0)

    mic_raw = echo + near + 0.002 * rng.standard_normal(n)
    aec_out = nlms_aec_cancel(mic_raw, far, filter_len=48, mu=0.60, eps=1e-4)
    res = aec_out["residual"]

    # Measure ERLE on echo-only steady-state region [0.35, 1.00] s (before user barge-in)
    c0, c1 = int(0.35 * sample_rate), int(1.00 * sample_rate)
    p_mic_echo = float(np.mean(mic_raw[c0:c1] ** 2)) + 1e-18
    p_res_echo = float(np.mean(res[c0:c1] ** 2)) + 1e-18
    erle_db = 10.0 * math.log10(p_mic_echo / p_res_echo)

    # Run acoustic VAD on raw mic vs AEC-cleaned mic
    feat_raw = compute_frame_vad_features(mic_raw, sample_rate=sample_rate, frame_ms=20.0, hop_ms=20.0)
    feat_aec = compute_frame_vad_features(res, sample_rate=sample_rate, frame_ms=20.0, hop_ms=20.0)
    pre_barge_frames = int(round((bargein_start_s - 0.05) / 0.02))
    # Count false self-interrupt frames during steady echo-only region [0.35, 1.00] s
    f_c0, f_c1 = int(round(0.35 / 0.02)), int(round(1.00 / 0.02))
    f_b0, f_b1 = int(round((bargein_start_s + 0.04) / 0.02)), int(round(1.42 / 0.02))

    raw_false_self_frames = int(np.sum(feat_raw["p_speech"][f_c0:f_c1] >= 0.60))
    aec_false_self_frames = int(np.sum(feat_aec["p_speech"][f_c0:f_c1] >= 0.60))
    aec_true_bargein_frames = int(np.sum(feat_aec["p_speech"][f_b0:f_b1] >= 0.60))

    return {
        "erle_db": round(erle_db, 2),
        "raw_false_self_interrupt_frames": raw_false_self_frames,
        "aec_false_self_interrupt_frames": aec_false_self_frames,
        "aec_true_bargein_detected_frames": aec_true_bargein_frames,
        "pre_barge_window_frames": pre_barge_frames,
        "mic_raw": mic_raw,
        "far_end": far,
        "aec_residual": res,
    }


def word_is_heard(
    start_ms: float, end_ms: float, played_ms: float, min_word_coverage: float = 0.5
) -> bool:
    """Compare playback to an inclusive time threshold shared by Chapters 11 and 12."""
    if not 0.0 <= start_ms < end_ms or not math.isfinite(end_ms):
        raise ValueError("word timestamps must satisfy 0 <= start_ms < end_ms < infinity")
    if not 0.0 < min_word_coverage <= 1.0:
        raise ValueError("min_word_coverage must be in (0, 1]")
    # Dividing two differences can round an exact midpoint down below 0.5.
    threshold_ms = (1.0 - min_word_coverage) * start_ms + min_word_coverage * end_ms
    return played_ms >= threshold_ms


def compute_bargein_rollback(
    words_with_ms: Sequence[tuple[str, float, float]],
    *,
    bargein_ms: float,
    flush_delay_ms: float = 80.0,
    tts_rtf: float = 0.15,
) -> dict[str, object]:
    """Compute millisecond-accurate heard-prefix truncation (`audio_end_ms`) on barge-in.

    Implements Ch 11 §11.2.3 & Ch 12 Eq. (12-10) heard-prefix rollback.
    Epistemic badge: [Exact Algorithm].

    Because streaming TTS / S2S synthesis runs faster than real time (RTF < 1),
    an entire 8 s utterance may already sit in the LLM history & playback buffer
    when the user interrupts at 2.0 s. Without `conversation.item.truncate`,
    unplayed words become "phantom context".
    """
    total_audio_ms = max((end for _, _, end in words_with_ms), default=0.0)
    synth_wall_ms = total_audio_ms * tts_rtf
    audio_end_ms = min(total_audio_ms, bargein_ms + flush_delay_ms)

    heard_words: list[str] = []
    unplayed_words: list[str] = []
    for word, start_ms, end_ms in words_with_ms:
        if word_is_heard(start_ms, end_ms, audio_end_ms):
            heard_words.append(word)
        else:
            unplayed_words.append(word)

    return {
        "total_audio_ms": round(total_audio_ms, 1),
        "synth_wall_ms": round(synth_wall_ms, 1),
        "audio_end_ms": round(audio_end_ms, 1),
        "heard_word_count": len(heard_words),
        "phantom_unplayed_word_count": len(unplayed_words),
        "phantom_fraction_prevented": round(
            len(unplayed_words) / max(len(words_with_ms), 1), 4
        ),
        "heard_prefix": " ".join(heard_words),
        "truncated_suffix": " ".join(unplayed_words),
    }
