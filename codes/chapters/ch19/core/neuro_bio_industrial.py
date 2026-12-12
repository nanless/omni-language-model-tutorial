"""Chapter 19 core sub-module 3: Neuro/ECoG BCI, SPARC AAI, bioacoustics & DCASE.

Textbook anchor: Chapter 19 §19.2 (Eq. 19-6..19-10) & §19.3 (Eq. 19-11..19-15)
  - §19.2.3 Eq. (19-6)–(19-7): 80 ms causal streaming ECoG brain-to-voice latency
  - §19.2.2–19.2.3 Eq. (19-8)–(19-10): SPARC Tikhonov-smooth AAI solver & Sylber 2.0 rate ladder
  - §19.3.3 Eq. (19-11): HTK Mel high-frequency broadening & Nyquist aliasing foldover
  - §19.3.2–19.3.3: Perch 2.0 "Bittern Lesson" fine-grained prototype transfer
  - §19.3.3 Eq. (19-12): Rolling-bearing BPFO kinematics & Hilbert envelope-spectrum probe
  - §19.3.3 Eq. (19-13)–(19-15): DCASE Task 2 domain-shift Mahalanobis/AE + dual-mic cancellation

Epistemic classification:
  - [Exact Algorithm]: ecog_streaming_latency_budget, articulatory_inverse_mapping,
    articulatory_rate_comparison, htk_hz_to_mel, mel_local_bandwidth_hz,
    nyquist_foldover_hz, bearing_bpfo_hz, envelope_spectrum_bpfo_probe
  - [Mechanistic Toy]: perch_prototype_transfer_sim, synthesize_bearing_signal,
    dcase_domain_shift_anomaly_eval

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math

import numpy as np

from codes.chapters.ch19.core.clinical_stutter_respiratory import roc_auc_exact

__all__ = [
    "articulatory_inverse_mapping",
    "articulatory_rate_comparison",
    "bearing_bpfo_hz",
    "dcase_domain_shift_anomaly_eval",
    "ecog_streaming_latency_budget",
    "envelope_spectrum_bpfo_probe",
    "htk_hz_to_mel",
    "mel_local_bandwidth_hz",
    "nyquist_foldover_hz",
    "perch_prototype_transfer_sim",
    "synthesize_bearing_signal",
]


def ecog_streaming_latency_budget(
    increment_ms: float = 80.0,
    encoder_ms: float = 28.0,
    transducer_ms: float = 22.0,
    vocoder_ms: float = 45.0,
    playback_buf_ms: float = 35.0,
    utterance_dur_ms: float = 3500.0,
    hearing_aid_wall_ms: float = 5.0,
) -> dict[str, float | bool]:
    """[Exact Algorithm] 80 ms causal streaming ECoG latency vs. utterance batching.

    Textbook anchor: Ch 19 §19.2.3, Eq. (19-6)–(19-7), Experiment E19-05.
    """
    vals = (increment_ms, encoder_ms, transducer_ms, vocoder_ms, playback_buf_ms, utterance_dur_ms)
    if any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError("all latency components must be finite and positive")

    # Eq. (19-6) & Eq. (19-7): onset latency sum and step-wise causal RTF.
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
    """[Exact Algorithm] Exact Tikhonov-smooth Acoustic-to-Articulatory Inversion (SPARC).

    Textbook anchor: Ch 19 §19.2.3, Eq. (19-8)–(19-10), Experiment E19-06.
    Diagonalizing L = D_2^T D_2 decouples the (T*M) Sylvester system into T small (M, M)
    solves, achieving exact KKT optimality (||grad||_F < 1e-10) in O(T^2 M + T M^3).
    """
    y = np.asarray(y_obs, dtype=np.float64)  # (T, D)
    a_mat = np.asarray(forward_matrix, dtype=np.float64)  # (D, M)
    if y.ndim != 2 or a_mat.ndim != 2 or y.shape[1] != a_mat.shape[0]:
        raise ValueError("y_obs (T, D) and forward_matrix (D, M) shapes incompatible")
    if lambda_kin < 0.0 or not math.isfinite(lambda_kin):
        raise ValueError("lambda_kin must be finite and >= 0")

    t_steps = y.shape[0]
    m_art = a_mat.shape[1]
    if t_steps < 3:
        raise ValueError("require at least T >= 3 frames for second-difference kinematics")

    # Eq. (19-8): second-difference temporal acceleration penalty matrix D_2 (T-2, T).
    d2 = np.zeros((t_steps - 2, t_steps), dtype=np.float64)
    idx = np.arange(t_steps - 2)
    d2[idx, idx] = 1.0
    d2[idx, idx + 1] = -2.0
    d2[idx, idx + 2] = 1.0
    lap = d2.T @ d2  # (T, T) symmetric PSD

    eigvals, q_mat = np.linalg.eigh(lap)  # (T,), (T, T)
    eigvals = np.maximum(eigvals, 0.0)

    # Eq. (19-10): solve decoupled M x M linear systems in the temporal eigenbasis.
    ata = a_mat.T @ a_mat  # (M, M)
    rhs_tilde = q_mat.T @ (y @ a_mat)  # (T, M)
    u_tilde = np.empty((t_steps, m_art), dtype=np.float64)  # (T, M)
    eye_m = np.eye(m_art, dtype=np.float64)
    eps_num = 1e-12
    for t_i in range(t_steps):
        mat_i = ata + (lambda_kin * eigvals[t_i] + eps_num) * eye_m
        u_tilde[t_i] = np.linalg.solve(mat_i, rhs_tilde[t_i])

    u_hat = q_mat @ u_tilde  # (T, M)

    # Eq. (19-9): verify first-order KKT residual ||(U A^T - Y) A + lambda_kin L U||_F.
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
    """[Exact Algorithm] Sequence length & bitrate ladder (PCM -> SSL -> SPARC -> Sylber 2.0).

    Textbook anchor: Ch 19 §19.2.2, Experiment E19-07.
    """
    if duration_s <= 0.0 or not math.isfinite(duration_s):
        raise ValueError("duration_s must be positive")
    return {
        "pcm_16khz_16bit": {"frame_rate_hz": 16000.0, "bps": 256000.0, "tokens_or_frames": duration_s * 16000.0},
        "log_mel_100hz": {"frame_rate_hz": 100.0, "bps": 100.0 * 80 * 16.0, "tokens_or_frames": duration_s * 100.0},
        "ssl_hubert_50hz": {"frame_rate_hz": 50.0, "bps": 50.0 * 9.0, "tokens_or_frames": duration_s * 50.0},
        "sparc_50hz_14ch": {"frame_rate_hz": 50.0, "bps": 50.0 * 17 * 8.0, "tokens_or_frames": duration_s * 50.0},
        "mimi_12p5hz_8cb": {"frame_rate_hz": 12.5, "bps": 1100.0, "tokens_or_frames": duration_s * 12.5},
        "sylber2_4p5hz_syllabic": {"frame_rate_hz": 4.5, "bps": 4.5 * 12.0, "tokens_or_frames": duration_s * 4.5},
    }


def htk_hz_to_mel(freq_hz: np.ndarray | float) -> np.ndarray:
    """[Exact Algorithm] Standard HTK Mel scale m(f) = 2595 log10(1 + f / 700).

    Textbook anchor: Ch 19 §19.3.3, Eq. (19-11), Experiment E19-08.
    """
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
    """[Exact Algorithm] Analytical local Mel bin width (Hz/bin): (df/dm) * delta_m.

    Textbook anchor: Ch 19 §19.3.3, Eq. (19-11), Experiment E19-08 & Fig. 82.
    Because df/dm grows linearly with (700 + f), high-frequency bioacoustic chirps at
    6 kHz suffer 6.7x coarser spectral binning than 300 Hz speech formants.
    """
    if n_mels < 2 or f_max <= f_min or f_min < 0.0:
        raise ValueError("invalid Mel bank parameters")
    f = np.asarray(freq_hz, dtype=np.float64)
    if np.any(f < 0.0) or not np.all(np.isfinite(f)):
        raise ValueError("freq_hz must be finite and >= 0")
    delta_m = float((htk_hz_to_mel(f_max) - htk_hz_to_mel(f_min)) / (n_mels + 1))
    return (math.log(10.0) / 2595.0) * (700.0 + f) * delta_m


def nyquist_foldover_hz(freq_hz: float, sample_rate_hz: float) -> float:
    """[Exact Algorithm] Exact Nyquist aliased frequency |f - f_s * round(f / f_s)|.

    Textbook anchor: Ch 19 §19.3.3, Eq. (19-11), Experiment E19-08.
    """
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
    """[Mechanistic Toy] Perch 2.0 'Bittern Lesson' fine-grained prototype transfer sim.

    Textbook anchor: Ch 19 §19.3.2–19.3.3, Experiment E19-09.
    Why fine-grained species supervision transfers better to unseen marine taxa: many
    fine labels keep the embedding singular spectrum high-rank, whereas coarse binary
    labels collapse unused acoustic dimensions into a narrow subspace.
    """
    rng = np.random.default_rng(seed)

    raw_proto = rng.standard_normal((n_unseen_taxa, embed_dim))  # (C_unseen, D)
    marine_protos = raw_proto / (np.linalg.norm(raw_proto, axis=1, keepdims=True) + 1e-12) * 2.2

    q_fine, _ = np.linalg.qr(rng.standard_normal((embed_dim, embed_dim)))  # (D, D)
    sv_fine = np.ones(embed_dim, dtype=np.float64) * (1.0 - 0.15 / math.sqrt(n_seen_species))  # (D,)

    sv_coarse = np.full(embed_dim, 0.08, dtype=np.float64)  # (D,)
    sv_coarse[:coarse_rank] = 1.0
    proj_fine = q_fine @ np.diag(sv_fine) @ q_fine.T  # (D, D)
    proj_coarse = q_fine @ np.diag(sv_coarse) @ q_fine.T  # (D, D)

    def _eval_few_shot(proj: np.ndarray, noise_std: float = 0.45) -> float:
        support_means = np.zeros((n_unseen_taxa, embed_dim), dtype=np.float64)  # (C_unseen, D)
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

        q_mat = np.concatenate(q_feats, axis=0)  # (N_q, D)
        y_q = np.asarray(q_labels, dtype=np.int64)
        qn = q_mat / (np.linalg.norm(q_mat, axis=1, keepdims=True) + 1e-12)
        pn = support_means / (np.linalg.norm(support_means, axis=1, keepdims=True) + 1e-12)
        preds = np.argmax(qn @ pn.T, axis=1)
        return float(np.mean(preds == y_q))

    acc_fine = _eval_few_shot(proj_fine)
    acc_coarse = _eval_few_shot(proj_coarse)

    # The participation ratio uses the singular values of each known projection,
    # not the eigenvalues of a covariance estimated from the noisy queries.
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
    """[Exact Algorithm] Ball Pass Frequency Outer-race (BPFO) kinematic formula (Hz).

    Textbook anchor: Ch 19 §19.3.3, Eq. (19-12), Experiment E19-10.
    """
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
    """[Mechanistic Toy] Synthesize healthy or outer-race BPFO faulty rolling-bearing audio.

    Textbook anchor: Ch 19 §19.3.3, Eq. (19-12), Experiment E19-10.
    Each ball strike across the outer-race spall rings a high-frequency housing resonance
    at periodic spacing ~1/bpfo_hz (amplitude-modulated carrier invisible in raw LF FFT).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate  # (N,)

    base = (
        0.24 * np.sin(2.0 * math.pi * shaft_hz * t)
        + 0.14 * np.sin(2.0 * math.pi * 2.0 * shaft_hz * t + 0.4)
        + 0.08 * np.sin(2.0 * math.pi * 3.0 * shaft_hz * t + 1.1)
        + 0.06 * np.sin(2.0 * math.pi * 420.0 * t + 0.7)
        + 0.065 * rng.standard_normal(n_samples)
    )
    if fault_severity <= 0.0:
        return base

    sig = base.copy()
    period_s = 1.0 / bpfo_hz
    imp_len = int(round(0.008 * sample_rate))  # 8 ms damped ring-down per strike
    t_imp = np.arange(imp_len, dtype=np.float64) / sample_rate
    decay = np.exp(-t_imp / 0.0014)
    strike_wave = decay * (
        np.sin(2.0 * math.pi * resonance_hz * t_imp)
        + 0.45 * np.sin(2.0 * math.pi * (resonance_hz + 850.0) * t_imp + 0.5)
    )

    k = 0
    while True:
        t0 = k * period_s + rng.normal(0.0, 0.00018)  # subtle ball-slip jitter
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
    """[Exact Algorithm] Bandpass Hilbert analytic envelope-spectrum BPFO detector.

    Textbook anchor: Ch 19 §19.3.3, Eq. (19-12), Experiment E19-10.
    Demodulating the high-frequency resonance envelope exposes the exact 1x/2x BPFO
    kinematic fault lines buried beneath low-frequency shaft hum.
    """
    x = np.asarray(signal, dtype=np.float64)  # (N,)
    n = x.size
    if x.ndim != 1 or n < 512:
        raise ValueError("signal must be 1D with length >= 512")

    spec_full = np.fft.fft(x)  # (N,)
    freqs_full = np.fft.fftfreq(n, d=1.0 / sample_rate)  # (N,)
    analytic_mask = np.zeros(n, dtype=np.float64)
    pos_band = (freqs_full >= band_low_hz) & (freqs_full <= band_high_hz)
    analytic_mask[pos_band] = 2.0  # one-sided Hilbert analytic bandpass mask
    analytic_sig = np.fft.ifft(spec_full * analytic_mask)
    env = np.abs(analytic_sig)  # (N,)
    env -= float(np.mean(env))

    env_win = env * np.hanning(n)
    env_pow = np.abs(np.fft.rfft(env_win)) ** 2 + 1e-18  # (N//2 + 1,)
    env_freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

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
            return float(env_freqs[nearest]), float(10.0 * np.log10(float(env_pow[nearest]) / floor_med))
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
    """[Mechanistic Toy] DCASE Task 2 domain-shift Mahalanobis/AE + dual-mic cancellation.

    Textbook anchor: Ch 19 §19.3.3, Eq. (19-13)–(19-15), Experiment E19-11 & Fig. 82b.
    Verifies analytic domain-shift Mahalanobis inflation delta^T Sigma^{-1} delta,
    dual-center few-shot target adaptation, and DCASE 2026 near/far-field Wiener denoising.
    """
    if dim < 4:
        raise ValueError("dim must be >= 4")
    ae_rank_eff = max(1, min(ae_rank, dim - 1))
    rng = np.random.default_rng(seed)

    q_basis, _ = np.linalg.qr(rng.standard_normal((dim, dim)))  # (D, D)
    base_eigs = np.array([1.8, 1.4, 1.1, 0.9, 0.35, 0.30, 0.25, 0.22, 0.18, 0.16, 0.14, 0.12], dtype=np.float64)
    if dim == 12:
        eig_norm = base_eigs
        idx_dom, idx_fault, idx_amb = (2, 5), (8, 10), (6, 9)
    else:
        if dim < base_eigs.size:
            eig_norm = np.geomspace(1.8, 0.12, dim)
        else:
            extra = np.geomspace(0.11, 0.05, dim - base_eigs.size)
            eig_norm = np.concatenate([base_eigs, extra])
        idx_dom = (min(1, dim - 1), min(dim // 2, dim - 1))
        idx_fault = (max(dim - 2, 0), dim - 1)
        idx_amb = (min(max(dim // 2, 1), dim - 1), max(dim - 3, 0))
    chol = q_basis @ np.diag(eig_norm)  # (D, D)

    u_dom = q_basis[:, idx_dom[0]] * 0.55 + q_basis[:, idx_dom[1]] * 0.835
    delta_dom = domain_shift_norm * (u_dom / np.linalg.norm(u_dom))  # (D,)
    u_fault = q_basis[:, idx_fault[0]] * 0.72 + q_basis[:, idx_fault[1]] * 0.694
    delta_fault = fault_shift_norm * (u_fault / np.linalg.norm(u_fault))  # (D,)
    u_amb = q_basis[:, idx_amb[0]] * 0.80 + q_basis[:, idx_amb[1]] * 0.60
    u_amb /= np.linalg.norm(u_amb)  # (D,)

    mu_src_true = np.zeros(dim, dtype=np.float64)
    mu_tgt_true = delta_dom

    x_src_train = mu_src_true + rng.standard_normal((n_src_train, dim)) @ chol.T  # (N_tr, D)
    x_tgt_adapt = mu_tgt_true + rng.standard_normal((n_tgt_adapt, dim)) @ chol.T  # (N_ad, D)

    x_src_norm = mu_src_true + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    x_src_anom = mu_src_true + delta_fault + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    y_test = np.r_[np.zeros(n_test_per_class, dtype=np.int64), np.ones(n_test_per_class, dtype=np.int64)]
    x_src_test = np.vstack([x_src_norm, x_src_anom])  # (2*N_te, D)

    x_tgt_norm = mu_tgt_true + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    x_tgt_anom = mu_tgt_true + delta_fault + rng.standard_normal((n_test_per_class, dim)) @ chol.T
    x_tgt_test = np.vstack([x_tgt_norm, x_tgt_anom])  # (2*N_te, D)

    mu_src = np.mean(x_src_train, axis=0)
    xc_src = x_src_train - mu_src
    cov_src = (xc_src.T @ xc_src) / max(n_src_train - 1, 1) + reg_eps * np.eye(dim)
    inv_cov_src = np.linalg.inv(cov_src)

    def _mahal(x_mat: np.ndarray, mu: np.ndarray, inv_c: np.ndarray) -> np.ndarray:
        # Eq. (19-13): regularized Mahalanobis anomaly score (x - mu)^T Sigma^{-1} (x - mu).
        diff = x_mat - mu[None, :]
        return np.sum((diff @ inv_c) * diff, axis=1)

    _, _, vt_src = np.linalg.svd(xc_src, full_matrices=False)
    basis_ae = vt_src[:ae_rank_eff].T  # (D, R)

    def _ae_recon_err(x_mat: np.ndarray, mu: np.ndarray) -> np.ndarray:
        diff = x_mat - mu[None, :]
        recon = (diff @ basis_ae) @ basis_ae.T
        return np.sum((diff - recon) ** 2, axis=1)

    m_src_scores = _mahal(x_src_test, mu_src, inv_cov_src)
    ae_src_scores = _ae_recon_err(x_src_test, mu_src)
    res_src_m = roc_auc_exact(y_test, m_src_scores, max_fpr=0.1)
    res_src_ae = roc_auc_exact(y_test, ae_src_scores, max_fpr=0.1)

    m_tgt_unadapt_scores = _mahal(x_tgt_test, mu_src, inv_cov_src)
    ae_tgt_unadapt_scores = _ae_recon_err(x_tgt_test, mu_src)
    x_mixed_test = np.vstack([x_src_norm, x_tgt_norm, x_src_anom, x_tgt_anom])  # (4*N_te, D)
    y_mixed_test = np.r_[np.zeros(2 * n_test_per_class, dtype=np.int64), np.ones(2 * n_test_per_class, dtype=np.int64)]
    m_mixed_unadapt = _mahal(x_mixed_test, mu_src, inv_cov_src)
    ae_mixed_unadapt = _ae_recon_err(x_mixed_test, mu_src)
    res_mixed_m_unadapt = roc_auc_exact(y_mixed_test, m_mixed_unadapt, max_fpr=0.1)
    res_mixed_ae_unadapt = roc_auc_exact(y_mixed_test, ae_mixed_unadapt, max_fpr=0.1)

    # Eq. (19-14): analytic Mahalanobis domain-shift score inflation delta_dom^T Sigma^{-1} delta_dom.
    analytic_inflation = float(delta_dom @ inv_cov_src @ delta_dom)
    empirical_inflation = float(
        np.mean(_mahal(x_tgt_norm, mu_src, inv_cov_src)) - np.mean(_mahal(x_src_norm, mu_src, inv_cov_src))
    )

    # Eq. (19-15): dual-center minimum distance restores normal baseline across shifted machines.
    mu_tgt = np.mean(x_tgt_adapt, axis=0)
    m_mixed_adapt = np.minimum(_mahal(x_mixed_test, mu_src, inv_cov_src), _mahal(x_mixed_test, mu_tgt, inv_cov_src))
    ae_mixed_adapt = np.minimum(_ae_recon_err(x_mixed_test, mu_src), _ae_recon_err(x_mixed_test, mu_tgt))
    res_mixed_m_adapt = roc_auc_exact(y_mixed_test, m_mixed_adapt, max_fpr=0.1)
    res_mixed_ae_adapt = roc_auc_exact(y_mixed_test, ae_mixed_adapt, max_fpr=0.1)

    # DCASE 2026 dual-mic near/far-field noise-aware ambient subspace cancellation.
    amb_amp = rng.normal(0.0, 2.8, size=(x_src_test.shape[0], 1))
    x_near_noisy = x_src_test + amb_amp * u_amb[None, :]
    x_far_ref = amb_amp * u_amb[None, :] + rng.normal(0.0, 0.25, size=x_src_test.shape)
    res_single_mic_noisy = roc_auc_exact(y_test, _mahal(x_near_noisy, mu_src, inv_cov_src), max_fpr=0.1)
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
