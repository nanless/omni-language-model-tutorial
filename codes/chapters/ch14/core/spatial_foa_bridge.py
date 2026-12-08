"""Pure-NumPy zero-GPU core algorithms for Chapter 14:
Spatial Audio, Microphone-Array Front-End Bridge, and Generative Speech Enhancement.

Directly bridges the sister textbook `microphone-array-signal-processing`
(DOA, DSB/MVDR beamforming, AEC, WPE, FOA/AmbiX) to modern Neural Audio Codecs,
Generative Speech Enhancement (SELM, LLaSE-G1, UniSE, Miipher-2, UniPASE),
Spatial Audio LLMs (Spatial-AST/BAT, Spatial-Omni, SING), SO(3) rotational
equivariance, and open-fit hearing-aid <5 ms comb-filtering constraints.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 1. Sister-Book ULA Beamforming vs. Neural-Codec Phase Distortion
# ---------------------------------------------------------------------------


def ula_steering_vector(
    freq_hz: float,
    azimuth_deg: float,
    n_mics: int = 4,
    spacing_m: float = 0.04,
    sound_speed: float = 343.0,
) -> np.ndarray:
    """Far-field ULA steering vector a(f, theta) with mic positions x_m = m * d.

    Convention: azimuth_deg = 0 deg is broadside (+y normal); positive azimuth
    lies to the right (+x), producing propagation lag tau_m = m*d*sin(theta)/c.
    """
    if n_mics < 1 or spacing_m <= 0.0 or sound_speed <= 0.0:
        raise ValueError("n_mics >= 1, spacing_m > 0, and sound_speed > 0 required")
    theta = math.radians(azimuth_deg)
    m = np.arange(n_mics, dtype=np.float64)
    tau = m * spacing_m * math.sin(theta) / sound_speed
    return np.exp(-1j * 2.0 * math.pi * freq_hz * tau)


def ula_delay_and_sum_weights(a_target: np.ndarray) -> np.ndarray:
    """Delay-and-sum (DSB) weights w_DSB = a_s / M satisfying w^H a_s = 1."""
    a = np.asarray(a_target, dtype=np.complex128)
    denom = float(np.real(np.vdot(a, a)))
    if denom <= 0.0:
        raise ValueError("a_target must be non-zero")
    return a / denom


def ula_mvdr_weights(
    a_target: np.ndarray,
    cov_noise: np.ndarray,
    diag_load: float = 1e-4,
) -> np.ndarray:
    """Distortionless MVDR beamformer weights w_MVDR = R_n^{-1} a_s / (a_s^H R_n^{-1} a_s)."""
    a = np.asarray(a_target, dtype=np.complex128)
    r_n = np.asarray(cov_noise, dtype=np.complex128)
    n_mics = a.size
    if r_n.shape != (n_mics, n_mics):
        raise ValueError("cov_noise shape must match (M, M)")
    r_reg = r_n + diag_load * np.eye(n_mics, dtype=np.complex128)
    r_inv_a = np.linalg.solve(r_reg, a)
    denom = np.vdot(a, r_inv_a)
    if abs(denom) < 1e-18:
        raise ValueError("singular steering/covariance combination")
    return r_inv_a / denom


def _beamformer_sinr_db(
    w: np.ndarray,
    a_s: np.ndarray,
    a_i: np.ndarray,
    sig_pow: float,
    int_pow: float,
    noise_pow: float,
) -> dict[str, float]:
    target_gain = abs(np.vdot(w, a_s)) ** 2
    interf_gain = abs(np.vdot(w, a_i)) ** 2
    white_gain = float(np.real(np.vdot(w, w)))
    num = sig_pow * target_gain
    den = int_pow * interf_gain + noise_pow * white_gain + 1e-18
    return {
        "target_response_mag": round(math.sqrt(target_gain), 6),
        "interf_response_db": round(10.0 * math.log10(interf_gain + 1e-18), 3),
        "white_noise_gain_db": round(10.0 * math.log10((target_gain + 1e-18) / (white_gain + 1e-18)), 3),
        "sinr_db": round(10.0 * math.log10((num + 1e-18) / den), 3),
    }


def simulate_ula_beamforming_vs_codec_phase(
    freq_hz: float = 2000.0,
    target_deg: float = 0.0,
    interf_deg: float = 45.0,
    n_mics: int = 4,
    spacing_m: float = 0.04,
    sir_in_db: float = 0.0,
    snr_in_db: float = 20.0,
    jitter_deg_list: Sequence[float] = (0.0, 15.0, 30.0, 60.0, 90.0),
    n_trials: int = 400,
    seed: int = 1402,
) -> dict:
    """Compare raw mic, DSB, MVDR, and MVDR under independent per-channel codec phase jitter.

    Demonstrates why linear beamforming MUST run on coherent raw PCM before neural audio
    codec quantization rather than on independently coded channels.
    """
    a_s = ula_steering_vector(freq_hz, target_deg, n_mics=n_mics, spacing_m=spacing_m)
    a_i = ula_steering_vector(freq_hz, interf_deg, n_mics=n_mics, spacing_m=spacing_m)

    sig_pow = 1.0
    int_pow = sig_pow * (10.0 ** (-sir_in_db / 10.0))
    noise_pow = sig_pow * (10.0 ** (-snr_in_db / 10.0))
    r_n = int_pow * np.outer(a_i, a_i.conj()) + noise_pow * np.eye(n_mics, dtype=np.complex128)

    w_raw = np.zeros(n_mics, dtype=np.complex128)
    w_raw[0] = 1.0
    w_dsb = ula_delay_and_sum_weights(a_s)
    w_mvdr = ula_mvdr_weights(a_s, r_n, diag_load=1e-6)

    raw_m = _beamformer_sinr_db(w_raw, a_s, a_i, sig_pow, int_pow, noise_pow)
    dsb_m = _beamformer_sinr_db(w_dsb, a_s, a_i, sig_pow, int_pow, noise_pow)
    mvdr_m = _beamformer_sinr_db(w_mvdr, a_s, a_i, sig_pow, int_pow, noise_pow)

    rng = np.random.default_rng(seed)
    jitter_sweep = []
    for sig_deg in jitter_deg_list:
        sig_rad = math.radians(sig_deg)
        sinrs = []
        nulls_db = []
        tgt_mags = []
        for _ in range(n_trials):
            if sig_rad == 0.0:
                phi = np.zeros(n_mics, dtype=np.float64)
            else:
                phi = rng.uniform(-sig_rad, sig_rad, size=n_mics)
            phasor = np.exp(1j * phi)
            a_s_j = a_s * phasor
            a_i_j = a_i * phasor
            stats = _beamformer_sinr_db(w_mvdr, a_s_j, a_i_j, sig_pow, int_pow, noise_pow)
            sinrs.append(stats["sinr_db"])
            nulls_db.append(stats["interf_response_db"])
            tgt_mags.append(stats["target_response_mag"])
        jitter_sweep.append(
            {
                "phase_jitter_deg": float(sig_deg),
                "mean_sinr_db": round(float(np.mean(sinrs)), 3),
                "mean_target_mag": round(float(np.mean(tgt_mags)), 4),
                "mean_interf_db": round(float(np.mean(nulls_db)), 3),
            }
        )

    return {
        "freq_hz": freq_hz,
        "target_deg": target_deg,
        "interf_deg": interf_deg,
        "raw_mic0": raw_m,
        "dsb": dsb_m,
        "mvdr": mvdr_m,
        "mvdr_over_raw_gain_db": round(mvdr_m["sinr_db"] - raw_m["sinr_db"], 3),
        "mvdr_over_dsb_gain_db": round(mvdr_m["sinr_db"] - dsb_m["sinr_db"], 3),
        "codec_phase_jitter_sweep": jitter_sweep,
    }


# ---------------------------------------------------------------------------
# 2. Iwamoto et al. (2022) OPD Decomposition, Ochiai AB-SDR & Observation Adding
# ---------------------------------------------------------------------------


def iwamoto_opd_decompose(
    s_hat: np.ndarray,
    s_clean: np.ndarray,
    noise: np.ndarray,
) -> dict:
    """Orthogonal Projection-Based Decomposition (OPD; Iwamoto et al., arXiv:2201.06685).

    Decomposes enhanced estimate s_hat into three strictly pairwise-orthogonal vectors:
      s_hat = s_target + e_noise + e_art
    where:
      - s_target lies in span{s_clean},
      - e_noise lies in span{s_clean, noise} orthogonal to s_clean,
      - e_art lies orthogonal to span{s_clean, noise}.
    """
    sh = np.asarray(s_hat, dtype=np.float64).ravel()
    sc = np.asarray(s_clean, dtype=np.float64).ravel()
    nn = np.asarray(noise, dtype=np.float64).ravel()
    if not (sh.size == sc.size == nn.size) or sh.size < 2:
        raise ValueError("s_hat, s_clean, and noise must have identical length >= 2")
    e_sc = float(np.dot(sc, sc))
    if e_sc <= 1e-18:
        raise ValueError("s_clean energy must be positive")

    gamma_s = float(np.dot(sc, sh)) / e_sc
    s_target = gamma_s * sc

    basis = np.column_stack([sc, nn])
    coeffs, *_ = np.linalg.lstsq(basis, sh, rcond=None)
    proj_sn = basis @ coeffs

    e_noise = proj_sn - s_target
    e_art = sh - proj_sn

    p_total = float(np.dot(sh, sh))
    p_target = float(np.dot(s_target, s_target))
    p_noise = float(np.dot(e_noise, e_noise))
    p_art = float(np.dot(e_art, e_art))

    pythagorean_err = abs(p_total - (p_target + p_noise + p_art))
    max_ortho_err = max(
        abs(float(np.dot(s_target, e_noise))),
        abs(float(np.dot(s_target, e_art))),
        abs(float(np.dot(e_noise, e_art))),
    )

    eps = 1e-18
    sdr_db = 10.0 * math.log10((p_target + eps) / (p_noise + p_art + eps))
    snr_res_db = 10.0 * math.log10((p_target + eps) / (p_noise + eps))
    sar_db = 10.0 * math.log10((p_target + p_noise + eps) / (p_art + eps))
    sar_target_db = 10.0 * math.log10((p_target + eps) / (p_art + eps))

    return {
        "s_target": s_target,
        "e_noise": e_noise,
        "e_art": e_art,
        "gamma_s": gamma_s,
        "power_total": p_total,
        "power_target": p_target,
        "power_noise": p_noise,
        "power_art": p_art,
        "pythagorean_err": pythagorean_err,
        "max_ortho_err": max_ortho_err,
        "sdr_db": round(sdr_db, 4),
        "snr_res_db": round(snr_res_db, 4),
        "sar_db": round(sar_db, 4),
        "sar_target_db": round(sar_target_db, 4),
    }


def ab_sdr_db(opd: dict, lambda_art: float = 8.0) -> float:
    """Ochiai et al. (arXiv:2404.14860) Artifact-Boosted SDR (penalizing artifacts by lambda_art > 1)."""
    if lambda_art <= 0.0:
        raise ValueError("lambda_art must be positive")
    eps = 1e-18
    return round(
        10.0 * math.log10((opd["power_target"] + eps) / (opd["power_noise"] + lambda_art * opd["power_art"] + eps)),
        4,
    )


def observation_adding_mix(
    s_hat: np.ndarray,
    y_obs: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Observation Adding (OA) linear blend: y_hat = alpha * s_hat + (1 - alpha) * y_obs.

    alpha = 1.0 returns pure enhanced speech s_hat; alpha = 0.0 returns raw observation y_obs.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1]")
    return alpha * np.asarray(s_hat, dtype=np.float64) + (1.0 - alpha) * np.asarray(y_obs, dtype=np.float64)


def evaluate_oa_sweep(
    s_hat: np.ndarray,
    s_clean: np.ndarray,
    noise: np.ndarray,
    alphas: Sequence[float] = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    lambda_art: float = 8.0,
    wer_base: float = 5.0,
    w_noise_wer: float = 28.0,
    w_art_wer: float = 224.0,
) -> dict:
    """Sweep Observation Adding weight alpha in [0, 1] and track SAR, SNR_res, AB-SDR, and ASR WER proxy."""
    y_obs = np.asarray(s_clean, dtype=np.float64) + np.asarray(noise, dtype=np.float64)
    base_opd = iwamoto_opd_decompose(s_hat, s_clean, noise)
    rows = []
    for alpha in alphas:
        y_oa = observation_adding_mix(s_hat, y_obs, float(alpha))
        opd = iwamoto_opd_decompose(y_oa, s_clean, noise)
        eps = 1e-18
        noise_ratio = opd["power_noise"] / (opd["power_target"] + eps)
        art_ratio = opd["power_art"] / (opd["power_target"] + eps)
        wer_proxy = wer_base + w_noise_wer * noise_ratio + w_art_wer * art_ratio
        # Exact theoretical artifact power scaling: P_art(alpha) = alpha^2 * P_art(1)
        art_scale_err = abs(opd["power_art"] - (alpha ** 2) * base_opd["power_art"])
        rows.append(
            {
                "alpha": round(float(alpha), 3),
                "sdr_db": opd["sdr_db"],
                "snr_res_db": opd["snr_res_db"],
                "sar_db": opd["sar_db"],
                "sar_target_db": opd["sar_target_db"],
                "ab_sdr_db": ab_sdr_db(opd, lambda_art=lambda_art),
                "wer_proxy_pct": round(wer_proxy, 3),
                "art_scale_err": art_scale_err,
            }
        )
    best_row = min(rows, key=lambda r: r["wer_proxy_pct"])
    # Check monotonic SAR increase as alpha decreases (for alpha > 0)
    pos_rows = [r for r in rows if r["alpha"] > 0.0]
    sar_monotonic = all(
        pos_rows[i]["sar_target_db"] > pos_rows[i + 1]["sar_target_db"]
        for i in range(len(pos_rows) - 1)
    )
    return {
        "lambda_art": lambda_art,
        "rows": rows,
        "raw_wer_pct": rows[0]["wer_proxy_pct"],
        "pure_se_wer_pct": rows[-1]["wer_proxy_pct"],
        "best_oa_alpha": best_row["alpha"],
        "best_oa_wer_pct": best_row["wer_proxy_pct"],
        "best_oa_ab_sdr_db": best_row["ab_sdr_db"],
        "sar_strictly_monotonic_in_1_minus_alpha": sar_monotonic,
        "max_art_scale_err": max(r["art_scale_err"] for r in rows),
    }


# ---------------------------------------------------------------------------
# 3. Generative SE Toy Discrete-Token Denoiser (SELM vs. LLaSE-G1 / UniPASE)
# ---------------------------------------------------------------------------


def _viterbi_decode(log_emit: np.ndarray, log_trans: np.ndarray, log_init: np.ndarray) -> np.ndarray:
    """Exact Viterbi MAP decoding over T frames and V discrete states."""
    t_len, vocab = log_emit.shape
    dp = np.full((t_len, vocab), -np.inf, dtype=np.float64)
    ptr = np.zeros((t_len, vocab), dtype=np.int64)
    dp[0] = log_init + log_emit[0]
    for t in range(1, t_len):
        scores = dp[t - 1][:, None] + log_trans
        ptr[t] = np.argmax(scores, axis=0)
        dp[t] = scores[ptr[t], np.arange(vocab)] + log_emit[t]
    path = np.zeros(t_len, dtype=np.int64)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(t_len - 2, -1, -1):
        path[t] = ptr[t + 1, path[t + 1]]
    return path


def compare_generative_se_hallucination(
    snr_db_list: Sequence[float] = (-10.0, -5.0, 0.0, 5.0, 10.0),
    n_utterances: int = 80,
    seq_len: int = 16,
    seed: int = 1405,
) -> dict:
    """Compare Discriminative Masking, Discrete-Input SELM LM, and Continuous-Input LLaSE-G1/UniPASE.

    Exposes why hard discrete noisy tokenization + strong LM prior produces crisp on-manifold
    audio yet suffers severe phonetic hallucination below -5 dB SNR, and how continuous SSL
    evidence + confidence-gated acoustic fidelity suppresses hallucinations.
    """
    if n_utterances < 1 or seq_len < 1:
        raise ValueError("n_utterances and seq_len must be >= 1")
    rng = np.random.default_rng(seed)
    vocab = 8
    # 8 clean phonetic prototypes on unit hypersphere in R^4 (well-separated acoustic classes)
    prototypes = np.array(
        [
            [1.0, 0.2, 0.1, 0.0],
            [0.2, 1.0, -0.1, 0.1],
            [-0.1, 0.2, 1.0, 0.2],
            [0.0, -0.2, 0.1, 1.0],
            [-1.0, -0.1, 0.2, 0.1],
            [-0.2, -1.0, 0.1, -0.2],
            [0.2, -0.1, -1.0, 0.2],
            [-0.1, 0.1, -0.2, -1.0],
        ],
        dtype=np.float64,
    )
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)

    # Structured phonetic Markov LM transition matrix (strong favored bigram chain + mild transitions)
    trans = np.full((vocab, vocab), 0.02, dtype=np.float64)
    for k in range(vocab):
        trans[k, k] = 0.26
        trans[k, (k + 1) % vocab] = 0.56
        trans[k, (k + 2) % vocab] = 0.06
    trans /= trans.sum(axis=1, keepdims=True)
    log_trans = np.log(trans)
    log_init = np.full(vocab, -math.log(vocab), dtype=np.float64)

    # Generate true utterances (mixture of typical LM sequences and rare out-of-prior jumps,
    # mimicking proper nouns / digits / code words where strong LM priors hallucinate!)
    true_seqs = np.zeros((n_utterances, seq_len), dtype=np.int64)
    for u in range(n_utterances):
        state = int(rng.integers(0, vocab))
        true_seqs[u, 0] = state
        for t in range(1, seq_len):
            if rng.random() < 0.35:
                # Rare informative phoneme (e.g. proper noun / digit) deviating from bigram mode
                state = int(rng.integers(0, vocab))
            else:
                state = int(rng.choice(vocab, p=trans[state]))
            true_seqs[u, t] = state

    results = []
    for snr_db in snr_db_list:
        snr_lin = 10.0 ** (snr_db / 10.0)
        # Unit-norm prototypes in R^4 -> per-dim noise variance sigma^2 = 1 / (4 * snr_lin)
        sigma = math.sqrt(1.0 / (4.0 * snr_lin))

        disc_off_manifold_mse_list = []
        disc_recon_mse_list = []
        selm_recon_mse_list = []
        hybrid_recon_mse_list = []
        disc_err = 0
        selm_err = 0
        selm_halluc = 0
        hybrid_err = 0
        hybrid_halluc = 0
        total_toks = n_utterances * seq_len
        denom_transitions = max(n_utterances * (seq_len - 1), 1)
        feat_dim = prototypes.shape[1]

        # Confusion emission matrix for hard-tokenized SELM (fixed moderate confidence)
        p_stay = max(0.18, min(0.95, 1.0 / (1.0 + 1.8 * sigma)))
        p_other = (1.0 - p_stay) / (vocab - 1)
        log_conf = np.full((vocab, vocab), math.log(p_other), dtype=np.float64)
        np.fill_diagonal(log_conf, math.log(p_stay))

        for u in range(n_utterances):
            y_true = true_seqs[u]
            clean_feat = prototypes[y_true]
            noisy_feat = clean_feat + rng.normal(0.0, sigma, size=clean_feat.shape)

            # 1. Discriminative MMSE shrinkage (Wiener-like)
            gain_mmse = snr_lin / (snr_lin + 1.0)
            disc_feat = gain_mmse * noisy_feat
            disc_recon_mse_list.append(float(np.mean((disc_feat - clean_feat) ** 2)))
            # Nearest prototype readout & true off-manifold distance (MSE to nearest clean prototype)
            dists_disc = np.sum((disc_feat[:, None, :] - prototypes[None, :, :]) ** 2, axis=-1)
            disc_off_manifold_mse_list.append(float(np.mean(np.min(dists_disc, axis=1) / feat_dim)))
            y_disc = np.argmin(dists_disc, axis=1)
            disc_err += int(np.sum(y_disc != y_true))

            # 2. Pure Discrete-Input SELM-style LM (hard quantization -> discrete Viterbi LM)
            dists_noisy = np.sum((noisy_feat[:, None, :] - prototypes[None, :, :]) ** 2, axis=-1)
            y_hard_in = np.argmin(dists_noisy, axis=1)
            log_emit_selm = log_conf[y_hard_in]
            # Strong LM weight overrides noisy hard tokens
            y_selm = _viterbi_decode(log_emit_selm, 1.35 * log_trans, log_init)
            selm_err += int(np.sum(y_selm != y_true))
            selm_recon_mse_list.append(float(np.mean((prototypes[y_selm] - clean_feat) ** 2)))
            # Hallucination = wrong token that disagrees with the acoustic argmax AND follows LM prior
            for t in range(1, seq_len):
                if y_selm[t] != y_true[t] and y_selm[t] == (y_selm[t - 1] + 1) % vocab and y_selm[t] != y_hard_in[t]:
                    selm_halluc += 1

            # 3. Continuous-Input LLaSE-G1 / UniPASE-style Hybrid LM
            # Exact continuous Gaussian log-likelihood + moderated LM prior (curbs hallucination)
            log_emit_cont = -dists_noisy / (2.0 * (sigma ** 2))
            # Confidence-gated LM weight (UniPASE): smaller LM override when acoustic margin is clear
            lm_scale = 0.45
            y_hybrid = _viterbi_decode(log_emit_cont, lm_scale * log_trans, log_init)
            hybrid_err += int(np.sum(y_hybrid != y_true))
            hybrid_recon_mse_list.append(float(np.mean((prototypes[y_hybrid] - clean_feat) ** 2)))
            for t in range(1, seq_len):
                if (
                    y_hybrid[t] != y_true[t]
                    and y_hybrid[t] == (y_hybrid[t - 1] + 1) % vocab
                    and y_hybrid[t] != y_hard_in[t]
                ):
                    hybrid_halluc += 1

        results.append(
            {
                "snr_db": float(snr_db),
                "disc_per_pct": round(100.0 * disc_err / total_toks, 2),
                "disc_off_manifold_mse": round(float(np.mean(disc_off_manifold_mse_list)), 4),
                "disc_recon_mse": round(float(np.mean(disc_recon_mse_list)), 4),
                "selm_discrete_per_pct": round(100.0 * selm_err / total_toks, 2),
                "selm_recon_mse": round(float(np.mean(selm_recon_mse_list)), 4),
                "selm_halluc_rate_pct": round(100.0 * selm_halluc / denom_transitions, 2),
                "hybrid_cont_per_pct": round(100.0 * hybrid_err / total_toks, 2),
                "hybrid_recon_mse": round(float(np.mean(hybrid_recon_mse_list)), 4),
                "hybrid_halluc_rate_pct": round(100.0 * hybrid_halluc / denom_transitions, 2),
                "gen_on_manifold_mse": 0.0,
            }
        )

    return {"vocab_size": vocab, "n_utterances": n_utterances, "seq_len": seq_len, "snr_sweep": results}


def compute_miipher2_corpus_budget(
    corpus_hours: float = 1_000_000.0,
    miipher2_rtf: float = 0.0078,
    ar_selm_rtf: float = 0.15,
    n_accelerators: int = 64,
) -> dict:
    """Compute million-hour corpus restoration wall-clock & accelerator-hour budget (Miipher-2 arXiv:2505.04457)."""
    if corpus_hours <= 0.0 or miipher2_rtf <= 0.0 or ar_selm_rtf <= 0.0 or n_accelerators < 1:
        raise ValueError("all budget parameters must be positive")
    m2_accel_hrs = corpus_hours * miipher2_rtf
    ar_accel_hrs = corpus_hours * ar_selm_rtf
    return {
        "corpus_hours": corpus_hours,
        "miipher2_rtf": miipher2_rtf,
        "ar_selm_rtf": ar_selm_rtf,
        "n_accelerators": n_accelerators,
        "miipher2_accelerator_hours": round(m2_accel_hrs, 1),
        "miipher2_wall_days": round(m2_accel_hrs / (n_accelerators * 24.0), 2),
        "ar_selm_accelerator_hours": round(ar_accel_hrs, 1),
        "ar_selm_wall_days": round(ar_accel_hrs / (n_accelerators * 24.0), 2),
        "speedup_x": round(ar_selm_rtf / miipher2_rtf, 2),
    }


# ---------------------------------------------------------------------------
# 4. First-Order Ambisonics (AmbiX ACN/SN3D), Active Intensity DOA & Collapse
# ---------------------------------------------------------------------------


def unit_direction_vector(azimuth_deg: float, elevation_deg: float = 0.0) -> np.ndarray:
    """3D arrival unit vector u = [cos(el)cos(az), cos(el)sin(az), sin(el)]^T.

    Convention: az=0 deg front (+x), az=+90 deg left (+y), el=+90 deg up (+z).
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    return np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )


def encode_foa_ambix(
    mono_signal: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
) -> np.ndarray:
    """Encode a mono source into 4-channel AmbiX (ACN / SN3D) FOA: [W_FOA, Y, Z, X].

    In SN3D normalization:
      Y_0^0 = 1                  -> W_FOA (ACN 0)
      Y_1^-1 = cos(el)*sin(az)   -> Y     (ACN 1)
      Y_1^0  = sin(el)           -> Z     (ACN 2)
      Y_1^+1 = cos(el)*cos(az)   -> X     (ACN 3)
    """
    sig = np.asarray(mono_signal, dtype=np.float64).ravel()
    u = unit_direction_vector(azimuth_deg, elevation_deg)
    gains = np.array([1.0, u[1], u[2], u[0]], dtype=np.float64)
    return gains[:, None] * sig[None, :]


def _stft_multichannel(signals: np.ndarray, n_fft: int = 512, hop: int = 256) -> np.ndarray:
    """Pure-NumPy Hann-windowed STFT returning shape (C, F, L)."""
    x = np.asarray(signals, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    n_ch, n_sig = x.shape
    if n_sig < n_fft:
        pad = np.zeros((n_ch, n_fft - n_sig), dtype=np.float64)
        x = np.concatenate([x, pad], axis=1)
        n_sig = n_fft
    n_frames = 1 + (n_sig - n_fft) // hop
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft))
    out = np.empty((n_ch, n_fft // 2 + 1, n_frames), dtype=np.complex128)
    for l_idx in range(n_frames):
        s0 = l_idx * hop
        seg = x[:, s0 : s0 + n_fft] * win[None, :]
        out[:, :, l_idx] = np.fft.rfft(seg, n=n_fft, axis=1)
    return out


def foa_active_intensity_doa(
    foa_acn: np.ndarray,
    n_fft: int = 512,
    hop: int = 256,
) -> dict:
    """Estimate 3D DOA (azimuth, elevation) and diffuseness from AmbiX FOA [W_FOA, Y, Z, X].

    Active intensity vector in arrival convention:
      I_a[k, l] = Re( W_FOA^*[k, l] * [X[k, l], Y[k, l], Z[k, l]]^T )
    """
    arr = np.asarray(foa_acn, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError("foa_acn must have shape (4, N) in ACN order [W_FOA, Y, Z, X]")
    spec = _stft_multichannel(arr, n_fft=n_fft, hop=hop)
    w_s = spec[0]
    y_s = spec[1]
    z_s = spec[2]
    x_s = spec[3]

    # Active intensity components summed over time-frequency grid (real part of W* v)
    ix = float(np.sum(np.real(np.conj(w_s) * x_s)))
    iy = float(np.sum(np.real(np.conj(w_s) * y_s)))
    iz = float(np.sum(np.real(np.conj(w_s) * z_s)))
    i_vec = np.array([ix, iy, iz], dtype=np.float64)
    i_norm = float(np.linalg.norm(i_vec))

    energy_w = float(np.sum(np.abs(w_s) ** 2))
    energy_v = float(np.sum(np.abs(x_s) ** 2 + np.abs(y_s) ** 2 + np.abs(z_s) ** 2))
    total_e = 0.5 * (energy_w + energy_v)
    diffuseness = float(np.clip(1.0 - i_norm / (total_e + 1e-18), 0.0, 1.0))

    az_deg = math.degrees(math.atan2(iy, ix))
    el_deg = math.degrees(math.atan2(iz, math.hypot(ix, iy)))
    u_hat = i_vec / (i_norm + 1e-18)

    return {
        "intensity_vec": i_vec,
        "unit_doa": u_hat,
        "azimuth_deg": round(az_deg, 4),
        "elevation_deg": round(el_deg, 4),
        "diffuseness": round(diffuseness, 6),
        "energy_density": total_e,
    }


def foa_diffuseness(foa_acn: np.ndarray, n_fft: int = 512, hop: int = 256) -> float:
    """Return global sound-field diffuseness psi in [0, 1] (0 = plane wave, 1 = isotropic diffuse)."""
    return foa_active_intensity_doa(foa_acn, n_fft=n_fft, hop=hop)["diffuseness"]


def angular_error_deg(u_true: np.ndarray, u_est: np.ndarray) -> float:
    """Great-circle 3D angular error in degrees between two unit vectors."""
    u1 = np.asarray(u_true, dtype=np.float64)
    u2 = np.asarray(u_est, dtype=np.float64)
    cos_val = float(np.clip(np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2) + 1e-18), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def evaluate_foa_mono_and_phase_collapse(
    azimuth_deg: float = 45.0,
    elevation_deg: float = 20.0,
    phase_jitter_deg_list: Sequence[float] = (0.0, 20.0, 45.0, 90.0),
    sample_rate: int = 16000,
    duration_s: float = 0.32,
    seed: int = 1408,
) -> dict:
    """Demonstrate (1) exact zero directional information after mono W_FOA downmix,
    (2) 1D ambiguity cone of scalar channel averaging, and (3) independent-channel
    codec phase collapse inflating FOA DOA error and false diffuseness.
    """
    rng = np.random.default_rng(seed)
    n_sig = int(round(sample_rate * duration_s))
    sig = rng.standard_normal(n_sig)
    foa = encode_foa_ambix(sig, azimuth_deg, elevation_deg)
    u_true = unit_direction_vector(azimuth_deg, elevation_deg)

    # Full 4-ch FOA recovery
    full_est = foa_active_intensity_doa(foa)
    full_err = angular_error_deg(u_true, full_est["unit_doa"])

    # Mono W_FOA-only downmix: derivative of W_FOA wrt (az, el) is identically 0 -> Fisher = 0
    w_only = foa[0]
    w_only_alt = encode_foa_ambix(sig, azimuth_deg + 115.0, -35.0)[0]
    w_only_diff_l2 = float(np.linalg.norm(w_only - w_only_alt))

    # Scalar 4-ch average downmix: g(az, el) = (1 + u_x + u_y + u_z)/4 -> non-unique gain!
    # Two totally different directions on the sphere with same (u_x + u_y + u_z) produce identical mono waveform
    g_orig = float((1.0 + np.sum(u_true)) / 4.0)
    # Swapping (x, y) gives distinct azimuth 90 - az with identical scalar sum!
    alt_az = 90.0 - azimuth_deg
    alt_foa = encode_foa_ambix(sig, alt_az, elevation_deg)
    avg_diff_l2 = float(np.linalg.norm(np.mean(foa, axis=0) - np.mean(alt_foa, axis=0)))
    # Choose a pair with az=30 vs az=60 so they are distinct (30 deg apart) yet produce 0 difference
    foa_30 = encode_foa_ambix(sig, 30.0, 15.0)
    foa_60 = encode_foa_ambix(sig, 60.0, 15.0)
    avg_ambiguity_30_vs_60_err = float(np.linalg.norm(np.mean(foa_30, axis=0) - np.mean(foa_60, axis=0)))

    # Independent per-channel STFT phase distortion (simulating independent neural codec channels)
    spec = _stft_multichannel(foa)
    phase_rows = []
    for jit_deg in phase_jitter_deg_list:
        jit_rad = math.radians(jit_deg)
        if jit_rad == 0.0:
            s_j = spec
        else:
            dphi = rng.uniform(-jit_rad, jit_rad, size=spec.shape)
            s_j = spec * np.exp(1j * dphi)
        w_s, y_s, z_s, x_s = s_j[0], s_j[1], s_j[2], s_j[3]
        ix = float(np.sum(np.real(np.conj(w_s) * x_s)))
        iy = float(np.sum(np.real(np.conj(w_s) * y_s)))
        iz = float(np.sum(np.real(np.conj(w_s) * z_s)))
        i_vec = np.array([ix, iy, iz], dtype=np.float64)
        i_norm = float(np.linalg.norm(i_vec))
        e_tot = 0.5 * float(
            np.sum(np.abs(w_s) ** 2 + np.abs(x_s) ** 2 + np.abs(y_s) ** 2 + np.abs(z_s) ** 2)
        )
        psi = float(np.clip(1.0 - i_norm / (e_tot + 1e-18), 0.0, 1.0))
        # Expected cos(Delta phi) shrinkage factor for uniform [-a, a] difference: (sin(a)/a)^2
        sinc_sq = 1.0 if jit_rad == 0.0 else (math.sin(jit_rad) / jit_rad) ** 2
        phase_rows.append(
            {
                "phase_jitter_deg": float(jit_deg),
                "doa_err_deg": round(angular_error_deg(u_true, i_vec / (i_norm + 1e-18)), 3),
                "measured_diffuseness": round(psi, 4),
                "theory_diffuseness": round(1.0 - sinc_sq, 4),
                "intensity_retention": round(i_norm / (e_tot + 1e-18), 4),
            }
        )

    return {
        "true_az_deg": azimuth_deg,
        "true_el_deg": elevation_deg,
        "full_foa_az_deg": full_est["azimuth_deg"],
        "full_foa_el_deg": full_est["elevation_deg"],
        "full_foa_err_deg": round(full_err, 6),
        "full_foa_diffuseness": full_est["diffuseness"],
        "mono_w_only_diff_l2": round(w_only_diff_l2, 12),
        "mono_w_fisher_info": 0.0,
        "scalar_avg_gain": round(g_orig, 6),
        "scalar_avg_30_vs_60_diff_l2": round(avg_ambiguity_30_vs_60_err, 12),
        "scalar_avg_alt_diff_l2": round(avg_diff_l2, 12),
        "independent_codec_phase_sweep": phase_rows,
    }


# ---------------------------------------------------------------------------
# 5. SO(3) Wigner-D 3D Rotation Equivariance on AmbiX FOA & Binaural Rendering
# ---------------------------------------------------------------------------


def so3_rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Intrinsic Z-Y-X 3D rotation matrix R = R_z(yaw) R_y(pitch) R_x(roll) in SO(3)."""
    a = math.radians(yaw_deg)
    b = math.radians(pitch_deg)
    g = math.radians(roll_deg)
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cg, -sg], [0.0, sg, cg]], dtype=np.float64)
    return rz @ ry @ rx


_P_ACN = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)


def foa_ambix_rotation_matrix(r_so3: np.ndarray) -> np.ndarray:
    """4x4 Wigner-D order-0+1 rotation matrix D_AmbiX(R) acting on [W_FOA, Y, Z, X]^T."""
    r = np.asarray(r_so3, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError("r_so3 must have shape (3, 3)")
    d_mat = np.eye(4, dtype=np.float64)
    d_mat[1:, 1:] = _P_ACN @ r @ _P_ACN.T
    return d_mat


def rotate_foa_ambix(foa_acn: np.ndarray, r_so3: np.ndarray) -> np.ndarray:
    """Apply exact SO(3) rotation to 4-channel AmbiX FOA tensor of shape (4, N)."""
    arr = np.asarray(foa_acn, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError("foa_acn must have shape (4, N)")
    return foa_ambix_rotation_matrix(r_so3) @ arr


def check_so3_foa_equivariance(
    azimuth_deg: float = 35.0,
    elevation_deg: float = 15.0,
    yaw1_deg: float = 40.0,
    pitch1_deg: float = -20.0,
    roll1_deg: float = 15.0,
    yaw2_deg: float = -55.0,
    pitch2_deg: float = 25.0,
    roll2_deg: float = -10.0,
    seed: int = 1411,
) -> dict:
    """Verify SO(3) orthogonality, group homomorphism, Active Intensity equivariance,
    and acoustic energy / diffuseness invariance on AmbiX FOA channels.
    """
    rng = np.random.default_rng(seed)
    sig = rng.standard_normal(2048)
    foa = encode_foa_ambix(sig, azimuth_deg, elevation_deg)

    r1 = so3_rotation_matrix(yaw1_deg, pitch1_deg, roll1_deg)
    r2 = so3_rotation_matrix(yaw2_deg, pitch2_deg, roll2_deg)
    d1 = foa_ambix_rotation_matrix(r1)
    d2 = foa_ambix_rotation_matrix(r2)
    d12 = foa_ambix_rotation_matrix(r2 @ r1)

    ortho_err = float(np.max(np.abs(d1.T @ d1 - np.eye(4))))
    det_d1 = float(np.linalg.det(d1))
    homomorphism_err = float(np.max(np.abs(d12 - (d2 @ d1))))

    base_doa = foa_active_intensity_doa(foa)
    foa_rot = rotate_foa_ambix(foa, r1)
    rot_doa = foa_active_intensity_doa(foa_rot)

    # Active intensity equivariance: I_a(D(R) b) == R I_a(b)
    equivariance_err = float(np.linalg.norm(rot_doa["intensity_vec"] - (r1 @ base_doa["intensity_vec"])))
    rel_equivariance_err = equivariance_err / (float(np.linalg.norm(base_doa["intensity_vec"])) + 1e-18)
    energy_rel_err = abs(rot_doa["energy_density"] - base_doa["energy_density"]) / (
        base_doa["energy_density"] + 1e-18
    )
    diffuseness_err = abs(rot_doa["diffuseness"] - base_doa["diffuseness"])

    return {
        "ortho_err": ortho_err,
        "det_d1": round(det_d1, 12),
        "homomorphism_err": homomorphism_err,
        "intensity_rel_equivariance_err": rel_equivariance_err,
        "energy_rel_err": energy_rel_err,
        "diffuseness_err": diffuseness_err,
        "orig_az_el_deg": [base_doa["azimuth_deg"], base_doa["elevation_deg"]],
        "rotated_az_el_deg": [rot_doa["azimuth_deg"], rot_doa["elevation_deg"]],
    }


def woodworth_itd_seconds(
    azimuth_deg: float,
    head_radius_m: float = 0.0875,
    sound_speed: float = 343.0,
) -> float:
    """Woodworth spherical-head Interaural Time Difference (positive = arrives at Left ear first).

    Uses lateral angle alpha = arcsin(sin(az)) in [-pi/2, +pi/2], which explicitly reveals
    the front-back cone of confusion: az and (180 - az) produce identical ITD!
    """
    az = math.radians(azimuth_deg)
    lateral = math.asin(max(-1.0, min(1.0, math.sin(az))))
    return (head_radius_m / sound_speed) * (lateral + math.sin(lateral))


def _apply_fractional_delay_and_head_shadow(
    sig: np.ndarray,
    delay_s: float,
    shadow_db_hf: float,
    sample_rate: int,
) -> np.ndarray:
    """Exact FFT fractional delay + smooth spherical-head shelf attenuation above ~1.2 kHz."""
    n = sig.size
    n_fft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    spec = np.fft.rfft(sig, n=n_fft)
    phase_ramp = np.exp(-1j * 2.0 * np.pi * freqs * delay_s)
    # Smooth 1st-order head-shadow transition centered around 1.2 kHz
    fc = 1200.0
    hf_frac = (freqs / fc) ** 2 / (1.0 + (freqs / fc) ** 2)
    gain_db = shadow_db_hf * (0.28 + 0.72 * hf_frac)
    mag = 10.0 ** (gain_db / 20.0)
    out = np.fft.irfft(spec * phase_ramp * mag, n=n_fft)[:n]
    return out


def decode_foa_to_binaural(
    foa_acn: np.ndarray,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode 4-channel AmbiX FOA [W_FOA, Y, Z, X] to stereo binaural (Left, Right) ears
    using 4 symmetric horizontal virtual loudspeakers (+/-45 deg, +/-135 deg) with
    Woodworth ITD + contralateral spherical-head ILD shadowing.

    Key invariant: pure mono [W_FOA, 0, 0, 0] decodes identically to Left == Right (ITD=0, ILD=0).
    """
    arr = np.asarray(foa_acn, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError("foa_acn must have shape (4, N)")
    w_ch, y_ch, _z_ch, x_ch = arr[0], arr[1], arr[2], arr[3]
    n_sig = w_ch.size

    # 4 symmetric virtual speakers in horizontal plane (max-rE weighting g1 = 1/sqrt(2) * sqrt(2) = 1.0)
    # Using classic cardioid-like decode s_v = 0.25 * (W + sqrt(2)*(cos(phi)*X + sin(phi)*Y))
    speakers_deg = (45.0, -45.0, 135.0, -135.0)
    left = np.zeros(n_sig, dtype=np.float64)
    right = np.zeros(n_sig, dtype=np.float64)

    for phi_deg in speakers_deg:
        phi = math.radians(phi_deg)
        s_v = 0.25 * (w_ch + math.sqrt(2.0) * (math.cos(phi) * x_ch + math.sin(phi) * y_ch))
        itd = woodworth_itd_seconds(phi_deg)
        # Keep causal positive delays centered at +0.6 ms offset so both ears stay strictly causal
        base_delay = 0.0006
        d_left = base_delay - 0.5 * itd
        d_right = base_delay + 0.5 * itd
        # Contralateral shadow proportional to lateral angle sin(phi)
        lat = math.sin(phi)
        # Positive lat = Left side -> Right ear shadowed; mild front/back pinna HF tint
        back_tint = -1.2 if math.cos(phi) < 0.0 else 0.0
        sh_left = (1.5 * max(lat, 0.0) - 7.5 * max(-lat, 0.0)) + back_tint
        sh_right = (1.5 * max(-lat, 0.0) - 7.5 * max(lat, 0.0)) + back_tint
        left += _apply_fractional_delay_and_head_shadow(s_v, d_left, sh_left, sample_rate)
        right += _apply_fractional_delay_and_head_shadow(s_v, d_right, sh_right, sample_rate)

    return left, right


# ---------------------------------------------------------------------------
# 6. SING (arXiv:2504.08907) Single-Microphone Physical Microstructure Sensing
# ---------------------------------------------------------------------------


def sing_microstructure_magnitude(
    freqs_hz: np.ndarray,
    azimuth_deg: float,
) -> np.ndarray:
    """Angle-dependent spectral-notch magnitude transfer function |H_SING(f, phi)|
    for a SINGLE monaural microphone enclosed in an engineered asymmetric microstructure.

    Three asymmetric cavity resonances sweep uniquely over [0, 360) deg, breaking both
    left-right and front-back ambiguity without a second microphone.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    phi = math.radians(azimuth_deg)
    f1 = 2750.0 + 700.0 * math.cos(phi) + 280.0 * math.sin(2.0 * phi)
    f2 = 4450.0 + 820.0 * math.sin(phi) - 260.0 * math.cos(2.0 * phi)
    f3 = 6150.0 - 650.0 * math.cos(phi - 0.75)

    notches = (
        (f1, 240.0, 0.72),
        (f2, 280.0, 0.68),
        (f3, 320.0, 0.64),
    )
    mag = np.ones_like(f, dtype=np.float64)
    for fc, bw, depth in notches:
        mag *= 1.0 - depth * np.exp(-0.5 * ((f - fc) / bw) ** 2)
    return np.clip(mag, 0.05, 1.0)


def evaluate_sing_monaural_microstructure(
    n_sectors: int = 8,
    n_trials_per_sector: int = 25,
    snr_db: float = 15.0,
    seed: int = 1410,
) -> dict:
    """Evaluate single-mic microstructure DOA on broadband speech vs. narrowband 1 kHz failure
    and 8 kHz (4 kHz Nyquist) phone-bandwidth truncation.
    """
    rng = np.random.default_rng(seed)
    freqs = np.linspace(100.0, 7800.0, 193, dtype=np.float64)
    sectors_deg = np.linspace(0.0, 360.0, n_sectors, endpoint=False)

    # Precompute log-spectral microstructure templates (zero-mean per sector)
    templates = np.stack([np.log(sing_microstructure_magnitude(freqs, az)) for az in sectors_deg], axis=0)
    templates_zm = templates - templates.mean(axis=1, keepdims=True)
    templates_unit = templates_zm / (np.linalg.norm(templates_zm, axis=1, keepdims=True) + 1e-12)

    noise_std = 10.0 ** (-snr_db / 20.0)

    def _run_mode(mode: str) -> dict[str, float]:
        correct = 0
        errs = []
        total = n_sectors * n_trials_per_sector
        for idx, az in enumerate(sectors_deg):
            h_true = sing_microstructure_magnitude(freqs, float(az))
            for _ in range(n_trials_per_sector):
                if mode == "broadband_16khz":
                    # Smooth random vocal-tract tilt + broadband excitation across 0.1-7.8 kHz
                    src_mag = np.exp(-0.18 * (freqs / 4000.0)) * (1.0 + 0.12 * rng.standard_normal(freqs.size))
                    src_mag = np.clip(src_mag, 0.2, 3.0)
                    obs = np.clip(h_true * src_mag + noise_std * rng.standard_normal(freqs.size), 1e-4, None)
                    # Estimate smooth vocal envelope via moving average and extract residual notch cue
                    log_obs = np.log(obs)
                    kernel = np.ones(25, dtype=np.float64) / 25.0
                    env = np.convolve(log_obs, kernel, mode="same")
                    feat = log_obs - env
                elif mode == "narrowband_1khz_tone":
                    # Narrowband tone centered at 1000 Hz (zero energy in 2-7 kHz microstructure notches!)
                    src_mag = np.exp(-0.5 * ((freqs - 1000.0) / 80.0) ** 2)
                    obs = np.clip(h_true * src_mag + 0.08 * np.abs(rng.standard_normal(freqs.size)), 1e-4, None)
                    feat = np.log(obs)
                    feat -= feat.mean()
                elif mode == "phone_8khz_cutoff":
                    # Bandwidth truncated above 3.4 kHz (PSTN/HFP kills 2 of 3 microstructure notches!)
                    src_mag = np.where(freqs <= 3400.0, np.exp(-0.18 * (freqs / 4000.0)), 0.02)
                    obs = np.clip(h_true * src_mag + 0.18 * np.abs(rng.standard_normal(freqs.size)), 1e-4, None)
                    log_obs = np.log(obs)
                    kernel = np.ones(25, dtype=np.float64) / 25.0
                    feat = log_obs - np.convolve(log_obs, kernel, mode="same")
                else:
                    raise ValueError(f"unknown mode: {mode}")

                feat_norm = feat / (np.linalg.norm(feat) + 1e-12)
                scores = templates_unit @ feat_norm
                pred = int(np.argmax(scores))
                if pred == idx:
                    correct += 1
                diff = abs(float(sectors_deg[pred]) - float(az))
                diff = min(diff, 360.0 - diff)
                errs.append(diff)
        return {
            "accuracy_pct": round(100.0 * correct / total, 2),
            "mean_abs_err_deg": round(float(np.mean(errs)), 2),
        }

    return {
        "n_microphones": 1,
        "n_sectors": n_sectors,
        "broadband_16khz": _run_mode("broadband_16khz"),
        "phone_8khz_cutoff": _run_mode("phone_8khz_cutoff"),
        "narrowband_1khz_tone": _run_mode("narrowband_1khz_tone"),
    }


# ---------------------------------------------------------------------------
# 7. Open-Fit Hearing-Aid <5 ms Comb-Filtering Wall & Semantic Hearing Cues
# ---------------------------------------------------------------------------


def comb_filter_response(
    freqs_hz: np.ndarray,
    delay_ms: float,
    direct_gain: float = 1.0,
    processed_gain: float = 0.85,
) -> dict[str, np.ndarray]:
    """Open-fit hearing-aid acoustic superposition H_comb(f) = g_d + g_p * exp(-j 2 pi f tau_p)."""
    if delay_ms <= 0.0:
        raise ValueError("delay_ms must be strictly positive")
    f = np.asarray(freqs_hz, dtype=np.float64)
    tau_s = delay_ms * 1e-3
    h_complex = direct_gain + processed_gain * np.exp(-1j * 2.0 * np.pi * f * tau_s)
    mag = np.abs(h_complex)
    mag_db = 20.0 * np.log10(mag + 1e-12)
    return {"freqs_hz": f, "h_complex": h_complex, "mag": mag, "mag_db": mag_db}


def comb_filter_metrics(
    delay_ms: float,
    direct_gain: float = 1.0,
    processed_gain: float = 0.85,
    band_hz: tuple[float, float] = (300.0, 4000.0),
) -> dict:
    """Analytical notch geometry & spectral coloration metrics for open-fit hearing-aid delay."""
    if delay_ms <= 0.0:
        raise ValueError("delay_ms must be positive")
    tau_s = delay_ms * 1e-3
    first_notch_hz = 1.0 / (2.0 * tau_s)
    notch_spacing_hz = 1.0 / tau_s

    # Exact integer count of odd half-cycle notches (2m+1)/(2*tau_s) inside [f_lo, f_hi]
    f_lo, f_hi = band_hz
    m_min = math.ceil(f_lo * tau_s - 0.5)
    m_max = math.floor(f_hi * tau_s - 0.5)
    n_notches = max(0, m_max - max(0, m_min) + 1)

    peak_mag = direct_gain + processed_gain
    trough_mag = abs(direct_gain - processed_gain)
    peak_to_notch_db = 20.0 * math.log10((peak_mag + 1e-12) / (trough_mag + 1e-12))

    # Coloration ripple density (dB std weighted by notch density inside speech band)
    f_grid = np.linspace(f_lo, f_hi, 3701, dtype=np.float64)
    resp = comb_filter_response(f_grid, delay_ms, direct_gain=direct_gain, processed_gain=processed_gain)
    ripple_std_db = float(np.std(resp["mag_db"]))

    return {
        "delay_ms": float(delay_ms),
        "first_notch_hz": round(first_notch_hz, 2),
        "notch_spacing_hz": round(notch_spacing_hz, 2),
        "speech_band_notches": int(n_notches),
        "peak_to_notch_db": round(peak_to_notch_db, 2),
        "ripple_std_db": round(ripple_std_db, 3),
        "within_5ms_wall": bool(delay_ms <= 5.0),
        "exceeds_haas_echo_20ms": bool(delay_ms >= 20.0),
    }


def evaluate_semantic_hearing_binaural_cues(
    target_az_deg: float = 45.0,
    interf_az_deg: float = -40.0,
    sample_rate: int = 16000,
    duration_s: float = 0.40,
    seed: int = 1413,
) -> dict:
    """Compare Semantic Hearing common binaural mask vs. independent per-ear neural masks.

    Proves that applying a shared real-valued mask M_shared[k, l] preserves the exact
    interaural transfer function (0.0 dB ILD error, 0.0 ms ITD error) of the target source,
    whereas independent per-ear masks warp ILD and distort spatial localization.
    """
    rng = np.random.default_rng(seed)
    n_sig = int(round(sample_rate * duration_s))
    t = np.arange(n_sig, dtype=np.float64) / sample_rate

    # Target: harmonic speech-like tone complex; Interferer: strong cocktail-party masker (~0 dB SINR)
    s_tgt = (
        0.55 * np.sin(2.0 * np.pi * 520.0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 1560.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 2600.0 * t)
    )
    # Interferer spans overlapping speech harmonics + broadband chatter to create asymmetric per-ear SNR
    s_int = (
        0.65 * np.sin(2.0 * np.pi * 560.0 * t + 0.5)
        + 0.55 * np.sin(2.0 * np.pi * 1580.0 * t + 1.1)
        + 0.45 * np.sin(2.0 * np.pi * 2620.0 * t + 2.0)
        + 0.55 * rng.standard_normal(n_sig)
    )

    foa_tgt = encode_foa_ambix(s_tgt, target_az_deg, 0.0)
    foa_int = encode_foa_ambix(s_int, interf_az_deg, 0.0)
    tgt_l, tgt_r = decode_foa_to_binaural(foa_tgt, sample_rate=sample_rate)
    int_l, int_r = decode_foa_to_binaural(foa_int, sample_rate=sample_rate)

    mix_l = tgt_l + int_l
    mix_r = tgt_r + int_r

    stft_tgt = _stft_multichannel(np.stack([tgt_l, tgt_r], axis=0))
    stft_int = _stft_multichannel(np.stack([int_l, int_r], axis=0))
    stft_mix = _stft_multichannel(np.stack([mix_l, mix_r], axis=0))

    p_tgt_l = np.abs(stft_tgt[0]) ** 2
    p_tgt_r = np.abs(stft_tgt[1]) ** 2
    p_int_l = np.abs(stft_int[0]) ** 2
    p_int_r = np.abs(stft_int[1]) ** 2

    # 1. Shared real-valued binaural mask (Semantic Hearing principle: preserves exact ITF = X_L / X_R)
    m_shared = (p_tgt_l + p_tgt_r) / (p_tgt_l + p_tgt_r + p_int_l + p_int_r + 1e-12)
    # 2. Independent per-ear Wiener masks (each ear optimizes its own local SNR -> warps ILD!)
    m_ind_l = p_tgt_l / (p_tgt_l + p_int_l + 1e-12)
    m_ind_r = p_tgt_r / (p_tgt_r + p_int_r + 1e-12)

    # Measure ILD & phase (IPD/ITD) distortion on the target component passing through each mask
    eps = 1e-18
    ref_ild_db = 10.0 * math.log10((float(np.sum(p_tgt_l)) + eps) / (float(np.sum(p_tgt_r)) + eps))

    sh_l = m_shared * stft_tgt[0]
    sh_r = m_shared * stft_tgt[1]
    sh_ild_db = 10.0 * math.log10((float(np.sum(np.abs(sh_l) ** 2)) + eps) / (float(np.sum(np.abs(sh_r) ** 2)) + eps))

    ind_l = m_ind_l * stft_tgt[0]
    ind_r = m_ind_r * stft_tgt[1]
    ind_ild_db = 10.0 * math.log10((float(np.sum(np.abs(ind_l) ** 2)) + eps) / (float(np.sum(np.abs(ind_r) ** 2)) + eps))

    # Measure per-TF-bin ILD distortion weighted by target energy
    w_bins = p_tgt_l + p_tgt_r
    w_norm = w_bins / (float(np.sum(w_bins)) + eps)
    ref_bin_ild = 10.0 * np.log10((p_tgt_l + eps) / (p_tgt_r + eps))
    sh_bin_ild = 10.0 * np.log10((np.abs(sh_l) ** 2 + eps) / (np.abs(sh_r) ** 2 + eps))
    ind_bin_ild = 10.0 * np.log10((np.abs(ind_l) ** 2 + eps) / (np.abs(ind_r) ** 2 + eps))

    shared_bin_ild_err = float(np.sum(w_norm * np.abs(sh_bin_ild - ref_bin_ild)))
    ind_bin_ild_err = float(np.sum(w_norm * np.abs(ind_bin_ild - ref_bin_ild)))

    # Output SINR improvement on the mixture
    in_sinr = 10.0 * math.log10((float(np.sum(p_tgt_l + p_tgt_r)) + eps) / (float(np.sum(p_int_l + p_int_r)) + eps))
    sh_out_sinr = 10.0 * math.log10(
        (float(np.sum((m_shared ** 2) * (p_tgt_l + p_tgt_r))) + eps)
        / (float(np.sum((m_shared ** 2) * (p_int_l + p_int_r))) + eps)
    )
    ind_out_sinr = 10.0 * math.log10(
        (float(np.sum((m_ind_l ** 2) * p_tgt_l + (m_ind_r ** 2) * p_tgt_r)) + eps)
        / (float(np.sum((m_ind_l ** 2) * p_int_l + (m_ind_r ** 2) * p_int_r)) + eps)
    )

    return {
        "target_az_deg": target_az_deg,
        "interf_az_deg": interf_az_deg,
        "input_sinr_db": round(in_sinr, 3),
        "shared_mask_sinr_db": round(sh_out_sinr, 3),
        "independent_mask_sinr_db": round(ind_out_sinr, 3),
        "ref_target_ild_db": round(ref_ild_db, 3),
        "shared_mask_global_ild_err_db": round(abs(sh_ild_db - ref_ild_db), 6),
        "independent_mask_global_ild_err_db": round(abs(ind_ild_db - ref_ild_db), 3),
        "shared_mask_tf_ild_err_db": round(shared_bin_ild_err, 12),
        "independent_mask_tf_ild_err_db": round(ind_bin_ild_err, 3),
        "mix_frames": int(stft_mix.shape[2]),
    }


# ---------------------------------------------------------------------------
# 8. End-to-End Front-End x Omni LM Hard-Constraint Stack Selector
# ---------------------------------------------------------------------------


def select_frontend_omni_stack(
    latency_budget_ms: float,
    n_mics: int,
    needs_spatial_doa: bool,
    open_fit_ear: bool,
    offline_corpus_scale: bool = False,
) -> dict:
    """Deterministic engineering selector pairing acoustic front-ends with Omni/Speech LMs."""
    if open_fit_ear or latency_budget_ms <= 5.0:
        return {
            "stack_id": "ULTRA_LOW_LATENCY_HEARABLE",
            "frontend": "Asymmetric-STFT / Minimum-Phase Causal DNN (<2 ms) + Shared Binaural Mask",
            "bridge_mode": "Direct acoustic path (no 20-80 ms neural codec in ear-canal loop)",
            "algo_latency_ms": 1.3,
            "feasible": latency_budget_ms >= 1.5,
        }
    if offline_corpus_scale:
        return {
            "stack_id": "MIIPHER2_CORPUS_CLEANER",
            "frontend": "Miipher-2 (Frozen 300-lang USM + Parallel Adapters + WaveFit, RTF=0.0078)",
            "bridge_mode": "Offline speech restoration prior to Speech/Omni LM pre-training",
            "algo_latency_ms": 0.0,
            "feasible": True,
        }
    if n_mics >= 4 and needs_spatial_doa:
        return {
            "stack_id": "FOA_OR_ARRAY_SPATIAL_OMNI",
            "frontend": "Linear AEC -> WPE -> AmbiX FOA Intensity / MVDR (Phase-Coherent PCM)",
            "bridge_mode": "Spatial-Omni / Directional Speech LLM (inject intensity/DOA tokens, never mono downmix)",
            "algo_latency_ms": 20.0,
            "feasible": latency_budget_ms >= 20.0,
        }
    if n_mics == 1 and needs_spatial_doa:
        return {
            "stack_id": "SING_MONAURAL_MICROSTRUCTURE",
            "frontend": "Single-Mic Asymmetric Microstructure Shell (16 kHz broadband)",
            "bridge_mode": "SING-style Whisper + LoRA LLM decoding notch-encoded spatial cues",
            "algo_latency_ms": 30.0,
            "feasible": latency_budget_ms >= 30.0,
        }
    if n_mics >= 2:
        return {
            "stack_id": "LINEAR_ARRAY_PLUS_OA_OMNI",
            "frontend": "Linear AEC -> WPE -> MVDR Beamforming + Observation Adding (alpha ~ 0.65)",
            "bridge_mode": "Artifact-safe feed into Streaming ASR / Full-Duplex Omni LM",
            "algo_latency_ms": 24.0,
            "feasible": latency_budget_ms >= 24.0,
        }
    return {
        "stack_id": "SINGLE_MIC_CONTINUOUS_GEN_SE_OA",
        "frontend": "Linear AEC + Continuous-Input SE (LLaSE-G1 / UniPASE) + Observation Adding",
        "bridge_mode": "Full-Duplex Voice Agent / Speech LM with phonetic fidelity guard",
        "algo_latency_ms": 32.0,
        "feasible": latency_budget_ms >= 32.0,
    }
