"""Chapter 15 front-end beamforming, OPD / Observation Adding & Generative SE kernels.

Textbook anchors:
    - Chapter 15 §15.1.2: 4-mic ULA DSB/MVDR beamforming vs. codec phase jitter — Eq. (15-1)–(15-3)
    - Chapter 15 §15.1.3: Iwamoto OPD decomposition, Ochiai AB-SDR & Observation Adding — Eq. (15-4)–(15-10)
    - Chapter 15 §15.2: Generative SE low-SNR hallucination cliff (SELM vs LLaSE-G1/UniPASE) &
                        Miipher-2 million-hour corpus restoration budget

Epistemic classification:
    - [Exact Algorithm] `ula_steering_vector`, `ula_delay_and_sum_weights`, `ula_mvdr_weights`,
      `iwamoto_opd_decompose`, `ab_sdr_db`, `observation_adding_mix`, `compute_miipher2_corpus_budget`
    - [Mechanistic Toy] `simulate_ula_beamforming_vs_codec_phase`, `evaluate_oa_sweep` (WER proxy),
      `compare_generative_se_hallucination`
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = [
    "ab_sdr_db",
    "compare_generative_se_hallucination",
    "compute_miipher2_corpus_budget",
    "evaluate_oa_sweep",
    "iwamoto_opd_decompose",
    "observation_adding_mix",
    "simulate_ula_beamforming_vs_codec_phase",
    "ula_delay_and_sum_weights",
    "ula_mvdr_weights",
    "ula_steering_vector",
]

# ---------------------------------------------------------------------------
# 1. Sister-Book ULA Beamforming vs. Neural-Codec Phase Distortion (§15.1.2)
# ---------------------------------------------------------------------------


def ula_steering_vector(
    freq_hz: float,
    azimuth_deg: float,
    n_mics: int = 4,
    spacing_m: float = 0.04,
    sound_speed: float = 343.0,
) -> np.ndarray:
    """[Exact Algorithm] Far-field ULA steering vector a(f, theta) of shape (M,) (§15.1.2, Eq. 15-1).

    Convention: azimuth_deg = 0 deg is broadside (+y normal); positive azimuth lies to the
    right (+x), producing propagation lag tau_m = m * d * sin(theta) / c.
    """
    if n_mics < 1 or spacing_m <= 0.0 or sound_speed <= 0.0:
        raise ValueError("n_mics >= 1, spacing_m > 0, and sound_speed > 0 required")
    theta = math.radians(azimuth_deg)
    m = np.arange(n_mics, dtype=np.float64)         # (M,)
    tau = m * spacing_m * math.sin(theta) / sound_speed  # (M,)
    return np.exp(-1j * 2.0 * math.pi * freq_hz * tau)   # (M,) complex128


def ula_delay_and_sum_weights(a_target: np.ndarray) -> np.ndarray:
    """[Exact Algorithm] Delay-and-sum (DSB) weights w_DSB = a_s / M satisfying w^H a_s = 1 (§15.1.2)."""
    a = np.asarray(a_target, dtype=np.complex128)  # (M,)
    denom = float(np.real(np.vdot(a, a)))
    if denom <= 0.0:
        raise ValueError("a_target must be non-zero")
    return a / denom  # (M,)


def ula_mvdr_weights(
    a_target: np.ndarray,
    cov_noise: np.ndarray,
    diag_load: float = 1e-4,
) -> np.ndarray:
    """[Exact Algorithm] Distortionless MVDR weights w_MVDR = R_n^{-1} a_s / (a_s^H R_n^{-1} a_s) (Eq. 15-2)."""
    a = np.asarray(a_target, dtype=np.complex128)    # (M,)
    r_n = np.asarray(cov_noise, dtype=np.complex128)  # (M, M)
    n_mics = a.size
    if r_n.shape != (n_mics, n_mics):
        raise ValueError("cov_noise shape must match (M, M)")
    # Why: small diagonal loading stabilizes inversion when interferer rank < M.
    r_reg = r_n + diag_load * np.eye(n_mics, dtype=np.complex128)  # (M, M)
    r_inv_a = np.linalg.solve(r_reg, a)  # (M,)
    denom = np.vdot(a, r_inv_a)
    if abs(denom) < 1e-18:
        raise ValueError("singular steering/covariance combination")
    return r_inv_a / denom  # (M,)


def _beamformer_sinr_db(
    w: np.ndarray,
    a_s: np.ndarray,
    a_i: np.ndarray,
    sig_pow: float,
    int_pow: float,
    noise_pow: float,
) -> dict[str, float]:
    """Compute distortionless target gain, interferer null depth, WNG, and output SINR (dB)."""
    target_gain = abs(np.vdot(w, a_s)) ** 2
    interf_gain = abs(np.vdot(w, a_i)) ** 2
    white_gain = float(np.real(np.vdot(w, w)))
    num = sig_pow * target_gain
    den = int_pow * interf_gain + noise_pow * white_gain + 1e-18
    # Why: adding 1e-18 inside log10 keeps SINR/WNG finite even when w is orthogonal to a_s.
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
    """[Mechanistic Toy] Compare raw mic, DSB, MVDR, and MVDR under independent codec phase jitter.

    Anchors: Chapter 15 §15.1.2, Eq. (15-1)–(15-3).
    Demonstrates why linear beamforming MUST run on coherent raw PCM before neural codec
    quantization rather than on independently coded per-microphone streams.
    """
    a_s = ula_steering_vector(freq_hz, target_deg, n_mics=n_mics, spacing_m=spacing_m)  # (M,)
    a_i = ula_steering_vector(freq_hz, interf_deg, n_mics=n_mics, spacing_m=spacing_m)  # (M,)

    sig_pow = 1.0
    int_pow = sig_pow * (10.0 ** (-sir_in_db / 10.0))
    noise_pow = sig_pow * (10.0 ** (-snr_in_db / 10.0))
    r_n = int_pow * np.outer(a_i, a_i.conj()) + noise_pow * np.eye(n_mics, dtype=np.complex128)  # (M, M)

    w_raw = np.zeros(n_mics, dtype=np.complex128)  # (M,)
    w_raw[0] = 1.0
    w_dsb = ula_delay_and_sum_weights(a_s)                # (M,)
    w_mvdr = ula_mvdr_weights(a_s, r_n, diag_load=1e-6)   # (M,)

    raw_m = _beamformer_sinr_db(w_raw, a_s, a_i, sig_pow, int_pow, noise_pow)
    dsb_m = _beamformer_sinr_db(w_dsb, a_s, a_i, sig_pow, int_pow, noise_pow)
    mvdr_m = _beamformer_sinr_db(w_mvdr, a_s, a_i, sig_pow, int_pow, noise_pow)

    rng = np.random.default_rng(seed)
    jitter_sweep = []
    for sig_deg in jitter_deg_list:
        sig_rad = math.radians(sig_deg)
        sinrs = []
        leakage_power = []
        tgt_mags = []
        for _ in range(n_trials):
            phi = np.zeros(n_mics, dtype=np.float64) if sig_rad == 0.0 else rng.uniform(-sig_rad, sig_rad, size=n_mics)
            phasor = np.exp(1j * phi)  # (M,) independent per-channel codec phase error
            stats = _beamformer_sinr_db(w_mvdr, a_s * phasor, a_i * phasor, sig_pow, int_pow, noise_pow)
            sinrs.append(stats["sinr_db"])
            leakage_power.append(abs(np.vdot(w_mvdr, a_i * phasor)) ** 2)
            tgt_mags.append(stats["target_response_mag"])
        # Eq. 15-3 predicts linear power. Preserve the order of log and mean.
        powers = np.asarray(leakage_power)
        avg_db = float(np.mean(10.0 * np.log10(powers + 1e-18)))
        db_avg = 10.0 * math.log10(float(powers.mean()) + 1e-18)
        jitter_sweep.append(
            {
                "phase_jitter_deg": float(sig_deg),
                "mean_sinr_db": round(float(np.mean(sinrs)), 3),
                "mean_target_mag": round(float(np.mean(tgt_mags)), 4),
                "mean_interf_db": round(avg_db, 3),
                "mean_log_leakage_db": avg_db,
                "log_mean_leakage_db": db_avg,
                "jensen_gap_db": db_avg - avg_db,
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
# 2. Iwamoto et al. (2022) OPD, Ochiai AB-SDR & Observation Adding (§15.1.3)
# ---------------------------------------------------------------------------


def iwamoto_opd_decompose(
    s_hat: np.ndarray,
    s_clean: np.ndarray,
    noise: np.ndarray,
) -> dict:
    """[Exact Algorithm] Orthogonal Projection-Based Decomposition (Iwamoto et al., 2201.06685).

    Anchors: Chapter 15 §15.1.3, Eq. (15-4)–(15-6).
    Decomposes enhanced estimate s_hat (N,) into three strictly pairwise-orthogonal vectors:
        s_hat = s_target + e_noise + e_art
    where s_target in span{s_clean}, e_noise in span{s_clean, noise} perp s_clean,
    and e_art perp span{s_clean, noise} (exact Pythagorean energy conservation on finite N).
    """
    sh = np.asarray(s_hat, dtype=np.float64).ravel()    # (N,)
    sc = np.asarray(s_clean, dtype=np.float64).ravel()  # (N,)
    nn = np.asarray(noise, dtype=np.float64).ravel()    # (N,)
    if not (sh.size == sc.size == nn.size) or sh.size < 2:
        raise ValueError("s_hat, s_clean, and noise must have identical length >= 2")
    e_sc = float(np.dot(sc, sc))
    if e_sc <= 1e-18:
        raise ValueError("s_clean energy must be positive")

    gamma_s = float(np.dot(sc, sh)) / e_sc
    s_target = gamma_s * sc  # (N,)

    # Why: lstsq projection onto span{s_clean, noise} guarantees exact orthogonality even
    # when finite-length s_clean and noise have non-zero sample inner product.
    basis = np.column_stack([sc, nn])  # (N, 2)
    coeffs, *_ = np.linalg.lstsq(basis, sh, rcond=None)
    proj_sn = basis @ coeffs  # (N,)

    e_noise = proj_sn - s_target  # (N,)
    e_art = sh - proj_sn          # (N,)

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
    """[Exact Algorithm] Ochiai et al. (2404.14860) Artifact-Boosted SDR (§15.1.3, Eq. 15-6)."""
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
    """[Exact Algorithm] Observation Adding blend y_hat = alpha*s_hat + (1-alpha)*y_obs (§15.1.3, Eq. 15-7)."""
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
    """[Exact Algorithm / Stylized Curve] Sweep OA alpha in [0, 1] for exact SAR & U-shaped WER proxy.

    Anchors: Chapter 15 §15.1.3, Eq. (15-7)–(15-10).
    OPD power decomposition and artifact scaling P_art(alpha) = alpha^2 * P_art(1) are exact;
    wer_proxy_pct is a stylized linear artifact-weighted ASR proxy capturing the U-shaped trough.
    """
    y_obs = np.asarray(s_clean, dtype=np.float64) + np.asarray(noise, dtype=np.float64)  # (N,)
    base_opd = iwamoto_opd_decompose(s_hat, s_clean, noise)
    rows = []
    for alpha in alphas:
        y_oa = observation_adding_mix(s_hat, y_obs, float(alpha))
        opd = iwamoto_opd_decompose(y_oa, s_clean, noise)
        eps = 1e-18
        noise_ratio = opd["power_noise"] / (opd["power_target"] + eps)
        art_ratio = opd["power_art"] / (opd["power_target"] + eps)
        wer_proxy = wer_base + w_noise_wer * noise_ratio + w_art_wer * art_ratio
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
# 3. Generative SE Toy Discrete-Token Denoiser & Miipher-2 Budget (§15.2)
# ---------------------------------------------------------------------------


def _viterbi_decode(log_emit: np.ndarray, log_trans: np.ndarray, log_init: np.ndarray) -> np.ndarray:
    """Decode independent utterances (..., T, V) using shared (V, V) transitions."""
    t_len = log_emit.shape[-2]
    # Keep only the latest scores, plus backpointers for each time step.
    dp = log_init + log_emit[..., 0, :]
    ptr = np.empty(log_emit.shape, dtype=np.int64)
    for t in range(1, t_len):
        scores = dp[..., :, None] + log_trans  # (..., previous state, next state)
        ptr[..., t, :] = np.argmax(scores, axis=-2)
        dp = np.max(scores, axis=-2) + log_emit[..., t, :]
    path = np.empty(log_emit.shape[:-1], dtype=np.int64)
    path[..., -1] = np.argmax(dp, axis=-1)
    for t in range(t_len - 2, -1, -1):
        path[..., t] = np.take_along_axis(
            ptr[..., t + 1, :], path[..., t + 1, None], axis=-1
        )[..., 0]
    return path


def compare_generative_se_hallucination(
    snr_db_list: Sequence[float] = (-10.0, -5.0, 0.0, 5.0, 10.0),
    n_utterances: int = 80,
    seq_len: int = 16,
    seed: int = 1405,
) -> dict:
    """[Mechanistic Toy] Discriminative Masking vs. Discrete SELM vs. Continuous LLaSE-G1/UniPASE.

    Anchors: Chapter 15 §15.2.3 (low-SNR phonetic hallucination cliff below -5 dB).
    Exposes why hard discrete noisy tokenization + strong LM prior produces crisp on-manifold
    audio yet hallucinates rare tokens, whereas continuous Gaussian evidence suppresses errors.
    """
    if n_utterances < 1 or seq_len < 1:
        raise ValueError("n_utterances and seq_len must be >= 1")
    rng = np.random.default_rng(seed)
    vocab = 8
    # 8 clean phonetic prototypes on unit hypersphere in R^4: shape (V=8, D=4)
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
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)  # (V, D)

    # Structured phonetic Markov LM transition matrix (V, V)
    trans = np.full((vocab, vocab), 0.02, dtype=np.float64)
    for k in range(vocab):
        trans[k, k] = 0.26
        trans[k, (k + 1) % vocab] = 0.56
        trans[k, (k + 2) % vocab] = 0.06
    trans /= trans.sum(axis=1, keepdims=True)
    log_trans = np.log(trans)                                     # (V, V)
    log_init = np.full(vocab, -math.log(vocab), dtype=np.float64)  # (V,)

    # True utterances (U, T) mix typical LM transitions and rare informative jumps (proper nouns/digits)
    true_seqs = np.zeros((n_utterances, seq_len), dtype=np.int64)  # (U, T)
    for u in range(n_utterances):
        state = int(rng.integers(0, vocab))
        true_seqs[u, 0] = state
        for t in range(1, seq_len):
            state = int(rng.integers(0, vocab)) if rng.random() < 0.35 else int(rng.choice(vocab, p=trans[state]))
            true_seqs[u, t] = state

    results = []
    for snr_db in snr_db_list:
        snr_lin = 10.0 ** (snr_db / 10.0)
        sigma = math.sqrt(1.0 / (4.0 * snr_lin))

        disc_off_manifold_mse_list = []
        disc_recon_mse_list = []
        selm_recon_mse_list = []
        hybrid_recon_mse_list = []
        disc_err = selm_err = selm_halluc = hybrid_err = hybrid_halluc = 0
        total_toks = n_utterances * seq_len
        # Why: max(..., 1) prevents ZeroDivisionError when seq_len == 1.
        denom_transitions = max(n_utterances * (seq_len - 1), 1)
        feat_dim = prototypes.shape[1]

        p_stay = max(0.18, min(0.95, 1.0 / (1.0 + 1.8 * sigma)))
        p_other = (1.0 - p_stay) / (vocab - 1)
        log_conf = np.full((vocab, vocab), math.log(p_other), dtype=np.float64)  # (V, V)
        np.fill_diagonal(log_conf, math.log(p_stay))

        # Batch only independent utterances. Bound temporary memory and draw
        # noise in the same utterance/frame/feature order as the scalar version.
        for start in range(0, n_utterances, 64):
            y_true = true_seqs[start : start + 64]  # (B, T)
            clean_feat = prototypes[y_true]  # (B, T, D)
            noisy_feat = clean_feat + rng.normal(0.0, sigma, size=clean_feat.shape)

            # 1. Discriminative MMSE shrinkage (Wiener-like).
            disc_feat = (snr_lin / (snr_lin + 1.0)) * noisy_feat
            disc_recon_mse_list.extend(np.mean((disc_feat - clean_feat) ** 2, axis=(1, 2)))
            dists_disc = np.sum((disc_feat[..., None, :] - prototypes) ** 2, axis=-1)
            disc_off_manifold_mse_list.extend(np.mean(np.min(dists_disc, axis=-1) / feat_dim, axis=1))
            disc_err += int(np.count_nonzero(np.argmin(dists_disc, axis=-1) != y_true))

            # 2. Hard token evidence discards the acoustic margin.
            dists_noisy = np.sum((noisy_feat[..., None, :] - prototypes) ** 2, axis=-1)
            y_hard_in = np.argmin(dists_noisy, axis=-1)
            y_selm = _viterbi_decode(log_conf[y_hard_in], 1.35 * log_trans, log_init)
            selm_err += int(np.count_nonzero(y_selm != y_true))
            selm_recon_mse_list.extend(np.mean((prototypes[y_selm] - clean_feat) ** 2, axis=(1, 2)))

            # 3. Continuous evidence retains the Gaussian log-likelihood.
            log_emit_cont = -dists_noisy / (2.0 * (sigma ** 2))
            y_hybrid = _viterbi_decode(log_emit_cont, 0.45 * log_trans, log_init)
            hybrid_err += int(np.count_nonzero(y_hybrid != y_true))
            hybrid_recon_mse_list.extend(np.mean((prototypes[y_hybrid] - clean_feat) ** 2, axis=(1, 2)))

            def count_hallucinations(decoded):
                current = decoded[:, 1:]
                return int(np.count_nonzero(
                    (current != y_true[:, 1:])
                    & (current == (decoded[:, :-1] + 1) % vocab)
                    & (current != y_hard_in[:, 1:])
                ))

            selm_halluc += count_hallucinations(y_selm)
            hybrid_halluc += count_hallucinations(y_hybrid)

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
    """[Exact Algorithm] Million-hour corpus restoration budget (Miipher-2, 2505.04457, §15.2.2)."""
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
