"""Chapter 2 runnable zero-GPU experiments E02-01 through E02-16.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch02.chapter02_experiments
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    conv1d_receptive_field,
    istft_1d,
    log_mel_spectrogram,
    stft_1d,
)
from codes.chapters.ch02.core.receptive_field import (
    analyze_conv1d_chain,
    analyze_conv2d_chain,
    build_standard_frontend_profiles,
    mel_rf_to_waveform_samples,
)
from codes.chapters.ch02.core.ssl_kmeans_projector import (
    cif_adapter,
    cluster_purity,
    compare_adapter_costs,
    frame_stack_mlp_adapter,
    gated_cross_attention_adapter,
    hubert_masked_ce_loss,
    kmeans_fit_deterministic,
    strided_conv1d_adapter,
    wav2vec2_infonce_loss,
    window_qformer_adapter,
)
from codes.chapters.ch02.core.stft_mel import (
    compare_htk_slaney,
    dct_ii_matrix,
    estimate_f0_autocorr,
    extract_mfcc,
    frame_rms_energy,
    mel_inversion_probe,
    offdiag_cov_ratio,
)


def _toy_voiced_signal(fs: int = 16000, n_frames: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Fast deterministic 0.815 s voiced vowel trajectory with known ground-truth f0(t)."""
    n = 400 + (n_frames - 1) * 160
    t = np.arange(n, dtype=np.float64) / fs
    f0 = 150.0 + 25.0 * np.sin(2.0 * np.pi * 1.2 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / fs
    vowels = [
        [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)],
        [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)],
        [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)],
        [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)],
    ]
    seg = np.minimum((t / (n / fs) * 4.0).astype(int), 3)
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 20):
        freq_h = h * f0
        env = np.zeros(n, dtype=np.float64)
        for fi in range(3):
            fc = np.array([vowels[s][fi][0] for s in seg])
            bw = np.array([vowels[s][fi][1] for s in seg])
            env += 1.0 / (1.0 + ((freq_h - fc) / bw) ** 2)
        sig += (env / (h ** 0.7)) * np.sin(h * phase)
    sig /= np.max(np.abs(sig)) + 1e-12
    return 0.7 * sig, f0


def run_all_experiments() -> dict[str, dict]:
    """Execute E02-01..E02-16 deterministically on CPU and return numerical summaries."""
    out: dict[str, dict] = {}
    sig, f0_true = _toy_voiced_signal(fs=16000, n_frames=80)

    # E02-01: HTK vs Slaney 80-Mel filterbank comparison & white-noise tilt
    cmp = compare_htk_slaney(sample_rate=16000, n_fft=512, n_mels=80, f_min=0.0, f_max=8000.0)
    out["E02-01"] = {
        "htk_1khz_mel": round(cmp["htk_1khz_mel"], 3),
        "slaney_1khz_mel": round(cmp["slaney_1khz_mel"], 3),
        "htk_below_1khz": cmp["htk_below_1khz"],
        "slaney_below_1khz": cmp["slaney_below_1khz"],
        "htk_white_hi_lo_ratio": round(cmp["htk_white_noise_hi_lo_ratio"], 3),
        "slaney_white_hi_lo_ratio": round(cmp["slaney_white_noise_hi_lo_ratio"], 3),
    }

    # E02-02: STFT COLA exact reconstruction & time-frequency resolution grid
    spec = stft_1d(sig, n_fft=400, hop_length=160)
    rec = istft_1d(spec, hop_length=160, length=sig.size)
    cola_err = float(np.max(np.abs(sig[400:-400] - rec[400:-400])))
    out["E02-02"] = {
        "spec_shape": list(spec.shape),
        "interior_cola_err": cola_err,
        "df_256_hz": round(16000.0 / 256, 2),
        "df_512_hz": round(16000.0 / 512, 2),
        "df_1024_hz": round(16000.0 / 1024, 2),
    }

    # E02-03: Orthonormal DCT-II & 39D MFCC decorrelation vs 40-bin Log-Mel
    c_mat = dct_ii_matrix(40, 40)
    ortho_err = float(np.max(np.abs(c_mat @ c_mat.T - np.eye(40))))
    lmel = log_mel_spectrogram(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40)
    cep40 = c_mat @ lmel
    mfcc39 = extract_mfcc(sig, sample_rate=16000, n_fft=400, hop_length=160, n_mels=40, n_mfcc=13, include_deltas=True)
    off_mel = offdiag_cov_ratio(lmel)
    off_dct = offdiag_cov_ratio(cep40)
    out["E02-03"] = {
        "dct_ortho_err": ortho_err,
        "mfcc39_shape": list(mfcc39.shape),
        "mel_offdiag_cov_ratio": round(off_mel, 4),
        "dct40_offdiag_cov_ratio": round(off_dct, 4),
    }

    # E02-04: Frame energy, autocorrelation f0 pitch MAE, and 40-bin vs 8-bin Mel inversion LSD
    rms, rms_db = frame_rms_energy(sig, win_length=400, hop_length=160)
    f0_est, voiced, _ = estimate_f0_autocorr(sig, sample_rate=16000, win_length=512, hop_length=160)
    centers = np.arange(f0_est.size) * 160 + 256
    f0_ref = f0_true[centers]
    f0_mae = float(np.mean(np.abs(f0_est[voiced] - f0_ref[voiced])))
    inv40 = mel_inversion_probe(sig, n_mels=40, n_iter=16, seed=2026)
    inv8 = mel_inversion_probe(sig, n_mels=8, n_iter=16, seed=2026)
    out["E02-04"] = {
        "mean_rms_db": round(float(np.mean(rms_db)), 2),
        "voiced_ratio": round(float(np.mean(voiced)), 3),
        "f0_mae_hz": round(f0_mae, 3),
        "mel40_lsd_db": round(inv40["lsd_db"], 3),
        "mel8_lsd_db": round(inv8["lsd_db"], 3),
    }

    # E02-05: wav2vec 2.0 / HuBERT 7-layer CNN receptive field verification
    w2v_layers = [(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)]
    w2v_an = analyze_conv1d_chain(w2v_layers, mode="valid")
    ch00_s, ch00_rf = conv1d_receptive_field(w2v_layers)
    out["E02-05"] = {
        "stride_samples": w2v_an.cum_stride,
        "rf_samples": w2v_an.receptive_field,
        "frame_rate_hz": round(16000.0 / w2v_an.cum_stride, 2),
        "overlap_ms": round((w2v_an.receptive_field - w2v_an.cum_stride) / 16.0, 2),
        "matches_ch00": (w2v_an.cum_stride == ch00_s and w2v_an.receptive_field == ch00_rf),
    }

    # E02-06: Whisper Encoder vs SenseVoice LFR (lfr_m=7, lfr_n=6)
    profiles = build_standard_frontend_profiles()
    wh = profiles["whisper"]
    sv = profiles["sensevoice_lfr"]
    out["E02-06"] = {
        "whisper_hz": wh.frame_rate_hz,
        "whisper_rf_ms": wh.rf_waveform_ms,
        "sensevoice_hz": round(sv.frame_rate_hz, 4),
        "sensevoice_hop_ms": sv.frame_hop_ms,
        "sensevoice_rf_ms": sv.rf_waveform_ms,
        "sensevoice_lfr_dim": 7 * 80,
    }

    # E02-07: Qwen3-Omni AuT (3x Conv2D 8x) vs Voxtral Realtime Causal (50 Hz + p=4)
    aut_t, aut_f = analyze_conv2d_chain([((3, 3), (2, 2), (1, 1))] * 3, mode="centered")
    aut = profiles["qwen3_omni_aut"]
    vox = profiles["voxtral_realtime"]
    out["E02-07"] = {
        "aut_hz": aut.frame_rate_hz,
        "aut_rf_mel_t": aut_t.receptive_field,
        "aut_rf_mel_f": aut_f.receptive_field,
        "aut_rf_wav_ms": aut.rf_waveform_ms,
        "voxtral_hz": vox.frame_rate_hz,
        "voxtral_rf_wav_ms": vox.rf_waveform_ms,
        "voxtral_lookahead_ms": vox.conv_lookahead_ms,
    }

    # E02-08: Causal vs Centered lookahead intervals & naive 50 Hz vs 12.5 Hz spectral distortion
    c_causal = analyze_conv1d_chain([(3, 2, 1), (3, 2, 1), (3, 2, 1)], mode="causal")
    c_center = analyze_conv1d_chain([(3, 2, 1), (3, 2, 1), (3, 2, 1)], mode="centered")
    mag = np.abs(spec)
    n8 = (mag.shape[1] // 8) * 8
    mag_c = mag[:, :n8]
    mag_50 = np.repeat(mag_c.reshape(mag.shape[0], -1, 2).mean(axis=2), 2, axis=1)
    mag_12 = np.repeat(mag_c.reshape(mag.shape[0], -1, 8).mean(axis=2), 8, axis=1)
    err_50 = float(np.linalg.norm(mag_c - mag_50) / np.linalg.norm(mag_c))
    err_12 = float(np.linalg.norm(mag_c - mag_12) / np.linalg.norm(mag_c))
    out["E02-08"] = {
        "causal_interval_t2": list(c_causal.input_interval(2)),
        "centered_interval_t2": list(c_center.input_interval(2)),
        "causal_lookahead_frames": c_causal.right_lookahead,
        "centered_lookahead_frames": c_center.right_lookahead,
        "rel_mag_err_50hz": round(err_50, 4),
        "rel_mag_err_12hz": round(err_12, 4),
    }

    # E02-09: Deterministic k-means monotonic inertia & 4-vowel purity
    x_km = lmel.T  # (80, 40)
    true_vowel = np.repeat(np.arange(4), x_km.shape[0] // 4)
    km = kmeans_fit_deterministic(x_km, k=4, n_iters=25, seed=2026)
    hist = km["inertia_history"]
    monotone = all(hist[i + 1] <= hist[i] + 1e-9 for i in range(len(hist) - 1))
    purity = cluster_purity(km["assignments"], true_vowel)
    out["E02-09"] = {
        "n_steps": len(hist),
        "inertia_start": round(hist[0], 2),
        "inertia_end": round(hist[-1], 2),
        "monotone_nonincreasing": monotone,
        "vowel_purity": round(purity, 4),
    }

    # E02-10: wav2vec 2.0 masked contrastive InfoNCE & orthogonal degenerate limit
    ctx = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    pos = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    neg = np.array([
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    ])
    loss_aligned, _ = wav2vec2_infonce_loss(ctx, pos, neg, temperature=0.1)
    # Orthogonal context to both positive and negatives -> exact ln(1 + K_neg) = ln(4)
    ctx_orth = np.array([[0.0, 0.0, 0.0, 1.0]])
    pos_orth = np.array([[1.0, 0.0, 0.0, 0.0]])
    neg_orth = np.array([[[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]]])
    loss_orth, _ = wav2vec2_infonce_loss(ctx_orth, pos_orth, neg_orth, temperature=0.1)
    out["E02-10"] = {
        "aligned_loss_k01": round(loss_aligned, 6),
        "orth_loss": round(loss_orth, 6),
        "exact_ln4": round(math.log(4.0), 6),
        "limit_err": abs(loss_orth - math.log(4.0)),
    }

    # E02-11: HuBERT masked CE & synthetic 3-layer acoustic->phoneme purity hierarchy
    rng = np.random.default_rng(2026)
    n_tok = 64
    phoneme_ids = np.repeat(np.arange(4), n_tok // 4)
    speaker_ids = np.tile(np.arange(4), n_tok // 4)
    ph_proto = np.eye(4)[phoneme_ids]
    sp_proto = np.eye(4)[speaker_ids]
    noise = 0.15 * rng.standard_normal((n_tok, 4))
    layer_early = 0.85 * sp_proto + 0.15 * ph_proto + noise
    layer_mid = 0.15 * sp_proto + 0.85 * ph_proto + noise
    layer_top = 0.35 * sp_proto + 0.65 * ph_proto + 0.25 * rng.standard_normal((n_tok, 4))
    p_early = cluster_purity(kmeans_fit_deterministic(layer_early, 4, seed=7)["assignments"], phoneme_ids)
    p_mid = cluster_purity(kmeans_fit_deterministic(layer_mid, 4, seed=7)["assignments"], phoneme_ids)
    p_top = cluster_purity(kmeans_fit_deterministic(layer_top, 4, seed=7)["assignments"], phoneme_ids)
    s_early = cluster_purity(kmeans_fit_deterministic(layer_early, 4, seed=7)["assignments"], speaker_ids)
    s_mid = cluster_purity(kmeans_fit_deterministic(layer_mid, 4, seed=7)["assignments"], speaker_ids)
    hub_loss = hubert_masked_ce_loss(
        context=layer_mid,
        proj_w=np.eye(4),
        codebook=np.eye(4),
        target_clusters=phoneme_ids,
        mask=(np.arange(n_tok) % 2 == 0),
        temperature=0.1,
    )
    out["E02-11"] = {
        "hubert_masked_ce": round(hub_loss, 5),
        "phoneme_purity_early_mid_top": [round(p_early, 4), round(p_mid, 4), round(p_top, 4)],
        "speaker_purity_early_mid": [round(s_early, 4), round(s_mid, 4)],
    }

    # E02-12: Adapter 1 (Frame-Stack MLP) & Adapter 2 (Strided Conv1D causality test)
    h_in = rng.standard_normal((2, 100, 16))
    w1 = rng.standard_normal((4 * 16, 32)) * 0.1
    b1 = np.zeros(32)
    w2 = rng.standard_normal((32, 24)) * 0.1
    b2 = np.zeros(24)
    z_mlp = frame_stack_mlp_adapter(h_in, stack_factor=4, w1=w1, b1=b1, w2=w2, b2=b2)

    w_conv = rng.standard_normal((24, 16, 5)) * 0.1
    b_conv = np.zeros(24)
    z_causal_a = strided_conv1d_adapter(h_in, w_conv, b_conv, stride=4, causal=True)
    h_pert = h_in.copy()
    h_pert[:, 41:, :] += 10.0  # Perturb strictly after input index 40 (out step 10 uses <= 40)
    z_causal_b = strided_conv1d_adapter(h_pert, w_conv, b_conv, stride=4, causal=True)
    causal_leak = float(np.max(np.abs(z_causal_a[:, :11, :] - z_causal_b[:, :11, :])))
    out["E02-12"] = {
        "mlp_out_shape": list(z_mlp.shape),
        "conv_out_shape": list(z_causal_a.shape),
        "causal_future_leak": causal_leak,
    }

    # E02-13: Adapter 3 (Window Q-Former SALMONN style: W=17, Nq=1)
    h_qf = rng.standard_normal((1, 102, 16))
    q_bank = rng.standard_normal((1, 12)) * 0.2
    wk = rng.standard_normal((16, 12)) * 0.2
    wv = rng.standard_normal((16, 12)) * 0.2
    wo = rng.standard_normal((12, 24)) * 0.2
    z_qf, qf_w = window_qformer_adapter(h_qf, q_bank, wk, wv, wo, window_size=17)
    out["E02-13"] = {
        "input_frames": 102,
        "output_shape": list(z_qf.shape),
        "compression_ratio": round(102 / z_qf.shape[1], 2),
        "attn_sum_w0": round(float(np.sum(qf_w[0])), 6),
    }

    # E02-14: Adapter 4 (CIF / C-Former silence skipping & exact weight conservation)
    h_cif = np.arange(1, 11, dtype=np.float64)[:, None] * np.ones((1, 4))
    # Frames 0-2: silence (0.05 each); frames 3-5: word 1 (0.4, 0.5, 0.3); frames 6-7: silence (0.05); frames 8-9: word 2 (0.6, 0.7)
    alphas = np.array([0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70])
    cif_res = cif_adapter(h_cif, w_proj=np.eye(4), alphas=alphas, beta=1.0)
    conserved = len(cif_res["fire_indices"]) * 1.0 + cif_res["residual_weight"]
    out["E02-14"] = {
        "total_alpha": round(cif_res["total_alpha"], 4),
        "num_emitted": len(cif_res["fire_indices"]),
        "fire_indices": cif_res["fire_indices"],
        "residual_weight": round(cif_res["residual_weight"], 4),
        "conservation_err": abs(conserved - cif_res["total_alpha"]),
    }

    # E02-15: Adapter 5 (Gated Cross-Attention XATTN-Dense zero-init identity & active injection)
    x_txt = rng.standard_normal((1, 8, 16))
    z_aud = rng.standard_normal((1, 25, 16))
    wq = rng.standard_normal((16, 16)) * 0.2
    wk_g = rng.standard_normal((16, 16)) * 0.2
    wv_g = rng.standard_normal((16, 16)) * 0.2
    wo_g = rng.standard_normal((16, 16)) * 0.2
    y_zero, _ = gated_cross_attention_adapter(x_txt, z_aud, wq, wk_g, wv_g, wo_g, gate_gamma=0.0)
    y_open, w_open = gated_cross_attention_adapter(x_txt, z_aud, wq, wk_g, wv_g, wo_g, gate_gamma=0.8)
    out["E02-15"] = {
        "zero_gate_diff": float(np.max(np.abs(y_zero - x_txt))),
        "open_gate_diff": round(float(np.max(np.abs(y_open - x_txt))), 5),
        "attn_shape": list(w_open.shape),
    }

    # E02-16: Chapter 2 Capstone — 10-minute (600 s) audio across all 5 adapters
    cost_rows = compare_adapter_costs(duration_s=600.0, encoder_hz=50.0, text_tokens=128)
    raw_pairs = cost_rows[0]["attn_pairs"]
    mlp12_pairs = cost_rows[1]["attn_pairs"]
    xattn_pairs = cost_rows[-1]["attn_pairs"]
    out["E02-16"] = {
        "raw_50hz_tokens": cost_rows[0]["audio_tokens"],
        "mlp_12hz_tokens": cost_rows[1]["audio_tokens"],
        "qformer_tokens": cost_rows[4]["audio_tokens"],
        "mlp12_vs_raw_attn_reduction": round(raw_pairs / mlp12_pairs, 2),
        "xattn_vs_raw_attn_reduction": round(raw_pairs / xattn_pairs, 1),
        "mlp12_kv_mib": cost_rows[1]["self_kv_mib"],
        "xattn_self_kv_mib": cost_rows[-1]["self_kv_mib"],
    }

    return out


def main() -> int:
    results = run_all_experiments()
    print("=== 第 2 章 16 道零 GPU 实验与练习（E02-01 ～ E02-16）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
