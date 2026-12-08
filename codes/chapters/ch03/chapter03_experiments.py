"""Chapter 3 runnable zero-GPU experiments E03-01 through E03-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch03.chapter03_experiments
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch00.core.math_foundations import conv1d_receptive_field
from codes.chapters.ch03.core.vocoder_gan_flow import (
    boundary_click_metric,
    causal_conv1d_stack_stream,
    complementary_hann_fade,
    feature_matching_loss,
    gan_hinge_discriminator_loss,
    gan_hinge_generator_loss,
    istft_streaming_tail_samples,
    multi_resolution_stft_loss,
    snake_activation,
    stitch_chunks_hard_cut,
    stitch_chunks_ola_crossfade,
    streaming_latency_budget_ms,
    transposed_conv1d_overlap_profile,
    upsampling_chain_product,
)
from codes.chapters.ch03.core.vq_rvq_fsq import (
    bsq_encode_decode,
    codec_bitrate_bps,
    codebook_utilization_and_perplexity,
    ema_codebook_update,
    fsq_encode_decode,
    fsq_indices_to_codes,
    l2_normalized_vq,
    lfq_encode_decode,
    rotation_trick_forward_backward,
    rvq_encode_decode,
    simvq_forward_backward,
    split_rvq_encode_decode,
    swap_time_codebook_axes,
    vq_nearest_neighbors,
    vq_ste_forward_backward,
    wavlm_cosine_distillation_loss,
)


def _fit_kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 10) -> np.ndarray:
    idx = rng.choice(x.shape[0], size=k, replace=False)
    centers = x[idx].copy()
    for _ in range(iters):
        assign, _ = vq_nearest_neighbors(x, centers)
        for c in range(k):
            members = x[assign == c]
            if members.size > 0:
                centers[c] = np.mean(members, axis=0)
    return centers


def run_all_experiments() -> dict[str, dict]:
    """Run E03-01..E03-18 deterministically on CPU (< 0.5 s total)."""
    out: dict[str, dict] = {}
    rng = np.random.default_rng(202603)

    # E03-01: Multi-Resolution STFT loss sensitivity (identical vs phase-shifted vs distorted)
    fs = 16000
    t_arr = np.arange(2048, dtype=np.float64) / fs
    y_clean = 0.6 * np.sin(2.0 * np.pi * 220.0 * t_arr) + 0.3 * np.sin(2.0 * np.pi * 880.0 * t_arr)
    y_phase = 0.6 * np.sin(2.0 * np.pi * 220.0 * t_arr + 0.8) + 0.3 * np.sin(2.0 * np.pi * 880.0 * t_arr - 1.1)
    y_env = 0.6 * np.sin(2.0 * np.pi * 220.0 * t_arr) + 0.12 * np.sin(2.0 * np.pi * 1200.0 * t_arr)
    loss_same = multi_resolution_stft_loss(y_clean, y_clean)
    loss_phase = multi_resolution_stft_loss(y_clean, y_phase)
    loss_env = multi_resolution_stft_loss(y_clean, y_env)
    out["E03-01"] = {
        "identical_total": round(float(loss_same["total_loss"]), 8),
        "phase_shift_sc": round(float(loss_phase["sc_loss"]), 4),
        "phase_shift_total": round(float(loss_phase["total_loss"]), 4),
        "envelope_shift_sc": round(float(loss_env["sc_loss"]), 4),
        "envelope_shift_total": round(float(loss_env["total_loss"]), 4),
    }

    # E03-02: GAN Hinge (discriminator margin + codec generator hinge) & Feature Matching
    d_real = np.array([1.2, 0.8, 0.5, 1.5])
    d_fake_bad = np.array([-0.9, -0.4, -1.3, -0.2])
    d_fake_good = np.array([0.8, 0.9, 1.1, 0.7])
    fm_real = [np.array([[1.0, -2.0], [0.5, 1.5]]), np.array([[0.8, 0.2]])]
    fm_fake = [np.array([[0.9, -1.8], [0.6, 1.4]]), np.array([[0.7, 0.3]])]
    out["E03-02"] = {
        "d_loss_weak_g": round(gan_hinge_discriminator_loss(d_real, d_fake_bad), 6),
        "g_loss_weak_codec_hinge": round(gan_hinge_generator_loss(d_fake_bad, variant="codec_hinge"), 6),
        "g_loss_strong_codec_hinge": round(gan_hinge_generator_loss(d_fake_good, variant="codec_hinge"), 6),
        "fm_loss_norm": round(feature_matching_loss(fm_real, fm_fake, normalize=True), 6),
    }

    # E03-03: VQ-VAE STE forward equality & analytical vs numerical commitment gradient
    ze_toy = np.array([[1.2, -0.7], [-0.8, 0.9]])
    cb_toy = np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]])
    g_out = np.array([[0.5, -0.25], [0.1, 0.4]])
    vq_res = vq_ste_forward_backward(ze_toy, cb_toy, g_out, beta=0.25)
    # Finite-difference check on commitment loss w.r.t. z_e[0, 0]
    eps_fd = 1e-6
    ze_p = ze_toy.copy(); ze_p[0, 0] += eps_fd
    ze_m = ze_toy.copy(); ze_m[0, 0] -= eps_fd
    fd_grad = (
        float(vq_ste_forward_backward(ze_p, cb_toy, g_out, beta=0.25)["loss_commitment"])
        - float(vq_ste_forward_backward(ze_m, cb_toy, g_out, beta=0.25)["loss_commitment"])
    ) / (2.0 * eps_fd)
    out["E03-03"] = {
        "indices": vq_res["indices"].tolist(),
        "forward_ste_diff": float(np.max(np.abs(vq_res["z_q_ste"] - vq_res["z_q"]))),
        "loss_codebook": round(float(vq_res["loss_codebook"]), 6),
        "commit_grad_err": abs(float(vq_res["grad_z_e_commit"][0, 0]) - fd_grad),
    }

    # E03-04: Codebook collapse under drift vs EMA + dead-code expiration reset
    vocab = 32
    dim = 4
    cb_init = rng.standard_normal((vocab, dim)) * 0.4
    cb_init[4:] += 6.0  # Simulate 28 poorly initialized codes outside data manifold
    data_drift = rng.standard_normal((160, dim)) * 0.5
    idx_vanilla, _ = vq_nearest_neighbors(data_drift, cb_init)
    stat_before = codebook_utilization_and_perplexity(idx_vanilla, vocab)
    ema_cnt = np.zeros(vocab, dtype=np.float64)
    ema_sum = cb_init.copy() * 1e-3
    cb_ema = cb_init.copy()
    total_resets = 0
    for step in range(4):
        idx_cur, _ = vq_nearest_neighbors(data_drift, cb_ema)
        upd = ema_codebook_update(
            data_drift, idx_cur, ema_cnt, ema_sum, decay=0.8, dead_threshold=1.5, rng=rng
        )
        cb_ema = upd["codebook"]
        ema_cnt = upd["ema_count"]
        ema_sum = upd["ema_sum"]
        total_resets += int(upd["n_reset"])
    idx_after, _ = vq_nearest_neighbors(data_drift, cb_ema)
    stat_after = codebook_utilization_and_perplexity(idx_after, vocab)
    out["E03-04"] = {
        "util_before": round(stat_before["utilization"], 4),
        "ppl_before": round(stat_before["perplexity"], 3),
        "util_after": round(stat_after["utilization"], 4),
        "ppl_after": round(stat_after["perplexity"], 3),
        "total_resets": total_resets,
    }

    # E03-05: SimVQ linear reparameterization C_eff = C @ W (global update when only 1 code fires)
    basis_c = rng.standard_normal((16, 4))
    proj_w = np.eye(4, dtype=np.float64)
    z_single = basis_c[0:1] + np.array([[0.25, -0.15, 0.10, -0.20]])
    sim_res = simvq_forward_backward(z_single, basis_c, proj_w, np.ones_like(z_single), beta=0.25)
    direct_nonzero = int(np.sum(np.linalg.norm(sim_res["grad_c_eff_direct"], axis=1) > 1e-12))
    w_updated = proj_w - 0.5 * sim_res["grad_w"]
    c_eff_delta = np.linalg.norm((basis_c @ w_updated) - sim_res["c_eff"], axis=1)
    coupled_moved = int(np.sum(c_eff_delta > 1e-12))
    out["E03-05"] = {
        "direct_vq_updated_codes": direct_nonzero,
        "simvq_coupled_moved_codes": coupled_moved,
        "vocab_size": 16,
    }

    # E03-06: Rotation Trick (Fifty et al., ICLR 2025) exact orthogonality & forward equivalence
    ze_rot = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, -0.5]])
    zq_rot = np.array([[0.0, 1.5, 0.0], [-0.5, 1.2, 0.8]])
    g_rot = np.array([[1.0, 0.0, 0.0], [0.3, -0.7, 0.2]])
    rot_res = rotation_trick_forward_backward(ze_rot, zq_rot, g_rot)
    r0 = rot_res["rotations"][0]
    ortho_err = float(np.max(np.abs(r0.T @ r0 - np.eye(3))))
    fwd_err = float(np.max(np.abs(rot_res["z_q_rot"] - zq_rot)))
    out["E03-06"] = {
        "ortho_err": ortho_err,
        "forward_err": fwd_err,
        "scale_frame0": round(float(rot_res["scales"][0]), 6),
        "grad_frame0": [round(float(v), 6) for v in rot_res["grad_z_e"][0]],
    }

    # E03-07: Factorized L2-normalized VQ (DAC) unit-sphere identity & scale invariance
    z_l2 = rng.standard_normal((24, 16))
    w_in = rng.standard_normal((16, 8)) / math.sqrt(16)
    cb_l2 = rng.standard_normal((32, 8))
    res_1x = l2_normalized_vq(z_l2, cb_l2, w_in=w_in)
    res_5x = l2_normalized_vq(5.0 * z_l2, cb_l2, w_in=w_in)
    euclid_check = np.sum((res_1x["u_hat"][:, None, :] - res_1x["cb_hat"][None, :, :]) ** 2, axis=-1)
    sphere_err = float(np.max(np.abs(euclid_check - res_1x["sq_dists"])))
    out["E03-07"] = {
        "sphere_identity_err": sphere_err,
        "scale_invariant_match": bool(np.array_equal(res_1x["indices"], res_5x["indices"])),
    }

    # E03-08: Multi-stage RVQ residual energy decay & quantizer dropout (Q=1, 2, 4, 8)
    z_rvq = rng.standard_normal((128, 8))
    rvq_cbs = []
    rem = z_rvq.copy()
    for _ in range(8):
        cb_q = _fit_kmeans(rem, k=8, rng=rng, iters=8)
        rvq_cbs.append(cb_q)
        _, q_vec = vq_nearest_neighbors(rem, cb_q)
        rem = rem - q_vec
    rvq_full = rvq_encode_decode(z_rvq, rvq_cbs, active_quantizers=8)
    rvq_q4 = rvq_encode_decode(z_rvq, rvq_cbs, active_quantizers=4)
    tokens_qt = swap_time_codebook_axes(rvq_full["indices"])
    out["E03-08"] = {
        "snr_q1_q2_q4_q8_db": [
            round(rvq_full["stage_snr_db"][q - 1], 3) for q in (1, 2, 4, 8)
        ],
        "truncation_q4_matches_full_stage4": abs(rvq_q4["stage_mse"][-1] - rvq_full["stage_mse"][3]) < 1e-12,
        "swapped_shape_qt": list(tokens_qt.shape),
    }

    # E03-09: Implicit quantizers FSQ (S3 / X-Codec2 / NeuCodec / Stable), LFQ & BSQ error bound
    s3_levels = [3] * 8
    xcodec2_levels = [4] * 8
    neucodec_levels = [4] * 8
    z_fsq_neu = rng.standard_normal((32, 8)) * 1.4
    fsq_neu = fsq_encode_decode(z_fsq_neu, neucodec_levels)
    roundtrip_err = float(
        np.max(np.abs(fsq_indices_to_codes(fsq_neu["token_ids"], neucodec_levels) - fsq_neu["codes"]))
    )
    bsq_res = bsq_encode_decode(rng.standard_normal((64, 13)))
    lfq_uniform = lfq_encode_decode(rng.standard_normal((64, 6)) * 2.0, gamma=1.0)
    lfq_collapsed = lfq_encode_decode(np.ones((64, 6)) * 2.0, gamma=1.0)
    out["E03-09"] = {
        "s3_vocab": int(np.prod(s3_levels)),
        "xcodec2_vocab": int(np.prod(xcodec2_levels)),
        "neucodec_levels": neucodec_levels,
        "neucodec_vocab": int(fsq_neu["vocab_size"]),
        "neucodec_bits_per_frame": round(math.log2(int(fsq_neu["vocab_size"])), 2),
        "neucodec_bps_50hz": round(codec_bitrate_bps(50.0, [int(fsq_neu["vocab_size"])]), 2),
        "fsq_roundtrip_err": roundtrip_err,
        "bsq_d13_max_sq_err": round(float(bsq_res["max_sq_error"]), 6),
        "bsq_d13_bound": round(float(bsq_res["theoretical_bound"]), 6),
        "lfq_uniform_lt_collapsed": bool(lfq_uniform["entropy_loss"] < lfq_collapsed["entropy_loss"]),
    }

    # E03-10: Mimi stride chain & Split-RVQ semantic-acoustic decoupling + WavLM distillation
    mimi_chain = [(8, 4, 1), (10, 5, 1), (12, 6, 1), (16, 8, 1), (4, 2, 1)]
    mimi_stride, mimi_rf = conv1d_receptive_field(mimi_chain)
    # Toy latent with orthogonal semantic (dims 0..3) and acoustic (dims 4..7) subspaces
    z_mimi = rng.standard_normal((64, 8))
    w_in_sem = np.vstack([np.eye(4), np.zeros((4, 4))])
    w_out_sem = np.hstack([np.eye(4), np.zeros((4, 4))])
    w_in_ac = np.vstack([np.zeros((4, 4)), np.eye(4)])
    w_out_ac = np.hstack([np.zeros((4, 4)), np.eye(4)])
    sem_cb = _fit_kmeans(z_mimi[:, :4], k=8, rng=rng, iters=8)
    ac_cbs = []
    ac_rem = z_mimi[:, 4:].copy()
    for _ in range(3):
        c = _fit_kmeans(ac_rem, k=8, rng=rng, iters=8)
        ac_cbs.append(c)
        _, qv = vq_nearest_neighbors(ac_rem, c)
        ac_rem = ac_rem - qv
    split_res = split_rvq_encode_decode(
        z_mimi, w_in_sem, w_out_sem, sem_cb, w_in_ac, w_out_ac, ac_cbs
    )
    # Compare with WavLM-L6 cosine distillation loss
    proj_p = np.vstack([np.eye(4), np.zeros((4, 4))])
    wavlm_tgt = z_mimi[:, :4]
    distill_loss = wavlm_cosine_distillation_loss(split_res["z_sem_hat"], proj_p, wavlm_tgt)
    out["E03-10"] = {
        "mimi_stride": mimi_stride,
        "mimi_hz": 24000.0 / mimi_stride,
        "mimi_rf_samples": mimi_rf,
        "split_rvq_mse": round(float(split_res["recon_mse"]), 6),
        "wavlm_cosine_distill_loss": round(distill_loss, 6),
    }

    # E03-11: Mimi 3-bitrate evaluation trap & multi-codec bitrate arithmetic
    out["E03-11"] = {
        "mimi_6cb_kbps": round(codec_bitrate_bps(12.5, [2048] * 6) / 1000.0, 4),
        "mimi_8cb_kbps": round(codec_bitrate_bps(12.5, [2048] * 8) / 1000.0, 4),
        "mimi_16cb_kbps": round(codec_bitrate_bps(12.5, [2048] * 16) / 1000.0, 4),
        "qwen_tts_12hz_kbps": round(codec_bitrate_bps(12.5, [2048] * 16) / 1000.0, 4),
        "single_codec_bps": round(codec_bitrate_bps(24000.0 / 1024.0, [8192]), 4),
        "s3tokenizer_bps": round(codec_bitrate_bps(25.0, [3 ** 8]), 4),
        "focalcodec_12hz_bps": round(codec_bitrate_bps(12.5, [2 ** 13]), 4),
        "tadicodec_6hz_bps": round(codec_bitrate_bps(6.25, [2 ** 14]), 4),
    }

    # E03-12: Ultra-low fixed frame rate latency floor vs VFR merging & Acoustic BPE compression
    frame_rates = [50.0, 25.0, 12.5, 6.25, 5.0]
    floor_ms = {f"{fr:g}Hz": round(1000.0 / fr, 2) for fr in frame_rates}
    # Toy VFR merge: collapse runs of identical steady-vowel/silence frames (max span=4)
    seq_fixed = [0, 0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 4, 5, 5, 0, 0, 0, 6, 7]
    vfr_units = []
    i = 0
    while i < len(seq_fixed):
        j = i + 1
        while j < len(seq_fixed) and seq_fixed[j] == seq_fixed[i] and (j - i) < 4:
            j += 1
        vfr_units.append((seq_fixed[i], j - i))
        i = j
    # Toy Acoustic BPE: merge most frequent adjacent pair on repeated phonetic motif
    tok_seq = [1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3]
    merged_seq = []
    idx_p = 0
    while idx_p < len(tok_seq):
        if idx_p + 1 < len(tok_seq) and tok_seq[idx_p] == 1 and tok_seq[idx_p + 1] == 2:
            merged_seq.append(100)
            idx_p += 2
        else:
            merged_seq.append(tok_seq[idx_p])
            idx_p += 1
    out["E03-12"] = {
        "frame_floor_ms": floor_ms,
        "vfr_compression_ratio": round(len(seq_fixed) / len(vfr_units), 4),
        "bpe_compression_ratio": round(len(tok_seq) / len(merged_seq), 4),
    }

    # E03-13: Transposed Conv1D checkerboard aliasing vs divisible kernel & Snake activation
    prof_bad = transposed_conv1d_overlap_profile(n_in=8, kernel_size=5, stride=2)
    prof_good = transposed_conv1d_overlap_profile(n_in=8, kernel_size=4, stride=2)
    interior_bad = prof_bad[4:-4]
    interior_good = prof_good[4:-4]
    x_sn = np.linspace(-2.0, 2.0, 9)
    y_sn = snake_activation(x_sn, alpha=2.0)
    out["E03-13"] = {
        "uneven_k5_s2_interior_min_max": [float(np.min(interior_bad)), float(np.max(interior_bad))],
        "divisible_k4_s2_interior_min_max": [float(np.min(interior_good)), float(np.max(interior_good))],
        "snake_zero_point": round(float(y_sn[4]), 6),
        "snake_monotone_nonneg_deriv": bool(np.all(np.diff(y_sn) > 0.0)),
    }

    # E03-14: Causal Conv1D 2-layer dilated ring-buffer streaming vs offline exact equivalence
    x_stream = rng.standard_normal((3, 40))
    w1 = rng.standard_normal((4, 3, 3)) * 0.4
    b1 = rng.standard_normal(4) * 0.1
    w2 = rng.standard_normal((2, 4, 3)) * 0.4
    b2 = rng.standard_normal(2) * 0.1
    _, _, max_stream_err = causal_conv1d_stack_stream(
        x_stream,
        layers=[(w1, b1, 1), (w2, b2, 2)],
        chunk_sizes=[1, 3, 5, 7, 11, 13],
    )
    out["E03-14"] = {
        "max_abs_err": max_stream_err,
        "cache_frames_l1_l2": [(3 - 1) * 1, (3 - 1) * 2],
        "istft_tail_n1024_h256": istft_streaming_tail_samples(1024, 256),
    }

    # E03-15: Chunk-boundary hard cut vs complementary Hann OLA crossfade (w_out + w_in = 1)
    w_out, w_in = complementary_hann_fade(128)
    unity_err = float(np.max(np.abs((w_out + w_in) - 1.0)))
    hop = 640
    ovl = 128
    chunks_hard = []
    chunks_ola = []
    for ci in range(4):
        phase_err = 0.75 * (ci % 2)  # Simulates non-causal chunk phase mismatch
        t_h = (np.arange(hop, dtype=np.float64) + ci * hop) / fs
        chunks_hard.append(0.7 * np.sin(2.0 * np.pi * 240.0 * t_h + phase_err))
        t_o = (np.arange(hop + ovl, dtype=np.float64) + ci * hop) / fs
        chunks_ola.append(0.7 * np.sin(2.0 * np.pi * 240.0 * t_o + phase_err))
    sig_hard, b_hard = stitch_chunks_hard_cut(chunks_hard)
    sig_ola, b_ola = stitch_chunks_ola_crossfade(chunks_ola, overlap_len=ovl)
    m_hard = boundary_click_metric(sig_hard, b_hard, window=8)
    m_ola = boundary_click_metric(sig_ola, b_ola, window=8)
    out["E03-15"] = {
        "ola_unity_err": unity_err,
        "hard_max_seam_diff": round(m_hard["max_seam_diff"], 4),
        "ola_max_seam_diff": round(m_ola["max_seam_diff"], 4),
        "click_suppression_x": round(m_hard["max_seam_diff"] / max(m_ola["max_seam_diff"], 1e-12), 2),
    }

    # E03-16: Streaming vocoder latency & upsampling chain (Qwen3-Omni Code2Wav vs DiT vs Mimi)
    code2wav_up = upsampling_chain_product([8, 5, 4, 3]) * upsampling_chain_product([2, 2])
    mimi_up = upsampling_chain_product([2, 8, 6, 5, 4])
    lat_mimi = streaming_latency_budget_ms(12.5, block_size_frames=1.0, lookahead_frames=0.0, acoustic_delay_frames=1.0)
    lat_code2wav = streaming_latency_budget_ms(12.5, block_size_frames=1.0, lookahead_frames=0.0, compute_ms=17.0)
    lat_cosy2 = streaming_latency_budget_ms(25.0, block_size_frames=1.0, lookahead_frames=3.0, compute_ms=20.0)
    lat_qwen25_dit = streaming_latency_budget_ms(25.0, block_size_frames=24.0, lookahead_frames=24.0, compute_ms=40.0)
    out["E03-16"] = {
        "code2wav_upsample": code2wav_up,
        "mimi_upsample": mimi_up,
        "mimi_moshi_algo_ms": round(lat_mimi["algorithmic_latency_ms"], 2),
        "code2wav_tts_demo_ms": round(lat_code2wav["total_latency_ms"], 2),
        "cosyvoice2_algo_ms": round(lat_cosy2["algorithmic_latency_ms"], 2),
        "qwen25_dit_block_window_ms": round(lat_qwen25_dit["algorithmic_latency_ms"], 2),
    }

    # E03-17: Red Line #4 artifact probe — speech-trained codebook on speech vs music/sibilant OOD
    # Speech manifold lies mostly in low-frequency dims 0..3; music/sibilant activates dims 4..7
    speech_train = np.hstack([rng.standard_normal((120, 4)) * 1.2, rng.standard_normal((120, 4)) * 0.1])
    speech_cb = _fit_kmeans(speech_train, k=16, rng=rng, iters=10)
    speech_test = np.hstack([rng.standard_normal((40, 4)) * 1.2, rng.standard_normal((40, 4)) * 0.1])
    music_ood = np.hstack([rng.standard_normal((40, 4)) * 0.8, rng.standard_normal((40, 4)) * 1.5])
    _, q_sp = vq_nearest_neighbors(speech_test, speech_cb)
    _, q_mu = vq_nearest_neighbors(music_ood, speech_cb)
    snr_speech = 10.0 * math.log10(float(np.mean(speech_test ** 2)) / max(float(np.mean((speech_test - q_sp) ** 2)), 1e-12))
    snr_music_ood = 10.0 * math.log10(float(np.mean(music_ood ** 2)) / max(float(np.mean((music_ood - q_mu) ** 2)), 1e-12))
    out["E03-17"] = {
        "speech_in_domain_snr_db": round(snr_speech, 3),
        "music_ood_snr_db": round(snr_music_ood, 3),
        "ood_snr_drop_db": round(snr_speech - snr_music_ood, 3),
    }

    # E03-18: End-to-End Chapter 3 Capstone (Split-RVQ vs FSQ + Causal Ring Buffer + MR-STFT)
    fsq_cap = fsq_encode_decode(z_mimi[:, :6], [4, 4, 4, 4, 4, 4])
    cap_util = codebook_utilization_and_perplexity(fsq_cap["token_ids"], int(fsq_cap["vocab_size"]))
    cap_lat = streaming_latency_budget_ms(12.5, block_size_frames=1.0, lookahead_frames=0.0, compute_ms=17.0)
    out["E03-18"] = {
        "split_rvq_mse": round(float(split_res["recon_mse"]), 6),
        "fsq_active_codes": int(cap_util["active_codes"]),
        "causal_stream_err": max_stream_err,
        "ola_click_ratio": round(m_ola["click_ratio"], 3),
        "hard_click_ratio": round(m_hard["click_ratio"], 3),
        "e2e_12hz_ms": round(cap_lat["total_latency_ms"], 2),
    }

    return out


def main() -> int:
    results = run_all_experiments()
    print("=== 第 3 章 18 道零 GPU 编解码器与声码器实验（E03-01 ～ E03-18）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
