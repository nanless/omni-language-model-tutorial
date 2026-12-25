"""Independent unit tests for Chapter 3 zero-GPU quantization & vocoder cores,
E03-01..E03-18 experiments, and deterministic WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from codes.chapters.ch03.chapter03_experiments import run_all_experiments
from codes.chapters.ch03.core.vocoder_gan_flow import (
    CausalConv1DStreamState,
    boundary_click_metric,
    causal_conv1d_offline,
    causal_conv1d_stack_stream,
    complementary_hann_fade,
    feature_matching_loss,
    gan_hinge_discriminator_loss,
    gan_hinge_generator_loss,
    istft_streaming_tail_samples,
    multi_resolution_stft_loss,
    single_resolution_stft_loss,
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
    merge_acoustic_bigram,
    merge_frame_runs,
    rotation_trick_forward_backward,
    rvq_encode_decode,
    simvq_forward_backward,
    split_rvq_encode_decode,
    swap_time_codebook_axes,
    vq_nearest_neighbors,
    vq_ste_forward_backward,
    wavlm_cosine_distillation_loss,
)
from codes.chapters.ch03.examples.generate_ch03_audio import (
    AUDIO_DIR,
    MANIFEST_NAME,
    check_audio,
)
from codes.chapters.ch00.io_contracts import strict_json_loads


class TestChapter03QuantizationCore(unittest.TestCase):
    def test_bsq_requires_a_unit_direction(self):
        for row in ([0., 0.], [1e-10, 0.]):
            with self.assertRaises(ValueError):
                bsq_encode_decode([row])
        for size in (1e-8, 1., 1e300):
            r = bsq_encode_decode([[size, 0.]])
            np.testing.assert_array_equal(r["u_unit"], [[1., 0.]])
            self.assertAlmostEqual(r["max_sq_error"], 2 - math.sqrt(2))
        small = bsq_encode_decode([[1e-10, 0.]], eps=1e-12)
        self.assertAlmostEqual(small["max_sq_error"], 2 - math.sqrt(2))

    def test_fsq_distinguishes_available_and_active_codes(self):
        for limit, count in ((.05, 8), (2., 64)):
            axis = np.linspace(-limit, limit, 8)
            grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
            result = fsq_encode_decode(grid, [4, 4, 4])
            self.assertEqual(result["vocab_size"], 64)
            self.assertEqual(len(set(result["token_ids"])), count)

    def test_vfr_and_bpe_do_not_merge_across_run_limits_or_overlap(self):
        self.assertEqual(merge_frame_runs([4, 4, 4, 5, 4], 2), [(4, 2), (4, 1), (5, 1), (4, 1)])
        self.assertEqual(merge_acoustic_bigram([2, 2, 2, 3], (2, 2), 9), [9, 2, 3])
        with self.assertRaises(ValueError):
            merge_frame_runs([1], 0)
        with self.assertRaises(ValueError):
            merge_acoustic_bigram([1, 2, 3], (1, 2), 3)

    def test_codec_bitrates_against_closed_form(self):
        # Mimi 3-bitrate trap: 6 / 8 / 16 codebooks @ 12.5 Hz, V=2048 (11 bits)
        self.assertAlmostEqual(codec_bitrate_bps(12.5, [2048] * 6), 825.0, places=9)
        self.assertAlmostEqual(codec_bitrate_bps(12.5, [2048] * 8), 1100.0, places=9)
        self.assertAlmostEqual(codec_bitrate_bps(12.5, [2048] * 16), 2200.0, places=9)
        # NeuCodec: 50 Hz, 8D FSQ [4]*8 -> 4^8 = 65536 (16 bits/frame) -> 800 bps
        self.assertEqual(4**8, 65536)
        self.assertAlmostEqual(math.log2(4**8), 16.0, places=12)
        self.assertAlmostEqual(codec_bitrate_bps(50.0, [4**8]), 800.0, places=9)
        # Single-Codec: 24000 / 1024 = 23.4375 Hz, V=8192 (13 bits) -> 304.6875 bps
        self.assertAlmostEqual(codec_bitrate_bps(24000.0 / 1024.0, [8192]), 304.6875, places=9)
        # TaDiCodec: 6.25 Hz, 2^14 = 16384 (14 bits) -> 87.5 bps
        self.assertAlmostEqual(codec_bitrate_bps(6.25, [16384]), 87.5, places=9)

    def test_vq_ste_forward_backward_and_finite_diff(self):
        z_e = np.array([[1.3, -0.6], [-0.9, 1.2]])
        cb = np.array([[1.0, -1.0], [-1.0, 1.0], [3.0, 3.0]])
        g_out = np.array([[0.4, -0.2], [-0.1, 0.7]])
        beta = 0.25
        res = vq_ste_forward_backward(z_e, cb, g_out, beta=beta)

        # Forward exactness & identity STE backward Jacobian
        self.assertTrue(np.allclose(res["z_q_ste"], res["z_q"], atol=1e-15))
        self.assertTrue(np.allclose(res["grad_z_e_ste"], g_out, atol=1e-15))
        # Unselected code 2 must have exact zero codebook gradient
        self.assertTrue(np.allclose(res["grad_codebook"][2], 0.0, atol=1e-15))

        # Finite-difference check for commitment loss gradient & codebook loss gradient
        eps = 1e-6
        for r in range(2):
            for c in range(2):
                zp = z_e.copy(); zp[r, c] += eps
                zm = z_e.copy(); zm[r, c] -= eps
                fd = (
                    vq_ste_forward_backward(zp, cb, g_out, beta=beta)["loss_commitment"]
                    - vq_ste_forward_backward(zm, cb, g_out, beta=beta)["loss_commitment"]
                ) / (2.0 * eps)
                self.assertAlmostEqual(float(res["grad_z_e_commit"][r, c]), fd, places=9)

        cbp = cb.copy(); cbp[0, 1] += eps
        cbm = cb.copy(); cbm[0, 1] -= eps
        fd_cb = (
            vq_ste_forward_backward(z_e, cbp, g_out, beta=beta)["loss_codebook"]
            - vq_ste_forward_backward(z_e, cbm, g_out, beta=beta)["loss_codebook"]
        ) / (2.0 * eps)
        self.assertAlmostEqual(float(res["grad_codebook"][0, 1]), fd_cb, places=9)

    def test_rotation_trick_exact_orthogonality_and_forward(self):
        rng = np.random.default_rng(11)
        z_e = rng.standard_normal((12, 5))
        z_q = rng.standard_normal((12, 5))
        g_out = rng.standard_normal((12, 5))
        res = rotation_trick_forward_backward(z_e, z_q, g_out)

        self.assertTrue(np.allclose(res["z_q_rot"], z_q, atol=1e-12))
        for t in range(12):
            rot = res["rotations"][t]
            self.assertTrue(np.allclose(rot.T @ rot, np.eye(5), atol=1e-12))
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)
            # Check exact planar case norm preservation: ||grad_z_e|| == lambda * ||g_out||
            expected_norm = res["scales"][t] * float(np.linalg.norm(g_out[t]))
            self.assertAlmostEqual(float(np.linalg.norm(res["grad_z_e"][t])), expected_norm, places=11)

        # Antipodal edge case: z_q = -2 * z_e
        anti = rotation_trick_forward_backward(
            np.array([[1.0, 0.0]]), np.array([[-2.0, 0.0]]), np.array([[3.0, 4.0]])
        )
        self.assertTrue(np.allclose(anti["z_q_rot"], np.array([[-2.0, 0.0]]), atol=1e-12))
        self.assertTrue(np.allclose(anti["grad_z_e"], np.array([[-6.0, -8.0]]), atol=1e-12))

        # P1-05: Antipodal vectors in odd dimensions D >= 3 must yield proper SO(D) rotation det(R) == +1
        for dim in (2, 3, 5, 7):
            ze_a = rng.standard_normal((1, dim))
            zq_a = -2.5 * ze_a
            go_a = rng.standard_normal((1, dim))
            out_a = rotation_trick_forward_backward(ze_a, zq_a, go_a)
            rot_a = out_a["rotations"][0]
            self.assertTrue(np.allclose(rot_a.T @ rot_a, np.eye(dim), atol=1e-12))
            self.assertAlmostEqual(float(np.linalg.det(rot_a)), 1.0, places=10)
            self.assertTrue(np.allclose(out_a["z_q_rot"], zq_a, atol=1e-12))
            self.assertAlmostEqual(
                float(np.linalg.norm(out_a["grad_z_e"][0])),
                2.5 * float(np.linalg.norm(go_a[0])),
                places=11,
            )

    def test_ema_dead_code_reset_and_perplexity(self):
        # Uniform usage over 4 of 8 codes -> perplexity == 4.0, utilization == 0.5
        idx = np.array([0, 1, 2, 3] * 10)
        stats = codebook_utilization_and_perplexity(idx, vocab_size=8)
        self.assertAlmostEqual(stats["utilization"], 0.5, places=12)
        self.assertAlmostEqual(stats["perplexity"], 4.0, places=12)

        rng = np.random.default_rng(42)
        z_e = rng.standard_normal((40, 3))
        ema_cnt = np.array([10.0, 10.0, 10.0, 10.0, 0.1, 0.1, 0.1, 0.1])
        ema_sum = np.zeros((8, 3))
        upd = ema_codebook_update(
            z_e, idx, ema_cnt, ema_sum, decay=0.9, dead_threshold=1.0, rng=rng
        )
        self.assertEqual(upd["n_reset"], 4)
        self.assertTrue(np.all(upd["ema_count"][4:] >= 1.0))

    def test_simvq_coupled_update_vs_direct_vq(self):
        rng = np.random.default_rng(7)
        basis = rng.standard_normal((12, 4))
        w = np.eye(4)
        # Only code 0 fires
        z = basis[0:1] + np.array([[0.3, -0.2, 0.1, 0.4]])
        res = simvq_forward_backward(z, basis, w, np.ones_like(z), beta=0.25)
        self.assertEqual(int(res["indices"][0]), 0)
        # Direct VQ touches only 1 row; SimVQ grad_W shifts all 12 rows of C @ W'
        direct_rows = int(np.sum(np.linalg.norm(res["grad_c_eff_direct"], axis=1) > 1e-12))
        self.assertEqual(direct_rows, 1)
        w_new = w - 0.1 * res["grad_w"]
        moved_rows = int(np.sum(np.linalg.norm(basis @ w_new - res["c_eff"], axis=1) > 1e-12))
        self.assertEqual(moved_rows, 12)

    def test_l2_normalized_vq_and_split_rvq(self):
        rng = np.random.default_rng(19)
        z = rng.standard_normal((20, 6))
        cb = rng.standard_normal((10, 6))
        r1 = l2_normalized_vq(z, cb)
        r2 = l2_normalized_vq(7.5 * z, cb)
        self.assertTrue(np.array_equal(r1["indices"], r2["indices"]))
        euclid = np.sum((r1["u_hat"][:, None, :] - r1["cb_hat"][None, :, :]) ** 2, axis=-1)
        self.assertLess(float(np.max(np.abs(euclid - r1["sq_dists"]))), 1e-13)

        # Split-RVQ exact additive recombination & WavLM zero-loss identity
        w_in_s = np.vstack([np.eye(3), np.zeros((3, 3))])
        w_out_s = np.hstack([np.eye(3), np.zeros((3, 3))])
        w_in_a = np.vstack([np.zeros((3, 3)), np.eye(3)])
        w_out_a = np.hstack([np.zeros((3, 3)), np.eye(3)])
        s_cb = rng.standard_normal((4, 3))
        a_cbs = [rng.standard_normal((4, 3)), rng.standard_normal((4, 3))]
        sr = split_rvq_encode_decode(z, w_in_s, w_out_s, s_cb, w_in_a, w_out_a, a_cbs)
        self.assertTrue(np.allclose(sr["z_hat"], sr["z_sem_hat"] + sr["z_ac_hat"], atol=1e-15))
        self.assertEqual(sr["indices"].shape, (20, 3))
        self.assertEqual(swap_time_codebook_axes(sr["indices"]).shape, (3, 20))
        # Cosine distillation loss is 0 when projected semantic equals positive scalar multiple of target
        loss0 = wavlm_cosine_distillation_loss(sr["z_sem_hat"], w_in_s, 3.0 * (sr["z_sem_hat"] @ w_in_s))
        self.assertLess(abs(loss0), 1e-12)

    def test_fsq_lfq_bsq_bijections_and_bounds(self):
        # Exhaustive bijection check for mixed odd/even FSQ levels [3, 4, 2] -> V = 24
        levels = [3, 4, 2]
        all_ids = np.arange(24, dtype=np.int64)
        codes = fsq_indices_to_codes(all_ids, levels)
        # Re-encode codes (via scaled arctanh inside (-1, 1)) and verify exact ID recovery
        z_rec = np.arctanh(np.clip(codes * 0.9999, -0.9999, 0.9999))
        re = fsq_encode_decode(z_rec, levels)
        self.assertTrue(np.array_equal(re["token_ids"], all_ids))

        # NeuCodec 8D FSQ [4]*8 exact vocabulary 4^8 = 65536 and roundtrip
        neu = [4] * 8
        sample_ids = np.array([0, 1, 137, 4095, 32768, 65535], dtype=np.int64)
        c_neu = fsq_indices_to_codes(sample_ids, neu)
        self.assertEqual(c_neu.shape, (sample_ids.size, 8))
        re_neu = fsq_encode_decode(np.arctanh(np.clip(c_neu * 0.9999, -0.9999, 0.9999)), neu)
        self.assertEqual(re_neu["vocab_size"], 65536)
        self.assertTrue(np.array_equal(re_neu["token_ids"], sample_ids))
        with self.assertRaises(ValueError):
            fsq_encode_decode(np.zeros((2, 6)), neu)

        # BSQ worst-case unit vector [1, 0, ..., 0] attains exact theoretical bound 2*(1 - 1/sqrt(d))
        d = 13
        e1 = np.zeros((1, d))
        e1[0, 0] = 1.0
        bsq_worst = bsq_encode_decode(e1)
        self.assertAlmostEqual(
            bsq_worst["max_sq_error"], 2.0 * (1.0 - 1.0 / math.sqrt(d)), places=12
        )
        # Random vectors never exceed bound
        rng = np.random.default_rng(101)
        bsq_rand = bsq_encode_decode(rng.standard_normal((100, d)))
        self.assertLessEqual(bsq_rand["max_sq_error"], bsq_rand["theoretical_bound"] + 1e-12)

        # LFQ entropy regularizer rewards uniform confident usage over collapsed constant code
        z_unif = rng.standard_normal((64, 5)) * 3.0
        z_const = np.full((64, 5), 3.0)
        l_unif = lfq_encode_decode(z_unif, gamma=1.0)
        l_const = lfq_encode_decode(z_const, gamma=1.0)
        self.assertLess(l_unif["entropy_loss"], l_const["entropy_loss"])


class TestChapter03VocoderStreamingCore(unittest.TestCase):
    def test_mr_stft_and_gan_hinge_and_fm(self):
        t = np.arange(2048, dtype=np.float64) / 16000.0
        x = np.sin(2.0 * np.pi * 440.0 * t)
        self.assertAlmostEqual(
            float(multi_resolution_stft_loss(x, x)["total_loss"]), 0.0, places=12
        )
        x_small = x + 0.05 * np.sin(2.0 * np.pi * 1200.0 * t)
        x_large = x + 0.30 * np.sin(2.0 * np.pi * 1200.0 * t)
        self.assertLess(
            float(single_resolution_stft_loss(x, x_small)["total_loss"]),
            float(single_resolution_stft_loss(x, x_large)["total_loss"]),
        )

        # GAN Hinge margin saturation: D(real) >= 1 and D(fake) <= -1 => 0 discriminator loss
        self.assertAlmostEqual(
            gan_hinge_discriminator_loss(np.array([1.5, 2.0]), np.array([-1.2, -3.0])),
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            gan_hinge_generator_loss(np.array([1.2, 2.0]), variant="codec_hinge"),
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            gan_hinge_generator_loss(np.array([1.2, 2.0]), variant="standard_hinge"),
            -1.6,
            places=12,
        )
        f1 = [np.array([[1.0, -1.0]])]
        self.assertAlmostEqual(feature_matching_loss(f1, f1), 0.0, places=12)

    def test_checkerboard_and_snake_activation(self):
        # kernel=5, stride=2 -> uneven interior overlap (alternates 2 and 3)
        p_uneven = transposed_conv1d_overlap_profile(10, kernel_size=5, stride=2)
        self.assertEqual(set(p_uneven[4:-4].tolist()), {2.0, 3.0})
        # kernel=4, stride=2 -> uniform interior overlap (constant 2)
        p_even = transposed_conv1d_overlap_profile(10, kernel_size=4, stride=2)
        self.assertEqual(set(p_even[4:-4].tolist()), {2.0})
        # Snake(0) = 0, and f'(x) = 1 + sin(2*alpha*x) >= 0 everywhere
        xs = np.linspace(-3.0, 3.0, 200)
        ys = snake_activation(xs, alpha=1.5)
        self.assertAlmostEqual(float(snake_activation(np.array([0.0]), alpha=1.5)[0]), 0.0, places=12)
        self.assertTrue(np.all(np.diff(ys) >= -1e-12))

    def test_causal_conv1d_ring_buffer_exact_equivalence(self):
        rng = np.random.default_rng(99)
        x = rng.standard_normal((4, 37))
        w1 = rng.standard_normal((5, 4, 3))
        b1 = rng.standard_normal(5)
        w2 = rng.standard_normal((3, 5, 4))
        b2 = rng.standard_normal(3)
        w3 = rng.standard_normal((2, 3, 3))
        b3 = rng.standard_normal(2)
        layers = [(w1, b1, 1), (w2, b2, 2), (w3, b3, 4)]

        # Test multiple irregular chunk schedules including frame-by-frame (B=1)
        for schedule in ([1] * 37, [2, 5, 1, 9, 7, 13], [17, 20]):
            _, _, err = causal_conv1d_stack_stream(x, layers, schedule)
            self.assertLess(err, 1e-12)

        # Verify strict causality: perturbing future input t > t0 must not change output at t <= t0
        x_fut = x.copy()
        x_fut[:, 20:] += 100.0
        y_orig = causal_conv1d_offline(x, w1, b1, dilation=2)
        y_fut = causal_conv1d_offline(x_fut, w1, b1, dilation=2)
        self.assertLess(float(np.max(np.abs(y_orig[:, :20] - y_fut[:, :20]))), 1e-15)

        # Verify stream state reset
        st = CausalConv1DStreamState(w1, b1, dilation=2)
        y_a = st.step(x[:, :10])
        st.reset()
        y_b = st.step(x[:, :10])
        self.assertLess(float(np.max(np.abs(y_a - y_b))), 1e-15)

    def test_ola_crossfade_unity_and_click_elimination(self):
        w_out, w_in = complementary_hann_fade(256)
        self.assertLess(float(np.max(np.abs(w_out + w_in - 1.0))), 1e-15)

        # Identical constant signal stitched with OLA must remain identically 1.0
        ones_ola, _ = stitch_chunks_ola_crossfade([np.ones(100), np.ones(100), np.ones(100)], overlap_len=20)
        self.assertLess(float(np.max(np.abs(ones_ola - 1.0))), 1e-15)

        # Step discontinuity between +0.8 and -0.8 chunks
        hard, b_h = stitch_chunks_hard_cut([np.full(200, 0.8), np.full(200, -0.8)])
        ola, b_o = stitch_chunks_ola_crossfade([np.full(264, 0.8), np.full(264, -0.8)], overlap_len=64)
        mh = boundary_click_metric(hard, b_h, window=4)
        mo = boundary_click_metric(ola, b_o, window=4)
        self.assertAlmostEqual(mh["max_seam_diff"], 1.6, places=12)
        self.assertLess(mo["max_seam_diff"], 0.05)

    def test_upsampling_and_latency_calculators(self):
        self.assertEqual(upsampling_chain_product([8, 5, 4, 3]) * upsampling_chain_product([2, 2]), 1920)
        self.assertEqual(istft_streaming_tail_samples(1024, 256), 768)
        mimi_lat = streaming_latency_budget_ms(12.5, block_size_frames=1.0, acoustic_delay_frames=1.0)
        self.assertAlmostEqual(mimi_lat["algorithmic_latency_ms"], 160.0, places=12)


class TestChapter03ExperimentsAndAudio(unittest.TestCase):
    def test_all_20_experiments_and_invariants(self):
        res = run_all_experiments()
        self.assertEqual(len(res), 20)
        self.assertLess(res['E03-19']['speaker_transposition_err_st'], 1e-13)
        self.assertGreater(res['E03-20']['toneunit_fsq_tone_acc'], 0.95)
        for idx in range(1, 21):
            self.assertIn(f"E03-{idx:02d}", res)
        self.assertAlmostEqual(res["E03-01"]["identical_total"], 0.0, places=12)
        self.assertLess(res["E03-03"]["commit_grad_err"], 1e-9)
        self.assertGreater(res["E03-04"]["util_after"], res["E03-04"]["util_before"])
        self.assertEqual(res["E03-05"]["simvq_coupled_moved_codes"], 16)
        self.assertLess(res["E03-06"]["ortho_err"], 1e-12)
        self.assertLess(res["E03-07"]["sphere_identity_err"], 1e-12)
        snrs = res["E03-08"]["snr_q1_q2_q4_q8_db"]
        self.assertTrue(all(snrs[i] < snrs[i + 1] for i in range(len(snrs) - 1)))
        # Non-tautological analytical invariants for E03-09..11
        self.assertEqual(res["E03-09"]["fsq_8555_vocab"], math.prod([8, 5, 5, 5]))
        self.assertEqual(res["E03-09"]["fsq_75555_vocab"], math.prod([7, 5, 5, 5, 5]))
        self.assertAlmostEqual(res["E03-09"]["fsq_8555_bps_25hz"], 25.0 * math.log2(1000.0), places=3)
        self.assertAlmostEqual(res["E03-09"]["fsq_75555_bps_50hz"], 50.0 * math.log2(4375.0), places=3)
        self.assertEqual(res["E03-09"]["fsq_roundtrip_err"], 0.0)
        self.assertAlmostEqual(
            res["E03-09"]["bsq_l18_axis_worst_sq_err"],
            2.0 * (1.0 - 1.0 / math.sqrt(18.0)),
            places=5,
        )
        self.assertLessEqual(res["E03-09"]["bsq_l18_max_sq_err"], res["E03-09"]["bsq_l18_bound"] + 1e-9)
        self.assertEqual(res["E03-10"]["encodec_seanet_stride"], 2 * 4 * 5 * 8)
        self.assertAlmostEqual(
            res["E03-10"]["encodec_hz"] * res["E03-10"]["encodec_seanet_stride"], 24000.0, places=3
        )
        self.assertAlmostEqual(res["E03-11"]["mimi_32cb_kbps"], 2.0 * res["E03-11"]["mimi_16cb_kbps"], places=4)
        self.assertAlmostEqual(res["E03-11"]["mimi_16cb_kbps"], 2.0 * res["E03-11"]["mimi_8cb_kbps"], places=4)
        self.assertAlmostEqual(res["E03-11"]["sem_share_q32_pct"] * 32.0, 100.0, places=3)
        self.assertLess(res["E03-14"]["max_abs_err"], 1e-12)
        self.assertGreater(res["E03-15"]["click_suppression_x"], 4.0)
        self.assertGreater(res["E03-17"]["ood_snr_drop_db"], 1.5)

    def test_audio_assets_and_manifest_check(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        by_name = {item["filename"]: item for item in manifest["files"]}
        # Monotonic MR-STFT improvement for RVQ Q1 -> Q2 -> Q4 and FSQ 3 -> 8
        self.assertGreater(
            by_name["ch03_rvq_q1_50bps.wav"]["mr_stft_loss_vs_ref"],
            by_name["ch03_rvq_q2_100bps.wav"]["mr_stft_loss_vs_ref"],
        )
        self.assertGreater(
            by_name["ch03_rvq_q2_100bps.wav"]["mr_stft_loss_vs_ref"],
            by_name["ch03_rvq_q4_200bps.wav"]["mr_stft_loss_vs_ref"],
        )
        self.assertGreater(
            by_name["ch03_fsq_3level.wav"]["mr_stft_loss_vs_ref"],
            by_name["ch03_fsq_8level.wav"]["mr_stft_loss_vs_ref"],
        )
        # Dramatic click suppression in OLA vs hard cut under identical shared gain
        self.assertEqual(
            by_name["ch03_chunk_hard_click.wav"]["export_gain"],
            by_name["ch03_chunk_ola_smooth.wav"]["export_gain"],
        )
        self.assertGreater(
            by_name["ch03_chunk_hard_click.wav"]["max_seam_diff"]
            / by_name["ch03_chunk_ola_smooth.wav"]["max_seam_diff"],
            10.0,
        )


if __name__ == "__main__":
    unittest.main()
