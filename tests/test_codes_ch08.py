"""Independent unit tests for Chapter 8 zero-GPU flow-matching DiT, AV sync,
Meta SAM Audio dual-stem cores, E08-01..E08-16 experiments, and WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest
import wave

import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch08.chapter08_experiments import run_all_experiments
from codes.chapters.ch08.core.av_sync_sam_audio import (
    audio_sink_token_attention,
    compute_onset_envelope,
    dac_vae_dual_stem_pack,
    dac_vae_dual_stem_unpack,
    dual_stem_energy_conservation_audit,
    encode_span_anchor_prompts,
    estimate_av_desync_ms,
    frechet_gaussian_distance,
    project_mixture_consistent_dual_stem,
    rerank_candidates_clap_saj,
    sam_audio_dual_stem_ode_sample,
    scaled_rope_av_phase_alignment,
    si_sdr_db,
)
from codes.chapters.ch08.core.flow_matching_dit import (
    adaln_zero_block_jacobian_wrt_input,
    adaln_zero_dit_block,
    adaln_zero_modulate,
    compare_otcfm_vs_curved_vp_ode,
    cosine_diffusion_schedule,
    dual_cfg_pareto_audit,
    dual_cfg_velocity,
    layer_norm_no_affine,
    masked_ode_inpaint,
    music_longform_drift_simulate,
    ot_cfm_interpolate_and_velocity,
    path_straightness_curvature,
    repa_cosine_alignment_loss,
    sinusoidal_timestep_embedding,
    timing_conditioning_embed,
    v_prediction_forward_and_inverse,
)
from codes.chapters.ch08.examples.generate_ch08_audio import (
    AUDIO_DIR,
    MANIFEST_NAME,
    SAMPLE_RATE,
    build_visual_impact_envelope,
    check_audio,
)


def _read_wav_float(path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0


class TestChapter08FlowMatchingDiTCore(unittest.TestCase):
    def test_zero_chord_is_undefined_and_straight_need_not_mean_constant_speed(self):
        for path in ([[0.], [1.], [0.]], [[2.], [2.]]):
            with self.assertRaisesRegex(ValueError, "nonzero chord"):
                path_straightness_curvature(path)
        uneven = path_straightness_curvature([[0.], [.25], [1.]])
        self.assertEqual(uneven["tortuosity"], 1.)
        self.assertEqual(uneven["rf_curvature"], .25)
        tiny = path_straightness_curvature([[0.], [2e-17], [1e-17]])
        self.assertAlmostEqual(tiny["tortuosity"], 3.)

    def test_adaln_zero_identity_init_and_modulation(self):
        rng = np.random.default_rng(101)
        x = rng.standard_normal((5, 6))
        c = sinusoidal_timestep_embedding(0.42, dim=12)
        w1 = rng.standard_normal((6, 6)) * 0.5
        w2 = rng.standard_normal((6, 6)) * 0.5

        res_zero = adaln_zero_dit_block(
            x, c, np.zeros((36, 12)), np.zeros(36),
            lambda h: h @ w1, lambda h: np.tanh(h @ w2),
        )
        # Exact identity mapping at initialization
        self.assertTrue(np.allclose(res_zero["out"], x, atol=1e-15))
        # Exact identity Jacobian dz/dx = I at zero init
        jac = adaln_zero_block_jacobian_wrt_input(
            x[:2, :4], c, np.zeros((24, 12)), np.zeros(24),
            lambda h: h @ w1[:4, :4], lambda h: np.tanh(h @ w2[:4, :4]),
        )
        self.assertTrue(np.allclose(jac, np.eye(8), atol=1e-8))

        # Manual closed-form check of LayerNorm + modulate
        hn = layer_norm_no_affine(np.array([[1.0, 3.0]]))
        self.assertTrue(np.allclose(hn, np.array([[-1.0, 1.0]]), atol=1e-5))
        mod = adaln_zero_modulate(hn, np.array([0.5, -0.5]), np.array([2.0, -1.0]))
        self.assertTrue(np.allclose(mod, np.array([[0.5, -0.5]]), atol=1e-5))

    def test_v_prediction_closed_form_and_schedule_bounds(self):
        a0, s0 = cosine_diffusion_schedule(0.0)
        a1, s1 = cosine_diffusion_schedule(1.0)
        self.assertAlmostEqual(float(a0), 0.0, places=15)
        self.assertAlmostEqual(float(s0), 1.0, places=15)
        self.assertAlmostEqual(float(a1), 1.0, places=15)
        self.assertAlmostEqual(float(s1), 0.0, places=15)

        z1 = np.array([2.0, -1.5, 0.25])
        eps = np.array([-0.5, 0.8, 1.4])
        for tau in (0.02, 0.3, 0.5, 0.85, 0.98):
            res = v_prediction_forward_and_inverse(z1, eps, tau=tau)
            self.assertAlmostEqual(res["alpha"] ** 2 + res["sigma"] ** 2, 1.0, places=14)
            self.assertLess(res["z1_recon_err"], 1e-14)
            self.assertLess(res["eps_recon_err"], 1e-14)

    def test_otcfm_straightness_vs_curved_quarter_circle(self):
        # Exact 2D quarter-circle arc from (1, 0) to (0, 1):
        # path length = pi / 2, chord = sqrt(2), tortuosity = pi / (2 * sqrt(2))
        taus = np.linspace(0.0, 1.0, 2001)
        arc = np.stack([np.cos(0.5 * math.pi * taus), np.sin(0.5 * math.pi * taus)], axis=1)
        m_arc = path_straightness_curvature(arc)
        expected_tort = (0.5 * math.pi) / math.sqrt(2.0)
        self.assertAlmostEqual(m_arc["tortuosity"], expected_tort, places=5)
        self.assertGreater(m_arc["rf_curvature"], 0.1)

        # Straight OT-CFM line between same endpoints: tortuosity == 1, curvature == 0
        line = np.stack([ot_cfm_interpolate_and_velocity(np.array([1.0, 0.0]), np.array([0.0, 1.0]), float(t))[0]
                         for t in taus], axis=0)
        m_line = path_straightness_curvature(line)
        self.assertAlmostEqual(m_line["tortuosity"], 1.0, places=12)
        self.assertLess(m_line["rf_curvature"], 1e-14)

        # Compare solver convergence: Midpoint O(dt^2) beats Euler O(dt) on curved VP ODE
        cmp = compare_otcfm_vs_curved_vp_ode(np.array([1.0, 0.0]), np.array([0.0, 1.0]), step_counts=(1, 4, 16))
        self.assertLess(cmp["errors_by_steps"][1]["ot_euler_err"], 1e-14)
        self.assertLess(cmp["errors_by_steps"][4]["curved_midpoint_err"], cmp["errors_by_steps"][4]["curved_euler_err"])
        self.assertLess(cmp["errors_by_steps"][16]["curved_midpoint_err"], cmp["errors_by_steps"][4]["curved_midpoint_err"])

    def test_dual_cfg_identities_and_pareto_monotone_clip(self):
        vu = np.array([0.1, -0.2, 0.3])
        v1 = np.array([0.6, 0.1, 0.2])
        v12 = np.array([0.7, 0.5, 0.9])
        # Telescoping when w1 == w2 == 3.5
        self.assertTrue(np.allclose(dual_cfg_velocity(vu, v1, v12, 3.5, 3.5), vu + 3.5 * (v12 - vu), atol=1e-15))
        # Degeneration: (0,0) -> vu, (1,0) -> v1, (1,1) -> v12
        self.assertTrue(np.allclose(dual_cfg_velocity(vu, v1, v12, 0.0, 0.0), vu, atol=1e-15))
        self.assertTrue(np.allclose(dual_cfg_velocity(vu, v1, v12, 1.0, 0.0), v1, atol=1e-15))
        self.assertTrue(np.allclose(dual_cfg_velocity(vu, v1, v12, 1.0, 1.0), v12, atol=1e-15))

        pareto = dual_cfg_pareto_audit(vu, v1, v12, [2.0], [1.0, 5.0, 10.0], clip_radius=2.0)
        self.assertLessEqual(pareto[0]["clip_distortion"], pareto[1]["clip_distortion"])
        self.assertLess(pareto[1]["clip_distortion"], pareto[2]["clip_distortion"])

    def test_timing_conditioning_and_masked_ode_inpaint(self):
        t_start = timing_conditioning_embed(0.0, 120.0, window_seconds=10.0, dim=32)
        t_end = timing_conditioning_embed(110.0, 120.0, window_seconds=10.0, dim=32)
        self.assertAlmostEqual(float(t_start["progress_start"]), 0.0, places=12)
        self.assertAlmostEqual(float(t_end["progress_end"]), 1.0, places=12)
        self.assertAlmostEqual(float(t_end["remaining_seconds"]), 0.0, places=12)
        self.assertFalse(np.allclose(t_start["embedding"], t_end["embedding"]))
        with self.assertRaises(ValueError):
            timing_conditioning_embed(120.0, 120.0)

        # P1-12: Any dim % 4 == 0 (including dim % 8 == 4 like 4, 12, 20, 28) outputs exact shape (dim,)
        for d in (4, 8, 12, 16, 20, 24, 28, 32):
            e_d = timing_conditioning_embed(15.0, 120.0, window_seconds=10.0, dim=d)
            self.assertEqual(e_d["embedding"].shape, (d,))
            self.assertTrue(np.all(np.isfinite(e_d["embedding"])))

        rng = np.random.default_rng(77)
        zk = rng.standard_normal((16, 4))
        z0 = rng.standard_normal((16, 4))
        mask = np.zeros(16)
        mask[5:11] = 1.0
        # Exact linear velocity field recovers both masked & unmasked regions identically
        res = masked_ode_inpaint(zk, mask, z0, lambda _z, _t, _zk, _m: zk - z0, n_steps=8, method="midpoint")
        self.assertLess(res["unmasked_max_err"], 1e-14)
        self.assertTrue(np.allclose(res["z_final"], zk, atol=1e-13))

    def test_repa_loss_analytical_gradients_and_drift(self):
        rng = np.random.default_rng(55)
        h = rng.standard_normal((10, 5))
        y = rng.standard_normal((10, 4))
        w = rng.standard_normal((4, 5)) * 0.3
        b = rng.standard_normal(4) * 0.1
        res = repa_cosine_alignment_loss(h, y, w, b)

        # Finite-difference verify grad_w, grad_b, and grad_h
        eps = 1e-6
        wp, wm = w.copy(), w.copy()
        wp[1, 3] += eps; wm[1, 3] -= eps
        fd_w = (repa_cosine_alignment_loss(h, y, wp, b)["loss"] - repa_cosine_alignment_loss(h, y, wm, b)["loss"]) / (2 * eps)
        self.assertAlmostEqual(float(res["grad_w"][1, 3]), fd_w, places=8)

        bp, bm = b.copy(), b.copy()
        bp[2] += eps; bm[2] -= eps
        fd_b = (repa_cosine_alignment_loss(h, y, w, bp)["loss"] - repa_cosine_alignment_loss(h, y, w, bm)["loss"]) / (2 * eps)
        self.assertAlmostEqual(float(res["grad_b"][2]), fd_b, places=8)

        hp, hm = h.copy(), h.copy()
        hp[3, 2] += eps; hm[3, 2] -= eps
        fd_h = (repa_cosine_alignment_loss(hp, y, w, b)["loss"] - repa_cosine_alignment_loss(hm, y, w, b)["loss"]) / (2 * eps)
        self.assertAlmostEqual(float(res["grad_h"][3, 2]), fd_h, places=8)

        drift = music_longform_drift_simulate(n_bars=64, n_trials=40)
        self.assertGreater(drift["final_ar_rms_ms"], drift["final_hybrid_rms_ms"] * 5.0)


class TestChapter08AVSyncAndSAMAudioCore(unittest.TestCase):
    def test_desync_estimator_subframe_accuracy(self):
        fr = 100.0
        t = np.arange(300, dtype=np.float64) / fr
        v = np.exp(-0.5 * ((t - 0.8) / 0.015) ** 2) + np.exp(-0.5 * ((t - 1.9) / 0.015) ** 2)
        for true_lag_ms in (-65.0, -15.0, 0.0, 25.0, 120.0):
            a = np.exp(-0.5 * ((t - (0.8 + true_lag_ms / 1000.0)) / 0.015) ** 2) + np.exp(
                -0.5 * ((t - (1.9 + true_lag_ms / 1000.0)) / 0.015) ** 2
            )
            est = estimate_av_desync_ms(v, a, frame_rate_hz=fr)
            self.assertAlmostEqual(est["offset_ms"], true_lag_ms, delta=0.5)
            self.assertEqual(est["within_human_tolerance"], (-45.0 <= true_lag_ms <= 125.0))

    def test_scaled_rope_and_audio_sink_token(self):
        for ts in (0.15, 1.0, 4.25):
            al = scaled_rope_av_phase_alignment(43.06640625, 25.0, dim=64, real_time_s=ts)
            self.assertLess(al["scaled_max_phase_err_rad"], 1e-13)
            self.assertGreater(al["unscaled_max_phase_err_rad"], 0.1)

        q = np.ones((2, 4))
        kc = np.zeros((5, 4))
        vc = np.ones((5, 4)) * 2.0
        ks = np.ones((1, 4)) * 3.0
        vs = np.zeros((1, 4))
        r_no = audio_sink_token_attention(q, kc, vc)
        r_yes = audio_sink_token_attention(q, kc, vc, ks, vs)
        self.assertGreater(r_yes["mean_sink_mass"], 0.95)
        self.assertLess(r_yes["out_norm"], r_no["out_norm"] * 0.1)

    def test_sisdr_scale_invariance_and_closed_form(self):
        rng = np.random.default_rng(12)
        s = np.sin(2.0 * math.pi * 440.0 * np.arange(1000) / 16000.0)
        # Orthogonal noise with exact power ratio 1/100 -> 20.0 dB SI-SDR
        n = rng.standard_normal(1000)
        n -= np.mean(n)
        s_zm = s - np.mean(s)
        n -= (np.dot(n, s_zm) / np.dot(s_zm, s_zm)) * s_zm
        n *= math.sqrt(np.dot(s_zm, s_zm) / (100.0 * np.dot(n, n)))

        est = 2.5 * s_zm + 2.5 * n  # Scaled by 2.5 -> exact 20 dB
        val = si_sdr_db(s, est)
        self.assertAlmostEqual(val, 20.0, places=9)
        # Positive scale invariance
        self.assertAlmostEqual(si_sdr_db(s, 0.13 * est), val, places=10)
        self.assertAlmostEqual(si_sdr_db(s, 9.4 * est), val, places=10)

        # P1-13: zeros return -inf (never 0 dB beating orthogonal noise) and preserve tiny-scale invariance
        zero_score = si_sdr_db(s, np.zeros_like(s))
        orth_score = si_sdr_db(s, n)
        self.assertTrue(math.isinf(zero_score) and zero_score < 0.0)
        self.assertLessEqual(zero_score, orth_score)
        self.assertTrue(math.isinf(si_sdr_db(s, np.full_like(s, 2.5))))
        self.assertAlmostEqual(si_sdr_db(s, 1e-6 * s), si_sdr_db(s, s), places=12)
        self.assertAlmostEqual(si_sdr_db(s, 1e-6 * est), val, places=10)

    def test_dual_stem_pack_projection_and_span_anchors(self):
        rng = np.random.default_rng(22)
        zt = rng.standard_normal((10, 128))
        zr = rng.standard_normal((10, 128))
        packed = dac_vae_dual_stem_pack(zt, zr)
        self.assertEqual(packed.shape, (10, 256))
        zt2, zr2 = dac_vae_dual_stem_unpack(packed)
        self.assertTrue(np.allclose(zt2, zt, atol=0.0))
        self.assertTrue(np.allclose(zr2, zr, atol=0.0))

        mix = zt + zr
        est_t = zt + 0.2 * rng.standard_normal(zt.shape)
        est_r = zr + 0.2 * rng.standard_normal(zr.shape)
        pt, pr = project_mixture_consistent_dual_stem(mix, est_t, est_r)
        aud = dual_stem_energy_conservation_audit(mix, pt, pr, zt, zr)
        self.assertLess(aud["consistency_rel_l2"], 1e-14)
        self.assertAlmostEqual(aud["energy_balance_ratio"], 1.0, places=12)

        sp = encode_span_anchor_prompts(50, 25.0, [(0.2, 0.6)], embed_dim=8)
        self.assertEqual(sp["n_active_frames"], 10)  # 0.4 s * 25 Hz = 10 frames

        # Dual-stem ODE midpoint beats euler
        z0 = rng.standard_normal((10, 256))
        eu = sam_audio_dual_stem_ode_sample(zt, zr, z0, n_steps=4, method="euler")
        mp = sam_audio_dual_stem_ode_sample(zt, zr, z0, n_steps=16, method="midpoint")
        self.assertLess(mp["latent_rmse"], eu["latent_rmse"] * 0.1)
        # SAM Audio §6.1: 16-step Midpoint without CFG costs 16*2 = 32 conditional passes.
        self.assertEqual(eu["nfe"], 4)
        self.assertEqual(mp["nfe"], 32)

    def test_frechet_distance_and_reranking(self):
        # 1D closed form: (mu1 - mu2)^2 + (sigma1 - sigma2)^2
        d_1d = frechet_gaussian_distance(np.array([1.0]), np.array([[4.0]]), np.array([4.0]), np.array([[9.0]]))
        # (1 - 4)^2 + (2 - 3)^2 = 9 + 1 = 10
        self.assertAlmostEqual(d_1d, 10.0, places=12)
        # Identical multivariate -> 0
        cov = np.array([[2.0, 0.5], [0.5, 1.5]])
        self.assertAlmostEqual(frechet_gaussian_distance(np.array([1.0, -1.0]), cov, np.array([1.0, -1.0]), cov), 0.0, places=12)

        # Reranker picks strictly highest combined candidate
        cands = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
        prompt = np.array([1.0, 0.0])
        saj = np.array([0.85, 0.2, 0.7])
        rr = rerank_candidates_clap_saj(cands, prompt, saj, w_clap=0.5, w_saj=0.5, top_k=2)
        self.assertEqual(rr["best_index"], 0)
        self.assertEqual(rr["top_indices"].tolist(), [0, 2])


class TestChapter08ExperimentsAndAudio(unittest.TestCase):
    def test_all_16_experiments_fast_and_valid(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertLessEqual(elapsed, 5.0, f"Chapter 8 experiments took {elapsed:.3f} s (> 5.0 s budget)")
        self.assertEqual(len(res), 16)
        for idx in range(1, 17):
            self.assertIn(f"E08-{idx:02d}", res)

        self.assertEqual(res["E08-01"]["zero_init_identity_err"], 0.0)
        self.assertLess(res["E08-02"]["max_z1_recon_err"], 1e-14)
        self.assertEqual(res["E08-03"]["ot_rf_curvature"], 0.0)
        self.assertGreater(res["E08-03"]["curved_rf_curvature"], 0.1)
        self.assertLess(res["E08-05"]["telescope_err"], 1e-14)
        self.assertEqual(res["E08-06"]["unmasked_max_err"], 0.0)
        self.assertGreater(res["E08-07"]["final_mean_cosine"], res["E08-07"]["init_mean_cosine"] + 0.4)
        self.assertLess(res["E08-07"]["grad_fd_err"], 1e-8)
        self.assertGreater(res["E08-08"]["bar96_ar_rms_ms"], res["E08-08"]["bar96_hybrid_dit_rms_ms"] * 10.0)
        self.assertLess(res["E08-10"]["max_estimation_err_ms"], 1.0)
        self.assertLess(res["E08-11"]["scaled_rope_err_1s_rad"], 1e-13)
        self.assertLess(res["E08-12"]["fad_analytic_err"], 1e-12)
        self.assertLess(res["E08-13"]["midpoint16_latent_rmse"], res["E08-13"]["euler4_latent_rmse"] * 0.1)
        self.assertLess(res["E08-14"]["scale_invariance_err_db"], 1e-11)
        self.assertGreater(res["E08-14"]["proj_target_sisdri_db"], 10.0)
        self.assertEqual(res["E08-15"]["n_active_frames"], 30)
        gains = res["E08-16"]["best_of_k_sisdr_gain_db"]
        self.assertLess(gains[1], gains[2])
        self.assertLess(gains[2], gains[4])
        self.assertLess(gains[4], gains[8])

    def test_ch08_audio_manifest_and_physical_properties(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        by_name = {item["filename"]: item for item in manifest["files"]}

        # Group A shared export gain (no per-file peak normalization!)
        gains_a = {
            by_name[name]["export_gain"]
            for name in (
                "ch08_chord_target.wav",
                "ch08_percussion_residual.wav",
                "ch08_mixture_sum.wav",
                "ch08_sam_separated_target.wav",
            )
        }
        self.assertEqual(len(gains_a), 1)
        # Group B shared export gain
        self.assertEqual(
            by_name["ch08_av_in_sync.wav"]["export_gain"],
            by_name["ch08_av_desync_120ms.wav"]["export_gain"],
        )

        # Read quantized PCM WAVs directly from disk to verify physical linear sum & SI-SDRi
        tgt_wav = _read_wav_float(AUDIO_DIR / "ch08_chord_target.wav")
        res_wav = _read_wav_float(AUDIO_DIR / "ch08_percussion_residual.wav")
        mix_wav = _read_wav_float(AUDIO_DIR / "ch08_mixture_sum.wav")
        sep_wav = _read_wav_float(AUDIO_DIR / "ch08_sam_separated_target.wav")
        # Exact linear sum up to 16-bit PCM quantization (+/- 2 LSB)
        self.assertLess(float(np.max(np.abs((tgt_wav + res_wav) - mix_wav))), 1e-4)
        mix_sisdr = si_sdr_db(tgt_wav, mix_wav)
        sep_sisdr = si_sdr_db(tgt_wav, sep_wav)
        self.assertGreater(sep_sisdr - mix_sisdr, 10.0)

        # Verify AV sync vs +120 ms desync directly from disk WAVs
        vis_env = build_visual_impact_envelope()
        sync_wav = _read_wav_float(AUDIO_DIR / "ch08_av_in_sync.wav")
        desync_wav = _read_wav_float(AUDIO_DIR / "ch08_av_desync_120ms.wav")
        sync_est = estimate_av_desync_ms(vis_env, compute_onset_envelope(sync_wav, SAMPLE_RATE, 100.0, n_fft=256), 100.0)
        desync_est = estimate_av_desync_ms(vis_env, compute_onset_envelope(desync_wav, SAMPLE_RATE, 100.0, n_fft=256), 100.0)
        self.assertLess(abs(sync_est["offset_ms"]), 5.0)
        self.assertAlmostEqual(desync_est["offset_ms"], 120.0, delta=5.0)
        self.assertTrue(sync_est["within_foley_target"])
        self.assertFalse(desync_est["within_foley_target"])


if __name__ == "__main__":
    unittest.main()
