"""Independent unit tests for Chapter 16 zero-GPU continuous latent & absorbing-mask
discrete diffusion cores, E16-01..E16-14 experiments, and WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest
import wave

import numpy as np

from codes.chapters.ch00.core.math_foundations import log_mel_spectrogram
from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch16.chapter16_experiments import run_all_experiments
from codes.chapters.ch16.core.discrete_diffusion_toy import (
    absorbing_forward_corrupt,
    absorbing_mask_schedule,
    asymmetric_vae_bandwidth_calculator,
    block_diffusion_streaming_metrics,
    continuous_ar_exposure_bias_rollout,
    discrete_diffusion_iterative_unmask,
    discrete_vs_continuous_capacity_budget,
    exact_vs_elbo_toy_mdm,
    gaussian_ar_nll_and_kl,
    llada_tts_edit_span_mask,
    lsd_flow_map_vs_cfm,
    melle_composite_loss,
    sigma_vae_encode,
    vibevoice_stride_and_horizon,
    voxcpm_fsq_quantize_ste,
    vrpo_elbo_dpo_loss_and_grad,
    vrpo_variance_reduction_audit,
)
from codes.chapters.ch16.examples.generate_ch16_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    SAMPLE_RATE,
    check_audio,
    quantization_controls,
)


def _read_wav_float(path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0


class TestChapter15ContinuousLatentCore(unittest.TestCase):
    def test_discrete_vs_continuous_capacity_and_gaussian_nll(self):
        cap = discrete_vs_continuous_capacity_budget(
            sample_rate=24000, frame_rate_hz=12.5, n_codebooks=8, codebook_size=2048,
            cont_latent_dim=32, latent_snr_db=20.0, duration_s=4.0,
        )
        # Mimi 8-codebook 12.5 Hz bitrate = 12.5 * 8 * 11 = 1100 bps
        self.assertAlmostEqual(cap["discrete_bitrate_bps"], 1100.0, places=9)
        self.assertAlmostEqual(cap["delay_pattern_lag_ms"], 7 * 80.0, places=9)
        self.assertEqual(cap["flattened_token_count"], 50 * 8)
        self.assertEqual(cap["continuous_frame_count"], 50)

        # Diagonal Gaussian NLL reduces identically to isotropic formula; KL=0 at matching prior
        z = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        mu = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        lv = np.zeros_like(z)
        g = gaussian_ar_nll_and_kl(z, mu, lv, prior_std=1.0)
        self.assertAlmostEqual(float(g["mean_kl"]), 0.0, places=15)
        self.assertAlmostEqual(float(g["mean_nll"]), 1.5 * math.log(2.0 * math.pi), places=14)

        # MELLE flux loss: frame copying -> L_flux == 0; moving frames -> L_flux < 0
        # P0-14: l1_reg and l2_reg sum over feature dimension D (matching Eq. (16-4), l_kl, and l_flux)
        t = np.linspace(0.0, 2.0, 12)[:, None]
        y_gt = np.hstack([np.sin(t), np.cos(t)])
        y_copy = np.vstack([y_gt[0:1], y_gt[:-1]])
        res_copy = melle_composite_loss(y_gt, y_copy, y_copy, y_copy, np.zeros_like(y_gt))
        res_move = melle_composite_loss(y_gt, y_gt, y_gt, y_gt, np.zeros_like(y_gt))
        self.assertAlmostEqual(res_copy["l1_reg"], float(np.mean(np.sum(np.abs(y_copy - y_gt), axis=-1))), places=12)
        self.assertAlmostEqual(res_copy["l2_reg"], float(np.mean(np.sum((y_copy - y_gt) ** 2, axis=-1))), places=12)
        self.assertAlmostEqual(res_copy["l_flux"], 0.0, places=15)
        self.assertLess(res_move["l_flux"], -0.1)
        self.assertLess(res_move["total_loss"], res_copy["total_loss"])

    def test_sigma_vae_lyapunov_stability_and_vibevoice_strides(self):
        t = np.linspace(0.0, 3.0 * math.pi, 100)[:, None]
        z_clean = np.hstack([np.sin(t), np.cos(t), np.sin(2.0 * t), np.cos(2.0 * t)])
        r_unstable = continuous_ar_exposure_bias_rollout(
            z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.0, n_trials=24, seed=42
        )
        r_stable = continuous_ar_exposure_bias_rollout(
            z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=0.35, n_trials=24, seed=42
        )
        r_collapsed = continuous_ar_exposure_bias_rollout(
            z_clean, transition_a=0.96, feedback_gain=0.08, sigma_train_inj=3.0, n_trials=24, seed=42
        )
        self.assertFalse(r_unstable["lyapunov_stable"])
        self.assertTrue(r_stable["lyapunov_stable"])
        self.assertGreater(r_unstable["final_rms"], r_stable["final_rms"] * 10.0)
        # Excessive sigma_inj collapses channel capacity
        self.assertLess(r_collapsed["capacity_bits_per_dim"], r_stable["capacity_bits_per_dim"] * 0.2)

        enc = sigma_vae_encode(z_clean, c_sigma=0.25, rng=np.random.default_rng(7), per_frame_random_scale=False)
        self.assertAlmostEqual(enc["noise_var"], 0.25 ** 2, delta=0.015)

        vv = vibevoice_stride_and_horizon()
        self.assertEqual(vv["compression_ratio"], 3200)
        self.assertAlmostEqual(vv["frame_rate_hz"], 7.5, places=12)
        self.assertEqual(vv["frames_for_90min"], 40500)
        self.assertGreater(vv["max_minutes_vibevoice_7p5hz"], 90.0)

    def test_lsd_flow_map_semigroup_pde_and_voxcpm2_asymmetric_vae(self):
        z = np.array([1.2, -0.5, 0.4, -0.9], dtype=np.float64)
        e0 = np.array([-0.8, 0.9, -0.7, 0.3], dtype=np.float64)
        lsd = lsd_flow_map_vs_cfm(z, e0, omega=2.0, cfm_steps=(1, 4, 16))
        self.assertLess(lsd["lsd_1step_err"], 1e-14)
        self.assertLess(lsd["semigroup_err"], 1e-14)
        self.assertLess(lsd["lagrangian_pde_err"], 1e-8)
        self.assertLess(lsd["cfm_errors"][4]["midpoint_err"], lsd["cfm_errors"][4]["euler_err"])
        self.assertLess(lsd["cfm_errors"][16]["midpoint_err"], lsd["cfm_errors"][4]["midpoint_err"])
        self.assertLess(lsd["rtf_lsd_1step"], 0.25)

        vox = asymmetric_vae_bandwidth_calculator()
        self.assertEqual(vox["r_enc"], 640)
        self.assertEqual(vox["r_dec"], 1920)
        self.assertAlmostEqual(vox["asymmetry_ratio"], 3.0, places=12)
        self.assertAlmostEqual(vox["latent_rate_hz"], 25.0, places=12)
        self.assertAlmostEqual(vox["lm_patch_rate_hz"], 6.25, places=12)
        self.assertAlmostEqual(vox["bandwidth_extension_khz"], 16.0, places=12)

        fsq = voxcpm_fsq_quantize_ste(np.linspace(-5.0, 5.0, 200), levels=9)
        self.assertEqual(fsq["unique_levels_used"], 9)
        self.assertLessEqual(float(np.max(np.abs(fsq["q"]))), 4.0)
        self.assertTrue(np.allclose(fsq["q_ste"], fsq["q"], atol=1e-15))


class TestChapter15DiscreteDiffusionAndVRPOCore(unittest.TestCase):
    def test_absorbing_schedule_and_gate3_exact_elbo_tightness(self):
        # Closed-form linear schedule weight w(tau) = 1 / tau
        for tau in (0.1, 0.25, 0.5, 1.0):
            s_lin = absorbing_mask_schedule(tau, schedule="linear")
            self.assertAlmostEqual(s_lin["alpha"], 1.0 - tau, places=14)
            self.assertAlmostEqual(s_lin["elbo_weight"], 1.0 / tau, places=12)

        # Forward corruption empirical survival check
        rng = np.random.default_rng(99)
        x0 = np.zeros(10000, dtype=np.int64)
        x_tau, masked = absorbing_forward_corrupt(x0, tau=0.30, mask_id=7, rng=rng, schedule="linear")
        self.assertAlmostEqual(float(np.mean(masked)), 0.30, delta=0.02)
        self.assertTrue(np.all(x_tau[masked] == 7))
        self.assertTrue(np.all(x_tau[~masked] == 0))

        # Gate-3 theorem: Bayes-optimal continuous-time ELBO == H(X1, X2) for ALL schedules!
        p_joint = np.array([[0.40, 0.05, 0.05], [0.05, 0.25, 0.05], [0.02, 0.03, 0.10]], dtype=np.float64)
        for sched in ("linear", "cosine", "cosine_sq"):
            res = exact_vs_elbo_toy_mdm(p_joint, schedule=sched)
            self.assertLess(res["bayes_elbo_gap"], 1e-11)
            self.assertAlmostEqual(res["factorized_excess_over_h_joint"], res["expected_excess_mi"], places=11)
            self.assertGreater(res["mutual_info_nats"], 0.1)

    def test_unmasking_refinement_editing_and_block_diffusion(self):
        tgt = (np.arange(48) // 3) % 10
        r1 = discrete_diffusion_iterative_unmask(tgt, 10, 10, n_steps=1, strategy="confidence", seed=11)
        r8 = discrete_diffusion_iterative_unmask(tgt, 10, 10, n_steps=8, strategy="confidence", seed=11)
        self.assertGreater(r8["token_accuracy"], r1["token_accuracy"] + 0.25)

        # Zero-shot LLaDA-TTS word-level editing preserves outside tokens strictly
        em = llada_tts_edit_span_mask(48, 20, 26, mode="substitution", margin_sub=5)
        self.assertEqual(int(np.sum(em)), 16)
        r_ed = discrete_diffusion_iterative_unmask(tgt, 10, 10, n_steps=8, edit_mask=em, seed=12)
        self.assertEqual(r_ed["outside_changes"], 0)
        self.assertGreater(r_ed["token_accuracy"], 0.8)

        # Block diffusion boundary identities: B=1,S=1 -> AR; B=L,S=S_full,P=0 -> Full
        m_ar = block_diffusion_streaming_metrics(seq_len=32, block_size=1, steps_per_block=1, full_diff_steps=8, prompt_len=8)
        self.assertAlmostEqual(m_ar["block_diff_total_ms"], m_ar["ar_total_ms"], places=12)
        self.assertEqual(m_ar["block_diff_attn_pairs"], m_ar["ar_attn_pairs"])
        m_full = block_diffusion_streaming_metrics(seq_len=32, block_size=32, steps_per_block=8, full_diff_steps=8, prompt_len=0)
        self.assertAlmostEqual(m_full["block_diff_ttfa_ms"], m_full["full_diff_ttfa_ms"], places=12)
        self.assertEqual(m_full["block_diff_attn_pairs"], m_full["full_diff_attn_pairs"])

        m_blk = block_diffusion_streaming_metrics(seq_len=128, block_size=16, steps_per_block=4, full_diff_steps=32, prompt_len=32)
        self.assertGreater(m_blk["ttfa_speedup_block_vs_full"], 15.0)

    def test_vrpo_exact_gradients_and_antithetic_variance_reduction(self):
        rng = np.random.default_rng(77)
        tw = rng.standard_normal((3, 5, 4))
        tl = rng.standard_normal((3, 5, 4))
        rw = rng.standard_normal((3, 5, 4))
        rl = rng.standard_normal((3, 5, 4))
        yw = rng.integers(0, 4, size=5)
        yl = rng.integers(0, 4, size=5)
        taus = np.array([0.25, 0.55, 0.85], dtype=np.float64)
        mw = np.array([[1, 0, 1, 0, 1], [1, 1, 0, 1, 0], [0, 1, 1, 1, 1]], dtype=bool)
        ml = np.array([[0, 1, 0, 1, 1], [1, 0, 1, 1, 0], [1, 1, 1, 0, 1]], dtype=bool)

        res = vrpo_elbo_dpo_loss_and_grad(tw, tl, rw, rl, yw, yl, taus, mw, ml, beta=0.2, schedule="cosine")
        eps = 1e-6
        for idx in [(0, 2, 1), (2, 4, 3)]:
            tw_p, tw_m = tw.copy(), tw.copy()
            tw_p[idx] += eps; tw_m[idx] -= eps
            fd = (
                vrpo_elbo_dpo_loss_and_grad(tw_p, tl, rw, rl, yw, yl, taus, mw, ml, beta=0.2, schedule="cosine")["loss"]
                - vrpo_elbo_dpo_loss_and_grad(tw_m, tl, rw, rl, yw, yl, taus, mw, ml, beta=0.2, schedule="cosine")["loss"]
            ) / (2.0 * eps)
            self.assertAlmostEqual(float(res["grad_theta_w"][idx]), fd, places=8)
        for idx in [(0, 1, 2), (1, 3, 0)]:
            tl_p, tl_m = tl.copy(), tl.copy()
            tl_p[idx] += eps; tl_m[idx] -= eps
            fd = (
                vrpo_elbo_dpo_loss_and_grad(tw, tl_p, rw, rl, yw, yl, taus, mw, ml, beta=0.2, schedule="cosine")["loss"]
                - vrpo_elbo_dpo_loss_and_grad(tw, tl_m, rw, rl, yw, yl, taus, mw, ml, beta=0.2, schedule="cosine")["loss"]
            ) / (2.0 * eps)
            self.assertAlmostEqual(float(res["grad_theta_l"][idx]), fd, places=8)

        vr = vrpo_variance_reduction_audit(seq_len=16, vocab_size=8, budget_n=8, beta=0.25, n_trials=200, seed=1513)
        self.assertLess(vr["var_optimal_8x1"], vr["var_naive_1x8"] * 0.5)
        self.assertLess(vr["var_vrpo_antithetic"], vr["var_optimal_8x1"])
        self.assertLess(vr["antithetic_pair_corr"], -0.2)
        self.assertLess(vr["jensen_bias_anti"], vr["jensen_bias_naive"])


class TestChapter15ExperimentsAndAudio(unittest.TestCase):
    def test_all_14_experiments_fast_and_valid(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0)
        self.assertEqual(len(res), 14)
        for idx in range(1, 15):
            self.assertIn(f"E17-{idx:02d}", res)

        self.assertEqual(res["E17-02"]["iso_reduction_err"], 0.0)
        self.assertGreater(res["E17-03"]["no_sigma_final_rms"], res["E17-03"]["opt_sigma_final_rms"] * 50.0)
        self.assertEqual(res["E17-04"]["compression_ratio"], 3200)
        self.assertLess(res["E17-05"]["lsd_1step_err"], 1e-14)
        self.assertLess(res["E17-05"]["lagrangian_pde_err"], 1e-8)
        self.assertEqual(res["E17-07"]["asymmetry_ratio"], 3.0)
        accs = res["E17-09"]["confidence_acc_by_steps"]
        self.assertLess(accs[1], accs[2])
        self.assertLess(accs[2], accs[8])
        self.assertGreater(res["E17-10"]["tail_unmask_step_gamma0p5"], res["E17-10"]["tail_unmask_step_no_penalty"])
        self.assertEqual(res["E17-10"]["edit_outside_changes"], 0)
        self.assertEqual(res["E17-11"]["b1_matches_ar_total_err"], 0.0)
        self.assertEqual(res["E17-11"]["bl_matches_full_ttfa_err"], 0.0)
        self.assertLess(res["E17-12"]["max_grad_fd_err"], 1e-8)
        self.assertGreater(res["E17-13"]["var_reduction_anti_vs_naive"], 3.0)
        self.assertLess(res["E17-14"]["linear_bayes_elbo_gap"], 1e-12)
        self.assertLess(res["E17-14"]["cosine_bayes_elbo_gap"], 1e-12)

    def test_ch15_audio_manifest_and_physical_disk_properties(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        by_name = {item["filename"]: item for item in manifest["files"]}
        self.assertEqual(set(by_name.keys()), set(EXPECTED_WAVS))

        # Single shared export gain across all 6 files (no per-file peak normalization!)
        gains = {by_name[name]["export_gain"] for name in EXPECTED_WAVS}
        self.assertEqual(len(gains), 1)

        # Read quantized PCM WAVs directly from disk & independently audit log-Mel distortions
        wav_ref = _read_wav_float(AUDIO_DIR / "ch16_ref_clean_phrase.wav")
        wav_buzz = _read_wav_float(AUDIO_DIR / "ch16_discrete_low_bitrate_buzz.wav")
        wav_drift = _read_wav_float(AUDIO_DIR / "ch16_cont_ar_drift_no_sigma.wav")
        wav_sigma = _read_wav_float(AUDIO_DIR / "ch16_cont_ar_sigma_vae_stable.wav")
        wav_d2 = _read_wav_float(AUDIO_DIR / "ch16_discrete_diff_2step.wav")
        wav_d8 = _read_wav_float(AUDIO_DIR / "ch16_discrete_diff_8step.wav")

        def mel_rmse(a: np.ndarray, b: np.ndarray) -> float:
            ma = log_mel_spectrogram(a, sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=40)
            mb = log_mel_spectrogram(b, sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=40)
            return float(np.sqrt(np.mean((ma - mb) ** 2)))

        half = wav_ref.size // 2
        # Exposure-bias drift compounds from early half to late half; sigma-VAE prevents late collapse
        self.assertGreater(mel_rmse(wav_ref[half:], wav_drift[half:]), mel_rmse(wav_ref[:half], wav_drift[:half]) * 1.5)
        self.assertGreater(mel_rmse(wav_ref[half:], wav_drift[half:]), mel_rmse(wav_ref[half:], wav_sigma[half:]) * 5.0)
        # The published contrast combines coarse codes with explicit high harmonics.
        # Measure their separate effects independently in the Fourier domain.
        controls = quantization_controls()
        def upper_band_share(x):
            power = np.abs(np.fft.rfft(x)) ** 2
            power[1:-1] *= 2
            return power[np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE) > 4000].sum() / power.sum()

        self.assertLess(upper_band_share(controls["coarse_only"]), 0.001)
        self.assertGreater(upper_band_share(controls["buzz_only"]), 0.03)
        self.assertGreater(upper_band_share(wav_buzz), 0.03)
        gain, = gains
        for name, raw in controls.items():
            recorded = manifest["diagnostics"]["quantization_controls_log_mel_rmse"][name]
            self.assertAlmostEqual(mel_rmse(controls["reference"] * gain, raw * gain), recorded, places=4)
        self.assertGreater(mel_rmse(wav_ref, wav_buzz), mel_rmse(wav_ref, wav_sigma) * 4.0)
        # 8-step discrete diffusion refinement strictly beats 2-step unmasking
        self.assertLess(mel_rmse(wav_ref, wav_d8), mel_rmse(wav_ref, wav_d2) * 0.75)


if __name__ == "__main__":
    unittest.main()
