"""Independent unit tests for Chapter 6 zero-GPU TTS cores, E05-01..E05-18
experiments, and deterministic WAV + MANIFEST assets.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
import time
import unittest
import wave
import numpy as np

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch06.chapter06_experiments import _run_e06_01, _run_e06_18, run_all_experiments
from codes.chapters.ch06.core.tts_align_prosody import (
    ar_tts_entropy_and_loop_detector,
    attention_monotonicity_and_skip_probe,
    classical_forced_alignment_gop,
    ctc_forward_backward_log,
    ctc_gop_segmentation_free,
    factorized_attribute_orthogonality,
    podcast_dialogue_turn_scheduler,
    repetition_aware_sampling_logits,
    step_shannon_entropy,
    streaming_tts_ttfa_ms,
    tts_reward_signal_bundle,
    voicecraft_token_rearrangement,
    zero_shot_prompt_concat_budget,
)
from codes.chapters.ch06.core.tts_flow_g2p import (
    apply_forbidden_tokens_mask,
    cfg_guided_velocity,
    cfg_overshoot_probe,
    disambiguate_mandarin_polyphones,
    g2pw_candidate_weighted_softmax,
    integrate_ode_trajectory,
    marginal_gmm_ot_velocity,
    maskgct_iterative_unmask_schedule,
    multi_condition_cfg_velocity,
    ot_cfm_conditional_path,
    ot_cfm_masked_loss,
    sanitize_pre_tts_text,
    sway_sampling_grid,
)
from codes.chapters.ch06.examples.generate_ch06_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    check_audio,
    synthesize_all_ch06_assets,
)


def _ctc_collapse(path: tuple[int, ...], blank: int = 0) -> tuple[int, ...]:
    out = []
    prev = None
    for tok in path:
        if tok != prev:
            if tok != blank:
                out.append(tok)
            prev = tok
    return tuple(out)


class TestChapter06AlignProsodyCore(unittest.TestCase):
    def test_repeated_label_needs_a_separating_ctc_blank(self):
        lp = np.full((3, 2), math.log(.5))
        with self.assertRaisesRegex(ValueError, "no legal CTC alignment"):
            ctc_forward_backward_log(lp[:2], [1, 1])
        # Only [1, blank, 1] has the target after collapse.
        valid = ctc_forward_backward_log(lp, [1, 1])
        self.assertAlmostEqual(valid["log_prob"], math.log(1 / 8))
        np.testing.assert_allclose(valid["gamma"], np.eye(5)[[1, 2, 3]])
        self.assertLess(valid["max_frame_posterior_err"], 1e-14)

    def test_step_shannon_entropy_bounds_and_detector(self):
        # Uniform over V=8 -> exact ln(8); one-hot -> exact 0.0
        v = 8
        p_unif = np.full((1, v), 1.0 / v)
        p_onehot = np.zeros((1, v))
        p_onehot[0, 3] = 1.0
        self.assertAlmostEqual(float(step_shannon_entropy(p_unif)[0]), math.log(v), places=12)
        self.assertAlmostEqual(float(step_shannon_entropy(p_onehot)[0]), 0.0, places=12)

        # Entropy spike + repetition loop detection
        p_seq = np.vstack([p_unif, p_onehot, p_onehot, p_onehot, p_onehot, p_onehot])
        toks = [0, 2, 3, 2, 3, 2]
        res = ar_tts_entropy_and_loop_detector(p_seq, toks, ngram_n=2, ngram_window=6)
        self.assertIn(0, res["entropy_spike_steps"])
        self.assertTrue(res["loop_detected"])
        self.assertTrue(res["spike_detected"])

    def test_repetition_aware_sampling_hard_mask_and_penalty(self):
        logits = np.array([1.0, 5.0, 2.0, 0.5], dtype=np.float64)
        res = repetition_aware_sampling_logits(
            logits, recent_tokens=[1, 1], penalty_strength=1.0, max_consecutive_same=2
        )
        self.assertEqual(res["hard_masked_token"], 1)
        self.assertEqual(float(res["probs_after"][1]), 0.0)
        self.assertAlmostEqual(float(np.sum(res["probs_after"])), 1.0, places=12)
        self.assertGreater(res["entropy_after_nats"], res["entropy_before_nats"])

    def test_attention_monotonicity_skip_and_stall(self):
        # Perfect 1-to-1 diagonal alignment
        eye = np.eye(5, dtype=np.float64)
        p_eye = attention_monotonicity_and_skip_probe(eye)
        self.assertAlmostEqual(p_eye["monotonic_ratio"], 1.0, places=12)
        self.assertEqual(p_eye["skipped_text_indices"], [])
        self.assertEqual(p_eye["stall_steps"], [])

        # Skip token index 2 completely: frames attend to [0, 1, 3, 4]
        a_skip = np.zeros((4, 5), dtype=np.float64)
        for r, c in enumerate([0, 1, 3, 4]):
            a_skip[r, c] = 1.0
        p_skip = attention_monotonicity_and_skip_probe(a_skip, skip_jump_thresh=1.5)
        self.assertEqual(p_skip["skipped_text_indices"], [2])
        self.assertEqual(p_skip["jump_steps"], [2])

    def test_zero_shot_prompt_concat_and_streaming_ttfa(self):
        b = zero_shot_prompt_concat_budget(
            prompt_text_tokens=10, target_text_tokens=20,
            prompt_audio_s=4.0, target_audio_s=4.0,
            codec_hz=12.5, n_codebooks=16, global_spk_prefix_tokens=32,
        )
        # prompt_frames = 50, target_frames = 50
        self.assertEqual(b["prompt_audio_frames"], 50)
        self.assertEqual(b["target_audio_frames"], 50)
        self.assertEqual(b["prompt_codec_tokens"], 800)
        self.assertEqual(b["concat_total_steps"], 10 + 20 + 50 + 50)
        self.assertEqual(b["global_total_steps"], 32 + 20 + 50)
        self.assertGreater(b["quadratic_attn_savings"], 0.35)

        ttfa = streaming_tts_ttfa_ms(
            codec_hz=12.5, first_chunk_frames=1, lookahead_frames=0,
            text_wait_tokens=1, text_stream_tps=40.0, lm_ms_per_frame=48.0,
            acoustic_decode_ms=24.0, ola_ms=0.0,
        )
        # 25 + 48 + 24 = 97.0 ms; 1st packet audio = 80 ms; steady RTF = (48+24)/80 = 0.90
        self.assertAlmostEqual(ttfa["ttfa_ms"], 97.0, places=9)
        self.assertAlmostEqual(ttfa["first_packet_audio_ms"], 80.0, places=9)
        self.assertAlmostEqual(ttfa["steady_rtf"], 0.90, places=9)

    def test_podcast_dialogue_overlap_and_entrainment(self):
        turns = [
            {"speaker_id": "A", "n_words": 5, "role": "main", "base_f0_hz": 120.0},
            {"speaker_id": "B", "n_words": 5, "role": "main", "base_f0_hz": 200.0},
            {"speaker_id": "A", "n_words": 5, "role": "interruption", "base_f0_hz": 120.0},
        ]
        res = podcast_dialogue_turn_scheduler(
            turns, base_rate_wps=2.5, default_gap_ms=200.0,
            interruption_overlap_ms=300.0, f0_entrainment_alpha=0.25,
        )
        # Turn 0: [0, 2000], f0=120
        # Turn 1: [2200, 4200], eff_f0 = 0.75*200 + 0.25*120 = 180.0
        # Turn 2: [3900, 5900], eff_f0 = 0.75*120 + 0.25*180 = 135.0; overlap = 300 ms
        self.assertAlmostEqual(res["schedule"][1]["effective_f0_hz"], 180.0, places=6)
        self.assertAlmostEqual(res["schedule"][2]["effective_f0_hz"], 135.0, places=6)
        self.assertAlmostEqual(res["total_overlap_ms"], 300.0, places=6)
        self.assertEqual(res["n_overlaps"], 1)

    def test_voicecraft_token_rearrangement_lossless(self):
        grid = np.arange(8 * 3, dtype=int).reshape(8, 3)
        repl = np.full((4, 3), 99, dtype=int)
        res = voicecraft_token_rearrangement(grid, edit_start=2, edit_end=5, replacement_tokens=repl)
        self.assertTrue(res["bidirectional_context_visible"])
        self.assertTrue(res["unedited_preserved_exact"])
        self.assertEqual(res["reconstructed"].shape, (9, 3))
        self.assertTrue(np.array_equal(res["reconstructed"][:2], grid[:2]))
        self.assertTrue(np.array_equal(res["reconstructed"][6:], grid[5:]))

    def test_ctc_forward_backward_against_brute_force_and_gop_sf_invariance(self):
        # Independent brute-force verification on T=4, V=3 (0=blank, 1='a', 2='b'), target=[1, 2]
        probs = np.array([
            [0.2, 0.7, 0.1],
            [0.3, 0.5, 0.2],
            [0.1, 0.2, 0.7],
            [0.4, 0.1, 0.5],
        ], dtype=np.float64)
        log_probs = np.log(probs)
        target = (1, 2)
        brute_p = 0.0
        for path in itertools.product(range(3), repeat=4):
            if _ctc_collapse(path, blank=0) == target:
                p_path = 1.0
                for t, tok in enumerate(path):
                    p_path *= probs[t, tok]
                brute_p += p_path

        fb = ctc_forward_backward_log(log_probs, list(target), blank=0)
        self.assertAlmostEqual(math.exp(fb["log_prob"]), brute_p, places=12)
        self.assertLess(fb["max_frame_posterior_err"], 1e-13)

        # GOP-SF must be <= 0, detect substitution error, and resist boundary shift vs FA-GOP
        p_clean = np.array([
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.02, 0.90, 0.03],
            [0.05, 0.02, 0.90, 0.03],
            [0.05, 0.02, 0.03, 0.90],
        ], dtype=np.float64)
        p_shift = np.array([
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],  # shifted boundary by 1 frame
            [0.05, 0.02, 0.90, 0.03],
            [0.05, 0.02, 0.03, 0.90],
        ], dtype=np.float64)
        sf_c = ctc_gop_segmentation_free(np.log(p_clean), [1, 2, 3], blank=0)
        sf_s = ctc_gop_segmentation_free(np.log(p_shift), [1, 2, 3], blank=0)
        fa_s = classical_forced_alignment_gop(np.log(p_shift), [(1, 0, 2), (2, 2, 4), (3, 4, 5)], blank=0)
        for item in sf_c["per_phoneme"]:
            self.assertLessEqual(item["gop_sf"], 1e-12)
            self.assertFalse(item["is_mispronounced"])
        # Stale FA penalizes shifted phoneme 2 heavily, while GOP-SF stays near 0
        self.assertLess(fa_s[1]["gop_fa"], -1.5)
        self.assertGreater(sf_s["per_phoneme"][1]["gop_sf"], -0.1)

        # E05-17, Figure 34. Count collapsed paths directly so that substituting
        # another fixed window for the green bars cannot pass the regression.
        report = Path(__file__).resolve().parents[1] / "codes/chapters/ch06/reports/figure34_ch06_capt_gop_scoring.json"
        bars = strict_json_loads(report.read_bytes())["metrics"]["vowel_gop_scores"]
        onset = [(8, 86, 2, 2, 2), (10, 84, 2, 2, 2)]
        coda = [(8, 2, 2, 86, 2), (12, 2, 2, 82, 2)]
        vowel = [(8, 2, 86, 2, 2), (10, 2, 84, 2, 2)]
        examples = {
            "干净": onset + vowel + coda,
            "错音": onset + [(8, 2, 3, 2, 85), (10, 2, 3, 2, 83)] + coda,
            "偏移": onset + [(10, 82, 4, 2, 2), vowel[0], vowel[0], (10, 2, 2, 84, 2)],
        }
        self.assertEqual([r["case"] for r in bars], list(examples))
        for bar in bars:
            weights = examples[bar["case"]]
            mass = [0] * 5
            for path in itertools.product(range(5), repeat=6):
                labels = [sym for sym, _ in itertools.groupby(path) if sym]
                if len(labels) == 3 and labels[0] == 1 and labels[2] == 3:
                    mass[labels[1]] += math.prod(w[sym] for w, sym in zip(weights, path))
            sf = math.log(mass[2] / sum(mass))
            fa = sum(math.log(w[2] / max(w[1:])) for w in weights[2:4]) / 2
            self.assertAlmostEqual(bar["gop_sf_nats"], sf, places=7)
            self.assertAlmostEqual(bar["gop_fa_nats"], fa, places=7)

        # P0-06: Deleted phoneme with include_deletion=True sets is_deleted=True and is_mispronounced=True
        p_del = np.array([
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.92, 0.02, 0.04, 0.02],  # phoneme 2 deleted (mostly blank, slight edge to 2 among non-blanks)
            [0.92, 0.02, 0.04, 0.02],
            [0.05, 0.02, 0.03, 0.90],
            [0.05, 0.02, 0.03, 0.90],
        ], dtype=np.float64)
        sf_del = ctc_gop_segmentation_free(np.log(p_del), [1, 2, 3], blank=0, include_deletion=True)
        mid = sf_del["per_phoneme"][1]
        self.assertTrue(mid["is_deleted"])
        self.assertTrue(mid["is_mispronounced"])
        self.assertFalse(sf_c["per_phoneme"][1]["is_deleted"])

    def test_single_phoneme_deletion_uses_all_blank_path(self):
        lp = np.log([[.99, .01]])
        default = ctc_gop_segmentation_free(lp, [1])["per_phoneme"][0]
        self.assertEqual(default["comparison_status"], "no_alternative")
        for frames in (1, 2):
            item = ctc_gop_segmentation_free(np.repeat(lp, frames, axis=0), [1],
                                             include_deletion=True)["per_phoneme"][0]
            # With a binary vocabulary and at most two frames, every other path emits one A.
            self.assertAlmostEqual(item["deletion_log_prob"], frames * math.log(.99))
            self.assertAlmostEqual(item["gop_sf"], math.log(1 - .99**frames))
            self.assertEqual(item["comparison_status"], "deletion_only")
            self.assertTrue(item["has_competition"] and item["is_deleted"])

    def test_factorized_orthogonality_and_reward_bundle(self):
        rng = np.random.default_rng(123)
        a = rng.standard_normal((200, 3))
        b = rng.standard_normal((200, 3))
        c = rng.standard_normal((200, 3))
        orth_ind = factorized_attribute_orthogonality(a, b, c)
        orth_dup = factorized_attribute_orthogonality(a, a + 0.01 * b, c)
        self.assertLess(orth_ind["mean_linear_r2"], 0.1)
        self.assertGreater(orth_dup["pairs"]["content_vs_prosody"]["linear_r2"], 0.95)

        rb = tts_reward_signal_bundle(asr_wer=0.0, sim_o=1.0, duration_ratio=1.0, loop_count=0)
        self.assertAlmostEqual(rb["composite_reward"], 1.0, places=12)
        self.assertAlmostEqual(rb["reward_hacking_gap"], 0.0, places=12)


class TestChapter06FlowG2PCore(unittest.TestCase):
    def test_ot_cfm_path_endpoints_and_masked_loss_gradient(self):
        x0 = np.array([[1.0, -2.0], [0.5, 0.5]])
        x1 = np.array([[3.0, 2.0], [-1.5, 2.5]])
        psi0, u = ot_cfm_conditional_path(x0, x1, tau=0.0, sigma_min=0.0)
        psi1, _ = ot_cfm_conditional_path(x0, x1, tau=1.0, sigma_min=0.0)
        self.assertTrue(np.allclose(psi0, x0, atol=1e-15))
        self.assertTrue(np.allclose(psi1, x1, atol=1e-15))
        self.assertTrue(np.allclose(u, x1 - x0, atol=1e-15))

        v_pred = np.array([[10.0, -10.0], [-1.0, 1.5]])
        mask = np.array([0.0, 1.0])
        res = ot_cfm_masked_loss(v_pred, x0, x1, mask, sigma_min=0.0)
        # Active row 1: u = [-2.0, 2.0], v_pred = [-1.0, 1.5], diff = [1.0, -0.5]
        # MSE = (1.0^2 + 0.5^2) / 2 = 0.625
        self.assertAlmostEqual(res["loss"], 0.625, places=12)
        self.assertTrue(np.allclose(res["grad_v_pred"][0], 0.0, atol=1e-15))
        self.assertTrue(np.allclose(res["grad_v_pred"][1], [1.0, -0.5], atol=1e-15))

        # P0-07: Soft mask [0.5, 1.0] analytic gradient must match central finite differences < 1e-6
        soft_mask = np.array([0.5, 1.0])
        res_soft = ot_cfm_masked_loss(v_pred, x0, x1, soft_mask, sigma_min=1e-4)
        eps = 1e-6
        for r in range(v_pred.shape[0]):
            for c in range(v_pred.shape[1]):
                vp_p, vp_m = v_pred.copy(), v_pred.copy()
                vp_p[r, c] += eps
                vp_m[r, c] -= eps
                fd = (
                    ot_cfm_masked_loss(vp_p, x0, x1, soft_mask, sigma_min=1e-4)["loss"]
                    - ot_cfm_masked_loss(vp_m, x0, x1, soft_mask, sigma_min=1e-4)["loss"]
                ) / (2.0 * eps)
                self.assertLess(abs(float(res_soft["grad_v_pred"][r, c]) - fd), 1e-8)

    def test_ctc_competition_requires_reachable_paths(self):
        x = np.log([[.01, .01, .98]] * 2)
        # Of nine paths only AB emits AB. BB would require a separating blank.
        plain = ctc_gop_segmentation_free(x, [1, 2])
        self.assertAlmostEqual(math.exp(plain["canonical_log_prob"]), .0098)
        first = plain["per_phoneme"][0]
        self.assertEqual(first["reachable_substitutions"], 0)
        self.assertEqual(first["gop_sf"], 0)
        self.assertFalse(first["has_competition"])
        extra = ctc_gop_segmentation_free(x, [1, 2], include_deletion=True)["per_phoneme"][0]
        self.assertEqual(extra["comparison_status"], "deletion_only")
        self.assertAlmostEqual(extra["gop_sf"], math.log(.0098 / (.0098 + .98)))
        with self.assertRaises(ValueError):
            ctc_gop_segmentation_free(x, [2, 2])
        longer = ctc_gop_segmentation_free(np.vstack([x, x[0]]), [1, 2])
        self.assertEqual(longer["per_phoneme"][0]["reachable_substitutions"], 1)

    def test_sway_closed_bound(self):
        upper = 2 / (math.pi - 2)
        grid = sway_sampling_grid(8, upper)
        self.assertTrue(np.all(np.diff(grid) > 0))
        self.assertAlmostEqual(float(np.diff(grid).min()), .00220607, places=7)
        with self.assertRaises(ValueError):
            sway_sampling_grid(8, upper + .01)

    def test_sway_sampling_grid_and_ode_convergence_order(self):
        g_unif = sway_sampling_grid(8, sway_coef=0.0)
        g_sway = sway_sampling_grid(8, sway_coef=-1.0)
        self.assertAlmostEqual(float(g_sway[0]), 0.0, places=12)
        self.assertAlmostEqual(float(g_sway[-1]), 1.0, places=12)
        self.assertTrue(np.all(np.diff(g_sway) > 0.0))
        # Sway s=-1 concentrates grid earlier than uniform (mean grid < 0.5)
        self.assertLess(float(np.mean(g_sway)), float(np.mean(g_unif)))
        with self.assertRaises(ValueError):
            sway_sampling_grid(8, sway_coef=-1.1)

        # Verify Euler O(h) vs Midpoint O(h^2) on analytical ODE dx/dtau = x -> x(1) = e * x(0)
        vel_exp = lambda x, _tau: x
        x0 = np.array([1.0, -2.0])
        exact = math.e * x0
        e16 = np.linalg.norm(integrate_ode_trajectory(vel_exp, x0, np.linspace(0, 1, 17), method="euler")["endpoint"] - exact)
        e32 = np.linalg.norm(integrate_ode_trajectory(vel_exp, x0, np.linspace(0, 1, 33), method="euler")["endpoint"] - exact)
        m16 = np.linalg.norm(integrate_ode_trajectory(vel_exp, x0, np.linspace(0, 1, 17), method="midpoint")["endpoint"] - exact)
        m32 = np.linalg.norm(integrate_ode_trajectory(vel_exp, x0, np.linspace(0, 1, 33), method="midpoint")["endpoint"] - exact)
        self.assertAlmostEqual(math.log2(e16 / e32), 1.0, delta=0.06)
        self.assertAlmostEqual(math.log2(m16 / m32), 2.0, delta=0.06)

    def test_cfg_identities_and_overshoot_monotonicity(self):
        vc = np.array([2.0, -1.0])
        vu = np.array([0.5, 0.5])
        self.assertTrue(np.allclose(cfg_guided_velocity(vc, vu, 0.0), vu, atol=1e-15))
        self.assertTrue(np.allclose(cfg_guided_velocity(vc, vu, 1.0), vc, atol=1e-15))
        self.assertTrue(np.allclose(cfg_guided_velocity(vc, vu, 3.0), np.array([5.0, -4.0]), atol=1e-15))

        # Multi-condition CFG reduces to v(c_txt, c_spk) at w_txt=1, w_spk=1
        v_t = np.array([1.0, 0.0])
        v_ts = np.array([1.5, -0.5])
        self.assertTrue(np.allclose(multi_condition_cfg_velocity(vu, v_t, v_ts, 1.0, 1.0), v_ts, atol=1e-15))

        means = np.array([[1.2, -0.8], [-1.1, 1.2], [-0.9, -1.0], [0.8, 0.9]])
        probe = cfg_overshoot_probe(
            np.array([-0.2, 0.2]), means[0], means, w_values=(1.0, 2.0, 8.0), cond_blur=0.40
        )
        # Sweet spot w=2 closer to target than w=1 and w=8; w=8 has highest radial overshoot
        self.assertLess(probe[1]["dist_to_target"], probe[0]["dist_to_target"])
        self.assertLess(probe[1]["dist_to_target"], probe[2]["dist_to_target"])
        self.assertGreater(probe[2]["radial_overshoot"], probe[1]["radial_overshoot"])

    def test_maskgct_and_pre_tts_hygiene_and_g2p(self):
        mg = maskgct_iterative_unmask_schedule(seq_len=64, n_rounds=8, schedule="cosine")
        self.assertEqual(mg["final_masked"], 0)
        self.assertEqual(sum(mg["unmasked_per_round"]), 64)

        raw = "# 标题\n**重要**：访问 https://demo.ai/v1，费用 $120.5，日期 2026-12-07。\n```py\nx=1\n```"
        san = sanitize_pre_tts_text(raw, lang="zh")
        self.assertEqual(san["residual_non_speakable_glyphs"], 0)
        self.assertIn("美元", san["spoken_text"])
        self.assertIn("二零二六年十二月七日", san["spoken_text"])
        self.assertNotIn("https://", san["spoken_text"])

        # forbidden_tokens exact renormalization identity
        z = np.array([1.5, 2.5, 3.0, 0.5])
        fm = apply_forbidden_tokens_mask(z, forbidden_ids=[2, 3])
        self.assertEqual(fm["forbidden_mass_after"], 0.0)
        self.assertLess(fm["renorm_identity_err"], 1e-14)
        with self.assertRaises(ValueError):
            apply_forbidden_tokens_mask(z, forbidden_ids=[0, 1, 2, 3])

        # Polyphone disambiguation + inline override + g2pW candidate mask
        poly = disambiguate_mandarin_polyphones("银行并行，重[chóng]庆")
        readings = [(r["char"], r["pinyin"]) for r in poly["resolved"]]
        self.assertEqual(readings, [("行", "háng"), ("行", "xíng"), ("重", "chóng")])

        g2pw = g2pw_candidate_weighted_softmax(
            np.array([0.1, 2.0, 1.0, 9.0]), np.array([False, True, True, False])
        )
        self.assertEqual(g2pw["pred_unconstrained"], 3)
        self.assertEqual(g2pw["pred_g2pw"], 1)
        self.assertEqual(g2pw["invalid_mass_g2pw"], 0.0)

        # P1-02 / P1-10 regressions across both Ch06 modules:
        # 1. g2pW ignores w=0 candidates when shifting by m_max
        g2pw_z = g2pw_candidate_weighted_softmax(
            np.array([1000.0, 2.0, 1.0]),
            np.array([True, True, True]),
            prior_weights=np.array([0.0, 1.0, 1.0]),
        )
        self.assertEqual(float(g2pw_z["probs_g2pw"][0]), 0.0)
        self.assertAlmostEqual(float(g2pw_z["probs_g2pw"][1]), 1.0 / (1.0 + math.exp(-1.0)), places=12)

        # 2. apply_forbidden_tokens_mask renorm identity holds on dominant forbidden logit & tiny temperature
        fm_dom = apply_forbidden_tokens_mask(np.array([1.0, 2.0, 1000.0]), forbidden_ids=[2])
        self.assertEqual(fm_dom["forbidden_mass_after"], 0.0)
        self.assertLess(fm_dom["renorm_identity_err"], 1e-13)
        fm_tiny = apply_forbidden_tokens_mask(
            np.array([1.0, 2.0, 5.0]), forbidden_ids=[2], temperature=1e-310
        )
        self.assertTrue(np.all(np.isfinite(fm_tiny["probs_masked"])))
        self.assertTrue(np.allclose(fm_tiny["probs_masked"], [0.0, 1.0, 0.0], atol=1e-15))

        # 3. repetition_aware_sampling_logits tiny temperature no NaN
        rep_tiny = repetition_aware_sampling_logits(
            np.array([1.0, 5.0, 2.0, 0.5]), recent_tokens=[1, 1], temperature=1e-310
        )
        self.assertTrue(np.all(np.isfinite(rep_tiny["probs_before"])))
        self.assertTrue(np.all(np.isfinite(rep_tiny["probs_after"])))
        self.assertTrue(np.allclose(rep_tiny["probs_after"], [0.0, 0.0, 1.0, 0.0], atol=1e-15))

        # 4. marginal_gmm_ot_velocity guard at tau=1, target_std=0, sigma_min=0
        means_dirac = np.array([[1.0, 0.0], [-1.0, 0.0]])
        v_dirac = marginal_gmm_ot_velocity(
            np.array([1.0, 0.0]), 1.0, means_dirac, target_std=0.0, sigma_min=0.0
        )
        self.assertTrue(np.all(np.isfinite(v_dirac)))
        self.assertTrue(np.allclose(v_dirac, [1.0, 0.0], atol=1e-12))


class TestChapter06ExperimentsAndAudio(unittest.TestCase):
    def test_all_18_experiments_fast_and_deterministic(self):
        t0 = time.perf_counter()
        res1 = run_all_experiments()
        elapsed = time.perf_counter() - t0
        res2 = run_all_experiments()

        expected_keys = [f"E05-{i:02d}" for i in range(1, 19)]
        self.assertEqual(sorted(res1.keys()), expected_keys)
        self.assertEqual(res1, res2)
        self.assertLessEqual(elapsed, 5.0, f"Chapter 6 experiments took {elapsed:.3f} s (> 5.0 s budget)")

        # Spot-check key quantitative properties (non-circular)
        self.assertAlmostEqual(res1["E05-01"]["max_entropy_bits"], 5.0, places=4)
        self.assertTrue(res1["E05-01"]["loop_below_half_bit_trigger"])
        self.assertGreater(res1["E05-01"]["healthy_step0_bits"], res1["E05-01"]["loop_step8_bits"] + 2.5)
        self.assertEqual(res1["E05-01"]["rep_tok1_prob_after"], 0.0)
        self.assertEqual(res1["E05-04"]["qwen3_12hz_ttfa_ms"], 97.0)
        self.assertLess(res1["E05-05"]["grad_fd_err"], 1e-9)
        self.assertGreater(res1["E05-06"]["midpoint_empirical_order"], res1["E05-06"]["euler_empirical_order"])
        self.assertGreater(res1["E05-07"]["sway_err_reduction_pct"], 0.0)
        self.assertLess(res1["E05-08"]["w2_dist"], res1["E05-08"]["w1_dist"])
        self.assertGreater(res1["E05-08"]["w8_overshoot"], res1["E05-08"]["w3_overshoot"])
        self.assertEqual(res1["E05-10"]["residual_non_speakable_glyphs"], 0)
        self.assertEqual(res1["E05-11"]["forbidden_mass_after"], 0.0)
        self.assertEqual(res1["E05-12"]["invalid_mass_g2pw"], 0.0)
        self.assertTrue(res1["E05-16"]["unedited_preserved_exact"])
        self.assertLess(res1["E05-17"]["fa_shift_vowel"], -1.0)
        self.assertGreater(res1["E05-17"]["sf_shift_vowel"], -0.05)

    def test_worked_entropy_and_rewards(self):
        paper = _run_e06_01()["worked_example"]
        expected = [-p * math.log(p) - (1-p) * math.log((1-p) / 15) for p in (.72, .14, .96)]
        np.testing.assert_allclose(paper["nats"], expected, atol=5e-5, rtol=0)
        np.testing.assert_allclose(paper["bits"], np.array(expected) / math.log(2), atol=5e-5, rtol=0)
        self.assertEqual(paper["spike_steps"], [4])
        self.assertEqual(paper["loop_steps"], [8, 9, 10, 11])
        scores = _run_e06_18()["scores"]
        for key, values in (("balanced", (.9186, .7078, .6661)),
                            ("wer_heavy", (.9760, .9505, .7509)),
                            ("wer_only", (.985, .995, .780))):
            self.assertEqual(tuple(scores[key][n] for n in ("healthy", "robotic", "loop")), values)

    def test_pre_export_overdrive_control(self):
        diagnostics = {}
        synthesize_all_ch06_assets(cfg_diagnostics=diagnostics)
        name = "ch06_cfg_w8_overshoot.wav"
        d = diagnostics[name]
        self.assertEqual(d["overdrive"], 2.35)
        self.assertEqual(d["mean_ode_overshoot"], .4822)
        self.assertAlmostEqual(d["above_limit_fraction"], 5509 / 38400)
        self.assertAlmostEqual(d["post_fade_threshold_fraction"], 5515 / 38400)
        self.assertAlmostEqual(d["control_threshold_fraction"], 10 / 38400)
        with wave.open(str(AUDIO_DIR / name)) as f:
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float)
        self.assertEqual(len(samples), 38400)
        self.assertLess(np.max(np.abs(samples)), 32767)
        self.assertEqual(d["pcm_full_scale_count"], 0)
        self.assertAlmostEqual(d["pcm_peak_dbfs"], 20 * math.log10(.88), places=3)

    def test_deterministic_audio_and_shared_gains(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        files = {item["filename"]: item for item in manifest["files"]}
        self.assertEqual(tuple(files.keys()), EXPECTED_WAVS)

        # Group A shared export gain & authentic prosody ordering (happy RMS > neutral > sad)
        g_pros = {files[f]["export_gain"] for f in EXPECTED_WAVS[:3]}
        self.assertEqual(len(g_pros), 1)
        self.assertGreater(files["ch06_prosody_happy_high_f0.wav"]["rms_dbfs"],
                           files["ch06_prosody_neutral.wav"]["rms_dbfs"])
        self.assertGreater(files["ch06_prosody_neutral.wav"]["rms_dbfs"],
                           files["ch06_prosody_sad_slow.wav"]["rms_dbfs"])

        # P2-01: Sad-slow genuinely has darker spectrum (lower centroid < 1840 Hz) than happy-fast
        def _mag_centroid_hz(path) -> float:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                x = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32767.0
            mag = np.abs(np.fft.rfft(x))
            freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
            return float(np.sum(freqs * mag) / np.sum(mag))

        cent_happy = _mag_centroid_hz(AUDIO_DIR / "ch06_prosody_happy_high_f0.wav")
        cent_sad = _mag_centroid_hz(AUDIO_DIR / "ch06_prosody_sad_slow.wav")
        self.assertLess(cent_sad, cent_happy)
        self.assertLess(cent_sad, 1840.0)

        # Group B shared export gain & authentic CFG overshoot distortion at w=8
        g_cfg = {files[f]["export_gain"] for f in EXPECTED_WAVS[3:]}
        self.assertEqual(len(g_cfg), 1)
        self.assertEqual(files["ch06_cfg_w3_balanced.wav"]["waveform_clip_fraction"], 0.0)
        self.assertGreater(files["ch06_cfg_w8_overshoot.wav"]["waveform_clip_fraction"], 0.05)
        self.assertGreater(files["ch06_cfg_w8_overshoot.wav"]["high_band_energy_ratio"],
                           files["ch06_cfg_w3_balanced.wav"]["high_band_energy_ratio"])


if __name__ == "__main__":
    unittest.main()
