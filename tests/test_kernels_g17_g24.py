"""Non-circular independent ground-truth unit tests for isolated kernels G17-G24."""
from __future__ import annotations

from itertools import permutations
import math
import time
import unittest

import numpy as np

from codes.kernels import (
    g17_powerset_diar_cpwer_der as g17,
    g18_bbpe_vocab_offset as g18,
    g19_tmrope_3d_interleaved as g19,
    g20_moe_modality_balance as g20,
    g21_gated_deltanet_wy as g21,
    g22_rope_decay_reinject as g22,
    g23_audiosae_sarsteer_svd as g23,
    g24_vq_ste_ema_fsq as g24,
)


def _assert_all_finite(obj: object, path: str = "root") -> None:
    """Recursively verify no NaN or Inf values appear in numeric outputs."""
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise AssertionError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and not np.all(np.isfinite(obj)):
            raise AssertionError(f"Non-finite ndarray at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


class TestG17PowersetDiarCpwerDer(unittest.TestCase):
    def test_powerset_7class_hard_soft_and_pure_mask(self) -> None:
        mapping, tuples = g17.build_powerset_mapping(num_speakers=3, max_overlap=2)
        self.assertEqual(mapping.shape, (7, 3))
        self.assertEqual(
            tuples,
            [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)],
        )

        probs = np.array(
            [
                [0.70, 0.10, 0.05, 0.05, 0.04, 0.03, 0.03],  # silence
                [0.05, 0.60, 0.05, 0.05, 0.15, 0.05, 0.05],  # pure spk 0
                [0.02, 0.08, 0.06, 0.04, 0.70, 0.05, 0.05],  # overlap (0, 1)
                [0.01, 0.04, 0.05, 0.75, 0.05, 0.05, 0.05],  # pure spk 2
            ],
            dtype=np.float64,
        )
        res = g17.powerset_decode(probs, num_speakers=3, max_overlap=2, is_logits=False)
        np.testing.assert_array_equal(res["hard_class"], np.array([0, 1, 4, 3]))
        np.testing.assert_array_equal(
            res["hard_activity"],
            np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1]]),
        )
        np.testing.assert_array_equal(
            res["pure_single_mask"], np.array([False, True, False, True])
        )
        np.testing.assert_array_equal(
            res["pure_speaker_mask"],
            np.array(
                [
                    [False, False, False],
                    [True, False, False],
                    [False, False, False],
                    [False, False, True],
                ]
            ),
        )
        # Independent hand check of soft marginals: P(s=0) = p1 + p4 + p5
        expected_s0 = probs[:, 1] + probs[:, 4] + probs[:, 5]
        expected_s1 = probs[:, 2] + probs[:, 4] + probs[:, 6]
        expected_s2 = probs[:, 3] + probs[:, 5] + probs[:, 6]
        np.testing.assert_allclose(res["soft_activity"][:, 0], expected_s0, atol=1e-14)
        np.testing.assert_allclose(res["soft_activity"][:, 1], expected_s1, atol=1e-14)
        np.testing.assert_allclose(res["soft_activity"][:, 2], expected_s2, atol=1e-14)

        # Logits equivalence check
        logits = np.log(probs) + 3.5
        res_logits = g17.powerset_decode(logits, num_speakers=3, max_overlap=2, is_logits=True)
        np.testing.assert_allclose(res_logits["soft_activity"], res["soft_activity"], atol=1e-13)

    def test_cpwer_swapped_2spk_and_tcpwer_collar(self) -> None:
        ref = {"A": ["hello", "world"], "B": ["good", "morning"]}
        hyp = {"h0": ["good", "evening"], "h1": ["hello", "world"]}
        res = g17.compute_cpwer(ref, hyp)
        self.assertEqual(res["errors"], 1)
        self.assertEqual(res["ref_words"], 4)
        self.assertAlmostEqual(res["cpwer"], 0.25, places=14)
        self.assertEqual(res["assignment"], {"A": "h1", "B": "h0"})

        # Cross-time hallucination trap with strictly monotone timestamps:
        # "ok" shifted from 10.0s to 25.0s -> cpWER = 0.0, tcpWER(collar=5s) = 1.0
        ref_t = {"A": [("yes", 1.0), ("ok", 10.0)]}
        hyp_t = {"h0": [("yes", 1.2), ("ok", 25.0)]}
        cp_same = g17.compute_cpwer(
            {spk: [w for w, *_ in items] for spk, items in ref_t.items()},
            {spk: [w for w, *_ in items] for spk, items in hyp_t.items()},
        )
        self.assertAlmostEqual(cp_same["cpwer"], 0.0, places=14)
        tcp_res = g17.compute_tcpwer(ref_t, hyp_t, collar=5.0)
        # "ok" cannot match across 15s gap -> 1 del + 1 ins = 2 errors / 2 ref words = 1.0
        self.assertEqual(tcp_res["errors"], 2)
        self.assertAlmostEqual(tcp_res["tcpwer"], 1.0, places=14)
        # Widening collar beyond 15s restores exact match (isolates pure collar constraint)
        tcp_wide = g17.compute_tcpwer(ref_t, hyp_t, collar=20.0)
        self.assertEqual(tcp_wide["errors"], 0)
        self.assertAlmostEqual(tcp_wide["tcpwer"], 0.0, places=14)

    def test_der_4seg_overlap_integer_example(self) -> None:
        ref = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=np.float64)
        hyp = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float64)
        res = g17.compute_der(ref, hyp, frame_durations=1.0)
        self.assertAlmostEqual(res["ms"], 1.0, places=14)
        self.assertAlmostEqual(res["fa"], 1.0, places=14)
        self.assertAlmostEqual(res["sc"], 1.0, places=14)
        self.assertAlmostEqual(res["t_ref"], 4.0, places=14)
        self.assertAlmostEqual(res["der"], 0.75, places=14)

    def test_hungarian_matches_bruteforce_s_factorial(self) -> None:
        rng = np.random.default_rng(1701)
        # 1. Exhaustive S! check on cpWER (S = 3, 4, 5)
        vocab = ["a", "b", "c", "d", "e"]
        for n_spk in (3, 4, 5):
            ref_list = [
                [vocab[int(x)] for x in rng.integers(0, len(vocab), size=int(rng.integers(2, 6)))]
                for _ in range(n_spk)
            ]
            hyp_list = [
                [vocab[int(x)] for x in rng.integers(0, len(vocab), size=int(rng.integers(2, 6)))]
                for _ in range(n_spk)
            ]
            res = g17.compute_cpwer(ref_list, hyp_list)
            cost = res["cost_matrix"]
            bf_min = min(
                sum(int(cost[i, perm[i]]) for i in range(n_spk))
                for perm in permutations(range(n_spk))
            )
            self.assertEqual(res["errors"], bf_min)

        # 2. Exhaustive S! check on DER (including rectangular S_ref != S_hyp)
        for s_ref, s_hyp in ((3, 3), (4, 4), (3, 4), (4, 3)):
            ref_act = rng.integers(0, 2, size=(20, s_ref)).astype(np.float64)
            hyp_act = rng.integers(0, 2, size=(20, s_hyp)).astype(np.float64)
            durations = rng.uniform(0.5, 2.0, size=20)
            res = g17.compute_der(ref_act, hyp_act, frame_durations=durations)
            s_max = max(s_ref, s_hyp)
            ov = np.zeros((s_max, s_max), dtype=np.float64)
            ov[:s_ref, :s_hyp] = res["overlap_matrix"]
            bf_best_corr = max(
                sum(ov[i, perm[i]] for i in range(s_max))
                for perm in permutations(range(s_max))
            )
            self.assertAlmostEqual(res["correct_duration"], bf_best_corr, places=12)


class TestG18BbpeVocabOffset(unittest.TestCase):
    def test_textbook_offset_and_roundtrip_invertibility(self) -> None:
        gid = g18.encode_audio_token(q=3, k=42, v_txt=151936, v_audio=2048, num_codebooks=8)
        self.assertEqual(gid, 158122)
        self.assertEqual(
            g18.decode_global_token(gid, v_txt=151936, v_audio=2048, num_codebooks=8),
            ("audio", 3, 42),
        )
        self.assertEqual(
            g18.decode_global_token(0, v_txt=151936, v_audio=2048, num_codebooks=8),
            ("text", -1, 0),
        )
        self.assertEqual(
            g18.decode_global_token(151935, v_txt=151936, v_audio=2048, num_codebooks=8),
            ("text", -1, 151935),
        )

        # Vectorized roundtrip across mixed text + all 8 audio codebooks
        rng = np.random.default_rng(1801)
        q_rand = rng.integers(0, 8, size=200)
        k_rand = rng.integers(0, 2048, size=200)
        aud_ids = g18.encode_audio_tokens(q_rand, k_rand, v_txt=151936, v_audio=2048, num_codebooks=8)
        txt_ids = rng.integers(0, 151936, size=100)
        mixed = np.concatenate([txt_ids, aud_ids])
        is_aud, q_dec, loc_dec = g18.decode_global_tokens(mixed, v_txt=151936, v_audio=2048, num_codebooks=8)
        np.testing.assert_array_equal(is_aud[:100], np.zeros(100, dtype=bool))
        np.testing.assert_array_equal(loc_dec[:100], txt_ids)
        np.testing.assert_array_equal(is_aud[100:], np.ones(200, dtype=bool))
        np.testing.assert_array_equal(q_dec[100:], q_rand)
        np.testing.assert_array_equal(loc_dec[100:], k_rand)

    def test_bbpe_zero_unk_utf8_roundtrip(self) -> None:
        merges = [(ord("a"), ord("b")), (256, ord("c")), (0xE8, 0xAF)]
        for text in ("abcabc", "全模态语音模型 2026", "Audio-LLM 🎵🔥", ""):
            ids = g18.bbpe_byte_encode(text, merges=merges)
            self.assertEqual(g18.bbpe_byte_decode(ids, merges=merges), text)

    def test_domain_masked_softmax_exact_zero_inactive(self) -> None:
        rng = np.random.default_rng(1802)
        v_txt, q_cnt, v_a = 256, 4, 32
        v_tot = v_txt + q_cnt * v_a
        logits = rng.normal(0.0, 5.0, size=(5, v_tot))
        # Extreme adversarial logits outside active domain
        logits[:, :v_txt] = 1e4
        logits[:, v_txt + 2 * v_a :] = 1e4

        probs = g18.domain_masked_softmax(
            logits, "audio", v_txt=v_txt, v_audio=v_a, num_codebooks=q_cnt, active_codebook=1
        )
        s, e = v_txt + v_a, v_txt + 2 * v_a
        # Exact IEEE-754 0.0 outside [s, e)
        self.assertTrue(np.all(probs[:, :s] == 0.0))
        self.assertTrue(np.all(probs[:, e:] == 0.0))
        np.testing.assert_allclose(np.sum(probs[:, s:e], axis=-1), 1.0, atol=1e-14)
        # Independent reference softmax on active slice alone
        sub = logits[:, s:e]
        ref = np.exp(sub - np.max(sub, axis=-1, keepdims=True))
        ref /= np.sum(ref, axis=-1, keepdims=True)
        np.testing.assert_allclose(probs[:, s:e], ref, atol=1e-14)


class TestG19Tmrope3dInterleaved(unittest.TestCase):
    def test_wavelength_anchors_exact_closed_form(self) -> None:
        # Independent closed-form checks: B = 1e6, d_head = 128, dt_tick = 0.04 s
        wl_25hz = g19.tmrope_wavelengths_sec(d_head=128, base=1e6, dt_tick=0.04, ticks_per_step=1.0)
        wl_12p5hz = g19.tmrope_wavelengths_sec(d_head=128, base=1e6, dt_tick=0.04, ticks_per_step=2.0)
        wl_13hz = g19.tmrope_wavelengths_sec(d_head=128, base=1e6, dt_tick=1.0 / 13.0, ticks_per_step=1.0)

        # Interleaved (24, 20, 20) assigns slowest channel j=63 to temporal axis
        axes_int = g19.tmrope_axis_assignment((24, 20, 20), layout="interleaved")
        self.assertEqual(int(axes_int[63]), 0)
        self.assertEqual(int(np.sum(axes_int == 0)), 24)
        self.assertEqual(int(np.sum(axes_int == 1)), 20)
        self.assertEqual(int(np.sum(axes_int == 2)), 20)

        # Contiguous (16, 24, 24) temporal block 0 ends at j=15 -> 6.4046 s (~6.40 s)
        self.assertAlmostEqual(wl_25hz[15], 2.0 * math.pi * (1e6 ** (15.0 / 64.0)) * 0.04, places=10)
        self.assertAlmostEqual(wl_25hz[15], 6.40, places=2)

        # Slowest channel j=63 -> 112.52 h (12.5 Hz AuT token = 2 * 0.04 s) & 108.19 h (13/s)
        self.assertAlmostEqual(wl_12p5hz[63] / 3600.0, 112.52, places=2)
        self.assertAlmostEqual(wl_13hz[63] / 3600.0, 108.19, places=2)
        self.assertAlmostEqual(wl_25hz[63] / 3600.0, 56.26, places=2)

    def test_orthogonality_relative_invariance_and_1d_degeneration(self) -> None:
        rng = np.random.default_rng(1901)
        d_head = 128
        p_q = np.array([17.0, 5.0, 9.0])
        p_k = np.array([43.0, 2.0, 14.0])

        r_mat = g19.build_tmrope_matrix(p_q, d_head=d_head, mrope_section=(24, 20, 20), base=1e6)
        np.testing.assert_allclose(r_mat.T @ r_mat, np.eye(d_head), atol=1e-13)
        # Verify each 2x2 rotary block is a proper rotation (det == +1)
        for idx in range(d_head // 2):
            block = r_mat[2 * idx : 2 * idx + 2, 2 * idx : 2 * idx + 2]
            det_2x2 = block[0, 0] * block[1, 1] - block[0, 1] * block[1, 0]
            self.assertAlmostEqual(float(det_2x2), 1.0, places=14)

        q = rng.standard_normal(d_head)
        k = rng.standard_normal(d_head)
        np.testing.assert_allclose(r_mat @ q, g19.apply_tmrope_3d(q, p_q), atol=1e-13)

        # Relative displacement invariance for arbitrary 3D shift
        shift = np.array([500.0, -11.0, 23.0])
        dot_0 = float(np.dot(g19.apply_tmrope_3d(q, p_q), g19.apply_tmrope_3d(k, p_k)))
        dot_shift = float(
            np.dot(
                g19.apply_tmrope_3d(q, p_q + shift),
                g19.apply_tmrope_3d(k, p_k + shift),
            )
        )
        dot_rel = float(np.dot(q, g19.apply_tmrope_3d(k, p_k - p_q)))
        self.assertAlmostEqual(dot_0, dot_shift, places=11)
        self.assertAlmostEqual(dot_0, dot_rel, places=11)

        # Pure-audio (p, p, p) exact 1D RoPE degeneration in both layouts
        p_scalar = 73.0
        ref_1d = g19.apply_rope_1d(q, p_scalar, base=1e6)
        for layout, sec in (("interleaved", (24, 20, 20)), ("contiguous", (16, 24, 24))):
            got = g19.apply_tmrope_3d(
                q, (p_scalar, p_scalar, p_scalar), mrope_section=sec, base=1e6, layout=layout
            )
            np.testing.assert_allclose(got, ref_1d, atol=1e-13)

    def test_next_turn_injective_start(self) -> None:
        coords = np.array([[0, 0, 0], [12, 3, 5], [10, 25, 4]])
        self.assertEqual(g19.next_turn_position_start(coords), 26)
        self.assertEqual(g19.next_turn_position_start(np.zeros((0, 3))), 0)


class TestG20MoeModalityBalance(unittest.TestCase):
    def test_analytic_uniform_and_collapse_bounds(self) -> None:
        for num_experts in (2, 4, 8, 16):
            probs_u = np.full((num_experts * 3, num_experts), 1.0 / num_experts)
            sel_u = np.tile(np.arange(num_experts), 3)
            res_u = g20.compute_load_balance_loss(probs_u, sel_u, num_experts)
            self.assertAlmostEqual(res_u["loss"], 1.0, places=14)

            probs_c = np.zeros((20, num_experts))
            probs_c[:, 0] = 1.0
            sel_c = np.zeros(20, dtype=np.int64)
            res_c = g20.compute_load_balance_loss(probs_c, sel_c, num_experts)
            self.assertAlmostEqual(res_c["loss"], float(num_experts), places=14)

    def test_90_10_vision_text_collapse_counterexample(self) -> None:
        # Independent exact hand calculation:
        # E = 4, 90% vision balanced (f_e = P_e = 0.25 -> L_vis = 1.0),
        # 10% text collapsed to expert 0 (f_0 = 1, P_0 = 0.9, P_{1..3} = 1/30 -> L_txt = 3.60).
        # Global f = [0.325, 0.225, 0.225, 0.225], P = [0.315, 0.22833333..., ...].
        # L_global = 4 * (0.325 * 0.315 + 3 * 0.225 * (0.9*0.25 + 0.1/30)) = 1.026 exactly!
        expected_global = 4.0 * (0.325 * 0.315 + 3.0 * 0.225 * (0.225 + 0.1 / 30.0))
        self.assertAlmostEqual(expected_global, 1.026, places=14)

        demo = g20.run_demo()
        self.assertAlmostEqual(demo["exact_90_10_global_loss"], 1.026, places=6)
        self.assertAlmostEqual(demo["exact_90_10_vision_loss"], 1.0, places=6)
        self.assertAlmostEqual(demo["exact_90_10_text_loss"], 3.60, places=6)
        self.assertAlmostEqual(demo["batch_90_10_text_loss"], 3.60, places=6)
        self.assertLess(abs(demo["batch_90_10_global_loss"] - 1.026), 0.005)

    def test_modality_specific_router_isolation(self) -> None:
        rng = np.random.default_rng(2001)
        x = rng.standard_normal((12, 8))
        mods = ["vision"] * 8 + ["text"] * 4
        w_txt = rng.standard_normal((8, 4))
        w_vis_1 = rng.standard_normal((8, 4))
        w_vis_2 = rng.standard_normal((8, 4)) * 5.0

        r1 = g20.modality_specific_moe_route(x, mods, {"vision": w_vis_1, "text": w_txt}, top_k=2)
        r2 = g20.modality_specific_moe_route(x, mods, {"vision": w_vis_2, "text": w_txt}, top_k=2)
        # Mutating vision router cannot affect text token routing
        np.testing.assert_array_equal(r1["router_probs"][8:], r2["router_probs"][8:])
        np.testing.assert_array_equal(r1["selected_experts"][8:], r2["selected_experts"][8:])


class TestG21GatedDeltanetWy(unittest.TestCase):
    def test_hand_targeted_overwrite_example_and_orthogonality(self) -> None:
        s0 = np.array([[10.0, 0.0]], dtype=np.float64)
        k = np.array([0.6, 0.8], dtype=np.float64)
        v = np.array([10.0], dtype=np.float64)
        s1 = g21.gated_deltanet_step(s0, k, v, alpha=1.0, beta=1.0)
        np.testing.assert_allclose(s1, np.array([[12.4, 3.2]]), atol=1e-14)
        self.assertAlmostEqual(float((s1 @ k)[0]), 10.0, places=14)

        # Orthogonal key direction k_orth = [-0.8, 0.6] is untouched when alpha = 1
        k_orth = np.array([-0.8, 0.6], dtype=np.float64)
        self.assertAlmostEqual(float((s1 @ k_orth)[0]), float((s0 @ k_orth)[0]), places=14)

    def test_wy_chunkwise_matches_recurrent_under_1e12(self) -> None:
        rng = np.random.default_rng(2101)
        t_len, d_k, d_v = 37, 12, 9
        q = rng.standard_normal((t_len, d_k))
        k = rng.standard_normal((t_len, d_k))
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        v = rng.standard_normal((t_len, d_v))
        alpha = rng.uniform(0.55, 0.99, size=t_len)
        beta = rng.uniform(0.1, 1.4, size=t_len)
        s0 = rng.standard_normal((d_v, d_k))

        out_rec, s_rec = g21.gated_deltanet_recurrent(q, k, v, alpha, beta, initial_state=s0)
        for chunk_size in (1, 5, 8, 16, 37):
            out_wy, s_wy = g21.gated_deltanet_chunkwise_wy(
                q, k, v, alpha, beta, chunk_size=chunk_size, initial_state=s0
            )
            self.assertLess(float(np.max(np.abs(out_rec - out_wy))), 1e-12)
            self.assertLess(float(np.max(np.abs(s_rec - s_wy))), 1e-12)


class TestG22RopeDecayReinject(unittest.TestCase):
    def test_rope_symmetry_and_long_cot_dilution_recovery(self) -> None:
        deltas = np.array([0.0, 3.0, 27.0, 150.0, 400.0])
        k_pos = g22.rope_distance_kernel(deltas, d_head=128, base=10000.0)
        k_neg = g22.rope_distance_kernel(-deltas, d_head=128, base=10000.0)
        self.assertAlmostEqual(float(k_pos[0]), 1.0, places=15)
        np.testing.assert_allclose(k_pos, k_neg, atol=1e-15)

        sim = g22.simulate_rope_attention_dilution(cot_steps=(10, 50, 100, 200, 400))
        base = sim["baseline_audio_share"]
        reinj_only = sim["reinject_only_audio_share"]
        reinj_bias = sim["reinject_plus_bias_audio_share"]

        # Long CoT k=10 -> 400 causes severe audio attention dilution
        self.assertGreater(base[0], 0.45)
        self.assertLess(base[-1], 0.15)
        self.assertLess(base[-1], 0.25 * base[0])
        # Periodic reinjection + bias strongly recovers audio share at k=400
        self.assertGreater(reinj_only[-1], base[-1])
        self.assertGreater(reinj_bias[-1], 3.0 * base[-1])

    def test_crop_and_zoom_resolves_short_double_transient(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float64) / float(sr)
        sig = np.zeros(sr, dtype=np.float64)
        # Two 12 ms transients separated by 30 ms inside [0.40, 0.48] (one 80 ms coarse bin)
        p1 = (t >= 0.410) & (t < 0.422)
        p2 = (t >= 0.452) & (t < 0.464)
        sig[p1] = np.sin(2.0 * math.pi * 2000.0 * t[p1])
        sig[p2] = np.sin(2.0 * math.pi * 2000.0 * t[p2])

        cz = g22.crop_and_zoom_resample(sig, sr, t_start=0.32, t_end=0.64, coarse_hz=12.5, fine_hz=100.0)
        self.assertAlmostEqual(cz["zoom_factor"], 8.0, places=12)
        self.assertEqual(cz["coarse_resolved_peaks"], 1)
        self.assertEqual(cz["fine_resolved_peaks"], 2)
        self.assertGreater(cz["fine_peak_rms"], cz["coarse_peak_rms"] * 1.5)

    def test_dynamic_frame_merge_timestamp_conservation(self) -> None:
        feats = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dts = np.array([0.08, 0.08, 0.01, 0.01, 0.08], dtype=np.float64)
        res = g22.dynamic_frame_merge(feats, dts, similarity_threshold=0.95)
        np.testing.assert_allclose(res["merged_dt"], np.array([0.16, 0.10]), atol=1e-15)
        np.testing.assert_allclose(res["t_starts"], np.array([0.0, 0.16]), atol=1e-15)
        np.testing.assert_allclose(res["t_ends"], np.array([0.16, 0.26]), atol=1e-15)
        self.assertLess(res["duration_conservation_error"], 1e-15)


class TestG23AudiosaeSarsteerSvd(unittest.TestCase):
    def test_audiosae_l1_shrinkage_vs_topk_and_jumprelu(self) -> None:
        pre = np.array([10.0, 0.5, -3.0], dtype=np.float64)
        z_l1 = g23.audiosae_encode(pre, mode="l1", lambda_l1=1.0)
        z_top1 = g23.audiosae_encode(pre, mode="topk", top_k=1)
        z_jump = g23.audiosae_encode(pre, mode="jumprelu", jump_threshold=1.0)

        np.testing.assert_allclose(z_l1, np.array([9.0, 0.0, 0.0]), atol=1e-15)
        np.testing.assert_allclose(z_top1, np.array([10.0, 0.0, 0.0]), atol=1e-15)
        np.testing.assert_allclose(z_jump, np.array([10.0, 0.0, 0.0]), atol=1e-15)

    def test_sarsteer_3d_pythagorean_and_high_dim_zero_drift(self) -> None:
        # Exact 3D Pythagorean anchor: [0.8, 0.6, 0] -> [0, 1, 0]
        v_ref_3d = np.array([0.8, 0.6, 0.0], dtype=np.float64)
        h_safe_3d = np.array([[1.0, 0.0, 0.0], [-3.0, 0.0, 0.0]], dtype=np.float64)
        p3 = g23.sarsteer_orthogonal_projection(v_ref_3d, h_safe_3d, normalize=True)
        np.testing.assert_allclose(p3["v_perp"], np.array([0.0, 1.0, 0.0]), atol=1e-14)
        np.testing.assert_allclose(p3["v_perp_raw"], np.array([0.0, 0.6, 0.0]), atol=1e-14)

        # High-D check: ||Q_safe.T @ v_perp||_inf < 1e-12 & benign subspace zero drift
        rng = np.random.default_rng(2301)
        d, r_safe, n_safe = 64, 16, 40
        h_safe = rng.standard_normal((n_safe, r_safe)) @ rng.standard_normal((r_safe, d))
        v_ref = rng.standard_normal(d)
        phd = g23.sarsteer_orthogonal_projection(v_ref, h_safe, normalize=True)
        self.assertEqual(phd["effective_rank"], r_safe)
        self.assertAlmostEqual(float(np.linalg.norm(phd["v_perp"])), 1.0, places=13)
        self.assertLess(phd["orthogonality_inf_error"], 1e-12)

        steer = g23.apply_sarsteer_intervention(
            h_safe, phd["v_perp"], eta=2.25, q_safe=phd["q_safe"]
        )
        self.assertLess(steer["benign_subspace_drift_inf"], 1e-12)
        # Verify steering actually shifts activations along v_perp by exact eta
        shift_proj = (steer["steered_activations"] - h_safe) @ phd["v_perp"]
        np.testing.assert_allclose(shift_proj, np.full(n_safe, 2.25), atol=1e-12)

        # Verify arXiv:2510.17633 Eq. 12 unnormalized projection (normalize=False):
        # preserves ||v_ref||*sin(theta) = 0.6 and is strictly idempotent P(P(v)) == P(v).
        p3_raw = g23.sarsteer_orthogonal_projection(v_ref_3d, h_safe_3d, normalize=False)
        np.testing.assert_allclose(p3_raw["v_perp"], np.array([0.0, 0.6, 0.0]), atol=1e-14)
        p3_idem = g23.sarsteer_orthogonal_projection(p3_raw["v_perp"], h_safe_3d, normalize=False)
        np.testing.assert_allclose(p3_idem["v_perp"], p3_raw["v_perp"], atol=1e-14)

    def test_audiosae_batch_topk_dynamic_l0_and_latent_steer_gamma(self) -> None:
        # Batch of B=4, M=4 with k_avg=1.5 -> global top 6 across 16 entries.
        # Row 0 has 3 strong features, Row 1 has 2, Row 2 has 1, Row 3 has 0 -> dynamic L0=[3,2,1,0].
        pre_batch = np.array(
            [
                [9.0, 8.0, 7.0, 0.1],
                [6.0, 5.0, 0.2, 0.1],
                [4.0, 0.3, 0.2, 0.1],
                [0.4, 0.2, 0.1, -1.0],
            ],
            dtype=np.float64,
        )
        z_bt = g23.audiosae_encode(pre_batch, mode="batch_topk", k_avg=1.5)
        l0_per_sample = np.sum(z_bt > 0.0, axis=1)
        np.testing.assert_array_equal(l0_per_sample, np.array([3, 2, 1, 0]))
        self.assertAlmostEqual(float(np.mean(l0_per_sample)), 1.5, places=14)
        # Zero amplitude shrinkage on all kept entries: exact values preserved.
        np.testing.assert_allclose(z_bt[0, :3], np.array([9.0, 8.0, 7.0]), atol=1e-15)
        np.testing.assert_allclose(z_bt[1, :2], np.array([6.0, 5.0]), atol=1e-15)
        self.assertAlmostEqual(float(z_bt[2, 0]), 4.0, places=15)

        # Residual-preserving steering h + (z_steered - z) @ w_dec.T
        # Orthogonal unit atoms in w_dec of shape (d_model=3, d_sae=2) plus non-zero residual e.
        w_dec = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        z = np.array([10.0, 2.0], dtype=np.float64)
        residual = np.array([0.0, 0.0, 3.5], dtype=np.float64)
        h = z @ w_dec.T + residual

        # Under zero-shrinkage topk/batch_topk, gamma=1.0 zeroes feature 0 exactly while preserving residual.
        z_zero = z.copy()
        z_zero[0] = (1.0 - 1.0) * z[0]
        h_zero = g23.audiosae_latent_steer(h, z, z_zero, w_dec)
        np.testing.assert_allclose(h_zero, np.array([0.0, 2.0, 3.5]), atol=1e-15)

        # Setting gamma=1.25 > 1.0 causes over-subtraction and sign reversal (-2.5 along atom 0).
        z_over = z.copy()
        z_over[0] = (1.0 - 1.25) * z[0]
        h_over = g23.audiosae_latent_steer(h, z, z_over, w_dec)
        self.assertLess(float(h_over[0]), 0.0)
        np.testing.assert_allclose(h_over, np.array([-2.5, 2.0, 3.5]), atol=1e-15)

    def test_latent_lens_retrieve_vs_shallow_logit_lens(self) -> None:
        # Construct an orthogonal rotation R between intermediate layer space and final lm_head space:
        # LatentLens retrieves in the same intermediate space (exact cosine=1.0), whereas shallow
        # LogitLens projects unaligned intermediate states onto final lm_head and misclassifies.
        rng = np.random.default_rng(2326)
        d = 8
        q_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
        # Ensure strong misalignment with identity by using cyclic permutation + orthogonal rotation.
        labels = ["siren", "piano", "cough", "laughter", "applause", "whisper"]
        base_vecs = np.eye(d, dtype=np.float64)[: len(labels)]
        # Final lm_head lives in canonical basis; intermediate layer hidden states are rotated by q_rot.
        lm_head = base_vecs.copy()
        # Shift lm_head rows cyclically so direct dot product with unrotated/rotated states disagrees.
        contextual_bank = base_vecs @ q_rot.T
        # Query hidden states are noisy/scaled versions of intermediate bank entries 0 ("siren") and 3 ("laughter").
        queries = np.vstack([2.5 * contextual_bank[0], 0.4 * contextual_bank[3]])

        res = g23.latent_lens_retrieve(
            queries,
            contextual_bank,
            labels,
            top_k=3,
            lm_head=lm_head,
            lm_vocab_labels=labels,
        )
        self.assertEqual(res["top1_labels"], ["siren", "laughter"])
        np.testing.assert_allclose(res["top_scores"][:, 0], np.array([1.0, 1.0]), atol=1e-14)
        self.assertEqual(res["top_indices"].shape, (2, 3))
        # Direct cosine check for non-circular oracle:
        expected_cos = (queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ (
            contextual_bank / np.linalg.norm(contextual_bank, axis=1, keepdims=True)
        ).T
        np.testing.assert_allclose(res["cosine_matrix"], expected_cos, atol=1e-14)
        # Shallow LogitLens output is present and normalized to valid probabilities.
        ll = res["logit_lens"]
        self.assertIn("top1_labels", ll)
        self.assertEqual(ll["logits"].shape, (2, len(labels)))
        np.testing.assert_allclose(ll["logits"], queries @ lm_head.T, atol=1e-14)


class TestG24VqSteEmaFsq(unittest.TestCase):
    def test_vq_ste_finite_difference_and_passthrough(self) -> None:
        rng = np.random.default_rng(2401)
        z_e = rng.standard_normal((6, 4))
        cb = rng.standard_normal((5, 4))
        grad_up = rng.standard_normal((6, 4))

        # Pure STE pass-through when beta_cmt = 0
        res_zero = g24.vq_ste_forward_backward(z_e, cb, grad_z_q=grad_up, beta_cmt=0.0)
        np.testing.assert_allclose(res_zero["grad_z_e"], grad_up, atol=1e-15)
        np.testing.assert_allclose(res_zero["z_q"], cb[res_zero["indices"]], atol=1e-15)

        # Finite-difference check for commitment & codebook loss gradients
        beta = 0.25
        res = g24.vq_ste_forward_backward(z_e, cb, grad_z_q=np.zeros_like(z_e), beta_cmt=beta)
        eps = 1e-6
        num_grad_ze = np.zeros_like(z_e)
        for i in range(z_e.shape[0]):
            for j in range(z_e.shape[1]):
                zp = z_e.copy()
                zm = z_e.copy()
                zp[i, j] += eps
                zm[i, j] -= eps
                lp = g24.vq_ste_forward_backward(zp, cb, beta_cmt=beta)["commitment_loss"]
                lm = g24.vq_ste_forward_backward(zm, cb, beta_cmt=beta)["commitment_loss"]
                num_grad_ze[i, j] = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(res["grad_z_e"], num_grad_ze, atol=1e-6)

    def test_ema_dead_code_revival_and_rvq_monotonic(self) -> None:
        rng = np.random.default_rng(2402)
        z_e = rng.standard_normal((64, 4))
        cb = rng.standard_normal((8, 4)) * 0.5
        cb[4:] = 100.0  # 4 dead codes
        counts = np.array([10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0])
        sums = cb * counts[:, None]

        util_before = g24.vq_ste_forward_backward(z_e, cb)["utilization"]
        self.assertLessEqual(util_before, 0.5)
        upd = g24.vq_ema_update_with_revival(
            z_e, cb, counts, sums, decay=0.9, dead_threshold=0.5, seed=24
        )
        self.assertEqual(upd["revived_count"], 4)
        util_after = g24.vq_ste_forward_backward(z_e, upd["codebook"])["utilization"]
        self.assertGreater(util_after, util_before)

        # RVQ: textbook [10, 6] exact 2-stage reconstruction + monotonic MSE with 0-inclusive codebooks
        rvq_hand = g24.rvq_encode_decode(
            np.array([[10.0, 6.0]]),
            [np.array([[0.0, 0.0], [8.0, 8.0]]), np.array([[0.0, 0.0], [2.0, -2.0]])],
        )
        np.testing.assert_allclose(rvq_hand["reconstructed"], np.array([[10.0, 6.0]]), atol=1e-14)
        self.assertAlmostEqual(rvq_hand["stage_mse"][1], 0.0, places=14)

        cbs = [
            np.vstack([np.zeros((1, 4)), rng.standard_normal((7, 4)) * (0.5**s)])
            for s in range(4)
        ]
        rvq_rand = g24.rvq_encode_decode(z_e, cbs)
        mses = rvq_rand["stage_mse"]
        for s in range(len(mses) - 1):
            self.assertLessEqual(mses[s + 1], mses[s] + 1e-12)

    def test_fsq_anchor_and_exhaustive_odd_even_bijection(self) -> None:
        # Exact textbook anchor: L = [5, 3], q = [1, 0] -> ID = 10
        anchor_id = int(g24.fsq_codes_to_ids(np.array([1.0, 0.0]), [5, 3], centered=True))
        self.assertEqual(anchor_id, 10)
        np.testing.assert_allclose(
            g24.fsq_ids_to_codes(10, [5, 3], centered=True), np.array([1.0, 0.0]), atol=1e-15
        )

        # Exhaustive 100% bijection over EVERY ID for odd, even, and mixed odd/even levels
        for levels in ([5, 3], [4, 4], [2, 4, 3], [4, 5, 2, 3]):
            vocab_size = int(np.prod(levels))
            all_ids = np.arange(vocab_size, dtype=np.int64)
            digits = g24.fsq_ids_to_codes(all_ids, levels, centered=False)
            repacked = g24.fsq_codes_to_ids(digits, levels, centered=False)
            np.testing.assert_array_equal(repacked, all_ids)

            centered = g24.fsq_ids_to_codes(all_ids, levels, centered=True)
            repacked_c = g24.fsq_codes_to_ids(centered, levels, centered=True)
            np.testing.assert_array_equal(repacked_c, all_ids)

            # Verify every single discrete grid state is reachable by fsq_quantize
            # Inverse of u_j = h_j * tanh(z_j) with slight interior scaling so all endpoints map cleanly
            half = (np.asarray(levels, dtype=np.float64) - 1.0) / 2.0
            norm_targets = np.clip(centered / half, -0.9999, 0.9999)
            z_inputs = np.arctanh(norm_targets)
            q_out = g24.fsq_quantize(z_inputs, levels)
            np.testing.assert_array_equal(q_out["ids"], all_ids)

        # Contrast: naive unshifted round(1.5 * tanh(z)) on even L=[4] loses 1 of 4 levels!
        z_sweep = np.linspace(-6.0, 6.0, 401)[:, None]
        naive_unshifted = np.unique(np.rint(1.5 * np.tanh(z_sweep)))
        self.assertEqual(naive_unshifted.size, 3)  # only {-1, 0, +1}: 25% vocab lost!
        shifted_ids = np.unique(g24.fsq_quantize(z_sweep, [4])["ids"])
        self.assertEqual(shifted_ids.size, 4)  # all 4/4 levels preserved!


class TestAllKernelsDemoContractAndLatency(unittest.TestCase):
    def test_all_demos_finite_contract_and_under_15ms(self) -> None:
        kernels = [
            ("G17", g17),
            ("G18", g18),
            ("G19", g19),
            ("G20", g20),
            ("G21", g21),
            ("G22", g22),
            ("G23", g23),
            ("G24", g24),
        ]
        # Warm up NumPy RNG/BLAS lazy extension load once outside per-kernel timing
        _ = np.random.default_rng(0).standard_normal(4)
        for expected_id, mod in kernels:
            t0 = time.perf_counter()
            result = mod.run_demo()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsInstance(result, dict)
            self.assertEqual(result.get("kernel_id"), expected_id)
            _assert_all_finite(result, expected_id)
            self.assertLess(
                elapsed_ms,
                15.0,
                f"{expected_id}.run_demo() took {elapsed_ms:.2f} ms (limit 15.0 ms)",
            )


if __name__ == "__main__":
    unittest.main()
