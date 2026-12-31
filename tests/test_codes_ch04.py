"""Independent unit tests for Chapter 4 pure-NumPy core modules and E06-01..E06-18."""
from __future__ import annotations

import math
import time
import unittest
import numpy as np

from codes.chapters.ch04.chapter04_experiments import run_all_experiments
from codes.chapters.ch04.core.attention_kv_cache import (
    GIB,
    MIB,
    TransformerKVSpec,
    feasible_omni_models,
    compare_deltanet_vs_additive_overwrite,
    dual_system_kv_budget,
    gated_deltanet_sequence,
    gated_deltanet_step,
    moe_param_and_flops_budget,
    sparse_topk_moe_forward,
    subsystem_kv_bytes,
    thinker_talker_bridge_fusion,
)
from codes.chapters.ch04.core.delay_pattern import (
    compare_ar_patterns,
    dual_codebook_interleave_stats,
    evaluate_two_codebook_factorization_gap,
    fixed_ratio_interleave,
    flatten_schedule,
    generalized_delay_schedule,
    make_delay_offsets,
    patch_encoder_group,
    rq_transformer_step_logprob,
    unified_vs_parallel_softmax_competition,
    verify_intraframe_causality,
)
from codes.chapters.ch04.core.rope_tmrope import (
    aria_interleave,
    compare_aria_vs_fixed_interleave,
    rope_1d_vector,
    schedule_2s_av_blocks,
    tmrope_3d_rotate,
    wallclock_tick_id,
)


class TestDelayPatternCore(unittest.TestCase):
    def test_shared_history_removes_marginal_dependence(self):
        # Both codes copy the same fair history bit. Condition first, then average.
        given = [np.diag([1., 0.]), np.diag([0., 1.])]
        gaps = [evaluate_two_codebook_factorization_gap(p)["irreducible_kl_nats"] for p in given]
        self.assertEqual(gaps, [0., 0.])
        marginal = evaluate_two_codebook_factorization_gap(sum(given) / 2)
        self.assertAlmostEqual(marginal["irreducible_kl_nats"], math.log(2))
        toy = evaluate_two_codebook_factorization_gap(np.array([[.45, .05], [.05, .45]]))
        self.assertAlmostEqual(toy["irreducible_kl_nats"], .9 * math.log(1.8) + .1 * math.log(.2))

    def test_dispatch_counterexample_and_gradient(self):
        def auxiliary(probabilities, k=1):
            n, e = probabilities.shape
            return sparse_topk_moe_forward(np.eye(n), np.log(probabilities).T,
                                           np.zeros((e, 1, n)), np.zeros((e, n, 1)), top_k=k)
        result = auxiliary(np.array([[.99, .01], [.45, .55]]))
        self.assertAlmostEqual(result["aux_load_balance_loss"], 1)
        np.testing.assert_allclose(result["mean_router_prob"], [.72, .28])
        np.testing.assert_allclose(result["dispatch_fraction"], [.5, .5])
        # Eight identical hard decisions still allow different mean soft probabilities.
        for p0 in (.20, .999):
            p = np.full((8, 8), (1 - p0) / 7)
            p[:, 0] = p0
            routed = auxiliary(p)
            np.testing.assert_array_equal(routed["dispatch_fraction"], [1.] + [0.] * 7)
            self.assertAlmostEqual(routed["aux_load_balance_loss"], 8 * p0)
        # With all experts selected, dispatch must be uniform regardless of p.
        self.assertAlmostEqual(auxiliary(np.array([[.99, .01]]), 2)["aux_load_balance_loss"], 1)

        def loss(z):
            return auxiliary(np.array([[math.exp(z), 1.]]) / (math.exp(z) + 1))["aux_load_balance_loss"]
        for z in (1, 15):
            h = 1e-4
            observed = (loss(z+h) - loss(z-h)) / (2*h)
            self.assertAlmostEqual(observed, 2 * math.exp(-z) / (1 + math.exp(-z))**2, places=9)
        self.assertLess(observed, 1e-6)

    def test_generalized_delay_and_flatten_schedules(self):
        # MusicGen linear delay T=4, Q=4 -> S = 4 + 3 = 7
        d = make_delay_offsets(4, mode="delay")
        self.assertEqual(d.tolist(), [0, 1, 2, 3])
        grid = generalized_delay_schedule(4, d)
        self.assertEqual(grid.shape, (7, 4))
        self.assertEqual(grid[0].tolist(), [0, -1, -1, -1])
        self.assertEqual(grid[3].tolist(), [3, 2, 1, 0])
        self.assertEqual(grid[6].tolist(), [-1, -1, -1, 3])

        # Moshi acoustic delay tau=1 on Q=8: CB0 un-delayed, CB1..7 delayed by 1
        dm = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=1)
        self.assertEqual(dm.tolist(), [0, 1, 1, 1, 1, 1, 1, 1])
        cm = verify_intraframe_causality(dm)
        # Only pairs (q >= 1, q' = 0) satisfy Delta_{q'} < Delta_q -> 7 pairs out of 28
        self.assertEqual(cm["covered_intraframe_pairs"], 7)
        self.assertEqual(cm["total_intraframe_pairs"], 28)
        self.assertFalse(cm["strictly_causal_all_pairs"])

        # Flatten raster order
        flat = flatten_schedule(3, 2)
        self.assertEqual(flat.tolist(), [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]])

        with self.assertRaises(ValueError):
            generalized_delay_schedule(4, [-1, 0])

    def test_parallel_independence_gap_equals_mutual_information(self):
        # Independent distribution -> irreducible KL must be exactly 0
        p_ind = np.outer([0.3, 0.7], [0.4, 0.6])
        res_ind = evaluate_two_codebook_factorization_gap(p_ind)
        self.assertAlmostEqual(res_ind["irreducible_kl_nats"], 0.0, places=12)
        self.assertAlmostEqual(res_ind["ppl_inflation_ratio"], 1.0, places=12)

        # Perfectly deterministic coupling (identity / 2) -> I(c1; c2) = 1 bit = ln(2) nats
        p_det = np.array([[0.5, 0.0], [0.0, 0.5]])
        res_det = evaluate_two_codebook_factorization_gap(p_det)
        self.assertAlmostEqual(res_det["irreducible_kl_bits"], 1.0, places=12)
        self.assertAlmostEqual(res_det["ppl_inflation_ratio"], 2.0, places=12)

    def test_rq_transformer_exact_chain_rule_and_patch_encoder(self):
        # Exhaustively sum joint prob over all (w, c0, c1) for tiny vocab V_txt=2, V_aud=2, Q=2
        rng = np.random.default_rng(123)
        h = rng.standard_normal(4)
        wt = rng.standard_normal((2, 4))
        et = rng.standard_normal((2, 3))
        wp = rng.standard_normal((2, 3, 4))
        wa = rng.standard_normal((2, 2, 3))
        ea = rng.standard_normal((2, 2, 3))
        total_prob = 0.0
        for w in range(2):
            for c0 in range(2):
                for c1 in range(2):
                    r = rq_transformer_step_logprob(h, wt, et, wp, wa, ea, w, [c0, c1])
                    total_prob += float(r["joint_frame_prob"])
        self.assertAlmostEqual(total_prob, 1.0, places=12)

        # MiMo-Audio style P=4 patch grouping on 10 frames (pads 2 frames -> 3 patches)
        codes = np.zeros((10, 8), dtype=int)
        emb = np.ones((8, 4, 6), dtype=np.float64)
        w_up = np.eye(6, dtype=np.float64)
        p_out = patch_encoder_group(codes, emb, w_up, patch_size=4)
        self.assertEqual(p_out["n_patches"], 3)
        self.assertEqual(p_out["padded_frames"], 2)
        self.assertEqual(p_out["patches_llm"].shape, (3, 6))
        # Each frame sums 8 ones -> 8.0; mean across 4 frames -> 8.0
        self.assertAlmostEqual(float(p_out["patches_llm"][0, 0]), 8.0, places=12)

    def test_interleaving_and_unified_softmax_identity(self):
        seq = fixed_ratio_interleave(13, 26, text_chunk=13, speech_chunk=26)
        self.assertEqual(len(seq), 39)
        self.assertTrue(all(k == "text" for k, _ in seq[:13]))
        self.assertTrue(all(k == "speech" for k, _ in seq[13:]))

        st = dual_codebook_interleave_stats(50.0 / 3.0, 1024, 25.0, 4096, 2, 3)
        self.assertAlmostEqual(st["sem_block_sec"], 0.12, places=12)
        self.assertAlmostEqual(st["ac_block_sec"], 0.12, places=12)
        self.assertAlmostEqual(st["period_mismatch_ms"], 0.0, places=12)

        # Exact partition identity: nll_uni - nll_sep == -log(unified_text_mass)
        lt = np.array([1.0, 0.0])
        la = np.array([0.5, 0.5, 0.5])
        comp = unified_vs_parallel_softmax_competition(lt, la, target_text_idx=0, audio_shift=1.5)
        expected_excess = -math.log(comp["unified_text_mass"])
        self.assertAlmostEqual(comp["excess_nll_nats"], expected_excess, places=12)
        self.assertGreater(comp["excess_nll_nats"], 0.0)

        # P1-06: extreme audio_shift uses log-softmax directly (no 1e-300 clamp at ~690.78)
        comp_ext = unified_vs_parallel_softmax_competition(
            np.array([1.0, 0.0]), np.array([0.0, 0.0]), target_text_idx=0, audio_shift=1000.0
        )
        self.assertGreater(comp_ext["nll_unified_nats"], 999.0)
        expected_ext_excess = 1000.0 + math.log(2.0) - math.log(math.e + 1.0)
        self.assertAlmostEqual(comp_ext["excess_nll_nats"], expected_ext_excess, places=9)


class TestTMRoPEAndARIACore(unittest.TestCase):
    def test_tmrope_1d_degeneration_orthogonality_and_3d_shift(self):
        rng = np.random.default_rng(77)
        q = rng.standard_normal(128)
        k = rng.standard_normal(128)
        # 1. Text token (n, n, n) matches 1D RoPE bit-for-bit within float tolerance
        diff = np.max(np.abs(tmrope_3d_rotate(q, (42, 42, 42)) - rope_1d_vector(q, 42)))
        self.assertLess(float(diff), 1e-13)
        # 2. Orthogonal rotation preserves Euclidean norm
        q_rot = tmrope_3d_rotate(q, (10, 3, 7))
        self.assertAlmostEqual(float(np.linalg.norm(q_rot)), float(np.linalg.norm(q)), places=12)
        # 3. Relative 3D offset invariance: inner product depends only on (p_q - p_k)
        p1, p2 = (5, 1, 2), (18, 6, 9)
        delta = (100, 11, 23)
        d_orig = float(np.dot(tmrope_3d_rotate(q, p1), tmrope_3d_rotate(k, p2)))
        d_shift = float(
            np.dot(
                tmrope_3d_rotate(q, (p1[0] + delta[0], p1[1] + delta[1], p1[2] + delta[2])),
                tmrope_3d_rotate(k, (p2[0] + delta[0], p2[1] + delta[1], p2[2] + delta[2])),
            )
        )
        self.assertAlmostEqual(d_orig, d_shift, places=11)

        with self.assertRaises(ValueError):
            tmrope_3d_rotate(q, (0, 0, 0), mrope_section=(10, 10, 10))

    def test_40ms_2s_av_block_scheduler(self):
        self.assertEqual(wallclock_tick_id(0.04, 40.0), 1)
        self.assertEqual(wallclock_tick_id(0.12, 40.0), 3)
        self.assertEqual(wallclock_tick_id(2.0, 40.0), 50)

        sched = schedule_2s_av_blocks(4.0, audio_hz=25.0, video_fps=2.0, patch_grid=(4, 4), block_sec=2.0, tick_ms=40.0)
        self.assertEqual(sched["n_blocks"], 2)
        self.assertEqual(sched["n_audio_tokens"], 100)
        self.assertEqual(sched["n_video_frames"], 8)
        self.assertEqual(sched["n_video_tokens"], 8 * 16)
        self.assertEqual(len(sched["matched_pairs"]), 8)
        self.assertEqual(sched["max_tmrope_tick_skew"], 0)
        self.assertGreater(sched["max_1d_index_gap"], 0)

        # P0-04: 12.5 Hz audio + 2.0 fps video must match ALL 4 frames and report true 1-tick (40 ms) skew
        sched_12p5 = schedule_2s_av_blocks(
            2.0, audio_hz=12.5, video_fps=2.0, patch_grid=(2, 2), block_sec=2.0, tick_ms=40.0
        )
        self.assertEqual(len(sched_12p5["matched_pairs"]), 4)
        self.assertEqual(sched_12p5["max_tmrope_tick_skew"], 1)

    def test_aria_prefix_invariant_across_regimes(self):
        for n_txt, n_sp in [(10, 35), (40, 15), (13, 26), (1, 9), (9, 1), (25, 25)]:
            res = aria_interleave(list(range(n_txt)), list(range(n_sp)))
            self.assertEqual(len(res["sequence"]), n_txt + n_sp)
            self.assertTrue(res["prefix_invariant_holds"])
            self.assertLessEqual(float(res["max_prefix_ratio"]), (n_sp / n_txt) + 1e-9)

        cmp_res = compare_aria_vs_fixed_interleave(40, 50, fixed_text_chunk=1, fixed_speech_chunk=2)
        self.assertEqual(cmp_res["aria_max_overshoot"], 0.0)
        self.assertGreater(cmp_res["fixed_max_overshoot"], 0.5)


class TestKVMoEAndDeltaNetCore(unittest.TestCase):
    def test_kv_cache_exact_bytes_and_hybrid_savings(self):
        # 48L, H_kv=4, d_h=128, S=1024, BF16 -> 2 * 48 * 4 * 1024 * 128 * 2 = 100,663,296 bytes = 96 MiB
        spec = TransformerKVSpec("test", n_layers=48, n_kv_heads=4, head_dim=128, bytes_per_elem=2)
        m = subsystem_kv_bytes(spec, seq_len=1024)
        self.assertEqual(m["total_bytes"], 96 * MIB)
        self.assertAlmostEqual(float(m["total_mib"]), 96.0, places=12)

        # Dual system budget scales with duration while bounded encoder stays constant
        talker = TransformerKVSpec("talker", n_layers=24, n_kv_heads=4, head_dim=128, bytes_per_elem=2)
        enc = TransformerKVSpec("enc", n_layers=16, n_kv_heads=8, head_dim=64, bytes_per_elem=2)
        b1 = dual_system_kv_budget(spec, talker, enc, duration_sec=60.0, encoder_window_sec=8.0)
        b2 = dual_system_kv_budget(spec, talker, enc, duration_sec=600.0, encoder_window_sec=8.0)
        self.assertEqual(b1["encoder"]["total_bytes"], b2["encoder"]["total_bytes"])
        self.assertGreater(b2["total_bytes"], b1["total_bytes"])

        # Thinker-Talker bridge: alpha=0 collapses distinct hidden states; alpha>0 preserves them
        h1 = np.array([1.0, 0.0])
        h2 = np.array([-1.0, 0.0])
        et = np.array([0.5, 0.5])
        c0_1 = thinker_talker_bridge_fusion(h1, et, np.eye(2), np.eye(2), gate_alpha=0.0)
        c0_2 = thinker_talker_bridge_fusion(h2, et, np.eye(2), np.eye(2), gate_alpha=0.0)
        self.assertAlmostEqual(float(np.linalg.norm(c0_1 - c0_2)), 0.0, places=12)
        c5_1 = thinker_talker_bridge_fusion(h1, et, np.eye(2), np.eye(2), gate_alpha=0.5)
        c5_2 = thinker_talker_bridge_fusion(h2, et, np.eye(2), np.eye(2), gate_alpha=0.5)
        self.assertAlmostEqual(float(np.linalg.norm(c5_1 - c5_2)), 1.0, places=12)

    def test_sparse_moe_aux_loss_bounds_and_param_calc(self):
        # Uniform dispatch over E=4 experts -> L_aux = 1.0; collapse -> L_aux = E = 4.0
        x = np.vstack([np.eye(2), -np.eye(2)])  # 4 tokens in R^2
        wr_bal = x * 20.0
        w1 = np.ones((4, 3, 2))
        w2 = np.ones((4, 2, 3))
        res_bal = sparse_topk_moe_forward(x, wr_bal, w1, w2, top_k=1)
        self.assertAlmostEqual(float(res_bal["aux_load_balance_loss"]), 1.0, places=6)

        wr_col = np.zeros((4, 2))
        wr_col[0] = 30.0
        res_col = sparse_topk_moe_forward(np.ones((4, 2)), wr_col, w1, w2, top_k=1)
        self.assertAlmostEqual(float(res_col["aux_load_balance_loss"]), 4.0, places=6)

        # FFN speedup for 128 experts top-8 with 0 shared experts must be exactly 128 / 8 = 16.0x
        budget = moe_param_and_flops_budget(
            n_layers=48, d_model=2048, n_experts=128, top_k=8, d_ff_expert=768
        )
        self.assertAlmostEqual(float(budget["ffn_speedup_vs_dense"]), 16.0, places=12)
        self.assertGreater(budget["total_params"], budget["active_params"])

    def test_gated_deltanet_identities_and_overwrite(self):
        # Verify compact form == decay-erase-write form for arbitrary matrices
        rng = np.random.default_rng(99)
        s0 = rng.standard_normal((5, 4))
        k = rng.standard_normal(4)
        v = rng.standard_normal(5)
        q = rng.standard_normal(4)
        r = gated_deltanet_step(s0, k, v, q, alpha_t=0.85, beta_t=0.6)
        self.assertLess(float(r["decomposition_max_err"]), 1e-13)

        # Exact overwrite on unit key: DeltaNet error = 0, Additive error = ||v_old||_2
        k_unit = np.array([1.0, 0.0, 0.0])
        v_old = np.array([3.0, 4.0, 0.0])  # norm = 5.0
        v_new = np.array([0.0, -2.0, 7.0])
        ov = compare_deltanet_vs_additive_overwrite(k_unit, v_old, v_new, alpha=1.0, beta=1.0)
        self.assertAlmostEqual(float(ov["deltanet_l2_error"]), 0.0, places=12)
        self.assertAlmostEqual(float(ov["additive_l2_error"]), 5.0, places=12)

        # Orthogonal keys do not interfere under DeltaNet with alpha=1, beta=1
        k1 = np.array([1.0, 0.0])
        k2 = np.array([0.0, 1.0])
        v1 = np.array([1.5, -2.5])
        v2 = np.array([4.0, 0.5])
        outs, final_s = gated_deltanet_sequence(
            np.stack([k1, k2]), np.stack([v1, v2]), np.stack([k1, k2]), [1.0, 1.0], [1.0, 1.0]
        )
        self.assertLess(float(np.linalg.norm(final_s @ k1 - v1)), 1e-13)
        self.assertLess(float(np.linalg.norm(final_s @ k2 - v2)), 1e-13)
        self.assertEqual(outs.shape, (2, 2))


class TestChapter04Experiments(unittest.TestCase):
    def test_upsampling_exercise_calls_vocoder_kernel(self):
        from unittest.mock import patch
        from codes.chapters.ch04 import chapter04_experiments as ex
        with patch.object(ex, "upsampling_chain_product", wraps=ex.upsampling_chain_product) as product:
            result = ex._run_e04_15()
        product.assert_called_once_with([8, 5, 4, 3, 2, 2])
        self.assertEqual(result["code2wav_output_sr_hz"], 24000)

    def test_architecture_selection_intersects_all_constraints(self):
        model = dict(model="exact", vram_gib=8., ttfa_ms=300., max_audio_hours=1.,
                     commercial_open=True, audio_out=True)
        catalog = [model] + [dict(model, model=k, **{k: v}) for k, v in (
            ("vram_gib", 8.1), ("ttfa_ms", 301.), ("max_audio_hours", .99),
            ("commercial_open", False), ("audio_out", False))]
        limits = dict(vram_gib=8., ttfa_ms=300., audio_hours=1., require_open=True)
        self.assertEqual(feasible_omni_models(catalog, require_speech=True, **limits), ["exact"])
        self.assertEqual(feasible_omni_models(catalog, require_speech=False, **limits), ["exact", "audio_out"])

        for key in ("commercial_open", "audio_out"):
            for invalid in ("false", 1, None):
                self.assertEqual(feasible_omni_models(
                    [dict(model, **{key: invalid})], require_speech=True, **limits), [])
        with self.assertRaises(ValueError):
            feasible_omni_models(catalog, require_speech="false", **limits)

    def test_all_18_experiments_and_runtime_budget(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(res), 18)
        for idx in range(1, 19):
            self.assertIn(f"E06-{idx:02d}", res)
        self.assertLessEqual(elapsed, 5.0, f"Ch04 experiments took {elapsed:.3f}s (> 5.0s budget)")

        paper = res["E06-01"]["worked_example"]
        self.assertEqual(paper["flatten"]["global_steps"], 800)
        self.assertEqual(paper["delay"]["global_steps"], 107)
        self.assertEqual(paper["delay"]["causal_attn_pairs"], 5778)
        self.assertAlmostEqual(paper["delay"]["attn_ratio_vs_flatten"], 5778 / 320400, places=6)
        logits = res["E06-08"]["worked_example"]
        for key, expected in (("nll_sep_nats", .317126), ("nll_uni_base_nats", .773205),
                              ("nll_uni_drift2_nats", 1.979147)):
            self.assertAlmostEqual(logits[key], expected, places=6)
        self.assertAlmostEqual(res["E06-13"]["counterexample_aux_loss"], .408)
        self.assertEqual(res["E06-12"]["bundle_bf16_weights_gib"], 65.7514)
        available = res["E06-12"]["nonweight_budget_80gib"]
        self.assertTrue(10 < available < 16)
        # Key analytical sanity assertions on experiment outputs (T_a=300, Q=16 @ 25 Hz)
        self.assertEqual(res["E06-01"]["flatten_steps"], 300 * 16)
        self.assertEqual(res["E06-01"]["delay_steps"], 300 + (16 - 1))
        self.assertEqual(res["E06-01"]["stride2_delay_steps"], 300 + 2 * (16 - 1))
        self.assertAlmostEqual(res["E06-01"]["stride2_first_frame_ms"], (2 * 15 + 1) * 40.0, places=6)
        # Partition penalty identity: nll_uni - nll_sep == -ln(1 - audio_leak)
        self.assertAlmostEqual(
            res["E06-08"]["nll_uni_base_nats"] - res["E06-08"]["nll_sep_nats"],
            -math.log(1.0 - res["E06-08"]["audio_leak_base"]),
            places=5,
        )
        self.assertEqual(res["E06-05"]["patch_llm_rate_hz"], 6.25)
        self.assertEqual(res["E06-06"]["bitrate_bps"], 175.0)
        self.assertLess(res["E06-10"]["text_1d_degen_max_err"], 1e-13)
        self.assertEqual(res["E06-11"]["max_tmrope_tick_skew"], 0)
        self.assertEqual(res["E06-15"]["code2wav_total_upsample"], 1920)
        self.assertEqual(res["E06-15"]["code2wav_output_sr_hz"], 24000.0)
        self.assertAlmostEqual(res["E06-16"]["deltanet_overwrite_err"], 0.0, places=12)
        self.assertTrue(res["E06-17"]["dense_txt_aria_invariant"])
        self.assertEqual(res["E06-18"]["edge_laptop_12g"], ["MiniCPM-o-4.5"])
        self.assertEqual(res["E06-18"]["prod_selfhost_low_latency"], ["Qwen3-Omni-30B-A3B"])
        self.assertEqual(res["E06-18"]["long_audio_10h_api"], ["Qwen3.5-Omni-Flash-API"])
        self.assertEqual(res["E06-18"]["edge_audio_to_text"], ["Gemma-4-E4B"])


if __name__ == "__main__":
    unittest.main()
