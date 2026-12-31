"""Independent unit tests for Chapter 13 zero-GPU serving/VRAM, heterogeneous
quantization, few-step flow distillation & dynamic pruning cores, E13-01..E13-18
experiments, and 8 deterministic WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest
import numpy as np

from codes.chapters.ch00.core.math_foundations import kv_cache_bytes, pcm_sqnr_db
from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch13.chapter13_experiments import run_all_experiments
from codes.chapters.ch13.core.consistency_pruning_toy import (
    audiokv_layered_compression_budget,
    audiotetris_transition_pruner,
    curved_flow_exact_map,
    curved_flow_velocity,
    exact_meanflow_avg_velocity,
    few_step_distill_rtfx_table,
    integrate_ode_euler,
    integrate_ode_midpoint,
    shortcut_forward_avg_velocity,
    spark_periodic_early_exit_sim,
    triage_closed_form_pruner,
    verify_meanflow_identity,
    verify_shortcut_binary_consistency,
)
from codes.chapters.ch13.core.hetero_quantization import (
    compute_si_sdr_db,
    compute_sqnr_db,
    hessian_mixed_precision_allocator,
    hessian_quantization_loss,
    high_freq_buzz_ratio_db,
    per_tensor_vs_per_channel_sqnr,
    simulate_encoder_w4a8_vs_w4a4,
    simulate_llm_lexical_blindspot,
    simulate_vocoder_quant_cliff,
    snake_activation,
    uniform_quantize_asymmetric,
    uniform_quantize_symmetric,
)
from codes.chapters.ch13.core.kv_cache_vram import (
    GIB,
    HARDWARE_SPECS,
    MIB,
    SlidingKVState,
    audio_context_token_budget,
    dual_stream_vram_budget,
    hbm_concurrency_ceiling,
    inter_stage_hidden_state_bw_gb_s,
    linear_prefill_decode_roofline,
    roofline_ridge_point,
    sliding_window_kv_append,
    speculative_codec_speedup,
    streaming_metrics_summary,
    verify_rope_suffix_shift,
    voxserve_sm_partition_eval,
)
from codes.chapters.ch13.examples.generate_ch13_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    check_audio,
)


class TestChapter12RooflineKvServingCore(unittest.TestCase):
    def test_roofline_analytical_limits_and_hbm_concurrency(self):
        # Independent closed-form check: ridge = 989 / 3.35
        self.assertAlmostEqual(roofline_ridge_point(989.0, 3.35), 989.0 / 3.35, places=12)
        with self.assertRaises(ValueError):
            roofline_ridge_point(0.0, 3.35)

        # Decode B=1 on 4096x4096 FP16: FLOPs = 2 * 4096^2, weight bytes = 2 * 4096^2
        # -> I = 1 / (1 + 2/4096) = 2048 / 2049 < 1.0 (strictly memory-bound)
        dec = linear_prefill_decode_roofline(1, 1, 4096, 4096, bytes_per_weight=2.0, bytes_per_act=2.0)
        self.assertAlmostEqual(float(dec["arithmetic_intensity_flop_per_byte"]), 2048.0 / 2049.0, places=12)
        self.assertEqual(dec["regime"], "memory_bound")
        self.assertLess(float(dec["utilization_pct"]), 1.0)

        # Large prefill M=2048 -> I = 2*2048*4096^2 / (2*4096^2 + 2*2048*8192) = 1024.0 -> compute-bound
        pre = linear_prefill_decode_roofline(1, 2048, 4096, 4096, bytes_per_weight=2.0, bytes_per_act=2.0)
        self.assertAlmostEqual(float(pre["arithmetic_intensity_flop_per_byte"]), 1024.0, places=12)
        self.assertEqual(pre["regime"], "compute_bound")
        self.assertAlmostEqual(float(pre["utilization_pct"]), 100.0, places=12)

        # Verified RTX 4090 dense FP16 w/ FP32 accumulate (165.2 TFLOPS, ridge ~163.9) & M4 Max (32.4 TFLOPS, no FP8)
        rtx = HARDWARE_SPECS["RTX_4090"]
        self.assertEqual(rtx["peak_fp16_tflops"], 165.2)
        self.assertEqual(rtx["peak_fp8_tflops"], 330.3)
        self.assertAlmostEqual(float(rtx["peak_fp16_tflops"]) / float(rtx["hbm_bw_tb_s"]), 165.2 / 1.008, places=9)
        self.assertEqual(HARDWARE_SPECS["M4_MAX"]["peak_fp16_tflops"], 32.4)
        self.assertIsNone(HARDWARE_SPECS["M4_MAX"]["peak_fp8_tflops"])

        # Concurrency strictly increases when halving precision or lowering frame rate
        kv_tok = kv_cache_bytes(32, 8, 128, 1, 1, 2)
        c_fp16 = hbm_concurrency_ceiling(7.0, 2.0, kv_tok, 4096, token_rate_hz=12.5)
        c_fp8 = hbm_concurrency_ceiling(7.0, 1.0, kv_tok // 2, 4096, token_rate_hz=12.5)
        self.assertGreater(c_fp8["max_realtime_streams"], c_fp16["max_realtime_streams"])
        self.assertLess(c_fp8["c1_step_ms"], c_fp16["c1_step_ms"])

    def test_dual_stream_vram_iec_binary_units_and_ch00_parity(self):
        # Independent byte accounting: 1 GiB = 1024^3 bytes (strictly binary per N7)
        b = dual_stream_vram_budget(
            thinker_params_b=8.0, thinker_bytes_per_param=0.5,
            talker_params_b=0.5, talker_bytes_per_param=2.0,
            encoder_params_b=0.5, encoder_bytes_per_param=2.0,
            vocoder_params_b=0.2, vocoder_bytes_per_param=2.0,
            thinker_layers=32, thinker_kv_heads=8, thinker_head_dim=128, thinker_seq_len=4096,
            talker_layers=16, talker_kv_heads=4, talker_head_dim=64, talker_seq_len=1024,
            batch_size=1, kv_bytes_per_elem=2,
            enc_act_mib=256.0, voc_buf_mib=256.0, overhead_mib=1024.0,
        )
        expected_kv_think_mib = kv_cache_bytes(32, 8, 128, 4096, 1, 2) / MIB
        expected_kv_talk_mib = kv_cache_bytes(16, 4, 64, 1024, 1, 2) / MIB
        self.assertAlmostEqual(b["kv_thinker_mib"], expected_kv_think_mib, places=12)
        self.assertAlmostEqual(b["kv_talker_mib"], expected_kv_talk_mib, places=12)
        # Weights = (4.0 + 1.0 + 1.0 + 0.4) * 1e9 B / 2^30
        self.assertAlmostEqual(b["weights_total_gib"], 6.4e9 / GIB, places=12)
        self.assertAlmostEqual(b["total_mib"] / 1024.0, b["total_gib"], places=12)

        # Audio context budget: 10 min @ 12.5 Hz = 7500 tokens (15000 full duplex)
        c_sim = audio_context_token_budget(10.0, 12.5, full_duplex=False)
        c_dup = audio_context_token_budget(10.0, 12.5, full_duplex=True)
        self.assertEqual(int(c_sim["audio_tokens"]), 7500)
        self.assertEqual(int(c_dup["audio_tokens"]), 15000)

    def test_streaming_rtf_stalls_speculation_and_ipc_bandwidth(self):
        # Mean RTF < 1.0 can still stall when jitter spike exceeds deadline
        m0 = streaming_metrics_summary(
            [60.0, 65.0, 65.0, 150.0, 60.0, 60.0],
            80.0, header_byte_ms=10.0, first_pcm_ms=200.0, jitter_buffer_ms=0.0,
        )
        self.assertLess(m0["mean_rtf"], 1.0)
        self.assertAlmostEqual(m0["rtfx"], 1.0 / m0["mean_rtf"], places=12)
        self.assertAlmostEqual(m0["header_illusion_gap_ms"], 190.0, places=12)
        self.assertGreaterEqual(int(m0["stall_count"]), 1)

        # Adding sufficient jitter buffer removes all stalls
        m_buf = streaming_metrics_summary(
            [60.0, 65.0, 65.0, 150.0, 60.0, 60.0],
            80.0, header_byte_ms=10.0, first_pcm_ms=200.0, jitter_buffer_ms=60.0,
        )
        self.assertEqual(int(m_buf["stall_count"]), 0)

        # Speculative decoding closed-form limits: alpha=0 -> 1 token, alpha=1 -> K+1 tokens
        s0 = speculative_codec_speedup(0.0, draft_len=4, draft_cost_ratio=0.1)
        s1 = speculative_codec_speedup(1.0, draft_len=4, draft_cost_ratio=0.1)
        self.assertAlmostEqual(s0["expected_tokens_per_verify"], 1.0, places=12)
        self.assertAlmostEqual(s1["expected_tokens_per_verify"], 5.0, places=12)
        self.assertAlmostEqual(s1["effective_speedup_x"], 5.0 / 1.4, places=12)

        # Hidden-state vs int32 token ID bandwidth inflation = hidden_dim * bytes / 4
        ipc = inter_stage_hidden_state_bw_gb_s(16, 12.5, 4096, bytes_per_elem=2)
        self.assertAlmostEqual(ipc["bandwidth_inflation_x"], 2048.0, places=12)

    def test_sliding_kv_hysteresis_rope_shift_and_voxserve_sm_partition(self):
        custom = SlidingKVState(system_preserve=100)
        self.assertEqual(sliding_window_kv_append(custom, 100)["n_past"], 200)
        with self.assertRaises(ValueError):
            SlidingKVState(system_preserve=100, n_past=256)
        with self.assertRaises(ValueError):
            sliding_window_kv_append(custom, 4000)
        self.assertEqual((custom.n_past, custom.units, custom.total_evictions), (200, [100], 0))
        st = SlidingKVState(system_preserve=200, high_water=1000, low_water=700, n_past=200)
        for _ in range(12):
            sliding_window_kv_append(st, unit_tokens=100)
        self.assertLessEqual(st.n_past, 1000)
        self.assertGreaterEqual(st.n_past, st.system_preserve)
        self.assertGreater(st.total_evictions, 0)
        self.assertEqual(st.position_offset, st.total_discarded_tokens)

        # RoPE suffix shift invariance holds to floating-point precision (< 1e-11)
        rng = np.random.default_rng(77)
        q, k = rng.standard_normal(32), rng.standard_normal(32)
        chk = verify_rope_suffix_shift(q, k, pos_q=2500, pos_k=2100, n_discard=600)
        self.assertLess(chk["shift_invariance_err"], 1e-11)
        self.assertGreater(chk["unshifted_hole_err"], 0.1)

        # VoxServe SM partitioning: balanced 100/32 SM outperforms no-split, 116/16 starved, and sync loop
        v_opt = voxserve_sm_partition_eval(100, 32, urgent_preemption=True, async_host_loop=True)
        v_no = voxserve_sm_partition_eval(132, 0, urgent_preemption=True, async_host_loop=True)
        v_starve = voxserve_sm_partition_eval(116, 16, urgent_preemption=True, async_host_loop=True)
        v_sync = voxserve_sm_partition_eval(100, 32, urgent_preemption=True, async_host_loop=False)
        # Hand calculation for Eq. (13-8), before applying the codec bottleneck.
        self.assertAlmostEqual(v_starve["lm_partition_cap_rps"], 54.77, places=2)
        self.assertAlmostEqual(v_opt["lm_partition_cap_rps"], 50.47, places=2)
        self.assertGreater(v_opt["slo_90_rps"], v_no["slo_90_rps"])
        self.assertGreater(v_opt["slo_99_rps"], v_no["slo_99_rps"])
        self.assertGreater(v_opt["slo_90_rps"], v_starve["slo_90_rps"])
        self.assertEqual(v_starve["bottleneck"], "codec_sm_starved")
        self.assertGreater(v_opt["slo_90_rps"], v_sync["slo_90_rps"])
        self.assertAlmostEqual(v_opt["est_p95_ttfa_ms"], 47.32)
        for kwargs in (dict(slo_ttfa_ms=5), dict(lm_step_ms_full_gpu=400), dict(chunk_audio_ms=20)):
            with self.subTest(kwargs=kwargs):
                custom_slo = voxserve_sm_partition_eval(100, 32, **kwargs)
                self.assertIsNone(custom_slo["slo_90_rps"])
                self.assertIsNone(custom_slo["slo_99_rps"])
                expected = 2.6 * (kwargs.get("lm_step_ms_full_gpu", 13.) + 5.2)
                self.assertAlmostEqual(custom_slo["est_p95_ttfa_ms"], expected)
                self.assertEqual(custom_slo["p95_meets_target"], expected <= kwargs.get("slo_ttfa_ms", 200))


class TestChapter12HeteroQuantizationCore(unittest.TestCase):
    def test_uniform_quant_sqnr_asymmetric_and_per_channel(self):
        # Full-scale sinusoid INT8 SQNR matches 6.02*8 + 1.76 = 49.93 dB within 0.5 dB
        t = np.linspace(0.0, 2.0 * np.pi, 8192, endpoint=False)
        s = np.sin(13.0 * t)
        q8 = uniform_quantize_symmetric(s, bits=8)
        q4 = uniform_quantize_symmetric(s, bits=4)
        self.assertLess(abs(float(q8["sqnr_db"]) - pcm_sqnr_db(8)), 0.5)
        # Adding 4 bits raises SQNR by ~24 dB (6.02 dB/bit)
        self.assertGreater(float(q8["sqnr_db"]) - float(q4["sqnr_db"]), 22.0)

        # Positive-only distribution benefits strongly from asymmetric zero-point mapping
        rng = np.random.default_rng(88)
        pos = np.abs(rng.standard_normal(4096)) + 0.2
        sym = uniform_quantize_symmetric(pos, bits=4)
        asym = uniform_quantize_asymmetric(pos, bits=4)
        self.assertGreater(float(asym["sqnr_db"]), float(sym["sqnr_db"]) + 4.0)

        # Per-channel beats per-tensor dramatically when one channel is an outlier
        w = rng.standard_normal((16, 64)) * 0.2
        w[0, :] *= 15.0
        comp = per_tensor_vs_per_channel_sqnr(w, bits=4)
        self.assertGreater(comp["sqnr_gain_db"], 8.0)

    def test_hessian_dp_allocator_and_three_subsystems(self):
        rng = np.random.default_rng(99)
        ws = [rng.standard_normal(64) * 0.5 for _ in range(4)]
        hs = [np.ones(64), np.full(64, 2.0), np.full(64, 60.0), np.full(64, 2500.0)]
        alloc = hessian_mixed_precision_allocator(ws, hs, avg_bit_budget=8.0, candidate_bits=(4, 8, 16))
        self.assertLessEqual(float(alloc["effective_avg_bits"]), 8.0 + 1e-9)
        self.assertEqual(alloc["assigned_bits"][-1], 16)
        self.assertLess(float(alloc["mixed_total_delta_loss"]), float(alloc["uniform_total_delta_loss"]))

        # Verify Snake activation analytical value at x=0 -> 0 and monotonicity derivative >= 0
        self.assertAlmostEqual(float(snake_activation(np.array([0.0]), alpha=4.0)[0]), 0.0, places=12)
        xs = np.linspace(-2.0, 2.0, 201)
        ys = snake_activation(xs, alpha=3.0)
        self.assertTrue(np.all(np.diff(ys) >= -1e-12))

        # Subsystem 1: LLM lexical stays high while emotion degrades at 6-bit and 4-bit
        rows = {int(r["bits"]): r for r in simulate_llm_lexical_blindspot((16, 6, 4), n_samples=300, seed=1208)}
        self.assertLess(rows[4]["emotion_drop_pp"], rows[6]["emotion_drop_pp"])
        self.assertLess(rows[4]["emotion_drop_pp"], rows[4]["lexical_drop_pp"] - 10.0)

        # Subsystem 2 & 3: W4A8 > W4A4 and Mixed INT8+FP32 tail >> Full INT4
        t = np.arange(4096, dtype=np.float64) / 16000.0
        sig = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 4800 * t)
        enc = simulate_encoder_w4a8_vs_w4a4(sig, sample_rate=16000, snr_db=8.0, seed=1209)
        self.assertGreater(float(enc["w4a8_si_sdr_db"]), float(enc["w4a4_si_sdr_db"]) + 8.0)
        self.assertLess(float(enc["w4a8_fricative_err_db"]), float(enc["w4a4_fricative_err_db"]) - 8.0)

        v_mix = simulate_vocoder_quant_cliff(sig, sample_rate=16000, bits_inner=8, bits_tail=32)
        v_i4 = simulate_vocoder_quant_cliff(sig, sample_rate=16000, bits_inner=4, bits_tail=4)
        self.assertGreater(float(v_mix["si_sdr_db"]), float(v_i4["si_sdr_db"]) + 15.0)
        self.assertLess(float(v_mix["hf_buzz_db"]), float(v_i4["hf_buzz_db"]) - 15.0)

        # P0-12: no bogus coordinate-frame discontinuity between bits_tail=16 and bits_tail=15
        v_8_16 = simulate_vocoder_quant_cliff(sig, sample_rate=16000, bits_inner=8, bits_tail=16)
        v_8_15 = simulate_vocoder_quant_cliff(sig, sample_rate=16000, bits_inner=8, bits_tail=15)
        self.assertLess(abs(float(v_8_16["si_sdr_db"]) - float(v_8_15["si_sdr_db"])), 1.0)
        v_32_15 = simulate_vocoder_quant_cliff(sig, sample_rate=16000, bits_inner=32, bits_tail=15)
        self.assertGreater(float(v_32_15["si_sdr_db"]), 70.0)

        # SI-SDR scale invariance check on both noisy estimate and exact scaled copy
        noisy_est = sig + 0.08 * rng.standard_normal(sig.size)
        self.assertAlmostEqual(compute_si_sdr_db(sig, 3.7 * noisy_est), compute_si_sdr_db(sig, noisy_est), places=10)
        self.assertAlmostEqual(compute_si_sdr_db(sig, 3.7 * sig), compute_si_sdr_db(sig, sig), places=10)
        self.assertLess(high_freq_buzz_ratio_db(sig, sig, 16000), -50.0)
        self.assertGreater(compute_sqnr_db(sig, sig), 100.0)
        self.assertGreaterEqual(hessian_quantization_loss(ws[0], hs[0], 4)["delta_loss"], 0.0)


class TestChapter12DistillationAndPruningCore(unittest.TestCase):
    def test_curved_flow_meanflow_identity_shortcut_and_solvers(self):
        z0 = np.array([-1.0, 0.8], dtype=np.float64)
        zt = np.array([0.9, -0.3], dtype=np.float64)
        z_exact = curved_flow_exact_map(z0, 0.0, 1.0, zt, omega=2.4, decay=1.6)
        # Semigroup flow-map composition: X_{0.4, 1.0}(X_{0.0, 0.4}(z0)) == X_{0.0, 1.0}(z0)
        z_via = curved_flow_exact_map(
            curved_flow_exact_map(z0, 0.0, 0.4, zt, omega=2.4, decay=1.6),
            0.4, 1.0, zt, omega=2.4, decay=1.6,
        )
        self.assertTrue(np.allclose(z_via, z_exact, atol=1e-13))

        # P0-13: Forward lower-endpoint MeanFlow PDE identity (+ sign) and Rule N2 forward jump z_1 = z_0 + u(z_0, 0, 1)
        z_src_mf = curved_flow_exact_map(z0, 0.0, 0.2, zt, omega=2.4, decay=1.6)
        mf = verify_meanflow_identity(z_src_mf, 0.2, 0.7, zt, omega=2.4, decay=1.6)
        self.assertLess(mf["identity_residual"], 1e-8)

        # 1-step & 2-step genuine forward MeanFlow recover exact endpoint z_exact to machine precision
        z1_mf1 = z0 + exact_meanflow_avg_velocity(z0, 0.0, 1.0, zt, omega=2.4, decay=1.6)
        z_h = z0 + 0.5 * exact_meanflow_avg_velocity(z0, 0.0, 0.5, zt, omega=2.4, decay=1.6)
        z1_mf2 = z_h + 0.5 * exact_meanflow_avg_velocity(z_h, 0.5, 1.0, zt, omega=2.4, decay=1.6)
        self.assertLess(float(np.linalg.norm(z1_mf1 - z_exact)), 1e-13)
        self.assertLess(float(np.linalg.norm(z1_mf2 - z_exact)), 1e-13)

        # Degenerate limit tau_dst -> tau_src recovers instantaneous velocity at z_src
        u_lim = exact_meanflow_avg_velocity(z_src_mf, 0.2, 0.2, zt, omega=2.4, decay=1.6)
        v_inst = curved_flow_velocity(z_src_mf, 0.2, zt, omega=2.4, decay=1.6)
        self.assertTrue(np.allclose(u_lim, v_inst, atol=1e-14))

        # Shortcut binary self-consistency exact to machine precision
        sc = verify_shortcut_binary_consistency(z0, 0.1, 0.3, zt, omega=2.4, decay=1.6)
        self.assertLess(sc["consistency_err"], 1e-13)

        # Solver accuracy ordering: 2-step Euler >> 16-step Euler >> 16-step Midpoint >> 1-step LSD
        v_fn = lambda z, tau: curved_flow_velocity(z, tau, zt, omega=2.4, decay=1.6)
        err_e2 = float(np.linalg.norm(integrate_ode_euler(z0, v_fn, 2)[-1] - z_exact))
        err_e16 = float(np.linalg.norm(integrate_ode_euler(z0, v_fn, 16)[-1] - z_exact))
        err_m16 = float(np.linalg.norm(integrate_ode_midpoint(z0, v_fn, 16)[-1] - z_exact))
        err_lsd1 = float(np.linalg.norm(z0 + shortcut_forward_avg_velocity(z0, 0.0, 1.0, zt, omega=2.4, decay=1.6) - z_exact))
        self.assertGreater(err_e2, err_e16 * 5.0)
        self.assertGreater(err_e16, err_m16 * 5.0)
        self.assertLess(err_lsd1, 1e-13)

        # RTFx strictly increases as NFE decreases from 32 -> 1
        rows = few_step_distill_rtfx_table(step_ms=3.0, hop_ms=80.0)
        rtfxs = [float(r["rtfx"]) for r in rows]
        self.assertEqual(rtfxs, sorted(rtfxs))
        self.assertAlmostEqual(float(rows[-1]["speedup_vs_16cfg_x"]), 32.0, places=12)

    def test_triage_audiotetris_spark_and_audiokv(self):
        rng = np.random.default_rng(1234)
        w_true = np.array([2.0, -1.5, 0.8, 0.0, 0.0, 0.0])
        h_tr = rng.standard_normal((200, 6))
        a_tr = np.maximum(0.05, 1.0 + h_tr @ w_true + rng.standard_normal(200) * 0.1)
        h_te = rng.standard_normal((150, 6))
        a_te = np.maximum(0.05, 1.0 + h_te @ w_true + rng.standard_normal(150) * 0.1)
        tr = triage_closed_form_pruner(h_tr, a_tr, h_te, a_te, keep_ratio=0.355, base_window_min=22.0)
        self.assertGreater(float(tr["r2_test"]), 0.80)
        self.assertGreater(float(tr["expanded_window_min"]), 60.0)
        self.assertGreater(float(tr["prefill_attn_flop_reduction_pct"]), 85.0)

        # AudioTETRIS recovers abrupt consonant bursts far better than uniform stride
        h_seq = np.zeros((80, 6), dtype=np.float64)
        cmask = np.zeros(80, dtype=bool)
        for pos in (5, 14, 23, 37, 49, 61, 73):
            cmask[pos] = True
            h_seq[pos] = rng.standard_normal(6) * 4.0
        at = audiotetris_transition_pruner(h_seq, cmask, keep_ratio=0.25)
        self.assertEqual(at["tetris_consonant_recall_pct"], 100.0)
        self.assertGreater(at["tetris_consonant_recall_pct"], at["uniform_consonant_recall_pct"] + 40.0)
        # Mark every frame to expose the actual number selected by both policies.
        for k in (1, 5, 12, 17, 20):
            with self.subTest(k=k):
                paired = audiotetris_transition_pruner(np.arange(20)[:, None], np.ones(20, bool), keep_ratio=k/20)
                for method in ("tetris", "uniform"):
                    self.assertAlmostEqual(paired[method + "_consonant_recall_pct"], 5 * k)

        # SPAR-K cuts peak drift dramatically vs naive early exit while saving >30% compute
        sp = spark_periodic_early_exit_sim(n_frames=100, n_layers=32, exit_layer=16, refresh_period=4)
        self.assertGreater(sp["drift_reduction_x"], 3.0)
        self.assertGreater(sp["spark_compute_saving_pct"], 30.0)

        # AudioKV compresses KV memory proportionally to layer keep ratios
        akv = audiokv_layered_compression_budget(32, 8, 128, 8192, shallow_layers=16, shallow_keep_ratio=0.25, deep_keep_ratio=0.50)
        self.assertAlmostEqual(akv["effective_avg_keep_ratio"], 0.375, places=12)
        self.assertAlmostEqual(akv["kv_memory_saving_pct"], 62.5, places=12)


class TestChapter12ExperimentsAndAudioAssets(unittest.TestCase):
    def test_all_18_experiments_fast_and_deterministic(self):
        t0 = time.perf_counter()
        res1 = run_all_experiments()
        elapsed = time.perf_counter() - t0
        res2 = run_all_experiments()
        self.assertEqual(len(res1), 18)
        for i in range(1, 19):
            self.assertIn(f"E14-{i:02d}", res1)
        self.assertEqual(res1, res2)
        self.assertLessEqual(elapsed, 5.0, f"Chapter 13 experiments took {elapsed:.3f} s (> 5.0 s budget)")

        # Non-tautological Roofline invariants on RTX 4090 & Apple M4 Max (E13-01)
        e01 = res1["E14-01"]
        self.assertAlmostEqual(e01["rtx4090_ridge_fp16_flop_b"], 165.2 / 1.008, places=2)
        self.assertAlmostEqual(e01["m4max_ridge_fp16_flop_b"], 32.4 / 0.546, places=2)
        self.assertEqual(e01["decode_b1_regime"], "memory_bound")
        self.assertEqual(e01["prefill_2k_regime"], "compute_bound")
        # Lower ridge point on M4 Max yields higher B=1 compute utilization than RTX 4090
        self.assertGreater(e01["decode_b1_m4max_util_pct"], e01["decode_b1_rtx4090_util_pct"])

    def test_ch12_audio_manifest_and_shared_export_gains(self):
        # Strictly verify all 8 WAVs and MANIFEST.json match generator byte-for-byte
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(manifest["chapter"], "ch13")
        self.assertEqual(len(manifest["files"]), 8)
        self.assertEqual(tuple(f["filename"] for f in manifest["files"]), EXPECTED_WAVS)

        # Verify shared export gain contract (identical export_gain within every audio group)
        gains_by_group: dict[str, set[float]] = {}
        for item in manifest["files"]:
            gains_by_group.setdefault(item["group"], set()).add(item["export_gain"])
        for grp, gain_set in gains_by_group.items():
            self.assertEqual(len(gain_set), 1, f"Group {grp} must use a single shared export gain")

        # Verify physical ordering reflected in audio diagnostics
        diag = manifest["diagnostics"]
        self.assertGreater(diag["vocoder_mixed_si_sdr_db"], diag["vocoder_full_int4_si_sdr_db"] + 20.0)
        self.assertLess(diag["encoder_w4a8_fricative_err_db"], diag["encoder_w4a4_fricative_err_db"] - 10.0)
        self.assertGreater(diag["ode_2step_meanflow_sisdr_db"], diag["ode_2step_euler_sisdr_db"] + 30.0)


if __name__ == "__main__":
    unittest.main()
