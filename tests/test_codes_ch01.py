"""Independent non-circular unit tests for Chapter 1 zero-GPU core and E01-01..12."""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from codes.chapters.ch01.chapter01_experiments import run_all_experiments
from codes.chapters.ch01.core.rate_mismatch import (
    attention_flops_vs_rate,
    classify_model_boundary,
    codec_bitrate_bps,
    compare_cascaded_vs_native_v2v,
    compression_ratio_vs_pcm,
    compute_rate_ladder,
    compute_rtf,
    compute_rtfx,
    context_kv_scaling_mib,
    discrete_entropy_bits,
    dpi_prosody_bottleneck_loss,
    expansion_table_over_durations,
    max_duration_for_context_s,
    multistream_sequence_length,
    mutual_information_bits,
    paradigm_af_budget,
    streaming_ttfa_ms,
    v2v_latency_sum,
    voice_tax_gap,
    window_vs_hop_rtf_trap,
)


def _h2(p: float) -> float:
    """Independent binary entropy helper for non-circular analytical checks."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


class TestChapter01Core(unittest.TestCase):
    def test_deadline_miss_need_not_diverge(self):
        result = run_all_experiments()["E01-08"]
        # Against absolute start times 0, 15, 20, 35, 40, 55 ms on one worker.
        self.assertEqual(result["alternating_wait_ms"], [0, 5, 0, 5, 0, 5])
        self.assertEqual(result["backlog_after_60s_s"], 12)

    def test_five_model_boundary_classification(self):
        self.assertEqual(classify_model_boundary(["A", "T"], ["T"]), "ALM")
        self.assertEqual(classify_model_boundary(["S"], ["S"]), "SLM")
        self.assertEqual(classify_model_boundary(["S"], ["S"], duplex_level="half"), "SDM (Half-Duplex)")
        self.assertEqual(classify_model_boundary(["S"], ["S", "T"], duplex_level="L2"), "SDM (Full-Duplex L2)")
        self.assertEqual(classify_model_boundary(["T", "A", "I", "V"], ["T", "S"], duplex_level="L1"), "OLM")
        self.assertEqual(
            classify_model_boundary(["S"], ["S"], duplex_level="L0", has_external_tools=True),
            "Voice Agent",
        )
        with self.assertRaises(ValueError):
            classify_model_boundary(["X"], ["T"])
        with self.assertRaises(ValueError):
            classify_model_boundary(["S"], ["S"], duplex_level="L4")
        with self.assertRaises(ValueError):
            classify_model_boundary(["S"], ["S"], has_external_tools=1)  # type: ignore[arg-type]

    def test_rate_ladder_and_multistream_expansion(self):
        ladder_60 = {r["id"]: r for r in compute_rate_ladder(60.0, text_rate_tps=4.0)}
        self.assertEqual(ladder_60["pcm_24k"]["temporal_steps"], 1_440_000)
        self.assertEqual(ladder_60["mel_100hz"]["temporal_steps"], 6_000)
        self.assertEqual(ladder_60["ssl_50hz"]["temporal_steps"], 3_000)
        self.assertEqual(ladder_60["encodec_75hz_q8"]["flattened_units"], 36_000)
        self.assertEqual(ladder_60["mimi_12p5hz_q8"]["temporal_steps"], 750)
        self.assertEqual(ladder_60["mimi_12p5hz_q8"]["flattened_units"], 6_000)
        self.assertEqual(ladder_60["speech_text_4tps"]["temporal_steps"], 240)
        self.assertAlmostEqual(ladder_60["pcm_24k"]["ratio_temporal_vs_text"], 6000.0, places=12)
        self.assertAlmostEqual(ladder_60["encodec_75hz_q8"]["ratio_flattened_vs_text"], 150.0, places=12)

        # Verify 1 min, 10 min, 1 hr multi-stream expansion formulas analytically
        self.assertEqual(multistream_sequence_length(600.0, 75.0, 8, layout="flattened"), 75 * 600 * 8)
        self.assertEqual(multistream_sequence_length(600.0, 75.0, 8, layout="delay"), 75 * 600 + 7)
        self.assertEqual(multistream_sequence_length(3600.0, 12.5, 8, layout="parallel"), 45_000)
        exp = expansion_table_over_durations(75.0, 8, (60.0, 600.0, 3600.0), context_limit=131072)
        self.assertEqual([r["flattened_tokens"] for r in exp], [36_000, 360_000, 2_160_000])
        self.assertEqual([r["flattened_exceeds_ctx"] for r in exp], [False, True, True])
        self.assertAlmostEqual(
            max_duration_for_context_s(131072, 75.0, 8, layout="flattened"),
            131072.0 / 600.0,
            places=12,
        )

    def test_codec_bitrate_and_compression_identities(self):
        # Analytical checks: R = f_r * sum_q log2(V_q)
        self.assertAlmostEqual(codec_bitrate_bps(12.5, [16384]), 175.0, places=12)
        self.assertAlmostEqual(codec_bitrate_bps(23.4375, [8192]), 304.6875, places=12)
        self.assertAlmostEqual(codec_bitrate_bps(50.0, [65536]), 800.0, places=12)
        self.assertAlmostEqual(codec_bitrate_bps(12.5, [2048] * 8), 1100.0, places=12)
        self.assertAlmostEqual(codec_bitrate_bps(75.0, [1024] * 8), 6000.0, places=12)
        self.assertAlmostEqual(compression_ratio_vs_pcm(6000.0, sample_rate_hz=24000.0, bits_per_sample=16), 64.0, places=12)
        self.assertAlmostEqual(
            compression_ratio_vs_pcm(1100.0, sample_rate_hz=24000.0, bits_per_sample=16),
            384000.0 / 1100.0,
            places=12,
        )

    def test_quadratic_attention_and_kv_memory_scaling(self):
        rows = attention_flops_vs_rate(600.0, [100.0, 50.0, 12.5, 4.0], d_model=4096, ref_rate_hz=4.0)
        self.assertAlmostEqual(rows[0]["attn_pairs"], 60_000.0 ** 2, places=6)
        self.assertAlmostEqual(rows[0]["quadratic_ratio_vs_ref"], (100.0 / 4.0) ** 2, places=12)
        self.assertAlmostEqual(rows[0]["attn_pairs"] / rows[2]["attn_pairs"], 64.0, places=12)

        # 32 layers, 8 kv heads, 128 head_dim, 2 bytes -> 2*32*8*128*2 = 131072 B = 128 KiB/token
        kv = context_kv_scaling_mib(600.0, 12.5, n_layers=32, n_kv_heads=8, head_dim=128, bytes_per_elem=2)
        self.assertEqual(kv["bytes_per_token"], 131_072)
        self.assertAlmostEqual(kv["kib_per_token"], 128.0, places=12)
        # 7500 tokens * 128 KiB = 960000 KiB = 937.5 MiB exactly
        self.assertAlmostEqual(kv["total_mib"], 937.5, places=12)
        self.assertAlmostEqual(kv["total_gib"], 937.5 / 1024.0, places=12)

    def test_hop_normalized_rtf_and_window_trap(self):
        self.assertAlmostEqual(compute_rtf(12.0, 10.0), 1.2, places=12)
        self.assertAlmostEqual(compute_rtfx(12.0, 10.0), 10.0 / 12.0, places=12)
        self.assertAlmostEqual(compute_rtf(12.0, 10.0) * compute_rtfx(12.0, 10.0), 1.0, places=12)

        trap = window_vs_hop_rtf_trap(12.0, hop_duration_ms=10.0, window_duration_ms=25.0, stream_duration_s=60.0)
        self.assertAlmostEqual(trap["true_rtf"], 1.2, places=12)
        self.assertAlmostEqual(trap["fake_window_rtf"], 0.48, places=12)
        self.assertAlmostEqual(trap["underestimation_factor"], 2.5, places=12)
        self.assertFalse(trap["is_realtime_true"])
        self.assertTrue(trap["is_realtime_fake"])
        self.assertAlmostEqual(trap["backlog_after_stream_s"], 12.0, places=12)

        # When window < hop, must fail validation
        with self.assertRaises(ValueError):
            window_vs_hop_rtf_trap(5.0, hop_duration_ms=20.0, window_duration_ms=10.0)

    def test_streaming_ttfa_and_v2v_sum(self):
        c0 = streaming_ttfa_ms(80.0, lookahead_frames=0, compute_ms=35.0, net_ms=60.0)
        c3 = streaming_ttfa_ms(80.0, lookahead_frames=3, compute_ms=35.0, net_ms=60.0)
        self.assertTrue(c0["strictly_causal"])
        self.assertFalse(c3["strictly_causal"])
        self.assertAlmostEqual(c0["total_ttfa_ms"], 175.0, places=12)
        self.assertAlmostEqual(c3["total_ttfa_ms"], 415.0, places=12)

        casc = {"VAD": 300.0, "ASR": 200.0, "LLM": 350.0, "TTS": 220.0, "NET": 80.0}
        nat = {"Codec": 80.0, "Dual": 100.0, "Voc": 60.0, "NET": 80.0}
        cmp = compare_cascaded_vs_native_v2v(casc, nat, human_gap_ms=200.0)
        self.assertAlmostEqual(cmp["cascaded_total_ms"], 1150.0, places=12)
        self.assertAlmostEqual(cmp["native_total_ms"], 320.0, places=12)
        self.assertAlmostEqual(cmp["speedup_ratio"], 1150.0 / 320.0, places=12)
        self.assertEqual(cmp["cascaded_dominant_stage"], "LLM")

        budget = paradigm_af_budget(600.0)
        self.assertEqual([r["paradigm"] for r in budget], ["A", "B", "C", "D", "E", "F"])
        self.assertEqual(budget[0]["input_steps_for_duration"], 2400)
        self.assertEqual(budget[3]["input_steps_for_duration"], 7500)

    def test_dpi_mutual_information_analytical_and_sweep(self):
        # Independent binary entropy check
        self.assertAlmostEqual(discrete_entropy_bits([0.25, 0.75]), _h2(0.25), places=12)
        self.assertAlmostEqual(discrete_entropy_bits([1.0, 0.0]), 0.0, places=12)

        # Independent product distribution => MI = 0
        indep = np.outer([0.3, 0.7], [0.4, 0.6])
        self.assertAlmostEqual(mutual_information_bits(indep)["I_XY_bits"], 0.0, places=12)

        # Clean p_irony = 0.25, 0% WER: I(Y; X) = 1.0, I(Y; W_hat) = 1 - H2(0.25)
        res = dpi_prosody_bottleneck_loss(p_irony=0.25, acoustic_error=0.0, asr_error=0.0)
        self.assertAlmostEqual(res["H_Y_bits"], 1.0, places=12)
        self.assertAlmostEqual(res["I_Y_audio_bits"], 1.0, places=12)
        self.assertAlmostEqual(res["I_Y_text_bits"], 1.0 - _h2(0.25), places=12)
        self.assertAlmostEqual(res["mi_loss_bits"], _h2(0.25), places=12)
        self.assertAlmostEqual(res["bayes_acc_audio"], 1.0, places=12)
        self.assertAlmostEqual(res["bayes_acc_text"], 0.75, places=12)

        # Extreme cases: p_irony = 0 (literal only) and p_irony = 0.5 (complete collapse)
        r0 = dpi_prosody_bottleneck_loss(p_irony=0.0)
        self.assertAlmostEqual(r0["I_Y_text_bits"], 1.0, places=12)
        self.assertAlmostEqual(r0["mi_loss_bits"], 0.0, places=12)
        r50 = dpi_prosody_bottleneck_loss(p_irony=0.5)
        self.assertAlmostEqual(r50["I_Y_text_bits"], 0.0, places=12)
        self.assertAlmostEqual(r50["mi_loss_bits"], 1.0, places=12)

        # Noisy analytical check: p=0.25, eps_w=0.05 -> flip prob q = 0.275
        rn = dpi_prosody_bottleneck_loss(p_irony=0.25, acoustic_error=0.10, asr_error=0.05)
        self.assertAlmostEqual(rn["I_Y_text_bits"], 1.0 - _h2(0.275), places=12)
        expected_audio = 1.0 - (0.30 * _h2(0.75) + 0.70 * _h2(0.025 / 0.70))
        self.assertAlmostEqual(rn["I_Y_audio_bits"], expected_audio, places=12)

        # Universal Data-Processing Inequality sweep: I(Y; W_hat) <= I(Y; X) everywhere
        for p in (0.0, 0.1, 0.25, 0.5, 0.8):
            for ea in (0.0, 0.1, 0.3, 0.5):
                for ew in (0.0, 0.05, 0.25, 0.5):
                    out = dpi_prosody_bottleneck_loss(p_irony=p, acoustic_error=ea, asr_error=ew)
                    self.assertTrue(out["dpi_holds"])
                    self.assertLessEqual(out["I_Y_text_bits"], out["I_Y_audio_bits"] + 1e-12)

    def test_voice_tax_and_strict_precast_rejection(self):
        vt = voice_tax_gap(74.8, 6.1)
        self.assertAlmostEqual(vt["abs_drop_pp"], 68.7, places=12)
        self.assertAlmostEqual(vt["retention_ratio"], 6.1 / 74.8, places=12)
        self.assertAlmostEqual(vt["relative_tax_pct"], (68.7 / 74.8) * 100.0, places=12)

        # Strict rejection of complex, NaN, Inf, and bool inputs BEFORE float64 cast
        bad_scalars = [1.0 + 2.0j, np.complex128(3.0 + 0.0j), float("nan"), float("inf"), -float("inf"), True, False]
        for bad in bad_scalars:
            with self.assertRaises(ValueError):
                codec_bitrate_bps(bad, [1024])  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                compute_rtf(bad, 10.0)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                dpi_prosody_bottleneck_loss(p_irony=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                voice_tax_gap(bad, 10.0)  # type: ignore[arg-type]

        # Complex / non-finite / bool array rejection BEFORE float64 cast
        for bad_arr in (
            np.array([1024 + 0j, 1024 + 1j]),
            np.array([1024.0, np.nan]),
            np.array([1024.0, np.inf]),
            np.array([True, False]),
            np.array([1024, 1 + 2j], dtype=object),
        ):
            with self.assertRaises(ValueError):
                codec_bitrate_bps(12.5, bad_arr)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                v2v_latency_sum(bad_arr)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                discrete_entropy_bits(bad_arr)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            mutual_information_bits(np.array([[0.25 + 0j, 0.25], [0.25, 0.25]]))
        with self.assertRaises(ValueError):
            attention_flops_vs_rate(60.0, np.array([12.5 + 0j, 50.0]))
        with self.assertRaises(ValueError):
            v2v_latency_sum({"A": 1.0 + 2.0j})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            v2v_latency_sum({"A": -5.0})
        with self.assertRaises(ValueError):
            v2v_latency_sum({})
        with self.assertRaises(ValueError):
            multistream_sequence_length(-1.0, 12.5, 8)
        with self.assertRaises(ValueError):
            context_kv_scaling_mib(600.0, 12.5, n_layers=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_rate_ladder(float("nan"))

    def test_all_12_experiments_and_runtime_budget(self):
        t0 = time.perf_counter()
        res = run_all_experiments()
        elapsed = time.perf_counter() - t0
        self.assertLessEqual(elapsed, 5.0, f"Chapter 1 experiments took {elapsed:.3f}s (> 5.0s budget)")
        self.assertEqual(len(res), 12)
        expected_ids = [f"E01-{i:02d}" for i in range(1, 13)]
        self.assertEqual(list(res.keys()), expected_ids)
        self.assertEqual(res["E01-01"]["av_omni_model"], "OLM")
        self.assertEqual(res["E01-02"]["units_600s"]["encodec_75hz_q8_flat"], 360_000)
        self.assertAlmostEqual(res["E01-04"]["reduction_100_to_12p5"], 64.0, places=6)
        # Non-tautological closed-form invariant: bitrate * compression_ratio == 24000 * 16 = 384000 bps
        pcm24_bps = 24000.0 * 16.0
        for bps_k, ratio_k in (
            ("moss_16cb_bps", "moss_vs_24k_pcm_ratio"),
            ("wavtokenizer_bps", "wavtokenizer_vs_24k_pcm_ratio"),
            ("dualcodec_6cb_bps", "dualcodec_vs_24k_pcm_ratio"),
        ):
            self.assertAlmostEqual(res["E01-05"][bps_k] * res["E01-05"][ratio_k], pcm24_bps, places=2)
        self.assertGreater(res["E01-05"]["moss_16cb_bps"], res["E01-05"]["dualcodec_6cb_bps"])
        self.assertGreater(res["E01-05"]["dualcodec_6cb_bps"], res["E01-05"]["wavtokenizer_bps"])
        self.assertAlmostEqual(res["E01-06"]["mimi_10m_mib"], 937.5, places=6)
        self.assertFalse(res["E01-08"]["is_realtime_true"])
        self.assertAlmostEqual(res["E01-10"]["cascaded_ms"], 1150.0, places=6)
        self.assertTrue(res["E01-11"]["dpi_holds_all"])
        self.assertAlmostEqual(res["E01-12"]["vera_abs_drop_pp"], 68.7, places=6)

    def test_p1_04_short_duration_ladder_guard_and_vlm_boundary(self):
        # Multimodal vision+text must NOT be misclassified as "Text LLM"
        self.assertNotEqual(classify_model_boundary(["I", "T"], ["T"]), "Text LLM")
        self.assertEqual(classify_model_boundary(["I", "T"], ["T"]), "VLM")
        self.assertEqual(classify_model_boundary(["V", "T"], ["T"]), "VLM")
        self.assertEqual(classify_model_boundary(["I"], ["I"]), "Vision Model")
        self.assertEqual(classify_model_boundary(["T"], ["T"]), "Text LLM")

        # Guard ZeroDivisionError when duration_s * text_rate_tps < 1
        with self.assertRaises(ValueError):
            compute_rate_ladder(0.1, text_rate_tps=4.0)
        # Exact boundary duration_s * text_rate_tps == 1.0 succeeds cleanly
        rows = compute_rate_ladder(0.25, text_rate_tps=4.0)
        self.assertTrue(all(math.isfinite(r["ratio_temporal_vs_text"]) for r in rows))


if __name__ == "__main__":
    unittest.main()
