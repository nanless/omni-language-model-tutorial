"""Chapter 1 runnable exercises E01-01 through E01-12 (Gate 1A pure-NumPy, zero GPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch01.chapter01_experiments
"""
from __future__ import annotations

import time

from codes.chapters.ch01.core.rate_mismatch import (
    attention_flops_vs_rate,
    classify_model_boundary,
    codec_bitrate_bps,
    compare_cascaded_vs_native_v2v,
    compression_ratio_vs_pcm,
    compute_rate_ladder,
    context_kv_scaling_mib,
    dpi_prosody_bottleneck_loss,
    expansion_table_over_durations,
    max_duration_for_context_s,
    paradigm_af_budget,
    streaming_ttfa_ms,
    v2v_latency_sum,
    voice_tax_gap,
    window_vs_hop_rtf_trap,
)


def run_all_experiments() -> dict[str, dict]:
    """Run E01-01..E01-12 deterministically on CPU and return verified numerical summaries."""
    out: dict[str, dict] = {}

    # E01-01: Five-category model boundary classification (ALM, SLM, SDM, OLM, Voice Agent)
    out["E01-01"] = {
        "env_audio_qa": classify_model_boundary(["A", "T"], ["T"], duplex_level="none"),
        "textless_speech": classify_model_boundary(["S"], ["S"], duplex_level="none"),
        "full_duplex_chat": classify_model_boundary(["S"], ["S", "T"], duplex_level="L2"),
        "av_omni_model": classify_model_boundary(["T", "A", "I", "V"], ["T", "S"], duplex_level="L1"),
        "booking_voice_agent": classify_model_boundary(
            ["S", "T"], ["S", "T"], duplex_level="L0", has_external_tools=True
        ),
    }

    # E01-02: Modality rate mismatch ladder for 60 s and 600 s (10 min) audio
    ladder_60 = {r["id"]: r for r in compute_rate_ladder(60.0, text_rate_tps=4.0)}
    ladder_600 = {r["id"]: r for r in compute_rate_ladder(600.0, text_rate_tps=4.0)}
    out["E01-02"] = {
        "units_60s": {
            "pcm_24k": ladder_60["pcm_24k"]["temporal_steps"],
            "mel_100hz": ladder_60["mel_100hz"]["temporal_steps"],
            "ssl_50hz": ladder_60["ssl_50hz"]["temporal_steps"],
            "encodec_75hz_q8_flat": ladder_60["encodec_75hz_q8"]["flattened_units"],
            "mimi_12p5hz_temporal": ladder_60["mimi_12p5hz_q8"]["temporal_steps"],
            "mimi_12p5hz_q8_flat": ladder_60["mimi_12p5hz_q8"]["flattened_units"],
            "text_4tps": ladder_60["speech_text_4tps"]["temporal_steps"],
        },
        "units_600s": {
            "pcm_24k": ladder_600["pcm_24k"]["temporal_steps"],
            "mel_100hz": ladder_600["mel_100hz"]["temporal_steps"],
            "ssl_50hz": ladder_600["ssl_50hz"]["temporal_steps"],
            "encodec_75hz_q8_flat": ladder_600["encodec_75hz_q8"]["flattened_units"],
            "mimi_12p5hz_temporal": ladder_600["mimi_12p5hz_q8"]["temporal_steps"],
            "mimi_12p5hz_q8_flat": ladder_600["mimi_12p5hz_q8"]["flattened_units"],
            "text_4tps": ladder_600["speech_text_4tps"]["temporal_steps"],
        },
        "ratio_pcm_vs_text": round(ladder_60["pcm_24k"]["ratio_temporal_vs_text"], 2),
        "ratio_encodec_flat_vs_text": round(ladder_60["encodec_75hz_q8"]["ratio_flattened_vs_text"], 2),
        "ratio_mimi_temporal_vs_text": round(ladder_60["mimi_12p5hz_q8"]["ratio_temporal_vs_text"], 4),
    }

    # E01-03: Multi-stream sequence expansion over 1 min / 10 min / 1 hr & 128k context limit
    enc_exp = expansion_table_over_durations(75.0, 8, (60.0, 600.0, 3600.0), context_limit=131072)
    mimi_exp = expansion_table_over_durations(12.5, 8, (60.0, 600.0, 3600.0), context_limit=131072)
    out["E01-03"] = {
        "encodec_flat_60_600_3600": [r["flattened_tokens"] for r in enc_exp],
        "encodec_delay_60_600_3600": [r["delay_steps"] for r in enc_exp],
        "mimi_flat_60_600_3600": [r["flattened_tokens"] for r in mimi_exp],
        "mimi_temporal_60_600_3600": [r["t_aud"] for r in mimi_exp],
        "encodec_flat_max_128k_min": round(max_duration_for_context_s(131072, 75.0, 8, layout="flattened") / 60.0, 4),
        "mimi_temporal_max_128k_min": round(max_duration_for_context_s(131072, 12.5, 8, layout="parallel") / 60.0, 4),
    }

    # E01-04: Quadratic self-attention cost reduction across frame rates (10 min audio, d=4096)
    attn_rows = attention_flops_vs_rate(600.0, [100.0, 50.0, 12.5, 4.0], d_model=4096, ref_rate_hz=4.0)
    by_rate = {r["rate_hz"]: r for r in attn_rows}
    out["E01-04"] = {
        "mel_100hz_pairs": int(by_rate[100.0]["attn_pairs"]),
        "mimi_12p5hz_pairs": int(by_rate[12.5]["attn_pairs"]),
        "text_4tps_pairs": int(by_rate[4.0]["attn_pairs"]),
        "reduction_100_to_50": round(by_rate[100.0]["attn_pairs"] / by_rate[50.0]["attn_pairs"], 4),
        "reduction_100_to_12p5": round(by_rate[100.0]["attn_pairs"] / by_rate[12.5]["attn_pairs"], 4),
        "reduction_100_to_4": round(by_rate[100.0]["attn_pairs"] / by_rate[4.0]["attn_pairs"], 4),
        "mel_100hz_per_layer_gflops": round(by_rate[100.0]["per_layer_attn_gflops"], 2),
        "mimi_12p5hz_per_layer_gflops": round(by_rate[12.5]["per_layer_attn_gflops"], 2),
    }

    # E01-05: Exact bitrate formula R = f_r * sum_q log2(V_q) and PCM compression ratios
    r_glm = codec_bitrate_bps(12.5, [16384])
    r_single = codec_bitrate_bps(23.4375, [8192])
    r_neu = codec_bitrate_bps(50.0, [65536])
    r_mimi = codec_bitrate_bps(12.5, [2048] * 8)
    r_enc = codec_bitrate_bps(75.0, [1024] * 8)
    r_step = codec_bitrate_bps(16.7, [1024]) + codec_bitrate_bps(25.0, [4096])
    out["E01-05"] = {
        "glm4voice_bps": round(r_glm, 4),
        "single_codec_bps": round(r_single, 4),
        "neucodec_bps": round(r_neu, 4),
        "mimi_bps": round(r_mimi, 4),
        "encodec_bps": round(r_enc, 4),
        "step_audio_dual_bps": round(r_step, 4),
        "mimi_vs_24k_pcm_ratio": round(compression_ratio_vs_pcm(r_mimi, sample_rate_hz=24000.0), 2),
        "glm_vs_16k_pcm_ratio": round(compression_ratio_vs_pcm(r_glm, sample_rate_hz=16000.0), 2),
    }

    # E01-06: Long-context KV-cache VRAM scaling (32L, 8 KV heads, d_h=128, FP16 -> 128 KiB/tok)
    kv_text_10m = context_kv_scaling_mib(600.0, 4.0)
    kv_mimi_10m = context_kv_scaling_mib(600.0, 12.5)
    kv_ssl_10m = context_kv_scaling_mib(600.0, 50.0)
    kv_enc_10m = context_kv_scaling_mib(600.0, 600.0)
    kv_mimi_1h = context_kv_scaling_mib(3600.0, 12.5)
    out["E01-06"] = {
        "kib_per_token": kv_text_10m["kib_per_token"],
        "text_10m_mib": round(kv_text_10m["total_mib"], 2),
        "mimi_10m_mib": round(kv_mimi_10m["total_mib"], 2),
        "ssl_10m_gib": round(kv_ssl_10m["total_gib"], 4),
        "encodec_flat_10m_gib": round(kv_enc_10m["total_gib"], 4),
        "mimi_1h_gib": round(kv_mimi_1h["total_gib"], 4),
        "max_min_24gib_at_12p5hz": round(kv_mimi_10m["max_minutes_for_budget"], 2),
        "max_min_24gib_at_600hz": round(kv_enc_10m["max_minutes_for_budget"], 2),
    }

    # E01-07: Paradigms A-F 10-min token budget & latency range summary
    p_rows = paradigm_af_budget(duration_s=600.0)
    out["E01-07"] = {
        row["paradigm"]: {
            "input_steps_10m": row["input_steps_for_duration"],
            "ttfa_range_ms": row["ttfa_range_ms"],
        }
        for row in p_rows
    }

    # E01-08: Hop-normalized RTF vs RTFx & Window-Length Trap (win=25ms, hop=10ms, proc=12ms)
    trap = window_vs_hop_rtf_trap(proc_time_ms=12.0, hop_duration_ms=10.0, window_duration_ms=25.0, stream_duration_s=60.0)
    out["E01-08"] = {
        "true_rtf": round(trap["true_rtf"], 4),
        "true_rtfx": round(trap["true_rtfx"], 4),
        "fake_window_rtf": round(trap["fake_window_rtf"], 4),
        "underestimation_factor": round(trap["underestimation_factor"], 4),
        "is_realtime_true": trap["is_realtime_true"],
        "backlog_after_60s_s": round(trap["backlog_after_stream_s"], 4),
    }

    # E01-09: Streaming lookahead vs strictly causal algorithmic TTFA (80 ms hop)
    causal_res = streaming_ttfa_ms(hop_ms=80.0, lookahead_frames=0, compute_ms=35.0, net_ms=60.0)
    look3_res = streaming_ttfa_ms(hop_ms=80.0, lookahead_frames=3, compute_ms=35.0, net_ms=60.0)
    out["E01-09"] = {
        "causal_alg_ms": causal_res["algorithmic_latency_ms"],
        "causal_ttfa_ms": causal_res["total_ttfa_ms"],
        "lookahead3_alg_ms": look3_res["algorithmic_latency_ms"],
        "lookahead3_ttfa_ms": look3_res["total_ttfa_ms"],
        "extra_lookahead_ms": look3_res["total_ttfa_ms"] - causal_res["total_ttfa_ms"],
    }

    # E01-10: Cascaded vs Native Full-Duplex V2V sum & sensitivity to VAD/EOT hangover
    casc_base = {"VAD_EOT": 300.0, "ASR": 200.0, "LLM_TTFT": 350.0, "TTS": 220.0, "NET": 80.0}
    nat_base = {"Codec": 80.0, "DualStream": 100.0, "Vocoder": 60.0, "NET": 80.0}
    cmp_base = compare_cascaded_vs_native_v2v(casc_base, nat_base, human_gap_ms=200.0)
    casc_slow_vad = dict(casc_base, VAD_EOT=650.0)
    slow_sum = v2v_latency_sum(casc_slow_vad, human_gap_ms=200.0)
    out["E01-10"] = {
        "cascaded_ms": cmp_base["cascaded_total_ms"],
        "native_ms": cmp_base["native_total_ms"],
        "speedup_ratio": round(cmp_base["speedup_ratio"], 4),
        "cascaded_excess_human_ms": cmp_base["cascaded_excess_over_human_ms"],
        "native_excess_human_ms": cmp_base["native_excess_over_human_ms"],
        "cascaded_with_650ms_vad": slow_sum["total_ms"],
        "vad_share_when_650ms": round(slow_sum["shares"]["VAD_EOT"], 4),
    }

    # E01-11: Data-Processing Inequality toy mutual-information loss (0% WER sarcasm collapse)
    dpi_25 = dpi_prosody_bottleneck_loss(p_irony=0.25, acoustic_error=0.0, asr_error=0.0)
    dpi_50 = dpi_prosody_bottleneck_loss(p_irony=0.50, acoustic_error=0.0, asr_error=0.0)
    dpi_noisy = dpi_prosody_bottleneck_loss(p_irony=0.25, acoustic_error=0.10, asr_error=0.05)
    out["E01-11"] = {
        "p25_I_audio_bits": round(dpi_25["I_Y_audio_bits"], 6),
        "p25_I_text_bits": round(dpi_25["I_Y_text_bits"], 6),
        "p25_loss_bits": round(dpi_25["mi_loss_bits"], 6),
        "p25_loss_pct": round(dpi_25["mi_loss_fraction"] * 100.0, 2),
        "p50_I_text_bits": round(dpi_50["I_Y_text_bits"], 6),
        "noisy_I_audio_bits": round(dpi_noisy["I_Y_audio_bits"], 6),
        "noisy_I_text_bits": round(dpi_noisy["I_Y_text_bits"], 6),
        "dpi_holds_all": bool(dpi_25["dpi_holds"] and dpi_50["dpi_holds"] and dpi_noisy["dpi_holds"]),
    }

    # E01-12: VERA Voice Tax gap (arXiv:2509.26542: 74.8% text math -> 6.1% voice-native)
    vera_math = voice_tax_gap(text_score_pct=74.8, voice_score_pct=6.1)
    vera_plateau = voice_tax_gap(text_score_pct=74.8, voice_score_pct=10.0)
    out["E01-12"] = {
        "vera_abs_drop_pp": round(vera_math["abs_drop_pp"], 2),
        "vera_retention_pct": round(vera_math["retention_ratio"] * 100.0, 2),
        "vera_relative_tax_pct": round(vera_math["relative_tax_pct"], 2),
        "plateau_abs_drop_pp": round(vera_plateau["abs_drop_pp"], 2),
        "recommended_paradigms": {
            "compliance_finance_qa": "Paradigm A (Cascaded) or Paradigm E (Frozen/Decoupled Thinker-Talker)",
            "ultra_low_latency_companion": "Paradigm D (Full-Duplex Time-Depth, e.g., Moshi-class)",
            "edge_av_realtime_assistant": "Paradigm E (Edge TDM Thinker-Talker, e.g., MiniCPM-o 4.5-class)",
        },
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"=== 第 1 章 12 道零 GPU 实验与练习核验（E01-01 ～ E01-12，耗时 {elapsed_ms:.2f} ms）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
