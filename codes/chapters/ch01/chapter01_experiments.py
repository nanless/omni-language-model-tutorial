"""Chapter 1 runnable exercises E01-01 through E01-12 (Gate 1A pure-NumPy, zero GPU).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch01.chapter01_experiments
    .venv/bin/python -m codes.chapters.ch01.chapter01_experiments --list
    .venv/bin/python -m codes.chapters.ch01.chapter01_experiments --exercise E01-08 --trace
    .venv/bin/python -m codes.chapters.ch01.chapter01_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch01.chapter01_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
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


# ---------------------------------------------------------------------------
# Standalone per-exercise runners (E01-01 .. E01-12)
# ---------------------------------------------------------------------------


def _run_e01_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-01: Five-category model boundary classification (ALM, SLM, SDM, OLM, Voice Agent)."""
    res = {
        "env_audio_qa": classify_model_boundary(["A", "T"], ["T"], duplex_level="none"),
        "textless_speech": classify_model_boundary(["S"], ["S"], duplex_level="none"),
        "full_duplex_chat": classify_model_boundary(["S"], ["S", "T"], duplex_level="L2"),
        "av_omni_model": classify_model_boundary(["T", "A", "I", "V"], ["T", "S"], duplex_level="L1"),
        "booking_voice_agent": classify_model_boundary(
            ["S", "T"], ["S", "T"], duplex_level="L0", has_external_tools=True
        ),
    }
    if trace:
        rows = [
            ("([A,T]->[T], duplex=none)", "环境声问答 ([A,T]->[T], 无双工)", res["env_audio_qa"]),
            ("([S]->[S], duplex=none)", "纯语音模型 ([S]->[S], 无双工)", res["textless_speech"]),
            ("([S]->[S,T], duplex=L2)", "全双工对话 ([S]->[S,T], L2 全双工)", res["full_duplex_chat"]),
            ("([T,A,I,V]->[T,S], duplex=L1)", "音视频全模态 ([T,A,I,V]->[T,S], L1 半双工)", res["av_omni_model"]),
            ("([S,T]->[S,T], tools=True)", "外接工具语音智能体 ([S,T]->[S,T], 含工具)", res["booking_voice_agent"]),
        ]
        for idx, (lbl_en, lbl_zh, cls_name) in enumerate(rows, start=1):
            print(format_trace_step(idx, lbl_en if lang == "en" else lbl_zh, cls_name))
    return res


def _run_e01_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-02: Modality rate mismatch ladder for 60 s and 600 s (10 min) audio."""
    ladder_60 = {r["id"]: r for r in compute_rate_ladder(60.0, text_rate_tps=4.0)}
    ladder_600 = {r["id"]: r for r in compute_rate_ladder(600.0, text_rate_tps=4.0)}
    if trace:
        hdr = "  Representation      | 60 s units  | 600 s units  | Ratio vs 4 tok/s text" if lang == "en" else "  表征形态            | 60 秒单元数 | 600 秒单元数 | 相对 4 tok/s 文本倍率"
        print(hdr)
        print("  " + "-" * 72)
        for key, label, field in (
            ("pcm_24k", "24 kHz PCM", "temporal_steps"),
            ("mel_100hz", "100 Hz Log-Mel", "temporal_steps"),
            ("ssl_50hz", "50 Hz SSL", "temporal_steps"),
            ("encodec_75hz_q8", "75 Hz x8 EnCodec", "flattened_units"),
            ("mimi_12p5hz_q8", "12.5 Hz Mimi (temp)", "temporal_steps"),
            ("speech_text_4tps", "Spoken Text 4 tps", "temporal_steps"),
        ):
            r60 = ladder_60[key]
            r600 = ladder_600[key]
            ratio_key = "ratio_flattened_vs_text" if field == "flattened_units" else "ratio_temporal_vs_text"
            print(f"  {label:<19} | {r60[field]:11,d} | {r600[field]:12,d} | {r60[ratio_key]:8.2f}x")
    return {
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


def _run_e01_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-03: Multi-stream sequence expansion over 1 min / 10 min / 1 hr & 128k context limit."""
    enc_exp = expansion_table_over_durations(75.0, 8, (60.0, 600.0, 3600.0), context_limit=131072)
    mimi_exp = expansion_table_over_durations(12.5, 8, (60.0, 600.0, 3600.0), context_limit=131072)
    enc_max_min = max_duration_for_context_s(131072, 75.0, 8, layout="flattened") / 60.0
    mimi_max_min = max_duration_for_context_s(131072, 12.5, 8, layout="parallel") / 60.0
    if trace:
        if lang == "en":
            print(format_trace_step(1, "EnCodec 75Hz x8 flattened [1m, 10m, 1h]", [r["flattened_tokens"] for r in enc_exp]))
            print(format_trace_step(2, "EnCodec 75Hz x8 delay [1m, 10m, 1h]", [r["delay_steps"] for r in enc_exp]))
            print(format_trace_step(3, "128k (131072) context ceiling", f"EnCodec flat={enc_max_min:.2f} min vs Mimi temporal={mimi_max_min:.2f} min"))
        else:
            print(format_trace_step(1, "EnCodec 75Hz x8 展平步数 [1m, 10m, 1h]", [r["flattened_tokens"] for r in enc_exp]))
            print(format_trace_step(2, "EnCodec 75Hz x8 延迟步数 [1m, 10m, 1h]", [r["delay_steps"] for r in enc_exp]))
            print(format_trace_step(3, "128k 上下文上限续航", f"EnCodec 展平={enc_max_min:.2f} min vs Mimi 时间步={mimi_max_min:.2f} min"))
    return {
        "encodec_flat_60_600_3600": [r["flattened_tokens"] for r in enc_exp],
        "encodec_delay_60_600_3600": [r["delay_steps"] for r in enc_exp],
        "mimi_flat_60_600_3600": [r["flattened_tokens"] for r in mimi_exp],
        "mimi_temporal_60_600_3600": [r["t_aud"] for r in mimi_exp],
        "encodec_flat_max_128k_min": round(enc_max_min, 4),
        "mimi_temporal_max_128k_min": round(mimi_max_min, 4),
    }


def _run_e01_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-04: Quadratic self-attention cost reduction across frame rates (10 min audio, d=4096)."""
    attn_rows = attention_flops_vs_rate(600.0, [100.0, 50.0, 12.5, 4.0], d_model=4096, ref_rate_hz=4.0)
    by_rate = {r["rate_hz"]: r for r in attn_rows}
    if trace:
        for idx, row in enumerate(attn_rows, start=1):
            if lang == "en":
                print(
                    format_trace_step(
                        idx,
                        f"f_r={row['rate_hz']:5.1f} Hz (N={row['seq_len']:,})",
                        f"N^2={int(row['attn_pairs']):,}, per-layer={row['per_layer_attn_gflops']:,.2f} GFLOPs ({row['quadratic_ratio_vs_ref']:.2f}x vs 4Hz)",
                    )
                )
            else:
                print(
                    format_trace_step(
                        idx,
                        f"帧率 f_r={row['rate_hz']:5.1f} Hz (步数 N={row['seq_len']:,})",
                        f"注意力对 N^2={int(row['attn_pairs']):,}, 单层算力={row['per_layer_attn_gflops']:,.2f} GFLOPs (相对 4 Hz 为 {row['quadratic_ratio_vs_ref']:.2f}x)",
                    )
                )
    return {
        "mel_100hz_pairs": int(by_rate[100.0]["attn_pairs"]),
        "mimi_12p5hz_pairs": int(by_rate[12.5]["attn_pairs"]),
        "text_4tps_pairs": int(by_rate[4.0]["attn_pairs"]),
        "reduction_100_to_50": round(by_rate[100.0]["attn_pairs"] / by_rate[50.0]["attn_pairs"], 4),
        "reduction_100_to_12p5": round(by_rate[100.0]["attn_pairs"] / by_rate[12.5]["attn_pairs"], 4),
        "reduction_100_to_4": round(by_rate[100.0]["attn_pairs"] / by_rate[4.0]["attn_pairs"], 4),
        "mel_100hz_per_layer_gflops": round(by_rate[100.0]["per_layer_attn_gflops"], 2),
        "mimi_12p5hz_per_layer_gflops": round(by_rate[12.5]["per_layer_attn_gflops"], 2),
    }


def _run_e01_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-05: 2025-2026 discrete audio tokenizer bitrates & 24 kHz 16-bit PCM compression ratios."""
    r_moss = codec_bitrate_bps(12.5, [1024] * 16)
    r_wavtok = codec_bitrate_bps(40.0, [4096])
    r_dual = codec_bitrate_bps(12.5, [16384] + [1024] * 5)
    moss_comp = compression_ratio_vs_pcm(r_moss, sample_rate_hz=24000.0, bits_per_sample=16)
    wavtok_comp = compression_ratio_vs_pcm(r_wavtok, sample_rate_hz=24000.0, bits_per_sample=16)
    dual_comp = compression_ratio_vs_pcm(r_dual, sample_rate_hz=24000.0, bits_per_sample=16)
    if trace:
        for idx, (name_en, name_zh, bps, comp) in enumerate(
            [
                ("MOSS-Audio-Tokenizer 16-cb (12.5 Hz, 16x1024)", "MOSS-Audio-Tokenizer 16 码本 (12.5 Hz, 16x1024)", r_moss, moss_comp),
                ("WavTokenizer single-cb (40 Hz, V=4096)", "WavTokenizer 单码本 (40 Hz, V=4096)", r_wavtok, wavtok_comp),
                ("DualCodec 6-cb (12.5 Hz, 16384 + 5x1024)", "DualCodec 6 码本 (12.5 Hz, 16384 + 5x1024)", r_dual, dual_comp),
            ],
            start=1,
        ):
            if lang == "en":
                print(format_trace_step(idx, name_en, f"{bps:.1f} bps ({comp:.1f}x vs 24k 16-bit PCM)"))
            else:
                print(format_trace_step(idx, name_zh, f"{bps:.1f} bps (相对 24 kHz 16-bit PCM 压缩 {comp:.1f}x)"))
    return {
        "moss_16cb_bps": round(r_moss, 4),
        "wavtokenizer_bps": round(r_wavtok, 4),
        "dualcodec_6cb_bps": round(r_dual, 4),
        "moss_vs_24k_pcm_ratio": round(moss_comp, 2),
        "wavtokenizer_vs_24k_pcm_ratio": round(wavtok_comp, 2),
        "dualcodec_vs_24k_pcm_ratio": round(dual_comp, 2),
    }


def _run_e01_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-06: Long-context KV-cache VRAM scaling (32L, 8 KV heads, d_h=128, FP16 -> 128 KiB/tok)."""
    kv_text_10m = context_kv_scaling_mib(600.0, 4.0)
    kv_mimi_10m = context_kv_scaling_mib(600.0, 12.5)
    kv_ssl_10m = context_kv_scaling_mib(600.0, 50.0)
    kv_enc_10m = context_kv_scaling_mib(600.0, 600.0)
    kv_mimi_1h = context_kv_scaling_mib(3600.0, 12.5)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Per-token KV cost (32L/8KV/128d/FP16)", kv_text_10m["kib_per_token"], unit="KiB/tok"))
            print(format_trace_step(2, "10-min KV cache: Text vs Mimi vs SSL vs EnCodec-flat", f"{kv_text_10m['total_mib']:.1f} MiB | {kv_mimi_10m['total_mib']:.1f} MiB | {kv_ssl_10m['total_gib']:.2f} GiB | {kv_enc_10m['total_gib']:.2f} GiB"))
            print(format_trace_step(3, "24 GiB VRAM ceiling", f"12.5 Hz={kv_mimi_10m['max_minutes_for_budget']:.1f} min vs 600 Hz={kv_enc_10m['max_minutes_for_budget']:.2f} min"))
        else:
            print(format_trace_step(1, "单步 KV 显存成本 (32L/8KV/128d/FP16)", kv_text_10m["kib_per_token"], unit="KiB/tok"))
            print(format_trace_step(2, "10 分钟 KV 显存: 文本 | Mimi | SSL | EnCodec展平", f"{kv_text_10m['total_mib']:.1f} MiB | {kv_mimi_10m['total_mib']:.1f} MiB | {kv_ssl_10m['total_gib']:.2f} GiB | {kv_enc_10m['total_gib']:.2f} GiB"))
            print(format_trace_step(3, "24 GiB 显存墙上限时长", f"12.5 Hz={kv_mimi_10m['max_minutes_for_budget']:.1f} min vs 600 Hz={kv_enc_10m['max_minutes_for_budget']:.2f} min"))
    return {
        "kib_per_token": kv_text_10m["kib_per_token"],
        "text_10m_mib": round(kv_text_10m["total_mib"], 2),
        "mimi_10m_mib": round(kv_mimi_10m["total_mib"], 2),
        "ssl_10m_gib": round(kv_ssl_10m["total_gib"], 4),
        "encodec_flat_10m_gib": round(kv_enc_10m["total_gib"], 4),
        "mimi_1h_gib": round(kv_mimi_1h["total_gib"], 4),
        "max_min_24gib_at_12p5hz": round(kv_mimi_10m["max_minutes_for_budget"], 2),
        "max_min_24gib_at_600hz": round(kv_enc_10m["max_minutes_for_budget"], 2),
    }


def _run_e01_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-07: Paradigms A-F 10-min token budget & latency range summary."""
    p_rows = paradigm_af_budget(duration_s=600.0)
    if trace:
        for idx, row in enumerate(p_rows, start=1):
            if lang == "en":
                print(
                    format_trace_step(
                        idx,
                        f"Paradigm {row['paradigm']} ({row['name']})",
                        f"10m steps={row['input_steps_for_duration']:,}, TTFA={row['ttfa_range_ms']}, duplex={row['duplex_support']}",
                    )
                )
            else:
                print(
                    format_trace_step(
                        idx,
                        f"范式 {row['paradigm']} ({row['name']})",
                        f"10 分钟输入步数={row['input_steps_for_duration']:,}, 首包延迟 TTFA={row['ttfa_range_ms']}, 双工支持={row['duplex_support']}",
                    )
                )
    return {
        row["paradigm"]: {
            "input_steps_10m": row["input_steps_for_duration"],
            "ttfa_range_ms": row["ttfa_range_ms"],
        }
        for row in p_rows
    }


def _run_e01_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Compare constant service time with two alternating service times."""
    wait_ms = 0.0
    waits = []
    for service_ms in (15.0, 4.0) * 3:
        waits.append(wait_ms)
        wait_ms = max(0.0, wait_ms + service_ms - 10.0)
    trap = window_vs_hop_rtf_trap(proc_time_ms=12.0, hop_duration_ms=10.0, window_duration_ms=25.0, stream_duration_s=60.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "True hop-normalized RTF = 12/10", f"{trap['true_rtf']:.2f} (RTFx={trap['true_rtfx']:.4f}, live={trap['is_realtime_true']})"))
            print(format_trace_step(2, "Fake window-normalized RTF = 12/25", f"{trap['fake_window_rtf']:.2f} ({trap['underestimation_factor']:.1f}x underestimate!)"))
            print(format_trace_step(3, "Queue backlog after 60 s continuous stream", round(trap["backlog_after_stream_s"], 2), unit="s"))
        else:
            print(format_trace_step(1, "真实帧移归一化 RTF = 12/10", f"{trap['true_rtf']:.2f} (RTFx={trap['true_rtfx']:.4f}, 可实时={trap['is_realtime_true']})"))
            print(format_trace_step(2, "虚假窗长归一化 RTF = 12/25", f"{trap['fake_window_rtf']:.2f} (凭空低估 {trap['underestimation_factor']:.1f}x!)"))
            print(format_trace_step(3, "连续推流 60 秒累积排队积压", round(trap["backlog_after_stream_s"], 2), unit="s"))
        print(format_trace_step(4, "Waiting time (15, 4 ms)" if lang == "en" else "交替耗时 15、4 ms 的排队等待", waits, unit="ms"))
    return {
        "alternating_wait_ms": waits,
        "true_rtf": round(trap["true_rtf"], 4),
        "true_rtfx": round(trap["true_rtfx"], 4),
        "fake_window_rtf": round(trap["fake_window_rtf"], 4),
        "underestimation_factor": round(trap["underestimation_factor"], 4),
        "is_realtime_true": trap["is_realtime_true"],
        "backlog_after_60s_s": round(trap["backlog_after_stream_s"], 4),
    }


def _run_e01_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-09: Streaming lookahead vs strictly causal algorithmic TTFA (80 ms hop)."""
    causal_res = streaming_ttfa_ms(hop_ms=80.0, lookahead_frames=0, compute_ms=35.0, net_ms=60.0)
    look3_res = streaming_ttfa_ms(hop_ms=80.0, lookahead_frames=3, compute_ms=35.0, net_ms=60.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Strictly causal (lookahead=0, 80ms hop)", f"alg={causal_res['algorithmic_latency_ms']} ms, TTFA={causal_res['total_ttfa_ms']} ms"))
            print(format_trace_step(2, "3-frame lookahead (3*80ms extra wait)", f"alg={look3_res['algorithmic_latency_ms']} ms, TTFA={look3_res['total_ttfa_ms']} ms"))
        else:
            print(format_trace_step(1, "严格因果 (0 帧前瞻, 80 ms 帧移)", f"算法延迟={causal_res['algorithmic_latency_ms']} ms, TTFA={causal_res['total_ttfa_ms']} ms"))
            print(format_trace_step(2, "3 帧前瞻 (额外等 3*80 ms)", f"算法延迟={look3_res['algorithmic_latency_ms']} ms, TTFA={look3_res['total_ttfa_ms']} ms"))
    return {
        "causal_alg_ms": causal_res["algorithmic_latency_ms"],
        "causal_ttfa_ms": causal_res["total_ttfa_ms"],
        "lookahead3_alg_ms": look3_res["algorithmic_latency_ms"],
        "lookahead3_ttfa_ms": look3_res["total_ttfa_ms"],
        "extra_lookahead_ms": look3_res["total_ttfa_ms"] - causal_res["total_ttfa_ms"],
    }


def _run_e01_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-10: Cascaded vs Native Full-Duplex V2V sum & sensitivity to VAD/EOT hangover."""
    casc_base = {"VAD_EOT": 300.0, "ASR": 200.0, "LLM_TTFT": 350.0, "TTS": 220.0, "NET": 80.0}
    nat_base = {"Codec": 80.0, "DualStream": 100.0, "Vocoder": 60.0, "NET": 80.0}
    cmp_base = compare_cascaded_vs_native_v2v(casc_base, nat_base, human_gap_ms=200.0)
    casc_slow_vad = dict(casc_base, VAD_EOT=650.0)
    slow_sum = v2v_latency_sum(casc_slow_vad, human_gap_ms=200.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Cascaded V2V total (human gap=200 ms)", f"{cmp_base['cascaded_total_ms']} ms (+{cmp_base['cascaded_excess_over_human_ms']} ms excess)"))
            print(format_trace_step(2, "Native full-duplex V2V total", f"{cmp_base['native_total_ms']} ms ({cmp_base['speedup_ratio']:.2f}x faster)"))
            print(format_trace_step(3, "Raising VAD hangover to 650 ms", f"total={slow_sum['total_ms']} ms (VAD share={slow_sum['shares']['VAD_EOT']*100:.2f}%)"))
        else:
            print(format_trace_step(1, "级联链路总延迟 (人类停顿 200 ms)", f"{cmp_base['cascaded_total_ms']} ms (超出人类 +{cmp_base['cascaded_excess_over_human_ms']} ms)"))
            print(format_trace_step(2, "原生全双工总延迟", f"{cmp_base['native_total_ms']} ms (提速 {cmp_base['speedup_ratio']:.2f}x)"))
            print(format_trace_step(3, "VAD 静音判停升至 650 ms", f"总延迟={slow_sum['total_ms']} ms (VAD 占比={slow_sum['shares']['VAD_EOT']*100:.2f}%)"))
    return {
        "cascaded_ms": cmp_base["cascaded_total_ms"],
        "native_ms": cmp_base["native_total_ms"],
        "speedup_ratio": round(cmp_base["speedup_ratio"], 4),
        "cascaded_excess_human_ms": cmp_base["cascaded_excess_over_human_ms"],
        "native_excess_human_ms": cmp_base["native_excess_over_human_ms"],
        "cascaded_with_650ms_vad": slow_sum["total_ms"],
        "vad_share_when_650ms": round(slow_sum["shares"]["VAD_EOT"], 4),
    }


def _run_e01_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-11: Data-Processing Inequality toy mutual-information loss (0% WER sarcasm collapse)."""
    dpi_25 = dpi_prosody_bottleneck_loss(p_irony=0.25, acoustic_error=0.0, asr_error=0.0)
    dpi_50 = dpi_prosody_bottleneck_loss(p_irony=0.50, acoustic_error=0.0, asr_error=0.0)
    dpi_noisy = dpi_prosody_bottleneck_loss(p_irony=0.25, acoustic_error=0.10, asr_error=0.05)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "0% WER, p_irony=0.25", f"I(Y;X)={dpi_25['I_Y_audio_bits']:.4f} bit -> I(Y;W_hat)={dpi_25['I_Y_text_bits']:.4f} bit (loss={dpi_25['mi_loss_fraction']*100:.2f}%)"))
            print(format_trace_step(2, "0% WER, p_irony=0.50 (total text collapse)", f"I(Y;W_hat)={dpi_50['I_Y_text_bits']:.4f} bit"))
            print(format_trace_step(3, "Noisy (eps_a=0.10, eps_w=0.05)", f"I(Y;X)={dpi_noisy['I_Y_audio_bits']:.4f} >= I(Y;W_hat)={dpi_noisy['I_Y_text_bits']:.4f} bit"))
        else:
            print(format_trace_step(1, "0% WER 反讽比例 p=0.25", f"I(Y;X)={dpi_25['I_Y_audio_bits']:.4f} bit -> I(Y;W_hat)={dpi_25['I_Y_text_bits']:.4f} bit (损失 {dpi_25['mi_loss_fraction']*100:.2f}%)"))
            print(format_trace_step(2, "0% WER 反讽比例 p=0.50（纯文本彻底归零）", f"I(Y;W_hat)={dpi_50['I_Y_text_bits']:.4f} bit"))
            print(format_trace_step(3, "有噪信道 (eps_a=0.10, eps_w=0.05)", f"I(Y;X)={dpi_noisy['I_Y_audio_bits']:.4f} >= I(Y;W_hat)={dpi_noisy['I_Y_text_bits']:.4f} bit"))
    return {
        "p25_I_audio_bits": round(dpi_25["I_Y_audio_bits"], 6),
        "p25_I_text_bits": round(dpi_25["I_Y_text_bits"], 6),
        "p25_loss_bits": round(dpi_25["mi_loss_bits"], 6),
        "p25_loss_pct": round(dpi_25["mi_loss_fraction"] * 100.0, 2),
        "p50_I_text_bits": round(dpi_50["I_Y_text_bits"], 6),
        "noisy_I_audio_bits": round(dpi_noisy["I_Y_audio_bits"], 6),
        "noisy_I_text_bits": round(dpi_noisy["I_Y_text_bits"], 6),
        "dpi_holds_all": bool(dpi_25["dpi_holds"] and dpi_50["dpi_holds"] and dpi_noisy["dpi_holds"]),
    }


def _run_e01_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E01-12: VERA Voice Tax gap (arXiv:2509.26542: 74.8% text math -> 6.1% voice-native)."""
    vera_math = voice_tax_gap(text_score_pct=74.8, voice_score_pct=6.1)
    vera_plateau = voice_tax_gap(text_score_pct=74.8, voice_score_pct=10.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "VERA Math (74.8% text -> 6.1% voice)", f"drop={vera_math['abs_drop_pp']:.2f} pp, retention={vera_math['retention_ratio']*100:.2f}%, rel_tax={vera_math['relative_tax_pct']:.2f}%"))
            print(format_trace_step(2, "Voice-native plateau (10.0% voice)", f"drop={vera_plateau['abs_drop_pp']:.2f} pp"))
        else:
            print(format_trace_step(1, "VERA 数学推理 (74.8% 文本 -> 6.1% 原生语音)", f"绝对跌落={vera_math['abs_drop_pp']:.2f} pp, 保留率={vera_math['retention_ratio']*100:.2f}%, 相对语音税={vera_math['relative_tax_pct']:.2f}%"))
            print(format_trace_step(2, "10.0% 原生上限对比", f"绝对跌落={vera_plateau['abs_drop_pp']:.2f} pp"))
    return {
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


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (aligned 1:1 with Ch 01 §1.5.2 T1-T4 Roadmap)
# ---------------------------------------------------------------------------

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E01-01",
        tier=1,
        title_zh="五类语音与全模态系统的严格边界判定",
        title_en="Formal Boundary Classification Across Five Audio & Omni Systems",
        equations=("§1.1.1",),
        epistemic="exact",
        fn=_run_e01_01,
        section="§1.1.1",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="将 booking_voice_agent 的 has_external_tools 改为 False，观察分类如何退回 SDM。",
        try_it_en="Toggle has_external_tools=False on the voice agent to see it revert to SDM.",
    ),
    ExerciseSpec(
        id="E01-02",
        tier=1,
        title_zh="音频到文本的模态速率阶梯（60 秒与 10 分钟）",
        title_en="Modality Rate Mismatch Ladder Over 60 Seconds and 10 Minutes",
        equations=("Eq. 1-1",),
        epistemic="exact",
        fn=_run_e01_02,
        section="§1.2.1",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="调节口语文本速率参数 text_rate_tps（默认 4.0 tok/s），对比 24 kHz PCM 与 12.5 Hz Mimi 相对文本的倍率鸿沟。",
        try_it_en="Adjust text_rate_tps (default 4.0 tok/s) to contrast the 6000x PCM-to-text gap with Mimi's 3.125x temporal ratio.",
    ),
    ExerciseSpec(
        id="E01-03",
        tier=2,
        title_zh="多码本序列展开与 128k 上下文临界时长",
        title_en="Multi-Codebook Sequence Expansion & 128k Context Horizon",
        equations=("Eq. 1-1", "Eq. 1-2"),
        epistemic="exact",
        fn=_run_e01_03,
        section="§1.2.2",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="观察 75 Hz x 8 展平仅能装下 3.64 分钟音频，而 12.5 Hz 并行/延迟可撑到 174.8 分钟。",
        try_it_en="Notice 75 Hz x8 flattened fills 128k in 3.64 min vs 174.8 min at 12.5 Hz temporal.",
    ),
    ExerciseSpec(
        id="E01-04",
        tier=2,
        title_zh="二次自注意力算力爆炸与帧率平方缩减",
        title_en="Quadratic Self-Attention Compute & Squared Frame-Rate Savings",
        equations=("Eq. 1-4",),
        epistemic="exact",
        fn=_run_e01_04,
        section="§1.2.3",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="调整音频时长参数 duration_s（默认 600.0 s），核验帧率从 100 Hz 降 8 倍到 12.5 Hz 如何始终砍掉 64 倍注意力算力。",
        try_it_en="Sweep duration_s (default 600.0 s) to verify an 8x rate drop (100 -> 12.5 Hz) always yields a 64x quadratic attention saving.",
    ),
    ExerciseSpec(
        id="E01-05",
        tier=1,
        title_zh="2025–2026 离散音频 tokenizer 码率与 24 kHz PCM 压缩比",
        title_en="2025-2026 Discrete Audio Tokenizer Bitrates & 24 kHz PCM Compression Ratios",
        equations=("Eq. 1-3",),
        epistemic="exact",
        fn=_run_e01_05,
        section="§1.2.2",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="WavTokenizer 每秒 40 帧，单码本为 480 bps。DualCodec 每秒 12.5 帧，六码本合计 800 bps。比较 2 秒音频各需多少个时间步。",
        try_it_en="Compare the time steps for two seconds of audio with WavTokenizer (40 Hz, one codebook, 480 bps) and DualCodec (12.5 Hz, six codebooks, 800 bps).",
    ),
    ExerciseSpec(
        id="E01-06",
        tier=2,
        title_zh="长上下文 GQA 模型的 KV 缓存显存预算",
        title_en="Long-Context GQA KV-Cache Memory Budget in Binary Units",
        equations=("Eq. 1-5",),
        epistemic="exact",
        fn=_run_e01_06,
        section="§1.2.3",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="对比 10 分钟音频在 12.5 Hz (937.5 MiB) 与 600 Hz 展平 (43.95 GiB) 下的显存断崖。",
        try_it_en="Contrast 937.5 MiB (12.5 Hz) vs 43.95 GiB (600 Hz flattened) for 10 min audio.",
    ),
    ExerciseSpec(
        id="E01-07",
        tier=3,
        title_zh="六大架构范式的 10 分钟步数与首包延迟对照",
        title_en="Six-Paradigm 10-Minute Step Budgets & Cold-Start TTFA Ranges",
        equations=("§1.3.2",),
        epistemic="stylized_model",
        fn=_run_e01_07,
        section="§1.3.2",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="比较范式 A 极省步数 (2,400) 与范式 D/E 极低 TTFA (160–250 ms) 的工程权衡。",
        try_it_en="Compare Paradigm A's minimal steps (2,400) against Paradigm D/E's 160-250 ms TTFA.",
    ),
    ExerciseSpec(
        id="E01-08",
        tier=3,
        title_zh="帧移归一化 RTF 与分析窗长陷阱",
        title_en="Hop-Normalized Real-Time Factor & the Window-Length Trap",
        equations=("Eq. 1-6", "Eq. 1-7"),
        epistemic="exact",
        fn=_run_e01_08,
        section="§1.4.1",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="把 proc_time_ms 降到 9.5 ms，观察真实 RTF 跌破 1.0 后 60 秒积压立即清零。",
        try_it_en="Lower proc_time_ms to 9.5 ms to cross RTF < 1.0 and eliminate 60 s queue backlog.",
    ),
    ExerciseSpec(
        id="E01-09",
        tier=3,
        title_zh="严格因果与 3 帧前瞻的算法延迟和 TTFA 核算",
        title_en="Algorithmic Latency & TTFA for Strictly Causal vs. 3-Frame Lookahead",
        equations=("Eq. 1-8",),
        epistemic="exact",
        fn=_run_e01_09,
        section="§1.4.1",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="仅增加 3 帧前瞻即让 80 ms 帧移系统额外等待 240 ms，直接跨过人类停顿红线。",
        try_it_en="Adding just 3 lookahead frames at 80 ms hop adds 240 ms, breaching human turn gaps.",
    ),
    ExerciseSpec(
        id="E01-10",
        tier=3,
        title_zh="级联 vs. 原生全双工 V2V 延迟及端点等待敏感度",
        title_en="Cascaded vs. Native Full-Duplex V2V Latency & VAD Sensitivity",
        equations=("Eq. 1-9",),
        epistemic="exact",
        fn=_run_e01_10,
        section="§1.4.2",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="观察保守 VAD 挂起 650 ms 如何独占级联总延迟 43.3%，成为最大延迟元凶。",
        try_it_en="See how a 650 ms VAD hangover alone consumes 43.3% of total cascaded V2V latency.",
    ),
    ExerciseSpec(
        id="E01-11",
        tier=4,
        title_zh="数据处理不等式与纯文本瓶颈的反讽信息损失",
        title_en="Data-Processing Inequality & Prosodic Information Loss in Text",
        equations=("Eq. 1-10",),
        epistemic="mechanistic_toy",
        fn=_run_e01_11,
        section="§1.4.3",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="在 0% WER 下将 p_irony 从 0.25 调至 0.50，见证纯文本互信息彻底坍缩为 0 bit。",
        try_it_en="Raise p_irony from 0.25 to 0.50 at 0% WER and watch text MI collapse to 0 bits.",
    ),
    ExerciseSpec(
        id="E01-12",
        tier=4,
        title_zh="“语音税”定量刻画与三类业务场景的范式选型",
        title_en="Quantifying the 'Voice Tax' & Matching Paradigms to Workloads",
        equations=("§1.4.4",),
        epistemic="exact",
        fn=_run_e01_12,
        section="§1.4.4",
        kernel="ch01/core/rate_mismatch.py",
        try_it_zh="对比 68.7 pp 数学语音税落差，思考为何金融合规问答不能盲目上全耦合原生模型。",
        try_it_en="Review the 68.7 pp VERA math drop and why compliance Q&A favors decoupled Thinkers.",
    ),
)


def build_cli() -> ChapterCLI:
    """Build the unified Chapter 1 CLI runner."""
    return ChapterCLI(
        chapter_id="ch01",
        title_zh="第 1 章 · 问题定义、模态速率鸿沟与六大架构范式",
        title_en="Chapter 1: Problem Definition, Rate Mismatch & Six Paradigms",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Run E01-01..E01-12 deterministically on CPU and return verified numerical summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
