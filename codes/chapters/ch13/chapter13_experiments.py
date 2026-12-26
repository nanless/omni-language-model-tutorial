"""Chapter 13 runnable zero-GPU experiments E13-01 through E13-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch13.chapter13_experiments
    .venv/bin/python -m codes.chapters.ch13.chapter13_experiments --list
    .venv/bin/python -m codes.chapters.ch13.chapter13_experiments --exercise E13-01 --trace
    .venv/bin/python -m codes.chapters.ch13.chapter13_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch13.chapter13_experiments --json
"""
from __future__ import annotations

from functools import lru_cache
import sys
from typing import Any, Sequence

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch00.core.math_foundations import kv_cache_bytes, pcm_sqnr_db
from codes.chapters.ch13.core.consistency_pruning_toy import (
    audiokv_layered_compression_budget,
    audiotetris_transition_pruner,
    curved_flow_exact_map,
    curved_flow_velocity,
    exact_meanflow_avg_velocity,
    few_step_distill_rtfx_table,
    integrate_ode_euler,
    integrate_ode_midpoint,
    spark_periodic_early_exit_sim,
    triage_closed_form_pruner,
    verify_meanflow_identity,
    verify_shortcut_binary_consistency,
)
from codes.chapters.ch13.core.hetero_quantization import (
    hessian_mixed_precision_allocator,
    per_tensor_vs_per_channel_sqnr,
    simulate_encoder_w4a8_vs_w4a4,
    simulate_llm_lexical_blindspot,
    simulate_vocoder_quant_cliff,
    uniform_quantize_asymmetric,
    uniform_quantize_symmetric,
)
from codes.chapters.ch13.core.kv_cache_vram import (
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


def _toy_fricative_speech(n_samples: int = 8192, sample_rate: int = 16000) -> np.ndarray:
    """Compact deterministic speech-like test clip with voiced vowel + 4.5-6.5 kHz fricative."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(12090)
    f0 = 140.0 + 18.0 * np.sin(2.0 * np.pi * 2.2 * t)
    ph = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    voiced = (
        0.55 * np.sin(ph)
        + 0.30 * np.sin(2.0 * ph)
        + 0.18 * np.sin(3.0 * ph)
        + 0.12 * np.sin(5.0 * ph)
    )
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    band = np.exp(-0.5 * ((freqs - 5200.0) / 900.0) ** 2)
    fric = np.fft.irfft(spec * band, n=n_samples)
    fric = 0.25 * fric / (float(np.max(np.abs(fric))) + 1e-12)
    env_v = np.where((t >= 0.04) & (t <= 0.46), np.sin(np.pi * np.clip((t - 0.04) / 0.42, 0.0, 1.0)), 0.0)
    env_f = np.where((t >= 0.18) & (t <= 0.34), np.sin(np.pi * np.clip((t - 0.18) / 0.16, 0.0, 1.0)), 0.0)
    sig = voiced * env_v + fric * env_f
    return 0.75 * sig / (float(np.max(np.abs(sig))) + 1e-12)


@lru_cache(maxsize=1)
def _cached_fricative_speech() -> np.ndarray:
    """Memoize the deterministic fricative speech probe shared by E13-09 and E13-10."""
    return _toy_fricative_speech()


def _run_e12_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rtx = HARDWARE_SPECS["RTX_4090"]
    m4 = HARDWARE_SPECS["M4_MAX"]
    rtx_ridge_fp16 = roofline_ridge_point(rtx["peak_fp16_tflops"], rtx["hbm_bw_tb_s"])
    rtx_ridge_fp8 = roofline_ridge_point(rtx["peak_fp8_tflops"], rtx["hbm_bw_tb_s"])
    m4_ridge_fp16 = roofline_ridge_point(m4["peak_fp16_tflops"], m4["hbm_bw_tb_s"])
    dec_b1_4090 = linear_prefill_decode_roofline(
        1, 1, 4096, 4096, bytes_per_weight=2.0, peak_tflops=rtx["peak_fp16_tflops"], hbm_bw_tb_s=rtx["hbm_bw_tb_s"]
    )
    dec_b1_m4 = linear_prefill_decode_roofline(
        1, 1, 4096, 4096, bytes_per_weight=2.0, peak_tflops=m4["peak_fp16_tflops"], hbm_bw_tb_s=m4["hbm_bw_tb_s"]
    )
    dec_b32_4090 = linear_prefill_decode_roofline(
        32, 1, 4096, 4096, bytes_per_weight=2.0, peak_tflops=rtx["peak_fp16_tflops"], hbm_bw_tb_s=rtx["hbm_bw_tb_s"]
    )
    prefill_2k_4090 = linear_prefill_decode_roofline(
        1, 2048, 4096, 4096, bytes_per_weight=2.0, peak_tflops=rtx["peak_fp16_tflops"], hbm_bw_tb_s=rtx["hbm_bw_tb_s"]
    )
    res = {
        "rtx4090_ridge_fp16_flop_b": round(rtx_ridge_fp16, 2),
        "rtx4090_ridge_fp8_flop_b": round(rtx_ridge_fp8, 2),
        "m4max_ridge_fp16_flop_b": round(m4_ridge_fp16, 2),
        "decode_b1_intensity": round(float(dec_b1_4090["arithmetic_intensity_flop_per_byte"]), 4),
        "decode_b1_rtx4090_util_pct": round(float(dec_b1_4090["utilization_pct"]), 3),
        "decode_b1_m4max_util_pct": round(float(dec_b1_m4["utilization_pct"]), 3),
        "decode_b1_regime": dec_b1_4090["regime"],
        "decode_b32_intensity": round(float(dec_b32_4090["arithmetic_intensity_flop_per_byte"]), 3),
        "prefill_2k_intensity": round(float(prefill_2k_4090["arithmetic_intensity_flop_per_byte"]), 2),
        "prefill_2k_util_pct": round(float(prefill_2k_4090["utilization_pct"]), 2),
        "prefill_2k_regime": prefill_2k_4090["regime"],
    }
    if trace:
        print(
            format_trace_step(
                1,
                "RTX 4090 与 Apple M4 Max Roofline 拐点 I*" if lang == "zh" else "RTX 4090 & Apple M4 Max Roofline ridge points I*",
                f"RTX 4090 FP16/FP8={res['rtx4090_ridge_fp16_flop_b']:.2f}/{res['rtx4090_ridge_fp8_flop_b']:.2f} FLOP/B | M4 Max FP16={res['m4max_ridge_fp16_flop_b']:.2f} FLOP/B",
            )
        )
        print(
            format_trace_step(
                2,
                "Decode (B=1/32) vs Prefill (2048) 算术强度与算力利用率" if lang == "zh" else "Decode (B=1/32) vs. Prefill (2048) intensity & utilization",
                (
                    f"B=1 decode: I={res['decode_b1_intensity']:.4f} (4090 util={res['decode_b1_rtx4090_util_pct']:.2f}%, M4 util={res['decode_b1_m4max_util_pct']:.2f}%, {res['decode_b1_regime']}) | "
                    f"B=32 decode: I={res['decode_b32_intensity']:.2f} | "
                    f"2K prefill: I={res['prefill_2k_intensity']:.1f} ({res['prefill_2k_util_pct']:.1f}%, {res['prefill_2k_regime']})"
                ),
            )
        )
    return res


def _run_e12_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    kv_per_tok_fp16 = kv_cache_bytes(32, 8, 128, 1, batch_size=1, bytes_per_elem=2)
    kv_per_tok_fp8 = kv_cache_bytes(32, 8, 128, 1, batch_size=1, bytes_per_elem=1)
    c_7b_fp16 = hbm_concurrency_ceiling(
        7.6, 2.0, kv_per_tok_fp16, 8192, hbm_bw_tb_s=3.35, token_rate_hz=12.5, bw_efficiency=0.75
    )
    c_moe_fp8 = hbm_concurrency_ceiling(
        3.3, 1.0, kv_per_tok_fp8, 8192, hbm_bw_tb_s=3.35, token_rate_hz=12.5, bw_efficiency=0.75
    )
    c_50hz_fp16 = hbm_concurrency_ceiling(
        7.6, 2.0, kv_per_tok_fp16, 60000, hbm_bw_tb_s=3.35, token_rate_hz=50.0, bw_efficiency=0.75
    )
    res = {
        "kv_per_tok_fp16_kib": round(kv_per_tok_fp16 / 1024.0, 2),
        "dense7b_fp16_c1_step_ms": round(c_7b_fp16["c1_step_ms"], 3),
        "dense7b_fp16_max_streams": int(c_7b_fp16["max_realtime_streams"]),
        "moe3b_fp8_c1_step_ms": round(c_moe_fp8["c1_step_ms"], 3),
        "moe3b_fp8_max_streams": int(c_moe_fp8["max_realtime_streams"]),
        "full_duplex_50hz_max_streams": int(c_50hz_fp16["max_realtime_streams"]),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "7B FP16 @ 12.5 Hz (KV=128 KiB/tok, 8k ctx)", f"c1_step={res['dense7b_fp16_c1_step_ms']:.2f} ms -> max={res['dense7b_fp16_max_streams']} concurrent streams"))
            print(format_trace_step(2, "3B-active MoE FP8 vs 50 Hz 60k-tok stress ceiling", f"MoE FP8: step={res['moe3b_fp8_c1_step_ms']:.2f} ms, max={res['moe3b_fp8_max_streams']} streams | 50 Hz 60k-tok stress drops to {res['full_duplex_50hz_max_streams']} streams"))
        else:
            print(format_trace_step(1, "7B FP16 @ 12.5 Hz 单卡 H100 带宽上限（KV=128 KiB/tok）", f"单步耗时={res['dense7b_fp16_c1_step_ms']:.2f} ms -> 最高并发 {res['dense7b_fp16_max_streams']} 路实时流"))
            print(format_trace_step(2, "3B 活跃 MoE FP8 对比 50 Hz 60k 长上下文压力", f"MoE FP8 单步={res['moe3b_fp8_c1_step_ms']:.2f} ms（最高 {res['moe3b_fp8_max_streams']} 路）| 50 Hz 60k 极限跌至 {res['full_duplex_50hz_max_streams']} 路"))
    return res


def _run_e12_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    edge_9b = dual_stream_vram_budget(
        thinker_params_b=8.0, thinker_bytes_per_param=0.56,
        talker_params_b=0.35, talker_bytes_per_param=2.0,
        encoder_params_b=0.45, encoder_bytes_per_param=2.0,
        vocoder_params_b=0.20, vocoder_bytes_per_param=2.0,
        thinker_layers=36, thinker_kv_heads=8, thinker_head_dim=128, thinker_seq_len=8192,
        talker_layers=20, talker_kv_heads=4, talker_head_dim=64, talker_seq_len=2048,
        batch_size=1, kv_bytes_per_elem=2,
        enc_act_mib=512.0, voc_buf_mib=512.0, overhead_mib=1536.0,
    )
    ctx_10m_12p5 = audio_context_token_budget(10.0, 12.5, full_duplex=False)
    ctx_10m_12p5_fd = audio_context_token_budget(10.0, 12.5, full_duplex=True)
    ctx_10m_50 = audio_context_token_budget(10.0, 50.0, full_duplex=False)
    ch00_think_mib = kv_cache_bytes(36, 8, 128, 8192, 1, 2) / MIB
    res = {
        "edge9b_weights_gib": round(edge_9b["weights_total_gib"], 3),
        "edge9b_kv_thinker_mib": round(edge_9b["kv_thinker_mib"], 2),
        "edge9b_kv_talker_mib": round(edge_9b["kv_talker_mib"], 2),
        "edge9b_total_gib": round(edge_9b["total_gib"], 3),
        "vocoder_weight_share_pct": round(edge_9b["vocoder_weight_share_pct"], 2),
        "ch00_kv_parity_err": abs(edge_9b["kv_thinker_mib"] - ch00_think_mib),
        "tok_10min_12p5hz_simplex": int(ctx_10m_12p5["audio_tokens"]),
        "tok_10min_12p5hz_duplex": int(ctx_10m_12p5_fd["audio_tokens"]),
        "tok_10min_50hz_simplex": int(ctx_10m_50["audio_tokens"]),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "端侧 9B Thinker-Talker 二进制显存总账" if lang == "zh" else "Edge 9B Thinker-Talker binary VRAM ledger",
                (
                    f"weights={res['edge9b_weights_gib']:.3f} GiB (vocoder share={res['vocoder_weight_share_pct']:.2f}%), "
                    f"KV thinker={res['edge9b_kv_thinker_mib']:.1f} MiB + talker={res['edge9b_kv_talker_mib']:.1f} MiB -> "
                    f"total={res['edge9b_total_gib']:.3f} GiB (ch00 parity err={res['ch00_kv_parity_err']:.1e})"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "10 分钟音频上下文 token 膨胀" if lang == "zh" else "10-min audio context token inflation",
                f"12.5 Hz simplex={res['tok_10min_12p5hz_simplex']:,} | duplex={res['tok_10min_12p5hz_duplex']:,} | 50 Hz simplex={res['tok_10min_50hz_simplex']:,}",
            )
        )
    return res


def _run_e12_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    chunk_ms = [62.0, 68.0, 66.0, 146.0, 62.0, 60.0, 60.0, 60.0]
    m_nojbuf = streaming_metrics_summary(chunk_ms, 80.0, header_byte_ms=14.0, first_pcm_ms=218.0, jitter_buffer_ms=0.0)
    m_jbuf45 = streaming_metrics_summary(chunk_ms, 80.0, header_byte_ms=14.0, first_pcm_ms=218.0, jitter_buffer_ms=45.0)
    spec_exact = speculative_codec_speedup(alpha_accept=0.35, draft_len=4, draft_cost_ratio=0.12)
    spec_asg = speculative_codec_speedup(alpha_accept=0.78, draft_len=4, draft_cost_ratio=0.12)
    res = {
        "ttfb_ms": m_nojbuf["ttfb_ms"],
        "ttfa_ms": m_nojbuf["ttfa_ms"],
        "header_trap_gap_ms": m_nojbuf["header_illusion_gap_ms"],
        "mean_rtf": round(m_nojbuf["mean_rtf"], 4),
        "rtfx": round(m_nojbuf["rtfx"], 3),
        "jitter_mad_ms": round(m_nojbuf["jitter_mad_ms"], 3),
        "late_chunks_no_jbuf": m_nojbuf["late_chunk_count"],
        "interruptions_no_jbuf": m_nojbuf["interruption_count"],
        "pause_ms_no_jbuf": m_nojbuf["pause_ms"],
        "interruptions_jbuf45": m_jbuf45["interruption_count"],
        "pause_ms_jbuf45": m_jbuf45["pause_ms"],
        "stalls_no_jbuf": int(m_nojbuf["stall_count"]),
        "max_lateness_ms": round(m_nojbuf["max_lateness_ms"], 1),
        "stalls_jbuf45": int(m_jbuf45["stall_count"]),
        "exact_spec_speedup_x": round(spec_exact["effective_speedup_x"], 3),
        "asg_spec_speedup_x": round(spec_asg["effective_speedup_x"], 3),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "WAV 文件头陷阱与均值 RTF<1 仍卡顿反例" if lang == "zh" else "WAV header illusion & RTF<1 stall paradox",
                (
                    f"TTFB={res['ttfb_ms']:.1f} ms vs TTFA={res['ttfa_ms']:.1f} ms (gap={res['header_trap_gap_ms']:.1f} ms) | "
                    f"mean_RTF={res['mean_rtf']:.4f} (RTFx={res['rtfx']:.3f}), interruptions={res['interruptions_no_jbuf']}, late(0ms jbuf)={res['stalls_no_jbuf']} (late {res['max_lateness_ms']:.1f} ms) -> jbuf45={res['stalls_jbuf45']}"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "编解码器投机解码加速比 (精确匹配 vs ASG 感知容忍)" if lang == "zh" else "Codec speculative speedup (exact vs. ASG perceptual accept)",
                f"exact (alpha=0.35): {res['exact_spec_speedup_x']:.3f}x -> ASG (alpha=0.78): {res['asg_spec_speedup_x']:.3f}x",
            )
        )
    return res


def _run_e12_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    ipc_b32 = inter_stage_hidden_state_bw_gb_s(batch_size=32, token_rate_hz=12.5, hidden_dim=4096, bytes_per_elem=2)
    res = {
        "vllm_omni_qwen3_ttfa_reduction_pct": round(100.0 * (1.0 - 1164.0 / 426078.0), 2),
        "vllm_omni_qwen3_tts_speedup_x": round(15513.0 / 64.0, 2),
        "sglang_cfm_rtfx": round(1.0 / 0.0513, 2),
        "ipc_b32_hidden_mb_s": round(ipc_b32["hidden_bw_mb_s"], 3),
        "ipc_b32_token_kb_s": round(ipc_b32["token_id_bw_kb_s"], 3),
        "hidden_vs_token_bw_x": round(ipc_b32["bandwidth_inflation_x"], 1),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Disaggregated engine speedups (vLLM-Omni & SGLang)", f"Qwen3 TTFA -{res['vllm_omni_qwen3_ttfa_reduction_pct']:.2f}%, TTS {res['vllm_omni_qwen3_tts_speedup_x']:.1f}x, SGLang CFM RTFx={res['sglang_cfm_rtfx']:.2f}x"))
            print(format_trace_step(2, "Cross-stage IPC bandwidth inflation (B=32, 12.5 Hz)", f"hidden_states={res['ipc_b32_hidden_mb_s']:.3f} MB/s vs discrete token_ids={res['ipc_b32_token_kb_s']:.1f} KB/s ({res['hidden_vs_token_bw_x']:.0f}x inflation)"))
        else:
            print(format_trace_step(1, "解耦推理引擎实测提速（vLLM-Omni 与 SGLang）", f"Qwen3 首包 TTFA 降 {res['vllm_omni_qwen3_ttfa_reduction_pct']:.2f}%，TTS 提速 {res['vllm_omni_qwen3_tts_speedup_x']:.1f}x，SGLang CFM RTFx={res['sglang_cfm_rtfx']:.2f}x"))
            print(format_trace_step(2, "跨阶段隐状态 IPC 带宽膨胀（B=32, 12.5 Hz）", f"传隐状态={res['ipc_b32_hidden_mb_s']:.3f} MB/s vs 传离散 token ID={res['ipc_b32_token_kb_s']:.1f} KB/s（膨胀 {res['hidden_vs_token_bw_x']:.0f} 倍）"))
    return res


def _run_e12_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    vs_nosplit = voxserve_sm_partition_eval(132, 0, urgent_preemption=True, async_host_loop=True)
    vs_116_16 = voxserve_sm_partition_eval(116, 16, urgent_preemption=True, async_host_loop=True)
    vs_100_32 = voxserve_sm_partition_eval(100, 32, urgent_preemption=True, async_host_loop=True)
    vs_sync = voxserve_sm_partition_eval(100, 32, urgent_preemption=True, async_host_loop=False)
    res = {
        "nosplit_90_rps": round(vs_nosplit["slo_90_rps"], 2),
        "nosplit_99_rps": round(vs_nosplit["slo_99_rps"], 2),
        "split_116_16_90_rps": round(vs_116_16["slo_90_rps"], 2),
        "split_116_16_bottleneck": vs_116_16["bottleneck"],
        "split_100_32_90_rps": round(vs_100_32["slo_90_rps"], 2),
        "split_100_32_99_rps": round(vs_100_32["slo_99_rps"], 2),
        "sync_loop_90_rps": round(vs_sync["slo_90_rps"], 2),
        "sync_loop_99_rps": round(vs_sync["slo_99_rps"], 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "No-split contention vs starved 116/16 SM split [Stylized]", f"no-split P90/P99={res['nosplit_90_rps']:.2f}/{res['nosplit_99_rps']:.2f} rps | 116/16={res['split_116_16_90_rps']:.2f} rps ({res['split_116_16_bottleneck']})"))
            print(format_trace_step(2, "Balanced 100/32 SM split: async vs sync host loop", f"async P90/P99={res['split_100_32_90_rps']:.2f}/{res['split_100_32_99_rps']:.2f} rps vs sync host loop={res['sync_loop_90_rps']:.2f}/{res['sync_loop_99_rps']:.2f} rps"))
        else:
            print(format_trace_step(1, "未切分争用 vs 116/16 声码器饥饿切分 [风格化模型]", f"未切分 P90/P99={res['nosplit_90_rps']:.2f}/{res['nosplit_99_rps']:.2f} rps | 116/16={res['split_116_16_90_rps']:.2f} rps（瓶颈={res['split_116_16_bottleneck']}）"))
            print(format_trace_step(2, "100/32 均衡空间切分：异步调度 vs 同步主循环", f"异步 P90/P99={res['split_100_32_90_rps']:.2f}/{res['split_100_32_99_rps']:.2f} rps vs 同步主循环={res['sync_loop_90_rps']:.2f}/{res['sync_loop_99_rps']:.2f} rps"))
    return res


def _run_e12_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    t_sin = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    sine_wave = np.sin(7.0 * t_sin)
    q8_sin = uniform_quantize_symmetric(sine_wave, bits=8)
    q4_sin = uniform_quantize_symmetric(sine_wave, bits=4)
    rng_q = np.random.default_rng(1207)
    act_relu = np.maximum(0.0, rng_q.standard_normal(2048) + 0.5)
    sym_relu = uniform_quantize_symmetric(act_relu, bits=4)
    asym_relu = uniform_quantize_asymmetric(act_relu, bits=4)
    w_out = rng_q.standard_normal((32, 64)) * 0.25
    w_out[0, :] *= 12.0
    pt_pc = per_tensor_vs_per_channel_sqnr(w_out, bits=4)
    res = {
        "sin_int8_sqnr_db": round(float(q8_sin["sqnr_db"]), 2),
        "sin_int8_pcm_theory_db": round(pcm_sqnr_db(8), 2),
        "sin_int4_sqnr_db": round(float(q4_sin["sqnr_db"]), 2),
        "relu_int4_sym_sqnr_db": round(float(sym_relu["sqnr_db"]), 2),
        "relu_int4_asym_sqnr_db": round(float(asym_relu["sqnr_db"]), 2),
        "outlier_per_tensor_sqnr_db": round(pt_pc["per_tensor_sqnr_db"], 2),
        "outlier_per_channel_sqnr_db": round(pt_pc["per_channel_sqnr_db"], 2),
        "per_channel_gain_db": round(pt_pc["sqnr_gain_db"], 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "正弦波 6.02B+1.76 检验与 ReLU 非对称挽回" if lang == "zh" else "Sinusoid 6.02B+1.76 check & asymmetric ReLU rescue",
                (
                    f"sin INT8={res['sin_int8_sqnr_db']:.2f} dB (theory {res['sin_int8_pcm_theory_db']:.2f}), INT4={res['sin_int4_sqnr_db']:.2f} dB | "
                    f"ReLU INT4 sym={res['relu_int4_sym_sqnr_db']:.2f} -> asym={res['relu_int4_asym_sqnr_db']:.2f} dB"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "12x 离群通道每张量 vs 每通道 INT4 SQNR" if lang == "zh" else "12x outlier channel per-tensor vs. per-channel INT4 SQNR",
                f"per-tensor={res['outlier_per_tensor_sqnr_db']:.2f} dB -> per-channel={res['outlier_per_channel_sqnr_db']:.2f} dB (+{res['per_channel_gain_db']:.2f} dB)",
            )
        )
    return res


def _run_e12_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    llm_rows = simulate_llm_lexical_blindspot(bits_list=(16, 7, 6, 4), n_samples=500, seed=1208)
    by_b = {int(r["bits"]): r for r in llm_rows}
    res = {
        "fp16_lex_pct": round(by_b[16]["lexical_acc_pct"], 2),
        "fp16_emo_pct": round(by_b[16]["emotion_acc_pct"], 2),
        "b6_lex_drop_pp": round(by_b[6]["lexical_drop_pp"], 2),
        "b6_emo_drop_pp": round(by_b[6]["emotion_drop_pp"], 2),
        "b4_lex_drop_pp": round(by_b[4]["lexical_drop_pp"], 2),
        "b4_emo_drop_pp": round(by_b[4]["emotion_drop_pp"], 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "FP16 baseline lexical vs paralinguistic emotion accuracy", f"lexical={res['fp16_lex_pct']:.1f}%, emotion={res['fp16_emo_pct']:.1f}%"))
            print(format_trace_step(2, "6-bit & 4-bit quantization lexical-blindspot divergence", f"6-bit drop: lex={res['b6_lex_drop_pp']:+.2f} pp vs emo={res['b6_emo_drop_pp']:+.2f} pp | 4-bit drop: lex={res['b4_lex_drop_pp']:+.2f} pp vs emo={res['b4_emo_drop_pp']:+.2f} pp"))
        else:
            print(format_trace_step(1, "FP16 基线词义与副语言情感准确率", f"词义={res['fp16_lex_pct']:.1f}%，副语言情感={res['fp16_emo_pct']:.1f}%"))
            print(format_trace_step(2, "6-bit 与 4-bit 量化词义盲点分化", f"6-bit 跌幅：词义 {res['b6_lex_drop_pp']:+.2f} pp vs 情感 {res['b6_emo_drop_pp']:+.2f} pp | 4-bit 跌幅：词义 {res['b4_lex_drop_pp']:+.2f} pp vs 情感 {res['b4_emo_drop_pp']:+.2f} pp"))
    return res


def _run_e12_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    clip = _cached_fricative_speech()
    enc_res = simulate_encoder_w4a8_vs_w4a4(clip, sample_rate=16000, snr_db=8.0, seed=1209)
    res = {
        "w4a8_act_sqnr_db": round(float(enc_res["w4a8_act_sqnr_db"]), 2),
        "w4a4_act_sqnr_db": round(float(enc_res["w4a4_act_sqnr_db"]), 2),
        "w4a8_si_sdr_db": round(float(enc_res["w4a8_si_sdr_db"]), 2),
        "w4a4_si_sdr_db": round(float(enc_res["w4a4_si_sdr_db"]), 2),
        "w4a8_fricative_err_db": round(float(enc_res["w4a8_fricative_err_db"]), 2),
        "w4a4_fricative_err_db": round(float(enc_res["w4a4_fricative_err_db"]), 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Audio encoder W4A8 under 8 dB noisy fricatives", f"act_SQNR={res['w4a8_act_sqnr_db']:.2f} dB, SI-SDR={res['w4a8_si_sdr_db']:.2f} dB, fricative_err={res['w4a8_fricative_err_db']:.2f} dB"))
            print(format_trace_step(2, "Audio encoder W4A4 activation collapse", f"act_SQNR={res['w4a4_act_sqnr_db']:.2f} dB, SI-SDR={res['w4a4_si_sdr_db']:.2f} dB, fricative_err={res['w4a4_fricative_err_db']:.2f} dB"))
        else:
            print(format_trace_step(1, "8 dB 噪声擦音下音频编码器 W4A8 稳健表现", f"激活 SQNR={res['w4a8_act_sqnr_db']:.2f} dB，SI-SDR={res['w4a8_si_sdr_db']:.2f} dB，高频擦音误差={res['w4a8_fricative_err_db']:.2f} dB"))
            print(format_trace_step(2, "降为 W4A4 后 4-bit 激活高频擦音塌陷", f"激活 SQNR={res['w4a4_act_sqnr_db']:.2f} dB，SI-SDR={res['w4a4_si_sdr_db']:.2f} dB，高频擦音误差恶化至 {res['w4a4_fricative_err_db']:.2f} dB"))
    return res


def _run_e12_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    clip = _cached_fricative_speech()
    voc_mixed = simulate_vocoder_quant_cliff(clip, sample_rate=16000, bits_inner=8, bits_tail=32, snake_alpha=5.0)
    voc_int8_all = simulate_vocoder_quant_cliff(clip, sample_rate=16000, bits_inner=8, bits_tail=8, snake_alpha=5.0)
    voc_int4_all = simulate_vocoder_quant_cliff(clip, sample_rate=16000, bits_inner=4, bits_tail=4, snake_alpha=5.0)
    res = {
        "mixed_int8_fp32tail_sisdr_db": round(float(voc_mixed["si_sdr_db"]), 2),
        "mixed_int8_fp32tail_hfbuzz_db": round(float(voc_mixed["hf_buzz_db"]), 2),
        "all_int8_sisdr_db": round(float(voc_int8_all["si_sdr_db"]), 2),
        "all_int4_sisdr_db": round(float(voc_int4_all["si_sdr_db"]), 2),
        "all_int4_hfbuzz_db": round(float(voc_int4_all["hf_buzz_db"]), 2),
        "tmimi_s22_rtf": round(4.4 / 80.0, 4),
        "tmimi_vs_cnnmimi_speedup_x": round(42.1 / 4.4, 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "T-Mimi mixed precision (INT8 + FP32 tail) vs All-INT8", f"mixed SI-SDR={res['mixed_int8_fp32tail_sisdr_db']:.2f} dB (HF_buzz={res['mixed_int8_fp32tail_hfbuzz_db']:.2f} dB) | All-INT8={res['all_int8_sisdr_db']:.2f} dB"))
            print(format_trace_step(2, "All-INT4 Snake metallic buzz cliff & T-Mimi mobile speed", f"All-INT4 SI-SDR={res['all_int4_sisdr_db']:.2f} dB, HF_buzz={res['all_int4_hfbuzz_db']:+.2f} dB | T-Mimi RTF={res['tmimi_s22_rtf']:.4f} ({res['tmimi_vs_cnnmimi_speedup_x']:.2f}x speedup)"))
        else:
            print(format_trace_step(1, "T-Mimi 混合精度（INT8 + FP32 尾层）对比全 INT8", f"混合精度 SI-SDR={res['mixed_int8_fp32tail_sisdr_db']:.2f} dB（高频蜂鸣={res['mixed_int8_fp32tail_hfbuzz_db']:.2f} dB）| 全 INT8={res['all_int8_sisdr_db']:.2f} dB"))
            print(format_trace_step(2, "全 INT4 Snake 金属蜂鸣悬崖与 T-Mimi 端侧加速", f"全 INT4 SI-SDR 跌至 {res['all_int4_sisdr_db']:.2f} dB，高频蜂鸣={res['all_int4_hfbuzz_db']:+.2f} dB | T-Mimi RTF={res['tmimi_s22_rtf']:.4f}（加速 {res['tmimi_vs_cnnmimi_speedup_x']:.2f}x）"))
    return res


def _run_e12_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng_h = np.random.default_rng(1211)
    ws = [rng_h.standard_normal(128) * 0.4 for _ in range(4)]
    hs = [
        np.full(128, 1.0),
        np.full(128, 2.0),
        np.full(128, 80.0),
        np.full(128, 2000.0),
    ]
    h_alloc = hessian_mixed_precision_allocator(ws, hs, avg_bit_budget=8.0, candidate_bits=(4, 8, 16))
    res = {
        "assigned_bits": h_alloc["assigned_bits"],
        "effective_avg_bits": round(float(h_alloc["effective_avg_bits"]), 2),
        "mixed_delta_loss": round(float(h_alloc["mixed_total_delta_loss"]), 6),
        "uniform8_delta_loss": round(float(h_alloc["uniform_total_delta_loss"]), 6),
        "hessian_loss_reduction_x": round(float(h_alloc["loss_reduction_x"]), 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Second-order Hessian DP bit assignment (budget=8.0b)", f"layer bits={res['assigned_bits']} (avg={res['effective_avg_bits']:.2f}b; protects high-curvature tail at 16-bit)"))
            print(format_trace_step(2, "Quantization loss reduction vs uniform 8-bit", f"mixed dL={res['mixed_delta_loss']:.6f} vs uniform8 dL={res['uniform8_delta_loss']:.6f} ({res['hessian_loss_reduction_x']:.2f}x lower loss)"))
        else:
            print(format_trace_step(1, "二阶 Hessian 动态规划分层位宽分配（均值 8.0 bit）", f"最优位宽={res['assigned_bits']}（均位宽 {res['effective_avg_bits']:.2f} bit，将 16-bit 留给高曲率尾层）"))
            print(format_trace_step(2, "混合精度对比均匀 8-bit 二阶损失降幅", f"混合精度 dL={res['mixed_delta_loss']:.6f} vs 均匀 8-bit dL={res['uniform8_delta_loss']:.6f}（损失降低 {res['hessian_loss_reduction_x']:.2f} 倍）"))
    return res


def _run_e12_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    z0 = np.array([-1.2, 0.9], dtype=np.float64)
    z_tgt = np.array([1.0, 0.2], dtype=np.float64)
    z1_exact = curved_flow_exact_map(z0, 0.0, 1.0, z_tgt, omega=2.4, decay=1.6)
    v_fn = lambda z, tau: curved_flow_velocity(z, tau, z_tgt, omega=2.4, decay=1.6)
    eul_2 = integrate_ode_euler(z0, v_fn, n_steps=2)[-1]
    eul_16 = integrate_ode_euler(z0, v_fn, n_steps=16)[-1]
    mid_2 = integrate_ode_midpoint(z0, v_fn, n_steps=2)[-1]
    mid_16 = integrate_ode_midpoint(z0, v_fn, n_steps=16)[-1]
    res = {
        "euler_2step_err": round(float(np.linalg.norm(eul_2 - z1_exact)), 5),
        "euler_16step_err": round(float(np.linalg.norm(eul_16 - z1_exact)), 5),
        "midpoint_2step_err": round(float(np.linalg.norm(mid_2 - z1_exact)), 5),
        "midpoint_16step_err": round(float(np.linalg.norm(mid_16 - z1_exact)), 6),
        "exact_endpoint": [round(float(z1_exact[0]), 4), round(float(z1_exact[1]), 4)],
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Curved spiral ODE exact endpoint & 1st-order Euler error", f"exact={res['exact_endpoint']} | Euler 2-step err={res['euler_2step_err']:.5f} (overshoot!) -> 16-step err={res['euler_16step_err']:.5f}"))
            print(format_trace_step(2, "2nd-order Midpoint (RK2) error convergence", f"Midpoint 2-step err={res['midpoint_2step_err']:.5f} -> 16-step err={res['midpoint_16step_err']:.6f}"))
        else:
            print(format_trace_step(1, "弯曲螺旋流精确终点与一阶 Euler 截断误差", f"精确终点={res['exact_endpoint']} | Euler 2 步误差={res['euler_2step_err']:.5f}（严重过冲）-> 16 步={res['euler_16step_err']:.5f}"))
            print(format_trace_step(2, "二阶中点法 (RK2) 误差收敛对比", f"中点法 2 步误差={res['midpoint_2step_err']:.5f} -> 16 步误差骤降至 {res['midpoint_16step_err']:.6f}"))
    return res


def _run_e12_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    z0 = np.array([-1.2, 0.9], dtype=np.float64)
    z_tgt = np.array([1.0, 0.2], dtype=np.float64)
    z1_exact = curved_flow_exact_map(z0, 0.0, 1.0, z_tgt, omega=2.4, decay=1.6)
    z_src_mf = curved_flow_exact_map(z0, 0.0, 0.25, z_tgt, omega=2.4, decay=1.6)
    mf_chk = verify_meanflow_identity(z_src_mf, 0.25, 0.75, z_tgt, omega=2.4, decay=1.6)
    sc_chk = verify_shortcut_binary_consistency(z0, 0.0, 0.5, z_tgt, omega=2.4, decay=1.6)
    z1_lsd = z0 + 1.0 * exact_meanflow_avg_velocity(z0, 0.0, 1.0, z_tgt, omega=2.4, decay=1.6)
    z_half = z0 + 0.5 * exact_meanflow_avg_velocity(z0, 0.0, 0.5, z_tgt, omega=2.4, decay=1.6)
    z1_mf2 = z_half + 0.5 * exact_meanflow_avg_velocity(z_half, 0.5, 1.0, z_tgt, omega=2.4, decay=1.6)
    rtfx_rows = few_step_distill_rtfx_table(step_ms=3.2, hop_ms=80.0)
    res = {
        "meanflow_pde_residual": mf_chk["identity_residual"],
        "shortcut_binary_err": sc_chk["consistency_err"],
        "lsd_1step_err": float(np.linalg.norm(z1_lsd - z1_exact)),
        "meanflow_2step_err": float(np.linalg.norm(z1_mf2 - z1_exact)),
        "rtf_16step_cfg": round(float(rtfx_rows[0]["rtf"]), 3),
        "rtf_2step_distill": round(float(rtfx_rows[3]["rtf"]), 3),
        "rtf_1step_lsd": round(float(rtfx_rows[4]["rtf"]), 3),
        "speedup_1step_vs_16cfg_x": round(float(rtfx_rows[4]["speedup_vs_16cfg_x"]), 1),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "MeanFlow 偏微分恒等式 & Shortcut 二分自洽检验" if lang == "zh" else "MeanFlow PDE identity & Shortcut binary self-consistency",
                (
                    f"PDE residual={res['meanflow_pde_residual']:.2e} | Shortcut err={res['shortcut_binary_err']:.2e} | "
                    f"1-step LSD err={res['lsd_1step_err']:.2e}, 2-step MF err={res['meanflow_2step_err']:.2e}"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "帧移归一化 RTF 与 1 步蒸馏提速" if lang == "zh" else "Hop-normalized RTF & 1-step distillation speedup",
                f"16-step+CFG RTF={res['rtf_16step_cfg']:.3f} -> 2-step={res['rtf_2step_distill']:.3f} -> 1-step LSD={res['rtf_1step_lsd']:.3f} ({res['speedup_1step_vs_16cfg_x']:.0f}x NFE)",
            )
        )
    return res


def _run_e12_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng_t = np.random.default_rng(1214)
    n_tr, n_te, d_enc = 300, 200, 12
    w_true = np.zeros(d_enc, dtype=np.float64)
    w_true[:4] = [1.8, -1.1, 0.9, 0.6]
    h_tr = rng_t.standard_normal((n_tr, d_enc))
    a_tr = np.maximum(0.05, 0.8 + h_tr @ w_true + rng_t.standard_normal(n_tr) * 0.15)
    h_te = rng_t.standard_normal((n_te, d_enc))
    a_te = np.maximum(0.05, 0.8 + h_te @ w_true + rng_t.standard_normal(n_te) * 0.15)
    tr_res = triage_closed_form_pruner(h_tr, a_tr, h_te, a_te, keep_ratio=0.355, base_window_min=22.0)
    control = triage_closed_form_pruner(h_tr, a_tr, h_te, a_te[::-1], keep_ratio=0.355, base_window_min=22.0)
    res = {
        "reversed_labels_r2": round(float(control["r2_test"]), 4),
        "reversed_mass_pct": round(float(control["attn_mass_retained_pct"]), 2),
        "triage_r2": round(float(tr_res["r2_test"]), 4),
        "attn_mass_retained_pct": round(float(tr_res["attn_mass_retained_pct"]), 2),
        "oracle_mass_pct": round(float(tr_res["oracle_mass_pct"]), 2),
        "expanded_window_min": round(float(tr_res["expanded_window_min"]), 2),
        "prefill_attn_flop_reduction_pct": round(float(tr_res["prefill_attn_flop_reduction_pct"]), 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Triage ridge predictor R^2 vs reversed-label control", f"test R^2={res['triage_r2']:.4f} vs reversed-label control R^2={res['reversed_labels_r2']:.4f}"))
            print(format_trace_step(2, "Pre-prefill pruning attention mass & context expansion", f"attn_mass={res['attn_mass_retained_pct']:.2f}% (oracle {res['oracle_mass_pct']:.2f}%) | window expands to {res['expanded_window_min']:.2f} min, prefill FLOP -{res['prefill_attn_flop_reduction_pct']:.2f}%"))
        else:
            print(format_trace_step(1, "Triage 闭式岭回归重要性预测 R^2 与反转对照", f"测试集 R^2={res['triage_r2']:.4f} vs 标签反转阴性对照 R^2={res['reversed_labels_r2']:.4f}"))
            print(format_trace_step(2, "Prefill 前剪枝注意力质量留存与窗口扩容", f"保留注意力质量={res['attn_mass_retained_pct']:.2f}%（神谕上限 {res['oracle_mass_pct']:.2f}%）| 有效窗口扩至 {res['expanded_window_min']:.2f} 分钟，Prefill 算力 -{res['prefill_attn_flop_reduction_pct']:.2f}%"))
    return res


def _run_e12_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    rng_at = np.random.default_rng(1215)
    t_len, d_a = 120, 8
    h_seq = np.zeros((t_len, d_a), dtype=np.float64)
    cons_mask = np.zeros(t_len, dtype=bool)
    cons_positions = [7, 16, 29, 43, 52, 67, 79, 88, 103, 113]
    cur_state = rng_at.standard_normal(d_a) * 0.5
    for t_idx in range(t_len):
        if t_idx in cons_positions:
            cons_mask[t_idx] = True
            h_seq[t_idx] = cur_state + rng_at.standard_normal(d_a) * 3.5
            cur_state = rng_at.standard_normal(d_a) * 0.5
        else:
            h_seq[t_idx] = cur_state + rng_at.standard_normal(d_a) * 0.08
    at_res = audiotetris_transition_pruner(h_seq, cons_mask, keep_ratio=0.25)
    res = {
        "elimination_pct": round(at_res["elimination_pct"], 1),
        "tetris_consonant_recall_pct": round(at_res["tetris_consonant_recall_pct"], 1),
        "uniform_consonant_recall_pct": round(at_res["uniform_consonant_recall_pct"], 1),
        "tetris_transition_energy_pct": round(at_res["tetris_transition_energy_pct"], 2),
        "uniform_transition_energy_pct": round(at_res["uniform_transition_energy_pct"], 2),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "75% frame pruning consonant burst recall", f"drop={res['elimination_pct']:.1f}% | AudioTETRIS={res['tetris_consonant_recall_pct']:.1f}% vs uniform striding={res['uniform_consonant_recall_pct']:.1f}%"))
            print(format_trace_step(2, "Acoustic transition energy retained", f"AudioTETRIS={res['tetris_transition_energy_pct']:.2f}% vs uniform={res['uniform_transition_energy_pct']:.2f}%"))
        else:
            print(format_trace_step(1, "75% 帧剪枝下短暂辅音爆发召回率对比", f"剪除 {res['elimination_pct']:.1f}% 帧 | AudioTETRIS={res['tetris_consonant_recall_pct']:.1f}% vs 均匀抽帧={res['uniform_consonant_recall_pct']:.1f}%"))
            print(format_trace_step(2, "声学状态跳变能量留存对比", f"AudioTETRIS 留存 {res['tetris_transition_energy_pct']:.2f}% vs 均匀抽帧 {res['uniform_transition_energy_pct']:.2f}%"))
    return res


def _run_e12_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    sp_res = spark_periodic_early_exit_sim(n_frames=120, n_layers=32, exit_layer=16, refresh_period=4)
    akv_res = audiokv_layered_compression_budget(
        n_layers=32, n_kv_heads=8, head_dim=128, seq_len=16384,
        shallow_layers=12, shallow_keep_ratio=0.25, deep_keep_ratio=0.60, bytes_per_elem=2,
    )
    res = {
        "naive_peak_drift": round(sp_res["naive_peak_drift"], 4),
        "spark_peak_drift": round(sp_res["spark_peak_drift"], 4),
        "drift_reduction_x": round(sp_res["drift_reduction_x"], 2),
        "spark_compute_saving_pct": round(sp_res["spark_compute_saving_pct"], 2),
        "audiokv_full_mib": round(akv_res["full_kv_mib"], 1),
        "audiokv_compressed_mib": round(akv_res["audiokv_mib"], 1),
        "audiokv_saving_pct": round(akv_res["kv_memory_saving_pct"], 2),
    }
    if trace:
        print(
            format_trace_step(
                1,
                "SPAR-K 周期刷新抑制自回归早退漂移" if lang == "zh" else "SPAR-K periodic full-depth refresh bounding early-exit drift",
                f"peak drift: naive={res['naive_peak_drift']:.4f} -> SPAR-K={res['spark_peak_drift']:.4f} ({res['drift_reduction_x']:.2f}x lower, compute -{res['spark_compute_saving_pct']:.2f}%)",
            )
        )
        print(
            format_trace_step(
                2,
                "两组分层缓存预算示例" if lang == "zh" else "Illustrative two-group KV budget",
                f"full={res['audiokv_full_mib']:.1f} MiB -> grouped={res['audiokv_compressed_mib']:.1f} MiB (-{res['audiokv_saving_pct']:.2f}%)",
            )
        )
    return res


def _run_e12_17(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    kv_state = SlidingKVState(system_preserve=256, high_water=4000, low_water=3500, n_past=256)
    for _ in range(45):
        sliding_window_kv_append(kv_state, unit_tokens=100)
    rng_rp = np.random.default_rng(1217)
    q_v = rng_rp.standard_normal(64)
    k_v = rng_rp.standard_normal(64)
    rope_chk = verify_rope_suffix_shift(q_v, k_v, pos_q=3850, pos_k=3610, n_discard=600)
    res = {
        "final_n_past": kv_state.n_past,
        "total_evictions": kv_state.total_evictions,
        "total_discarded_tokens": kv_state.total_discarded_tokens,
        "position_offset": kv_state.position_offset,
        "rope_shift_invariance_err": rope_chk["shift_invariance_err"],
        "rope_unshifted_hole_err": round(rope_chk["unshifted_hole_err"], 4),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "llama.cpp-omni 4000/3500 hysteresis eviction ledger", f"final n_past={res['final_n_past']}, evictions={res['total_evictions']}, discarded={res['total_discarded_tokens']} tokens"))
            print(format_trace_step(2, "RoPE suffix shift invariance vs unshifted position hole", f"shifted_err={res['rope_shift_invariance_err']:.2e} (exact) vs unshifted_hole_err={res['rope_unshifted_hole_err']:.4f}"))
        else:
            print(format_trace_step(1, "llama.cpp-omni 4000/3500 滞回驱逐账本", f"终态 n_past={res['final_n_past']}，触发驱逐 {res['total_evictions']} 次，累计丢弃 {res['total_discarded_tokens']} tokens"))
            print(format_trace_step(2, "RoPE 后缀平移不变性对比未平移位置空洞", f"平移重旋转误差={res['rope_shift_invariance_err']:.2e}（精确不变）vs 未平移空洞误差={res['rope_unshifted_hole_err']:.4f}"))
    return res


def _run_e12_18(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    t2w_lookahead_ms = 3 * (1000.0 / 25.0)
    gemma3n_e4b_active_gib = (4.0e9 * 0.5 + 390e6 + 512 * MIB) / 1024.0 ** 3
    serial_turn_ms = 240.0 + 140.0 + 110.0
    pipeline_stage_ms = max(240.0, 140.0, 110.0)
    res = {
        "t2w_window_tokens": 28,
        "t2w_stride_tokens": 25,
        "t2w_lookahead_ms": t2w_lookahead_ms,
        "gemma3n_e4b_active_gib": round(gemma3n_e4b_active_gib, 3),
        "serial_turn_ms": serial_turn_ms,
        "pipelined_bottleneck_ms": pipeline_stage_ms,
        "pipeline_throughput_gain_x": round(serial_turn_ms / pipeline_stage_ms, 3),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Edge T2W 25+3 lookahead & Gemma-3n E4B active RAM", f"T2W lookahead={res['t2w_lookahead_ms']:.1f} ms | Gemma-3n E4B active={res['gemma3n_e4b_active_gib']:.3f} GiB (<3 GiB cap)"))
            print(format_trace_step(2, "3-thread async pipeline vs serial turn latency", f"serial={res['serial_turn_ms']:.0f} ms -> pipelined bottleneck={res['pipelined_bottleneck_ms']:.0f} ms ({res['pipeline_throughput_gain_x']:.3f}x throughput gain)"))
        else:
            print(format_trace_step(1, "端侧 T2W 25+3 前瞻与 Gemma-3n E4B 活跃内存", f"T2W 前瞻={res['t2w_lookahead_ms']:.1f} ms | Gemma-3n E4B 活跃内存={res['gemma3n_e4b_active_gib']:.3f} GiB（稳守 <3 GiB 红线）"))
            print(format_trace_step(2, "三线程异步流水线对比串行执行吞吐", f"串行总耗={res['serial_turn_ms']:.0f} ms -> 异步瓶颈={res['pipelined_bottleneck_ms']:.0f} ms（吞吐提升 {res['pipeline_throughput_gain_x']:.3f}x）"))
    return res


_EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E14-01",
        aliases=("E13-01",),
        tier=1,
        title_zh="第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署",
        title_en="Chapter 14: Streaming Serving, Distillation, Quantization & Edge",
        equations=("Eq. 14-1", "Eq. 14-2"),
        epistemic="exact",
        fn=_run_e12_01,
        section="§14.1.2",
        kernel="roofline_ridge_point, linear_prefill_decode_roofline",
        try_it_zh="对比 B=1 解码在 RTX 4090（算力利用率 0.61%）与 Apple M4 Max（1.68%）上的带宽瓶颈差异。",
        try_it_en="Contrast B=1 decode compute utilization on RTX 4090 (0.61%) vs. Apple M4 Max (1.68%).",
    ),
    ExerciseSpec(
        id="E14-02",
        aliases=("E13-02",),
        tier=2,
        title_zh="HBM3 带宽墙下的单卡实时并发路数天花板",
        title_en="HBM3 Bandwidth Concurrency Ceiling on a Single H100",
        equations=("Eq. 14-3",),
        epistemic="exact",
        fn=_run_e12_02,
        section="§14.1.2",
        kernel="hbm_concurrency_ceiling",
        try_it_zh="将上下文从 8192 翻倍至 16384 或改用 M4_MAX (0.546 TB/s)，观察实时并发上限如何迅速坍缩。",
        try_it_en="Double context_tokens to 16384 or switch to M4_MAX (0.546 TB/s) and observe the concurrency ceiling drop.",
    ),
    ExerciseSpec(
        id="E14-03",
        aliases=("E13-03",),
        tier=2,
        title_zh="双流 Thinker–Talker 二进制显存总账与音频上下文 token 税",
        title_en="Dual-Stream Thinker-Talker Binary Memory Ledger and Context Tax",
        equations=("Eq. 14-4",),
        epistemic="exact",
        fn=_run_e12_03,
        section="§14.1.3",
        kernel="dual_stream_vram_budget, audio_context_token_budget",
        try_it_zh="把 Thinker 量化改为 FP16 (2.0 B/param)，核算端侧 9B 全双工模型是否立即突破 16 GiB 内存上限。",
        try_it_en="Change Thinker precision to FP16 (2.0 B/param) and check if the 9B edge model breaches 16 GiB RAM.",
    ),
    ExerciseSpec(
        id="E14-04",
        aliases=("E13-04",),
        tier=1,
        title_zh="帧移归一化 RTF、WAV 文件头陷阱与 ASG 感知投机解码",
        title_en="Hop-Normalized RTF, WAV Header Trap, and ASG Speculative Decoding",
        equations=("Eq. 14-5", "Eq. 14-6"),
        epistemic="exact",
        fn=_run_e12_04,
        section="§14.1.4",
        kernel="streaming_metrics_summary, speculative_codec_speedup",
        try_it_zh="调节帧移 hop_duration_ms、抖动缓冲 jitter_buffer_ms（如 30 ms < 40 ms 仍卡顿）与感知接受率 alpha_asg，验证卡顿清零与投机提速。",
        try_it_en="Sweep hop_duration_ms, jitter_buffer_ms (stalls vanish only at >= 40 ms), and alpha_asg to inspect real-time stalls and speculative speedup.",
    ),
    ExerciseSpec(
        id="E14-05",
        aliases=("E13-05",),
        tier=1,
        title_zh="解耦 Serving 提速复核与跨阶段隐状态 IPC 带宽膨胀",
        title_en="Disaggregated Serving Speedups and Hidden-State IPC Bandwidth",
        equations=("Eq. 14-7",),
        epistemic="exact",
        fn=_run_e12_05,
        section="§14.2.2",
        kernel="inter_stage_hidden_state_bw_gb_s",
        try_it_zh="将 batch_size 升至 256 且 audio 帧率提到 50 Hz，对比跨机以太网 vs NVLink 承载隐状态 IPC 的压力。",
        try_it_en="Scale batch_size to 256 at 50 Hz and compare hidden-state IPC demand against Ethernet vs. NVLink.",
    ),
    ExerciseSpec(
        id="E14-06",
        aliases=("E13-06",),
        tier=2,
        title_zh="VoxServe 单卡 132-SM 空间切分与三车道 SLO 有效吞吐",
        title_en="VoxServe 132-SM Spatial Partitioning and Three-Lane SLO Goodput",
        equations=("Eq. 14-8",),
        epistemic="stylized_model",
        fn=_run_e12_06,
        section="§14.2.3",
        kernel="voxserve_sm_partition_eval",
        try_it_zh="扫描 (lm_sms, codec_sms) 如 (108, 24)、(96, 36)、(88, 44)，找出令 LM 与 Codec 双车道刚好平衡的最优切分。",
        try_it_en="Sweep (lm_sms, codec_sms) splits to find the exact balance point where LM and codec capacities match.",
    ),
    ExerciseSpec(
        id="E14-07",
        aliases=("E13-07",),
        tier=3,
        title_zh="对称/非对称均匀量化与每通道离群通道挽救",
        title_en="Uniform Quantization and Per-Channel Outlier Rescue",
        equations=("Eq. 14-9", "Eq. 14-10", "Eq. 14-11"),
        epistemic="exact",
        fn=_run_e12_07,
        section="§14.3.1",
        kernel="uniform_quantize_symmetric, uniform_quantize_asymmetric, per_tensor_vs_per_channel_sqnr",
        try_it_zh="调节低位宽 bits_low（2/3/4/6/8，默认 4）与离群通道倍数 outlier_scale（如 12.0 调至 25.0），对比每张量崩塌与每通道稳健性。",
        try_it_en="Sweep bits_low (2/3/4/6/8, default 4) and outlier_scale (e.g., 12.0 -> 25.0) to contrast per-tensor collapse vs. per-channel stability.",
    ),
    ExerciseSpec(
        id="E14-08",
        aliases=("E13-08",),
        tier=3,
        title_zh="子系统一——LLM 主干“词义盲点”模拟器",
        title_en="Subsystem I — The LLM Lexical Blindspot Simulator",
        equations=(),
        epistemic="mechanistic_toy",
        fn=_run_e12_08,
        section="§14.3.2",
        kernel="simulate_llm_lexical_blindspot",
        try_it_zh="把 bits_list 扩展到 (16, 8, 7, 6, 5, 4)，观察情感准确率在 6-bit 与 5-bit 处先于词义崩塌的拐点。",
        try_it_en="Extend bits_list to (16, 8, 7, 6, 5, 4) to spot where paralinguistic emotion degrades ahead of lexical accuracy.",
    ),
    ExerciseSpec(
        id="E14-09",
        aliases=("E13-09",),
        tier=3,
        title_zh="子系统二——音频编码器 W4A8 与 W4A4 的高频擦音退化",
        title_en="Subsystem II — Audio Encoder W4A8 vs. W4A4 Fricative Degradation",
        equations=(),
        epistemic="mechanistic_toy",
        fn=_run_e12_09,
        section="§14.3.3",
        kernel="simulate_encoder_w4a8_vs_w4a4",
        try_it_zh="将 snr_db 从 8.0 dB 调至 25.0 dB（安静棚）再降至 3.0 dB（嘈杂街头），检验 W4A4 擦音误差的噪声放大效应。",
        try_it_en="Compare snr_db=25 dB (quiet) vs. 3 dB (noisy) to see noise amplify W4A4 fricative distortion.",
    ),
    ExerciseSpec(
        id="E14-10",
        aliases=("E13-10",),
        tier=3,
        title_zh="子系统三——神经声码器全 INT4 Snake 悬崖与 T-Mimi 混合精度",
        title_en="Subsystem III — Vocoder Full-INT4 Snake Cliff vs. T-Mimi",
        equations=("Eq. 14-13",),
        epistemic="mechanistic_toy",
        fn=_run_e12_10,
        section="§14.3.4",
        kernel="simulate_vocoder_quant_cliff, snake_activation",
        try_it_zh="将 snake_alpha 从 5.0 增至 12.0，验证更高频周期性如何成倍放大全 INT4 声码器的高频金属蜂鸣。",
        try_it_en="Raise snake_alpha from 5.0 to 12.0 to watch high-frequency periodicity amplify INT4 metallic buzz.",
    ),
    ExerciseSpec(
        id="E14-11",
        aliases=("E13-11",),
        tier=4,
        title_zh="★ 二阶 Hessian 灵敏度与动态规划最优混合精度分配",
        title_en="★ Second-Order Hessian Sensitivity and Optimal DP Bit Allocation",
        equations=("Eq. 14-12",),
        epistemic="exact",
        fn=_run_e12_11,
        section="§14.3.1",
        kernel="hessian_mixed_precision_allocator",
        try_it_zh="把 avg_bit_budget 压至 6.0 bit，观察 DP 依然优先把 16-bit 留给高曲率尾层而把浅层压到 4-bit。",
        try_it_en="Lower avg_bit_budget to 6.0 bits and verify DP still reserves 16-bit for the high-curvature tail layer.",
    ),
    ExerciseSpec(
        id="E14-12",
        aliases=("E13-12",),
        tier=4,
        title_zh="★ 弯曲螺旋流 ODE 的步数截断误差（Euler vs. 中点法）",
        title_en="★ Curved Spiral Flow ODE — Euler Collapse vs. Midpoint Accuracy",
        equations=("Eq. 14-14", "Eq. 14-15"),
        epistemic="exact",
        fn=_run_e12_12,
        section="§14.4.1",
        kernel="curved_flow_exact_map, integrate_ode_euler, integrate_ode_midpoint",
        try_it_zh="令 omega=0.0（拉直的 Rectified Flow 直线轨迹），验证 1-2 步 Euler 误差骤降从而理解拉直蒸馏的价值。",
        try_it_en="Set omega=0.0 (straightened Rectified Flow) to see 2-step Euler error collapse dramatically.",
    ),
    ExerciseSpec(
        id="E14-13",
        aliases=("E13-13",),
        tier=4,
        title_zh="★ MeanFlow 偏微分恒等式、Shortcut 自洽与单步 LSD 提速",
        title_en="★ MeanFlow PDE Identity, Shortcut Consistency, and 1-Step LSD RTFx",
        equations=("Eq. 14-16", "Eq. 14-17", "Eq. 14-18"),
        epistemic="exact",
        fn=_run_e12_13,
        section="§14.4.1",
        kernel="verify_meanflow_identity, verify_shortcut_binary_consistency, few_step_distill_rtfx_table",
        try_it_zh="调整 (tau_src, tau_dst) 如 (0.1, 0.9)，验证 MeanFlow PDE 残差与 1 步前向跳跃误差始终处于机器精度级。",
        try_it_en="Change (tau_src, tau_dst) to (0.1, 0.9) and verify the MeanFlow PDE residual stays near machine precision.",
    ),
    ExerciseSpec(
        id="E14-14",
        aliases=("E13-14",),
        tier=4,
        title_zh="★ Triage Prefill 前闭式线性注意力剪枝",
        title_en="★ Triage Pre-Prefill Closed-Form Linear Attention Pruning",
        equations=("Eq. 14-19",),
        epistemic="exact",
        fn=_run_e12_14,
        section="§14.4.2",
        kernel="triage_closed_form_pruner",
        try_it_zh="将 keep_ratio 调为 0.25，对比有效窗口扩展（22 -> 88 min）、Prefill FLOP 削减与注意力质量留存率。",
        try_it_en="Set keep_ratio=0.25 and compare expanded window (22->88 min), FLOP reduction, and retained attention mass.",
    ),
    ExerciseSpec(
        id="E14-15",
        aliases=("E13-15",),
        tier=4,
        title_zh="★ AudioTETRIS 声学几何跳变剪枝与均匀抽帧对比",
        title_en="★ AudioTETRIS Geometric Transition Pruning vs. Uniform Striding",
        equations=("Eq. 14-20",),
        epistemic="exact",
        fn=_run_e12_15,
        section="§14.4.2",
        kernel="audiotetris_transition_pruner",
        try_it_zh="把 keep_ratio 降至 0.15（丢弃 85% 帧），验证 AudioTETRIS 仍几乎 100% 留住全部短暂辅音跳变帧。",
        try_it_en="Drop keep_ratio to 0.15 (85% pruned) and check that AudioTETRIS still captures nearly all consonant bursts.",
    ),
    ExerciseSpec(
        id="E14-16",
        aliases=("E13-16",),
        tier=4,
        title_zh="★ SPAR-K 周期交替早退与分层缓存压缩算例",
        title_en="★ SPAR-K Periodic Early Exit and a Layered Cache Compression Example",
        equations=("Eq. 14-21",),
        epistemic="mechanistic_toy",
        fn=_run_e12_16,
        section="§14.4.2",
        kernel="spark_periodic_early_exit_sim, audiokv_layered_compression_budget",
        try_it_zh="把 SPAR-K refresh_period 从 4 改为 8 或 2，量化峰值漂移压制倍数与层计算节省之间的帕累托权衡。",
        try_it_en="Change refresh_period to 8 or 2 to inspect the Pareto trade-off between peak KV drift and layer savings.",
    ),
    ExerciseSpec(
        id="E14-17",
        aliases=("E13-17",),
        tier=3,
        title_zh="llama.cpp-omni 滑窗 KV 滞回驱逐与 RoPE 后缀平移不变性",
        title_en="llama.cpp-omni Sliding-Window KV Hysteresis and RoPE Shift Invariance",
        equations=("Eq. 14-23",),
        epistemic="exact",
        fn=_run_e12_17,
        section="§14.5.1",
        kernel="sliding_window_kv_append, verify_rope_suffix_shift",
        try_it_zh="把 low_water 改成 3900（去掉 500 token 滞回带），观察总驱逐次数激增如何拖慢端侧 KV 拷贝开销。",
        try_it_en="Raise low_water to 3900 (removing hysteresis) and watch total eviction frequency spike.",
    ),
    ExerciseSpec(
        id="E14-18",
        aliases=("E13-18",),
        tier=2,
        title_zh="端侧多模块异步流水线与 3 GiB 内存上限核算",
        title_en="Edge Multi-Module Pipelining and Sub-3 GiB Memory Budgeting",
        equations=("Eq. 14-22",),
        epistemic="exact",
        fn=_run_e12_18,
        section="§14.5.1–§14.5.3",
        kernel="chapter13_experiments",
        try_it_zh="假设端侧 LLM 优化到 150 ms，重算三线程异步流水线的瓶颈阶段与吞吐提升倍数。",
        try_it_en="Optimize edge LLM stage to 150 ms and recompute the 3-thread pipeline bottleneck and throughput gain.",
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="ch13",
        title_zh="第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署",
        title_en="Chapter 14: Streaming Serving, Distillation, Quantization & Edge",
        specs=_EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Run E13-01..E13-18 deterministically on CPU (< 0.5 s) and return verified summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in _EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
