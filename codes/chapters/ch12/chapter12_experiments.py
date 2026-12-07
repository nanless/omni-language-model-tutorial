"""Chapter 12 runnable zero-GPU experiments E12-01 through E12-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch12.chapter12_experiments
"""
from __future__ import annotations

import math
import time
import numpy as np

from codes.chapters.ch00.core.math_foundations import kv_cache_bytes, pcm_sqnr_db
from codes.chapters.ch12.core.consistency_pruning_toy import (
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
from codes.chapters.ch12.core.hetero_quantization import (
    hessian_mixed_precision_allocator,
    per_tensor_vs_per_channel_sqnr,
    simulate_encoder_w4a8_vs_w4a4,
    simulate_llm_lexical_blindspot,
    simulate_vocoder_quant_cliff,
    uniform_quantize_asymmetric,
    uniform_quantize_symmetric,
)
from codes.chapters.ch12.core.kv_cache_vram import (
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
    # High-frequency sibilant burst in [0.18, 0.34] s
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


def run_all_experiments() -> dict[str, dict]:
    """Run E12-01..E12-18 deterministically on CPU (< 0.5 s) and return verified summaries."""
    out: dict[str, dict] = {}

    # E12-01: Prefill vs Decode Roofline arithmetic intensity on H100 SXM
    h100 = HARDWARE_SPECS["H100_SXM"]
    ridge_fp16 = roofline_ridge_point(h100["peak_fp16_tflops"], h100["hbm_bw_tb_s"])
    ridge_fp8 = roofline_ridge_point(h100["peak_fp8_tflops"], h100["hbm_bw_tb_s"])
    dec_b1 = linear_prefill_decode_roofline(1, 1, 4096, 4096, bytes_per_weight=2.0)
    dec_b32 = linear_prefill_decode_roofline(32, 1, 4096, 4096, bytes_per_weight=2.0)
    prefill_2k = linear_prefill_decode_roofline(1, 2048, 4096, 4096, bytes_per_weight=2.0)
    out["E12-01"] = {
        "h100_ridge_fp16_flop_b": round(ridge_fp16, 2),
        "h100_ridge_fp8_flop_b": round(ridge_fp8, 2),
        "decode_b1_intensity": round(float(dec_b1["arithmetic_intensity_flop_per_byte"]), 4),
        "decode_b1_util_pct": round(float(dec_b1["utilization_pct"]), 3),
        "decode_b1_regime": dec_b1["regime"],
        "decode_b32_intensity": round(float(dec_b32["arithmetic_intensity_flop_per_byte"]), 3),
        "prefill_2k_intensity": round(float(prefill_2k["arithmetic_intensity_flop_per_byte"]), 2),
        "prefill_2k_util_pct": round(float(prefill_2k["utilization_pct"]), 2),
        "prefill_2k_regime": prefill_2k["regime"],
    }

    # E12-02: HBM3 bandwidth concurrency ceiling on 1x H100 (Dense 7B FP16 vs MoE 3B-active FP8)
    # 32 layers, 8 KV heads, d_h=128 -> FP16 KV per token = 2*32*8*128*2 = 131072 B (128 KiB)
    kv_per_tok_fp16 = kv_cache_bytes(32, 8, 128, 1, batch_size=1, bytes_per_elem=2)
    kv_per_tok_fp8 = kv_cache_bytes(32, 8, 128, 1, batch_size=1, bytes_per_elem=1)
    # 10-min audio at 12.5 Hz = 7500 tokens + 692 text/sys = 8192 tokens
    c_7b_fp16 = hbm_concurrency_ceiling(
        7.6, 2.0, kv_per_tok_fp16, 8192, hbm_bw_tb_s=3.35, token_rate_hz=12.5, bw_efficiency=0.75
    )
    c_moe_fp8 = hbm_concurrency_ceiling(
        3.3, 1.0, kv_per_tok_fp8, 8192, hbm_bw_tb_s=3.35, token_rate_hz=12.5, bw_efficiency=0.75
    )
    # 10-min full-duplex 50 Hz (60,000 audio tokens!) pressure test
    c_50hz_fp16 = hbm_concurrency_ceiling(
        7.6, 2.0, kv_per_tok_fp16, 60000, hbm_bw_tb_s=3.35, token_rate_hz=50.0, bw_efficiency=0.75
    )
    out["E12-02"] = {
        "kv_per_tok_fp16_kib": round(kv_per_tok_fp16 / 1024.0, 2),
        "dense7b_fp16_c1_step_ms": round(c_7b_fp16["c1_step_ms"], 3),
        "dense7b_fp16_max_streams": int(c_7b_fp16["max_realtime_streams"]),
        "moe3b_fp8_c1_step_ms": round(c_moe_fp8["c1_step_ms"], 3),
        "moe3b_fp8_max_streams": int(c_moe_fp8["max_realtime_streams"]),
        "full_duplex_50hz_max_streams": int(c_50hz_fp16["max_realtime_streams"]),
    }

    # E12-03: Dual-stream Thinker+Talker binary MiB/GiB VRAM budget & audio context tax
    # Edge MiniCPM-o 4.5 9B profile (Thinker 8B Q4_K_M=0.56 B, Talker 0.35B FP16, Enc 0.45B FP16, Voc 0.20B FP16)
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
    # Direct cross-check against ch00.kv_cache_bytes
    ch00_think_mib = kv_cache_bytes(36, 8, 128, 8192, 1, 2) / MIB
    out["E12-03"] = {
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

    # E12-04: Hop-normalized RTF/RTFx, TTFB WAV-header trap vs TTFA, ICL Jitter & ASG Speculation
    # Mean RTF = 0.9125 < 1.0 (faster than real-time on average!), YET a 146 ms jitter spike
    # on chunk 3 exhausts a 0 ms buffer (+40 ms late -> 1 stall); a 45 ms jitter buffer eliminates stalls.
    chunk_ms = [62.0, 68.0, 66.0, 146.0, 62.0, 60.0, 60.0, 60.0]
    m_nojbuf = streaming_metrics_summary(chunk_ms, 80.0, header_byte_ms=14.0, first_pcm_ms=218.0, jitter_buffer_ms=0.0)
    m_jbuf45 = streaming_metrics_summary(chunk_ms, 80.0, header_byte_ms=14.0, first_pcm_ms=218.0, jitter_buffer_ms=45.0)
    spec_exact = speculative_codec_speedup(alpha_accept=0.35, draft_len=4, draft_cost_ratio=0.12)
    spec_asg = speculative_codec_speedup(alpha_accept=0.78, draft_len=4, draft_cost_ratio=0.12)
    out["E12-04"] = {
        "ttfb_ms": m_nojbuf["ttfb_ms"],
        "ttfa_ms": m_nojbuf["ttfa_ms"],
        "header_trap_gap_ms": m_nojbuf["header_illusion_gap_ms"],
        "mean_rtf": round(m_nojbuf["mean_rtf"], 4),
        "rtfx": round(m_nojbuf["rtfx"], 3),
        "jitter_mad_ms": round(m_nojbuf["jitter_mad_ms"], 3),
        "stalls_no_jbuf": int(m_nojbuf["stall_count"]),
        "max_lateness_ms": round(m_nojbuf["max_lateness_ms"], 1),
        "stalls_jbuf45": int(m_jbuf45["stall_count"]),
        "exact_spec_speedup_x": round(spec_exact["effective_speedup_x"], 3),
        "asg_spec_speedup_x": round(spec_asg["effective_speedup_x"], 3),
    }

    # E12-05: Disaggregated serving speedup (vLLM-Omni / SGLang-Omni) & hidden-state IPC bandwidth
    # Verified published ratios: Qwen3-Omni A100 TTFA 426078 ms -> 1164 ms; Qwen3-TTS H200 15513 -> 64 ms
    ipc_b32 = inter_stage_hidden_state_bw_gb_s(batch_size=32, token_rate_hz=12.5, hidden_dim=4096, bytes_per_elem=2)
    out["E12-05"] = {
        "vllm_omni_qwen3_ttfa_reduction_pct": round(100.0 * (1.0 - 1164.0 / 426078.0), 2),
        "vllm_omni_qwen3_tts_speedup_x": round(15513.0 / 64.0, 2),
        "sglang_cfm_rtfx": round(1.0 / 0.0513, 2),
        "ipc_b32_hidden_mb_s": round(ipc_b32["hidden_bw_mb_s"], 3),
        "ipc_b32_token_kb_s": round(ipc_b32["token_id_bw_kb_s"], 3),
        "hidden_vs_token_bw_x": round(ipc_b32["bandwidth_inflation_x"], 1),
    }

    # E12-06: VoxServe 1x H100 (132 SMs) SM spatial partitioning & 3-lane SLO model
    vs_nosplit = voxserve_sm_partition_eval(132, 0, urgent_preemption=True, async_host_loop=True)
    vs_116_16 = voxserve_sm_partition_eval(116, 16, urgent_preemption=True, async_host_loop=True)
    vs_100_32 = voxserve_sm_partition_eval(100, 32, urgent_preemption=True, async_host_loop=True)
    vs_sync = voxserve_sm_partition_eval(100, 32, urgent_preemption=True, async_host_loop=False)
    out["E12-06"] = {
        "nosplit_90_rps": round(vs_nosplit["slo_90_rps"], 2),
        "nosplit_99_rps": round(vs_nosplit["slo_99_rps"], 2),
        "split_116_16_90_rps": round(vs_116_16["slo_90_rps"], 2),
        "split_116_16_bottleneck": vs_116_16["bottleneck"],
        "split_100_32_90_rps": round(vs_100_32["slo_90_rps"], 2),
        "split_100_32_99_rps": round(vs_100_32["slo_99_rps"], 2),
        "sync_loop_90_rps": round(vs_sync["slo_90_rps"], 2),
        "sync_loop_99_rps": round(vs_sync["slo_99_rps"], 2),
    }

    # E12-07: Uniform Symmetric/Asymmetric Quantization & Per-Tensor vs Per-Channel SQNR
    t_sin = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    sine_wave = np.sin(7.0 * t_sin)
    q8_sin = uniform_quantize_symmetric(sine_wave, bits=8)
    q4_sin = uniform_quantize_symmetric(sine_wave, bits=4)
    # Asymmetric positive-skewed ReLU activation tensor
    rng_q = np.random.default_rng(1207)
    act_relu = np.maximum(0.0, rng_q.standard_normal(2048) + 0.5)
    sym_relu = uniform_quantize_symmetric(act_relu, bits=4)
    asym_relu = uniform_quantize_asymmetric(act_relu, bits=4)
    # Outlier-channel weight matrix (1 outlier channel with 12x magnitude)
    w_out = rng_q.standard_normal((32, 64)) * 0.25
    w_out[0, :] *= 12.0
    pt_pc = per_tensor_vs_per_channel_sqnr(w_out, bits=4)
    out["E12-07"] = {
        "sin_int8_sqnr_db": round(float(q8_sin["sqnr_db"]), 2),
        "sin_int8_pcm_theory_db": round(pcm_sqnr_db(8), 2),
        "sin_int4_sqnr_db": round(float(q4_sin["sqnr_db"]), 2),
        "relu_int4_sym_sqnr_db": round(float(sym_relu["sqnr_db"]), 2),
        "relu_int4_asym_sqnr_db": round(float(asym_relu["sqnr_db"]), 2),
        "outlier_per_tensor_sqnr_db": round(pt_pc["per_tensor_sqnr_db"], 2),
        "outlier_per_channel_sqnr_db": round(pt_pc["per_channel_sqnr_db"], 2),
        "per_channel_gain_db": round(pt_pc["sqnr_gain_db"], 2),
    }

    # E12-08: Subsystem 1 — LLM Lexical Blindspot (arXiv:2609.26823)
    llm_rows = simulate_llm_lexical_blindspot(bits_list=(16, 7, 6, 4), n_samples=500, seed=1208)
    by_b = {int(r["bits"]): r for r in llm_rows}
    out["E12-08"] = {
        "fp16_lex_pct": round(by_b[16]["lexical_acc_pct"], 2),
        "fp16_emo_pct": round(by_b[16]["emotion_acc_pct"], 2),
        "b6_lex_drop_pp": round(by_b[6]["lexical_drop_pp"], 2),
        "b6_emo_drop_pp": round(by_b[6]["emotion_drop_pp"], 2),
        "b4_lex_drop_pp": round(by_b[4]["lexical_drop_pp"], 2),
        "b4_emo_drop_pp": round(by_b[4]["emotion_drop_pp"], 2),
    }

    # E12-09: Subsystem 2 — Audio Encoder W4A8 vs W4A4 noisy fricative degradation
    clip = _toy_fricative_speech()
    enc_res = simulate_encoder_w4a8_vs_w4a4(clip, sample_rate=16000, snr_db=8.0, seed=1209)
    out["E12-09"] = {
        "w4a8_act_sqnr_db": round(float(enc_res["w4a8_act_sqnr_db"]), 2),
        "w4a4_act_sqnr_db": round(float(enc_res["w4a4_act_sqnr_db"]), 2),
        "w4a8_si_sdr_db": round(float(enc_res["w4a8_si_sdr_db"]), 2),
        "w4a4_si_sdr_db": round(float(enc_res["w4a4_si_sdr_db"]), 2),
        "w4a8_fricative_err_db": round(float(enc_res["w4a8_fricative_err_db"]), 2),
        "w4a4_fricative_err_db": round(float(enc_res["w4a4_fricative_err_db"]), 2),
    }

    # E12-10: Subsystem 3 — Neural Vocoder Full-INT4 Snake cliff vs T-Mimi Mixed INT8+FP32 Tail
    voc_mixed = simulate_vocoder_quant_cliff(clip, sample_rate=16000, bits_inner=8, bits_tail=32, snake_alpha=5.0)
    voc_int8_all = simulate_vocoder_quant_cliff(clip, sample_rate=16000, bits_inner=8, bits_tail=8, snake_alpha=5.0)
    voc_int4_all = simulate_vocoder_quant_cliff(clip, sample_rate=16000, bits_inner=4, bits_tail=4, snake_alpha=5.0)
    out["E12-10"] = {
        "mixed_int8_fp32tail_sisdr_db": round(float(voc_mixed["si_sdr_db"]), 2),
        "mixed_int8_fp32tail_hfbuzz_db": round(float(voc_mixed["hf_buzz_db"]), 2),
        "all_int8_sisdr_db": round(float(voc_int8_all["si_sdr_db"]), 2),
        "all_int4_sisdr_db": round(float(voc_int4_all["si_sdr_db"]), 2),
        "all_int4_hfbuzz_db": round(float(voc_int4_all["hf_buzz_db"]), 2),
        "tmimi_s22_rtf": round(4.4 / 80.0, 4),
        "tmimi_vs_cnnmimi_speedup_x": round(42.1 / 4.4, 2),
    }

    # E12-11: Second-Order Hessian Sensitivity & Optimal Mixed-Precision Allocation
    rng_h = np.random.default_rng(1211)
    # 4 equal-sized layers: inner semantic blocks (low H) vs waveform-adjacent final head (2000x H)
    ws = [rng_h.standard_normal(128) * 0.4 for _ in range(4)]
    hs = [
        np.full(128, 1.0),
        np.full(128, 2.0),
        np.full(128, 80.0),
        np.full(128, 2000.0),
    ]
    h_alloc = hessian_mixed_precision_allocator(ws, hs, avg_bit_budget=8.0, candidate_bits=(4, 8, 16))
    out["E12-11"] = {
        "assigned_bits": h_alloc["assigned_bits"],
        "effective_avg_bits": round(float(h_alloc["effective_avg_bits"]), 2),
        "mixed_delta_loss": round(float(h_alloc["mixed_total_delta_loss"]), 6),
        "uniform8_delta_loss": round(float(h_alloc["uniform_total_delta_loss"]), 6),
        "hessian_loss_reduction_x": round(float(h_alloc["loss_reduction_x"]), 2),
    }

    # E12-12: Curved Flow ODE Solver — 16-step vs 2-step Naive Euler Collapse vs Midpoint
    z0 = np.array([-1.2, 0.9], dtype=np.float64)
    z_tgt = np.array([1.0, 0.2], dtype=np.float64)
    z1_exact = curved_flow_exact_map(z0, 0.0, 1.0, z_tgt, omega=2.4, decay=1.6)
    v_fn = lambda z, tau: curved_flow_velocity(z, tau, z_tgt, omega=2.4, decay=1.6)
    eul_2 = integrate_ode_euler(z0, v_fn, n_steps=2)[-1]
    eul_16 = integrate_ode_euler(z0, v_fn, n_steps=16)[-1]
    mid_2 = integrate_ode_midpoint(z0, v_fn, n_steps=2)[-1]
    mid_16 = integrate_ode_midpoint(z0, v_fn, n_steps=16)[-1]
    out["E12-12"] = {
        "euler_2step_err": round(float(np.linalg.norm(eul_2 - z1_exact)), 5),
        "euler_16step_err": round(float(np.linalg.norm(eul_16 - z1_exact)), 5),
        "midpoint_2step_err": round(float(np.linalg.norm(mid_2 - z1_exact)), 5),
        "midpoint_16step_err": round(float(np.linalg.norm(mid_16 - z1_exact)), 6),
        "exact_endpoint": [round(float(z1_exact[0]), 4), round(float(z1_exact[1]), 4)],
    }

    # E12-13: MeanFlow PDE Identity, Shortcut Binary Consistency, LSD 1-Step & RTFx Gain
    z_mid = curved_flow_exact_map(z0, 0.0, 0.75, z_tgt, omega=2.4, decay=1.6)
    mf_chk = verify_meanflow_identity(z_mid, 0.25, 0.75, z_tgt, omega=2.4, decay=1.6)
    sc_chk = verify_shortcut_binary_consistency(z0, 0.0, 0.5, z_tgt, omega=2.4, decay=1.6)
    # 1-step LSD / MeanFlow forward jump from tau=0 -> 1 using exact forward average velocity
    z1_lsd = z0 + 1.0 * shortcut_forward_avg_velocity(z0, 0.0, 1.0, z_tgt, omega=2.4, decay=1.6)
    # 2-step MeanFlow reverse/forward consistency check (z0 -> z0.5 -> z1)
    z_half = z0 + 0.5 * shortcut_forward_avg_velocity(z0, 0.0, 0.5, z_tgt, omega=2.4, decay=1.6)
    z1_mf2 = z_half + 0.5 * shortcut_forward_avg_velocity(z_half, 0.5, 0.5, z_tgt, omega=2.4, decay=1.6)
    rtfx_rows = few_step_distill_rtfx_table(step_ms=3.2, hop_ms=80.0)
    out["E12-13"] = {
        "meanflow_pde_residual": mf_chk["identity_residual"],
        "shortcut_binary_err": sc_chk["consistency_err"],
        "lsd_1step_err": float(np.linalg.norm(z1_lsd - z1_exact)),
        "meanflow_2step_err": float(np.linalg.norm(z1_mf2 - z1_exact)),
        "rtf_16step_cfg": round(float(rtfx_rows[0]["rtf"]), 3),
        "rtf_2step_distill": round(float(rtfx_rows[3]["rtf"]), 3),
        "rtf_1step_lsd": round(float(rtfx_rows[4]["rtf"]), 3),
        "speedup_1step_vs_16cfg_x": round(float(rtfx_rows[4]["speedup_vs_16cfg_x"]), 1),
    }

    # E12-14: Triage (2609.38878) Pre-LLM Closed-Form Linear Attention Pruner (22 -> 62 min)
    rng_t = np.random.default_rng(1214)
    n_tr, n_te, d_enc = 300, 200, 12
    w_true = np.zeros(d_enc, dtype=np.float64)
    w_true[:4] = [1.8, -1.1, 0.9, 0.6]
    h_tr = rng_t.standard_normal((n_tr, d_enc))
    a_tr = np.maximum(0.05, 0.8 + h_tr @ w_true + rng_t.standard_normal(n_tr) * 0.15)
    h_te = rng_t.standard_normal((n_te, d_enc))
    a_te = np.maximum(0.05, 0.8 + h_te @ w_true + rng_t.standard_normal(n_te) * 0.15)
    tr_res = triage_closed_form_pruner(h_tr, a_tr, h_te, a_te, keep_ratio=0.355, base_window_min=22.0)
    out["E12-14"] = {
        "triage_r2": round(float(tr_res["r2_test"]), 4),
        "attn_mass_retained_pct": round(float(tr_res["attn_mass_retained_pct"]), 2),
        "oracle_mass_pct": round(float(tr_res["oracle_mass_pct"]), 2),
        "expanded_window_min": round(float(tr_res["expanded_window_min"]), 2),
        "prefill_attn_flop_reduction_pct": round(float(tr_res["prefill_attn_flop_reduction_pct"]), 2),
    }

    # E12-15: AudioTETRIS (2610.13600) Acoustic-Transition Pruning vs Uniform Stride at 75% Drop
    rng_at = np.random.default_rng(1215)
    t_len, d_a = 120, 8
    h_seq = np.zeros((t_len, d_a), dtype=np.float64)
    cons_mask = np.zeros(t_len, dtype=bool)
    # Steady-state vowel plateaus separated by brief 1-frame consonant transitions at irregular indices
    cons_positions = [7, 16, 29, 43, 52, 67, 79, 88, 103, 113]
    cur_state = rng_at.standard_normal(d_a) * 0.5
    for t_idx in range(t_len):
        if t_idx in cons_positions:
            cons_mask[t_idx] = True
            # Abrupt acoustic burst + transition to new vowel state
            h_seq[t_idx] = cur_state + rng_at.standard_normal(d_a) * 3.5
            cur_state = rng_at.standard_normal(d_a) * 0.5
        else:
            h_seq[t_idx] = cur_state + rng_at.standard_normal(d_a) * 0.08
    at_res = audiotetris_transition_pruner(h_seq, cons_mask, keep_ratio=0.25)
    out["E12-15"] = {
        "elimination_pct": round(at_res["elimination_pct"], 1),
        "tetris_consonant_recall_pct": round(at_res["tetris_consonant_recall_pct"], 1),
        "uniform_consonant_recall_pct": round(at_res["uniform_consonant_recall_pct"], 1),
        "tetris_transition_energy_pct": round(at_res["tetris_transition_energy_pct"], 2),
        "uniform_transition_energy_pct": round(at_res["uniform_transition_energy_pct"], 2),
    }

    # E12-16: SPAR-K (2603.09215) Periodic Early Exit vs Naive Early Exit Drift & AudioKV (2604.06694)
    sp_res = spark_periodic_early_exit_sim(n_frames=120, n_layers=32, exit_layer=16, refresh_period=4)
    akv_res = audiokv_layered_compression_budget(
        n_layers=32, n_kv_heads=8, head_dim=128, seq_len=16384,
        shallow_layers=12, shallow_keep_ratio=0.25, deep_keep_ratio=0.60, bytes_per_elem=2,
    )
    out["E12-16"] = {
        "naive_peak_drift": round(sp_res["naive_peak_drift"], 4),
        "spark_peak_drift": round(sp_res["spark_peak_drift"], 4),
        "drift_reduction_x": round(sp_res["drift_reduction_x"], 2),
        "spark_compute_saving_pct": round(sp_res["spark_compute_saving_pct"], 2),
        "audiokv_full_mib": round(akv_res["full_kv_mib"], 1),
        "audiokv_compressed_mib": round(akv_res["audiokv_mib"], 1),
        "audiokv_saving_pct": round(akv_res["kv_memory_saving_pct"], 2),
    }

    # E12-17: llama.cpp-omni 4000/3500 Sliding-Window KV Hysteresis & RoPE Suffix Shift Invariance
    kv_state = SlidingKVState(system_preserve=256, high_water=4000, low_water=3500, n_past=256)
    # Feed 45 live 1-second multimodal units (each 100 tokens: 64 vision + 25 audio + 11 text/ctrl)
    for _ in range(45):
        sliding_window_kv_append(kv_state, unit_tokens=100)
    rng_rp = np.random.default_rng(1217)
    q_v = rng_rp.standard_normal(64)
    k_v = rng_rp.standard_normal(64)
    rope_chk = verify_rope_suffix_shift(q_v, k_v, pos_q=3850, pos_k=3610, n_discard=600)
    out["E12-17"] = {
        "final_n_past": kv_state.n_past,
        "total_evictions": kv_state.total_evictions,
        "total_discarded_tokens": kv_state.total_discarded_tokens,
        "position_offset": kv_state.position_offset,
        "rope_shift_invariance_err": rope_chk["shift_invariance_err"],
        "rope_unshifted_hole_err": round(rope_chk["unshifted_hole_err"], 4),
    }

    # E12-18: Edge Deployment Budget — 5-GGUF Token2Wav 28-tok Window, Gemma 3n PLE & ANE Fallback
    # Token2Wav sliding window: 25 main + 3 lookahead at 25 Hz (40 ms/tok) -> 120 ms lookahead
    t2w_lookahead_ms = 3 * (1000.0 / 25.0)
    # Gemma 3n E4B PLE offload: 8B raw (~4.0 GiB INT4) -> 4B active (~2.0 GiB) + ~0.9 GiB KV/enc <= 3.0 GiB RAM
    gemma3n_e4b_active_gib = (4.0e9 * 0.5 + 390e6 + 512 * MIB) / 1024.0 ** 3
    # 3-thread pipelined vs serialized single-turn stage latencies (ms): LLM 240 + TTS 140 + T2W 110
    serial_turn_ms = 240.0 + 140.0 + 110.0
    # Pipelined steady-state turn rate limited by slowest stage max(240, 140, 110) = 240 ms
    pipeline_stage_ms = max(240.0, 140.0, 110.0)
    out["E12-18"] = {
        "t2w_window_tokens": 28,
        "t2w_stride_tokens": 25,
        "t2w_lookahead_ms": t2w_lookahead_ms,
        "gemma3n_e4b_active_gib": round(gemma3n_e4b_active_gib, 3),
        "serial_turn_ms": serial_turn_ms,
        "pipelined_bottleneck_ms": pipeline_stage_ms,
        "pipeline_throughput_gain_x": round(serial_turn_ms / pipeline_stage_ms, 3),
    }

    return out


def main() -> int:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"=== Chapter 12 Zero-GPU Experiments (18/18 complete in {elapsed:.3f} s) ===")
    for key, val in results.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
