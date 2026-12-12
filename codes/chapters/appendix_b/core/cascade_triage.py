"""Appendix B pure-NumPy Six-Layer Voice/Omni Fault Triage Engine & E21-01..E21-12 Capstones.

Textbook anchor: Appendix B (``chapters/21_appendix-guide.md``):
  - §21.3.1 (Eq. (21-1)–(21-8)): Quantitative six-layer fault-isolation criteria
    (AEC ERLE & fricative energy wall, tonal f0 cents RMSE & OLA click dB,
    3D TMRoPE integer-truncation skew, GRPO collapse & Audio-CoT dilution,
    phantom barge-in ratio & TaskLedger fence, V2V variance decomposition,
    O(K^2) prefix-cache billing, and self-hosted GPU breakeven minutes).
  - §21.3.2–§21.3.3: Master six-layer fault triage table & upstream-physics-first rule.
  - §21.4 (E21-01..E21-12): Twelve cross-chapter capstone diagnostics spanning Ch 0–18 (Fig. 84).

Epistemic classification:
  - [Exact Algorithm]: ``diagnose_voice_fault``, ``e20_01_client_aec_self_interrupt``,
    ``e20_02_hfp_pstn_fricative_wall``, ``e20_04_vocoder_ola_click_removal``,
    ``e20_05_delay_tmrope_av_sync_budget``, ``e20_06_dual_kv_vram_rope_shift``,
    ``e20_07_cot_inverted_scaling_grpo_collapse``, ``e20_11_hetero_quant_h100_concurrency``,
    ``e20_12_quadratic_billing_and_breakeven``, ``run_six_layer_triage_suite``,
    ``run_all_capstones``.
  - [Mechanistic Toy]: ``e20_03_low_bitrate_tonal_f0_collapse``,
    ``e20_08_reward_hacking_lexical_blindspot``,
    ``e20_09_bargein_phantom_rollback_fencing``,
    ``e20_10_v2v_tail_latency_attribution``.

Zero-GPU deterministic simulator; pure NumPy + Python standard library.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

LAYERS = (
    "L1_ACOUSTIC_CLIENT",
    "L2_FRONTEND_CODEC_VOCODER",
    "L3_BACKBONE_KV_TMROPE",
    "L4_ALIGNMENT_RL_HALLUCINATION",
    "L5_DUPLEX_ROLLBACK_TRANSPORT",
    "L6_SERVING_QUANT_ECONOMICS",
)


def diagnose_voice_fault(telemetry: dict[str, float | bool]) -> dict[str, Any]:
    """[Exact Algorithm] Attribute an end-to-end Voice/Omni LM incident to one of 6 stack layers.

    Textbook anchor: Appendix B §21.3.1–§21.3.3, Eq. (21-1)–(21-8) (upstream-physics-first rule).
    Uses physically ordered severity scores so downstream symptoms cannot mask upstream physical
    breaks like AEC bypass or bandwidth truncation. Returns root layer, fault code,
    probe command/check, and recommended remediation.
    """
    candidates: list[tuple[float, str, str, str, str]] = []

    # Layer 1: Acoustic / Client AEC / HFP / Narrowband
    erle_db = float(telemetry.get("erle_db", 25.0))
    if erle_db < 10.0:
        sev = (10.0 - erle_db) * 12.0 + 50.0
        candidates.append((
            sev,
            "L1_ACOUSTIC_CLIENT",
            "AEC_REFERENCE_BYPASS",
            "Inspect stereo uplink/downlink correlation & Chromium MediaStreamAudioDestinationNode routing",
            "Route WebAudio playback through MediaStreamAudioDestinationNode -> <audio> and restore AEC reference tap",
        ))
    eff_bw_hz = float(telemetry.get("effective_bw_hz", 8000.0))
    if eff_bw_hz <= 4000.0:
        sev = (4000.0 - eff_bw_hz) / 40.0 + 45.0
        candidates.append((
            sev,
            "L1_ACOUSTIC_CLIENT",
            "HFP_OR_PSTN_NARROWBAND",
            "Check active audio device sample rate (8/16 kHz SCO) and spectrogram cutoff above 3.4 kHz",
            "Switch client from Bluetooth HFP to A2DP+built-in mic or enable wideband Opus / bandwidth-aware ASR",
        ))

    # Layer 2: Front-End / Codec / Vocoder
    vocoder_click_db = float(telemetry.get("vocoder_click_db", -80.0))
    if vocoder_click_db > -30.0:
        sev = (vocoder_click_db + 30.0) * 3.0 + 40.0
        candidates.append((
            sev,
            "L2_FRONTEND_CODEC_VOCODER",
            "VOCODER_CHUNK_BOUNDARY_CLICK",
            "Inspect chunk-edge waveform first difference and verify Hann complementary OLA ring buffer",
            "Replace naive chunk concatenation with causal conv state cache + complementary overlap-add (OLA)",
        ))
    f0_err_cents = float(telemetry.get("f0_err_cents", 15.0))
    if f0_err_cents > 80.0:
        sev = (f0_err_cents - 80.0) * 0.6 + 38.0
        candidates.append((
            sev,
            "L2_FRONTEND_CODEC_VOCODER",
            "CODEC_TONAL_F0_COLLAPSE",
            "Run 4-tone pitch-contour probe and measure codebook utilization across semantic vs acoustic streams",
            "Increase RVQ acoustic depth or add explicit f0/pitch conditioning tokens (ToneUnit / Split-RVQ)",
        ))

    # Layer 3: Backbone / KV / TMRoPE
    av_skew_ms = float(telemetry.get("av_skew_ms", 0.0))
    # Asymmetric EBU R37 tight close-up lip-sync window [-60 ms audio lag, +40 ms audio lead]
    # (ITU-R BT.1359-1 general detectability threshold is [-125 ms, +45 ms]; positive = audio leads video).
    if av_skew_ms > 40.0 or av_skew_ms < -60.0:
        excess_ms = (av_skew_ms - 40.0) if av_skew_ms > 40.0 else (-60.0 - av_skew_ms)
        sev = excess_ms * 1.2 + 36.0
        candidates.append((
            sev,
            "L3_BACKBONE_KV_TMROPE",
            "TMROPE_MULTICLOCK_DRIFT",
            "Verify 40/80 ms shared wall-clock temporal IDs across audio ticks, video fps, and Delay-Pattern offset",
            "Re-anchor audio/video rotary IDs to unified wall-clock tick and enforce EBU R37 [-60, +40] ms window (ITU-R BT.1359-1 [-125, +45] ms)",
        ))
    kv_ratio = float(telemetry.get("kv_vram_gib", 4.0)) / max(float(telemetry.get("gpu_vram_gib", 24.0)), 1.0)
    if kv_ratio > 0.85 or bool(telemetry.get("rope_shift_bug", False)):
        sev = max((kv_ratio - 0.85) * 300.0, 0.0) + (55.0 if telemetry.get("rope_shift_bug") else 35.0)
        candidates.append((
            sev,
            "L3_BACKBONE_KV_TMROPE",
            "KV_PRESSURE_OR_ROPE_SHIFT_BUG",
            "Audit multi-stream KV GiB budget and test sliding-window post-eviction relative lag invariance",
            "Reduce codec frame rate to 12.5 Hz, apply FP8 KV + GQA, and re-index RoPE suffix contiguously after eviction",
        ))

    # Layer 4: Alignment / RL / Hallucination
    grpo_collapse = float(telemetry.get("grpo_zero_var_frac", 0.05))
    if grpo_collapse > 0.35:
        sev = (grpo_collapse - 0.35) * 150.0 + 35.0
        candidates.append((
            sev,
            "L4_ALIGNMENT_RL_HALLUCINATION",
            "GRPO_ZERO_VARIANCE_COLLAPSE",
            "Log per-prompt reward std sigma_R and binary pass-rate histogram across rollout groups",
            "Filter extreme-difficulty prompts (0.15 < p < 0.85), switch to continuous rewards, or enlarge group G",
        ))
    wer_delta_pp = float(telemetry.get("wer_delta_pp", 0.0))
    prosody_drop = float(telemetry.get("prosody_mos_drop", 0.0))
    if wer_delta_pp < -3.0 and prosody_drop > 0.35:
        sev = prosody_drop * 80.0 + 35.0
        candidates.append((
            sev,
            "L4_ALIGNMENT_RL_HALLUCINATION",
            "REWARD_HACKING_PROSODY_COLLAPSE",
            "Cross-check ASR WER gain against blind prosody/SER probes and KL divergence from pi_ref",
            "Add multi-objective prosody/SER reward terms and tighten KL anchor beta_KL against pi_ref",
        ))

    # Layer 5: Full-Duplex / Rollback / Transport
    phantom_ratio = float(telemetry.get("barge_in_phantom_ratio", 0.0))
    stale_tool_rate = float(telemetry.get("stale_tool_commit_rate", 0.0))
    if phantom_ratio > 0.15 or stale_tool_rate > 0.0:
        sev = phantom_ratio * 100.0 + stale_tool_rate * 200.0 + 34.0
        candidates.append((
            sev,
            "L5_DUPLEX_ROLLBACK_TRANSPORT",
            "BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE",
            "Diff server conversation history against client-played ms timestamp and inspect TaskLedger generation IDs",
            "Truncate assistant turn strictly at client playback cursor and enforce generation fencing r == g_j",
        ))
    bc_false_int = float(telemetry.get("bc_false_interrupt_rate", 0.05))
    if bc_false_int > 0.25:
        sev = (bc_false_int - 0.25) * 120.0 + 32.0
        candidates.append((
            sev,
            "L5_DUPLEX_ROLLBACK_TRANSPORT",
            "BACKCHANNEL_FALSE_INTERRUPTION",
            "Inspect 5-state FSM DUAL-state dwell frames and distinguish short <350 ms backchannels from barge-in",
            "Enable DUAL state with semantic intent gate (K_int >= 2 frames) instead of binary energy-only VAD cutoff",
        ))
    v2v_p95_ms = float(telemetry.get("v2v_p95_ms", telemetry.get("cascade_p95_ms", 0.0)))
    if v2v_p95_ms > 800.0:
        sev = min((v2v_p95_ms - 800.0) * 0.02, 25.0) + 31.0
        candidates.append((
            sev,
            "L5_DUPLEX_ROLLBACK_TRANSPORT",
            "V2V_TAIL_LATENCY_AMPLIFICATION",
            "Cascaded log-normal serial variance accumulation (LLM + VAD dominate p95); run dual-channel edge OTel span variance decomposition",
            "Target top-two variance stages (LLM chunking & VAD silence) via semantic EOT, speculative pre-generation, or native full-duplex S2S",
        ))

    # Layer 6: Serving / Quantization / Economics
    rtf_hop = float(telemetry.get("rtf_hop", 0.3))
    if rtf_hop >= 1.0:
        sev = (rtf_hop - 1.0) * 120.0 + 42.0
        candidates.append((
            sev,
            "L6_SERVING_QUANT_ECONOMICS",
            "DECODE_BANDWIDTH_RTF_BREACH",
            "Measure hop-normalized RTF (not window-normalized), GPU HBM bandwidth utilization, and batch concurrency",
            "Apply disaggregated Thinker-Talker serving, CUDA Graph, FP8 LLM weights, or lower codec frame rate",
        ))
    ser_drop_pp = float(telemetry.get("ser_drop_pp", 0.0))
    if ser_drop_pp > 3.0 and abs(wer_delta_pp) < 1.5:
        sev = ser_drop_pp * 10.0 + 36.0
        candidates.append((
            sev,
            "L6_SERVING_QUANT_ECONOMICS",
            "QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF",
            "Run paralinguistic SER + high-frequency fricative probe across per-subsystem bit-widths",
            "Enforce 3-subsystem heterogeneous quantization: FP8/W4 LLM, FP16/W4A8 encoder, FP16/FP32-tail vocoder",
        ))
    cache_hit = float(telemetry.get("cache_hit_rate", 0.95))
    cost_min = float(telemetry.get("cost_per_min_usd", 0.04))
    if cache_hit < 0.40 and cost_min > 0.12:
        sev = (0.40 - cache_hit) * 120.0 + cost_min * 100.0 + 30.0
        candidates.append((
            sev,
            "L6_SERVING_QUANT_ECONOMICS",
            "QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK",
            "Inspect dynamic system prompt timestamps/tool schemas mutating prefix tokens across turns",
            "Freeze static system prefix, enable contextWindowCompression, or route high-volume traffic to self-hosted FP8",
        ))

    if not candidates:
        return {
            "layer": "HEALTHY",
            "fault_code": "NO_ACTIVE_FAULT",
            "severity": 0.0,
            "probe": "All six-layer probes within nominal SLO bounds",
            "fix": "Maintain continuous stereo OTel telemetry",
        }

    # Enforce true Layer-1 upstream physical priority: L1 breaks (AEC bypass / HFP narrowband)
    # strictly dominate downstream L2-L6 symptoms regardless of downstream severity magnitudes.
    candidates.sort(
        key=lambda item: (1 if item[1] == "L1_ACOUSTIC_CLIENT" else 0, item[0]),
        reverse=True,
    )
    sev, layer, code, probe, fix = candidates[0]
    return {
        "layer": layer,
        "fault_code": code,
        "severity": round(sev, 2),
        "probe": probe,
        "fix": fix,
    }


# ---------------------------------------------------------------------------
# E21-01..E21-12: Twelve Cross-Chapter Capstone Engineering Diagnostics
# ---------------------------------------------------------------------------
def e20_01_client_aec_self_interrupt() -> dict[str, Any]:
    """[Exact Algorithm] L1 (Ch 12 + Ch 15): Chromium Bug 687574 AEC bypass ERLE drop and self-interruption.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-1), §21.4.1 (E21-01).
    """
    downlink_power = 1.0  # 0 dB reference playback power
    vad_threshold_power = 0.05  # -13 dB VAD energy trigger

    # Why 10^(-ERLE/10): Eq. (21-1) converts power attenuation in dB to residual echo power ratio.
    # Healthy AEC: 24 dB ERLE -> residual echo = 10^(-24/10) = 0.00398 << 0.05
    erle_healthy_db = 24.0
    echo_healthy = downlink_power * (10.0 ** (-erle_healthy_db / 10.0))

    # Bypassed AEC (Chromium direct AudioContext.destination): acoustic coupling -3 dB -> ERLE = 3 dB
    erle_bypass_db = 3.0
    echo_bypass = downlink_power * (10.0 ** (-erle_bypass_db / 10.0))

    diag = diagnose_voice_fault({"erle_db": erle_bypass_db, "bc_false_interrupt_rate": 0.6})
    return {
        "id": "E21-01",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "echo_healthy_power": round(echo_healthy, 6),
        "echo_bypass_power": round(echo_bypass, 6),
        "healthy_triggers_vad": bool(echo_healthy >= vad_threshold_power),
        "bypass_triggers_vad": bool(echo_bypass >= vad_threshold_power),
    }


def e20_02_hfp_pstn_fricative_wall() -> dict[str, Any]:
    """[Exact Algorithm] L1 (Ch 12 + Ch 5 + Ch 7): Bandwidth truncation of 4-7 kHz fricatives under HFP/PSTN.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-1), §21.4.1 (E21-02).
    """
    sr = 24000
    n = 2400  # 100 ms
    t = np.arange(n, dtype=np.float64) / sr  # shape: (n=2400,)
    # Voiced vowel (200-1500 Hz) + voiceless fricative /s/ burst (4500-6800 Hz)
    rng = np.random.default_rng(2026)
    vowel = 0.7 * np.sin(2.0 * np.pi * 400.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1200.0 * t)  # shape: (2400,)
    fric = 0.4 * np.sin(2.0 * np.pi * 5200.0 * t) + 0.35 * np.sin(2.0 * np.pi * 6400.0 * t) + 0.05 * rng.normal(size=n)  # shape: (2400,)
    sig = vowel + fric  # shape: (2400,)

    freqs = np.fft.rfftfreq(n, d=1.0 / sr)  # shape: (n//2+1=1201,)
    spec = np.abs(np.fft.rfft(sig)) ** 2  # shape: (1201,) one-sided power spectrum
    # Why [4.0, 7.5] kHz mask: captures /s/-/f/ fricative energy erased by 3.4 kHz HFP/PSTN cutoff.
    fric_band = (freqs >= 4000.0) & (freqs <= 7500.0)  # shape: (1201,) bool mask
    total_fric_e = float(np.sum(spec[fric_band]))

    def retained_fric_ratio(cutoff_hz: float) -> float:
        kept = spec.copy()
        kept[freqs > cutoff_hz] = 0.0
        return float(np.sum(kept[fric_band]) / max(total_fric_e, 1e-12))

    r_webrtc = retained_fric_ratio(12000.0)
    r_msbc = retained_fric_ratio(7000.0)
    r_pstn_hfp = retained_fric_ratio(3400.0)
    diag = diagnose_voice_fault({"effective_bw_hz": 3400.0})

    return {
        "id": "E21-02",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "webrtc_24k_fric_retained": round(r_webrtc, 4),
        "msbc_16k_fric_retained": round(r_msbc, 4),
        "hfp_pstn_3p4k_fric_retained": round(r_pstn_hfp, 4),
    }


def e20_03_low_bitrate_tonal_f0_collapse() -> dict[str, Any]:
    """[Mechanistic Toy] L2 (Ch 3 + Ch 19): Mandarin 4-tone f0 contour collapse under 1-CB semantic bottleneck.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-2), §21.4.1 (E21-03).
    """
    # 4 tones over 20 frames (normalized time u in [0, 1]) in Hz, u shape: (20,), tones shape: (4, 20)
    u = np.linspace(0.0, 1.0, 20)
    tones = np.stack([
        np.full_like(u, 220.0),                        # Tone 1: high level 55
        150.0 + 85.0 * u,                              # Tone 2: rising 35
        165.0 - 65.0 * np.sin(np.pi * u) + 15.0 * u,   # Tone 3: dipping 214
        250.0 - 120.0 * u,                             # Tone 4: falling 51
    ], axis=0)

    # Why 1200*log2 ratio: Eq. (21-2) measures pitch error in perceptual cents (1200 cents = 1 octave).
    # 1-CB semantic bottleneck collapses pitch trajectories toward speaker mean (185 Hz), shape: (4, 20)
    sem_only_f0 = 0.85 * np.mean(tones) + 0.15 * tones
    # Split-RVQ / ToneUnit (8-CB + pitch token) preserves contour within ~3 Hz quantization jitter, shape: (4, 20)
    rng = np.random.default_rng(2026)
    rich_f0 = tones + rng.normal(0.0, 1.8, size=tones.shape)

    def rmse_cents(pred: np.ndarray, ref: np.ndarray) -> float:
        cents = 1200.0 * np.log2(np.maximum(pred, 1.0) / np.maximum(ref, 1.0))
        return float(np.sqrt(np.mean(cents ** 2)))

    err_sem = rmse_cents(sem_only_f0, tones)
    err_rich = rmse_cents(rich_f0, tones)
    # Nearest-template tone classification on perturbed trajectories
    pred_sem = [int(np.argmin(np.sum((tones - sem_only_f0[i]) ** 2, axis=1))) for i in range(4)]
    # With tiny +/-12 Hz lexical perturbation, semantic-collapsed tones confuse easily
    diag = diagnose_voice_fault({"f0_err_cents": err_sem})

    return {
        "id": "E21-03",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "sem_1cb_f0_rmse_cents": round(err_sem, 2),
        "split_rvq_f0_rmse_cents": round(err_rich, 2),
        "collapse_error_ratio": round(err_sem / max(err_rich, 1e-6), 2),
        "template_self_match_count": int(sum(p == i for i, p in enumerate(pred_sem))),
    }


def e20_04_vocoder_ola_click_removal() -> dict[str, Any]:
    """[Exact Algorithm] L2 (Ch 3 + Ch 13): Naive streaming chunk concat click vs. complementary Hann OLA.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-2), §21.4.1 (E21-04).
    """
    sr = 24000
    chunk = 1920  # 80 ms at 24 kHz
    ov = 240      # 10 ms cross-fade overlap
    t = np.arange(chunk * 2, dtype=np.float64) / sr  # shape: (3840,)
    # Chunk 1 ends at +0.85, stateless chunk 2 resets to -0.85 -> 1.70 boundary click
    t1 = np.arange(chunk, dtype=np.float64) / sr  # shape: (1920,)
    c1 = 0.85 * np.cos(2.0 * np.pi * 220.0 * (t1 - (chunk - 1) / sr))  # shape: (1920,)
    c2_phase_mismatch = -0.85 * np.cos(2.0 * np.pi * 220.0 * t1)  # shape: (1920,)

    naive_cat = np.concatenate([c1, c2_phase_mismatch])  # shape: (3840,)
    naive_jump = abs(float(naive_cat[chunk] - naive_cat[chunk - 1]))

    # Why fade_in = 1 - fade_out: complementary Hann weights sum to 1.0 everywhere (zero amplitude dip).
    fade_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(ov) / ov))  # shape: (ov=240,)
    fade_in = 1.0 - fade_out  # shape: (240,)
    ola = np.concatenate([  # shape: (2*chunk - ov = 3600,)
        c1[:-ov],
        c1[-ov:] * fade_out + c2_phase_mismatch[:ov] * fade_in,
        c2_phase_mismatch[ov:],
    ])
    # Measure max sample-to-sample step inside the transition zone vs smooth sine baseline
    max_sine_step = 0.85 * 2.0 * math.pi * 220.0 / sr
    ola_zone_max_step = float(np.max(np.abs(np.diff(ola[chunk - ov - 2 : chunk + 2]))))
    naive_click_db = 20.0 * math.log10(max(naive_jump, 1e-12))
    ola_excess_step_db = 20.0 * math.log10(max(abs(ola_zone_max_step - max_sine_step), 1e-12))
    diag = diagnose_voice_fault({"vocoder_click_db": naive_click_db})

    return {
        "id": "E21-04",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "naive_boundary_jump": round(naive_jump, 4),
        "naive_click_db": round(naive_click_db, 2),
        "ola_max_step": round(ola_zone_max_step, 5),
        "ola_excess_step_db": round(ola_excess_step_db, 2),
        "jump_reduction_factor": round(naive_jump / max(ola_zone_max_step, 1e-9), 2),
    }


def e20_05_delay_tmrope_av_sync_budget() -> dict[str, Any]:
    """[Exact Algorithm] L3 (Ch 4 + Ch 18): Multi-stream Delay Pattern latency & 3D TMRoPE AV sync window.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-3), §21.4.1 (E21-05).
    """
    f_r = 12.5  # Hz (80 ms/step)
    Q = 8
    T_frames = 50  # 4.0 s
    # MusicGen delay Delta_q = q - 1 -> max delay = Q - 1 = 7 steps = 560 ms
    # Moshi semantic-acoustic delay Delta = 1 step = 80 ms
    mg_delay_ms = (Q - 1) * (1000.0 / f_r)
    moshi_delay_ms = 1 * (1000.0 / f_r)
    mg_total_steps = T_frames + (Q - 1)

    # 3D TMRoPE: 40 ms wall-clock tick; 2 fps video arrives every 500 ms = 12.5 ticks
    # Why rounding wall-clock time beats floor(500/40)=12: truncating accumulates 20 ms/frame linear skew (Eq. 21-3).
    n_vid_frames = 10  # 5 seconds of 2 fps video
    true_ms = np.arange(n_vid_frames) * 500.0  # shape: (10,)
    wrong_tick_ms = np.arange(n_vid_frames) * 12 * 40.0  # shape: (10,), 480 ms/frame bug!
    correct_tick_ms = np.round(true_ms / 40.0) * 40.0  # shape: (10,)
    drift_bug_ms = float(np.max(np.abs(true_ms - wrong_tick_ms)))
    drift_ok_ms = float(np.max(np.abs(true_ms - correct_tick_ms)))
    # EBU R37 tight lip-sync bound: [-60, +40] ms (ITU-R BT.1359-1 [-125, +45] ms)
    diag = diagnose_voice_fault({"av_skew_ms": drift_bug_ms})

    return {
        "id": "E21-05",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "musicgen_delay_ms": round(mg_delay_ms, 1),
        "moshi_delay_ms": round(moshi_delay_ms, 1),
        "musicgen_total_steps": mg_total_steps,
        "tmrope_int_trunc_drift_5s_ms": round(drift_bug_ms, 1),
        "tmrope_exact_round_max_err_ms": round(drift_ok_ms, 1),
        "exceeds_bt1359_window": bool(drift_bug_ms > 40.0 or drift_bug_ms < -60.0),
    }


def e20_06_dual_kv_vram_rope_shift() -> dict[str, Any]:
    """[Exact Algorithm] L3 (Ch 4 + Ch 13): 15-min KV VRAM budget (50 Hz vs. 12.5 Hz) & sliding-window RoPE shift.

    Textbook anchor: Appendix B §21.3.2 & §21.4.1 (E21-06); Appendix A Eq. (20-12).
    """
    # 7B-class GQA backbone: L=32, n_kv=8, d_k=128, FP16 (2 B) -> 128 KiB/token
    bytes_per_tok = 2 * 32 * 8 * 128 * 2
    dur_s = 900.0  # 15 minutes
    kv_50hz_gib = (dur_s * 50.0 * bytes_per_tok) / (1024 ** 3)
    kv_12p5hz_gib = (dur_s * 12.5 * bytes_per_tok) / (1024 ** 3)

    # Sliding-window RoPE shift (llama.cpp-omni high=4000, low=3500 -> evict 500 middle tokens)
    rng = np.random.default_rng(2026)
    d = 64
    q = rng.normal(size=d)  # shape: (d=64,)
    k = rng.normal(size=d)  # shape: (64,)
    idx = np.arange(0, d, 2, dtype=np.float64)  # shape: (d/2=32,)
    inv_f = 1.0 / (1_000_000.0 ** (idx / d))  # shape: (32,)

    def rot(v: np.ndarray, pos: int) -> np.ndarray:
        ang = pos * inv_f  # shape: (32,)
        c, s = np.cos(ang), np.sin(ang)
        out = np.empty_like(v)  # shape: (64,)
        out[0::2] = v[0::2] * c - v[1::2] * s
        out[1::2] = v[0::2] * s + v[1::2] * c
        return out

    # Why suffix RoPE shift is mandatory: relative lag (pos_q - pos_k) must stay 399 after evicting 500 tokens.

    # Before eviction: key at 3600, query at 3999 (lag = 399)
    score_before = float(np.dot(rot(q, 3999), rot(k, 3600)))
    # After evicting 500 tokens & shifting suffix by -500: key -> 3100, query -> 3499 (lag = 399)
    score_shifted = float(np.dot(rot(q, 3499), rot(k, 3100)))
    # Buggy eviction without suffix shift: key stays 3600, new query arrives at 3500 (lag flips to -100!)
    score_unshifted_bug = float(np.dot(rot(q, 3500), rot(k, 3600)))

    diag = diagnose_voice_fault({"kv_vram_gib": kv_50hz_gib + 14.0, "gpu_vram_gib": 24.0, "rope_shift_bug": True})

    return {
        "id": "E21-06",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "kv_15min_50hz_gib": round(kv_50hz_gib, 4),
        "kv_15min_12p5hz_gib": round(kv_12p5hz_gib, 4),
        "rope_shift_lag_err": abs(score_before - score_shifted),
        "rope_unshifted_bug_err": round(abs(score_before - score_unshifted_bug), 4),
    }


def e20_07_cot_inverted_scaling_grpo_collapse() -> dict[str, Any]:
    """[Exact Algorithm] L4 (Ch 7 + Ch 10): GRPO zero-variance collapse & Audio-CoT acoustic-attention decay.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-4), §21.4.2 (E21-07).
    """
    G = 8
    p_balanced = 0.50
    p_skewed = 0.95
    # Why p^G + (1-p)^G freezes GRPO: all-pass or all-fail groups yield sigma_R == 0 -> zero advantage gradient.
    collapse_bal = p_balanced ** G + (1.0 - p_balanced) ** G
    collapse_skew = p_skewed ** G + (1.0 - p_skewed) ** G

    # Toy Audio-CoT attention dilution: N_aud=100 audio tokens vs L_cot generated text tokens
    # If attention mass per audio token vs text token has ratio 1:1, audio attention share = N_aud / (N_aud + L_cot)
    n_aud = 100.0
    aud_share_short = n_aud / (n_aud + 40.0)   # 40-token concise grounded CoT
    aud_share_long = n_aud / (n_aud + 900.0)   # 900-token verbose text-proxy CoT
    diag = diagnose_voice_fault({"grpo_zero_var_frac": collapse_skew})

    return {
        "id": "E21-07",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "grpo_collapse_p50_pct": round(collapse_bal * 100.0, 2),
        "grpo_collapse_p95_pct": round(collapse_skew * 100.0, 2),
        "audio_attn_share_40tok": round(aud_share_short, 4),
        "audio_attn_share_900tok": round(aud_share_long, 4),
    }


def e20_08_reward_hacking_lexical_blindspot() -> dict[str, Any]:
    """[Mechanistic Toy] L4 (Ch 6 + Ch 10 + Ch 14): Proxy WER-up / Prosody-down reward hacking audit.

    Textbook anchor: Appendix B §21.3.2 & §21.4.2 (E21-08).
    """
    # From Ch 10 reward-hacking dynamics: WER improves -14.86 pp while MOS drops -0.88
    wer_before, wer_after = 17.73, 2.87
    mos_peak, mos_hacked = 4.15, 3.27
    wer_delta = wer_after - wer_before
    mos_drop = mos_peak - mos_hacked
    diag = diagnose_voice_fault({"wer_delta_pp": wer_delta, "prosody_mos_drop": mos_drop})

    return {
        "id": "E21-08",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "wer_delta_pp": round(wer_delta, 2),
        "prosody_mos_drop": round(mos_drop, 2),
        "red_line_2_alarm": bool(wer_delta < -3.0 and mos_drop > 0.35),
    }


def e20_09_bargein_phantom_rollback_fencing() -> dict[str, Any]:
    """[Mechanistic Toy] L5 (Ch 11 + Ch 12): Fast-TTS phantom history ratio & TaskLedger generation fence.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-5), §21.4.2 (E21-09); Ch 12 Eq. (12-2).
    """
    # Why phantom_ratio = 1 - RTF_tts: sub-realtime TTS buffers 6.0 s while only 0.9 s reached the user's ear.
    # TTS generates at RTF=0.15 -> in 0.90 s wall time it has synthesized 6.0 s of speech!
    wall_elapsed_s = 0.90
    tts_rtf = 0.15
    speech_generated_s = wall_elapsed_s / tts_rtf  # 6.0 s
    speech_played_s = wall_elapsed_s               # 0.9 s actually heard by user before barge-in
    phantom_ratio = (speech_generated_s - speech_played_s) / speech_generated_s

    # Gander TaskLedger fencing: main task generation updated g=1 -> g=2 on user correction
    current_gen = 2
    callbacks = [
        {"task_id": "flight_1", "run_gen": 1, "is_fork": False, "payload": "Tuesday flight"},
        {"task_id": "flight_1", "run_gen": 1, "is_fork": True, "payload": "Baggage 23 kg"},
        {"task_id": "flight_1", "run_gen": 2, "is_fork": False, "payload": "Wednesday nonstop"},
    ]
    accepted = [cb["payload"] for cb in callbacks if cb["is_fork"] or cb["run_gen"] == current_gen]
    fenced = [cb["payload"] for cb in callbacks if (not cb["is_fork"]) and cb["run_gen"] != current_gen]
    diag = diagnose_voice_fault({"barge_in_phantom_ratio": phantom_ratio, "stale_tool_commit_rate": 0.33})

    return {
        "id": "E21-09",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "speech_generated_s": round(speech_generated_s, 2),
        "speech_played_s": round(speech_played_s, 2),
        "phantom_unplayed_ratio": round(phantom_ratio, 4),
        "fenced_stale_count": len(fenced),
        "accepted_callbacks": accepted,
    }


def e20_10_v2v_tail_latency_attribution() -> dict[str, Any]:
    """[Mechanistic Toy] L5 (Ch 11 + Ch 12): Seeded Monte Carlo p50/p95/p99 V2V tail-latency amplification.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-6), §21.4.2 (E21-10) & Fig. 84(b).
    """
    rng = np.random.default_rng(2026)
    n_trials = 4000

    def sample_lognorm(median_ms: float, sigma: float) -> np.ndarray:
        return np.exp(math.log(median_ms) + sigma * rng.normal(size=n_trials))  # shape: (n_trials=4000,)

    # 5-stage cascaded pipeline (VAD, ASR, LLM TTFT+clause, TTS TTFA, Net), each shape: (4000,)
    casc_stages = {
        "VAD": sample_lognorm(380.0, 0.22),
        "ASR": sample_lognorm(160.0, 0.25),
        "LLM": sample_lognorm(260.0, 0.35),
        "TTS": sample_lognorm(140.0, 0.25),
        "Net": sample_lognorm(60.0, 0.30),
    }
    casc_total = sum(casc_stages.values())  # shape: (4000,)
    casc_sum_p50 = sum(float(np.median(v)) for v in casc_stages.values())

    # Why Eq. (21-6) variance shares guide optimization: independent serial variances add, exposing LLM+VAD dominance.
    total_var = float(np.var(casc_total))
    var_shares = {k: round(float(np.var(v)) / total_var, 4) for k, v in casc_stages.items()}

    # Native full-duplex S2S (12.5 Hz frame + Enc + LM + Delay d=1 + Voc + Net), shape: (4000,)
    dupl_total = (
        80.0
        + sample_lognorm(20.0, 0.15)
        + sample_lognorm(40.0, 0.20)
        + 80.0
        + sample_lognorm(40.0, 0.18)
        + sample_lognorm(60.0, 0.30)
    )
    casc_p50, casc_p95, casc_p99 = [round(float(x), 1) for x in np.percentile(casc_total, [50, 95, 99])]
    dupl_p50, dupl_p95, dupl_p99 = [round(float(x), 1) for x in np.percentile(dupl_total, [50, 95, 99])]
    diag = diagnose_voice_fault({"v2v_p95_ms": casc_p95})

    return {
        "id": "E21-10",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "casc_sum_stage_p50_ms": round(casc_sum_p50, 1),
        "casc_p50_ms": casc_p50,
        "casc_p95_ms": casc_p95,
        "casc_p99_ms": casc_p99,
        "dupl_p50_ms": dupl_p50,
        "dupl_p95_ms": dupl_p95,
        "dupl_p99_ms": dupl_p99,
        "p95_speedup": round(casc_p95 / dupl_p95, 2),
        "casc_variance_shares": var_shares,
    }


def e20_11_hetero_quant_h100_concurrency() -> dict[str, Any]:
    """[Exact Algorithm] L6 (Ch 13 + Ch 3): H100 bandwidth concurrency ceiling & 3-subsystem mixed precision.

    Textbook anchor: Appendix B §21.3.2 & §21.4.2 (E21-11); Appendix A Eq. (20-16)–(20-17).
    """
    # H100 SXM: B_hbm = 3.35 TB/s, eta = 0.75 -> 2.5125 TB/s effective
    b_eff = 3.35e12 * 0.75
    f_r = 12.5  # 80 ms frame step -> 201.0 GB/step bandwidth budget
    step_bw_budget = b_eff / f_r

    # 7B dense FP16 (W=14 GB, KV per 8192-tok stream = 128 KiB * 8192 = 1.0 GiB = 1.0737 GB)
    kv_stream_fp16 = 8192 * (2 * 32 * 8 * 128 * 2)
    c_max_fp16 = int((step_bw_budget - 14.0e9) // kv_stream_fp16)

    # 30B-A3B MoE FP8 (active W=3.3 GB, FP8 KV = 0.5 GiB/stream)
    kv_stream_fp8 = 8192 * (2 * 32 * 8 * 128 * 1)
    c_max_fp8 = int((step_bw_budget - 3.3e9) // kv_stream_fp8)

    # Second-order quantization loss Tr(H_l) * Delta_l^2 / 12 across [LLM, Enc, VocTail]
    # Why heterogeneous [4, 8, 16] beats uniform INT4: VocTail Hessian trace is 2000x LLM sensitivity.
    h_sens = np.array([1.0, 20.0, 2000.0])  # shape: (3,) [LLM, Encoder, VocoderTail]
    loss_uniform_int4 = float(np.sum(h_sens * (4.0 ** (-np.array([4.0, 4.0, 4.0])))))
    loss_hetero_4_8_16 = float(np.sum(h_sens * (4.0 ** (-np.array([4.0, 8.0, 16.0])))))
    diag = diagnose_voice_fault({"ser_drop_pp": 3.71, "wer_delta_pp": -0.13})

    return {
        "id": "E21-11",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "h100_cmax_7b_fp16": c_max_fp16,
        "h100_cmax_3b_act_fp8": c_max_fp8,
        "loss_uniform_int4": round(loss_uniform_int4, 6),
        "loss_hetero_4_8_16": round(loss_hetero_4_8_16, 6),
        "hetero_distortion_reduction_x": round(loss_uniform_int4 / loss_hetero_4_8_16, 1),
    }


def e20_12_quadratic_billing_and_breakeven() -> dict[str, Any]:
    """[Exact Algorithm] L6 (Ch 12 + Ch 13): O(K^2) prefix-cache miss bill shock & self-hosted breakeven minutes.

    Textbook anchor: Appendix B §21.3.1 Eq. (21-7)–(21-8), §21.4.2 (E21-12).
    """
    # Why O(K^2) bill shock occurs: mutating prefix breaks KV cache, re-billing 1+2+..+K = K(K+1)/2 chunks (Eq. 21-7).
    # 20-turn call (10 minutes total): each turn adds 750 audio tokens (30 s at 25 Hz)
    K = 20
    dtok = 750.0
    call_minutes = 10.0
    # Uncached total input tokens across K turns = dtok * K * (K + 1) / 2
    uncached_in_tokens = dtok * K * (K + 1) / 2.0
    # Cached call: each turn pays fresh price only for new dtok, cached price for prior prefix
    fresh_in_tokens = dtok * K
    cached_prefix_tokens = uncached_in_tokens - fresh_in_tokens
    out_tokens = 300.0 * K  # 12 s assistant speech per turn

    # Representative 2026-12 Realtime API pricing: $32/M fresh in, $0.40/M cached in, $64/M out
    p_in, p_cache, p_out = 32.0 / 1e6, 0.40 / 1e6, 64.0 / 1e6
    cost_cached_min = (fresh_in_tokens * p_in + cached_prefix_tokens * p_cache + out_tokens * p_out) / call_minutes
    cost_missed_min = (uncached_in_tokens * p_in + out_tokens * p_out) / call_minutes
    bill_multiplier = cost_missed_min / cost_cached_min

    # Self-hosted breakeven: API $0.045/min vs self-hosted marginal $0.005/min + $18,000/mo fixed GPU+MLOps
    api_unit = 0.045
    self_marginal = 0.005
    fixed_monthly_usd = 18000.0
    breakeven_min_mo = fixed_monthly_usd / (api_unit - self_marginal)
    diag = diagnose_voice_fault({"cache_hit_rate": 0.0, "cost_per_min_usd": cost_missed_min})

    return {
        "id": "E21-12",
        "layer": diag["layer"],
        "fault_code": diag["fault_code"],
        "cost_cached_usd_per_min": round(cost_cached_min, 4),
        "cost_cache_miss_usd_per_min": round(cost_missed_min, 4),
        "cache_miss_multiplier": round(bill_multiplier, 2),
        "self_hosted_breakeven_min_mo": round(breakeven_min_mo, 1),
    }


def run_six_layer_triage_suite() -> dict[str, Any]:
    """[Exact Algorithm] Evaluate the 6-layer diagnostic rule engine on 12 canonical incident snapshots (2 per layer).

    Textbook anchor: Appendix B §21.3.2–§21.3.3, Eq. (21-1)–(21-8).
    """
    incidents = [
        ("L1_ACOUSTIC_CLIENT", "AEC_REFERENCE_BYPASS", {"erle_db": 2.5}),
        ("L1_ACOUSTIC_CLIENT", "HFP_OR_PSTN_NARROWBAND", {"effective_bw_hz": 3400.0}),
        ("L2_FRONTEND_CODEC_VOCODER", "VOCODER_CHUNK_BOUNDARY_CLICK", {"vocoder_click_db": -6.0}),
        ("L2_FRONTEND_CODEC_VOCODER", "CODEC_TONAL_F0_COLLAPSE", {"f0_err_cents": 190.0}),
        ("L3_BACKBONE_KV_TMROPE", "TMROPE_MULTICLOCK_DRIFT", {"av_skew_ms": 140.0}),
        ("L3_BACKBONE_KV_TMROPE", "KV_PRESSURE_OR_ROPE_SHIFT_BUG", {"kv_vram_gib": 22.5, "gpu_vram_gib": 24.0}),
        ("L4_ALIGNMENT_RL_HALLUCINATION", "GRPO_ZERO_VARIANCE_COLLAPSE", {"grpo_zero_var_frac": 0.66}),
        ("L4_ALIGNMENT_RL_HALLUCINATION", "REWARD_HACKING_PROSODY_COLLAPSE", {"wer_delta_pp": -12.0, "prosody_mos_drop": 0.85}),
        ("L5_DUPLEX_ROLLBACK_TRANSPORT", "BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE", {"barge_in_phantom_ratio": 0.78}),
        ("L5_DUPLEX_ROLLBACK_TRANSPORT", "BACKCHANNEL_FALSE_INTERRUPTION", {"bc_false_interrupt_rate": 0.55}),
        ("L6_SERVING_QUANT_ECONOMICS", "DECODE_BANDWIDTH_RTF_BREACH", {"rtf_hop": 1.35}),
        ("L6_SERVING_QUANT_ECONOMICS", "QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK", {"cache_hit_rate": 0.05, "cost_per_min_usd": 0.42}),
    ]
    # Preserve the original layer-only score. Joint hits additionally require the expected fault.
    correct = joint_correct = 0
    details = []
    for expected_layer, expected_code, tel in incidents:
        pred = diagnose_voice_fault(tel)
        ok = pred["layer"] == expected_layer
        correct += int(ok)
        joint_ok = ok and pred["fault_code"] == expected_code
        joint_correct += int(joint_ok)
        details.append({
            "expected": expected_layer, "predicted": pred["layer"], "ok": ok,
            "expected_fault_code": expected_code, "fault_code": pred["fault_code"], "joint_ok": joint_ok,
        })
    return {
        "total": len(incidents),
        "correct": correct,
        "accuracy": round(correct / len(incidents), 4),
        "joint_correct": joint_correct,
        "joint_accuracy": round(joint_correct / len(incidents), 4),
        "details": details,
    }


def run_all_capstones() -> dict[str, dict[str, Any]]:
    """[Exact Algorithm] Run all 12 Appendix B cross-chapter capstone diagnostics (E21-01..E21-12).

    Textbook anchor: Appendix B §21.4 (E21-01..E21-12), Eq. (21-1)–(21-8).
    """
    fns = [
        e20_01_client_aec_self_interrupt,
        e20_02_hfp_pstn_fricative_wall,
        e20_03_low_bitrate_tonal_f0_collapse,
        e20_04_vocoder_ola_click_removal,
        e20_05_delay_tmrope_av_sync_budget,
        e20_06_dual_kv_vram_rope_shift,
        e20_07_cot_inverted_scaling_grpo_collapse,
        e20_08_reward_hacking_lexical_blindspot,
        e20_09_bargein_phantom_rollback_fencing,
        e20_10_v2v_tail_latency_attribution,
        e20_11_hetero_quant_h100_concurrency,
        e20_12_quadratic_billing_and_breakeven,
    ]
    out: dict[str, dict[str, Any]] = {}
    for fn in fns:
        res = fn()
        out[res["id"]] = res
    return out
