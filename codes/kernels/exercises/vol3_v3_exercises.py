"""Isolated v3.0 fast exercise suite for Volume 3 (Ch17-Ch22, 14 exercises).

All exercise IDs use the unique ``V3-`` prefix and reuse isolated pure-NumPy
teaching kernels under ``codes/kernels/g24..g32`` plus deterministic repository
specimens under ``assets/configs/specimens/``. Zero GPU, zero network, pure
Python stdlib + NumPy.

Run from repository root:
    .venv/bin/python -m codes.kernels.exercises.vol3_v3_exercises --list
    .venv/bin/python -m codes.kernels.exercises.vol3_v3_exercises --exercise V3-E17-11 --trace
    .venv/bin/python -m codes.kernels.exercises.vol3_v3_exercises --lang en --json
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.kernels import (
    g24_vq_ste_ema_fsq as g24,
    g25_griffin_lim_phase as g25,
    g26_pbfdaf_aec_dtd as g26,
    g27_vap_turn_projection as g27,
    g28_moshi_dual_stream_step as g28,
    g29_xgrammar_fsm_mask as g29,
    g30_flash_online_softmax as g30,
    g31_paged_prefix_async_prefill as g31,
    g32_speculative_exact_sample as g32,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SPECIMEN_DIR = _REPO_ROOT / "assets" / "configs" / "specimens"


@lru_cache(maxsize=16)
def _load_json_specimen(filename: str) -> dict[str, Any]:
    return json.loads((_SPECIMEN_DIR / filename).read_text(encoding="utf-8"))


def _emit_trace(
    trace: bool,
    lang: str,
    steps: list[tuple[str, str, Any, str]],
) -> None:
    if not trace:
        return
    for idx, (lbl_zh, lbl_en, val, unit) in enumerate(steps, start=1):
        print(format_trace_step(idx, lbl_en if lang == "en" else lbl_zh, val, unit=unit))


# ===========================================================================
# Ch17: Neural Audio Codecs & Phase Recovery (G24, G25) (2)
# ===========================================================================


def _run_v3_e17_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E17-11: VQ-STE, EMA dead-code revival, FSQ bijection & MOSS/Mimi codec bitrate."""
    demo = g24.run_demo()
    mimi = _load_json_specimen("08_kyutai_mimi_config.json")
    mimi_hz = float(mimi["frame_rate"])
    mimi_cb = int(mimi["codebook_size"])
    mimi_bits_per_code = math.log2(mimi_cb)
    # MOSS-Audio-Tokenizer 12.5 Hz x 32 RVQ x 10-bit (1024) vs Mimi 12.5 Hz x 8 RVQ x 11-bit (2048)
    moss_kbps = (12.5 * 32 * 10.0) / 1000.0
    mimi_q8_kbps = (mimi_hz * 8 * mimi_bits_per_code) / 1000.0

    _emit_trace(
        trace,
        lang,
        [
            ("FSQ 锚点 L=[5,3], q=[1,0] -> ID = 10", "FSQ anchor L=[5,3], q=[1,0] -> ID = 10", demo["fsq_anchor_id"], ""),
            ("4x4 偶电平 FSQ 唯一码字数 (= 16)", "Even 4x4 FSQ unique IDs (= 16)", demo["fsq_even_4x4_unique_ids"], ""),
            ("EMA 死码复活数 / RVQ 两级 MSE", "EMA revived codes / 2-stage RVQ MSE", (demo["ema_revived_count"], demo["rvq_stage_mse"]), ""),
            ("Mimi 8-RVQ vs MOSS 32-RVQ 码率", "Mimi 8-RVQ vs MOSS 32-RVQ bitrate", (mimi_q8_kbps, moss_kbps), "kbps"),
        ],
    )
    return {
        "fsq_anchor_id": int(demo["fsq_anchor_id"]),
        "fsq_anchor_unpacked_q": [float(x) for x in demo["fsq_anchor_unpacked_q"]],
        "fsq_even_4x4_bijective": int(demo["fsq_even_4x4_unique_ids"]) == int(demo["fsq_even_4x4_vocab_size"]),
        "ema_revived_count": int(demo["ema_revived_count"]),
        "rvq_stage_mse": [float(x) for x in demo["rvq_stage_mse"]],
        "mimi_q8_kbps": round(mimi_q8_kbps, 4),
        "moss_q32_kbps": round(moss_kbps, 4),
    }


def _run_v3_e17_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E17-12: Griffin-Lim / FGLA phase recovery (3-4-5 anchor & dual-tone convergence)."""
    # Use 3-4-5 analytic anchor + fast 15-iteration GLA vs FGLA comparison on 512-sample dual-tone
    z_proj = g25.project_magnitude(1.5 + 2.0j, 5.0)
    t = np.arange(512, dtype=np.float64) / 16000.0
    sig = 0.6 * np.sin(2.0 * np.pi * 440.0 * t) + 0.4 * np.sin(2.0 * np.pi * 880.0 * t)
    target_mag = np.abs(g25.stft(sig, n_fft=256, hop_length=64))
    gla = g25.griffin_lim(target_mag, n_iter=15, n_fft=256, hop_length=64, length=512, seed=0)
    fgla = g25.fast_griffin_lim(target_mag, n_iter=15, n_fft=256, hop_length=64, length=512, momentum=0.99, seed=0)

    _emit_trace(
        trace,
        lang,
        [
            ("3-4-5 心算幅度投影 (1.5+2j -> 3+4j)", "3-4-5 magnitude projection (1.5+2j -> 3+4j)", [round(z_proj.real, 6), round(z_proj.imag, 6)], ""),
            ("15 步 GLA 最终谱收敛误差", "15-iter GLA final spectral convergence", round(float(gla["final_sc"]), 6), ""),
            ("15 步 FGLA 最终谱收敛误差 (更优)", "15-iter FGLA final spectral convergence (lower)", round(float(fgla["final_sc"]), 6), ""),
        ],
    )
    return {
        "anchor_345_out": [round(float(z_proj.real), 12), round(float(z_proj.imag), 12)],
        "anchor_345_abs": round(abs(z_proj), 12),
        "gla_initial_sc": round(float(gla["initial_sc"]), 6),
        "gla_final_sc": round(float(gla["final_sc"]), 6),
        "fgla_final_sc": round(float(fgla["final_sc"]), 6),
        "fgla_beats_gla": float(fgla["final_sc"]) < float(gla["final_sc"]),
    }


# ===========================================================================
# Ch18: Full-Duplex AEC, VAP 256-State & Transport Jitter (G26, G27) (3)
# ===========================================================================


def _run_v3_e18_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E18-10: WebRTC AEC3 PBFDAF Overlap-Save exactness & Geigel DTD double-talk freeze."""
    demo = g26.run_demo()

    _emit_trace(
        trace,
        lang,
        [
            ("2B Overlap-Save vs 时域线性卷积最大误差", "2B Overlap-Save vs linear conv max err", demo["overlap_save_max_err"], ""),
            ("双讲期启用 Geigel DTD ERLE", "ERLE during double-talk with Geigel DTD", round(float(demo["erle_during_dt_with_dtd_db"]), 2), "dB"),
            ("双讲期禁用 DTD 权重发散 ERLE", "ERLE during double-talk without DTD", round(float(demo["erle_during_dt_without_dtd_db"]), 2), "dB"),
        ],
    )
    return {
        "overlap_save_max_err": float(demo["overlap_save_max_err"]),
        "overlap_save_exact": float(demo["overlap_save_max_err"]) < 1e-12,
        "erle_converged_db": round(float(demo["erle_converged_db"]), 4),
        "erle_during_dt_with_dtd_db": round(float(demo["erle_during_dt_with_dtd_db"]), 4),
        "erle_during_dt_without_dtd_db": round(float(demo["erle_during_dt_without_dtd_db"]), 4),
        "dtd_prevents_divergence_db": round(
            float(demo["erle_during_dt_with_dtd_db"]) - float(demo["erle_during_dt_without_dtd_db"]), 4
        ),
    }


def _run_v3_e18_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E18-11: VAP 256-state 2s future activity projection & turn-shift marginalization."""
    demo = g27.run_demo()
    toy = demo["toy_16state"]
    bc = demo["backchannel_256state"]
    ts = demo["turn_shift_256state"]

    _emit_trace(
        trace,
        lang,
        [
            ("4 态净切换概率 p_shift = 0.70/0.80 = 0.875", "4-state net shift prob = 0.70/0.80 = 0.875", round(float(toy["p_shift"]), 6), ""),
            ("256 态附和场景 p_shift (保持低值)", "256-state backchannel p_shift (stays low)", round(float(bc["p_shift"]), 6), ""),
            ("256 态真实换轮场景 p_shift (显著跃升)", "256-state true turn-shift p_shift (high)", round(float(ts["p_shift"]), 6), ""),
        ],
    )
    return {
        "toy_p_shift": round(float(toy["p_shift"]), 12),
        "toy_p_hold": round(float(toy["p_hold"]), 12),
        "backchannel_256_p_shift": round(float(bc["p_shift"]), 6),
        "turn_shift_256_p_shift": round(float(ts["p_shift"]), 6),
        "shift_exceeds_backchannel": float(ts["p_shift"]) > 10.0 * float(bc["p_shift"]),
    }


def _run_v3_e18_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E18-12: WebRTC UDP vs TCP head-of-line 600 ms tail-latency & jitter-buffer budget."""
    # 20 ms RTP packets, 120 ms RTT, single packet loss triggers TCP RTO + HOL stall >= 600 ms
    pkt_ms = 20.0
    rtt_ms = 120.0
    tcp_rto_ms = 480.0
    tcp_hol_stall_ms = rtt_ms + tcp_rto_ms  # 600.0 ms stall across subsequent queued frames
    udp_jb_ms = 40.0  # 2-packet adaptive jitter buffer + PLC drop without HOL blocking
    udp_e2e_ms = 0.5 * rtt_ms + pkt_ms + udp_jb_ms  # 120.0 ms
    duplex_sla_ms = 200.0

    _emit_trace(
        trace,
        lang,
        [
            ("TCP 丢包重传队头阻塞长尾延迟", "TCP packet-loss HOL blocking tail delay", tcp_hol_stall_ms, "ms"),
            ("WebRTC UDP + 40 ms 抖动缓冲单向延迟", "WebRTC UDP + 40 ms jitter-buffer one-way delay", udp_e2e_ms, "ms"),
            ("UDP 满足 200 ms 全双工传输预算", "UDP satisfies 200 ms duplex transport budget", udp_e2e_ms <= duplex_sla_ms, ""),
        ],
    )
    return {
        "packet_ms": pkt_ms,
        "rtt_ms": rtt_ms,
        "tcp_hol_stall_ms": tcp_hol_stall_ms,
        "udp_jitter_buffer_ms": udp_jb_ms,
        "udp_one_way_e2e_ms": udp_e2e_ms,
        "udp_within_200ms_sla": udp_e2e_ms <= duplex_sla_ms,
        "tcp_violates_200ms_sla": tcp_hol_stall_ms > duplex_sla_ms,
    }


# ===========================================================================
# Ch19: Moshi Dual-Stream & 1 Hz TDM Budgets (G28) (2)
# ===========================================================================


def _run_v3_e19_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E19-10: Moshi 80 ms 17-stream orthogonal sum & 3-beat delay alignment (160 ms)."""
    demo = g28.run_demo()
    d4 = demo["delay_q4_delta1"]
    ds = demo["dual_stream_17"]

    saving_pct = round(100.0 * float(ds["depth_flops_saved_ratio"]), 4)
    _emit_trace(
        trace,
        lang,
        [
            ("Q=4, delta_a=1 首帧就绪时延 (= 160 ms)", "Q=4, delta_a=1 first-frame ready latency (= 160 ms)", d4["first_frame_ready_ms"], "ms"),
            ("17 路正交嵌入跨流最大内积 (< 1e-12)", "17-stream orthogonal max cross-stream dot (< 1e-12)", ds["max_cross_stream_dot"], ""),
            ("跳过用户侧 Depth 步节省算力比例 (= 50%)", "Depth compute saved by skipping user stream (= 50%)", saving_pct, "%"),
        ],
    )
    return {
        "first_frame_ready_ms": float(d4["first_frame_ready_ms"]),
        "delay_roundtrip_exact": bool(d4["roundtrip_exact"]),
        "n_streams": int(ds["n_streams"]),
        "max_cross_stream_dot": float(ds["max_cross_stream_dot"]),
        "full_depth_steps": int(ds["full_depth_steps"]),
        "inference_depth_steps": int(ds["infer_depth_steps"]),
        "depth_compute_saving_pct": saving_pct,
    }


def _run_v3_e19_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E19-11: 1 Hz TDM alternating duplex vs 12.5 Hz parallel dual-stream barge-in budget."""
    tdm_slot_ms = 1000.0
    tdm_avg_bargein_wait_ms = 0.5 * tdm_slot_ms
    tdm_worst_bargein_wait_ms = tdm_slot_ms

    parallel_frame_ms = 80.0
    parallel_bargein_frames = 2  # 1 frame detect + 1 frame flush
    parallel_bargein_ms = parallel_bargein_frames * parallel_frame_ms
    worst_case_speedup = tdm_worst_bargein_wait_ms / parallel_bargein_ms

    _emit_trace(
        trace,
        lang,
        [
            ("1 Hz TDM 最坏打断等待延迟 (= 1000 ms)", "1 Hz TDM worst-case barge-in wait (= 1000 ms)", tdm_worst_bargein_wait_ms, "ms"),
            ("并行双流 80 ms x 2 拍打断响应 (= 160 ms)", "Parallel dual-stream 80 ms x 2 barge-in (= 160 ms)", parallel_bargein_ms, "ms"),
            ("最坏打断响应加速比 (= 6.25x)", "Worst-case barge-in speedup (= 6.25x)", worst_case_speedup, "x"),
        ],
    )
    return {
        "tdm_slot_ms": tdm_slot_ms,
        "tdm_avg_bargein_ms": tdm_avg_bargein_wait_ms,
        "tdm_worst_bargein_ms": tdm_worst_bargein_wait_ms,
        "parallel_frame_ms": parallel_frame_ms,
        "parallel_bargein_ms": parallel_bargein_ms,
        "worst_case_bargein_speedup": round(worst_case_speedup, 4),
    }


# ===========================================================================
# Ch20: DuplexSLA 160ms, Self-Listening & Speculative Listening (3)
# ===========================================================================


def _run_v3_e20_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E20-09: DuplexSLA 160 ms three-channel end-to-end latency budget decomposition."""
    sla_ms = 160.0
    # Three channels: audio capture/encode (35 ms) + omni backbone step (80 ms) + vocoder/playout (32 ms)
    ch_encode_ms = 35.0
    ch_model_ms = 80.0
    ch_vocoder_ms = 32.0
    total_ms = ch_encode_ms + ch_model_ms + ch_vocoder_ms
    headroom_ms = sla_ms - total_ms

    # Compare overloaded config (vocoder lookahead = 60 ms -> 175 ms violates SLA)
    overloaded_ms = ch_encode_ms + ch_model_ms + 60.0

    _emit_trace(
        trace,
        lang,
        [
            ("三通道合计延迟 (35 + 80 + 32 = 147 ms)", "3-channel sum latency (35 + 80 + 32 = 147 ms)", total_ms, "ms"),
            ("相对 160 ms DuplexSLA 余量 (= +13 ms)", "Headroom vs 160 ms DuplexSLA (= +13 ms)", headroom_ms, "ms"),
            ("60 ms 声码器超载配置延迟 (175 ms 违约)", "Overloaded 60 ms vocoder total (175 ms breaches)", overloaded_ms, "ms"),
        ],
    )
    return {
        "duplex_sla_ms": sla_ms,
        "encode_channel_ms": ch_encode_ms,
        "model_channel_ms": ch_model_ms,
        "vocoder_channel_ms": ch_vocoder_ms,
        "total_latency_ms": total_ms,
        "headroom_ms": headroom_ms,
        "meets_duplex_sla": total_ms <= sla_ms,
        "overloaded_violates_sla": overloaded_ms > sla_ms,
    }


def _run_v3_e20_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E20-10: Self-Listening playback-causal history vs blind generation history on 20 barge-in trajectories."""
    # 20 deterministic 8-word utterances (250 ms/word, total 2,000 ms) interrupted at realistic played_ms.
    # 18 barge-ins occur mid-utterance (played_ms in 500..1750 ms) with unplayed phantom suffix words;
    # 2 occur after full playback (2000 ms). Word retention uses coverage >= 0.50.
    n_words = 8
    word_dur_ms = 250.0
    word_spans = [(k * word_dur_ms, (k + 1) * word_dur_ms) for k in range(n_words)]
    played_ms_grid = (
        500.0, 750.0, 1000.0, 1250.0, 1500.0,
        1750.0, 500.0, 750.0, 1000.0, 1250.0,
        1500.0, 1750.0, 750.0, 1000.0, 1250.0,
        1500.0, 1000.0, 1500.0, 2000.0, 2000.0,
    )
    # Self-Listening loopback clock jitter: 15 trajectories stay within +/-20 ms (exact word boundary);
    # 5 extreme residual-echo / jitter bursts (+160 ms) slip by 1 word past the true cutoff.
    sl_jitter_ms = (
        -15.0, 10.0, -10.0, 15.0, -20.0,
        160.0, 5.0, -15.0, 160.0, 10.0,
        -10.0, 160.0, 15.0, -5.0, 160.0,
        20.0, 160.0, -15.0, 0.0, -10.0,
    )

    def _retained_word_count(cutoff_ms: float) -> int:
        kept = 0
        for s_ms, e_ms in word_spans:
            cov = min(max((cutoff_ms - s_ms) / (e_ms - s_ms), 0.0), 1.0)
            if cov >= 0.5:
                kept += 1
        return kept

    blind_ok = 0
    sl_ok = 0
    blind_aligns: list[float] = []
    sl_aligns: list[float] = []
    blind_phantom_words: list[int] = []
    sl_phantom_words: list[int] = []

    for p_ms, jitter in zip(played_ms_grid, sl_jitter_ms):
        heard_cnt = _retained_word_count(p_ms)
        # Without Self-Listening: full generated utterance (all 8 words) is blindly logged into history.
        blind_cnt = n_words
        # With Self-Listening: playback-causal history truncates to actually played speaker stream.
        sl_cnt = _retained_word_count(min(p_ms + jitter, n_words * word_dur_ms))

        if blind_cnt == heard_cnt:
            blind_ok += 1
        if sl_cnt == heard_cnt:
            sl_ok += 1

        blind_aligns.append(min(blind_cnt, heard_cnt) / max(blind_cnt, heard_cnt))
        sl_aligns.append(min(sl_cnt, heard_cnt) / max(sl_cnt, heard_cnt))
        blind_phantom_words.append(abs(blind_cnt - heard_cnt))
        sl_phantom_words.append(abs(sl_cnt - heard_cnt))

    n_traj = len(played_ms_grid)
    blind_acc_pct = round(100.0 * blind_ok / n_traj, 4)
    sl_acc_pct = round(100.0 * sl_ok / n_traj, 4)
    sim_gain_pp = round(sl_acc_pct - blind_acc_pct, 4)
    blind_mean_align = round(float(np.mean(blind_aligns)), 6)
    sl_mean_align = round(float(np.mean(sl_aligns)), 6)

    # Published Ch20 §20.2.2 AnchorSpeech benchmark anchor (arXiv:2609.05592): 7.8% -> 73.0% (+65.2 pp)
    anchor_without_pct = 7.8
    anchor_with_pct = 73.0
    anchor_gain_pp = round(anchor_with_pct - anchor_without_pct, 4)

    _emit_trace(
        trace,
        lang,
        [
            ("20 条打断轨迹续答准确率 (盲写 vs Self-Listening)", "20-traj continuation accuracy (blind vs Self-Listening)", (blind_acc_pct, sl_acc_pct), "%"),
            ("截断位置词边界对齐度 (盲写 vs Self-Listening)", "Truncation boundary alignment (blind vs Self-Listening)", (blind_mean_align, sl_mean_align), ""),
            ("AnchorSpeech 论文锚点 (7.8% -> 73.0%, +65.2 pp)", "AnchorSpeech paper anchor (7.8% -> 73.0%, +65.2 pp)", (anchor_without_pct, anchor_with_pct, anchor_gain_pp), "%/pp"),
        ],
    )
    return {
        "n_trajectories": n_traj,
        "blind_continuation_acc_pct": blind_acc_pct,
        "self_listening_continuation_acc_pct": sl_acc_pct,
        "sim_continuation_gain_pp": sim_gain_pp,
        "blind_mean_truncation_alignment": blind_mean_align,
        "self_listening_mean_truncation_alignment": sl_mean_align,
        "blind_mean_phantom_words": round(float(np.mean(blind_phantom_words)), 4),
        "self_listening_mean_phantom_words": round(float(np.mean(sl_phantom_words)), 4),
        "anchorspeech_without_pct": anchor_without_pct,
        "anchorspeech_with_pct": anchor_with_pct,
        "anchorspeech_gain_pp": anchor_gain_pp,
        "self_listening_improves_continuation": bool(
            sl_acc_pct > blind_acc_pct and sl_mean_align > blind_mean_align
        ),
    }


def _run_v3_e20_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E20-11: Speculative Listening silence-window prefill speedup & compute savings."""
    # User speaks 1.8 s, pauses 0.2 s (VAD confirm); speculative listening runs prefill during pause
    vad_confirm_ms = 200.0
    prefill_ms = 140.0
    first_decode_ms = 40.0
    baseline_ttfa_ms = vad_confirm_ms + prefill_ms + first_decode_ms  # 380 ms
    # Speculative listening overlaps prefill with VAD confirm window (hit rate = 0.80)
    spec_hit_ttfa_ms = max(vad_confirm_ms, prefill_ms) + first_decode_ms  # 240 ms
    hit_rate = 0.80
    expected_ttfa_ms = hit_rate * spec_hit_ttfa_ms + (1.0 - hit_rate) * baseline_ttfa_ms
    latency_saved_on_hit_ms = baseline_ttfa_ms - spec_hit_ttfa_ms

    _emit_trace(
        trace,
        lang,
        [
            ("串行基线 TTFA (200+140+40 = 380 ms)", "Serial baseline TTFA (200+140+40 = 380 ms)", baseline_ttfa_ms, "ms"),
            ("投机聆听命中 TTFA (= 240 ms, 省 140 ms)", "Speculative hit TTFA (= 240 ms, saves 140 ms)", spec_hit_ttfa_ms, "ms"),
            ("80% 命中率下期望 TTFA (= 268 ms)", "Expected TTFA at 80% hit rate (= 268 ms)", round(expected_ttfa_ms, 4), "ms"),
        ],
    )
    return {
        "baseline_ttfa_ms": baseline_ttfa_ms,
        "speculative_hit_ttfa_ms": spec_hit_ttfa_ms,
        "latency_saved_on_hit_ms": latency_saved_on_hit_ms,
        "hit_rate": hit_rate,
        "expected_ttfa_ms": round(expected_ttfa_ms, 4),
        "ttfa_speedup_on_hit": round(baseline_ttfa_ms / spec_hit_ttfa_ms, 4),
    }


# ===========================================================================
# Ch21: Voice Agent Constrained JSON & Epoch Queue Flushing (G29) (2)
# ===========================================================================


def _run_v3_e21_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E21-11: xgrammar CI/CD dual-set FSM bitmasking for 100%-valid tool JSON."""
    demo = g29.run_demo()["constrained_json"]

    _emit_trace(
        trace,
        lang,
        [
            ("对抗偏置下受限解码 JSON 合法率 (= 1.0)", "Constrained JSON validity under adversarial bias (= 1.0)", demo["valid_rate"], ""),
            ("在线 CD 词表动态校验平均占比", "Mean online CD token check fraction", round(float(demo["mean_online_cd_fraction"]), 4), ""),
        ],
    )
    return {
        "n_rollouts": int(demo["n_rollouts"]),
        "valid_json_count": int(demo["valid_json_count"]),
        "valid_rate": float(demo["valid_rate"]),
        "mean_online_cd_fraction": round(float(demo["mean_online_cd_fraction"]), 6),
        "online_cd_under_10pct": float(demo["mean_online_cd_fraction"]) < 0.10,
    }


def _run_v3_e21_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E21-12: 6-queue epoch generation flushing (100% stale drop) & played_ms truncation."""
    # Simulate 6 Voice Agent pipeline queues carrying packets tagged with epoch generation
    active_epoch = 2
    queues = {
        "q_asr": [1, 1, 2],
        "q_llm": [1, 2, 2],
        "q_tool": [1],
        "q_tts": [1, 1, 2],
        "q_vocoder": [1, 2],
        "q_playout": [1, 1, 2],
    }
    stale_before = sum(1 for pkts in queues.values() for ep in pkts if ep < active_epoch)
    flushed_queues = {
        q_name: [ep for ep in pkts if ep >= active_epoch]
        for q_name, pkts in queues.items()
    }
    stale_leaked = sum(1 for pkts in flushed_queues.values() for ep in pkts if ep < active_epoch)
    stale_total = stale_before - stale_leaked
    kept_total = sum(len(pkts) for pkts in flushed_queues.values())
    stale_drop_rate = stale_total / stale_before if stale_before > 0 else 0.0

    trunc = g29.run_demo()["played_ms_truncation"]

    _emit_trace(
        trace,
        lang,
        [
            ("6 队列过期 gen=1 包总数与丢弃率 (= 100%)", "6-queue stale gen=1 packets & drop rate (= 100%)", (stale_total, stale_drop_rate), ""),
            ("新代次 gen=2 保留包数", "Active gen=2 packets retained", kept_total, ""),
            ("played_ms=520ms (theta_cov=0.5) 保留词序列", "Retained words at played_ms=520ms (theta_cov=0.5)", trunc["at_520ms_kept"], ""),
        ],
    )
    return {
        "queue_count": len(queues),
        "active_epoch": active_epoch,
        "stale_gen1_dropped": stale_total,
        "stale_gen1_leaked": stale_leaked,
        "stale_drop_rate": stale_drop_rate,
        "active_gen2_kept": kept_total,
        "played_520ms_kept_words": list(trunc["at_520ms_kept"]),
        "played_520ms_dropped_words": list(trunc["at_520ms_dropped"]),
    }


# ===========================================================================
# Ch22: Serving Kernels — FlashAttention, Paged/DeltaNet Rollback & SpecDec (2)
# ===========================================================================


def _run_v3_e22_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E22-11: FlashAttention Safe Online Softmax (integer anchor 30.0 & 0 NaN on -inf row)."""
    demo = g30.run_demo()
    mm = demo["mental_math_30"]
    fve = demo["flash_vs_exact"]

    _emit_trace(
        trace,
        lang,
        [
            ("Online Softmax 纯整数心算锚点 (= 30.0)", "Online Softmax integer mental-math anchor (= 30.0)", mm["output"], ""),
            ("分块 FlashAttn vs 全量精确注意力最大误差", "Tiled FlashAttn vs exact attention max err", fve["max_abs_diff"], ""),
            ("全 -inf 掩码行 NaN 计数 (= 0)", "All -inf masked row NaN count (= 0)", fve["nan_count"], ""),
        ],
    )
    return {
        "mental_math_output": float(mm["output"]),
        "mental_math_abs_err": float(mm["abs_err"]),
        "flash_vs_exact_max_diff": float(fve["max_abs_diff"]),
        "flash_exact_parity": float(fve["max_abs_diff"]) < 1e-12,
        "all_inf_row_nan_count": int(fve["nan_count"]),
        "all_inf_row_norm": float(fve["all_inf_row_norm"]),
    }


def _run_v3_e22_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E22-12: Paged/Prefix KV, DeltaNet 8-snapshot rollback (3.00 GiB) & SpecDec exact marginal."""
    d31 = g31.run_demo()
    d32 = g32.run_demo()
    pc = d31["prefix_cache"]
    rb = d31["deltanet_rollback"]
    bl = d31["deltanet_byte_ledger"]
    sd = d32["vocab3_worked_example"]

    _emit_trace(
        trace,
        lang,
        [
            ("DeltaNet 8 快照显存 (96 MiB/路 x 32 路 = 3.00 GiB)", "DeltaNet 8-snapshot VRAM (96 MiB/sess x 32 = 3.00 GiB)", (bl["mib_per_session"], bl["total_gib_32_sessions"]), "MiB/GiB"),
            ("DeltaNet 回滚重放 vs 干净参考最大误差", "DeltaNet rollback replay vs clean max err", rb["state_max_err"], ""),
            ("投机解码接受率 alpha_bar = 0.7 & 边缘还原误差 0.0", "SpecDec accept rate = 0.7 & marginal err = 0.0", (sd["accept_rate"], sd["max_abs_err_vs_p"]), ""),
        ],
    )
    return {
        "prefix_cache_zero_leak": bool(pc["zero_leak_after_release"]),
        "deltanet_per_session_mib": float(bl["mib_per_session"]),
        "deltanet_32_sessions_gib": float(bl["total_gib_32_sessions"]),
        "deltanet_rollback_max_err": float(rb["state_max_err"]),
        "deltanet_rollback_exact": float(rb["state_max_err"]) < 1e-12,
        "specdec_accept_rate": round(float(sd["accept_rate"]), 12),
        "specdec_marginal_err_vs_p": float(sd["max_abs_err_vs_p"]),
        "mtp_gamma4_expected_tokens": round(float(d32["mtp_gamma4_expected_tokens"]), 6),
    }


# ===========================================================================
# ChapterCLI registry builder (14 specs)
# ===========================================================================


def build_cli() -> ChapterCLI:
    specs: tuple[ExerciseSpec, ...] = (
        # Ch17 (2): V3-E17-11..12
        ExerciseSpec(
            id="V3-E17-11",
            tier=3,
            title_zh="VQ-STE、EMA 死码复活、FSQ 双射编码与 Mimi/MOSS 码率",
            title_en="VQ-STE, EMA Dead-Code Revival, FSQ Bijection & Codec Bitrate",
            equations=("Eq. 17-1", "Eq. 17-2"),
            epistemic="exact",
            fn=_run_v3_e17_11,
            summary_zh="核验 FSQ L=[5,3], q=[1,0] -> ID=10、4x4 偶电平双射、EMA 死码复活与 Mimi/MOSS 码率。",
            summary_en="Verifies FSQ L=[5,3], q=[1,0] -> ID=10, even 4x4 bijection, EMA revival, and Mimi/MOSS bitrates.",
            section="§17.1",
            kernel="codes/kernels/g24_vq_ste_ema_fsq.py",
        ),
        ExerciseSpec(
            id="V3-E17-12",
            tier=3,
            title_zh="Griffin-Lim / FGLA 相位恢复 (3-4-5 锚点与双音收敛)",
            title_en="Griffin-Lim & FGLA Phase Recovery (3-4-5 Anchor & Dual-Tone)",
            equations=("Eq. 17-3",),
            epistemic="exact",
            fn=_run_v3_e17_12,
            summary_zh="复现 3-4-5 心算幅度投影 (1.5+2j -> 3+4j) 及双音 16 kHz 上 FGLA 谱收敛优于 GLA。",
            summary_en="Reproduces 3-4-5 magnitude projection (1.5+2j -> 3+4j) and shows FGLA beats GLA on 16 kHz dual-tone.",
            section="§17.2",
            kernel="codes/kernels/g25_griffin_lim_phase.py",
        ),
        # Ch18 (3): V3-E18-10..12
        ExerciseSpec(
            id="V3-E18-10",
            tier=3,
            title_zh="WebRTC AEC3 PBFDAF Overlap-Save 与 Geigel DTD 双讲锁权",
            title_en="WebRTC AEC3 PBFDAF Overlap-Save & Geigel Double-Talk Freeze",
            equations=("Eq. 18-1", "Eq. 18-2"),
            epistemic="exact",
            fn=_run_v3_e18_10,
            summary_zh="验证 2B Overlap-Save 线性卷积误差 <1e-12 及双讲期 Geigel DTD 防止权重发散。",
            summary_en="Verifies 2B Overlap-Save linear convolution parity (<1e-12) and Geigel DTD preventing double-talk divergence.",
            section="§18.1",
            kernel="codes/kernels/g26_pbfdaf_aec_dtd.py",
        ),
        ExerciseSpec(
            id="V3-E18-11",
            tier=3,
            title_zh="VAP 256 态未来 2s 活度投影与净换轮概率边际化",
            title_en="VAP 256-State 2s Future Activity Projection & Turn-Shift Marginal",
            equations=("Eq. 18-3",),
            epistemic="exact",
            fn=_run_v3_e18_11,
            summary_zh="复现 4 态 p_shift=0.875 及 256 态下附和保持低概率 vs 真实换轮显著跃升。",
            summary_en="Reproduces 4-state p_shift=0.875 and contrasts low backchannel vs high true turn-shift probability in 256 states.",
            section="§18.2",
            kernel="codes/kernels/g27_vap_turn_projection.py",
        ),
        ExerciseSpec(
            id="V3-E18-12",
            tier=4,
            title_zh="WebRTC UDP vs TCP 600 ms 队头阻塞长尾延迟与抖动缓冲预算",
            title_en="WebRTC UDP vs TCP 600 ms HOL Tail Latency & Jitter-Buffer Budget",
            equations=("Eq. 18-4",),
            epistemic="exact",
            fn=_run_v3_e18_12,
            summary_zh="量化 TCP 丢包重传 600 ms 队头阻塞违约全双工 SLA 与 UDP+40 ms 抖动缓冲达标。",
            summary_en="Quantifies 600 ms TCP HOL stall breaching duplex SLA vs UDP + 40 ms jitter buffer staying under 200 ms.",
            section="§18.3",
            kernel="vol3_v3_exercises",
        ),
        # Ch19 (2): V3-E19-10..11
        ExerciseSpec(
            id="V3-E19-10",
            tier=3,
            title_zh="Moshi 80 ms 17 路正交嵌入相加与 3 拍延迟对齐 (160 ms)",
            title_en="Moshi 80 ms 17-Stream Orthogonal Sum & Delay Alignment (160 ms)",
            equations=("Eq. 19-1", "Eq. 19-2"),
            epistemic="exact",
            fn=_run_v3_e19_10,
            summary_zh="核验 Q=4, delta_a=1 首帧就绪 160 ms、17 路正交零串扰及跳过用户侧省 50% Depth 步。",
            summary_en="Verifies Q=4, delta_a=1 160 ms first-frame readiness, 17-stream orthogonality, and 50% Depth savings.",
            section="§19.1",
            kernel="codes/kernels/g28_moshi_dual_stream_step.py",
        ),
        ExerciseSpec(
            id="V3-E19-11",
            tier=4,
            title_zh="1 Hz TDM 交替双工 vs 12.5 Hz 并行双流打断响应预算对比",
            title_en="1 Hz TDM Alternating vs 12.5 Hz Parallel Dual-Stream Barge-In Budget",
            equations=("Eq. 19-3",),
            epistemic="exact",
            fn=_run_v3_e19_11,
            summary_zh="对比 1 Hz TDM 最坏 1000 ms 打断等待与并行双流 160 ms 响应 (6.25x 加速)。",
            summary_en="Compares 1000 ms worst-case 1 Hz TDM barge-in wait vs 160 ms parallel dual-stream response (6.25x faster).",
            section="§19.2",
            kernel="codes/kernels/g28_moshi_dual_stream_step.py",
        ),
        # Ch20 (3): V3-E20-09..11
        ExerciseSpec(
            id="V3-E20-09",
            tier=3,
            title_zh="DuplexSLA 160 ms 三通道端到端延迟预算分解",
            title_en="DuplexSLA 160 ms Three-Channel End-to-End Latency Budget",
            equations=("Eq. 20-1",),
            epistemic="exact",
            fn=_run_v3_e20_09,
            summary_zh="分解编码 (35 ms) + 推理 (80 ms) + 声码 (32 ms) = 147 ms (+13 ms 余量) 及超载违约检测。",
            summary_en="Decomposes encode (35 ms) + model (80 ms) + vocoder (32 ms) = 147 ms (+13 ms headroom) vs overloaded breach.",
            section="§20.1",
            kernel="vol3_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E20-10",
            tier=3,
            title_zh="Self-Listening 回放因果历史与 AnchorSpeech 打断续答校验（7.8% → 73.0%）",
            title_en="Self-Listening Playback-Causal History & AnchorSpeech Continuation (7.8% -> 73.0%)",
            equations=("Eq. 20-2",),
            epistemic="exact",
            fn=_run_v3_e20_10,
            summary_zh="基于 20 条真实 played_ms 截断轨迹对比无自监听盲答与 Self-Listening 实播回注的上下文承接率与截断对齐度，并锚定 AnchorSpeech 7.8% → 73.0%（+65.2 pp）。",
            summary_en="Simulates 20 played_ms barge-in trajectories comparing blind generation history vs Self-Listening playback feedback on continuation accuracy and truncation alignment, anchored to AnchorSpeech 7.8% -> 73.0% (+65.2 pp).",
            section="§20.2",
            kernel="vol3_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E20-11",
            tier=4,
            title_zh="Speculative Listening 静音期投机预解码 TTFA 加速算账",
            title_en="Speculative Listening Silence-Window Prefill TTFA Speedup Ledger",
            equations=("Eq. 20-3",),
            epistemic="exact",
            fn=_run_v3_e20_11,
            summary_zh="核算 VAD 确认窗内重叠 Prefill 使命中 TTFA 从 380 ms 降至 240 ms（80% 命中期望 268 ms）。",
            summary_en="Computes TTFA drop from 380 ms to 240 ms on hit (268 ms expected at 80% hit rate) via speculative prefill.",
            section="§20.3",
            kernel="vol3_v3_exercises",
        ),
        # Ch21 (2): V3-E21-11..12
        ExerciseSpec(
            id="V3-E21-11",
            tier=3,
            title_zh="xgrammar CI/CD 双集合 FSM 位掩码受限 JSON 生成",
            title_en="xgrammar CI/CD Dual-Set FSM Bitmasking for Constrained JSON",
            equations=("Eq. 21-1",),
            epistemic="exact",
            fn=_run_v3_e21_11,
            summary_zh="验证对抗偏置下 100% 合法 JSON 生成且在线 CD 动态校验词表占比 < 10%。",
            summary_en="Verifies 100% valid JSON generation under adversarial bias with < 10% online CD vocabulary checking.",
            section="§21.1",
            kernel="codes/kernels/g29_xgrammar_fsm_mask.py",
        ),
        ExerciseSpec(
            id="V3-E21-12",
            tier=4,
            title_zh="Voice Agent 6 队列 epoch 冲刷与 played_ms 上下文截断",
            title_en="Voice Agent 6-Queue Epoch Flushing & played_ms Context Truncation",
            equations=("Eq. 21-2",),
            epistemic="exact",
            fn=_run_v3_e21_12,
            summary_zh="验证 6 队列过期 gen=1 包 100% 丢弃及 played_ms=520 ms 按 theta_cov=0.5 精确截断词序列。",
            summary_en="Verifies 100% drop of stale gen=1 packets across 6 queues and exact played_ms=520 ms truncation at theta_cov=0.5.",
            section="§21.2",
            kernel="codes/kernels/g29_xgrammar_fsm_mask.py",
        ),
        # Ch22 (2): V3-E22-11..12
        ExerciseSpec(
            id="V3-E22-11",
            tier=3,
            title_zh="FlashAttention Safe Online Softmax (纯整数 30.0 与全 -inf 零 NaN)",
            title_en="FlashAttention Safe Online Softmax (Exact 30.0 & Zero NaN)",
            equations=("Eq. 22-1", "Eq. 22-2"),
            epistemic="exact",
            fn=_run_v3_e22_11,
            summary_zh="复现纯整数心算锚点 30.0、分块 FlashAttn 相对精确注意力误差 <1e-12 与全 -inf 行 0 NaN。",
            summary_en="Reproduces integer anchor 30.0, tiled FlashAttn parity (<1e-12), and zero NaNs on all -inf masked rows.",
            section="§22.1",
            kernel="codes/kernels/g30_flash_online_softmax.py",
        ),
        ExerciseSpec(
            id="V3-E22-12",
            tier=4,
            title_zh="Paged/Prefix KV、DeltaNet 8 快照回滚 (3.00 GiB) 与投机解码无损边缘",
            title_en="Paged/Prefix KV, DeltaNet 8-Snapshot Rollback & Exact SpecDec",
            equations=("Eq. 22-3", "Eq. 22-4"),
            epistemic="exact",
            fn=_run_v3_e22_12,
            summary_zh="联合验证 Prefix KV 零泄漏、DeltaNet 96 MiB x 32 = 3.00 GiB 无损回滚及投机解码 alpha_bar=0.7 精确边缘。",
            summary_en="Jointly verifies zero-leak Prefix KV, 3.00 GiB DeltaNet lossless rollback, and exact SpecDec marginal at alpha_bar=0.7.",
            section="§22.2",
            kernel="codes/kernels/g31_paged_prefix_async_prefill.py",
        ),
    )
    return ChapterCLI(
        chapter_id="vol3_v3",
        title_zh="第三卷 v3.0 隔离高速习题集（Ch17–Ch22，14 题）",
        title_en="Volume 3 v3.0 Isolated Fast Exercise Suite (Ch17-Ch22, 14 Exercises)",
        specs=specs,
    )


CLI = build_cli()

if __name__ == "__main__":
    CLI.run()
