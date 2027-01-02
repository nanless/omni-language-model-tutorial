"""Isolated v3.0 fast exercise suite for Volume 1 (Ch02-Ch09, 41 exercises).

All exercise IDs use the unique ``V3-`` prefix and reuse isolated pure-NumPy
teaching kernels under ``codes/kernels/g01..g17`` plus deterministic repository
specimens under ``assets/configs/specimens/``. Zero GPU, zero network, pure
Python stdlib + NumPy.

Run from repository root:
    .venv/bin/python -m codes.kernels.exercises.vol1_v3_exercises --list
    .venv/bin/python -m codes.kernels.exercises.vol1_v3_exercises --exercise V3-E02-09 --trace
    .venv/bin/python -m codes.kernels.exercises.vol1_v3_exercises --lang en --json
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
    g01_stft_cola_ola as g01,
    g02_mel_filterbank_diag as g02,
    g03_sro_clock_drift as g03,
    g04_pitch_yin_cmndf as g04,
    g05_cepstrum_lpc_mfcc as g05,
    g06_spectral_wiener_se as g06,
    g07_vad_schmitt_fsm as g07,
    g08_cache_aware_chunk_attn as g08,
    g09_ctc_forward_backward as g09,
    g10_ctc_prefix_beam as g10,
    g11_shallow_fusion_ilme as g11,
    g12_pruned_rnnt_tdt as g12,
    g13_whisper_seek_window as g13,
    g14_tcpgen_trie_bias as g14,
    g15_ctc_viterbi_forced_align as g15,
    g16_speaker_aam_asnorm_eer as g16,
    g17_powerset_diar_cpwer_der as g17,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SPECIMEN_DIR = _REPO_ROOT / "assets" / "configs" / "specimens"


@lru_cache(maxsize=32)
def _load_json_specimen(filename: str) -> dict[str, Any]:
    return json.loads((_SPECIMEN_DIR / filename).read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _load_text_specimen(filename: str) -> str:
    return (_SPECIMEN_DIR / filename).read_text(encoding="utf-8")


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
# Ch02: Audio Front-End, Containers, SRO, STFT-COLA, 128-Mel, YIN & LPC (6)
# ===========================================================================


def _run_v3_e02_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E02-07: WAV/RIFF 44-byte PCM container ledger & bit-rate accounting."""
    header_bytes = 44
    sr_asr, bits_asr, ch_asr = 16000, 16, 1
    sr_studio, bits_studio, ch_studio = 48000, 24, 2
    dur_s = 10.0

    bps_asr = sr_asr * bits_asr * ch_asr
    bps_studio = sr_studio * bits_studio * ch_studio
    payload_asr = int(sr_asr * (bits_asr // 8) * ch_asr * dur_s)
    payload_studio = int(sr_studio * (bits_studio // 8) * ch_studio * dur_s)
    total_asr = header_bytes + payload_asr
    total_studio = header_bytes + payload_studio
    ratio_studio_to_asr = bps_studio / bps_asr
    header_overhead_pct_asr = 100.0 * header_bytes / total_asr

    _emit_trace(
        trace,
        lang,
        [
            ("16kHz/16bit 单声道 PCM 比特率", "16kHz/16-bit mono PCM bitrate", bps_asr, "bps"),
            ("48kHz/24bit 立体声 PCM 比特率", "48kHz/24-bit stereo PCM bitrate", bps_studio, "bps"),
            ("10 秒 16kHz WAV 总字节数（含 44B 头）", "10 s 16kHz WAV total bytes (incl. 44B header)", total_asr, "B"),
            ("演播室 vs ASR 码率倍率", "Studio vs ASR bitrate ratio", ratio_studio_to_asr, "x"),
        ],
    )
    return {
        "riff_header_bytes": header_bytes,
        "asr_16k_mono_bps": bps_asr,
        "studio_48k_stereo_bps": bps_studio,
        "asr_10s_total_bytes": total_asr,
        "studio_10s_total_bytes": total_studio,
        "studio_to_asr_ratio": round(ratio_studio_to_asr, 4),
        "header_overhead_pct_10s": round(header_overhead_pct_asr, 6),
    }


def _run_v3_e02_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E02-08: Opus vs MP3 frame encapsulation and algorithmic lookahead ledger."""
    opus_frame_ms = 20.0
    opus_lookahead_ms = 2.5
    opus_algo_delay_ms = opus_frame_ms + opus_lookahead_ms

    mp3_samples_per_frame = 1152
    mp3_sr = 44100.0
    mp3_frame_ms = 1000.0 * mp3_samples_per_frame / mp3_sr
    mp3_encoder_delay_samples = 576
    mp3_encoder_delay_ms = 1000.0 * mp3_encoder_delay_samples / mp3_sr
    mp3_min_algo_delay_ms = mp3_frame_ms + mp3_encoder_delay_ms
    delay_ratio = mp3_min_algo_delay_ms / opus_algo_delay_ms

    _emit_trace(
        trace,
        lang,
        [
            ("Opus 20ms 帧 + 2.5ms 前瞻算法延迟", "Opus 20 ms frame + 2.5 ms lookahead delay", opus_algo_delay_ms, "ms"),
            ("MP3 Layer-III 单帧时长 (1152/44100)", "MP3 Layer-III frame duration (1152/44100)", round(mp3_frame_ms, 4), "ms"),
            ("MP3 最小编码算法延迟 (含 576 样点 MDCT 延迟)", "MP3 min algorithmic delay (incl. 576-sample MDCT)", round(mp3_min_algo_delay_ms, 4), "ms"),
            ("MP3 相对 Opus 延迟倍率", "MP3 vs Opus delay ratio", round(delay_ratio, 4), "x"),
        ],
    )
    return {
        "opus_frame_ms": opus_frame_ms,
        "opus_lookahead_ms": opus_lookahead_ms,
        "opus_algo_delay_ms": opus_algo_delay_ms,
        "mp3_frame_ms": round(mp3_frame_ms, 4),
        "mp3_encoder_delay_ms": round(mp3_encoder_delay_ms, 4),
        "mp3_min_algo_delay_ms": round(mp3_min_algo_delay_ms, 4),
        "mp3_to_opus_delay_ratio": round(delay_ratio, 4),
        "opus_under_25ms_budget": opus_algo_delay_ms < 25.0,
    }


def _run_v3_e02_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E02-09: Dual-crystal SRO clock drift (48003 vs 48000 Hz) and ASRC ERLE recovery."""
    res = g03.run_demo()
    aec_filter_taps = 128
    exceeds_aec_filter = bool(res["drift_taps_3min_16k"] > aec_filter_taps)

    _emit_trace(
        trace,
        lang,
        [
            ("采样率偏移 SRO", "Sample-rate offset (SRO)", res["sro_ppm"], "ppm"),
            ("3 分钟 48 kHz 累计漂移样点", "3-min cumulative drift at 48 kHz", res["drift_samples_3min_48k"], "samples"),
            ("16 kHz AEC 等价抽头偏移 (>128 失锁)", "Equivalent 16 kHz AEC tap drift (>128 unlocks)", res["drift_taps_3min_16k"], "taps"),
            ("线性 ASRC 补偿后 ERLE 恢复增益", "ERLE recovery gain after linear ASRC", res["erle_gain_db"], "dB"),
        ],
    )
    return {
        "sro_ppm": float(res["sro_ppm"]),
        "drift_samples_3min_48k": float(res["drift_samples_3min_48k"]),
        "drift_ms_3min": float(res["drift_ms_3min"]),
        "drift_taps_3min_16k": float(res["drift_taps_3min_16k"]),
        "aec_filter_taps": aec_filter_taps,
        "exceeds_aec_filter": exceeds_aec_filter,
        "erle_uncompensated_db": float(res["erle_uncompensated_db"]),
        "erle_asrc_compensated_db": float(res["erle_asrc_compensated_db"]),
        "erle_gain_db": float(res["erle_gain_db"]),
    }


def _run_v3_e02_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E02-10: STFT/ISTFT and periodic vs symmetric Hann squared-COLA verification."""
    c_p4_h1 = g01.cola_envelope(win_length=4, hop_length=1, n_frames=12, periodic=True, power=2)
    c_p4_h2 = g01.cola_envelope(win_length=4, hop_length=2, n_frames=12, periodic=True, power=2)
    c_s16_h4 = g01.cola_envelope(win_length=16, hop_length=4, n_frames=12, periodic=False, power=2)
    c_p16_h4 = g01.cola_envelope(win_length=16, hop_length=4, n_frames=12, periodic=True, power=2)

    n = np.arange(512, dtype=np.float64)
    sig = 0.6 * np.sin(2.0 * np.pi * 440.0 * n / 16000.0) + 0.3 * np.cos(2.0 * np.pi * 1200.0 * n / 16000.0)
    spec = g01.stft(sig, n_fft=128, hop_length=32, win_length=128, periodic=True, center=True)
    recon = g01.istft(spec, hop_length=32, win_length=128, length=len(sig), periodic=True, center=True)
    recon_max_err = float(np.max(np.abs(sig - recon)))

    _emit_trace(
        trace,
        lang,
        [
            ("N=4, H=1 周期 Hann 平方和均值", "N=4, H=1 periodic Hann squared sum mean", round(float(c_p4_h1["steady_mean"]), 6), ""),
            ("N=4, H=2 周期 Hann 平方波纹 (非 COLA)", "N=4, H=2 periodic Hann squared ripple (non-COLA)", round(float(c_p4_h2["ripple"]), 6), ""),
            ("N=16, H=4 对称 Hann 平方波纹 (>0 失真)", "N=16, H=4 symmetric Hann squared ripple (>0)", round(float(c_s16_h4["ripple"]), 6), ""),
            ("512 点 STFT/ISTFT 完美重建最大误差", "512-sample STFT/ISTFT max reconstruction error", recon_max_err, ""),
        ],
    )
    return {
        "n4_h1_periodic_sq_mean": round(float(c_p4_h1["steady_mean"]), 12),
        "n4_h1_periodic_sq_is_cola": bool(c_p4_h1["is_cola"]),
        "n4_h2_periodic_sq_ripple": round(float(c_p4_h2["ripple"]), 12),
        "n4_h2_periodic_sq_is_cola": bool(c_p4_h2["is_cola"]),
        "n16_h4_symmetric_sq_ripple": round(float(c_s16_h4["ripple"]), 12),
        "n16_h4_periodic_sq_ripple": round(float(c_p16_h4["ripple"]), 12),
        "stft_istft_max_abs_err": recon_max_err,
    }


def _run_v3_e02_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E02-11: 128-Mel HTK vs Slaney dead-bands and G.711 >3400 Hz high-frequency single-ended cutoff loss."""
    htk_diag = g02.diagnose_mel_filterbank(16000, 400, 128, scale="htk", norm=None)
    slaney_diag = g02.diagnose_mel_filterbank(16000, 400, 128, scale="slaney", norm="slaney")

    # G.711 >3400 Hz high-frequency single-ended cutoff against 80-Mel filterbank at 16 kHz (f_max=8000 Hz)
    g711_cutoff_hz = 3400.0
    centers_slaney = g02.mel_to_hz(
        np.linspace(float(g02.hz_to_mel(0.0, scale="slaney")), float(g02.hz_to_mel(8000.0, scale="slaney")), 82)[1:-1],
        scale="slaney",
    )
    centers_htk = g02.mel_to_hz(
        np.linspace(float(g02.hz_to_mel(0.0, scale="htk")), float(g02.hz_to_mel(8000.0, scale="htk")), 82)[1:-1],
        scale="htk",
    )
    lost_slaney = int(np.sum(centers_slaney > g711_cutoff_hz))
    lost_htk = int(np.sum(centers_htk > g711_cutoff_hz))

    _emit_trace(
        trace,
        lang,
        [
            ("16k/400 128-Mel HTK 死带索引", "16k/400 128-Mel HTK dead-band indices", htk_diag["dead_band_indices"], ""),
            ("16k/400 128-Mel Slaney 死带数", "16k/400 128-Mel Slaney dead-band count", slaney_diag["dead_band_count"], ""),
            ("G.711 高频 >3400 Hz 单端截断丢失 Slaney 80-Mel 比例", "G.711 >3400 Hz high-freq single-ended cutoff lost Slaney 80-Mel pct", round(100.0 * lost_slaney / 80.0, 2), "%"),
            ("G.711 高频 >3400 Hz 单端截断丢失 HTK 80-Mel 比例", "G.711 >3400 Hz high-freq single-ended cutoff lost HTK 80-Mel pct", round(100.0 * lost_htk / 80.0, 2), "%"),
        ],
    )
    return {
        "htk_400_dead_band_count": int(htk_diag["dead_band_count"]),
        "htk_400_dead_band_indices": list(htk_diag["dead_band_indices"]),
        "slaney_400_dead_band_count": int(slaney_diag["dead_band_count"]),
        "htk_area_tilt_db": round(float(htk_diag["area_tilt_octile_db"]), 4),
        "g711_lost_slaney_80mel": lost_slaney,
        "g711_lost_slaney_pct": round(100.0 * lost_slaney / 80.0, 2),
        "g711_lost_htk_80mel": lost_htk,
        "g711_lost_htk_pct": round(100.0 * lost_htk / 80.0, 2),
    }


def _run_v3_e02_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E02-12: YIN CMNDF pitch estimation, AR(1) Levinson-Durbin LPC & orthogonal DCT-II."""
    yin_res = g04.run_demo()
    r = np.array([4.0, 2.0], dtype=np.float64)
    a, k, e1 = g05.levinson_durbin(r, order=1)
    dct_mat = g05.ortho_dct2_matrix(13, 13)
    dct_err = float(np.max(np.abs(dct_mat @ dct_mat.T - np.eye(13))))

    _emit_trace(
        trace,
        lang,
        [
            ("YIN 125 Hz 基频估计误差", "YIN 125 Hz pitch estimation abs error", yin_res["est_125hz_abs_err_hz"], "Hz"),
            ("1 阶 AR Levinson-Durbin 系数 a1", "AR(1) Levinson-Durbin coefficient a1", round(float(a[1]), 6), ""),
            ("1 阶预测残差能量 E1", "Order-1 prediction residual energy E1", round(float(e1), 6), ""),
            ("正交 DCT-II 矩阵 D D^T - I 最大误差", "Orthogonal DCT-II max ||D D^T - I||", dct_err, ""),
        ],
    )
    return {
        "yin_square_p4_cmndf_at_4": float(yin_res["square_p4_cmndf_at_4"]),
        "yin_est_125hz_f0": float(yin_res["est_125hz_f0"]),
        "yin_est_125hz_abs_err_hz": float(yin_res["est_125hz_abs_err_hz"]),
        "lpc_ar1_a1": round(float(a[1]), 12),
        "lpc_ar1_k1": round(float(k[0]), 12),
        "lpc_ar1_E1": round(float(e1), 12),
        "dct_ortho_max_err": dct_err,
    }


# ===========================================================================
# Ch03: Capture Gating, Pre-Roll, Wiener SE, Schmitt VAD, AEC, KWS (6)
# ===========================================================================


def _run_v3_e03_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E03-07: Four-state VAD event log transition and timestamp monotonicity validator."""
    legal_edges = {
        ("SILENCE", "SILENCE"),
        ("SILENCE", "MAYBE_SPEECH"),
        ("MAYBE_SPEECH", "MAYBE_SPEECH"),
        ("MAYBE_SPEECH", "SPEECH"),
        ("MAYBE_SPEECH", "SILENCE"),
        ("SPEECH", "SPEECH"),
        ("SPEECH", "HANGOVER"),
        ("HANGOVER", "HANGOVER"),
        ("HANGOVER", "SPEECH"),
        ("HANGOVER", "SILENCE"),
    }
    valid_log = [
        (0, "SILENCE"), (20, "MAYBE_SPEECH"), (40, "SPEECH"),
        (60, "HANGOVER"), (80, "SILENCE"),
    ]
    corrupt_log = [
        (0, "SILENCE"), (20, "SPEECH"), (40, "SILENCE"), (30, "MAYBE_SPEECH"),
    ]

    def _audit_log(events: list[tuple[int, str]]) -> tuple[int, int]:
        bad_edges = 0
        non_mono = 0
        for (t0, s0), (t1, s1) in zip(events, events[1:]):
            if (s0, s1) not in legal_edges:
                bad_edges += 1
            if t1 <= t0:
                non_mono += 1
        return bad_edges, non_mono

    v_edges, v_mono = _audit_log(valid_log)
    c_edges, c_mono = _audit_log(corrupt_log)

    _emit_trace(
        trace,
        lang,
        [
            ("合法日志违例边/非单调时间数", "Valid log illegal edges / non-monotonic ts", (v_edges, v_mono), ""),
            ("篡改日志捕获违例边数", "Corrupt log illegal transitions caught", c_edges, ""),
            ("篡改日志捕获时间倒流数", "Corrupt log timestamp regressions caught", c_mono, ""),
        ],
    )
    return {
        "valid_log_passed": (v_edges == 0 and v_mono == 0),
        "valid_illegal_edges": v_edges,
        "corrupt_illegal_edges": c_edges,
        "corrupt_non_monotonic_ts": c_mono,
        "corrupt_log_rejected": (c_edges > 0 or c_mono > 0),
    }


def _run_v3_e03_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E03-08: Pre-roll ring buffer (300 ms @ 16 kHz = 4,800 samples) & onset retention."""
    sr = 16000
    frame_ms = 20.0
    preroll_ms = 300.0
    onset_trigger_delay_ms = 120.0
    preroll_samples = int(sr * preroll_ms / 1000.0)
    preroll_frames = int(preroll_ms / frame_ms)
    # Deterministic synthetic utterance with plosive onset during [0, 120 ms] and vowel [120, 420 ms]
    t = np.arange(int(sr * 0.42), dtype=np.float64) / sr
    onset_mask = t < (onset_trigger_delay_ms / 1000.0)
    sig = np.where(onset_mask, 0.45 * np.sin(2.0 * np.pi * 600.0 * t), 0.70 * np.sin(2.0 * np.pi * 240.0 * t))
    total_energy = float(np.sum(sig**2))
    no_preroll_energy = float(np.sum(sig[~onset_mask] ** 2))
    onset_loss_pct = 100.0 * (1.0 - no_preroll_energy / total_energy)

    _emit_trace(
        trace,
        lang,
        [
            ("300 ms @ 16 kHz Pre-roll 环形缓冲容量", "300 ms @ 16 kHz pre-roll ring-buffer capacity", preroll_samples, "samples"),
            ("20 ms 帧口径 Pre-roll 缓冲帧数", "Pre-roll frames at 20 ms frame hop", preroll_frames, "frames"),
            ("关闭 Pre-roll 首字 120 ms 能量丢失率", "Onset energy lost without pre-roll (120 ms delay)", round(onset_loss_pct, 2), "%"),
        ],
    )
    return {
        "sample_rate_hz": sr,
        "preroll_ms": preroll_ms,
        "preroll_samples": preroll_samples,
        "preroll_frames_20ms": preroll_frames,
        "onset_retention_with_preroll_pct": 100.0,
        "onset_energy_lost_without_preroll_pct": round(onset_loss_pct, 4),
    }


def _run_v3_e03_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E03-09: Closed-form Wiener gain G=xi/(1+xi) and spectral subtraction musical noise."""
    g_xi3 = float(g06.wiener_gain(3.0))
    g_xi1 = float(g06.wiener_gain(1.0))
    g_xi025 = float(g06.wiener_gain(0.25))
    demo = g06.run_demo()

    _emit_trace(
        trace,
        lang,
        [
            ("维纳增益 xi=3 -> G=3/4", "Wiener gain at xi=3 -> G=3/4", g_xi3, ""),
            ("维纳增益 xi=1 -> G=1/2", "Wiener gain at xi=1 -> G=1/2", g_xi1, ""),
            ("过减谱减噪声峰度 (音乐噪声)", "Oversubtraction residual kurtosis (musical noise)", demo["oversub_noise_kurtosis"], ""),
            ("维纳滤波噪声峰度 (显著更低)", "Wiener residual kurtosis (lower musical noise)", demo["wiener_noise_kurtosis"], ""),
        ],
    )
    return {
        "wiener_gain_xi3": g_xi3,
        "wiener_gain_xi1": g_xi1,
        "wiener_gain_xi025": g_xi025,
        "oversub_noise_kurtosis": float(demo["oversub_noise_kurtosis"]),
        "wiener_noise_kurtosis": float(demo["wiener_noise_kurtosis"]),
        "wiener_reduces_musical_noise": bool(demo["wiener_noise_kurtosis"] < demo["oversub_noise_kurtosis"]),
        "wiener_snr_db": float(demo["wiener_snr_db"]),
    }


def _run_v3_e03_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E03-10: Four-state Schmitt-trigger hysteresis VAD (12-frame exact interval [[2, 8]] with pad_frames=0)."""
    probs_12 = np.array([0.1, 0.2, 0.7, 0.8, 0.9, 0.4, 0.7, 0.8, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
    out_12 = g07.schmitt_vad_fsm(
        probs_12,
        theta_on=0.6,
        theta_off=0.3,
        min_speech_frames=2,
        min_silence_frames=3,
        pad_frames=0,
    )
    demo = g07.run_demo()
    # Closed interval representation for the 12-frame worked example
    raw_12 = out_12["raw_segments"]

    _emit_trace(
        trace,
        lang,
        [
            ("12 帧施密特滞回 (0.6, 0.3) 输出区间", "12-frame Schmitt (0.6, 0.3) output segment", raw_12, "frames"),
            ("32 帧标准演示单帧毛刺拒识", "32-frame demo single-frame spike rejected", demo["spike_rejected"], ""),
            ("32 帧标准演示短停顿桥接单段", "32-frame demo short-pause bridged into 1 segment", demo["pause_bridged_single_segment"], ""),
        ],
    )
    return {
        "worked_12frame_segments": raw_12,
        "worked_12frame_segment_count": len(raw_12),
        "demo_raw_segments": demo["raw_segments"],
        "demo_spike_rejected": bool(demo["spike_rejected"]),
        "demo_pause_bridged": bool(demo["pause_bridged_single_segment"]),
    }


def _run_v3_e03_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E03-11: AEC dual-path residual echo gating (ERLE < 12 dB alarm)."""
    erle_threshold_db = 12.0
    scenarios = {
        "converged_room": {"echo_in_db": 0.0, "echo_res_db": -18.5},
        "double_talk_unfrozen": {"echo_in_db": 0.0, "echo_res_db": -7.2},
        "sro_unlocked": {"echo_in_db": 0.0, "echo_res_db": -4.0},
    }
    evaluated: dict[str, dict[str, Any]] = {}
    alarm_count = 0
    for name, cfg in scenarios.items():
        erle = cfg["echo_in_db"] - cfg["echo_res_db"]
        alarm = erle < erle_threshold_db
        if alarm:
            alarm_count += 1
        # Residual echo suppression gain via Wiener prior proxy
        xi_proxy = 10.0 ** ((erle - 12.0) / 10.0)
        res_gain = float(g06.wiener_gain(xi_proxy))
        evaluated[name] = {
            "erle_db": round(erle, 2),
            "echo_gate_alarm": alarm,
            "route": "conservative_doubletalk_gate" if alarm else "wiener_residual_suppressor",
            "wiener_proxy_gain": round(res_gain, 4),
        }

    _emit_trace(
        trace,
        lang,
        [
            ("收敛房间 ERLE (直通维纳)", "Converged room ERLE (pass-through Wiener)", evaluated["converged_room"]["erle_db"], "dB"),
            ("双讲失锁 ERLE (<12 dB 触发门控)", "Double-talk ERLE (<12 dB triggers alarm)", evaluated["double_talk_unfrozen"]["erle_db"], "dB"),
            ("触发回声门控警报场景数", "Scenarios triggering echo-gate alarm", alarm_count, ""),
        ],
    )
    return {
        "erle_alarm_threshold_db": erle_threshold_db,
        "alarm_triggered_count": alarm_count,
        "scenarios": evaluated,
    }


def _run_v3_e03_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E03-12: KWS wake-word dual-threshold FRR vs FA/hour ROC operating-point sweep."""
    pos_scores = np.array([0.48, 0.62, 0.71, 0.78, 0.84, 0.88, 0.91, 0.94, 0.96, 0.98], dtype=np.float64)
    neg_scores = np.array([0.05, 0.12, 0.18, 0.25, 0.31, 0.42, 0.55, 0.68, 0.74, 0.82], dtype=np.float64)
    eval_hours = 2.0
    thresholds = (0.40, 0.65, 0.85)
    sweep: list[dict[str, Any]] = []
    for th in thresholds:
        frr = float(np.mean(pos_scores < th))
        fa_count = int(np.sum(neg_scores >= th))
        fa_per_hr = fa_count / eval_hours
        sweep.append({
            "threshold": th,
            "frr": round(frr, 4),
            "fa_count": fa_count,
            "fa_per_hour": round(fa_per_hr, 4),
        })

    _emit_trace(
        trace,
        lang,
        [
            ("低阈值 0.40 (FRR / 误唤醒次每时)", "Low threshold 0.40 (FRR / FA per hr)", (sweep[0]["frr"], sweep[0]["fa_per_hour"]), ""),
            ("平衡点 0.65 (FRR / 误唤醒次每时)", "Balanced 0.65 (FRR / FA per hr)", (sweep[1]["frr"], sweep[1]["fa_per_hour"]), ""),
            ("高阈值 0.85 (FRR / 误唤醒次每时)", "High threshold 0.85 (FRR / FA per hr)", (sweep[2]["frr"], sweep[2]["fa_per_hour"]), ""),
        ],
    )
    return {
        "eval_hours": eval_hours,
        "operating_points": sweep,
        "frr_monotone_non_decreasing": sweep[0]["frr"] <= sweep[1]["frr"] <= sweep[2]["frr"],
        "fa_monotone_non_increasing": sweep[0]["fa_per_hour"] >= sweep[1]["fa_per_hour"] >= sweep[2]["fa_per_hour"],
    }


# ===========================================================================
# Ch04: Audio Adapters, Cache-Aware FastConformer, Zipformer, AuT (4)
# ===========================================================================


def _run_v3_e04_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E04-08: Five repository audio-adapter compression factors & token-rate ledger."""
    qwen3_omni = _load_json_specimen("01_qwen3_omni_config.json")
    minicpm = _load_json_specimen("05_minicpm_o_4_5_config.json")
    voxtral_rt = _load_json_specimen("18_voxtral_mini_4b_realtime_2602_config.json")
    af3 = _load_json_specimen("10_audio_flamingo_3_config.json")
    qwen3_asr = _load_json_specimen("16_qwen3_asr_1_7b_config.json")

    # 100 Hz log-Mel input -> effective LLM audio token rates from repo configs
    entries = {
        "qwen3_omni_aut": {
            "d_audio": int(qwen3_omni["thinker_config"]["audio_config"]["d_model"]),
            "d_llm": int(qwen3_omni["thinker_config"]["audio_config"]["output_dim"]),
            "downsample_factor": 8,
            "token_hz": 12.5,
        },
        "minicpm_o_4_5": {
            "d_audio": int(minicpm["audio_config"]["d_model"]),
            "d_llm": int(minicpm["hidden_size"]),
            "downsample_factor": 2 * int(minicpm["audio_pool_step"]),
            "token_hz": 100.0 / (2 * int(minicpm["audio_pool_step"])),
        },
        "voxtral_4b_rt": {
            "d_audio": int(voxtral_rt["audio_config"]["hidden_size"]),
            "d_llm": int(voxtral_rt["hidden_size"]),
            "downsample_factor": int(voxtral_rt["audio_length_per_tok"]),
            "token_hz": 100.0 / int(voxtral_rt["audio_length_per_tok"]),
        },
        "audio_flamingo_3": {
            "d_audio": int(af3["audio_config"]["hidden_size"]),
            "d_llm": int(af3["text_config"]["hidden_size"]),
            "downsample_factor": 4,
            "token_hz": 25.0,
        },
        "qwen3_asr_1_7b": {
            "d_audio": int(qwen3_asr["thinker_config"]["audio_config"]["d_model"]),
            "d_llm": int(qwen3_asr["thinker_config"]["audio_config"]["output_dim"]),
            "downsample_factor": 8,
            "token_hz": 12.5,
        },
    }
    rates = [v["token_hz"] for v in entries.values()]

    _emit_trace(
        trace,
        lang,
        [
            ("Qwen3-Omni AuT 输出频率", "Qwen3-Omni AuT output rate", entries["qwen3_omni_aut"]["token_hz"], "Hz"),
            ("MiniCPM-o 4.5 (2x pool_step=5) 输出频率", "MiniCPM-o 4.5 (2x pool_step=5) rate", entries["minicpm_o_4_5"]["token_hz"], "Hz"),
            ("Voxtral-4B-Realtime (len_per_tok=8) 频率", "Voxtral-4B-Realtime (len_per_tok=8) rate", entries["voxtral_4b_rt"]["token_hz"], "Hz"),
            ("5 款配置最低/最高音频 token 速率", "Min / max token rate across 5 configs", (min(rates), max(rates)), "Hz"),
        ],
    )
    return {
        "adapter_count": len(entries),
        "min_token_hz": min(rates),
        "max_token_hz": max(rates),
        "adapters": entries,
    }


def _run_v3_e04_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E04-09: Cache-Aware FastConformer chunk causal mask vs ring-buffer parity."""
    rng = np.random.default_rng(42)
    T, d = 6, 8
    x = rng.normal(size=(T, d))
    params = g08._init_block_params(d_model=d, n_heads=2, conv_kernel=3, seed=42)
    mask = g08.build_chunk_causal_mask(seq_len=T, chunk_size=2, left_context=2, right_context=0)
    y_full = g08.full_sequence_chunk_block(x, params, chunk_size=2, left_context=2, right_context=0)
    y_stream, stats = g08.streaming_chunk_block(x, params, chunk_size=2, left_context=2, right_context=0)
    diff_t6 = float(np.max(np.abs(y_full - y_stream)))
    demo = g08.run_demo()

    _emit_trace(
        trace,
        lang,
        [
            ("T=6, CM=2, CL=2, CR=0 掩码允许比例", "T=6, CM=2, CL=2, CR=0 mask allowed density", round(float(np.mean(mask)), 4), ""),
            ("全序列 vs 环缓流式最大误差 (T=6)", "Full vs ring-buffer max abs diff (T=6)", diff_t6, ""),
            ("标准演示 (T=29, CR=0) 最大误差", "Demo (T=29, CR=0) max abs diff", float(demo["max_abs_diff_cr0"]), ""),
        ],
    )
    return {
        "t6_mask_density": round(float(np.mean(mask)), 6),
        "t6_max_abs_diff": diff_t6,
        "t6_exact_parity": diff_t6 < 1e-12,
        "t6_kv_ring_capacity": int(stats["kv_ring_capacity"]),
        "demo_max_abs_diff_cr0": float(demo["max_abs_diff_cr0"]),
        "demo_max_abs_diff_cr2": float(demo["max_abs_diff_cr2"]),
    }


def _run_v3_e04_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E04-10: Zipformer BiasNorm scale invariance and SwooshR non-dead negative slope."""
    def bias_norm(x: np.ndarray, b: np.ndarray, log_gamma: float = 0.0) -> np.ndarray:
        rms = float(np.sqrt(np.mean((x - b) ** 2)))
        return x * (math.exp(log_gamma) / rms)

    def swoosh_r(x: np.ndarray) -> np.ndarray:
        # Zipformer SwooshR(x) = log(1 + exp(x - 1)) - 0.08*x - 0.31326168751822286
        c0 = math.log(1.0 + math.exp(-1.0))
        return np.logaddexp(0.0, x - 1.0) - 0.08 * x - c0

    x0 = np.array([2.0, 2.0], dtype=np.float64)
    b0 = np.array([1.0, 1.0], dtype=np.float64)
    bn_out = bias_norm(x0, b0, log_gamma=0.0)
    # Scaling invariance check when x and b are co-scaled by 5x
    bn_scaled = bias_norm(5.0 * x0, 5.0 * b0, log_gamma=0.0)
    scale_err = float(np.max(np.abs(bn_out - bn_scaled)))

    sr_zero = float(swoosh_r(np.array([0.0]))[0])
    # Finite-difference asymptotic slope at x = -20
    eps = 1e-5
    neg_slope = float((swoosh_r(np.array([-20.0 + eps]))[0] - swoosh_r(np.array([-20.0 - eps]))[0]) / (2.0 * eps))

    _emit_trace(
        trace,
        lang,
        [
            ("BiasNorm([2,2], b=[1,1], gamma=0)", "BiasNorm([2,2], b=[1,1], gamma=0)", bn_out.tolist(), ""),
            ("SwooshR(0) 零点校验", "SwooshR(0) origin check", round(sr_zero, 12), ""),
            ("SwooshR'(-20) 负渐近斜率 (零死神经元)", "SwooshR'(-20) negative asymptotic slope", round(neg_slope, 6), ""),
        ],
    )
    return {
        "biasnorm_out": [round(float(v), 12) for v in bn_out],
        "biasnorm_coscale_err": scale_err,
        "swooshr_at_zero": round(sr_zero, 12),
        "swooshr_neg_asymptotic_slope": round(neg_slope, 6),
        "no_dead_neurons": neg_slope < -0.05,
    }


def _run_v3_e04_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E04-11: AuT multi-generation downsampling ladder (12.5 Hz vs 6.25 Hz) & attention savings."""
    mel_hz = 100.0
    dur_s = 30.0
    t_mel = int(mel_hz * dur_s)
    rate_qwen2 = mel_hz / 4.0      # 25.0 Hz
    rate_qwen3 = mel_hz / 8.0      # 12.5 Hz
    rate_qwen35 = mel_hz / 16.0    # 6.25 Hz

    tok_q2 = int(rate_qwen2 * dur_s)
    tok_q3 = int(rate_qwen3 * dur_s)
    tok_q35 = int(rate_qwen35 * dur_s)
    attn_ratio_q3_vs_q35 = (tok_q3 / tok_q35) ** 2
    attn_ratio_q2_vs_q35 = (tok_q2 / tok_q35) ** 2

    _emit_trace(
        trace,
        lang,
        [
            ("Qwen3 AuT (100/8) 速率与 30s token 数", "Qwen3 AuT (100/8) rate & 30s tokens", (rate_qwen3, tok_q3), "Hz/tok"),
            ("Qwen3.5 AuT (100/16) 速率与 30s token 数", "Qwen3.5 AuT (100/16) rate & 30s tokens", (rate_qwen35, tok_q35), "Hz/tok"),
            ("30s 注意力矩阵元素压缩比 (12.5 -> 6.25 Hz)", "30s attention matrix reduction (12.5 -> 6.25 Hz)", attn_ratio_q3_vs_q35, "x"),
        ],
    )
    return {
        "mel_frames_30s": t_mel,
        "qwen2_rate_hz": rate_qwen2,
        "qwen3_rate_hz": rate_qwen3,
        "qwen35_rate_hz": rate_qwen35,
        "tokens_30s_qwen3": tok_q3,
        "tokens_30s_qwen35": tok_q35,
        "attn_quad_savings_q3_to_q35": attn_ratio_q3_vs_q35,
        "attn_quad_savings_q2_to_q35": attn_ratio_q2_vs_q35,
    }


# ===========================================================================
# Ch05: Speech SSL (wav2vec 2.0, BEST-RQ, Dasheng, EAT) (4)
# ===========================================================================


def _run_v3_e05_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E05-08: wav2vec 2.0 batch-average codebook entropy diversity penalty."""
    def diversity_loss(p: np.ndarray) -> float:
        p_safe = p[p > 0.0]
        h = float(-np.sum(p_safe * np.log(p_safe)))
        return 1.0 - math.exp(h) / float(len(p))

    p_uniform = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    p_collapse = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p_half = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float64)
    l_uni = diversity_loss(p_uniform)
    l_col = diversity_loss(p_collapse)
    l_half = diversity_loss(p_half)

    _emit_trace(
        trace,
        lang,
        [
            ("G=1, V=4 均匀分布多样性损失", "G=1, V=4 uniform diversity loss", round(l_uni, 12), ""),
            ("半塌缩 [0.5, 0.5, 0, 0] 多样性损失", "Half-collapse [0.5, 0.5, 0, 0] loss", round(l_half, 12), ""),
            ("全塌单码 [1, 0, 0, 0] 多样性损失", "Full collapse [1, 0, 0, 0] loss", round(l_col, 12), ""),
        ],
    )
    return {
        "v_codebook": 4,
        "loss_uniform": round(l_uni, 12),
        "loss_half_collapse": round(l_half, 12),
        "loss_full_collapse": round(l_col, 12),
        "strictly_monotone_collapse": l_uni < l_half < l_col,
    }


def _run_v3_e05_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E05-09: BEST-RQ fixed random projection & unit-sphere L2 cosine scale invariance."""
    rng = np.random.default_rng(509)
    n_frames, d_in, d_proj, v_codes = 16, 12, 8, 32
    x = rng.normal(size=(n_frames, d_in))
    proj = rng.normal(size=(d_in, d_proj))
    codebook = rng.normal(size=(v_codes, d_proj))
    cb_norm = codebook / np.linalg.norm(codebook, axis=1, keepdims=True)

    def quantize_best_rq(feat: np.ndarray) -> np.ndarray:
        z = feat @ proj
        z_norm = z / np.linalg.norm(z, axis=1, keepdims=True)
        # Nearest cosine neighbor on unit sphere == minimum L2 distance on unit sphere
        sims = z_norm @ cb_norm.T
        return np.argmax(sims, axis=1)

    idx_1x = quantize_best_rq(x)
    idx_10x = quantize_best_rq(10.0 * x)
    idx_001x = quantize_best_rq(0.01 * x)
    diff_10x = int(np.sum(idx_1x != idx_10x))
    diff_001x = int(np.sum(idx_1x != idx_001x))

    _emit_trace(
        trace,
        lang,
        [
            ("基准量化码字索引 (前 8 帧)", "Baseline quantized indices (first 8 frames)", idx_1x[:8].tolist(), ""),
            ("输入放大 10x 后索引变化数", "Index mismatches after 10x input scaling", diff_10x, ""),
            ("输入缩小 0.01x 后索引变化数", "Index mismatches after 0.01x input scaling", diff_001x, ""),
        ],
    )
    return {
        "n_frames": n_frames,
        "codebook_size": v_codes,
        "mismatch_10x_scale": diff_10x,
        "mismatch_001x_scale": diff_001x,
        "exact_scale_invariant": (diff_10x == 0 and diff_001x == 0),
    }


def _run_v3_e05_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E05-10: Dasheng 64x4 1D spectrogram patching & 75% MAE visible-frame speedup."""
    mel_bins = 64
    dur_s = 10.0
    mel_hz = 100.0
    patch_t = 4
    mask_ratio = 0.75

    total_mel_frames = int(dur_s * mel_hz)
    patch_frames = total_mel_frames // patch_t
    patch_hz = mel_hz / patch_t
    visible_frames = int(math.floor(patch_frames * (1.0 - mask_ratio)))
    masked_frames = patch_frames - visible_frames
    attn_speedup = (patch_frames / visible_frames) ** 2

    _emit_trace(
        trace,
        lang,
        [
            ("10s @ 100Hz 经 64x4 1D 块切分后帧数", "10s @ 100Hz after 64x4 1D patching", patch_frames, "frames"),
            ("75% MAE 掩码保留可见帧数", "Visible frames under 75% MAE masking", visible_frames, "frames"),
            ("编码器自注意力理论加速比", "Encoder self-attention quadratic speedup", round(attn_speedup, 4), "x"),
        ],
    )
    return {
        "mel_bins": mel_bins,
        "patch_hz": patch_hz,
        "total_patch_frames_10s": patch_frames,
        "visible_frames_75pct_mask": visible_frames,
        "masked_frames_75pct_mask": masked_frames,
        "encoder_attn_speedup": round(attn_speedup, 4),
    }


def _run_v3_e05_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E05-11: EAT M=16 multi-view clone distillation teacher-forward amortization."""
    clones_m = 16
    teacher_full_cost = 1.0
    student_visible_frac = 0.20  # 80% masking on student clones
    student_cost_per_clone = student_visible_frac

    naive_teacher_share = teacher_full_cost / (teacher_full_cost + student_cost_per_clone)
    amortized_teacher_per_clone = teacher_full_cost / clones_m
    eat_teacher_share = teacher_full_cost / (teacher_full_cost + clones_m * student_cost_per_clone)
    teacher_reduction_factor = float(clones_m)

    _emit_trace(
        trace,
        lang,
        [
            ("单视角 (M=1) 教师前向开销占比", "Single-view (M=1) teacher forward share", round(naive_teacher_share, 4), ""),
            ("M=16 克隆摊薄后教师单视角成本", "Amortized teacher cost per clone (M=16)", round(amortized_teacher_per_clone, 6), ""),
            ("M=16 教师总前向占比", "Total teacher compute share at M=16", round(eat_teacher_share, 4), ""),
        ],
    )
    return {
        "clones_m": clones_m,
        "teacher_amortization_factor": teacher_reduction_factor,
        "naive_m1_teacher_share": round(naive_teacher_share, 6),
        "eat_m16_teacher_share": round(eat_teacher_share, 6),
        "amortized_teacher_cost_per_clone": round(amortized_teacher_per_clone, 6),
    }


# ===========================================================================
# Ch06: Streaming ASR Core Algorithms (G09/G10, G11, G12, G13) (4)
# ===========================================================================


def _run_v3_e06_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E06-09: CTC analytic forward-backward gradient & prefix beam search counterexample."""
    ctc_demo = g09.run_demo()["worked_example"]
    beam_demo = g10.run_demo()["greedy_vs_beam_counterexample"]

    _emit_trace(
        trace,
        lang,
        [
            ("T=3, P=0.5, y=[a] CTC 路径总概率 Z", "T=3, P=0.5, y=[a] CTC total prob Z", ctc_demo["z"], ""),
            ("t=1 时刻后验 gamma_1(a) = 2/3", "t=1 posterior gamma_1(a) = 2/3", round(float(ctc_demo["gamma_t1_a"]), 6), ""),
            ("解析梯度 dL/dz = -1/6", "Analytic gradient dL/dz = -1/6", round(float(ctc_demo["grad_t1_a"]), 6), ""),
            ("贪心空串 vs 前缀束最优概率 0.56", "Greedy empty vs prefix beam top prob 0.56", round(float(beam_demo["beam_top_prob"]), 6), ""),
        ],
    )
    return {
        "ctc_z": round(float(ctc_demo["z"]), 12),
        "ctc_gamma_t1_a": round(float(ctc_demo["gamma_t1_a"]), 12),
        "ctc_grad_t1_a": round(float(ctc_demo["grad_t1_a"]), 12),
        "ctc_grad_abs_err": abs(float(ctc_demo["grad_t1_a"]) - float(ctc_demo["expected_grad_t1_a"])),
        "beam_greedy_prefix": list(beam_demo["greedy_prefix"]),
        "beam_top_prefix": list(beam_demo["beam_top_prefix"]),
        "beam_top_prob": round(float(beam_demo["beam_top_prob"]), 12),
    }


def _run_v3_e06_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E06-10: External LM shallow fusion, ILME subtraction & over-subtraction hallucination."""
    demo = g11.run_demo()
    sf = demo["shallow_fusion"]
    bal = demo["balanced_ilme"]
    over = demo["over_subtraction"]
    sf_scores = {k: round(float(v), 6) for k, v in sf["scores"].items()}
    bal_scores = {k: round(float(v), 6) for k, v in bal["scores"].items()}
    over_scores = {k: round(float(v), 6) for k, v in over["scores"].items()}

    _emit_trace(
        trace,
        lang,
        [
            ("纯浅融合 (0.0, 0.5) 候选分数 (y1 与 y2 打平)", "Pure shallow fusion (0.0, 0.5) scores (y1/y2 tie)", sf_scores, ""),
            ("均衡 ILME (0.5, 0.5) 胜出候选与分数", "Balanced ILME (0.5, 0.5) winner & scores", (bal["best_id"], bal_scores), ""),
            ("过度扣除 (1.0, 0.5) 幻觉胜出候选", "Over-subtraction (1.0, 0.5) hallucination winner", over["best_id"], ""),
            ("过扣警报触发状态", "Over-subtraction alarm triggered", over["alarm"], ""),
        ],
    )
    return {
        "pure_asr_winner": str(demo["pure_asr"]["best_id"]),
        "shallow_fusion_score_y1": sf_scores["y1"],
        "shallow_fusion_score_y2": sf_scores["y2"],
        "balanced_ilme_winner": str(bal["best_id"]),
        "balanced_score_y1": bal_scores["y1"],
        "balanced_score_y2": bal_scores["y2"],
        "over_sub_winner": str(over["best_id"]),
        "over_sub_score_y3": over_scores["y3"],
        "over_sub_alarm": bool(over["alarm"]),
    }


def _run_v3_e06_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E06-11: Pruned RNN-T 4D joiner savings & TDT blank d=0 prohibition renormalization."""
    demo = g12.run_demo()
    tdt = demo["tdt_worked_example"]
    pruned = demo["pruned_rnnt"]
    skip = demo["tdt_skip_decode"]

    _emit_trace(
        trace,
        lang,
        [
            ("TDT 非空重归一 [4,3,1] -> [0.5,0.375,0.125]", "TDT non-blank probs [4,3,1]", tdt["non_blank_probs"], ""),
            ("TDT <blank> 禁 d=0 重归一 -> [0,0.75,0.25]", "TDT <blank> renormalized (d=0 banned)", tdt["blank_renormalized_probs"], ""),
            ("Pruned RNN-T (S=5) 计算占比与概率留存率", "Pruned RNN-T (S=5) compute ratio & retention", (pruned["compute_ratio"], round(float(pruned["retention_ratio"]), 4)), ""),
        ],
    )
    return {
        "tdt_non_blank_probs": [round(float(x), 6) for x in tdt["non_blank_probs"]],
        "tdt_blank_renorm_probs": [round(float(x), 6) for x in tdt["blank_renormalized_probs"]],
        "tdt_blank_forbids_d0": float(tdt["blank_renormalized_probs"][0]) == 0.0,
        "pruned_rnnt_compute_ratio": float(pruned["compute_ratio"]),
        "pruned_rnnt_eval_nodes": int(pruned["pruned_nodes"]),
        "tdt_skip_steps_saved": int(skip["total_frames"]) - int(skip["joiner_steps"]),
    }


def _run_v3_e06_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E06-12: Whisper 30s seek state machine & three-gate hallucination fallback."""
    demo = g13.run_demo()
    s42 = demo["scenario_42s_truncated"]
    rep = demo["scenario_12x_repetition_fallback"]
    zguard = demo["scenario_zero_delta_guard"]

    _emit_trace(
        trace,
        lang,
        [
            ("42 s 截断 <|26.50|> 推进后 seek", "42 s truncated <|26.50|> next seek", s42["window1_next_seek"], "frames"),
            ("12 遍复读压缩比 CR (>2.4 触发回退)", "12x repetition compression ratio (>2.4)", round(float(rep["initial_compression_ratio"]), 4), ""),
            ("升温回退后禁用前文条件化", "condition_on_previous_text disabled after temp rise", rep["condition_cutoff_triggered"], ""),
            ("零位移防死循环兜底步进", "Zero-delta infinite-loop guard next seek", zguard["next_seek"], "frames"),
        ],
    )
    return {
        "window1_next_seek_42s": int(s42["window1_next_seek"]),
        "total_windows_42s": int(s42["num_windows"]),
        "repetition_cr": round(float(rep["initial_compression_ratio"]), 4),
        "repetition_cr_exceeds_2_4": float(rep["initial_compression_ratio"]) > 2.4,
        "fallback_attempts": int(rep["num_attempts"]),
        "condition_cutoff_triggered": bool(rep["condition_cutoff_triggered"]),
        "zero_delta_guard_next_seek": int(zguard["next_seek"]),
    }


# ===========================================================================
# Ch07: Modern ASR Systems & Config / Pareto Audits (8)
# ===========================================================================


def _run_v3_e07_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-05: Whisper-large-v3-turbo specimen config encoder/decoder asymmetry audit."""
    cfg = _load_json_specimen("03_whisper_large_v3_turbo_config.json")
    enc = int(cfg["encoder_layers"])
    dec = int(cfg["decoder_layers"])
    d_model = int(cfg["d_model"])
    mels = int(cfg["num_mel_bins"])
    vocab = int(cfg["vocab_size"])
    dec_compression = enc / dec

    _emit_trace(
        trace,
        lang,
        [
            ("编码器 / 解码器层数", "Encoder / Decoder layers", (enc, dec), ""),
            ("解码器相对 large-v3 (32 层) 压缩倍率", "Decoder compression vs large-v3 (32 layers)", dec_compression, "x"),
            ("Mel 维度 / 词表大小", "Mel bins / vocab size", (mels, vocab), ""),
        ],
    )
    return {
        "encoder_layers": enc,
        "decoder_layers": dec,
        "d_model": d_model,
        "num_mel_bins": mels,
        "vocab_size": vocab,
        "decoder_layer_compression_vs_v3": dec_compression,
    }


def _run_v3_e07_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-06: Parakeet-TDT-0.6B-v3 specimen config duration set & skip-frame audit."""
    cfg = _load_json_specimen("04_parakeet_tdt_0_6b_v3_config.json")
    durations = list(cfg["durations"])
    vocab_size = int(cfg["vocab_size"])
    enc = cfg["encoder_config"]
    n_layers = int(enc["num_hidden_layers"])
    mels = int(enc["num_mel_bins"])
    max_skip = max(durations)

    _emit_trace(
        trace,
        lang,
        [
            ("TDT 允许持续时间集合 durations", "TDT allowed durations set", durations, "frames"),
            ("最大单步跳帧数 / 编码器层数", "Max skip frames / encoder layers", (max_skip, n_layers), ""),
            ("词表大小 / Mel 维数", "Vocab size / Mel bins", (vocab_size, mels), ""),
        ],
    )
    return {
        "durations": durations,
        "max_duration_skip": max_skip,
        "vocab_size": vocab_size,
        "encoder_layers": n_layers,
        "num_mel_bins": mels,
        "has_zero_duration_for_nonblank": 0 in durations,
    }


def _run_v3_e07_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-07: Qwen3-ASR-1.7B specimen config AuT encoder & Thinker LLM audit."""
    cfg = _load_json_specimen("16_qwen3_asr_1_7b_config.json")
    ac = cfg["thinker_config"]["audio_config"]
    tc = cfg["thinker_config"]["text_config"]
    langs = list(cfg.get("support_languages", []))
    gqa_ratio = int(tc["num_attention_heads"]) // int(tc["num_key_value_heads"])

    _emit_trace(
        trace,
        lang,
        [
            ("AuT 编码器 (层数 / d_model / Mel)", "AuT encoder (layers / d_model / Mel)", (ac["encoder_layers"], ac["d_model"], ac["num_mel_bins"]), ""),
            ("Thinker LLM (层数 / hidden / GQA 组倍率)", "Thinker LLM (layers / hidden / GQA ratio)", (tc["num_hidden_layers"], tc["hidden_size"], gqa_ratio), ""),
            ("配置声明支持语种数", "Declared supported language count", len(langs), ""),
        ],
    )
    return {
        "audio_encoder_layers": int(ac["encoder_layers"]),
        "audio_d_model": int(ac["d_model"]),
        "audio_output_dim": int(ac["output_dim"]),
        "llm_hidden_size": int(tc["hidden_size"]),
        "llm_layers": int(tc["num_hidden_layers"]),
        "llm_gqa_ratio": gqa_ratio,
        "vocab_size": int(tc["vocab_size"]),
        "supported_language_count": len(langs),
    }


def _run_v3_e07_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-08: Voxtral-Mini-4B-Realtime specimen config streaming delay-token ledger."""
    cfg = _load_json_specimen("18_voxtral_mini_4b_realtime_2602_config.json")
    delay_toks = int(cfg["default_num_delay_tokens"])
    ds = int(cfg["downsample_factor"])
    audio_len_per_tok = int(cfg["audio_length_per_tok"])
    # 10 ms Mel frame * audio_length_per_tok (8) = 80 ms per audio token
    ms_per_tok = 10.0 * audio_len_per_tok
    default_delay_ms = delay_toks * ms_per_tok

    _emit_trace(
        trace,
        lang,
        [
            ("audio_length_per_tok / 单音频 token 时长", "audio_length_per_tok / ms per audio token", (audio_len_per_tok, ms_per_tok), "ms"),
            ("默认延迟 token 数 / 默认流式时延", "Default delay tokens / streaming delay", (delay_toks, default_delay_ms), "ms"),
            ("下采样倍率 downsample_factor", "Downsample factor", ds, "x"),
        ],
    )
    return {
        "default_num_delay_tokens": delay_toks,
        "downsample_factor": ds,
        "audio_length_per_tok": audio_len_per_tok,
        "ms_per_audio_token": ms_per_tok,
        "default_streaming_delay_ms": default_delay_ms,
        "audio_token_rate_hz": round(1000.0 / ms_per_tok, 4),
    }


def _run_v3_e07_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-09: Cross-config ASR specimen ledger (SenseVoice-Small, Whisper-Turbo, Parakeet-TDT, Qwen3-ASR)."""
    sv_yaml = _load_text_specimen("09_sensevoice_small_config.yaml")
    sv_blocks = 0
    sv_tp_blocks = 0
    for line in sv_yaml.splitlines():
        stripped = line.strip()
        if stripped.startswith("num_blocks:"):
            sv_blocks = int(stripped.split(":")[1].strip())
        elif stripped.startswith("tp_blocks:"):
            sv_tp_blocks = int(stripped.split(":")[1].strip())

    whisper = _load_json_specimen("03_whisper_large_v3_turbo_config.json")
    parakeet = _load_json_specimen("04_parakeet_tdt_0_6b_v3_config.json")
    qwen3 = _load_json_specimen("16_qwen3_asr_1_7b_config.json")

    rows = {
        "sensevoice_small": {"paradigm": "nar_ctc", "encoder_blocks": sv_blocks, "tp_blocks": sv_tp_blocks},
        "whisper_v3_turbo": {"paradigm": "aed", "mel_bins": int(whisper["num_mel_bins"]), "vocab": int(whisper["vocab_size"])},
        "parakeet_tdt_0_6b": {"paradigm": "tdt", "mel_bins": int(parakeet["encoder_config"]["num_mel_bins"]), "vocab": int(parakeet["vocab_size"])},
        "qwen3_asr_1_7b": {"paradigm": "llm_asr", "mel_bins": int(qwen3["thinker_config"]["audio_config"]["num_mel_bins"]), "vocab": int(qwen3["thinker_config"]["text_config"]["vocab_size"])},
    }

    all_128mel = (
        rows["whisper_v3_turbo"]["mel_bins"] == 128
        and rows["parakeet_tdt_0_6b"]["mel_bins"] == 128
        and rows["qwen3_asr_1_7b"]["mel_bins"] == 128
    )

    _emit_trace(
        trace,
        lang,
        [
            ("SenseVoice-Small SANM 编码块 / TP 块", "SenseVoice-Small SANM blocks / TP blocks", (sv_blocks, sv_tp_blocks), ""),
            ("3 款 Mel 配置一致为 128-Mel", "All 3 JSON configs use 128-Mel", all_128mel, ""),
            ("词表跨度 (Parakeet -> Qwen3-ASR)", "Vocab span (Parakeet -> Qwen3-ASR)", (rows["parakeet_tdt_0_6b"]["vocab"], rows["qwen3_asr_1_7b"]["vocab"]), ""),
        ],
    )
    return {
        "sensevoice_num_blocks": sv_blocks,
        "sensevoice_tp_blocks": sv_tp_blocks,
        "all_json_specimens_128mel": all_128mel,
        "specimens": rows,
    }


def _run_v3_e07_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-10: Voxtral-Realtime delay-conditioning step mapping (240 / 480 / 960 ms)."""
    step_ms = 80.0
    delays_ms = (240.0, 480.0, 960.0)
    steps = [int(round(d / step_ms)) for d in delays_ms]
    # Sinusoidal time-delay embedding monotonicity check (unique norm/phase per delay)
    d_emb = 8
    freqs = 10000.0 ** (-np.arange(0, d_emb, 2, dtype=np.float64) / d_emb)
    embs = np.stack([np.concatenate([np.sin(s * freqs), np.cos(s * freqs)]) for s in steps], axis=0)
    cos_240_480 = float(np.dot(embs[0], embs[1]) / (np.linalg.norm(embs[0]) * np.linalg.norm(embs[1])))

    _emit_trace(
        trace,
        lang,
        [
            ("240 / 480 / 960 ms 对应 80 ms 延迟步数", "Delay steps at 80 ms for 240/480/960 ms", steps, "steps"),
            ("240ms vs 480ms 延迟条件嵌入余弦相似度", "Cosine similarity of 240ms vs 480ms embeddings", round(cos_240_480, 6), ""),
        ],
    )
    return {
        "step_ms": step_ms,
        "delay_ms_grid": list(delays_ms),
        "delay_token_steps": steps,
        "emb_cos_240_vs_480": round(cos_240_480, 6),
        "distinct_delay_embeddings": cos_240_480 < 0.99,
    }


def _run_v3_e07_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-11: Pure NAR single-step parallel decoding vs AR L-step latency scaling."""
    lengths = (10, 30, 60)
    nar_steps = 1
    per_step_ms = 6.0
    encoder_ms = 18.0
    table: dict[str, dict[str, float]] = {}
    for L in lengths:
        nar_total = encoder_ms + nar_steps * per_step_ms
        ar_total = encoder_ms + L * per_step_ms
        table[f"L{L}"] = {
            "nar_steps": float(nar_steps),
            "ar_steps": float(L),
            "nar_total_ms": nar_total,
            "ar_total_ms": ar_total,
            "end_to_end_speedup": round(ar_total / nar_total, 4),
        }

    _emit_trace(
        trace,
        lang,
        [
            ("NAR 固定解码步数", "Fixed NAR decode steps", nar_steps, "step"),
            ("L=30 时端到端加速比 (AR / NAR)", "End-to-end speedup at L=30 (AR / NAR)", table["L30"]["end_to_end_speedup"], "x"),
            ("L=60 时端到端加速比 (AR / NAR)", "End-to-end speedup at L=60 (AR / NAR)", table["L60"]["end_to_end_speedup"], "x"),
        ],
    )
    return {
        "nar_decode_steps": nar_steps,
        "encoder_ms": encoder_ms,
        "per_decode_step_ms": per_step_ms,
        "scaling": table,
    }


def _run_v3_e07_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E07-12: Deterministic Pareto frontier extraction across 10 stylized ASR profiles."""
    # (model_id, wer_pct, latency_ms, vram_gb) — lower is better on all 3 axes
    candidates = [
        ("sensevoice_small", 5.8, 70.0, 1.2),
        ("parakeet_tdt_0_6b", 3.4, 140.0, 2.4),
        ("fastconformer_ctc", 4.6, 110.0, 1.8),
        ("whisper_v3_turbo", 3.6, 420.0, 3.2),
        ("qwen3_asr_1_7b", 2.9, 260.0, 4.5),
        ("voxtral_4b_rt", 3.1, 480.0, 9.2),
        ("whisper_large_v3", 3.5, 980.0, 6.2),
        ("canary_1b", 3.3, 350.0, 3.5),
        ("dominated_legacy_a", 6.5, 500.0, 4.0),
        ("dominated_legacy_b", 4.2, 600.0, 5.0),
    ]
    frontier: list[str] = []
    dominated: list[str] = []
    for name, w1, l1, v1 in candidates:
        is_dom = any(
            (w2 <= w1 and l2 <= l1 and v2 <= v1) and (w2 < w1 or l2 < l1 or v2 < v1)
            for other, w2, l2, v2 in candidates
            if other != name
        )
        if is_dom:
            dominated.append(name)
        else:
            frontier.append(name)

    _emit_trace(
        trace,
        lang,
        [
            ("候选 ASR 方案总数", "Total ASR candidate profiles", len(candidates), ""),
            ("非支配 Pareto 前沿集合", "Non-dominated Pareto frontier", frontier, ""),
            ("被严格支配淘汰集合", "Strictly dominated profiles", dominated, ""),
        ],
    )
    return {
        "total_candidates": len(candidates),
        "pareto_count": len(frontier),
        "dominated_count": len(dominated),
        "pareto_frontier": frontier,
        "dominated_models": dominated,
    }


# ===========================================================================
# Ch08: ASR Error Taxonomy, ITN, TCPGen, CTC-Viterbi, Streaming ST (5)
# ===========================================================================


def _run_v3_e08_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E08-08: Deterministic 14-class ASR error taxonomy classifier & conservation check."""
    taxonomy_14 = (
        "homophone_sub", "entity_oov", "number_format", "code_switch",
        "word_boundary_merge", "word_boundary_split", "onset_truncation",
        "tail_deletion", "hallucination_loop", "background_bleed",
        "crosstalk_overlap", "accent_shift", "punctuation_drift", "disfluency_drop",
    )
    samples = [
        ("homophone_sub", "homophone_sub"),
        ("entity_oov", "entity_oov"),
        ("number_format", "number_format"),
        ("hallucination_loop", "hallucination_loop"),
        ("onset_truncation", "onset_truncation"),
        ("entity_oov", "entity_oov"),
    ]
    counts = {k: 0 for k in taxonomy_14}
    for _, label in samples:
        counts[label] += 1
    total_classified = sum(counts.values())
    active_classes = sum(1 for v in counts.values() if v > 0)

    _emit_trace(
        trace,
        lang,
        [
            ("标准误识体系类别数", "Canonical error taxonomy classes", len(taxonomy_14), ""),
            ("样例总计 / 活跃归因类数", "Classified samples / active classes", (total_classified, active_classes), ""),
            ("最高频错误类别", "Most frequent error class", "entity_oov", ""),
        ],
    )
    return {
        "taxonomy_size": len(taxonomy_14),
        "total_samples": len(samples),
        "total_classified": total_classified,
        "conservation_exact": total_classified == len(samples),
        "active_error_classes": active_classes,
        "top_error_class": "entity_oov",
        "entity_oov_count": counts["entity_oov"],
    }


def _run_v3_e08_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E08-09: Inverse Text Normalization (ITN) digit-conservation safety guard."""
    word_to_digit = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    }

    def spoken_digits_to_str(phrase: str) -> str:
        return "".join(word_to_digit[w] for w in phrase.split() if w in word_to_digit)

    phone_spoken = "one three eight zero zero one three eight zero zero zero"
    expected_digits = spoken_digits_to_str(phone_spoken)
    safe_itn = expected_digits  # preserves all 11 digits
    corrupt_itn = expected_digits[:-1]  # drops trailing zero!

    safe_ok = (len(safe_itn) == len(expected_digits) and safe_itn == expected_digits)
    corrupt_ok = (len(corrupt_itn) == len(expected_digits) and corrupt_itn == expected_digits)

    _emit_trace(
        trace,
        lang,
        [
            ("规范 11 位电话号 ITN 输出", "Safe 11-digit phone ITN output", safe_itn, ""),
            ("守卫放行合法 ITN", "Guard passes lossless ITN", safe_ok, ""),
            ("守卫拦截丢位篡改 ITN", "Guard rejects digit-dropping ITN", not corrupt_ok, ""),
        ],
    )
    return {
        "expected_digit_count": len(expected_digits),
        "safe_itn_output": safe_itn,
        "safe_itn_passed": safe_ok,
        "corrupt_itn_rejected": not corrupt_ok,
    }


def _run_v3_e08_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E08-10: TCPGen prefix-trie hotword biasing and <OOB> escape gate probability conservation."""
    demo = g14.run_demo()
    active = demo["case_active_hotword"]
    oob = demo["case_oob_escape"]
    # Explicit textbook numerical anchor: p_base=0.1, p_ptr=0.8, p_gen=0.5, p_oob=0.1
    # p_final(w) = (1 - p_gen + p_gen*p_oob)*p_base(w) + p_gen*p_ptr(w) = 0.55*0.1 + 0.5*0.8 = 0.455
    p_base = np.array([0.1, 0.9], dtype=np.float64)
    p_gen, p_oob, p_ptr_hot = 0.5, 0.1, 0.8
    p_final_hot = (1.0 - p_gen + p_gen * p_oob) * p_base[0] + p_gen * p_ptr_hot
    p_final_other = (1.0 - p_gen + p_gen * p_oob) * p_base[1] + p_gen * (1.0 - p_oob - p_ptr_hot)
    total_mass = p_final_hot + p_final_other

    _emit_trace(
        trace,
        lang,
        [
            ("热词混合锚点 P_final = 0.455", "Hotword blend anchor P_final = 0.455", round(p_final_hot, 6), ""),
            ("全词表概率守恒和 = 1.0", "Full vocabulary probability sum = 1.0", round(total_mass, 12), ""),
            ("G14 激活热词底座 argmax -> 偏置后 argmax", "G14 active hotword base -> biased argmax", (active["base_argmax"], active["final_argmax"]), ""),
            ("G14 <OOB> 逃生门全词表和", "G14 <OOB> escape full-vocab sum", round(float(oob["sum_p_final"]), 12), ""),
        ],
    )
    return {
        "anchor_p_final_hotword": round(p_final_hot, 12),
        "anchor_vocab_prob_sum": round(total_mass, 12),
        "g14_active_base_argmax": int(active["base_argmax"]),
        "g14_active_final_argmax": int(active["final_argmax"]),
        "g14_active_prob_sum": round(float(active["sum_p_final"]), 12),
        "g14_oob_escape_preserves_base": int(oob["final_argmax"]) == int(active["base_argmax"]),
    }


def _run_v3_e08_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E08-11: Blank-constrained CTC-Viterbi forced alignment ('aa' vs 'ab' skip rule)."""
    demo = g15.run_demo()
    aa = demo["worked_4frame_aa"]
    contrast = demo["repeat_vs_distinct_skip_contrast"]

    _emit_trace(
        trace,
        lang,
        [
            ("'aa' 4 帧禁跨 <blank> 最优路径", "'aa' 4-frame no-skip optimal state path", aa["state_path"], ""),
            ("'aa' 4 帧最优对数总分 = -4.0", "'aa' 4-frame optimal log score = -4.0", aa["best_score"], ""),
            ("重复字 'aa' vs 异字 'ab' 允许跨空差异", "Repeat 'aa' vs distinct 'ab' blank-skip rule", (contrast["aa_best_score"], contrast["ab_best_score"]), ""),
        ],
    )
    return {
        "aa_state_path": list(aa["state_path"]),
        "aa_best_score": float(aa["best_score"]),
        "aa_token_path": list(aa["token_path"]),
        "repeat_aa_score": float(contrast["aa_best_score"]),
        "distinct_ab_score": float(contrast["ab_best_score"]),
        "distinct_allows_blank_skip": bool(contrast["ab_skipped_blank_state2"]),
    }


def _run_v3_e08_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E08-12: Wait-k streaming speech translation Average Lagging (AL) closed form."""
    def average_lagging(g_steps: list[int], src_len: int, tgt_len: int) -> float:
        r = tgt_len / src_len
        tau = next((t for t, g in enumerate(g_steps, start=1) if g >= src_len), tgt_len)
        terms = [g_steps[t - 1] - (t - 1) / r for t in range(1, tau + 1)]
        return float(sum(terms) / tau)

    src_len, tgt_len = 10, 10
    results_al: dict[str, float] = {}
    for k in (1, 3, 5):
        g_steps = [min(k + t - 1, src_len) for t in range(1, tgt_len + 1)]
        results_al[f"wait_{k}"] = round(average_lagging(g_steps, src_len, tgt_len), 6)

    _emit_trace(
        trace,
        lang,
        [
            ("Wait-1 等长序列 AL (= 1.0 步)", "Wait-1 equal-length AL (= 1.0 step)", results_al["wait_1"], "steps"),
            ("Wait-3 等长序列 AL (= 3.0 步)", "Wait-3 equal-length AL (= 3.0 steps)", results_al["wait_3"], "steps"),
            ("Wait-5 等长序列 AL (= 5.0 步)", "Wait-5 equal-length AL (= 5.0 steps)", results_al["wait_5"], "steps"),
        ],
    )
    return {
        "src_len": src_len,
        "tgt_len": tgt_len,
        "al_wait_1": results_al["wait_1"],
        "al_wait_3": results_al["wait_3"],
        "al_wait_5": results_al["wait_5"],
        "al_strictly_increases_with_k": results_al["wait_1"] < results_al["wait_3"] < results_al["wait_5"],
    }


# ===========================================================================
# Ch09: Speaker Verification, Diarization, PSE & AVSR (4)
# ===========================================================================


def _run_v3_e09_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E09-09: Speaker verification EER vs minDCF separation, AS-Norm & AAM-Softmax."""
    demo = g16.run_demo()
    em = demo["eer_mindcf_example"]
    asn = demo["as_norm_example"]
    aam = demo["aam_softmax_example"]

    _emit_trace(
        trace,
        lang,
        [
            ("EER (%) 与 EER 处 DCF", "EER (%) and DCF at EER", (em["eer_percent"], em["dcf_at_eer"]), ""),
            ("最优阈值处 minDCF (= 0.25)", "minDCF at optimal threshold (= 0.25)", (em["min_dcf_threshold"], em["min_dcf"]), ""),
            ("AS-Norm 归一化得分 (= 3.5)", "AS-Norm score (= 3.5)", asn["as_norm_score"], ""),
            ("AAM-Softmax 角度间隔增大损失", "AAM-Softmax margin increases loss", aam["loss_increase_from_margin"] > 0.0, ""),
        ],
    )
    return {
        "eer_percent": float(em["eer_percent"]),
        "dcf_at_eer": float(em["dcf_at_eer"]),
        "min_dcf": float(em["min_dcf"]),
        "min_dcf_threshold": float(em["min_dcf_threshold"]),
        "as_norm_score": float(asn["as_norm_score"]),
        "aam_loss_increases_with_margin": float(aam["loss_increase_from_margin"]) > 0.0,
    }


def _run_v3_e09_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E09-10: Powerset 7-class coding, Hungarian cpWER (25%) and overlap-aware DER (75%)."""
    demo = g17.run_demo()

    _emit_trace(
        trace,
        lang,
        [
            ("3 说话人 max_overlap=2 Powerset 类数", "Powerset classes (3 spk, max_overlap=2)", demo["powerset_num_classes"], ""),
            ("Hungarian 最优排列 cpWER (= 0.25)", "Hungarian optimal-permutation cpWER (= 0.25)", demo["cpwer_swapped_2spk"], ""),
            ("含 1s 重叠 4s 录音 DER (= 0.75)", "4s audio with 1s overlap DER (= 0.75)", demo["der_4seg_overlap"], ""),
        ],
    )
    return {
        "powerset_num_classes": int(demo["powerset_num_classes"]),
        "cpwer_swapped_2spk": float(demo["cpwer_swapped_2spk"]),
        "cpwer_errors": int(demo["cpwer_swapped_errors"]),
        "cpwer_ref_words": int(demo["cpwer_swapped_ref_words"]),
        "der_4s_overlap": float(demo["der_4seg_overlap"]),
        "der_miss_4s": float(demo["der_ms"]),
        "der_fa_4s": float(demo["der_fa"]),
        "der_confusion_4s": float(demo["der_sc"]),
    }


def _run_v3_e09_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E09-11: Personalized Speech Enhancement (PSE) enrollment cosine gating & SIR gain."""
    enroll = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float64)
    target_emb = np.array([0.84, 0.5425864, 0.0, 0.0], dtype=np.float64)
    target_emb /= np.linalg.norm(target_emb)
    interf_emb = np.array([-0.1, 0.2, 0.9746794, 0.0], dtype=np.float64)
    interf_emb /= np.linalg.norm(interf_emb)

    cos_t = float(np.dot(enroll, target_emb))
    cos_i = float(np.dot(enroll, interf_emb))
    # Smooth sigmoid gate centered at tau=0.45 with sharpness k=12
    tau, sharpness = 0.45, 12.0
    gate_t = 1.0 / (1.0 + math.exp(-sharpness * (cos_t - tau)))
    gate_i = 1.0 / (1.0 + math.exp(-sharpness * (cos_i - tau)))
    sir_gain_db = 20.0 * math.log10(gate_t / max(gate_i, 1e-12))

    _emit_trace(
        trace,
        lang,
        [
            ("目标说话人余弦相似度 / 门控保留", "Target speaker cosine / gate gain", (round(cos_t, 4), round(gate_t, 4)), ""),
            ("干扰说话人余弦相似度 / 门控压制", "Interferer cosine / gate attenuation", (round(cos_i, 4), round(gate_i, 4)), ""),
            ("单帧声纹门控信干比提升 SIR Gain", "Single-frame voiceprint-gate SIR gain", round(sir_gain_db, 4), "dB"),
        ],
    )
    return {
        "cos_target": round(cos_t, 6),
        "cos_interferer": round(cos_i, 6),
        "gate_target": round(gate_t, 6),
        "gate_interferer": round(gate_i, 6),
        "sir_gain_db": round(sir_gain_db, 4),
        "target_preserved_over_95pct": gate_t > 0.95,
    }


def _run_v3_e09_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E09-12: AVSR Whisper-Flamingo zero-init tanh gate & YAML specimen audit."""
    alpha_0 = 0.0
    gate_val = math.tanh(alpha_0)
    gate_grad = 1.0 / (math.cosh(alpha_0) ** 2)

    h_audio = np.array([1.2, -0.5, 0.8, 0.3], dtype=np.float64)
    h_visual = np.array([-0.7, 2.1, -1.4, 0.9], dtype=np.float64)
    h_out_init = h_audio + gate_val * h_visual
    audio_equiv_err = float(np.max(np.abs(h_out_init - h_audio)))

    wf_yaml = _load_text_specimen("20_whisper_flamingo_av_en_xlarge.yaml")
    model_name = ""
    audio_max_len = 0
    for line in wf_yaml.splitlines():
        s = line.strip()
        if s.startswith("model_name:"):
            model_name = s.split(":", 1)[1].strip()
        elif s.startswith("audio_max_length:"):
            audio_max_len = int(s.split(":", 1)[1].strip())

    _emit_trace(
        trace,
        lang,
        [
            ("零初始化门控 tanh(0) / 梯度 sech^2(0)", "Zero-init gate tanh(0) / grad sech^2(0)", (gate_val, gate_grad), ""),
            ("初始化时与纯音频底座最大差", "Initial max diff vs pure-audio backbone", audio_equiv_err, ""),
            ("仓内 Whisper-Flamingo YAML 底座与最大音频样点", "Repo Whisper-Flamingo YAML backbone & max audio", (model_name, audio_max_len), ""),
        ],
    )
    return {
        "alpha_init": alpha_0,
        "tanh_alpha_init": gate_val,
        "sech2_grad_init": gate_grad,
        "initial_audio_equiv_err": audio_equiv_err,
        "nonzero_visual_gradient": gate_grad == 1.0,
        "yaml_backbone": model_name,
        "yaml_audio_max_length_samples": audio_max_len,
    }


# ===========================================================================
# ChapterCLI registry builder (41 specs)
# ===========================================================================


def build_cli() -> ChapterCLI:
    specs: tuple[ExerciseSpec, ...] = (
        # Ch02 (6): V3-E02-07..12
        ExerciseSpec(
            id="V3-E02-07",
            tier=1,
            title_zh="WAV/RIFF 44B PCM 容器与比特率/时长算账",
            title_en="WAV/RIFF 44B PCM Container & Bitrate Accounting",
            equations=("Eq. 2-1",),
            epistemic="exact",
            fn=_run_v3_e02_07,
            summary_zh="核验 16kHz/16-bit 单声道与 48kHz/24-bit 立体声的精确码率比与 44B 头开销。",
            summary_en="Verifies exact bitrate ratio and 44-byte RIFF header overhead for 16kHz/16-bit mono vs 48kHz/24-bit stereo PCM.",
            section="§2.1",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E02-08",
            tier=2,
            title_zh="Opus vs MP3 帧封装与编码算法前瞻延迟算账",
            title_en="Opus vs MP3 Frame Encapsulation & Algorithmic Lookahead Delay",
            equations=("Eq. 2-2",),
            epistemic="exact",
            fn=_run_v3_e02_08,
            summary_zh="对比 Opus (20+2.5=22.5 ms) 与 MP3 Layer-III (1152+576 样点 @ 44.1 kHz) 算法延迟。",
            summary_en="Compares Opus (20+2.5=22.5 ms) vs MP3 Layer-III (1152+576 samples @ 44.1 kHz) algorithmic framing delay.",
            section="§2.1",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E02-09",
            tier=2,
            title_zh="双晶振采样率漂移 SRO (62.5 ppm) 与线性 ASRC 补偿",
            title_en="Dual-Crystal SRO Clock Drift (62.5 ppm) & Linear ASRC Recovery",
            equations=("Eq. 2-3", "Eq. 2-4"),
            epistemic="exact",
            fn=_run_v3_e02_09,
            summary_zh="复现 48,003 vs 48,000 Hz 3 分钟漂 540 点（16k 等价 180>128 抽头失锁）与 ASRC 补偿后 ERLE 恢复。",
            summary_en="Reproduces 48,003 vs 48,000 Hz 3-min drift (540 samples; 180>128 AEC taps) and ERLE recovery via linear ASRC.",
            section="§2.2",
            kernel="codes/kernels/g03_sro_clock_drift.py",
        ),
        ExerciseSpec(
            id="V3-E02-10",
            tier=3,
            title_zh="STFT/ISTFT 与周期/对称 Hann 平方 COLA 检验",
            title_en="STFT/ISTFT & Periodic vs Symmetric Hann Squared-COLA Audit",
            equations=("Eq. 2-5", "Eq. 2-6"),
            epistemic="exact",
            fn=_run_v3_e02_10,
            summary_zh="验证 N=4, H=1 周期 Hann 平方和恒 1.5，对比 N=4, H=2 与对称窗波纹及 STFT/ISTFT 重建误差。",
            summary_en="Verifies N=4, H=1 periodic Hann squared sum = 1.5, contrasts N=4, H=2 and symmetric window ripples, and checks STFT/ISTFT error.",
            section="§2.3",
            kernel="codes/kernels/g01_stft_cola_ola.py",
        ),
        ExerciseSpec(
            id="V3-E02-11",
            tier=3,
            title_zh="128-Mel HTK vs Slaney 死带与 G.711 窄带丢失诊断",
            title_en="128-Mel HTK vs Slaney Dead-Bands & G.711 Narrowband Loss",
            equations=("Eq. 2-7", "Eq. 2-8"),
            epistemic="exact",
            fn=_run_v3_e02_11,
            summary_zh="实证 16k/400 HTK 死带 [0,3,6,13] 与 Slaney 0 死带，核算 G.711 高频 >3400 Hz 单端截断丢失比例。",
            summary_en="Demonstrates 16k/400 HTK dead bands [0,3,6,13] vs Slaney 0 dead bands and G.711 >3400 Hz high-frequency single-ended cutoff Mel-band loss.",
            section="§2.4",
            kernel="codes/kernels/g02_mel_filterbank_diag.py",
        ),
        ExerciseSpec(
            id="V3-E02-12",
            tier=3,
            title_zh="YIN CMNDF 基频估计、1 阶 LPC 与正交 DCT-II 验证",
            title_en="YIN CMNDF Pitch Estimation, AR(1) LPC & Orthogonal DCT-II",
            equations=("Eq. 2-9", "Eq. 2-10"),
            epistemic="exact",
            fn=_run_v3_e02_12,
            summary_zh="检验 YIN 125 Hz 基频精度、Levinson-Durbin AR(1) (a1=-0.5, E1=3.0) 与 DCT-II 正交性。",
            summary_en="Verifies YIN 125 Hz pitch accuracy, Levinson-Durbin AR(1) (a1=-0.5, E1=3.0), and DCT-II orthogonality.",
            section="§2.5",
            kernel="codes/kernels/g04_pitch_yin_cmndf.py",
        ),
        # Ch03 (6): V3-E03-07..12
        ExerciseSpec(
            id="V3-E03-07",
            tier=1,
            title_zh="四态 VAD 事件日志合法转换与时间戳单调性检查",
            title_en="Four-State VAD Event Log Transition & Monotonicity Audit",
            equations=("Eq. 3-1",),
            epistemic="exact",
            fn=_run_v3_e03_07,
            summary_zh="核验静音/过渡/语音/尾挂四态转移合法边与时间戳单调性，拦截非法跳变日志。",
            summary_en="Audits four-state VAD transition edges and timestamp monotonicity, catching illegal jumps and regressions.",
            section="§3.1",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E03-08",
            tier=2,
            title_zh="Pre-roll 环形缓冲 (300 ms @ 16 kHz) 与首字截断防线",
            title_en="Pre-Roll Ring Buffer (300 ms @ 16 kHz) & Onset Retention",
            equations=("Eq. 3-2",),
            epistemic="exact",
            fn=_run_v3_e03_08,
            summary_zh="计算 300 ms Pre-roll 的 4,800 样点/15 帧容量，量化关闭 Pre-roll 导致的首字能量截断。",
            summary_en="Computes 4,800-sample / 15-frame capacity for 300 ms pre-roll and quantifies onset energy loss when disabled.",
            section="§3.2",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E03-09",
            tier=2,
            title_zh="维纳滤波增益闭式验证与谱减法音乐噪声峰度对比",
            title_en="Closed-Form Wiener Gain & Spectral Subtraction Musical-Noise Audit",
            equations=("Eq. 3-3", "Eq. 3-4"),
            epistemic="exact",
            fn=_run_v3_e03_09,
            summary_zh="校验 xi=3 -> G=0.75、xi=1 -> G=0.5，并对比过减谱减与维纳滤波的残余噪声峰度。",
            summary_en="Verifies G=xi/(1+xi) at xi=3 (0.75) and xi=1 (0.5) and compares oversubtraction vs Wiener noise kurtosis.",
            section="§3.3",
            kernel="codes/kernels/g06_spectral_wiener_se.py",
        ),
        ExerciseSpec(
            id="V3-E03-10",
            tier=3,
            title_zh="四态施密特滞回 VAD 状态机与毛刺抑制验证",
            title_en="Four-State Schmitt-Trigger Hysteresis VAD & Spike Rejection",
            equations=("Eq. 3-5",),
            epistemic="exact",
            fn=_run_v3_e03_10,
            summary_zh="运行 12 帧 (0.6, 0.3) 滞回闭区间切段与 32 帧毛刺拒识、短停顿桥接校验。",
            summary_en="Runs 12-frame (0.6, 0.3) Schmitt hysteresis segmentation plus 32-frame spike rejection and pause bridging.",
            section="§3.4",
            kernel="codes/kernels/g07_vad_schmitt_fsm.py",
        ),
        ExerciseSpec(
            id="V3-E03-11",
            tier=3,
            title_zh="AEC 双路残余回声分叉与 ERLE < 12 dB 门控警报",
            title_en="AEC Dual-Path Residual Echo Routing & ERLE < 12 dB Alarm",
            equations=("Eq. 3-6",),
            epistemic="mechanistic_toy",
            fn=_run_v3_e03_11,
            summary_zh="验证 ERLE 跌破 12 dB 触发保守双讲门控，高于 12 dB 直通维纳残余抑制。",
            summary_en="Verifies ERLE < 12 dB triggers conservative double-talk gating while ERLE >= 12 dB routes to Wiener residual suppression.",
            section="§3.5",
            kernel="codes/kernels/g06_spectral_wiener_se.py",
        ),
        ExerciseSpec(
            id="V3-E03-12",
            tier=4,
            title_zh="KWS 关键词唤醒双阈值漏检率 (FRR) 与误唤醒率扫频",
            title_en="KWS Wake-Word Dual-Threshold FRR vs False-Alarm/Hour Sweep",
            equations=("Eq. 3-7",),
            epistemic="exact",
            fn=_run_v3_e03_12,
            summary_zh="扫描 0.40/0.65/0.85 三工作点，验证 FRR 单调不减与每小时误唤醒单调不增权衡。",
            summary_en="Sweeps 0.40/0.65/0.85 operating points, verifying monotone FRR vs false-alarms-per-hour trade-off.",
            section="§3.6",
            kernel="vol1_v3_exercises",
        ),
        # Ch04 (4): V3-E04-08..11
        ExerciseSpec(
            id="V3-E04-08",
            tier=2,
            title_zh="5 款仓内音频 Adapter 降采样模长与 Token 速率算账",
            title_en="Five Repo Audio-Adapter Downsampling & Token-Rate Ledger",
            equations=("Eq. 4-1",),
            epistemic="exact",
            fn=_run_v3_e04_08,
            summary_zh="直接解析 5 份仓内 HF 标本配置，核对 100 Hz Mel 到 LLM 音频 token 速率倍率。",
            summary_en="Parses 5 repository HF config specimens to verify downsampling factors and LLM audio token rates.",
            section="§4.1",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E04-09",
            tier=3,
            title_zh="Cache-Aware FastConformer 分块因果掩码与双环缓等价性",
            title_en="Cache-Aware FastConformer Chunk Mask & Ring-Buffer Parity",
            equations=("Eq. 4-2", "Eq. 4-3"),
            epistemic="exact",
            fn=_run_v3_e04_09,
            summary_zh="验证 T=6, CM=2, CL=2, CR=0 全序列掩码与流式环缓推理数值差 < 1e-12。",
            summary_en="Verifies full-sequence chunk mask vs ring-buffer streaming parity (< 1e-12) at T=6, CM=2, CL=2, CR=0.",
            section="§4.2",
            kernel="codes/kernels/g08_cache_aware_chunk_attn.py",
        ),
        ExerciseSpec(
            id="V3-E04-10",
            tier=3,
            title_zh="Zipformer BiasNorm 尺度不变性与 SwooshR 零死神经元验证",
            title_en="Zipformer BiasNorm Scale Invariance & SwooshR Non-Dead Slope",
            equations=("Eq. 4-4", "Eq. 4-5"),
            epistemic="exact",
            fn=_run_v3_e04_10,
            summary_zh="验证 BiasNorm([2,2], b=[1,1], gamma=0)=[2,2] 及 SwooshR 负半轴渐近斜率 -0.08。",
            summary_en="Verifies BiasNorm([2,2], b=[1,1], gamma=0)=[2,2] and SwooshR negative asymptotic slope -0.08.",
            section="§4.3",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E04-11",
            tier=4,
            title_zh="AuT 三代下采样阶梯 (25 / 12.5 / 6.25 Hz) 与注意力压缩算账",
            title_en="AuT Three-Generation Downsampling Ladder & Attention Savings",
            equations=("Eq. 4-6",),
            epistemic="exact",
            fn=_run_v3_e04_11,
            summary_zh="对比 100/8=12.5 Hz (Qwen3) 与 100/16=6.25 Hz (Qwen3.5) 下 30s 注意力矩阵 4x 压缩。",
            summary_en="Compares 12.5 Hz (Qwen3) vs 6.25 Hz (Qwen3.5) AuT rates and 4x quadratic attention savings on 30 s audio.",
            section="§4.4",
            kernel="vol1_v3_exercises",
        ),
        # Ch05 (4): V3-E05-08..11
        ExerciseSpec(
            id="V3-E05-08",
            tier=2,
            title_zh="wav2vec 2.0 批均熵码本多样性惩罚闭式验证",
            title_en="wav2vec 2.0 Batch-Mean Entropy Codebook Diversity Penalty",
            equations=("Eq. 5-1",),
            epistemic="exact",
            fn=_run_v3_e05_08,
            summary_zh="核验 G=1, V=4 下均匀分布损失 0.0、半塌缩 0.5、全塌单码 0.75。",
            summary_en="Verifies G=1, V=4 diversity loss: 0.0 uniform, 0.5 half-collapse, and 0.75 single-code collapse.",
            section="§5.1",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E05-09",
            tier=2,
            title_zh="BEST-RQ 单位球 L2 归一余弦最近邻尺度不变性验证",
            title_en="BEST-RQ Unit-Sphere L2 Cosine Nearest-Neighbor Scale Invariance",
            equations=("Eq. 5-2",),
            epistemic="exact",
            fn=_run_v3_e05_09,
            summary_zh="证明输入缩放 10x / 0.01x 后固定随机投影量化码字索引变化精确为 0。",
            summary_en="Proves zero quantized index mismatch under 10x and 0.01x input scaling on unit-sphere BEST-RQ projection.",
            section="§5.2",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E05-10",
            tier=3,
            title_zh="Dasheng 64x4 1D 谱块切分与 75% MAE 可见帧加速算账",
            title_en="Dasheng 64x4 1D Patching & 75% MAE Visible-Frame Speedup",
            equations=("Eq. 5-3",),
            epistemic="exact",
            fn=_run_v3_e05_10,
            summary_zh="验证 10s @ 100Hz -> 250 帧 (25 Hz)，75% 掩码仅留 62 可见帧，注意力加速 16.26x。",
            summary_en="Verifies 10s @ 100Hz -> 250 frames (25 Hz), 62 visible frames at 75% masking, and 16.26x attention speedup.",
            section="§5.3",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E05-11",
            tier=3,
            title_zh="EAT M=16 多视角克隆蒸馏教师前向摊薄算账",
            title_en="EAT M=16 Multi-View Clone Distillation Teacher Amortization",
            equations=("Eq. 5-4",),
            epistemic="exact",
            fn=_run_v3_e05_11,
            summary_zh="核算 1 次教师前向复摊 16 学生克隆使单视角教师开销降 16x。",
            summary_en="Computes 16x teacher-cost amortization per student view under EAT M=16 clone distillation.",
            section="§5.4",
            kernel="vol1_v3_exercises",
        ),
        # Ch06 (4): V3-E06-09..12
        ExerciseSpec(
            id="V3-E06-09",
            tier=2,
            title_zh="CTC 对数域前后向解析梯度与前缀束搜索反例验证",
            title_en="CTC Log-Domain Analytic Gradient & Prefix Beam Counterexample",
            equations=("Eq. 6-1", "Eq. 6-2"),
            epistemic="exact",
            fn=_run_v3_e06_09,
            summary_zh="复现 Z=0.75, gamma_1(a)=2/3, dL/dz=-1/6 解析梯度及贪心空串 vs 前缀束 0.56 反例。",
            summary_en="Reproduces Z=0.75, gamma_1(a)=2/3, dL/dz=-1/6 analytic gradient and greedy-empty vs 0.56 prefix-beam counterexample.",
            section="§6.1",
            kernel="codes/kernels/g09_ctc_forward_backward.py",
        ),
        ExerciseSpec(
            id="V3-E06-10",
            tier=3,
            title_zh="外部 LM 浅融合与 ILME 扣除及过度扣除幻觉警报",
            title_en="Shallow Fusion, ILME Subtraction & Over-Subtraction Alarm",
            equations=("Eq. 6-3", "Eq. 6-4"),
            epistemic="exact",
            fn=_run_v3_e06_10,
            summary_zh="验证均衡 ILME (0.4, 0.5) 翻转同音排序 (y2=-1.55 > y1=-4.1) 及过扣 (0.8, 0.2) 幻觉胜出 (y3=1.4) 警报。",
            summary_en="Verifies balanced ILME (0.4, 0.5) flips homophone ranking (y2=-1.55 > y1=-4.1) and over-subtraction (0.8, 0.2) triggers hallucination winner (y3=1.4) alarm.",
            section="§6.2",
            kernel="codes/kernels/g11_shallow_fusion_ilme.py",
        ),
        ExerciseSpec(
            id="V3-E06-11",
            tier=3,
            title_zh="Pruned RNN-T 剪枝与 TDT <blank> 禁 d=0 重归一",
            title_en="Pruned RNN-T Bounds & TDT Blank d=0 Ban Renormalization",
            equations=("Eq. 6-5", "Eq. 6-6"),
            epistemic="exact",
            fn=_run_v3_e06_11,
            summary_zh="核验 TDT [4,3,1] 对 <blank> 禁 d=0 重归一为 [0, 0.75, 0.25] 及 Pruned RNN-T 精度。",
            summary_en="Verifies TDT [4,3,1] blank renormalization [0, 0.75, 0.25] with d=0 banned and Pruned RNN-T loss accuracy.",
            section="§6.3",
            kernel="codes/kernels/g12_pruned_rnnt_tdt.py",
        ),
        ExerciseSpec(
            id="V3-E06-12",
            tier=4,
            title_zh="Whisper 30s Seek 推进状态机与三阀防幻觉回退",
            title_en="Whisper 30s Seek State Machine & Three-Gate Fallback",
            equations=("Eq. 6-7",),
            epistemic="exact",
            fn=_run_v3_e06_12,
            summary_zh="验证 42s 截断推至 seek=2650、12 遍复读 CR>2.4 触发升温回退与零位移兜底守卫。",
            summary_en="Verifies 42s truncated seek=2650, 12x repetition CR>2.4 fallback, and zero-delta infinite-loop guard.",
            section="§6.4",
            kernel="codes/kernels/g13_whisper_seek_window.py",
        ),
        # Ch07 (8): V3-E07-05..12
        ExerciseSpec(
            id="V3-E07-05",
            tier=1,
            title_zh="Whisper-large-v3-turbo 仓内配置 32/4 层非对称核验",
            title_en="Whisper-large-v3-turbo Repo Config 32/4 Layer Asymmetry Audit",
            equations=("Eq. 7-1",),
            epistemic="exact",
            fn=_run_v3_e07_05,
            summary_zh="解析 03_whisper_large_v3_turbo_config.json，确认 32 编码层 / 4 解码层 (8x 压缩)。",
            summary_en="Parses 03_whisper_large_v3_turbo_config.json confirming 32 encoder / 4 decoder layers (8x decoder reduction).",
            section="§7.1",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E07-06",
            tier=1,
            title_zh="Parakeet-TDT-0.6B-v3 仓内配置持续时间集合与跳帧校验",
            title_en="Parakeet-TDT-0.6B-v3 Repo Config Duration Set & Skip Audit",
            equations=("Eq. 7-2",),
            epistemic="exact",
            fn=_run_v3_e07_06,
            summary_zh="解析 04_parakeet_tdt_0_6b_v3_config.json，核验 durations=[0..4]、8193 词表与 128-Mel。",
            summary_en="Parses 04_parakeet_tdt_0_6b_v3_config.json verifying durations=[0..4], 8193 vocab, and 128-Mel.",
            section="§7.2",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E07-07",
            tier=2,
            title_zh="Qwen3-ASR-1.7B 仓内配置 AuT 编码器与 Thinker GQA 核验",
            title_en="Qwen3-ASR-1.7B Repo Config AuT Encoder & Thinker GQA Audit",
            equations=("Eq. 7-3",),
            epistemic="exact",
            fn=_run_v3_e07_07,
            summary_zh="解析 16_qwen3_asr_1_7b_config.json，核对 AuT 24 层/1024 维与 Thinker 28 层 GQA 规格。",
            summary_en="Parses 16_qwen3_asr_1_7b_config.json checking 24-layer AuT encoder and 28-layer Thinker GQA specs.",
            section="§7.3",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E07-08",
            tier=2,
            title_zh="Voxtral-Mini-4B-Realtime 仓内配置流式延迟 Token 算账",
            title_en="Voxtral-Mini-4B-Realtime Repo Config Streaming Delay Ledger",
            equations=("Eq. 7-4",),
            epistemic="exact",
            fn=_run_v3_e07_08,
            summary_zh="解析 18_voxtral_mini_4b_realtime_2602_config.json，算得 6 x 80 ms = 480 ms 默认流式延迟。",
            summary_en="Parses 18_voxtral_mini_4b_realtime_2602_config.json deriving 6 x 80 ms = 480 ms default streaming delay.",
            section="§7.4",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E07-09",
            tier=2,
            title_zh="SenseVoice-Small 与多款 ASR 标本跨范式配置对照",
            title_en="Cross-Paradigm ASR Specimen Config Audit (SenseVoice / AED / TDT / LLM)",
            equations=("Eq. 7-5",),
            epistemic="exact",
            fn=_run_v3_e07_09,
            summary_zh="联合解析 SenseVoice YAML 与 3 份 JSON 标本，校验 50+20 SANM 块与 128-Mel 统一前端。",
            summary_en="Jointly audits SenseVoice YAML and 3 JSON specimens verifying 50+20 SANM blocks and unified 128-Mel front-end.",
            section="§7.5",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E07-10",
            tier=3,
            title_zh="Voxtral-Realtime 延迟条件化步进映射 (240 / 480 / 960 ms)",
            title_en="Voxtral-Realtime Delay-Conditioned Step Mapping (240/480/960 ms)",
            equations=("Eq. 7-6",),
            epistemic="exact",
            fn=_run_v3_e07_10,
            summary_zh="将 240/480/960 ms 延迟映射为 3/6/12 步 80 ms 偏移并验证正弦延迟嵌入可区分性。",
            summary_en="Maps 240/480/960 ms delays to 3/6/12 steps at 80 ms and verifies distinct sinusoidal delay embeddings.",
            section="§7.6",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E07-11",
            tier=3,
            title_zh="Granite / 纯 NAR 单步并行解码与 AR 长度延迟对比",
            title_en="Pure NAR Single-Step Decoding vs AR Output-Length Scaling",
            equations=("Eq. 7-7",),
            epistemic="exact",
            fn=_run_v3_e07_11,
            summary_zh="对比 NAR 固定 1 步与 AR L=10/30/60 步端到端时延，计算输出增长带来的加速比。",
            summary_en="Compares fixed 1-step NAR vs L=10/30/60 AR latency and computes end-to-end speedup scaling.",
            section="§7.7",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E07-12",
            tier=4,
            title_zh="主流 10 强 ASR 错词率-延迟-显存 Pareto 前沿提取",
            title_en="10-Model ASR WER-Latency-VRAM Pareto Frontier Extraction",
            equations=("Eq. 7-8",),
            epistemic="exact",
            fn=_run_v3_e07_12,
            summary_zh="对 10 组确定性 ASR 性能剖面执行三维非支配排序，分离 Pareto 前沿与严格被支配方案。",
            summary_en="Performs 3D non-dominated sorting over 10 ASR profiles to separate Pareto frontier from strictly dominated models.",
            section="§7.8",
            kernel="vol1_v3_exercises",
        ),
        # Ch08 (5): V3-E08-08..12
        ExerciseSpec(
            id="V3-E08-08",
            tier=1,
            title_zh="ASR 14 类系统性误识归因分类器与分布守恒检查",
            title_en="14-Class ASR Error Taxonomy Classifier & Count Conservation",
            equations=("Eq. 8-1",),
            epistemic="exact",
            fn=_run_v3_e08_08,
            summary_zh="对 14 类规范 ASR 误识标签执行确定性计数归因并校验样本总数守恒。",
            summary_en="Performs deterministic attribution across 14 canonical ASR error classes and verifies sample count conservation.",
            section="§8.1",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E08-09",
            tier=2,
            title_zh="逆文本归一化 ITN 数字守恒安全守卫校验",
            title_en="Inverse Text Normalization (ITN) Digit-Conservation Guard",
            equations=("Eq. 8-2",),
            epistemic="exact",
            fn=_run_v3_e08_09,
            summary_zh="检验 11 位口述电话号 ITN 的无损放行与丢尾零篡改拦截。",
            summary_en="Verifies lossless pass-through for 11-digit spoken phone ITN and rejection of digit-dropping corruption.",
            section="§8.2",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E08-10",
            tier=3,
            title_zh="TCPGen 前缀树热词偏置与 <OOB> 逃生门概率守恒",
            title_en="TCPGen Prefix-Trie Hotword Biasing & <OOB> Escape Conservation",
            equations=("Eq. 8-3", "Eq. 8-4"),
            epistemic="exact",
            fn=_run_v3_e08_10,
            summary_zh="校验热词混合锚点 P_final=0.455、全词表和 1.0 及 G14 活跃热词与 <OOB> 逃生路径。",
            summary_en="Verifies hotword blend P_final=0.455, full-vocab sum 1.0, and G14 active hotword vs <OOB> escape paths.",
            section="§8.3",
            kernel="codes/kernels/g14_tcpgen_trie_bias.py",
        ),
        ExerciseSpec(
            id="V3-E08-11",
            tier=3,
            title_zh="CTC-Viterbi 强制对齐禁跨 <blank> 规则验证 ('aa' vs 'ab')",
            title_en="CTC-Viterbi Forced Alignment Blank-Skip Constraint ('aa' vs 'ab')",
            equations=("Eq. 8-5",),
            epistemic="exact",
            fn=_run_v3_e08_11,
            summary_zh="复现 'aa' 4 帧最优路径 [0,1,2,3] 总分 -4.0，并对比异字 'ab' 允许跨 <blank> 优势。",
            summary_en="Reproduces 'aa' 4-frame optimal path [0,1,2,3] (score -4.0) and contrasts distinct 'ab' blank-skip gain.",
            section="§8.4",
            kernel="codes/kernels/g15_ctc_viterbi_forced_align.py",
        ),
        ExerciseSpec(
            id="V3-E08-12",
            tier=4,
            title_zh="流式语音同传 Wait-k Average Lagging (AL) 闭式计算",
            title_en="Wait-k Streaming Speech Translation Average Lagging (AL)",
            equations=("Eq. 8-6",),
            epistemic="exact",
            fn=_run_v3_e08_12,
            summary_zh="计算 Wait-1/3/5 在等长序列上的精确 AL 值 (1.0/3.0/5.0 步) 与单调延迟增长。",
            summary_en="Computes exact AL (1.0/3.0/5.0 steps) for Wait-1/3/5 on equal-length streams and checks monotone growth.",
            section="§8.5",
            kernel="vol1_v3_exercises",
        ),
        # Ch09 (4): V3-E09-09..12
        ExerciseSpec(
            id="V3-E09-09",
            tier=2,
            title_zh="声纹验证 EER vs minDCF 分离、AS-Norm 与 AAM-Softmax",
            title_en="Speaker Verification EER vs minDCF, AS-Norm & AAM-Softmax",
            equations=("Eq. 9-1", "Eq. 9-2"),
            epistemic="exact",
            fn=_run_v3_e09_09,
            summary_zh="复现 EER=25% (DCF=1.25) 与最优阈值 0.55 处 minDCF=0.25、AS-Norm=3.5 及 AAM 角度间隔效应。",
            summary_en="Reproduces EER=25% (DCF=1.25), minDCF=0.25 at threshold 0.55, AS-Norm=3.5, and AAM margin loss increase.",
            section="§9.1",
            kernel="codes/kernels/g16_speaker_aam_asnorm_eer.py",
        ),
        ExerciseSpec(
            id="V3-E09-10",
            tier=3,
            title_zh="Powerset 7 类编码、Hungarian cpWER 与含重叠 DER",
            title_en="Powerset 7-Class Coding, Hungarian cpWER & Overlap-Aware DER",
            equations=("Eq. 9-3", "Eq. 9-4"),
            epistemic="exact",
            fn=_run_v3_e09_10,
            summary_zh="核验 3 说话人 Powerset 7 类编码、Hungarian 最优排列 cpWER=25% 与 4s 含重叠 DER=75%。",
            summary_en="Verifies 3-speaker 7-class Powerset coding, Hungarian cpWER=25%, and overlap-aware DER=75% on 4s audio.",
            section="§9.2",
            kernel="codes/kernels/g17_powerset_diar_cpwer_der.py",
        ),
        ExerciseSpec(
            id="V3-E09-11",
            tier=3,
            title_zh="个性化语音增强 PSE 注册声纹余弦门控与 SIR 增益",
            title_en="Personalized Speech Enhancement (PSE) Enrollment Gating & SIR Gain",
            equations=("Eq. 9-5",),
            epistemic="mechanistic_toy",
            fn=_run_v3_e09_11,
            summary_zh="对比目标与干扰说话人注册余弦门控响应，量化目标保留 (>95%) 与信干比提升。",
            summary_en="Compares target vs interferer enrollment cosine gate responses, quantifying >95% target retention and SIR gain.",
            section="§9.3",
            kernel="vol1_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E09-12",
            tier=4,
            title_zh="AVSR Whisper-Flamingo 零初始化门控融合与 YAML 标本核验",
            title_en="AVSR Whisper-Flamingo Zero-Init Tanh Gate & YAML Specimen Audit",
            equations=("Eq. 9-6",),
            epistemic="exact",
            fn=_run_v3_e09_12,
            summary_zh="验证 alpha_g=0 时 tanh(0)=0 保纯音频等价且 sech^2(0)=1 梯度非零，并核验仓内 YAML。",
            summary_en="Verifies alpha_g=0 yields tanh(0)=0 audio-only parity with nonzero sech^2(0)=1 gradient plus repo YAML check.",
            section="§9.4",
            kernel="vol1_v3_exercises",
        ),
    )
    return ChapterCLI(
        chapter_id="vol1_v3",
        title_zh="第一卷 v3.0 隔离高速习题集（Ch02–Ch09，41 题）",
        title_en="Volume 1 v3.0 Isolated Fast Exercise Suite (Ch02-Ch09, 41 Exercises)",
        specs=specs,
    )


CLI = build_cli()

if __name__ == "__main__":
    CLI.run()
