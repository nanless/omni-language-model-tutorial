"""Chapter 2 student micro-lab registry (E02-01, E02-05)."""
from __future__ import annotations

from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
from codes.chapters.ch00.core.math_foundations import (
    conv1d_receptive_field,
    hz_to_mel_htk,
    mel_filterbank,
    mel_to_hz_htk,
)
from codes.chapters.ch02.core.receptive_field import (
    analyze_conv2d_chain,
    mel_rf_to_waveform_samples,
)
from codes.chapters.ch02.core.stft_mel import (
    compare_htk_slaney,
    hz_to_mel_slaney,
    mel_filterbank_slaney,
    mel_to_hz_slaney,
)
from . import stubs as _stubs


def student_run_e02_01(*, n_mels: int = 128, trace: bool = False) -> dict[str, Any]:
    nm = int(n_mels)
    empty_256, slaney_empty_256 = _stubs.todo_e02_01_empty_mel_bands(16000, 256, nm, 0.0, 8000.0)
    empty_400, slaney_empty_400 = _stubs.todo_e02_01_empty_mel_bands(16000, 400, nm, 0.0, 8000.0)
    empty_512, slaney_empty_512 = _stubs.todo_e02_01_empty_mel_bands(16000, 512, nm, 0.0, 8000.0)
    empty_1024, slaney_empty_1024 = _stubs.todo_e02_01_empty_mel_bands(16000, 1024, nm, 0.0, 8000.0)
    htk_edges = mel_to_hz_htk(np.linspace(float(hz_to_mel_htk(0.0)), float(hz_to_mel_htk(8000.0)), nm + 2))
    slaney_edges = mel_to_hz_slaney(np.linspace(float(hz_to_mel_slaney(0.0)), float(hz_to_mel_slaney(8000.0)), nm + 2))
    htk_low_step_hz = float(htk_edges[1] - htk_edges[0])
    htk_first_width_hz = float(htk_edges[2] - htk_edges[0])
    slaney_low_step_hz = float(slaney_edges[1] - slaney_edges[0])
    slaney_first_width_hz = float(slaney_edges[2] - slaney_edges[0])
    cmp = compare_htk_slaney(sample_rate=16000, n_fft=1024, n_mels=nm, f_min=0.0, f_max=8000.0)
    if trace:
        print(f"[E02-01] n_mels={nm} HTK empty 400={empty_400}")
    return {
        "df_256_hz": 16000.0 / 256.0,
        "df_400_hz": 16000.0 / 400.0,
        "df_1024_hz": 16000.0 / 1024.0,
        "low_band_step_hz": round(htk_first_width_hz, 4),
        "htk_low_step_hz": round(htk_low_step_hz, 4),
        "htk_first_width_hz": round(htk_first_width_hz, 4),
        "slaney_low_step_hz": round(slaney_low_step_hz, 4),
        "slaney_first_width_hz": round(slaney_first_width_hz, 4),
        "empty_filters_nfft256": int(empty_256),
        "df_512_hz": 16000.0 / 512,
        "empty_filters_nfft400": int(empty_400),
        "empty_filters_nfft512": int(empty_512),
        "empty_filters_nfft1024": int(empty_1024),
        "slaney_empty_nfft256": int(slaney_empty_256),
        "slaney_empty_nfft400": int(slaney_empty_400),
        "slaney_empty_nfft512": int(slaney_empty_512),
        "slaney_empty_nfft1024": int(slaney_empty_1024),
        "slaney_white_hi_lo_ratio": round(cmp["slaney_white_noise_hi_lo_ratio"], 3),
        "htk_white_hi_lo_ratio": round(cmp["htk_white_noise_hi_lo_ratio"], 3),
    }


def _ref_e02_01(*, n_mels: int = 128) -> dict[str, Any]:
    nm = int(n_mels)
    empty_htk = {}
    empty_slaney = {}
    for n_fft in (256, 400, 512, 1024):
        fb_h = mel_filterbank(16000, n_fft, n_mels=nm, f_min=0.0, f_max=8000.0)
        fb_s = mel_filterbank_slaney(16000, n_fft, n_mels=nm, f_min=0.0, f_max=8000.0, area_norm=True)
        empty_htk[n_fft] = int(np.sum(np.sum(fb_h, axis=1) <= 1e-12))
        empty_slaney[n_fft] = int(np.sum(np.sum(fb_s, axis=1) <= 1e-12))
    htk_edges = mel_to_hz_htk(np.linspace(float(hz_to_mel_htk(0.0)), float(hz_to_mel_htk(8000.0)), nm + 2))
    slaney_edges = mel_to_hz_slaney(np.linspace(float(hz_to_mel_slaney(0.0)), float(hz_to_mel_slaney(8000.0)), nm + 2))
    htk_low_step_hz = float(htk_edges[1] - htk_edges[0])
    htk_first_width_hz = float(htk_edges[2] - htk_edges[0])
    slaney_low_step_hz = float(slaney_edges[1] - slaney_edges[0])
    slaney_first_width_hz = float(slaney_edges[2] - slaney_edges[0])
    cmp = compare_htk_slaney(sample_rate=16000, n_fft=1024, n_mels=nm, f_min=0.0, f_max=8000.0)
    return {
        "df_256_hz": 16000.0 / 256.0,
        "df_400_hz": 16000.0 / 400.0,
        "df_1024_hz": 16000.0 / 1024.0,
        "low_band_step_hz": round(htk_first_width_hz, 4),
        "htk_low_step_hz": round(htk_low_step_hz, 4),
        "htk_first_width_hz": round(htk_first_width_hz, 4),
        "slaney_low_step_hz": round(slaney_low_step_hz, 4),
        "slaney_first_width_hz": round(slaney_first_width_hz, 4),
        "empty_filters_nfft256": empty_htk[256],
        "df_512_hz": 16000.0 / 512,
        "empty_filters_nfft400": empty_htk[400],
        "empty_filters_nfft512": empty_htk[512],
        "empty_filters_nfft1024": empty_htk[1024],
        "slaney_empty_nfft256": empty_slaney[256],
        "slaney_empty_nfft400": empty_slaney[400],
        "slaney_empty_nfft512": empty_slaney[512],
        "slaney_empty_nfft1024": empty_slaney[1024],
        "slaney_white_hi_lo_ratio": round(cmp["slaney_white_noise_hi_lo_ratio"], 3),
        "htk_white_hi_lo_ratio": round(cmp["htk_white_noise_hi_lo_ratio"], 3),
    }


def student_run_e02_05(*, n_stages: int = 4, trace: bool = False) -> dict[str, Any]:
    ns = int(n_stages)
    cum_stride, mel_rf, wav_rf_samples = _stubs.todo_e02_05_conv_rf_and_waveform_span(
        n_stages=ns, stft_win=400, stft_hop=160
    )
    aut_layers_1d = [(3, 2, 1)] * ns
    _, aut_f = analyze_conv2d_chain([((3, 3), (2, 2), (1, 1))] * ns, mode="centered")
    ch00_s, ch00_rf = conv1d_receptive_field(aut_layers_1d)
    wav_hop_samples = cum_stride * 160
    if trace:
        print(f"[E02-05] n_stages={ns} stride={cum_stride}x")
    return {
        "mel_stride": int(cum_stride),
        "mel_rf_frames": int(mel_rf),
        "freq_rf_bins": int(aut_f.receptive_field),
        "frame_rate_hz": round(100.0 / cum_stride, 4),
        "frame_hop_ms": round(wav_hop_samples / 16.0, 2),
        "rf_waveform_samples": int(wav_rf_samples),
        "rf_waveform_ms": round(wav_rf_samples / 16.0, 2),
        "overlap_ms": round((wav_rf_samples - wav_hop_samples) / 16.0, 2),
        "matches_ch00": bool(cum_stride == ch00_s and mel_rf == ch00_rf),
    }


def _ref_e02_05(*, n_stages: int = 4) -> dict[str, Any]:
    ns = int(n_stages)
    aut_layers_1d = [(3, 2, 1)] * ns
    aut_t, aut_f = analyze_conv2d_chain([((3, 3), (2, 2), (1, 1))] * ns, mode="centered")
    ch00_s, ch00_rf = conv1d_receptive_field(aut_layers_1d)
    wav_rf_samples = mel_rf_to_waveform_samples(aut_t.receptive_field, stft_win_samples=400, stft_hop_samples=160)
    wav_hop_samples = aut_t.cum_stride * 160
    return {
        "mel_stride": aut_t.cum_stride,
        "mel_rf_frames": aut_t.receptive_field,
        "freq_rf_bins": aut_f.receptive_field,
        "frame_rate_hz": round(100.0 / aut_t.cum_stride, 4),
        "frame_hop_ms": round(wav_hop_samples / 16.0, 2),
        "rf_waveform_samples": wav_rf_samples,
        "rf_waveform_ms": round(wav_rf_samples / 16.0, 2),
        "overlap_ms": round((wav_rf_samples - wav_hop_samples) / 16.0, 2),
        "matches_ch00": (aut_t.cum_stride == ch00_s and aut_t.receptive_field == ch00_rf),
    }


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E02-01": StudentTaskSpec(
        id="E02-01",
        stub_file="codes/chapters/ch02/student/stubs.py",
        todo_fn_name="todo_e02_01_empty_mel_bands",
        fn=student_run_e02_01,
        ref_param_fn=_ref_e02_01,
        params=(
            ParamSpec(
                name="n_mels",
                kind="int",
                default=128,
                min_val=20,
                max_val=256,
                desc_zh="梅尔滤波器通道数",
                desc_en="Number of triangular Mel filterbank channels.",
            ),
        ),
        goal_zh="统计不同 FFT 网格下 HTK 与 Slaney 梅尔滤波器组的空带数量。",
        goal_en="Count empty triangular Mel filter bands for HTK and Slaney scales across FFT grids.",
        hint_zh="当 FFT 频率间距大于低频三角带宽度时，该梅尔通道行和为零。",
        hint_en="When FFT bin spacing exceeds a low-frequency Mel triangle width, that filter row sum vanishes.",
    ),
    "E02-05": StudentTaskSpec(
        id="E02-05",
        stub_file="codes/chapters/ch02/student/stubs.py",
        todo_fn_name="todo_e02_05_conv_rf_and_waveform_span",
        fn=student_run_e02_05,
        ref_param_fn=_ref_e02_05,
        params=(
            ParamSpec(
                name="n_stages",
                kind="int",
                default=4,
                min_val=1,
                max_val=6,
                desc_zh="Conv2D 下采样级数",
                desc_en="Number of stacked (k=3, s=2) Conv2D downsampling stages.",
            ),
        ),
        goal_zh="递推多层 (k=3, s=2) 卷积下采样步长、梅尔帧感受野与原始波形跨度。",
        goal_en="Compute cumulative stride, Mel-frame RF, and waveform span for stacked (k=3, s=2) conv layers.",
        hint_zh="先在梅尔帧网格上递推 RF，再用 stft_win + (rf - 1) * stft_hop 映射回采样点。",
        hint_en="Recurse RF on the Mel-frame grid first, then map to waveform samples via stft_win + (rf - 1) * stft_hop.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
