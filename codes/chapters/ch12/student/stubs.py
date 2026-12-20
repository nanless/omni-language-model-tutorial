"""Student TODO stubs for Chapter 12 (Real-Time Voice-to-Voice Systems & Economics).

Implement each ``todo_*`` function using pure Python / NumPy. Do NOT import
target solution functions from ``codes.chapters.ch12.core``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

try:
    from codes.chapters.ch00.cli_runner import StudentTodoError
except ImportError:

    class StudentTodoError(NotImplementedError):
        """Raised when a student micro-lab TODO function is not yet implemented."""

        def __init__(
            self,
            todo_id: str,
            *,
            equation: str = "",
            hint_zh: str = "",
            hint_en: str = "",
            expected_contract: str = "",
        ) -> None:
            self.todo_id = todo_id
            self.equation = equation
            self.hint_zh = hint_zh
            self.hint_en = hint_en
            self.expected_contract = expected_contract
            msg = f"[{todo_id}] Not implemented yet."
            if equation:
                msg += f" Equation: {equation}"
            if hint_en:
                msg += f" Hint: {hint_en}"
            super().__init__(msg)


def todo_e12_01_v2v_latency_budget(
    cascade_typical: Sequence[tuple[str, float, float, float]],
    cascade_opt: Sequence[tuple[str, float, float, float]],
    native_s2s: Sequence[tuple[str, float, float, float]],
) -> dict[str, float]:
    """E12-01: Sum shifted-lognormal stage medians across three voice agent paradigms.

    Each stage tuple is ``(name, floor_ms, median_excess_ms, sigma_ln)``.

    Args:
        cascade_typical: Typical cascade topology stages (already scaled).
        cascade_opt: Optimized cascade topology stages.
        native_s2s: Native S2S topology stages (already scaled).
    """
    raise StudentTodoError(
        "E12-01",
        equation=(
            "stage_median_k = floor_ms_k + median_excess_ms_k; "
            "sum_p50 = sum_k stage_median_k; "
            "reduction_pct = 100 * (1 - native_s2s_sum_p50 / cascade_typical_sum_p50)"
        ),
        hint_zh=(
            "分别对传入的 cascade_typical、cascade_opt 与 native_s2s 三组阶段元组 "
            "(name, floor_ms, median_excess_ms, sigma_ln) 的 floor_ms + median_excess_ms 求和，"
            "各延迟保留 1 位小数，削减百分比保留 2 位小数。"
        ),
        hint_en=(
            "For each topology list of (name, floor_ms, median_excess_ms, sigma_ln) tuples, "
            "sum floor_ms + median_excess_ms. Round the three latency sums to 1 decimal and "
            "s2s_vs_typical_reduction_pct to 2 decimals."
        ),
        expected_contract=(
            "dict with float keys: cascade_typical_sum_p50_ms, cascade_opt_sum_p50_ms, "
            "native_s2s_sum_p50_ms, s2s_vs_typical_reduction_pct"
        ),
    )


def todo_e12_05_opus_causal_linear_plc(
    clean_pcm: np.ndarray,
    loss_mask: np.ndarray,
    frame_samples: int,
    *,
    sample_rate: int = 16000,
) -> dict[str, np.ndarray]:
    """E12-05: Reconstruct zero-fill and causal autocorrelation-gated linear PLC waveforms.

    The caller computes SNR (dB), LSD (dB), and frame-boundary click MSE reduction
    on the returned waveforms against ``clean_pcm`` using ``loss_mask``.

    Args:
        clean_pcm: 1D float64 clean speech probe waveform of shape (N,).
        loss_mask: 1D bool array of shape (N // frame_samples,) marking dropped frames.
        frame_samples: Number of samples per packet frame (e.g., 320 for 20 ms at 16 kHz).
        sample_rate: Audio sampling rate in Hz (default 16000).
    """
    raise StudentTodoError(
        "E12-05",
        equation=(
            "fade_n = min(32, frame_samples // 4), fade_in = linspace(0, 1, fade_n), fade_out = 1 - fade_in; "
            "voiced (periodicity >= 0.45): extrap = tile(hist[-lag:], ceil(L/lag)+1)[:L] * (0.80**(c-1)) * (1 - 0.20*t_u); "
            "unvoiced: extrap = hist[-1] * exp(-8.0*t_u) * (0.5**(c-1)); "
            "left_edge: extrap[:fade_n] -= (extrap[0] - y[s0-1]) * fade_out"
        ),
        hint_zh=(
            "1) zerofill_pcm: 复制 clean_pcm，将 loss_mask[f]=True 的帧置零；"
            "2) plc_pcm: 按帧顺序维护连续丢包计数 consecutive。"
            "丢包帧取 hist = y[max(0, s0-L):s0] (若 len<32 或 max|hist|<1e-6 则置零)，"
            "在 lag in [max(16, round(sr/320)), min(len(hist)//2, round(sr/65))] 上做去均值归一化自相关求 (best_lag, max(0, best_corr))；"
            "t_u = linspace(0, 1, L)；周期性>=0.45 时按音高延拓并衰减，否则按指数衰减；"
            "左边界用 fade_out 消除跳变。恢复好帧且前一帧丢包时，对好帧前 fade_n 样本做 "
            "y[s0:s0+fade_n] -= (y[s0] - y[s0-1]) * fade_out。"
        ),
        hint_en=(
            "Build both waveforms from clean_pcm.copy(). "
            "(1) zerofill_pcm sets samples [f*L:(f+1)*L] to 0 where loss_mask[f] is True. "
            "(2) plc_pcm tracks consecutive lost frames c (reset to 0 on received frames). "
            "On a received frame immediately after a loss (c > 0 and f > 0), smooth recovery: "
            "y[s0:s0+fade_n] -= (y[s0] - y[s0-1]) * fade_out. "
            "On a lost frame, take hist=y[max(0,s0-L):s0]; if hist.size < 32 or max(abs(hist)) < 1e-6 "
            "fill zeros, else estimate pitch lag in [max(16, round(sr/320)), min(hist.size//2, round(sr/65))] "
            "via zero-mean normalized autocorrelation dot(a,b)/(sqrt(dot(a,a)*dot(b,b))+1e-12) over "
            "a=centered[:-lag], b=centered[lag:]. With t_u=linspace(0,1,L), apply voiced extrapolation "
            "if periodicity >= 0.45 else unvoiced exponential fade, then remove the left edge gap "
            "extrap[:fade_n] -= (extrap[0] - y[s0-1]) * fade_out."
        ),
        expected_contract=(
            "dict with np.ndarray keys: zerofill_pcm (shape (N,)), plc_pcm (shape (N,))"
        ),
    )


def todo_e12_09_played_ms_context_rollback(
    words: Sequence[dict[str, Any]],
    played_audio_ms: float,
    *,
    tts_rtf: float = 0.15,
    min_word_coverage: float = 0.5,
) -> dict[str, Any]:
    """E12-09: Client-synced played-millisecond context truncation and phantom history audit.

    Args:
        words: Ordered list of word dicts with keys: word (str), start_ms (float),
            end_ms (float), mark_id (str).
        played_audio_ms: Client-reported playback timestamp when user interrupts (ms).
        tts_rtf: Faster-than-real-time TTS synthesis RTF (< 1.0 buffers ahead).
        min_word_coverage: Fraction of a word's duration that must be played to count as heard.
    """
    raise StudentTodoError(
        "E12-09",
        equation=(
            "total_audio_ms = max(w['end_ms']); played_ms = min(total_audio_ms, max(0, played_audio_ms)); "
            "synth_wall_ms = total_audio_ms * tts_rtf; unplayed_buffered_ms = total_audio_ms - played_ms; "
            "word_is_heard: played_ms >= (1 - cov)*start_ms + cov*end_ms; "
            "twilio_mark acked iff max(w['end_ms'] for w with mark_id==m) <= played_ms; "
            "naive_phantom_pct = 100 * (N_total - N_openai_heard) / N_total; "
            "tts_waste_ratio_pct = 100 * (chars_gen - chars_heard) / chars_heard"
        ),
        hint_zh=(
            "分别按 audio_end_ms 覆盖率 (>= min_word_coverage) 与按 twilio_mark 完整播放确认 "
            "统计已听词数。rollback_phantom_words 为写入历史 (即 openai_heard_indices) 与未听词集合的交集大小 (正常为 0)。"
            "注意 tts_waste_ratio_pct 基于字符数 (len(w['word'])) 而非毫秒数。"
        ),
        hint_en=(
            "Clamp played_ms = min(total_audio_ms, max(0.0, played_audio_ms)). "
            "For mode='audio_end_ms', a word is heard iff played_ms >= (1-min_word_coverage)*start_ms "
            "+ min_word_coverage*end_ms. For mode='twilio_mark', acknowledge a mark_id iff "
            "max(end_ms for words sharing mark_id) <= played_ms, then keep words whose mark_id is acked. "
            "Compute naive_phantom_pct over word count and tts_waste_ratio_pct over character count "
            "sum(len(w['word'])). rollback_phantom_words audits openai_heard_indices against unheard "
            "indices (0 when correctly truncated). Round total_audio_ms/synth_wall_ms/unplayed_buffered_ms "
            "to 1 decimal and *_pct to 2 decimals."
        ),
        expected_contract=(
            "dict with keys: total_audio_ms, synth_wall_ms, played_ms, unplayed_buffered_ms, "
            "openai_heard_words (int), twilio_mark_heard_words (int), naive_phantom_pct, "
            "rollback_phantom_words (int), tts_waste_ratio_pct"
        ),
    )
