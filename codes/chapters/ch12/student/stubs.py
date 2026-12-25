"""Student TODO stubs for Chapter 10 (package ch12; Real-Time Voice-to-Voice Systems & Economics).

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
    """E10-01: Sum shifted-lognormal stage medians across three voice agent paradigms.

    Implements the deterministic stage-median sum in Ch. 10 §10.2.2, Eq. (10-3).
    Each stage 4-tuple has shape/types ``(name: str, floor_ms: float,
    median_excess_ms: float, sigma_ln: float)``.

    Args:
        cascade_typical: Sequence of 4-tuples for typical cascade stages (already scaled).
        cascade_opt: Sequence of 4-tuples for optimized cascade stages.
        native_s2s: Sequence of 4-tuples for native S2S stages (already scaled).

    Returns:
        dict[str, float] with keys:
            - ``cascade_typical_sum_p50_ms`` (float, rounded to 1 decimal)
            - ``cascade_opt_sum_p50_ms`` (float, rounded to 1 decimal)
            - ``native_s2s_sum_p50_ms`` (float, rounded to 1 decimal)
            - ``s2s_vs_typical_reduction_pct`` (float, rounded to 2 decimals)
    """
    raise StudentTodoError(
        "E10-01",
        equation=(
            "Ch. 10 §10.2.2, Eq. (10-3), Eq. (10-4): shifted-lognormal stage median P50_i = f_i + m_i, "
            "summed across each topology; relative reduction percentage of native S2S vs. typical cascade."
        ),
        hint_zh=(
            "按式 (10-3) 分别累加 cascade_typical、cascade_opt 与 native_s2s 三组阶段元组 "
            "(name, floor_ms, median_excess_ms, sigma_ln) 中每跳的确定性地板与超额中位数之和。"
            "三个总延迟值保留 1 位小数，native S2S 相对 typical cascade 的削减百分比保留 2 位小数。"
        ),
        hint_en=(
            "Using Eq. (10-3), sum the deterministic floor plus excess median for every stage tuple "
            "in cascade_typical, cascade_opt, and native_s2s (ignore sigma_ln for the median sum). "
            "Compute the percentage reduction of native S2S relative to typical cascade. "
            "Round the three latency sums to 1 decimal place and the reduction percentage to 2 decimals."
        ),
        expected_contract=(
            "dict with float keys: cascade_typical_sum_p50_ms (1 dec), cascade_opt_sum_p50_ms (1 dec), "
            "native_s2s_sum_p50_ms (1 dec), s2s_vs_typical_reduction_pct (2 dec)"
        ),
    )


def todo_e12_05_opus_causal_linear_plc(
    clean_pcm: np.ndarray,
    loss_mask: np.ndarray,
    frame_samples: int,
    *,
    sample_rate: int = 16000,
) -> dict[str, np.ndarray]:
    """E10-05: Reconstruct zero-fill and causal autocorrelation-gated linear PLC waveforms.

    Implements Ch. 10 §10.2.4, Eq. (10-8). The caller computes SNR (dB), LSD (dB),
    and frame-boundary click MSE reduction on the returned waveforms against
    ``clean_pcm`` using ``loss_mask``.

    Args:
        clean_pcm: 1D ``np.ndarray`` of dtype ``float64``, shape ``(N,)``, clean speech probe.
        loss_mask: 1D ``np.ndarray`` of dtype ``bool``, shape ``(N // frame_samples,)``,
            marking dropped packet frames (``True`` = lost).
        frame_samples: Positive ``int`` samples per packet frame (e.g., 320 for 20 ms at 16 kHz).
        sample_rate: ``int`` audio sampling rate in Hz (default 16000).

    Returns:
        dict[str, np.ndarray] with keys:
            - ``zerofill_pcm``: 1D ``float64`` array of shape ``(N,)``
            - ``plc_pcm``: 1D ``float64`` array of shape ``(N,)``
    """
    raise StudentTodoError(
        "E10-05",
        equation=(
            "Ch. 10 §10.2.4, Eq. (10-8): normalized autocorrelation pitch-lag estimation "
            "and voiced/unvoiced gated causal packet-loss concealment with boundary smoothing."
        ),
        hint_zh=(
            "基于 clean_pcm 的两份独立副本分别构造输出："
            "1) zerofill_pcm：将 loss_mask 为 True 的帧全部置零；"
            "2) plc_pcm：按帧顺序维护连续丢包计数 c（收到好帧时清零）。"
            "边界平滑窗口长度 fade_n 取 32 与帧长四分之一中的较小值，使用从 1 线性降至 0 的淡出包络。"
            "若好帧紧跟丢包帧（c > 0 且非首帧），在其前 fade_n 个样本上线性消除左边界阶跃。"
            "对丢包帧，取此前最多一帧长的已重建历史信号；若历史长度不足 32 或峰值幅度低于 1e-6，则填零。"
            "否则在整数滞后区间 [max(16, round(sr/320)), min(hist_len//2, round(sr/65))] 上计算去均值归一化自相关"
            "（分母加 1e-12 防除零，周期性下限截断为 0.0）。"
            "当周期性 >= 0.45（浊音）时，周期性重复历史末尾基音周期至帧长，乘以跨帧衰减 0.80^(c-1) "
            "和帧内从 1.0 线性降至 0.80 的缓降因子；否则（清音）从历史末样本按衰减率 8.0 在归一化帧时间 [0, 1] 上指数衰减，"
            "并乘以跨帧衰减 0.50^(c-1)。最后在丢包帧前 fade_n 个样本上用淡出包络消除左边界与上一帧末样本之间的跳变。"
        ),
        hint_en=(
            "Build both outputs from separate copies of clean_pcm without mutating the input. "
            "(1) zerofill_pcm zeroes every frame where loss_mask is True. "
            "(2) plc_pcm iterates frame by frame while tracking consecutive lost frames c (reset to 0 on received frames). "
            "Set the edge-smoothing length fade_n to min(32, frame_samples // 4) with a linear fade-out ramp from 1 to 0. "
            "On a received frame immediately after a loss (c > 0 and frame index > 0), linearly damp the left-edge jump "
            "over its first fade_n samples. "
            "On a lost frame, inspect up to one preceding frame of reconstructed history; if fewer than 32 samples exist "
            "or peak absolute amplitude is below 1e-6, fill zeros. Otherwise estimate pitch lag over integer lags "
            "[max(16, round(sample_rate / 320)), min(history_len // 2, round(sample_rate / 65))] using zero-mean "
            "normalized autocorrelation with 1e-12 denominator epsilon (clip periodicity below at 0.0). "
            "For voiced frames (periodicity >= 0.45), repeat the trailing pitch cycle across the frame length and apply "
            "consecutive attenuation 0.80^(c - 1) times an intra-frame linear taper from 1.0 to 0.80. "
            "For unvoiced frames (periodicity < 0.45), apply exponential decay from the last history sample with rate 8.0 "
            "over normalized frame time [0, 1] and consecutive attenuation 0.50^(c - 1). "
            "Finally, smooth the concealed frame's left boundary gap relative to the previous reconstructed sample "
            "over fade_n samples using the linear fade-out ramp."
        ),
        expected_contract=(
            "dict with float64 np.ndarray keys: zerofill_pcm (shape (N,)), plc_pcm (shape (N,))"
        ),
    )


def todo_e12_09_played_ms_context_rollback(
    words: Sequence[dict[str, Any]],
    played_audio_ms: float,
    *,
    tts_rtf: float = 0.15,
    min_word_coverage: float = 0.5,
) -> dict[str, Any]:
    """E10-09: Client-synced played-millisecond context truncation and phantom history audit.

    Implements Ch. 10 §10.3.2, Eq. (10-10) and Eq. (10-11).

    Args:
        words: Ordered sequence of word dicts, each containing keys
            ``word`` (``str``), ``start_ms`` (``float``), ``end_ms`` (``float``),
            and ``mark_id`` (``str``).
        played_audio_ms: ``float`` client-reported playback cursor at barge-in (ms).
        tts_rtf: ``float`` TTS synthesis real-time factor (default 0.15; < 1.0 buffers ahead).
        min_word_coverage: ``float`` fraction of a word's duration that must be played
            to count as heard under ``audio_end_ms`` mode (default 0.5, equivalent to midpoint rule).

    Returns:
        dict[str, Any] with keys:
            - ``total_audio_ms`` (float, rounded to 1 decimal)
            - ``synth_wall_ms`` (float, rounded to 1 decimal)
            - ``played_ms`` (float, clamped to ``[0.0, total_audio_ms]``)
            - ``unplayed_buffered_ms`` (float, rounded to 1 decimal)
            - ``openai_heard_words`` (int)
            - ``twilio_mark_heard_words`` (int)
            - ``naive_phantom_pct`` (float, rounded to 2 decimals)
            - ``rollback_phantom_words`` (int)
            - ``tts_waste_ratio_pct`` (float rounded to 2 decimals, or ``None`` if 0 chars heard)
    """
    raise StudentTodoError(
        "E10-09",
        equation=(
            "Ch. 10 §10.3.2, Eq. (10-10)–(10-11): coverage-gated / mark-acknowledged rollback "
            "prefixes and character-based barge-in TTS waste ratio."
        ),
        hint_zh=(
            "取所有词 end_ms 的最大值作为 total_audio_ms，并将 played_audio_ms 裁剪到 [0, total_audio_ms] 得 played_ms。"
            "合成墙钟耗时为 total_audio_ms * tts_rtf，未播缓冲时长为 total_audio_ms - played_ms。"
            "按式 (10-10) 分别统计两种粒度的已听词数："
            "1) audio_end_ms 模式：词的已播占比 >= min_word_coverage（默认 0.5 等价于词中点 <= played_ms）计为已听；"
            "2) twilio_mark 模式：仅当同一 mark_id 下全部词均已播完（最大 end_ms <= played_ms）时确认该标记，"
            "保留属于已确认标记的词。"
            "naive_phantom_pct 为未听词数占总词数的百分比；rollback_phantom_words 为写入历史（即词级已听索引）"
            "与未听索引集合的交集大小（正确回滚时为 0）。"
            "tts_waste_ratio_pct 按字符数（不含空格）计算：(已生成总字符 - 已听字符) / 已听字符 * 100"
            "（若已听字符为 0，则比例未定义，返回 None）。"
            "舍入规范：三个时长项保留 1 位小数，百分比项保留 2 位小数，played_ms 保留裁剪后的浮点数。"
        ),
        hint_en=(
            "Set total_audio_ms to the maximum word end timestamp and clamp played_ms into [0.0, total_audio_ms]. "
            "Synthesis wall time equals total_audio_ms times tts_rtf; unplayed buffered time is total minus clamped played time. "
            "Apply Eq. (10-10) for both truncation granularities: "
            "(1) audio_end_ms mode counts a word as heard iff its played fraction is at least min_word_coverage "
            "(at the default 0.5 this equals the word midpoint being at or before played_ms); "
            "(2) twilio_mark mode acknowledges a mark_id iff every word sharing that mark has finished by played_ms, "
            "and retains words belonging to acknowledged marks. "
            "Compute naive_phantom_pct over word count (unheard / total * 100), rollback_phantom_words as the overlap "
            "between written history indices (the audio_end_ms heard set) and unheard indices (0 when correctly truncated), "
            "and tts_waste_ratio_pct using Eq. (10-11) over word character counts excluding spaces "
            "(undefined / None if zero characters were heard). "
            "Round total_audio_ms, synth_wall_ms, and unplayed_buffered_ms to 1 decimal, and *_pct fields to 2 decimals."
        ),
        expected_contract=(
            "dict with keys: total_audio_ms (float, 1 dec), synth_wall_ms (float, 1 dec), "
            "played_ms (float), unplayed_buffered_ms (float, 1 dec), openai_heard_words (int), "
            "twilio_mark_heard_words (int), naive_phantom_pct (float, 2 dec), "
            "rollback_phantom_words (int), tts_waste_ratio_pct (float 2 dec or None)"
        ),
    )
