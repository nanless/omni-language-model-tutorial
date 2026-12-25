"""Student TODO stubs for Chapter 14 (package ch13; Efficient Inference, Quantization & Edge).

Implement each ``todo_*`` function using pure Python / NumPy. Do NOT import
target solution functions from ``codes.chapters.ch13.core``.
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


def todo_e13_04_hop_normalized_rtf(
    chunk_gen_ms: Sequence[float],
    hop_duration_ms: float = 80.0,
    *,
    jitter_buffer_ms: float = 45.0,
    alpha_asg: float = 0.78,
    header_byte_ms: float = 14.0,
    first_pcm_ms: float = 218.0,
) -> dict[str, Any]:
    """E14-04: Hop-normalized streaming RTF, WAV header trap, stalls, and ASG speedup.

    Implements Ch. 14 §14.1.4, Eq. (14-5) and Eq. (14-6).

    Note on legacy key names:
        ``interruptions_jbuf45``, ``pause_ms_jbuf45``, and ``stalls_jbuf45`` are
        preserved for backward compatibility and always reflect the passed
        ``jitter_buffer_ms`` argument (not hardcoded to 45 ms).

    Args:
        chunk_gen_ms: 1D sequence of per-chunk compute times (``float``, length ``N >= 2``, ms).
        hop_duration_ms: ``float`` new audio hop duration per streaming chunk (ms, ``> 0``).
        jitter_buffer_ms: ``float`` playout jitter buffer absorption window (ms).
        alpha_asg: ``float`` per-token acceptance probability in ``[0, 1]`` for ASG speculative decoding.
        header_byte_ms: ``float`` time-to-first-byte (e.g., WAV header) in ms.
        first_pcm_ms: ``float`` time-to-first-audible-PCM sample in ms.

    Returns:
        dict[str, Any] with keys:
            - ``ttfb_ms`` (float), ``ttfa_ms`` (float), ``header_trap_gap_ms`` (float)
            - ``mean_rtf`` (float, 4 dec), ``rtfx`` (float, 3 dec), ``jitter_mad_ms`` (float, 3 dec)
            - ``late_chunks_no_jbuf`` (int), ``interruptions_no_jbuf`` (int), ``pause_ms_no_jbuf`` (float)
            - ``interruptions_jbuf45`` (int), ``pause_ms_jbuf45`` (float)
            - ``stalls_no_jbuf`` (int), ``max_lateness_ms`` (float, 1 dec), ``stalls_jbuf45`` (int)
            - ``exact_spec_speedup_x`` (float, 3 dec), ``asg_spec_speedup_x`` (float, 3 dec)
    """
    raise StudentTodoError(
        "E14-04",
        equation=(
            "Ch. 14 §14.1.4, Eq. (14-5)–(14-6): hop-normalized RTF / RTFx, inter-chunk latency "
            "jitter MAD, playout deadlines with jitter buffer, and K-step speculative codec speedup."
        ),
        hint_zh=(
            "按式 (14-5) 构造各块到达时刻（首块为 first_pcm_ms，后续逐块累加对应计算耗时），"
            "相邻到达差为 ICL，jitter_mad_ms 为 ICL 围绕其均值的平均绝对偏差。"
            "RTF 必须以 hop_duration_ms 而非重叠窗口为分母；rtfx 为 1 / mean_rtf。"
            "对第 1..N-1 块在 jbuf=0 与 jbuf=jitter_buffer_ms 两种缓冲下计算相对于播放死线"
            "（first_pcm_ms + jbuf + i * hop_duration_ms）的迟到量（容差 1e-9 ms）："
            "固定时钟口径下每次迟到 > 1e-9 计一次 stall/late_chunk 并更新最大迟到；"
            "自适应时钟口径下仅当新迟到超出当前累计 pause_ms 且差值 > 1e-9 时计一次 interruption 并更新 pause_ms。"
            "按式 (14-6) 以 K=4、草稿成本比 0.12 分别在 alpha=0.35（精确匹配）与 alpha=alpha_asg 下计算加速比"
            "（alpha=1.0 时期望接受 token 数取极限 K+1）。"
            "舍入：mean_rtf 保留 4 位，rtfx/jitter_mad_ms/*_speedup_x 保留 3 位，max_lateness_ms 保留 1 位。"
            "兼容说明：键名 *_jbuf45 始终对应当前传入的 jitter_buffer_ms。"
        ),
        hint_en=(
            "Compute header_trap_gap_ms as first_pcm_ms minus header_byte_ms. "
            "Build chunk arrival times starting at first_pcm_ms and adding each subsequent chunk's compute time; "
            "define inter-chunk latencies (ICLs) as consecutive arrival differences and jitter_mad_ms as mean "
            "absolute deviation around the mean ICL (Eq. 14-5). Normalize mean compute time strictly by "
            "hop_duration_ms (not overlapped window length) to get mean_rtf, and invert it for rtfx. "
            "For chunks 1..N-1, evaluate playout deadlines (first_pcm_ms + jbuf + i * hop_duration_ms) under both "
            "zero jitter buffer and the passed jitter_buffer_ms using a 1e-9 ms tolerance: "
            "(a) fixed-clock stalls/late_chunks count every chunk with lateness > 1e-9 and track peak lateness; "
            "(b) adaptive-clock interruptions count only chunks whose lateness exceeds the running pause by > 1e-9, "
            "updating pause to that lateness. "
            "Legacy dict keys interruptions_jbuf45, pause_ms_jbuf45, and stalls_jbuf45 always reflect the passed "
            "jitter_buffer_ms argument. "
            "Compute K=4 speculative codec speedup (Eq. 14-6, draft cost ratio 0.12; limit expected accepted tokens "
            "to K+1 when alpha == 1.0) at alpha=0.35 and alpha=alpha_asg. "
            "Round mean_rtf to 4 decimals, rtfx/jitter_mad_ms/*_speedup_x to 3, and max_lateness_ms to 1."
        ),
        expected_contract=(
            "dict with keys: ttfb_ms, ttfa_ms, header_trap_gap_ms, mean_rtf (4 dec), rtfx (3 dec), "
            "jitter_mad_ms (3 dec), late_chunks_no_jbuf (int), interruptions_no_jbuf (int), "
            "pause_ms_no_jbuf (float), interruptions_jbuf45 (int), pause_ms_jbuf45 (float), "
            "stalls_no_jbuf (int), max_lateness_ms (1 dec), stalls_jbuf45 (int), "
            "exact_spec_speedup_x (3 dec), asg_spec_speedup_x (3 dec)"
        ),
    )


def todo_e13_07_hetero_quant_sqnr(
    sine_wave: np.ndarray,
    act_relu: np.ndarray,
    w_out: np.ndarray,
    *,
    bits_low: int = 4,
) -> dict[str, float]:
    """E14-07: Uniform quantization SQNR (6.02B+1.76), asymmetric ReLU, and per-channel rescue.

    Implements Ch. 14 §14.3.1, Eq. (14-9), Eq. (14-10), and Eq. (14-11).

    Note on legacy key names:
        ``sin_int4_sqnr_db``, ``relu_int4_sym_sqnr_db``, and ``relu_int4_asym_sqnr_db``
        are preserved for backward compatibility and always reflect the passed
        ``bits_low`` argument (not hardcoded to 4 bits).

    Args:
        sine_wave: 1D ``np.ndarray`` of dtype ``float64``, shape ``(4096,)``, endpoint=False sinusoid.
        act_relu: 1D ``np.ndarray`` of dtype ``float64``, shape ``(2048,)``, non-negative ReLU activations.
        w_out: 2D ``np.ndarray`` of dtype ``float64``, shape ``(32, 64)``, weight matrix with outlier row 0.
        bits_low: ``int`` low bit-width in ``[2, 16]`` (default 4).

    Returns:
        dict[str, float] with all 8 values rounded to 2 decimals:
            - ``sin_int8_sqnr_db``, ``sin_int8_pcm_theory_db``, ``sin_int4_sqnr_db``
            - ``relu_int4_sym_sqnr_db``, ``relu_int4_asym_sqnr_db``
            - ``outlier_per_tensor_sqnr_db``, ``outlier_per_channel_sqnr_db``, ``per_channel_gain_db``
    """
    raise StudentTodoError(
        "E14-07",
        equation=(
            "Ch. 14 §14.3.1, Eq. (14-9)–(14-11): symmetric signed uniform quantization, "
            "asymmetric unsigned affine quantization with zero-point, and SQNR / PCM 6.02B+1.76 dB."
        ),
        hint_zh=(
            "按式 (14-9) 实现对称有符号均匀量化（整数范围 [-(2^(B-1)-1), +(2^(B-1)-1)]，步长下限 1e-12，"
            "先按四舍六入五成双取整再截断并反量化）。"
            "按式 (14-10) 实现非对称无符号仿射量化（整数范围 [0, 2^B-1]，上下界须包含物理零点 0；"
            "若区间跨度为零则置步长 1.0、零点 0，否则按四舍六入五成双计算零点并截断，"
            "量化时先对缩放值取整再加零点并截断，最后反量化）。"
            "按式 (14-11) 计算 SQNR（dB）以及 8-bit 正弦波 PCM 理论值 6.0206*B + 1.7609 dB。"
            "对 w_out (C_out x C_in) 对比 per-tensor（单一步长）与 per-channel（沿 axis=0 每行独立步长）"
            "的对称量化 SQNR 及其增益差。全部 8 个返回值保留 2 位小数。"
            "兼容说明：键名 *_int4_* 始终对应当前传入的 bits_low。"
        ),
        hint_en=(
            "Implement symmetric signed uniform quantization (Eq. 14-9) onto [-(2^(B-1)-1), +(2^(B-1)-1)] "
            "with scale floored at 1e-12, round-half-to-even before clipping, and float64 dequantization. "
            "Implement asymmetric unsigned affine quantization (Eq. 14-10) onto [0, 2^B-1] over a range "
            "forced to include physical zero; when the range is zero use scale 1.0 and zero-point 0, "
            "otherwise round-half-to-even for both the clamped zero-point and the scaled values before "
            "adding the zero-point and clipping. "
            "Evaluate SQNR in dB (Eq. 14-11) for 8-bit sine wave (plus theoretical PCM limit 6.0206*8 + 1.7609 dB), "
            "bits_low sine wave, bits_low ReLU (symmetric vs. asymmetric), and w_out (per-tensor vs. per-channel "
            "along axis 0, one scale per output row) along with per_channel_gain_db = per_channel - per_tensor. "
            "Legacy dict keys *_int4_* always reflect the passed bits_low argument. Round all 8 outputs to 2 decimals."
        ),
        expected_contract=(
            "dict with float keys (all rounded to 2 dec): sin_int8_sqnr_db, sin_int8_pcm_theory_db, "
            "sin_int4_sqnr_db, relu_int4_sym_sqnr_db, relu_int4_asym_sqnr_db, "
            "outlier_per_tensor_sqnr_db, outlier_per_channel_sqnr_db, per_channel_gain_db"
        ),
    )
