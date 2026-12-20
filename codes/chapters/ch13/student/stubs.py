"""Student TODO stubs for Chapter 13 (Efficient Inference, Quantization & Edge).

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
    """E13-04: Hop-normalized streaming RTF, WAV header trap, stalls, and ASG speedup.

    Args:
        chunk_gen_ms: 1D sequence of per-chunk compute times in ms.
        hop_duration_ms: New audio hop duration per streaming chunk (ms).
        jitter_buffer_ms: Playout jitter buffer absorption window (ms).
        alpha_asg: Per-token acceptance probability for ASG speculative decoding.
        header_byte_ms: Time-to-first-byte (e.g., WAV header) in ms.
        first_pcm_ms: Time-to-first-audible-PCM sample in ms.
    """
    raise StudentTodoError(
        "E13-04",
        equation=(
            "arrivals[0] = first_pcm_ms; arrivals[i] = arrivals[i-1] + ct[i]; "
            "icls = diff(arrivals); jitter_mad_ms = mean(|icls - mean(icls)|); "
            "RTF_hop = mean(ct) / hop_duration_ms; RTFx = 1 / RTF_hop; "
            "deadline[i] = first_pcm_ms + jbuf + i * hop_duration_ms; "
            "lateness[i] = arrivals[i] - deadline[i]; "
            "speedup = ((1 - alpha^(K+1)) / (1 - alpha)) / (1 + K * c_draft)  [K=4, c_draft=0.12]"
        ),
        hint_zh=(
            "对 i=1..N-1 计算 lateness = arrivals[i] - deadline[i]："
            "若 lateness - pause_ms > 1e-9，则 interruptions += 1 且 pause_ms = lateness；"
            "若 lateness > 1e-9，则 stalls += 1 且 max_lateness_ms = max(max_lateness_ms, lateness)。"
            "分别在 jbuf=0 与 jbuf=jitter_buffer_ms 上运行；并对 alpha=0.35 与 alpha_asg 计算 K=4 投机加速比。"
            "注意: 键名 interruptions_jbuf45/pause_ms_jbuf45/stalls_jbuf45 为兼容既有命名，始终对应当前 jitter_buffer_ms。"
        ),
        hint_en=(
            "For i in range(1, len(ct)): deadline = first_pcm_ms + jbuf + i * hop_duration_ms; "
            "lateness = arrivals[i] - deadline. If lateness - pause_ms > 1e-9: interruptions += 1; "
            "pause_ms = lateness. If lateness > 1e-9: stalls += 1; max_lateness_ms = max(max_lateness_ms, lateness). "
            "Note jitter_mad_ms is mean absolute deviation around mean(icls). "
            "Evaluate both jbuf=0.0 and jbuf=jitter_buffer_ms (legacy keys *_jbuf45 always reflect the passed "
            "jitter_buffer_ms). Compute K=4 speculative speedup (draft_cost_ratio=0.12) at alpha=0.35 and alpha_asg; "
            "limit to K+1 if alpha==1.0. Round mean_rtf to 4, rtfx/jitter_mad_ms/*_speedup_x to 3, max_lateness_ms to 1."
        ),
        expected_contract=(
            "dict with keys: ttfb_ms, ttfa_ms, header_trap_gap_ms, mean_rtf, rtfx, "
            "jitter_mad_ms, late_chunks_no_jbuf, interruptions_no_jbuf, pause_ms_no_jbuf, "
            "interruptions_jbuf45, pause_ms_jbuf45, stalls_no_jbuf, max_lateness_ms, "
            "stalls_jbuf45, exact_spec_speedup_x, asg_spec_speedup_x"
        ),
    )


def todo_e13_07_hetero_quant_sqnr(
    sine_wave: np.ndarray,
    act_relu: np.ndarray,
    w_out: np.ndarray,
    *,
    bits_low: int = 4,
) -> dict[str, float]:
    """E13-07: Uniform quantization SQNR (6.02B+1.76), asymmetric ReLU, and per-channel rescue.

    Args:
        sine_wave: 1D float64 sinusoid probe array (4096 points, endpoint=False).
        act_relu: 1D float64 ReLU activation array (2048 points, shifted by +0.5 before ReLU).
        w_out: 2D float64 weight matrix (32 x 64) with row 0 scaled as an outlier channel.
        bits_low: Low bit-width used for INT4/low-bit quantization tests.
    """
    raise StudentTodoError(
        "E13-07",
        equation=(
            "SQNR_dB(r, a) = 10*log10(sum(r^2) / sum((r - a)^2)); "
            "PCM_theory_dB(B) = 20*log10(2)*B + 10*log10(1.5) [~= 6.0206*B + 1.7609]; "
            "sym: q_max = 2^(B-1)-1, scale = max(|x|)/q_max, q = clip(round(x/scale), -q_max, q_max), x_hat = q*scale; "
            "asym: q_max = 2^B-1, low=min(0, min(x)), high=max(0, max(x)), scale=(high-low)/q_max, "
            "zp=clip(rint(-low/scale), 0, q_max), q=clip(rint(x/scale)+zp, 0, q_max), x_hat=(q-zp)*scale"
        ),
        hint_zh=(
            "对称量化使用 [-q_max, +q_max] (q_max=2^(B-1)-1，np.round)，非对称量化使用 [0, 2^B-1] "
            "(含物理零点 clamp 与 np.rint)。per-channel 沿 axis=0 (每行一个 scale) 对 w_out 量化。"
            "所有输出保留 2 位小数；注意 *_int4_* 为兼容既有键名，始终对应当前 bits_low。"
        ),
        hint_en=(
            "Use symmetric signed quantization onto [-(2^(B-1)-1), +(2^(B-1)-1)] with np.round and "
            "asymmetric unsigned quantization onto [0, 2^B-1] with zero-included [low, high] and np.rint. "
            "For w_out (shape C_out x C_in), compare per-tensor (single scale) vs per-channel (axis=0, "
            "one scale per output row) symmetric quantization at bits=bits_low, and compute "
            "per_channel_gain_db = per_channel_sqnr_db - per_tensor_sqnr_db. Round all 8 values to 2 decimals "
            "(legacy keys *_int4_* always reflect bits_low)."
        ),
        expected_contract=(
            "dict with float keys: sin_int8_sqnr_db, sin_int8_pcm_theory_db, sin_int4_sqnr_db, "
            "relu_int4_sym_sqnr_db, relu_int4_asym_sqnr_db, outlier_per_tensor_sqnr_db, "
            "outlier_per_channel_sqnr_db, per_channel_gain_db"
        ),
    )
