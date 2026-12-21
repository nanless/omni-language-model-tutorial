"""Student TODO stubs for Chapter 11 (Full-Duplex Turn-Taking & End-of-Turn).

Implement each ``todo_*`` function using pure Python / NumPy. Do NOT import
target solution functions from ``codes.chapters.ch11.core``.
"""

from __future__ import annotations

from typing import Any, Sequence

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


def todo_e11_02_vad_schmitt_hysteresis(
    thresh_high: float = 0.65,
    thresh_low: float = 0.35,
    hop_ms: float = 20.0,
) -> dict[str, Any]:
    """E11-02: Dual-threshold Schmitt trigger VAD with onset debounce and hangover tax.

    Args:
        thresh_high: Float onset probability threshold in (0, 1) to enter speech state.
        thresh_low: Float hold probability threshold in (0, thresh_high) to stay in speech.
        hop_ms: Positive float frame hop duration in milliseconds.

    Returns:
        dict[str, int | float] with endpoint counts and hangover latency taxes (rounded
        to 2 decimal places) for hangover_frames in (1, 5, 13) on the canonical trace.
    """
    raise StudentTodoError(
        "E11-02",
        equation="Eq. 11-6: Delta_hang = N_hang * H_ms (dual-threshold Schmitt trigger VAD)",
        hint_zh=(
            "在标准 p_vad 序列（2 帧 0.05、11 帧 0.90、4 帧 0.15、10 帧 0.88、12 帧 0.12、7 帧 0.86、15 帧 0.08）上，"
            "固定 onset_frames=2，分别以 hangover_frames=1, 5, 13 运行双阈值滞回状态机。"
            "边界规则：进入语音态时初始化 hangover 计数；语音态下低于低阈值时先递减计数再判归零"
            "（故 hangover_frames=1 会在首个低于低阈值的帧触发端点），延迟税保留 2 位小数。"
        ),
        hint_en=(
            "Evaluate the dual-threshold Schmitt trigger (onset_frames=2) on the canonical p_vad "
            "sequence (runs of 2x0.05, 11x0.90, 4x0.15, 10x0.88, 12x0.12, 7x0.86, 15x0.08) "
            "for hangover_frames in (1, 5, 13). Boundary rule: initialize the hangover counter on "
            "speech onset, reset it while p >= thresh_low, and on sub-threshold frames decrement "
            "before checking for zero (so hangover_frames=1 closes on the first silent frame). "
            "Round each hangover tax in ms to 2 decimal places."
        ),
        expected_contract=(
            "dict with keys: hang_20ms_endpoints (int), hang_100ms_endpoints (int), "
            "hang_260ms_endpoints (int), hang_20ms_tax_ms (float), "
            "hang_100ms_tax_ms (float), hang_260ms_tax_ms (float)."
        ),
    )


def todo_e11_05_duplex_five_state_fsm(
    frames: Sequence[dict[str, Any]],
    *,
    vad_thresh: float = 0.5,
    eot_thresh: float = 0.65,
    int_thresh: float = 0.60,
    sys_turn_frames: int = 12,
) -> dict[str, Any]:
    """E11-05: Lu et al. 5-state full-duplex FSM vs naive binary VAD trace.

    Args:
        frames: Ordered sequence of frame dicts with float keys ``p_usr_vad``,
            ``p_eot``, ``p_int``, str key ``event_tag``, and optional int key
            ``sys_turn_frames`` (defaults to ``sys_turn_frames`` argument, 12).
        vad_thresh: User VAD probability threshold (active when >= vad_thresh).
        eot_thresh: Semantic end-of-turn probability threshold.
        int_thresh: True barge-in interruption probability threshold.
        sys_turn_frames: Default system turn length (frames) when omitted in a frame.

    Returns:
        dict[str, list[str] | int] comparing the full 5-state FSM trace against the
        naive binary-VAD baseline (fixed 3-frame silence wait, no WAIT or DUAL states).
    """
    raise StudentTodoError(
        "E11-05",
        equation="Eq. 11-3, Eq. 11-4 (5-state FSM: IDLE, LISTEN, WAIT, SPEAK, DUAL)",
        hint_zh=(
            "在传入帧序列上分别运行五态全双工状态机（max_wait=8、bargein_confirm=2、backchannel_max=6）"
            "与朴素二态基线（固定 3 帧静音抢话、无 WAIT/DUAL 态）。"
            "边界规则：LISTEN 中首个静音帧即计入等待预算（wait=1）；"
            "系统在 SPEAK/DUAL 态视为发声，非打断中止分支需先将剩余系统帧减 1 再判是否结束发言；"
            "回馈穿越记为 BACKCHANNEL_THROUGH_RESUME，真打断让权记为 BARGE_IN_YIELD_AND_ROLLBACK"
            "（朴素基线误中止记为 ABORT_SPEAK_NAIVE）。"
            "按帧的 event_tag（hesitation_pause / user_backchannel / true_bargein）统计各指标，并对访问状态排序去重。"
        ),
        hint_en=(
            "Trace both the full 5-state FSM (Eq. 11-3/11-4; max_wait_frames=8, "
            "bargein_confirm_frames=2, backchannel_max_frames=6) and the naive binary-VAD "
            "baseline (3-frame silence wait, immediate abort on any user activity) over `frames`. "
            "Boundary rules: the first silent frame in LISTEN already counts toward the WAIT "
            "budget; user activity is active at p_usr_vad >= vad_thresh; SPEAK and DUAL count as "
            "system speaking; when not yielding to barge-in, decrement remaining system frames "
            "before checking turn completion; per-frame sys_turn_frames overrides the default 12. "
            "Sort unique visited state names and aggregate premature takeovers (hesitation_pause "
            "while system speaking), backchannel-through resumes, false backchannel halts, and "
            "true barge-in yields by frame event_tag."
        ),
        expected_contract=(
            "dict with keys: full_visited_states (sorted list[str]), "
            "full_premature_takeovers (int), full_backchannel_through (int), "
            "full_bargein_yields (int), naive_premature_takeovers (int), "
            "naive_false_backchannel_halts (int)."
        ),
    )


def todo_e11_06_overlap_discrimination(
    events: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    """E11-06: Four-class acoustic-semantic overlap discrimination.

    Args:
        events: Mapping from event name (str, e.g., ``backchannel``, ``barge_in``,
            ``side_talk``, ``ambient_noise``) to float feature dict with keys:
            ``duration_ms``, ``onset_slope_db_per_100ms``, ``p_lexical_backchannel``,
            ``snr_db``, and ``harmonicity``.

    Returns:
        dict[str, dict[str, Any]] preserving input event keys; each value has
        ``label`` (str), ``decision`` (str), and ``bargein_score`` (float, 4 decimals).
    """
    raise StudentTodoError(
        "E11-06",
        equation="Eq. 11-5: S_barge = 0.40 f_dur(D_ov) + 0.25 f_slope(g_onset) + 0.35 (1 - p_lex-bc)",
        hint_zh=(
            "按顺序执行两道物理前置门控（谐波度 < 0.35 判为 ambient_noise/IGNORE、得分 0.05；"
            "SNR < 3.0 dB 判为 side_talk/IGNORE、得分 0.15），"
            "再按式 (11-5) 对持续时长（250–600 ms 线性归一化并裁剪至 [0,1]）、"
            "起音斜率（6–20 dB/100ms 线性归一化并裁剪至 [0,1]）与非回馈词先验加权求和，"
            "结果保留 4 位小数；达到 0.55 判为 barge_in/YIELD_AND_ROLLBACK，否则判为 backchannel/CONTINUE_DUAL。"
        ),
        hint_en=(
            "Apply the two sequential physical pre-gates first: low harmonicity (< 0.35 -> "
            "ambient_noise, IGNORE, score 0.05), then low SNR (< 3.0 dB -> side_talk, IGNORE, "
            "score 0.15). For remaining events, compute Eq. (11-5) using piecewise-linear "
            "clipped ramps on duration (250-600 ms) and onset slope (6-20 dB/100ms) plus the "
            "clipped complement of lexical backchannel prior, round to 4 decimals, and threshold "
            "at 0.55 (barge_in / YIELD_AND_ROLLBACK vs. backchannel / CONTINUE_DUAL)."
        ),
        expected_contract=(
            "dict preserving the keys of `events` (backchannel, barge_in, side_talk, ambient_noise); "
            "each value is {'label': str, 'decision': str, 'bargein_score': float}."
        ),
    )
