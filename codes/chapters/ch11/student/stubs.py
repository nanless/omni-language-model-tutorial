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
        thresh_high: High probability threshold to trigger speech onset.
        thresh_low: Low probability threshold to maintain speech state.
        hop_ms: Frame hop duration in milliseconds.
    """
    raise StudentTodoError(
        "E11-02",
        equation=(
            "IDLE->SPEECH when p >= thresh_high for onset_frames=2 consecutive frames "
            "(set hang_left = hangover_frames); "
            "In SPEECH: if p >= thresh_low reset hang_left = hangover_frames; "
            "else if hang_left > 0: hang_left -= 1; if hang_left == 0: in_speech = False, n_endpoints += 1; "
            "Delta_hang_ms = round(hangover_frames * hop_ms, 2)"
        ),
        hint_zh=(
            "在标准 p_vad 序列 ([0.05]*2+[0.90]*11+[0.15]*4+[0.88]*10+[0.12]*12+[0.86]*7+[0.08]*15) 上，"
            "使用 onset_frames=2 分别测试 hangover_frames=1, 5, 13。"
            "注意静音帧先将 hang_left 减 1 再检查 hang_left == 0（因此 hangover_frames=1 会在首个静音帧结束语音）。"
        ),
        hint_en=(
            "Run the Schmitt trigger with onset_frames=2 on the canonical p_vad sequence "
            "([0.05]*2 + [0.90]*11 + [0.15]*4 + [0.88]*10 + [0.12]*12 + [0.86]*7 + [0.08]*15) "
            "for hangover_frames in (1, 5, 13). On each silent frame (p < thresh_low), decrement "
            "hang_left before checking hang_left == 0 (so hangover_frames=1 triggers endpoint on "
            "the very first silent frame)."
        ),
        expected_contract=(
            "dict with keys: hang_20ms_endpoints (int), hang_100ms_endpoints (int), "
            "hang_260ms_endpoints (int), hang_20ms_tax_ms (float), "
            "hang_100ms_tax_ms (float), hang_260ms_tax_ms (float)"
        ),
    )


def todo_e11_05_duplex_five_state_fsm(
    frames: Sequence[dict[str, Any]],
    *,
    vad_thresh: float = 0.5,
    eot_thresh: float = 0.65,
    int_thresh: float = 0.65,
    sys_turn_frames: int = 14,
) -> dict[str, Any]:
    """E11-05: Lu et al. 5-state full-duplex FSM vs naive binary VAD trace.

    Args:
        frames: Ordered sequence of frame dicts with keys p_usr_vad, p_eot, p_int,
            event_tag, and optional sys_turn_frames (default 12 if omitted).
        vad_thresh: User VAD probability threshold.
        eot_thresh: Semantic end-of-turn probability threshold.
        int_thresh: True barge-in interruption probability threshold.
        sys_turn_frames: Default system turn length if frame omits sys_turn_frames.
    """
    raise StudentTodoError(
        "E11-05",
        equation=(
            "States: {IDLE, LISTEN, WAIT, SPEAK, DUAL}; "
            "max_wait_frames=8, bargein_confirm_frames=2, backchannel_max_frames=6, naive_wait_frames=3; "
            "usr_active = (p_usr_vad >= vad_thresh); "
            "system_speaking = (state in {'SPEAK', 'DUAL'})"
        ),
        hint_zh=(
            "对传入的 frames 同时运行五态 FSM 与朴素二态基线 (naive_vad_only=True)。"
            "每帧读取 frame.get('sys_turn_frames', 12)。"
            "五态转移: IDLE->LISTEN(usr); LISTEN->WAIT(!usr且p_eot<eot_thresh,wait=1)或SPEAK(p_eot>=eot_thresh); "
            "WAIT->LISTEN(usr)或SPEAK(p_eot>=eot_thresh或wait>=8); "
            "SPEAK->DUAL(usr且未确认打断)或LISTEN(bargein_streak>=2或overlap>6或turn归零); "
            "DUAL->SPEAK(!usr且turn>0,动作BACKCHANNEL_THROUGH_RESUME)或LISTEN(bargein_streak>=2或overlap>6)。"
            "朴素基线: LISTEN连续3帧!usr进SPEAK；SPEAK任意usr立即ABORT_SPEAK_NAIVE进LISTEN。"
        ),
        hint_en=(
            "Trace both the 5-state FSM (max_wait_frames=8, bargein_confirm_frames=2, "
            "backchannel_max_frames=6) and the naive binary-VAD baseline (wait=3 frames) on `frames`. "
            "Per frame use stf=int(f.get('sys_turn_frames', 12)). "
            "Full FSM: IDLE->LISTEN on usr_active; LISTEN->WAIT on !usr (wait=1) unless p_eot>=eot_thresh (->SPEAK); "
            "WAIT->LISTEN on usr, else wait+=1 and ->SPEAK when p_eot>=eot_thresh or wait>=8; "
            "SPEAK->DUAL on usr (overlap=1, bargein_streak=1 if p_int>=int_thresh, decrement sys_rem) "
            "unless bargein_streak>=2 or overlap>6 (action BARGE_IN_YIELD_AND_ROLLBACK ->LISTEN); "
            "DUAL->SPEAK on !usr if sys_rem>0 (action BACKCHANNEL_THROUGH_RESUME, decrement sys_rem) else IDLE; "
            "DUAL on usr increments overlap and updates bargein_streak, yielding to LISTEN if streak>=2 or overlap>6. "
            "Counters: full_visited_states=sorted unique states; "
            "premature_takeovers counts frames with event_tag=='hesitation_pause' and system_speaking; "
            "backchannel_through counts action=='BACKCHANNEL_THROUGH_RESUME'; "
            "false_backchannel_halts counts event_tag=='user_backchannel' and action in ('ABORT_SPEAK_NAIVE','BARGE_IN_YIELD_AND_ROLLBACK'); "
            "bargein_yields counts event_tag=='true_bargein' and action in ('BARGE_IN_YIELD_AND_ROLLBACK','ABORT_SPEAK_NAIVE')."
        ),
        expected_contract=(
            "dict with keys: full_visited_states (sorted list[str]), "
            "full_premature_takeovers (int), full_backchannel_through (int), "
            "full_bargein_yields (int), naive_premature_takeovers (int), "
            "naive_false_backchannel_halts (int)"
        ),
    )


def todo_e11_06_overlap_discrimination(
    events: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    """E11-06: Four-class acoustic-semantic overlap discrimination.

    Args:
        events: Mapping from event name (e.g., backchannel, barge_in, side_talk,
            ambient_noise) to feature dict with keys: duration_ms,
            onset_slope_db_per_100ms, p_lexical_backchannel, snr_db, harmonicity.
    """
    raise StudentTodoError(
        "E11-06",
        equation=(
            "if harmonicity < 0.35: (ambient_noise, IGNORE, 0.05); "
            "elif snr_db < 3.0: (side_talk, IGNORE, 0.15); "
            "else: score = 0.40*clip((dur-250)/350, 0, 1) + "
            "0.25*clip((slope-6)/14, 0, 1) + 0.35*(1 - clip(p_lex, 0, 1)); "
            "barge_in (YIELD_AND_ROLLBACK) iff score >= 0.55 else backchannel (CONTINUE_DUAL)"
        ),
        hint_zh=(
            "遍历 events 字典中的每个事件，先过滤低谐波噪声与低 SNR 旁人说话，"
            "再计算加权打断分并保留 4 位小数。"
        ),
        hint_en=(
            "For each event name and feature dict in `events`, apply the harmonicity (<0.35 -> "
            "ambient_noise/IGNORE/0.05) and SNR (<3.0 -> side_talk/IGNORE/0.15) gates first, "
            "then compute the weighted score rounded to 4 decimals and classify >= 0.55 as "
            "barge_in/YIELD_AND_ROLLBACK else backchannel/CONTINUE_DUAL."
        ),
        expected_contract=(
            "dict preserving the keys of `events` (backchannel, barge_in, side_talk, ambient_noise); "
            "each value is {'label': str, 'decision': str, 'bargein_score': float}"
        ),
    )
