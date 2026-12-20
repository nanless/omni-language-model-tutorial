"""Chapter 5 student micro-lab registry (`STUDENT_TASKS`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import stubs as _stubs
from codes.chapters.ch05.core.ctc_rnnt_beam import (
    ctc_greedy_decode,
    ctc_prefix_beam_search,
    verify_ctc_against_ch00,
)
from codes.chapters.ch05.core.s2st_waitk_diarize import (
    compute_al_laal,
    pit_binary_cross_entropy,
)

try:
    from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
except ImportError:
    StudentTodoError = _stubs.StudentTodoError  # type: ignore[assignment,misc]

    @dataclass(frozen=True)
    class ParamSpec:  # type: ignore[no-redef]
        name: str
        kind: str
        default: Any
        min_val: Any = None
        max_val: Any = None
        choices: tuple[Any, ...] = ()
        desc_zh: str = ""
        desc_en: str = ""

    @dataclass(frozen=True)
    class StudentTaskSpec:  # type: ignore[no-redef]
        id: str
        stub_file: str
        todo_fn_name: str
        fn: Callable[..., dict[str, Any]]
        ref_param_fn: Callable[..., dict[str, Any]] | None = None
        params: tuple[ParamSpec, ...] = ()
        goal_zh: str = ""
        goal_en: str = ""
        hint_zh: str = ""
        hint_en: str = ""
        rtol: float = 1e-4
        atol: float = 1e-4


def _run_e05_02_student(*, p_blank: float = 0.55) -> dict[str, Any]:
    probs_ce = np.array([[p_blank, 1.0 - p_blank], [p_blank, 1.0 - p_blank]], dtype=np.float64)
    lp_ce = np.log(probs_ce)
    stu = _stubs.todo_e05_02_ctc_prefix_marginal(lp_ce, blank=0, beam_width=4)
    probs_3f = np.array([[0.5, 0.5], [0.4, 0.6], [0.7, 0.3]], dtype=np.float64)
    lp_3f = np.log(probs_3f)
    ch00_chk = verify_ctc_against_ch00(lp_3f, targets=[1], blank=0)
    return {
        "greedy_tokens": list(stu["greedy_tokens"]),
        "greedy_best_path_prob": round(float(stu["greedy_best_path_prob"]), 6),
        "beam_top_tokens": list(stu["beam_top_tokens"]),
        "beam_top_prob": round(float(stu["beam_top_prob"]), 6),
        "ch00_3f_prob": round(math.exp(ch00_chk["ch00_logprob"]), 6),
        "ch00_vs_beam_err": ch00_chk["abs_err"],
    }


def _ref_e05_02(*, p_blank: float = 0.55) -> dict[str, Any]:
    probs_ce = np.array([[p_blank, 1.0 - p_blank], [p_blank, 1.0 - p_blank]], dtype=np.float64)
    lp_ce = np.log(probs_ce)
    g_res = ctc_greedy_decode(lp_ce, blank=0)
    b_res = ctc_prefix_beam_search(lp_ce, beam_width=4, blank=0)
    probs_3f = np.array([[0.5, 0.5], [0.4, 0.6], [0.7, 0.3]], dtype=np.float64)
    lp_3f = np.log(probs_3f)
    ch00_chk = verify_ctc_against_ch00(lp_3f, targets=[1], blank=0)
    return {
        "greedy_tokens": g_res["tokens"],
        "greedy_best_path_prob": round(g_res["best_path_prob"], 6),
        "beam_top_tokens": b_res[0]["tokens"],
        "beam_top_prob": round(b_res[0]["acoustic_prob"], 6),
        "ch00_3f_prob": round(math.exp(ch00_chk["ch00_logprob"]), 6),
        "ch00_vs_beam_err": ch00_chk["abs_err"],
    }


def _run_e05_13_student(*, wait_k: int = 3) -> dict[str, Any]:
    d_over = [0.5 * t for t in range(1, 21)]
    res_over = _stubs.todo_e05_13_laal_latency(d_over, src_len=10.0, ref_len=10)
    d_under = [1.0, 2.0, 3.0, 4.0, 5.0]
    res_under = _stubs.todo_e05_13_laal_latency(d_under, src_len=10.0, ref_len=10)
    d_waitk = [float(min(t + (wait_k - 1), 10)) for t in range(1, 11)]
    res_exact = _stubs.todo_e05_13_laal_latency(d_waitk, src_len=10.0, ref_len=10)
    return {
        "overgen_al_ref": round(float(res_over["al_ref"]), 4),
        "overgen_laal": round(float(res_over["laal"]), 4),
        "undergen_al_hyp": round(float(res_under["al_hyp"]), 4),
        "undergen_laal": round(float(res_under["laal"]), 4),
        "exact_wait3_laal": round(float(res_exact["laal"]), 4),
        "exact_all_equal": abs(float(res_exact["al_hyp"]) - float(res_exact["laal"])) < 1e-12,
    }


def _ref_e05_13(*, wait_k: int = 3) -> dict[str, Any]:
    d_over = [0.5 * t for t in range(1, 21)]
    res_over = compute_al_laal(d_over, src_len=10.0, ref_len=10)
    d_under = [1.0, 2.0, 3.0, 4.0, 5.0]
    res_under = compute_al_laal(d_under, src_len=10.0, ref_len=10)
    d_waitk = [float(min(t + (wait_k - 1), 10)) for t in range(1, 11)]
    res_exact = compute_al_laal(d_waitk, src_len=10.0, ref_len=10)
    return {
        "overgen_al_ref": round(float(res_over["al_ref"]), 4),
        "overgen_laal": round(float(res_over["laal"]), 4),
        "undergen_al_hyp": round(float(res_under["al_hyp"]), 4),
        "undergen_laal": round(float(res_under["laal"]), 4),
        "exact_wait3_laal": round(float(res_exact["laal"]), 4),
        "exact_all_equal": abs(float(res_exact["al_hyp"]) - float(res_exact["laal"])) < 1e-12,
    }


def _run_e05_16_student(*, p_high: float = 0.92) -> dict[str, Any]:
    y_2spk = np.array(
        [[1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1], [0, 1]],
        dtype=np.float64,
    )
    p_swapped = np.where(y_2spk[:, [1, 0]] > 0.5, p_high, 1.0 - p_high)
    pit_res = _stubs.todo_e05_16_pit_bce(p_swapped, y_2spk)
    return {
        "fixed_order_bce": round(float(pit_res["fixed_order_loss"]), 6),
        "pit_min_bce": round(float(pit_res["pit_loss"]), 6),
        "best_permutation": list(pit_res["best_permutation"]),
        "loss_gap": round(float(pit_res["loss_gap"]), 6),
    }


def _ref_e05_16(*, p_high: float = 0.92) -> dict[str, Any]:
    y_2spk = np.array(
        [[1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1], [0, 1]],
        dtype=np.float64,
    )
    p_swapped = np.where(y_2spk[:, [1, 0]] > 0.5, p_high, 1.0 - p_high)
    pit_res = pit_binary_cross_entropy(p_swapped, y_2spk)
    return {
        "fixed_order_bce": round(float(pit_res["fixed_order_loss"]), 6),
        "pit_min_bce": round(float(pit_res["pit_loss"]), 6),
        "best_permutation": pit_res["best_permutation"],
        "loss_gap": round(float(pit_res["loss_gap"]), 6),
    }


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E05-02": StudentTaskSpec(
        id="E05-02",
        stub_file="codes/chapters/ch05/student/stubs.py",
        todo_fn_name="todo_e05_02_ctc_prefix_marginal",
        fn=_run_e05_02_student,
        ref_param_fn=_ref_e05_02,
        params=(
            ParamSpec(
                name="p_blank",
                kind="float",
                default=0.55,
                min_val=0.35,
                max_val=0.80,
                desc_zh="两帧 CTC 构造例中每帧 blank 概率",
                desc_en="Per-frame blank probability in the 2-frame CTC counterexample.",
            ),
        ),
        goal_zh="实现 CTC 贪心单路径解码与前缀束边缘概率合并，复现贪心与束搜索排序反转。",
        goal_en="Implement CTC greedy decoding and prefix beam marginalization to reproduce the rank flip.",
        hint_zh="同一折叠前缀需合并 blank 与 non-blank 结尾两项概率。",
        hint_en="Merge blank-ending and non-blank-ending probabilities for each collapsed prefix.",
    ),
    "E05-13": StudentTaskSpec(
        id="E05-13",
        stub_file="codes/chapters/ch05/student/stubs.py",
        todo_fn_name="todo_e05_13_laal_latency",
        fn=_run_e05_13_student,
        ref_param_fn=_ref_e05_13,
        params=(
            ParamSpec(
                name="wait_k",
                kind="int",
                default=3,
                min_val=1,
                max_val=6,
                desc_zh="Wait-k 策略的启动等待步数 k",
                desc_en="Initial waiting lag k for the Wait-k streaming schedule.",
            ),
        ),
        goal_zh="实现流式翻译延迟指标 AL_hyp、AL_ref 与长度自适应 LAAL。",
        goal_en="Implement AL_hyp, AL_ref, and length-adaptive average lagging (LAAL) metrics.",
        hint_zh="LAAL 使用 gamma_star = max(|y|, |y*|) / |x| 消除过生成与欠生成负延迟漏洞。",
        hint_en="Use gamma_star = max(|y|, |y*|) / |x| in LAAL to eliminate over- and under-generation loopholes.",
    ),
    "E05-16": StudentTaskSpec(
        id="E05-16",
        stub_file="codes/chapters/ch05/student/stubs.py",
        todo_fn_name="todo_e05_16_pit_bce",
        fn=_run_e05_16_student,
        ref_param_fn=_ref_e05_16,
        params=(
            ParamSpec(
                name="p_high",
                kind="float",
                default=0.92,
                min_val=0.60,
                max_val=0.99,
                desc_zh="互换通道预测中激活帧的置信度概率",
                desc_en="Predicted active-frame probability on the swapped speaker tracks.",
            ),
        ),
        goal_zh="实现双扬声器置换不变训练（PIT）BCE 损失并与固定通道顺序 BCE 对比。",
        goal_en="Implement 2-speaker permutation-invariant training (PIT) BCE and compare against fixed-order BCE.",
        hint_zh="枚举所有通道置换并取平均二元交叉熵最小值。",
        hint_en="Enumerate all speaker channel permutations and take the minimum mean binary cross-entropy.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
