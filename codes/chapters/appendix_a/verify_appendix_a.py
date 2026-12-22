"""Appendix A zero-GPU verification runner for E20-01..E20-15.

Run from repository root:
    .venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a
    .venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --list
    .venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --exercise E20-01 --trace
    .venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --tier 2 --lang en
    .venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --json
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import time
from typing import Any

from codes.chapters.appendix_a.core.numerical_traps import (
    run_all_traps,
    trap_01_softmax_overflow,
    trap_02_log_mel_eps_underflow,
    trap_03_htk_vs_slaney_mel_shift,
    trap_04_even_fsq_preshift_rounding,
    trap_05_tensor_axis_btq_vs_bqt,
    trap_06_otcfm_vs_ddpm_sign_flip,
    trap_07_cfg_w_vs_w_minus_1,
    trap_08_rtf_window_vs_hop,
    trap_09_binary_mib_vs_decimal_mb,
    trap_10_sim_o_vs_sim_r_mismatch,
    trap_11_ctc_blank_collapse_order,
    trap_12_causal_vs_symmetric_conv1d,
    trap_13_rope_theta_base_mismatch,
    trap_14_gqa_kv_head_broadcast,
    trap_15_whisper_normalizer_wer,
)
from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step


def _assert_e19_01(r: dict[str, Any]) -> None:
    assert r["naive_fp16_has_nan"] and r["naive_fp64_has_nan"]
    assert r["safe_fp64_max_err"] < 1e-14


def _assert_e19_02(r: dict[str, Any]) -> None:
    assert r["naive_has_neg_inf"]
    assert r["dynamic_range_tiny_nats"] > r["dynamic_range_clamped_nats"] * 2.0


def _assert_e19_03(r: dict[str, Any]) -> None:
    assert r["max_center_diff_hz"] > 40.0
    assert r["log_mel_mae_nats"] > 1.0


def _assert_e19_04(r: dict[str, Any]) -> None:
    assert r["naive_postshift_unique_count"] == 3
    assert r["naive_overshoot_unique_count"] == 5
    assert r["preshift_unique_count"] == 4
    assert r["preshift_mean_symmetry_err"] < 1e-12
    assert r["mentzer_unique_count"] == 4
    assert abs(r["mentzer_zero_input_val"]) < 1e-12


def _assert_e19_05(r: dict[str, Any]) -> None:
    assert r["buggy_reshape_snr_db"] < 0.0
    assert r["swapaxes_roundtrip_err"] == 0.0


def _assert_e19_06(r: dict[str, Any]) -> None:
    assert r["otcfm_endpoint_err"] < 1e-14
    assert abs(r["sign_flip_endpoint_err"] - r["theoretical_2x_chord_err"]) < 1e-5


def _assert_e19_07(r: dict[str, Any]) -> None:
    assert r["converted_equivalence_err"] < 1e-14
    assert r["buggy_velocity_l2_err"] > 1.0


def _assert_e19_08(r: dict[str, Any]) -> None:
    assert r["false_realtime_claim"]
    assert r["accumulated_queue_lag_10s_ms"] == 2500.0


def _assert_e19_09(r: dict[str, Any]) -> None:
    assert abs(r["gib_vs_gb_pct"] - 7.3742) < 1e-3
    assert abs(r["kbps_vs_KiBps_error_factor"] - 8.192) < 1e-3


def _assert_e19_10(r: dict[str, Any]) -> None:
    assert r["sim_r_inflation"] > 0.1
    assert r["analytic_match_err"] < 1e-12


def _assert_e19_11(r: dict[str, Any]) -> None:
    assert r["correct_matches_expected"]
    assert r["buggy_corrupt_count"] == 3


def _assert_e19_12(r: dict[str, Any]) -> None:
    assert r["causal_future_leak_max"] == 0.0
    assert r["symmetric_future_leak_max"] == 1.410685
    assert r["causal_step_leak_max"] == 0.0
    assert r["symmetric_step_leak_max"] == 5.450844
    assert r["symmetric_step_contaminated_past_steps"] == 7


def _assert_e19_13(r: dict[str, Any]) -> None:
    assert r["same_base_shift_invariance_err"] < 1e-13
    assert r["mixed_base_shift_invariance_err"] > 0.02
    assert r["score_lag_3000_theta_1m"] > 0.5 > 0.0 > r["score_lag_3000_theta_10k"]


def _assert_e19_14(r: dict[str, Any]) -> None:
    assert r["corrupted_head_count"] == 4
    assert r["max_abs_err"] == 4.0


def _assert_e19_15(r: dict[str, Any]) -> None:
    assert r["wer_custom_rules_pct"] == 0.0
    assert abs(r["wer_generic_rules_pct"] - 28.57) < 1e-9
    assert r["custom_swing_pp"] > 50.0


_ASSERTIONS: dict[str, Callable[[dict[str, Any]], None]] = {
    "E21-01": _assert_e19_01,
    "E21-02": _assert_e19_02,
    "E21-03": _assert_e19_03,
    "E21-04": _assert_e19_04,
    "E21-05": _assert_e19_05,
    "E21-06": _assert_e19_06,
    "E21-07": _assert_e19_07,
    "E21-08": _assert_e19_08,
    "E21-09": _assert_e19_09,
    "E21-10": _assert_e19_10,
    "E21-11": _assert_e19_11,
    "E21-12": _assert_e19_12,
    "E21-13": _assert_e19_13,
    "E21-14": _assert_e19_14,
    "E21-15": _assert_e19_15,
}


def _make_trap_runner(
    eid: str,
    trap_fn: Callable[[], dict[str, Any]],
    assert_fn: Callable[[dict[str, Any]], None],
) -> Callable[..., dict[str, Any]]:
    def _runner(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
        res = trap_fn()
        assert_fn(res)
        if trace:
            for idx, (k, v) in enumerate(res.items(), start=1):
                print(format_trace_step(idx, k, v))
            status = f"{eid} invariants verified: PASS" if lang == "en" else f"{eid} 数值陷阱断言核验: PASS"
            print(format_trace_step(len(res) + 1, "Assert" if lang == "en" else "断言", status))
        return res

    return _runner


EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E21-01", aliases=("E20-01", "E19-01"), tier=1,
        title_zh="查阅卡 1 · 半精度 Softmax 上溢与两步式 log(softmax) 单精度下溢陷阱",
        title_en="Lookup Card 1: FP16 Softmax Overflow & Two-Step FP32 log(softmax) Underflow Trap",
        equations=("§21.5.1",), epistemic="exact", section="§21.5.1",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-01", trap_01_softmax_overflow, _assert_e19_01),
    ),
    ExerciseSpec(
        id="E21-02", aliases=("E20-02", "E19-02"), tier=3,
        title_zh="Log-Mel 静音零点对数下溢与梯度爆炸",
        title_en="Log-Mel Silence Underflow, Dynamic-Range Distortion, and Gradient Explosion",
        equations=("Eq. 21-8",), epistemic="exact", section="§21.5.1",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-02", trap_02_log_mel_eps_underflow, _assert_e19_02),
    ),
    ExerciseSpec(
        id="E21-03", aliases=("E20-03", "E19-03"), tier=3,
        title_zh="HTK 与 Slaney 梅尔滤波器组混用偏移",
        title_en="HTK vs. Slaney Mel-Filterbank Mismatch Across Pretrained Encoders",
        equations=("Eq. 21-1",), epistemic="exact", section="§21.2.2",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-03", trap_03_htk_vs_slaney_mel_shift, _assert_e19_03),
    ),
    ExerciseSpec(
        id="E21-04", aliases=("E20-04", "E19-04"), tier=2,
        title_zh="偶数级 FSQ 先取整后平移导致的 68.36% 死码陷阱",
        title_en="68.36% Dead-Code Trap from Naive Rounding in Even-Level FSQ",
        equations=("Eq. 21-2",), epistemic="exact", section="§21.2.2",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-04", trap_04_even_fsq_preshift_rounding, _assert_e19_04),
    ),
    ExerciseSpec(
        id="E21-05", aliases=("E20-05", "E19-05"), tier=3,
        title_zh="(B, Q, T) 与 (B, T, Q) 误用 reshape 触发静默负信噪比",
        title_en="Silent Negative SNR from Using reshape Between (B, Q, T) and (B, T, Q)",
        equations=("§21.2.1",), epistemic="exact", section="§21.5.1",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-05", trap_05_tensor_axis_btq_vs_bqt, _assert_e19_05),
    ),
    ExerciseSpec(
        id="E21-06", aliases=("E20-06", "E19-06"), tier=2,
        title_zh="OT-CFM tau:0->1 与 DDPM t:1->0 速度符号反转",
        title_en="Velocity Sign Inversion Between OT-CFM tau:0->1 and DDPM t:1->0",
        equations=("Eq. 21-3",), epistemic="exact", section="§21.2.2",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-06", trap_06_otcfm_vs_ddpm_sign_flip, _assert_e19_06),
    ),
    ExerciseSpec(
        id="E21-07", aliases=("E20-07", "E19-07"), tier=2,
        title_zh="CFG 形式 A (w) 与形式 B (alpha = w - 1) 错配过引导",
        title_en="Accidental Over-Guidance from Mixing CFG Form A (w) and Form B (alpha = w - 1)",
        equations=("Eq. 21-4",), epistemic="exact", section="§21.2.2",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-07", trap_07_cfg_w_vs_w_minus_1, _assert_e19_07),
    ),
    ExerciseSpec(
        id="E21-08", aliases=("E20-08", "E19-08"), tier=2,
        title_zh="流式实时率误除重叠窗长而非新增帧移时长",
        title_en="Dividing Streaming RTF by Overlapping Window Length Instead of Hop Duration",
        equations=("Eq. 21-5",), epistemic="exact", section="§21.2.2",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-08", trap_08_rtf_window_vs_hop, _assert_e19_08),
    ),
    ExerciseSpec(
        id="E21-09", aliases=("E20-09", "E19-09"), tier=1,
        title_zh="二进制 MiB/GiB 与十进制 MB/GB 显存及码率换算失算",
        title_en="Binary MiB/GiB vs. Decimal MB/GB Memory and Bitrate Accounting Errors",
        equations=("Eq. 21-6",), epistemic="exact", section="§21.2.2",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-09", trap_09_binary_mib_vs_decimal_mb, _assert_e19_09),
    ),
    ExerciseSpec(
        id="E21-10", aliases=("E20-10", "E19-10"), tier=2,
        title_zh="SIM-o 与 SIM-r 说话人参考基准错配虚增相似度",
        title_en="Inflated Speaker Similarity from Substituting SIM-r for SIM-o",
        equations=("Eq. 21-18",), epistemic="exact", section="§21.5.2",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-10", trap_10_sim_o_vs_sim_r_mismatch, _assert_e19_10),
    ),
    ExerciseSpec(
        id="E21-11", aliases=("E20-11", "E19-11"), tier=1,
        title_zh="CTC 空白折叠顺序颠倒吞噬全部双写字母",
        title_en="Reversed CTC Blank-Collapse Order Erasing All Double Letters",
        equations=("Eq. 21-13",), epistemic="exact", section="§21.5.3",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-11", trap_11_ctc_blank_collapse_order, _assert_e19_11),
    ),
    ExerciseSpec(
        id="E21-12", aliases=("E20-12", "E19-12"), tier=2,
        title_zh="对称 Same 填充 1D 卷积引发 7 采样点未来泄漏",
        title_en="7-Sample Future Leakage in Symmetric Same-Padded 1D Convolutions",
        equations=("Eq. 21-9",), epistemic="exact", section="§21.5.3",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-12", trap_12_causal_vs_symmetric_conv1d, _assert_e19_12),
    ),
    ExerciseSpec(
        id="E21-13", aliases=("E20-13", "E19-13"), tier=4,
        title_zh="长上下文 RoPE 基数混用与高频退相干错相",
        title_en="Long-Context RoPE Base Mismatch and High-Frequency Phase Decoherence",
        equations=("Eq. 21-12",), epistemic="exact", section="§21.5.3",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-13", trap_13_rope_theta_base_mismatch, _assert_e19_13),
    ),
    ExerciseSpec(
        id="E21-14", aliases=("E20-14", "E19-14"), tier=3,
        title_zh="GQA 键值头展开误用 tile 替代 repeat 导致半数头错配",
        title_en="Half-Head Corruption from Expanding GQA KV Heads with tile Instead of repeat",
        equations=("Eq. 21-12",), epistemic="exact", section="§21.5.3",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-14", trap_14_gqa_kv_head_broadcast, _assert_e19_14),
    ),
    ExerciseSpec(
        id="E21-15", aliases=("E20-15", "E19-15"), tier=1,
        title_zh="文本归一化口径切换制造高达 100 pp 的幽灵 WER 波动",
        title_en="Up to 100 pp Phantom WER Swings from Text-Normalization Regime Switching",
        equations=("Eq. 21-18",), epistemic="exact", section="§21.5.3",
        kernel="appendix_a/core/numerical_traps.py",
        fn=_make_trap_runner("E21-15", trap_15_whisper_normalizer_wer, _assert_e19_15),
    ),
)


def _build_cli() -> ChapterCLI:
    return ChapterCLI(
        chapter_id="appendix_a",
        title_zh="附录 A · 全局符号消歧、张量轴序与 15 项数值陷阱核验",
        title_en="Appendix A: Global Notation, Tensor Axes & 15 Numerical Traps",
        specs=EXERCISE_SPECS,
    )


def verify_all() -> dict[str, Any]:
    """Execute and assert all 15 Appendix A trap invariants."""
    t0 = time.perf_counter()
    res = run_all_traps()
    for eid, assert_fn in _ASSERTIONS.items():
        assert_fn(res[eid])
    elapsed = time.perf_counter() - t0
    return {"elapsed_s": round(elapsed, 4), "count": len(res), "results": res}


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ChapterCLI entry point supporting --list/--exercise/--tier/--trace/--json/--lang/--quiet."""
    return _build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
