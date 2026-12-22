"""Chapter 9 student micro-lab registry (`STUDENT_TASKS`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np

from . import stubs as _stubs
from codes.chapters.ch09.core.data_pretraining import (
    DEFAULT_TEN_WILD_CLIPS,
    audio_shingle_minhash_demo,
    dnsmos_bayesian_proxy_curve,
    emilia_ten_clip_funnel,
    emilia_ten_clip_threshold_sweep,
    extract_ngrams,
    recursive_model_collapse_evolution,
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


def _format_e09_02(funnel: dict[str, Any]) -> dict[str, Any]:
    sweep = emilia_ten_clip_threshold_sweep(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0))
    proxy = dnsmos_bayesian_proxy_curve(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0), sigma_q=0.18, sample_q=3.20)
    ex2_ratios = (0.95, 0.97, 0.76, 0.75, 0.78, 0.88)
    ex2_clean_hours = 500_000.0 * float(np.prod(ex2_ratios))
    return {
        "raw_seconds": round(float(funnel["raw_seconds"]), 1),
        "raw_hours": round(float(funnel["raw_hours"]), 6),
        "kept_clips_tau30": int(funnel["final_clips_kept"]),
        "kept_seconds_tau30": round(float(funnel["kept_seconds"]), 1),
        "kept_hours_tau30": round(float(funnel["kept_hours"]), 6),
        "hour_survival_tau30": round(float(funnel["hour_survival"]), 6),
        "product_identity_err": float(f"{float(funnel['product_identity_err']):.3e}"),
        "precision_tau30": round(float(funnel["final_precision"]), 4),
        "recall_tau30": round(float(funnel["final_recall"]), 4),
        "f1_tau30": round(float(funnel["final_f1"]), 4),
        "sweep_precision_by_tau": {f"{r['dnsmos_threshold']:.1f}": round(r["precision"], 4) for r in sweep["rows"]},
        "sweep_recall_by_tau": {f"{r['dnsmos_threshold']:.1f}": round(r["recall"], 4) for r in sweep["rows"]},
        "worked_ex2_500k_clean_hours": round(ex2_clean_hours, 2),
        "q320_false_reject_tau30": round(float(proxy["sample_false_reject_prob"][2]), 4),
        "q320_false_reject_tau35": round(float(proxy["sample_false_reject_prob"][3]), 4),
    }


def _run_e09_02_student(*, dnsmos_threshold: float = 3.0) -> dict[str, Any]:
    clips = [asdict(c) for c in DEFAULT_TEN_WILD_CLIPS]
    funnel = _stubs.todo_e09_02_emilia_funnel(
        clips,
        max_clipping_pct=0.10,
        min_sep_snr_db=2.0,
        max_diar_overlap=0.20,
        min_dur_s=3.0,
        max_dur_s=30.0,
        dnsmos_threshold=dnsmos_threshold,
        snr_threshold_db=10.0,
        max_wer=0.25,
    )
    return _format_e09_02(funnel)


def _ref_e09_02(*, dnsmos_threshold: float = 3.0) -> dict[str, Any]:
    funnel = emilia_ten_clip_funnel(dnsmos_threshold=dnsmos_threshold)
    return _format_e09_02(funnel)


def _encode_shingle_set(seq: Sequence[int], *, ngram_n: int, prime: int) -> set[int]:
    ids: set[int] = set()
    for shingle in extract_ngrams(seq, n=ngram_n):
        acc = 0
        for tok in shingle:
            acc = (acc * 4099 + int(tok) + 1) % prime
        ids.add(acc)
    return ids


def _format_e09_03(res: dict[str, Any]) -> dict[str, Any]:
    cfg_a = res.get("config_a") or next(v for k, v in res.items() if k.startswith("config_a_"))
    cfg_b = res["config_b_b32_r4"]
    return {
        "exact_jaccard_ab": round(float(res["exact_jaccard_ab"]), 6),
        "exact_jaccard_ac": round(float(res["exact_jaccard_ac"]), 6),
        "minhash_est_jaccard_ab": round(float(res["minhash_est_jaccard_ab"]), 4),
        "matched_bands_ab_of_16": int(res["matched_bands_ab"]),
        "matched_bands_ac_of_16": int(res["matched_bands_ac"]),
        "lsh_collide_ab": bool(res["lsh_collide_ab"]),
        "lsh_collide_ac": bool(res["lsh_collide_ac"]),
        "cfg_a_s_star": round(float(cfg_a["s_star"]), 6),
        "cfg_a_p_hit_s085": round(float(cfg_a["p_hit_s085"]), 6),
        "cfg_a_p_hit_s080": round(float(cfg_a["p_hit_s080"]), 6),
        "cfg_a_p_hit_s075": round(float(cfg_a["p_hit_s075"]), 6),
        "cfg_a_p_hit_s030": round(float(cfg_a["p_hit_s030"]), 6),
        "cfg_b_s_star": round(float(cfg_b["s_star"]), 6),
        "cfg_b_p_hit_s085": round(float(cfg_b["p_hit_s085"]), 12),
        "cfg_b_p_hit_s080": round(float(cfg_b["p_hit_s080"]), 12),
        "cfg_b_p_hit_s075": round(float(cfg_b["p_hit_s075"]), 12),
        "cfg_b_p_hit_s030": round(float(cfg_b["p_hit_s030"]), 6),
    }


def _run_e09_03_student(*, bands: int = 16) -> dict[str, Any]:
    seq_a = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)
    seq_b = (12, 45, 7, 99, 3, 18, 42, 7, 55, 88)
    seq_c = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)
    prime = (1 << 31) - 1
    shingles_a = _encode_shingle_set(seq_a, ngram_n=4, prime=prime)
    shingles_b = _encode_shingle_set(seq_b, ngram_n=4, prime=prime)
    shingles_c = _encode_shingle_set(seq_c, ngram_n=4, prime=prime)

    rows = max(1, 128 // int(bands))
    k_hashes = int(bands) * rows
    rng = np.random.default_rng(2026)
    a_coeffs = rng.integers(1, prime - 1, size=k_hashes, dtype=np.int64)
    b_coeffs = rng.integers(0, prime - 1, size=k_hashes, dtype=np.int64)
    res = _stubs.todo_e09_03_minhash_lsh(
        shingles_a,
        shingles_b,
        shingles_c,
        a_coeffs,
        b_coeffs,
        prime,
        bands=int(bands),
        rows=rows,
    )

    # Evaluate config_b (b=32, r=4) directly via student stub (zero oracle backfill).
    rng_b32 = np.random.default_rng(2026)
    a_b32 = rng_b32.integers(1, prime - 1, size=32 * 4, dtype=np.int64)
    b_b32 = rng_b32.integers(0, prime - 1, size=32 * 4, dtype=np.int64)
    res_b32 = _stubs.todo_e09_03_minhash_lsh(
        shingles_a,
        shingles_b,
        shingles_c,
        a_b32,
        b_b32,
        prime,
        bands=32,
        rows=4,
    )
    merged = dict(res)
    merged["config_b_b32_r4"] = res_b32["config_a"]
    return _format_e09_03(merged)


def _ref_e09_03(*, bands: int = 16) -> dict[str, Any]:
    rows = max(1, 128 // int(bands))
    res = audio_shingle_minhash_demo(bands=bands, rows=rows, seed=2026)
    return _format_e09_03(res)


def _format_e09_06(evo: dict[str, Any], ex3b: dict[str, Any]) -> dict[str, Any]:
    t0 = evo["trajectories"]["rho_0.00"]
    t25 = evo["trajectories"]["rho_0.25"]
    t50 = evo["trajectories"]["rho_0.50"]
    return {
        "alpha_eff": round(float(evo["alpha"]), 6),
        "rho00_gen10_var": round(float(t0["gen10_var"]), 6),
        "rho00_sigma_inf_sq": round(float(t0["sigma_inf_sq"]), 6),
        "rho25_gen10_var": round(float(t25["gen10_var"]), 6),
        "rho25_sigma_inf_sq": round(float(t25["sigma_inf_sq"]), 6),
        "rho25_gap_gen10": round(float(t25["gap_at_gen10"]), 6),
        "rho50_gen10_var": round(float(t50["gen10_var"]), 6),
        "rho50_sigma_inf_sq": round(float(t50["sigma_inf_sq"]), 6),
        "rho50_gap_gen10": round(float(t50["gap_at_gen10"]), 6),
        "max_closed_form_err": float(
            f"{max(t0['closed_form_max_err'], t25['closed_form_max_err'], t50['closed_form_max_err']):.3e}"
        ),
        "worked_ex3b_rho00_gen8": round(float(ex3b["trajectories"]["rho_0.00"]["variance_by_gen"][8]), 6),
        "worked_ex3b_rho30_inf": round(float(ex3b["trajectories"]["rho_0.30"]["sigma_inf_sq"]), 6),
    }


def _run_e09_06_student(*, gamma_dec: float = 0.85) -> dict[str, Any]:
    evo = _stubs.todo_e09_06_collapse_evolution(
        rho_reals=(0.0, 0.25, 0.50),
        n_generations=10,
        sigma0_sq=1.0,
        gamma_dec=gamma_dec,
        n_eff=100.0,
    )
    ex3b = _stubs.todo_e09_06_collapse_evolution(
        rho_reals=(0.0, 0.30),
        n_generations=8,
        sigma0_sq=1.0,
        gamma_dec=0.82,
        n_eff=None,
    )
    return _format_e09_06(evo, ex3b)


def _ref_e09_06(*, gamma_dec: float = 0.85) -> dict[str, Any]:
    evo = recursive_model_collapse_evolution(
        rho_reals=(0.0, 0.25, 0.50),
        n_generations=10,
        sigma0_sq=1.0,
        gamma_dec=gamma_dec,
        n_eff=100.0,
    )
    ex3b = recursive_model_collapse_evolution(
        rho_reals=(0.0, 0.30),
        n_generations=8,
        sigma0_sq=1.0,
        gamma_dec=0.82,
        n_eff=None,
    )
    return _format_e09_06(evo, ex3b)


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E11-02": StudentTaskSpec(
        id="E11-02",
        stub_file="codes/chapters/ch09/student/stubs.py",
        todo_fn_name="todo_e09_02_emilia_funnel",
        fn=_run_e09_02_student,
        ref_param_fn=_ref_e09_02,
        params=(
            ParamSpec(
                name="dnsmos_threshold",
                kind="float",
                default=3.0,
                min_val=2.0,
                max_val=4.2,
                desc_zh="Emilia 六阶段漏斗中的 DNSMOS 质量过滤阈值",
                desc_en="DNSMOS quality gate threshold for the Emilia S1-S6 cleaning funnel.",
            ),
        ),
        goal_zh="实现 10 片段 Emilia S1-S6 乘性清洗漏斗并核算留存率与精确率/召回率。",
        goal_en="Implement the 10-clip Emilia S1-S6 multiplicative cleaning funnel and verify retention and P/R.",
        hint_zh="验证各阶段条件通过率 r_k 乘积与总时长留存率严格一致。",
        hint_en="Verify that the product of conditional stage pass ratios r_k equals overall hour survival.",
    ),
    "E11-03": StudentTaskSpec(
        id="E11-03",
        stub_file="codes/chapters/ch09/student/stubs.py",
        todo_fn_name="todo_e09_03_minhash_lsh",
        fn=_run_e09_03_student,
        ref_param_fn=_ref_e09_03,
        params=(
            ParamSpec(
                name="bands",
                kind="int",
                default=16,
                min_val=4,
                max_val=64,
                desc_zh="MinHash LSH 波段数 b（每段行数 r = 128 // b）",
                desc_en="Number of MinHash LSH bands b (with rows per band r = 128 // b).",
            ),
        ),
        goal_zh="实现 4-gram 音频切片 Jaccard 相似度与 MinHash LSH S 曲线碰撞检测。",
        goal_en="Implement 4-gram audio shingle Jaccard similarity and MinHash LSH S-curve collision detection.",
        hint_zh="使用 P_hit(s) = 1 - (1 - s^r)^b 计算理论命中概率与阈值 s* = (1/b)^(1/r)。",
        hint_en="Use P_hit(s) = 1 - (1 - s^r)^b for hit probabilities and s* = (1/b)^(1/r) for the inflection point.",
    ),
    "E11-06": StudentTaskSpec(
        id="E11-06",
        stub_file="codes/chapters/ch09/student/stubs.py",
        todo_fn_name="todo_e09_06_collapse_evolution",
        fn=_run_e09_06_student,
        ref_param_fn=_ref_e09_06,
        params=(
            ParamSpec(
                name="gamma_dec",
                kind="float",
                default=0.85,
                min_val=0.5,
                max_val=0.99,
                desc_zh="递归合成世代间解码方差衰减系数 gamma_dec",
                desc_en="Per-generation variance decay factor gamma_dec in recursive synthetic training.",
            ),
        ),
        goal_zh="实现递归合成数据模型塌缩方差演化递推、稳态不动点与闭式误差核验。",
        goal_en="Implement recursive synthetic model collapse variance evolution, fixed point, and closed-form check.",
        hint_zh="递推 rho * sigma_0^2 + (1 - rho) * alpha * sigma_{t-1}^2 并对比非零不动点。",
        hint_en="Iterate rho * sigma_0^2 + (1 - rho) * alpha * sigma_{t-1}^2 and compare against the fixed point.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
