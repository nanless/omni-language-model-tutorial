"""Chapter 9 runnable zero-GPU experiments E09-01 through E09-12 (8 textbook + 4 CLI extensions).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch09.chapter09_experiments
    .venv/bin/python -m codes.chapters.ch09.chapter09_experiments --list
    .venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E09-02 --trace
    .venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 2 --lang en
    .venv/bin/python -m codes.chapters.ch09.chapter09_experiments --json
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

import numpy as np

from codes.chapters.ch09.core.data_pretraining import (
    aria_interleave_schedule,
    audio_shingle_minhash_demo,
    chinchilla_compute_optimal,
    distinct_4gram_ratio,
    dnsmos_bayesian_proxy_curve,
    emilia_ten_clip_funnel,
    emilia_ten_clip_threshold_sweep,
    five_domain_temperature_mix,
    multimodal_license_and_contamination_audit,
    omni_modality_balanced_loss,
    recursive_model_collapse_evolution,
    salad_kl_alignment_objective,
    semantic_bit_efficiency,
    sequence_packing_and_varlen_calculator,
    simulate_synchformer_five_lag_suite,
    text_replay_pareto_and_bound,
    webdataset_shard_throughput,
)

try:
    from codes.chapters.ch00.cli_runner import (
        ChapterCLI,
        ExerciseSpec,
        format_trace_step,
        to_jsonable,
    )

    _HAS_CLI_RUNNER = True
except ImportError:  # pragma: no cover - clean stdlib fallback when ch00.cli_runner is absent
    _HAS_CLI_RUNNER = False

    def format_trace_step(
        step_no: int,
        label: str,
        value: Any,
        *,
        shape: tuple[int, ...] | None = None,
        unit: str = "",
    ) -> str:
        shape_part = f" (shape={shape})" if shape is not None else ""
        unit_part = f" {unit}" if unit else ""
        return f"  [Step {step_no:02d}] {label}{shape_part}: {value}{unit_part}"


# ---------------------------------------------------------------------------
# Individual exercise runners (E09-01 .. E09-12)
# ---------------------------------------------------------------------------


def _run_e09_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-01 [Tier 1 Warmup]: Speech vs Text Bit-Efficiency, Scaling Law & SALAD KL."""
    hours = 1000.0
    compute_flops = 1e21

    # Compare 3 neural audio codec streams against conversational English text (3.5 subwords/s, 30 bps).
    sem_12p5_1cb = semantic_bit_efficiency(frame_rate_hz=12.5, q_eff=1, vocab_size=2048, h_text_bps=30.0, hours=hours)
    mimi_12p5_8cb = semantic_bit_efficiency(frame_rate_hz=12.5, q_eff=8, vocab_size=2048, h_text_bps=30.0, hours=hours)
    rvq_50hz_8cb = semantic_bit_efficiency(frame_rate_hz=50.0, q_eff=8, vocab_size=1024, h_text_bps=30.0, hours=hours)

    # Chinchilla compute-optimal (N*, D*) under C = 1e21 FLOPs for text vs diluted speech streams.
    opt_text = chinchilla_compute_optimal(compute_flops=compute_flops, dilution_factor=1.0)
    opt_sem1 = chinchilla_compute_optimal(compute_flops=compute_flops, dilution_factor=sem_12p5_1cb["dilution_factor"])
    opt_mimi = chinchilla_compute_optimal(compute_flops=compute_flops, dilution_factor=mimi_12p5_8cb["dilution_factor"])
    opt_50hz = chinchilla_compute_optimal(compute_flops=compute_flops, dilution_factor=rvq_50hz_8cb["dilution_factor"])

    # SALAD Eq. (9-2) forward-KL + CE distillation on a deterministic (4, 6) batch + finite-diff check.
    rng = np.random.default_rng(2026)
    teacher_logits = rng.normal(0.0, 1.4, size=(4, 6))  # (B=4, V=6)
    student_logits = teacher_logits + rng.normal(0.0, 0.7, size=(4, 6))  # (B=4, V=6)
    targets = np.argmax(teacher_logits, axis=-1)  # (B=4,)
    salad = salad_kl_alignment_objective(teacher_logits, student_logits, targets, lambda_ce=0.25)

    eps = 1e-6
    s_plus = student_logits.copy()
    s_minus = student_logits.copy()
    s_plus[0, 0] += eps
    s_minus[0, 0] -= eps
    fd_grad = (
        salad_kl_alignment_objective(teacher_logits, s_plus, targets, lambda_ce=0.25)["total_loss"]
        - salad_kl_alignment_objective(teacher_logits, s_minus, targets, lambda_ce=0.25)["total_loss"]
    ) / (2.0 * eps)
    salad_grad_fd_err = abs(float(salad["grad_student_logits"][0, 0]) - fd_grad)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Reference 1,000 h text stream (3.5 tok/s, 30 bit/s)", "12.60M tokens, eta_sem=1.0000"))
            print(format_trace_step(2, "12.5 Hz 1-cb semantic (V=2048)", f"137.5 bps, eta_sem={sem_12p5_1cb['eta_sem']:.4f}, 45.0M tok ({sem_12p5_1cb['dilution_factor']:.2f}x compute)"))
            print(format_trace_step(3, "12.5 Hz 8-cb Mimi (V=2048)", f"1100.0 bps, eta_sem={mimi_12p5_8cb['eta_sem']:.4f}, 360.0M tok ({mimi_12p5_8cb['dilution_factor']:.2f}x compute)"))
            print(format_trace_step(4, "50.0 Hz 8-cb RVQ (V=1024)", f"4000.0 bps, eta_sem={rvq_50hz_8cb['eta_sem']:.4f}, 1440.0M tok ({rvq_50hz_8cb['dilution_factor']:.2f}x compute)"))
            print(format_trace_step(5, "Chinchilla C=1e21 FLOPs text optimum", f"N*={opt_text['n_opt']/1e9:.3f}B, D*={opt_text['d_opt']/1e9:.3f}B, L*={opt_text['loss_opt']:.4f}"))
            print(format_trace_step(6, "Chinchilla C=1e21 FLOPs 50 Hz speech", f"N*={opt_50hz['n_opt']/1e9:.3f}B, D_raw*={opt_50hz['d_opt']/1e9:.3f}B, D_sem*={opt_50hz['d_semantic_opt']/1e9:.3f}B, L*={opt_50hz['loss_opt']:.4f}"))
            print(format_trace_step(7, "SALAD Eq. (9-2) KL + 0.25*CE", f"KL={salad['kl_loss']:.5f}, CE={salad['ce_loss']:.5f}, total={salad['total_loss']:.5f}, teacher H={salad['teacher_entropy_bits']:.3f} bits"))
        else:
            print(format_trace_step(1, "1,000 h 文本基准 (3.5 tok/s, 30 bit/s)", "12.60M tokens, eta_sem=1.0000"))
            print(format_trace_step(2, "12.5 Hz 单码本语义流 (V=2048)", f"137.5 bps, eta_sem={sem_12p5_1cb['eta_sem']:.4f}, 45.0M tok (等损算力 {sem_12p5_1cb['dilution_factor']:.2f}x)"))
            print(format_trace_step(3, "12.5 Hz 8码本 Mimi (V=2048)", f"1100.0 bps, eta_sem={mimi_12p5_8cb['eta_sem']:.4f}, 360.0M tok (等损算力 {mimi_12p5_8cb['dilution_factor']:.2f}x)"))
            print(format_trace_step(4, "50.0 Hz 8码本 RVQ (V=1024)", f"4000.0 bps, eta_sem={rvq_50hz_8cb['eta_sem']:.4f}, 1440.0M tok (等损算力 {rvq_50hz_8cb['dilution_factor']:.2f}x)"))
            print(format_trace_step(5, "Chinchilla C=1e21 FLOPs 纯文本最优", f"N*={opt_text['n_opt']/1e9:.3f}B, D*={opt_text['d_opt']/1e9:.3f}B, L*={opt_text['loss_opt']:.4f}"))
            print(format_trace_step(6, "Chinchilla C=1e21 FLOPs 50 Hz 语音", f"N*={opt_50hz['n_opt']/1e9:.3f}B, D_raw*={opt_50hz['d_opt']/1e9:.3f}B, D_sem*={opt_50hz['d_semantic_opt']/1e9:.3f}B, L*={opt_50hz['loss_opt']:.4f}"))
            print(format_trace_step(7, "SALAD 式(9-2) 前向KL+0.25*CE", f"KL={salad['kl_loss']:.5f}, CE={salad['ce_loss']:.5f}, 总损失={salad['total_loss']:.5f}, 教师熵={salad['teacher_entropy_bits']:.3f} bit"))

    return {
        "text_1000h_tokens_m": round(sem_12p5_1cb["text_tokens_equivalent"] / 1e6, 2),
        "sem12p5_1cb_eta_sem": round(sem_12p5_1cb["eta_sem"], 6),
        "sem12p5_1cb_tokens_m": round(sem_12p5_1cb["stream_tokens"] / 1e6, 2),
        "mimi12p5_8cb_eta_sem": round(mimi_12p5_8cb["eta_sem"], 6),
        "mimi12p5_8cb_tokens_m": round(mimi_12p5_8cb["stream_tokens"] / 1e6, 2),
        "rvq50hz_8cb_eta_sem": round(rvq_50hz_8cb["eta_sem"], 6),
        "rvq50hz_8cb_tokens_m": round(rvq_50hz_8cb["stream_tokens"] / 1e6, 2),
        "text_n_opt_b": round(opt_text["n_opt"] / 1e9, 4),
        "text_d_opt_b": round(opt_text["d_opt"] / 1e9, 4),
        "text_loss_opt": round(opt_text["loss_opt"], 5),
        "sem1_equal_loss_compute_mult": round(opt_sem1["equal_loss_compute_multiplier"], 4),
        "mimi_equal_loss_compute_mult": round(opt_mimi["equal_loss_compute_multiplier"], 4),
        "rvq50hz_equal_loss_compute_mult": round(opt_50hz["equal_loss_compute_multiplier"], 4),
        "rvq50hz_loss_opt_at_1e21": round(opt_50hz["loss_opt"], 5),
        "salad_kl_loss": round(salad["kl_loss"], 5),
        "salad_ce_loss": round(salad["ce_loss"], 5),
        "salad_total_loss": round(salad["total_loss"], 5),
        "salad_teacher_entropy_bits": round(salad["teacher_entropy_bits"], 4),
        "salad_grad_fd_err": float(f"{salad_grad_fd_err:.3e}"),
    }


def _run_e09_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-02 [Tier 2 Hand Derivation]: 10-Clip Concrete Emilia S1-S6 Funnel & DNSMOS Proxy."""
    funnel = emilia_ten_clip_funnel(dnsmos_threshold=3.0)
    sweep = emilia_ten_clip_threshold_sweep(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0))
    proxy = dnsmos_bayesian_proxy_curve(thresholds=(2.0, 2.5, 3.0, 3.5, 4.0), sigma_q=0.18, sample_q=3.20)

    # Exact verification of Ch 9 Worked Example 2 (500,000 h * prod r_k).
    ex2_ratios = (0.95, 0.97, 0.76, 0.75, 0.78, 0.88)
    ex2_prod = float(np.prod(ex2_ratios))
    ex2_clean_hours = 500_000.0 * ex2_prod

    if trace:
        header = (
            "  Clip | Dur(s) | BGM | SNR(raw->sep) | MOS(raw->sep) | Ovlp | WER  | Clean | Fate (@tau=3.0)"
            if lang == "en"
            else "  片段 | 时长(s)| BGM | SNR(原->分)   | MOS(原->分)   | 重叠 | WER  | 真干净| 命运 (@tau=3.0)"
        )
        print(header)
        print("  " + "-" * 90)
        for c in funnel["clip_traces"]:
            bgm_s = "Y" if c["has_bgm"] else "N"
            cln_s = "YES" if c["truly_clean"] else "NO "
            print(
                f"  {c['clip_id']}  | {c['duration_s']:5.1f}  |  {bgm_s}  | "
                f"{c['raw_snr_db']:5.1f} -> {c['sep_snr_db']:4.1f} | "
                f"{c['raw_dnsmos']:4.2f} -> {c['sep_dnsmos']:4.2f}  | "
                f"{c['diar_overlap']:4.2f} | {c['wer']:4.2f} |  {cln_s}  | {c['fate']} ({c['description']})"
            )
        print("")
        print(
            "  Stage Funnel (Eq. 11-3):" if lang == "en" else "  六阶段留存轨迹 (式 9-3):"
        )
        for idx, st in enumerate(funnel["stages"], start=1):
            print(
                format_trace_step(
                    idx,
                    st["stage"],
                    (
                        f"clips={st['clips_kept']}/10, kept={st['kept_seconds']:.1f}s "
                        f"({st['kept_hours']:.5f}h, surv={st['hour_survival']*100:.2f}%), "
                        f"r_k={st['conditional_pass_ratio']:.4f}, prec={st['precision']*100:.1f}%, "
                        f"rec={st['recall']*100:.1f}%"
                    ),
                )
            )
        print("")
        print(
            "  DNSMOS Threshold Sweep (10-clip + Eq. 11-4 Bayesian proxy for q=3.20, sigma_q=0.18):"
            if lang == "en"
            else "  DNSMOS 阈值扫描（10 片段 + 式 9-4 贝叶斯代理 q=3.20, sigma_q=0.18）:"
        )
        for idx, (row, fr, bprec) in enumerate(
            zip(sweep["rows"], proxy["sample_false_reject_prob"], proxy["posterior_precision"]),
            start=1,
        ):
            print(
                format_trace_step(
                    idx,
                    f"tau={row['dnsmos_threshold']:.1f}",
                    (
                        f"kept={row['clips_kept']}/10 ({row['hour_survival']*100:.2f}%), "
                        f"P={row['precision']*100:.1f}%, R={row['recall']*100:.1f}%, F1={row['f1']:.3f} | "
                        f"Eq.(9-4) P_false_rej(q=3.20)={fr*100:.2f}%, BayesPrec={bprec*100:.2f}%"
                    ),
                )
            )

    return {
        "raw_seconds": round(funnel["raw_seconds"], 1),
        "raw_hours": round(funnel["raw_hours"], 6),
        "kept_clips_tau30": funnel["final_clips_kept"],
        "kept_seconds_tau30": round(funnel["kept_seconds"], 1),
        "kept_hours_tau30": round(funnel["kept_hours"], 6),
        "hour_survival_tau30": round(funnel["hour_survival"], 6),
        "product_identity_err": float(f"{funnel['product_identity_err']:.3e}"),
        "precision_tau30": round(funnel["final_precision"], 4),
        "recall_tau30": round(funnel["final_recall"], 4),
        "f1_tau30": round(funnel["final_f1"], 4),
        "sweep_precision_by_tau": {f"{r['dnsmos_threshold']:.1f}": round(r["precision"], 4) for r in sweep["rows"]},
        "sweep_recall_by_tau": {f"{r['dnsmos_threshold']:.1f}": round(r["recall"], 4) for r in sweep["rows"]},
        "worked_ex2_500k_clean_hours": round(ex2_clean_hours, 2),
        "q320_false_reject_tau30": round(float(proxy["sample_false_reject_prob"][2]), 4),
        "q320_false_reject_tau35": round(float(proxy["sample_false_reject_prob"][3]), 4),
    }


def _lsh_summary(result: dict[str, Any]) -> str:
    """Keep the near-one probabilities distinguishable in the human-readable card."""
    return "\n".join(f"{key}: {value}" for key, value in result.items())


def _run_e09_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-03 [Tier 2 Hand Derivation]: 4-Gram Audio Shingles & MinHash LSH Band Curve."""
    res = audio_shingle_minhash_demo(bands=16, rows=8, seed=2026)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "4-gram shingles of seq_a", f"{res['shingles_a_count']} unique shingles"))
            print(format_trace_step(2, "4-gram shingles of seq_b", f"{res['shingles_b_count']} unique shingles"))
            print(format_trace_step(3, "Exact Jaccard s(A, B)", f"|A cap B|/|A cup B| = {res['intersection_ab']}/{res['union_ab']} = {res['exact_jaccard_ab']:.4f}"))
            print(format_trace_step(4, "Exact Jaccard s(A, C) (unrelated)", f"{res['exact_jaccard_ac']:.6f}"))
            print(format_trace_step(5, "K=128 MinHash LSH (b=16, r=8) empirical", f"est_J(A,B)={res['minhash_est_jaccard_ab']:.4f} ({res['matched_bands_ab']}/16 bands hit), est_J(A,C)={res['minhash_est_jaccard_ac']:.4f} ({res['matched_bands_ac']}/16 hit)"))
        else:
            print(format_trace_step(1, "音频序列 A 的 4-gram 切片集", f"共 {res['shingles_a_count']} 个唯一 4-gram"))
            print(format_trace_step(2, "重编码序列 B 的 4-gram 切片集", f"共 {res['shingles_b_count']} 个唯一 4-gram"))
            print(format_trace_step(3, "精确 Jaccard 相似度 s(A, B)", f"|A∩B|/|A∪B| = {res['intersection_ab']}/{res['union_ab']} = {res['exact_jaccard_ab']:.4f}"))
            print(format_trace_step(4, "无关序列 C 的精确 Jaccard s(A, C)", f"{res['exact_jaccard_ac']:.6f}"))
            print(format_trace_step(5, "K=128 MinHash LSH (b=16, r=8) 实测", f"估J(A,B)={res['minhash_est_jaccard_ab']:.4f} ({res['matched_bands_ab']}/16带碰撞), 估J(A,C)={res['minhash_est_jaccard_ac']:.4f} ({res['matched_bands_ac']}/16带碰撞)"))

        label = "Eq. (9-5) Config" if lang == "en" else "式 (9-5) 配置"
        for step, name, b, r in ((6, "A", 16, 8), (7, "B", 32, 4)):
            curve = res[f"config_{name.lower()}_b{b}_r{r}"]
            values = ", ".join(f"P({n/100:.2f})={curve[f'p_hit_s{n:03}']:.12f}"
                               for n in (85, 80, 75, 30))
            print(format_trace_step(step, f"{label} {name} (b={b}, r={r})",
                                    f"s*={curve['s_star']:.4f}, {values}"))

    return {
        "exact_jaccard_ab": round(res["exact_jaccard_ab"], 6),
        "exact_jaccard_ac": round(res["exact_jaccard_ac"], 6),
        "minhash_est_jaccard_ab": round(res["minhash_est_jaccard_ab"], 4),
        "matched_bands_ab_of_16": res["matched_bands_ab"],
        "matched_bands_ac_of_16": res["matched_bands_ac"],
        "lsh_collide_ab": res["lsh_collide_ab"],
        "lsh_collide_ac": res["lsh_collide_ac"],
        "cfg_a_s_star": round(res["config_a_b16_r8"]["s_star"], 6),
        "cfg_a_p_hit_s085": round(res["config_a_b16_r8"]["p_hit_s085"], 6),
        "cfg_a_p_hit_s080": round(res["config_a_b16_r8"]["p_hit_s080"], 6),
        "cfg_a_p_hit_s075": round(res["config_a_b16_r8"]["p_hit_s075"], 6),
        "cfg_a_p_hit_s030": round(res["config_a_b16_r8"]["p_hit_s030"], 6),
        "cfg_b_s_star": round(res["config_b_b32_r4"]["s_star"], 6),
        "cfg_b_p_hit_s085": round(res["config_b_b32_r4"]["p_hit_s085"], 12),
        "cfg_b_p_hit_s080": round(res["config_b_b32_r4"]["p_hit_s080"], 12),
        "cfg_b_p_hit_s075": round(res["config_b_b32_r4"]["p_hit_s075"], 12),
        "cfg_b_p_hit_s030": round(res["config_b_b32_r4"]["p_hit_s030"], 6),
    }


def _run_e09_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-04 [Tier 2 Hand Derivation]: Six-source exercise, five-source extension and separate clip audit."""
    from codes.chapters.ch09.core.data_pretraining import CorpusSourceRecord
    sources_2026 = (
        CorpusSourceRecord(
            name="DuplexChat",
            raw_hours=415000.0,
            l1_code_license="Apache-2.0",
            l2_teacher_license="Auto-Transcript",
            l3_audio_license="Metadata-Only-No-Audio-Redist",
            l4_consent_ok=False,
            commercial_clean_fraction=0.00,
            contagion_flag="TOS_NO_AUDIO_REDIST",
            eval_overlap_clips=6,
            audited_clips=100,
            remediation="Hard-block scraped raw audio; retain only licensed bilateral conversation recordings",
        ),
        CorpusSourceRecord(
            name="Emilia2",
            raw_hours=229000.0,
            l1_code_license="MIT",
            l2_teacher_license="MIT/CC-BY-4.0",
            l3_audio_license="CC-BY-NC-4.0",
            l4_consent_ok=False,
            commercial_clean_fraction=0.00,
            contagion_flag="NC_WEIGHT_CONTAGION",
            eval_overlap_clips=4,
            audited_clips=100,
            remediation="Hard-block CC-BY-NC-4.0 split for commercial base weights",
        ),
        CorpusSourceRecord(
            name="YODAS2-CC-BY",
            raw_hours=50000.0,
            l1_code_license="Apache-2.0",
            l2_teacher_license="Whisper-Pseudo",
            l3_audio_license="CC-BY-4.0 (1.2% eval overlap)",
            l4_consent_ok=True,
            commercial_clean_fraction=0.988,
            contagion_flag="CONDITIONAL_DECONTAM",
            eval_overlap_clips=12,
            audited_clips=1000,
            remediation="Strip 1.2% MinHash/speaker-overlap clips -> retain 49,400.0 h",
        ),
        CorpusSourceRecord(
            name="MLS",
            raw_hours=44500.0,
            l1_code_license="MIT",
            l2_teacher_license="Human-LibriVox",
            l3_audio_license="CC-BY-4.0 (0.8% eval overlap)",
            l4_consent_ok=True,
            commercial_clean_fraction=0.992,
            contagion_flag="CONDITIONAL_DECONTAM",
            eval_overlap_clips=8,
            audited_clips=1000,
            remediation="Strip 0.8% dev/test speaker overlap -> retain 44,144.0 h",
        ),
        CorpusSourceRecord(
            name="CommonVoice-CC0",
            raw_hours=2500.0,
            l1_code_license="MPL-2.0",
            l2_teacher_license="Community-Verified",
            l3_audio_license="CC0-1.0 (0.4% eval overlap)",
            l4_consent_ok=True,
            commercial_clean_fraction=0.996,
            contagion_flag="CONDITIONAL_DECONTAM",
            eval_overlap_clips=4,
            audited_clips=1000,
            remediation="Strip 0.4% eval transcript/speaker overlap -> retain 2,490.0 h",
        ),
    )
    audit = multimodal_license_and_contamination_audit(sources=sources_2026, speaker_cos_threshold=0.75)

    def summarize_hours(report: dict) -> dict:
        return {
            "source_hours": {r["name"]: r["raw_hours"] for r in report["source_reports"]},
            "retained_hours": {r["name"]: r["commercial_clean_hours"] for r in report["source_reports"]},
            **{k: report[k] for k in ("total_raw_hours", "commercial_clean_hours_after_filter", "clean_hour_fraction")},
        }

    exercise = summarize_hours(multimodal_license_and_contamination_audit())
    extension = summarize_hours(audit)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Six-source textbook audit (total vs commercial-clean)", f"{exercise['commercial_clean_hours_after_filter']:.3f} h / {exercise['total_raw_hours']:.1f} h ({exercise['clean_hour_fraction']*100:.2f}% clean after blocking NC/TOS sources)"))
            print(format_trace_step(2, "Five-source 2026 extension (total vs commercial-clean)", f"{extension['commercial_clean_hours_after_filter']:.1f} h / {extension['total_raw_hours']:.1f} h ({extension['clean_hour_fraction']*100:.2f}% clean after stripping eval overlap)"))
            print(format_trace_step(3, "Per-source 2026 gate decisions", "; ".join(f"{r['name']}: {r['gate_decision']} ({r['commercial_clean_hours']:.0f}h/{r['raw_hours']:.0f}h)" for r in audit["source_reports"])))
            print(format_trace_step(4, "Speaker-disjoint vs LSH-only contamination toy", f"raw_leak={audit['toy_raw_leak_rate']*100:.2f}% -> LSH-only={audit['toy_lsh_only_residual_leak_rate']*100:.2f}% -> full speaker+LSH gate={audit['toy_post_full_gate_leak_rate']*100:.2f}%"))
        else:
            print(format_trace_step(1, "六源主练习商用洁净时长核验", f"{exercise['commercial_clean_hours_after_filter']:.3f} h / {exercise['total_raw_hours']:.1f} h（拦截非商/禁止再分发语料后仅留 {exercise['clean_hour_fraction']*100:.2f}%）"))
            print(format_trace_step(2, "五源 2026 扩展场景洁净时长核验", f"{extension['commercial_clean_hours_after_filter']:.1f} h / {extension['total_raw_hours']:.1f} h（剔除评测重叠后保留 {extension['clean_hour_fraction']*100:.2f}%）"))
            print(format_trace_step(3, "五源逐项门禁判定与留存时长", "；".join(f"{r['name']}: {r['gate_decision']} ({r['commercial_clean_hours']:.0f}h/{r['raw_hours']:.0f}h)" for r in audit["source_reports"])))
            print(format_trace_step(4, "说话人互斥门禁 vs 仅文本/声学 LSH 对比", f"原始泄露={audit['toy_raw_leak_rate']*100:.2f}% -> 仅 LSH 残余={audit['toy_lsh_only_residual_leak_rate']*100:.2f}% -> 完整说话人+LSH 门禁={audit['toy_post_full_gate_leak_rate']*100:.2f}%"))

    return {
        "exercise_six_sources": exercise,
        "extension_five_sources": extension,
        "separate_six_clips": {k: v for k, v in audit.items() if k.startswith("toy_")},
        # Stable top-level hour fields refer to the five-source extension.
        "total_raw_hours": round(audit["total_raw_hours"], 1),
        "commercial_clean_hours_after_filter": round(audit["commercial_clean_hours_after_filter"], 1),
        "blocked_hours": round(audit["blocked_hours"], 1),
        "clean_hour_fraction": round(audit["clean_hour_fraction"], 6),
        "naive_mix_commercial_safe": audit["naive_mix_commercial_safe"],
        "n_blocked_sources": len(audit["blocked_sources"]),
        "n_conditional_sources": len(audit["conditional_sources"]),
        "raw_clip_leakage_rate": round(audit["raw_clip_leakage_rate"], 4),
        "toy_raw_leak_rate": round(audit["toy_raw_leak_rate"], 4),
        "toy_lsh_only_residual_leak_rate": round(audit["toy_lsh_only_residual_leak_rate"], 4),
        "toy_post_full_gate_leak_rate": round(audit["toy_post_full_gate_leak_rate"], 4),
    }


def _run_e09_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-05 [Tier 3 Code Lab]: Synchformer 5-Lag Audiovisual Alignment Filter."""
    suite = simulate_synchformer_five_lag_suite(
        candidate_lags_ms=(-240, -120, 0, 80, 200),
        t_frames=80,
        d_feat=16,
        fps=25.0,
        noise_std=0.35,
        margin_threshold=0.20,
        seed=2026,
    )

    if trace:
        hdr = (
            "  Clip                 | TrueLag | EstLag | DeltaAV | Peak   | Median | Margin | ITU[-125,+45] | Route"
            if lang == "en"
            else "  视频片段             | 真滞后  | 估滞后 | Δ_AV    | 峰值   | 中位值 | 显著度 | ITU[-125,+45] | 路由决策"
        )
        print(hdr)
        print("  " + "-" * 102)
        for c in [*suite["clips"], suite["offscreen_clip"]]:
            tl = "  None " if c["true_lag_ms"] is None else f"{c['true_lag_ms']:+5d}ms"
            dav = f"{-int(c['est_lag_ms']):+5d}ms"
            itu = "PASS" if c["in_itu_window"] else "FAIL"
            print(
                f"  {c['clip_label']:<20} | {tl} | {c['est_lag_ms']:+4d}ms | {dav} | {c['peak_score']:6.3f} | "
                f"{c['median_score']:6.3f} | {c['sync_margin']:6.3f} |     {itu}      | {c['route']}"
            )

    return {
        "candidate_lags_ms": suite["candidate_lags_ms"],
        "est_lags_ms": suite["est_lags_ms"],
        "est_delta_av_ms": [-int(x) for x in suite["est_lags_ms"]],
        "exact_lag_recovery": suite["exact_lag_recovery"],
        "itu_pass_mask": suite["pass_mask"],
        "n_passed_five_lags": suite["n_passed_five_lags"],
        "min_talking_head_margin": round(min(c["sync_margin"] for c in suite["clips"]), 4),
        "lag_0ms_peak_score": round(suite["clips"][2]["peak_score"], 4),
        "lag_pos80ms_peak_score": round(suite["clips"][3]["peak_score"], 4),
        "offscreen_sync_margin": round(suite["offscreen_clip"]["sync_margin"], 4),
        "offscreen_av_sync_pass": suite["offscreen_clip"]["av_sync_pass"],
        "offscreen_route": suite["offscreen_clip"]["route"],
    }


def _run_e09_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-06 [Tier 3 Code Lab]: Recursive Synthetic Model Collapse Gen 0 -> Gen 10."""
    evo = recursive_model_collapse_evolution(
        rho_reals=(0.0, 0.25, 0.50),
        n_generations=10,
        sigma0_sq=1.0,
        gamma_dec=0.85,
        n_eff=100.0,
    )
    # Cross-check Ch 9 Worked Example 3(b) exact closed-form numbers (alpha = 0.82).
    ex3b = recursive_model_collapse_evolution(
        rho_reals=(0.0, 0.30),
        n_generations=8,
        sigma0_sq=1.0,
        gamma_dec=0.82,
        n_eff=None,
    )

    t0 = evo["trajectories"]["rho_0.00"]
    t25 = evo["trajectories"]["rho_0.25"]
    t50 = evo["trajectories"]["rho_0.50"]

    if trace:
        hdr = (
            "  Gen | rho=0.00 (pure synth) | rho=0.25 (real anchor) | rho=0.50 (strong anchor)"
            if lang == "en"
            else "  代数| rho=0.00 (纯合成闭环) | rho=0.25 (真人锚定)    | rho=0.50 (强真人锚定)"
        )
        print(hdr)
        print("  " + "-" * 78)
        for g in range(evo["n_generations"] + 1):
            print(
                f"  G{g:02d} | {t0['variance_by_gen'][g]:21.6f} | "
                f"{t25['variance_by_gen'][g]:22.6f} | {t50['variance_by_gen'][g]:22.6f}"
            )
        print(
            f"  Inf | {t0['sigma_inf_sq']:21.6f} | {t25['sigma_inf_sq']:22.6f} | {t50['sigma_inf_sq']:22.6f}"
        )
        print(
            format_trace_step(
                1,
                "Worked Ex 3(b) (alpha=0.82)" if lang == "en" else "例题 3(b) 核验 (alpha=0.82)",
                (
                    f"rho=0 Gen8={ex3b['trajectories']['rho_0.00']['variance_by_gen'][8]*100:.2f}%, "
                    f"rho=0.30 sigma_inf^2={ex3b['trajectories']['rho_0.30']['sigma_inf_sq']*100:.2f}%"
                ),
            )
        )

    return {
        "alpha_eff": round(evo["alpha"], 6),
        "rho00_gen10_var": round(t0["gen10_var"], 6),
        "rho00_sigma_inf_sq": round(t0["sigma_inf_sq"], 6),
        "rho25_gen10_var": round(t25["gen10_var"], 6),
        "rho25_sigma_inf_sq": round(t25["sigma_inf_sq"], 6),
        "rho25_gap_gen10": round(t25["gap_at_gen10"], 6),
        "rho50_gen10_var": round(t50["gen10_var"], 6),
        "rho50_sigma_inf_sq": round(t50["sigma_inf_sq"], 6),
        "rho50_gap_gen10": round(t50["gap_at_gen10"], 6),
        "max_closed_form_err": float(
            f"{max(t0['closed_form_max_err'], t25['closed_form_max_err'], t50['closed_form_max_err']):.3e}"
        ),
        "worked_ex3b_rho00_gen8": round(float(ex3b["trajectories"]["rho_0.00"]["variance_by_gen"][8]), 6),
        "worked_ex3b_rho30_inf": round(float(ex3b["trajectories"]["rho_0.30"]["sigma_inf_sq"]), 6),
    }


def _run_e09_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-07 [Tier 3 Code Lab]: 4-Modality Loss Weighting & Text-Replay Pareto Knee."""
    # (a) Eq. (9-8) 4-modality batch from §9.5.2 (txt=35, img=0 inactive, aud=125, vid=5120)
    rng = np.random.default_rng(2026)
    batch_sec52 = {
        "txt": rng.uniform(1.8, 2.4, size=35),
        "img": np.array([], dtype=np.float64),  # Inactive modality tests zero-count guard
        "aud": rng.uniform(2.5, 3.3, size=125),
        "vid": rng.uniform(1.1, 1.5, size=5120),
    }
    omni_g0 = omni_modality_balanced_loss(batch_sec52, gamma=0.0)
    omni_g05 = omni_modality_balanced_loss(batch_sec52, gamma=0.5)
    omni_g1 = omni_modality_balanced_loss(batch_sec52, gamma=1.0)

    # Exact verification of Worked Example 3(a): txt=40, aud=125, vid=2560
    batch_ex3a = {"txt": np.ones(40), "aud": np.ones(125), "vid": np.ones(2560)}
    ex3a_g0 = omni_modality_balanced_loss(batch_ex3a, gamma=0.0)
    ex3a_g05 = omni_modality_balanced_loss(batch_ex3a, gamma=0.5)
    ex3a_txt_aud_g0 = ex3a_g0["grad_shares"]["txt"] + ex3a_g0["grad_shares"]["aud"]
    ex3a_txt_aud_g05 = ex3a_g05["grad_shares"]["txt"] + ex3a_g05["grad_shares"]["aud"]

    # (b) Shared fig55(b) / E10-02 text-replay ODE + Eq. (9-10) forgetting upper bound
    replay = text_replay_pareto_and_bound(replay_ratios=(0.0, 0.10, 0.25, 0.50, 0.75, 1.0), mu_iso=0.0)
    replay_molora = text_replay_pareto_and_bound(replay_ratios=(0.0, 0.50), mu_iso=float("inf"))

    # (c) Shared fig55(a) 5-domain temperature mixing ([50, 25, 15, 8, 2]%)
    mix_t2 = five_domain_temperature_mix(t_mix=2.0)
    mix_t3 = five_domain_temperature_mix(t_mix=3.0)

    if trace:
        print(
            format_trace_step(
                1,
                "Eq. (9-8) 10s video batch (txt=35, img=0, aud=125, vid=5120)"
                if lang == "en"
                else "式(9-8) 10s 视频批 (txt=35, img=0, aud=125, vid=5120)",
                (
                    f"gamma=0: vid={omni_g0['grad_shares']['vid']*100:.2f}%, txt+aud={(omni_g0['grad_shares']['txt']+omni_g0['grad_shares']['aud'])*100:.2f}% | "
                    f"gamma=0.5: vid={omni_g05['grad_shares']['vid']*100:.2f}%, txt+aud={(omni_g05['grad_shares']['txt']+omni_g05['grad_shares']['aud'])*100:.2f}% | "
                    f"gamma=1.0: each active={omni_g1['grad_shares']['vid']*100:.2f}%"
                ),
            )
        )
        print(
            format_trace_step(
                2,
                "Worked Ex 3(a) (40 txt, 125 aud, 2560 vid)" if lang == "en" else "例题 3(a) 核验 (40 txt, 125 aud, 2560 vid)",
                f"txt+aud share: gamma=0 -> {ex3a_txt_aud_g0*100:.2f}%, gamma=0.5 -> {ex3a_txt_aud_g05*100:.2f}% ({ex3a_txt_aud_g05/ex3a_txt_aud_g0:.2f}x boost)",
            )
        )
        print(
            "  rho_txt | TextAcc | AudioAcc | VoiceTaxDrop | Harmonic | Eq.(9-10) Bound"
            if lang == "en"
            else "  回放比例| 文本精度| 音频精度 | 语音税跌幅   | 调和均值 | 式(9-10)漂移上界"
        )
        print("  " + "-" * 74)
        for i, rho in enumerate(replay["replay_ratios"]):
            b_val = replay["drift_bound_eq09_10"][i]
            b_str = "unbounded (inf)" if not np.isfinite(b_val) else f"{b_val:.4f}"
            print(
                f"   {rho:5.2f}  | {replay['text_acc'][i]*100:6.2f}% | {replay['audio_acc'][i]*100:7.2f}% | "
                f"-{replay['voice_tax_drop'][i]*100:5.2f} pp    | {replay['joint_harmonic'][i]*100:7.2f}% | {b_str}"
            )
        print(
            format_trace_step(
                3,
                "Pareto knee (fig55(b) / E10-02 consistent)" if lang == "en" else "帕累托膝点 (与图55(b) / E10-02 严格一致)",
                f"rho*={replay['optimal_replay_ratio']:.2f}, peak_harmonic={replay['optimal_joint_harmonic']*100:.2f}%, MoLoRA drift_bound={replay_molora['drift_bound_eq09_10'][0]:.1f}",
            )
        )
        print(
            format_trace_step(
                4,
                "5-domain temp mix (fig55(a))" if lang == "en" else "五域温度混合 (图55(a))",
                f"rare 2% -> T=2: {mix_t2['low_resource_share']*100:.2f}% ({mix_t2['low_resource_boost']:.2f}x), T=3: {mix_t3['low_resource_share']*100:.2f}% ({mix_t3['low_resource_boost']:.2f}x)",
            )
        )

    return {
        "sec52_vid_share_gamma0": round(omni_g0["grad_shares"]["vid"], 4),
        "sec52_txt_aud_share_gamma0": round(omni_g0["grad_shares"]["txt"] + omni_g0["grad_shares"]["aud"], 4),
        "sec52_txt_aud_share_gamma05": round(omni_g05["grad_shares"]["txt"] + omni_g05["grad_shares"]["aud"], 4),
        "ex3a_txt_aud_gamma0": round(ex3a_txt_aud_g0, 4),
        "ex3a_txt_aud_gamma05": round(ex3a_txt_aud_g05, 4),
        "ex3a_boost_ratio": round(ex3a_txt_aud_g05 / ex3a_txt_aud_g0, 4),
        "text_acc_rho00": round(float(replay["text_acc"][0]), 4),
        "voice_tax_drop_rho00": round(float(replay["voice_tax_drop"][0]), 4),
        "text_acc_rho50": round(float(replay["text_acc"][3]), 4),
        "audio_acc_rho50": round(float(replay["audio_acc"][3]), 4),
        "harmonic_rho50": round(float(replay["joint_harmonic"][3]), 4),
        "optimal_replay_ratio": round(replay["optimal_replay_ratio"], 2),
        "optimal_joint_harmonic": round(replay["optimal_joint_harmonic"], 4),
        "drift_bound_rho10": round(float(replay["drift_bound_eq09_10"][1]), 4),
        "drift_bound_rho50": round(float(replay["drift_bound_eq09_10"][3]), 4),
        "molora_drift_bound": round(float(replay_molora["drift_bound_eq09_10"][0]), 4),
        "fig55a_rare_boost_t2": round(mix_t2["low_resource_boost"], 2),
        "fig55a_rare_boost_t3": round(mix_t3["low_resource_boost"], 2),
    }


def _run_e09_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-08 [Tier 4 System Design]: ARIA Packing & WebDataset Shard Throughput Calculator."""
    aria = aria_interleave_schedule(
        text_chunk_lens=(4, 4, 4, 4),
        speaking_rates_tps=(5.0, 3.5, 1.5, 8.0),
        frame_rate_hz=12.5,
        rho_min=2.0,
        rho_max=6.0,
    )
    wds = webdataset_shard_throughput(
        n_clips=100_000,
        avg_clip_kb=256.0,
        clips_per_shard=1_000,
        posix_iops_per_file=3.0,
        random_iops_cap=3_000.0,
        seq_bandwidth_mb_s=1_200.0,
        shard_open_ms=0.5,
    )
    toy_pack = sequence_packing_and_varlen_calculator(
        durations_s=(4.0, 6.0, 5.0, 40.0),
        token_rate_hz=12.5,
        fixed_batch_size=4,
        max_duration_s=60.0,
        pack_context_tokens=1024,
        n_buckets=2,
    )
    rng = np.random.default_rng(2026)
    corpus_durs = np.clip(rng.lognormal(mean=1.85, sigma=0.78, size=512), 1.0, 45.0)  # (512,)
    corpus_pack = sequence_packing_and_varlen_calculator(
        durations_s=corpus_durs,
        token_rate_hz=12.5,
        fixed_batch_size=16,
        max_duration_s=120.0,
        pack_context_tokens=2048,
        n_buckets=8,
    )

    if trace:
        print(
            "  ARIA Eq. (9-9) adaptive interleaving (f_r=12.5 Hz, clip=[2.0, 6.0]):"
            if lang == "en"
            else "  ARIA 式(9-9) 自适应交错调度 (f_r=12.5 Hz, 裁剪=[2.0, 6.0]):"
        )
        for ch in aria["chunks"]:
            tag = "CLAMPED" if ch["was_clamped"] else "native"
            print(
                format_trace_step(
                    ch["chunk_idx"] + 1,
                    f"r_spk={ch['r_spk_tps']:.1f} tok/s (n_txt={ch['n_txt']})",
                    f"raw_rho={ch['raw_ratio']:.2f} -> rho={ch['clipped_ratio']:.2f} ({tag}), n_aud={ch['n_aud_aria']} ({ch['chunk_audio_ms']:.0f} ms)",
                )
            )
        print(
            format_trace_step(
                5,
                "WebDataset 100k clips (25,000 MiB / 24.41 GiB) vs POSIX" if lang == "en" else "WebDataset 10万片段 (25,000 MiB / 24.41 GiB) 对比 POSIX",
                f"metadata IOPS {wds['posix_total_iops']:.0f} -> {wds['wds_metadata_ops']:.0f} ({wds['metadata_iops_reduction']:.0f}x fewer), throughput {wds['posix_eff_mb_s']:.1f} -> {wds['wds_eff_mb_s']:.1f} MiB/s ({wds['io_throughput_speedup']:.2f}x faster)",
            )
        )
        print(
            format_trace_step(
                6,
                "4-clip hand trace [4s, 6s, 5s, 40s]" if lang == "en" else "4 片段手算 [4s, 6s, 5s, 40s]",
                f"naive_pad_waste={toy_pack['naive_pad_waste']*100:.2f}%, cu_seqlens={toy_pack['sample_cu_seqlens']}, attn_speedup={toy_pack['attn_flop_speedup_varlen']:.2f}x, leakage={toy_pack['cross_example_leakage']:.1f}",
            )
        )
        print(
            format_trace_step(
                7,
                "512-clip corpus packing (pack=2048)" if lang == "en" else "512 片段流式打包 (pack=2048)",
                f"naive_waste={corpus_pack['naive_pad_waste']*100:.2f}% -> bucket={corpus_pack['bucket_pad_waste']*100:.2f}% -> varlen={corpus_pack['varlen_pad_waste']*100:.2f}% (attn {corpus_pack['attn_flop_speedup_varlen']:.2f}x speedup, leakage={corpus_pack['cross_example_leakage']:.1f})",
            )
        )

    return {
        "aria_chunk_aud_tokens": [c["n_aud_aria"] for c in aria["chunks"]],
        "aria_total_interleaved_tokens": aria["total_interleaved_tokens"],
        "aria_max_wait_ms": round(aria["max_chunk_wait_ms_aria"], 1),
        "unclamped_max_wait_ms": round(aria["max_chunk_wait_ms_unclamped"], 1),
        "wds_metadata_iops_reduction": round(wds["metadata_iops_reduction"], 1),
        "posix_eff_mb_s": round(wds["posix_eff_mb_s"], 2),
        "wds_eff_mb_s": round(wds["wds_eff_mb_s"], 2),
        "io_throughput_speedup": round(wds["io_throughput_speedup"], 4),
        "toy4_naive_pad_waste": round(toy_pack["naive_pad_waste"], 4),
        "toy4_varlen_attn_speedup": round(toy_pack["attn_flop_speedup_varlen"], 4),
        "toy4_cu_seqlens": toy_pack["sample_cu_seqlens"],
        "corpus512_naive_pad_waste": round(corpus_pack["naive_pad_waste"], 4),
        "corpus512_bucket_pad_waste": round(corpus_pack["bucket_pad_waste"], 4),
        "corpus512_varlen_pad_waste": round(corpus_pack["varlen_pad_waste"], 4),
        "corpus512_pad_reduction_pp": round(corpus_pack["padding_waste_reduction_pp"], 2),
        "corpus512_attn_speedup_bucket": round(corpus_pack["attn_flop_speedup_bucket"], 2),
        "corpus512_attn_speedup_varlen": round(corpus_pack["attn_flop_speedup_varlen"], 2),
        "cross_example_leakage": corpus_pack["cross_example_leakage"],
    }


def _run_e09_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-09 [Tier 1 Warmup]: SALAD Active Uncertainty Curation — Per-Clip KL Ranking & Pruning."""
    rng = np.random.default_rng(909)
    n_clips, vocab = 16, 6
    teacher_logits = rng.normal(0.0, 1.5, size=(n_clips, vocab))
    noise_scale = np.array([1.45, 1.35, 1.25, 1.15] + [0.18] * 12, dtype=np.float64)[:, None]
    student_logits = teacher_logits + rng.normal(0.0, 1.0, size=(n_clips, vocab)) * noise_scale

    per_clip_kl: list[float] = []
    for idx in range(n_clips):
        t_row = teacher_logits[idx : idx + 1]
        s_row = student_logits[idx : idx + 1]
        tgt = np.array([int(np.argmax(t_row[0]))], dtype=np.int64)
        per_clip_kl.append(float(salad_kl_alignment_objective(t_row, s_row, tgt, lambda_ce=0.0)["kl_loss"]))

    kl_arr = np.asarray(per_clip_kl, dtype=np.float64)
    total_kl = float(np.sum(kl_arr))
    top_k = 4
    top_idx = np.argsort(kl_arr)[::-1][:top_k]
    captured_kl_share = float(np.sum(kl_arr[top_idx]) / max(total_kl, 1e-12))
    uniform_expected_share = top_k / float(n_clips)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "16-clip candidate pool mean/max forward KL", f"mean={float(np.mean(kl_arr)):.4f}, max={float(np.max(kl_arr)):.4f} nats"))
            print(format_trace_step(2, "Top-25% (4/16) SALAD uncertainty selection", f"idx={top_idx.tolist()}, KL share={captured_kl_share*100:.2f}% vs random 25.00% ({captured_kl_share/uniform_expected_share:.2f}x density)"))
        else:
            print(format_trace_step(1, "16 片段候选池均值/最大前向 KL", f"mean={float(np.mean(kl_arr)):.4f}, max={float(np.max(kl_arr)):.4f} nats"))
            print(format_trace_step(2, "Top-25% (4/16) SALAD 主动筛选", f"命中={top_idx.tolist()}, 捕获 KL 信号={captured_kl_share*100:.2f}% vs 随机 25.00%（密度提升 {captured_kl_share/uniform_expected_share:.2f}x）"))

    return {
        "pool_size": n_clips,
        "selected_k": top_k,
        "compute_budget_fraction": round(uniform_expected_share, 4),
        "top_selected_indices": [int(i) for i in top_idx],
        "captured_kl_share": round(captured_kl_share, 4),
        "info_density_gain_x": round(captured_kl_share / uniform_expected_share, 3),
        "ood_recall_in_top4": round(float(np.sum(top_idx < 4) / 4.0), 4),
    }


def _run_e09_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-10 [Tier 2 Hand Derivation]: 5-Domain Temperature Mixing Entropy & Rare-Domain Epoch Cap."""
    raw_shares = np.array([50.0, 25.0, 15.0, 8.0, 2.0], dtype=np.float64)
    total_corpus_tokens_b = 200.0
    training_budget_tokens_b = 150.0
    rare_available_b = total_corpus_tokens_b * (raw_shares[-1] / 100.0)

    rows: dict[str, dict[str, float]] = {}
    for idx, t_mix in enumerate((1.0, 2.0, 3.0, 5.0), start=1):
        mix = five_domain_temperature_mix(raw_shares, t_mix=t_mix)
        probs = np.asarray(mix["probs"], dtype=np.float64)
        entropy_bits = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-15))))
        rare_sampled_b = training_budget_tokens_b * float(probs[-1])
        rare_epochs = rare_sampled_b / rare_available_b
        rows[f"T{int(t_mix)}"] = {
            "entropy_bits": round(entropy_bits, 4),
            "rare_share": round(float(probs[-1]), 4),
            "rare_epochs": round(rare_epochs, 3),
        }
        if trace:
            if lang == "en":
                flag = "BREACH >4 ep!" if rare_epochs > 4.0 else "SAFE <=4 ep"
                print(
                    format_trace_step(
                        idx,
                        f"T_mix={t_mix:.1f}",
                        f"H={entropy_bits:.4f} bits, rare_share={probs[-1]*100:.2f}%, rare_epochs={rare_epochs:.2f}x ({flag})",
                    )
                )
            else:
                flag_zh = "超过 4 轮过拟合红线！" if rare_epochs > 4.0 else "安全 <=4 轮"
                print(
                    format_trace_step(
                        idx,
                        f"采样温度 T_mix={t_mix:.1f}",
                        f"域分布熵 H={entropy_bits:.4f} bits，稀缺域占比={probs[-1]*100:.2f}%，有效复读={rare_epochs:.2f} 轮（{flag_zh}）",
                    )
                )

    return {
        "entropy_bits_t1": rows["T1"]["entropy_bits"],
        "entropy_bits_t3": rows["T3"]["entropy_bits"],
        "entropy_bits_t5": rows["T5"]["entropy_bits"],
        "rare_epochs_t1": rows["T1"]["rare_epochs"],
        "rare_epochs_t2": rows["T2"]["rare_epochs"],
        "rare_epochs_t3": rows["T3"]["rare_epochs"],
        "rare_epochs_t5": rows["T5"]["rare_epochs"],
        "t3_within_4epoch_cap": bool(rows["T3"]["rare_epochs"] <= 4.0),
        "t5_breaches_4epoch_cap": bool(rows["T5"]["rare_epochs"] > 4.0),
    }


def _run_e09_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-11 [Tier 3 Code Lab]: Pseudo-Label Silence-Hallucination Filter (CPS + 4-Gram Diversity Gate)."""
    candidates = (
        ("P01_clean_news", 10.0, 3.42, "今天上午全模态语音评测基准正式发布并开源全部脚本", True),
        ("P02_clean_dialog", 8.0, 3.18, "请帮我核对一下第三章流式声码器的首包延迟预算", True),
        ("P03_bgm_loop_halluc", 12.0, 3.25, "感谢观看感谢观看感谢观看感谢观看感谢观看感谢观看", False),
        ("P04_silence_sub_halluc", 15.0, 3.12, "请订阅点赞转发请订阅点赞转发请订阅点赞转发", False),
        ("P05_fast_gibberish", 2.0, 3.15, "啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊啊", False),
        ("P06_empty_music_drop", 14.0, 3.30, "嗯", False),
    )
    dnsmos_only_kept = 0
    dnsmos_halluc_leaked = 0
    joint_kept = 0
    joint_true_clean = 0
    total_true_clean = sum(1 for *_, is_clean in candidates if is_clean)

    for idx, (cid, dur_s, mos, text, is_clean) in enumerate(candidates, start=1):
        cps = len(text) / dur_s
        unique_4gram_ratio = distinct_4gram_ratio(text)
        mos_ok = mos >= 3.0
        joint_ok = mos_ok and (1.2 <= cps <= 9.0) and unique_4gram_ratio is not None and unique_4gram_ratio >= 0.65
        if mos_ok:
            dnsmos_only_kept += 1
            if not is_clean:
                dnsmos_halluc_leaked += 1
        if joint_ok:
            joint_kept += 1
            if is_clean:
                joint_true_clean += 1
        if trace:
            ratio = "N/A" if unique_4gram_ratio is None else f"{unique_4gram_ratio:.2f}"
            if lang == "en":
                verdict = "KEEP" if joint_ok else "REJECT_HALLUC"
                print(format_trace_step(idx, cid, f"DNSMOS={mos:.2f}, CPS={cps:.2f} ch/s, uniq4g={ratio} -> {verdict}"))
            else:
                verdict_zh = "保留" if joint_ok else "拦截幻觉"
                print(format_trace_step(idx, f"样本 {cid}", f"DNSMOS={mos:.2f}，字速={cps:.2f} 字/秒，4-gram 唯一比={ratio} -> {verdict_zh}"))

    return {
        "total_candidates": len(candidates),
        "dnsmos_only_kept": dnsmos_only_kept,
        "dnsmos_hallucination_leaks": dnsmos_halluc_leaked,
        "joint_gate_kept": joint_kept,
        "joint_gate_precision": round(joint_true_clean / max(joint_kept, 1), 4),
        "joint_gate_recall": round(joint_true_clean / max(total_true_clean, 1), 4),
        "joint_gate_hallucination_leaks": int(joint_kept - joint_true_clean),
    }


def _run_e09_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E09-12 [Tier 4 System Design]: Cluster-Scale Long-Tail Sequence Packing — Buckets vs. cu_seqlens."""
    rng = np.random.default_rng(912)
    durs = np.clip(rng.lognormal(mean=1.95, sigma=0.85, size=384), 1.0, 60.0)
    b1 = sequence_packing_and_varlen_calculator(durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=60.0, pack_context_tokens=2048, n_buckets=1)
    b4 = sequence_packing_and_varlen_calculator(durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=60.0, pack_context_tokens=2048, n_buckets=4)
    b16 = sequence_packing_and_varlen_calculator(durs, token_rate_hz=12.5, fixed_batch_size=16, max_duration_s=60.0, pack_context_tokens=2048, n_buckets=16)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Naive fixed padding (60 s max)", f"pad_waste={b1['naive_pad_waste']*100:.2f}%"))
            print(format_trace_step(2, "Dynamic length bucketing (B=4 -> B=16)", f"waste={b4['bucket_pad_waste']*100:.2f}% -> {b16['bucket_pad_waste']*100:.2f}% (attn {b16['attn_flop_speedup_bucket']:.2f}x)"))
            print(format_trace_step(3, "Varlen cu_seqlens stream packing (2048)", f"waste={b16['varlen_pad_waste']*100:.2f}%, attn_speedup={b16['attn_flop_speedup_varlen']:.2f}x, leakage={b16['cross_example_leakage']:.1f}"))
        else:
            print(format_trace_step(1, "朴素定长填充（按 60 s 上限补零）", f"填充浪费率={b1['naive_pad_waste']*100:.2f}%"))
            print(format_trace_step(2, "动态分桶打包（B=4 -> B=16 桶）", f"浪费率由 {b4['bucket_pad_waste']*100:.2f}% 降至 {b16['bucket_pad_waste']*100:.2f}%（注意力提速 {b16['attn_flop_speedup_bucket']:.2f}x）"))
            print(format_trace_step(3, "Varlen cu_seqlens 流式打包（上限 2048）", f"浪费率={b16['varlen_pad_waste']*100:.2f}%，注意力提速={b16['attn_flop_speedup_varlen']:.2f}x，跨样本泄漏={b16['cross_example_leakage']:.1f}"))

    return {
        "naive_pad_waste": round(float(b1["naive_pad_waste"]), 4),
        "bucket4_pad_waste": round(float(b4["bucket_pad_waste"]), 4),
        "bucket16_pad_waste": round(float(b16["bucket_pad_waste"]), 4),
        "varlen_pad_waste": round(float(b16["varlen_pad_waste"]), 4),
        "attn_speedup_bucket16_x": round(float(b16["attn_flop_speedup_bucket"]), 2),
        "attn_speedup_varlen_x": round(float(b16["attn_flop_speedup_varlen"]), 2),
        "cross_example_leakage": float(b16["cross_example_leakage"]),
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (12 dedicated Chapter 9 exercises E09-01..12)
# ---------------------------------------------------------------------------

_EXERCISE_DEFS: tuple[dict[str, Any], ...] = (
    {
        "id": "E11-01", "aliases": ("E09-01",),
        "tier": 1,
        "title_zh": "语音与文本信息密度、缩放律预算与 SALAD 前向 KL 对齐",
        "title_en": "Speech vs Text Information-Density, Scaling-Law Budget & SALAD KL",
        "equations": ("Eq. 11-1", "Eq. 11-2"),
        "epistemic": "exact",
        "section": "§11.1",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "将帧率 f_r 从 50 Hz 降至 12.5 Hz 单码本，观察等损失算力倍率如何骤降 29×。",
        "try_it_en": "Lower frame_rate_hz from 50 Hz (8 cb) to 12.5 Hz (1 cb) and watch equal-loss compute drop 29x.",
        "fn": _run_e09_01,
    },
    {
        "id": "E11-02", "aliases": ("E09-02",),
        "tier": 2,
        "title_zh": "10 片段 Emilia S1–S6 野生音频清洗漏斗与 DNSMOS 代理误差",
        "title_en": "10-Clip Concrete Emilia S1-S6 Cleaning Funnel & DNSMOS Proxy Curve",
        "equations": ("Eq. 11-3", "Eq. 11-4"),
        "epistemic": "exact",
        "section": "§11.3",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "调节 DNSMOS 门限参数 dnsmos_threshold（如 3.0 与 3.5），定位情绪人声 C09 遭误杀的召回断崖。",
        "try_it_en": "Sweep dnsmos_threshold (e.g., 3.0 vs. 3.5) to locate the recall cliff where expressive voice C09 is falsely dropped.",
        "fn": _run_e09_02,
    },
    {
        "id": "E11-03", "aliases": ("E09-03",),
        "tier": 2,
        "title_zh": "音频 Token 4-Gram 切片 Jaccard 与 MinHash LSH 分带召回曲线",
        "title_en": "Audio-Token 4-Gram Shingle Jaccard & MinHash LSH Band S-Curve",
        "summary_zh": _lsh_summary,
        "summary_en": _lsh_summary,
        "equations": ("Eq. 11-5",),
        "epistemic": "exact",
        "section": "§11.4.1",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "调节 LSH 分带数 bands（默认 16，可改 8 或 32），对比不同分带配置在无关语音 s=0.30 上的误碰撞率。",
        "try_it_en": "Sweep LSH band count bands (default 16, try 8 or 32) to compare false collision rates on unrelated speech (s=0.30).",
        "fn": _run_e09_03,
    },
    {
        "id": "E11-04", "aliases": ("E09-04",),
        "tier": 2,
        "title_zh": "六源许可题、五源扩展与独立切片防污染练习",
        "title_en": "Six-Source Exercise, Five-Source Extension and Separate Clip Audit",
        "equations": ("§11.2.3", "§11.4.1"),
        "epistemic": "exact",
        "section": "§11.2.3",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "核对六源主练习洁净商用余量（1,044.474 h，0.81%）与五源扩展场景（96,034.0 h，12.96%）。",
        "try_it_en": "Compare clean commercial yield in exercise_six_sources (1,044.474 h, 0.81%) vs extension_five_sources (96,034.0 h, 12.96%).",
        "fn": _run_e09_04,
    },
    {
        "id": "E11-05", "aliases": ("E09-05",),
        "tier": 3,
        "title_zh": "Synchformer 5 时延音画对齐过滤与 ITU-R BT.1359 同步窗",
        "title_en": "Synchformer 5-Lag Audiovisual Alignment Filter & ITU-R BT.1359 Gate",
        "equations": ("Eq. 11-6",),
        "epistemic": "mechanistic_toy",
        "section": "§11.4.2",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "验证滞后 +80 ms（Δ_AV=-80 ms）通过而提前 -120 ms（Δ_AV=+120 ms）越过 [-125,+45] ms 红线被拒及离屏旁白分流。",
        "try_it_en": "Verify ITU-R BT.1359-1 Δ_AV∈[-125,+45] ms (lag +80 ms / Δ_AV=-80 ms passes; lag -120 ms / Δ_AV=+120 ms fails) and voiceover routing.",
        "fn": _run_e09_05,
    },
    {
        "id": "E11-06", "aliases": ("E09-06",),
        "tier": 3,
        "title_zh": "递归合成数据模型塌缩 Gen 0→Gen 10 演化与稳态不动点核验",
        "title_en": "Recursive Synthetic Model Collapse Gen 0 -> Gen 10 & Fixed Point",
        "equations": ("Eq. 11-7",),
        "epistemic": "exact",
        "section": "§11.4.3",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "调节合成方差衰减系数 gamma_dec（0.50–0.99，默认 0.85），对比纯合成 rho=0.00 韵律归零与混入 25%/50% 真人锚定后的稳态不动点。",
        "try_it_en": "Sweep synthetic variance decay gamma_dec (0.50-0.99, default 0.85) to contrast rho=0.00 collapse vs. 25%/50% human-anchored fixed points.",
        "fn": _run_e09_06,
    },
    {
        "id": "E11-07", "aliases": ("E09-07",),
        "tier": 3,
        "title_zh": "四模态损失重加权、五阶段预训练课程与文本回放帕累托膝点",
        "title_en": "4-Modality Loss Reweighting, 5-Stage Curriculum & Text-Replay Pareto Knee",
        "equations": ("Eq. 11-8", "Eq. 11-10"),
        "epistemic": "mechanistic_toy",
        "section": "§11.5",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "调大 gamma=0.5 打破 97% 视频梯度霸权，并在阶段 2 核验 rho*=0.55 防语音税最优膝点。",
        "try_it_en": "Set gamma=0.5 to break 97% video gradient dominance and verify Stage-2 replay knee rho*=0.55.",
        "fn": _run_e09_07,
    },
    {
        "id": "E11-08", "aliases": ("E09-08",),
        "tier": 4,
        "title_zh": "ARIA 自适应速率交错打包与 WebDataset 顺序分片吞吐计算器",
        "title_en": "ARIA Adaptive Packing & WebDataset Shard Throughput Calculator",
        "equations": ("Eq. 11-9", "§11.3.3"),
        "epistemic": "exact",
        "section": "§11.3.3 & §11.5.2",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "观察 WebDataset 1000 片段/分片带来 3,000× 元数据 IOPS 降幅与 varlen 零跨样本泄漏。",
        "try_it_en": "Observe 3,000x metadata IOPS reduction from WebDataset shards and exact 0.0 varlen cross-doc leakage.",
        "fn": _run_e09_08,
    },
    {
        "id": "E11-09", "aliases": ("E09-09",),
        "tier": 1,
        "title_zh": "SALAD 主动不确定性筛选：教师-学生逐样本 KL 排序与冗余裁剪",
        "title_en": "SALAD Active Uncertainty Curation: Per-Clip KL Ranking & Redundancy Pruning",
        "equations": ("Eq. 11-2",),
        "epistemic": "exact",
        "section": "§11.1.2",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "仅保留 Top-25% 高 KL 信息增益语音，观察捕获 >65% 蒸馏信号同时省下 75% 算力。",
        "try_it_en": "Keep only the top-25% high-KL speech clips to capture >65% distillation signal at 25% compute.",
        "fn": _run_e09_09,
    },
    {
        "id": "E11-10", "aliases": ("E09-10",),
        "tier": 2,
        "title_zh": "五域多语种温度采样熵增与低资源过拟合轮次硬上限核算",
        "title_en": "5-Domain Temperature Mixing Entropy & Rare-Domain Epoch-Cap Audit",
        "equations": ("§11.5.3",),
        "epistemic": "exact",
        "section": "§11.5.3",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "核算 T_mix 从 1 升至 5 时 2% 稀缺语种有效复读轮次如何突破 4-epoch 记忆红线。",
        "try_it_en": "Audit how raising T_mix from 1 to 5 pushes the 2% rare domain past a 4-epoch memorization cap.",
        "fn": _run_e09_10,
    },
    {
        "id": "E11-11", "aliases": ("E09-11",),
        "tier": 3,
        "title_zh": "伪标签筛查中的字速与不同 4-gram 占比",
        "title_en": "Screening Pseudo-Labels with Character Rate and Distinct 4-Gram Ratio",
        "equations": ("Eq. 11-3",),
        "epistemic": "exact",
        "section": "§11.3.1",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "本例筛掉了四个负例。若正常台词也重复，是否会误删？不足四个字时没有可评分的窗口。",
        "try_it_en": "The filter rejects four negative examples here. Could it reject valid repetition? Fewer than four characters give no window to score.",
        "fn": _run_e09_11,
    },
    {
        "id": "E11-12", "aliases": ("E09-12",),
        "tier": 4,
        "title_zh": "万卡流式长尾序列打包：动态分桶 vs. cu_seqlens 零泄漏注意力账本",
        "title_en": "Cluster-Scale Long-Tail Sequence Packing: Dynamic Buckets vs. cu_seqlens",
        "equations": ("§11.3.3",),
        "epistemic": "exact",
        "section": "§11.3.3",
        "kernel": "ch09/core/data_pretraining.py",
        "try_it_zh": "扫描分桶数 B=1..16 与 varlen 打包上限，量化有效 token 利用率与二次方注意力提速。",
        "try_it_en": "Sweep bucket count B=1..16 against varlen cu_seqlens packing to quantify utilization and FLOP speedup.",
        "fn": _run_e09_12,
    },
)


def _build_cli() -> Any:
    """Build unified ChapterCLI when codes.chapters.ch00.cli_runner is importable."""
    specs = tuple(ExerciseSpec(**entry) for entry in _EXERCISE_DEFS)
    return ChapterCLI(
        chapter_id="ch09",
        title_zh="第 11 章 · 音频数据工程、数据集治理与多模态预训练",
        title_en="Chapter 11: Audio Data Engineering, Dataset Curation & Multimodal Pretraining",
        specs=specs,
    )


def run_all_experiments() -> dict[str, dict[str, Any]]:
    """Execute E09-01..E09-12 (8 textbook + 4 CLI extensions) deterministically on CPU."""
    return {entry["id"]: entry["fn"](trace=False, lang="zh") for entry in _EXERCISE_DEFS}


def _fallback_main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Pure stdlib argparse fallback CLI (zero dependency on ch00.cli_runner)."""
    parser = argparse.ArgumentParser(
        prog="ch09",
        description="Chapter 9 zero-GPU data engineering & multimodal pretraining experiments",
    )
    parser.add_argument("--list", action="store_true", help="List E09-01..E09-12 without executing.")
    parser.add_argument("-e", "--exercise", action="append", help="Exercise ID(s), comma-separated or repeatable.")
    parser.add_argument("--tier", action="append", help="Filter by tier 1..4.")
    parser.add_argument("--trace", action="store_true", help="Print step-by-step pedagogical trace.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Output language.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    by_id = {e["id"].lower(): e for e in _EXERCISE_DEFS}
    selected = list(_EXERCISE_DEFS)
    if args.exercise:
        req = [tok.strip() for raw in args.exercise for tok in raw.split(",") if tok.strip()]
        unknown = [t for t in req if t.lower() not in by_id]
        if unknown:
            parser.error(f"Unknown exercise ID(s): {', '.join(unknown)}")
        selected = [by_id[t.lower()] for t in req]
    if args.tier:
        tiers = {int(tok.strip()) for raw in args.tier for tok in raw.split(",") if tok.strip()}
        selected = [e for e in selected if e["tier"] in tiers]

    if args.list:
        if not args.quiet:
            for e in selected:
                title = e["title_en"] if args.lang == "en" else e["title_zh"]
                print(f"{e['id']} | Tier {e['tier']} | {e['epistemic']} | {', '.join(e['equations'])} | {title}")
        return {}

    results: dict[str, Any] = {}
    for e in selected:
        results[e["id"]] = e["fn"](trace=(args.trace and not args.as_json and not args.quiet), lang=args.lang)

    if not args.quiet:
        if args.as_json:
            print(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            for eid, summary in results.items():
                print(f"[{eid}] {summary}")
    return results


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Unified CLI entry point delegating to ch00.cli_runner when available."""
    if _HAS_CLI_RUNNER:
        return _build_cli().run(argv)
    return _fallback_main(argv)



# Public solve_e09_* wrappers (ISS-P2-05)
def solve_e09_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-01 delegating directly to _run_e09_01."""
    return _run_e09_01(trace=trace, lang=lang)

def solve_e09_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-02 delegating directly to _run_e09_02."""
    return _run_e09_02(trace=trace, lang=lang)

def solve_e09_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-03 delegating directly to _run_e09_03."""
    return _run_e09_03(trace=trace, lang=lang)

def solve_e09_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-04 delegating directly to _run_e09_04."""
    return _run_e09_04(trace=trace, lang=lang)

def solve_e09_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-05 delegating directly to _run_e09_05."""
    return _run_e09_05(trace=trace, lang=lang)

def solve_e09_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-06 delegating directly to _run_e09_06."""
    return _run_e09_06(trace=trace, lang=lang)

def solve_e09_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-07 delegating directly to _run_e09_07."""
    return _run_e09_07(trace=trace, lang=lang)

def solve_e09_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-08 delegating directly to _run_e09_08."""
    return _run_e09_08(trace=trace, lang=lang)

def solve_e09_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-09 delegating directly to _run_e09_09."""
    return _run_e09_09(trace=trace, lang=lang)

def solve_e09_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-10 delegating directly to _run_e09_10."""
    return _run_e09_10(trace=trace, lang=lang)

def solve_e09_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-11 delegating directly to _run_e09_11."""
    return _run_e09_11(trace=trace, lang=lang)

def solve_e09_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """Public wrapper for E09-12 delegating directly to _run_e09_12."""
    return _run_e09_12(trace=trace, lang=lang)


build_cli = _build_cli

__all__ = [
    "build_cli",
    "main",
    "run_all_experiments",
    "solve_e09_01",
    "solve_e09_02",
    "solve_e09_03",
    "solve_e09_04",
    "solve_e09_05",
    "solve_e09_06",
    "solve_e09_07",
    "solve_e09_08",
    "solve_e09_09",
    "solve_e09_10",
    "solve_e09_11",
    "solve_e09_12",
]

if __name__ == "__main__":
    raise SystemExit(_build_cli().main(sys.argv[1:]))
