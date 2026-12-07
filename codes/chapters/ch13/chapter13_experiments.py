"""Chapter 13 runnable zero-GPU experiments E13-01 through E13-16.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch13.chapter13_experiments
"""
from __future__ import annotations

import math
import time

import numpy as np

from codes.chapters.ch13.core.wer_normalizer_traps import (
    bradley_terry_bootstrap_ci,
    build_selection_scenarios,
    compute_cer,
    compute_cpwer,
    compute_fad_psd_safe,
    compute_mer,
    compute_wer,
    deaf_and_order_bias_audit,
    evaluate_four_layer_license,
    evaluate_normalizer_bias_suite,
    fad_inf_extrapolation,
    fit_bradley_terry_mle,
    levenshtein_align,
    pareto_frontier_select,
    pass_power_k,
    proxy_calibration_and_ceiling_audit,
    simulate_cross_panel_mos_shift,
    simulate_sim_o_vs_sim_r,
    streaming_rtf_and_latency_audit,
)


def run_all_experiments() -> dict[str, dict]:
    """Execute E13-01..E13-16 deterministically on CPU (<= 0.5 s) and return summaries."""
    out: dict[str, dict] = {}
    rng = np.random.default_rng(2026)

    # -----------------------------------------------------------------------
    # Section 13.3: Edit-Distance WER/CER/MER/cpWER & Normalizer Traps
    # -----------------------------------------------------------------------

    # E13-01: Hand-calculable edit distance (N_S, N_D, N_I, N_C) & silence-loop WER > 100%
    # Strictly unique minimum alignment: N_C=6, N_S=1 ("test"->"build"), N_D=1 ("models"), N_I=1 ("audio")
    toy = levenshtein_align(
        ["we", "test", "clean", "speech", "models", "on", "real", "data"],
        ["we", "build", "clean", "speech", "on", "real", "audio", "data"],
    )
    # WER = (1 + 1 + 1) / 8 = 0.3750
    halluc = levenshtein_align(
        ["hello", "world"],
        ["hello", "world"] + ["thank", "you"] * 4,
    )
    cer_zh = compute_cer("今天天气非常好", "今天气非常的好")
    out["E13-01"] = {
        "toy_n_ref": toy["n_ref"],
        "toy_n_c": toy["n_correct"],
        "toy_n_s": toy["n_sub"],
        "toy_n_d": toy["n_del"],
        "toy_n_i": toy["n_ins"],
        "toy_wer": round(toy["error_rate"], 4),
        "halluc_wer": round(halluc["error_rate"], 4),
        "zh_cer": round(cer_zh["cer"], 4),
    }

    # E13-02: Whisper-style vs Raw vs Asymmetric normalizer traps (5 formatting traps)
    trap_pairs = [
        ("itn_currency", "Please transfer $500 before twenty twenty six.", "Please transfer five hundred dollars before 2026."),
        ("contraction_hyphen", "We don't have thirty-five tickets left!", "We do not have thirty five tickets left"),
        ("uk_us_spelling", "The colour of the centre was recognised.", "the color of the center was recognized"),
        ("number_percent", "Growth reached 15% with 1,200 users.", "growth reached fifteen percent with 1200 users"),
        ("genuine_error", "Book a flight to Boston tomorrow.", "Book a flight to Austin tomorrow."),
    ]
    norm_suite = evaluate_normalizer_bias_suite(trap_pairs)
    out["E13-02"] = {
        "raw_micro_wer_pct": round(norm_suite["modes"]["raw"]["micro_wer"] * 100.0, 2),
        "basic_micro_wer_pct": round(norm_suite["modes"]["basic"]["micro_wer"] * 100.0, 2),
        "whisper_micro_wer_pct": round(norm_suite["modes"]["whisper_en"]["micro_wer"] * 100.0, 2),
        "asymmetric_micro_wer_pct": round(norm_suite["modes"]["asymmetric_hyp_only"]["micro_wer"] * 100.0, 2),
        "raw_minus_whisper_pp": round(norm_suite["raw_minus_whisper_pp"], 2),
        "asymmetric_minus_whisper_pp": round(norm_suite["asymmetric_minus_whisper_pp"], 2),
    }

    # E13-03: Code-switching MER vs naive space-split WER & CJK-unsafe normalizer
    cs_ref = "我们今天用 Python 跑一个 Transformer 模型，效果很好。"
    cs_hyp = "我们今天用 python 跑一个 Transformer 模型, 效果很好"
    cs_wer_unsafe = compute_wer(cs_ref, cs_hyp, normalizer="whisper_cjk_unsafe")
    cs_cer_raw = compute_cer(cs_ref, cs_hyp, strip_whitespace=True, strip_punct=False)
    cs_mer = compute_mer(cs_ref, cs_hyp)
    # Single English word error in code-switching: CER over-penalizes word length vs MER
    cs_err_ref = "请打开 Whisper 模型"
    cs_err_hyp = "请打开 WavLM 模型"
    out["E13-03"] = {
        "unsafe_cjk_wer_pct": round(cs_wer_unsafe["wer"] * 100.0, 2),
        "raw_cer_punct_pct": round(cs_cer_raw["cer"] * 100.0, 2),
        "clean_mer_pct": round(cs_mer["mer"] * 100.0, 2),
        "eng_word_sub_cer_pct": round(compute_cer(cs_err_ref, cs_err_hyp)["cer"] * 100.0, 2),
        "eng_word_sub_mer_pct": round(compute_mer(cs_err_ref, cs_err_hyp)["mer"] * 100.0, 2),
    }

    # E13-04: Multi-speaker meeting cpWER (exact permutation search) vs unpermuted WER
    ref_meeting = {
        "spk_A": ["let us review the quarterly budget", "we need faster latency"],
        "spk_B": ["i agree with the timeline", "let us ship on friday"],
        "spk_C": ["please check the license audit"],
    }
    # Hypothesis has speaker A & B swapped plus 1 word error and 1 cross-speaker bleed
    hyp_meeting = {
        "spk_0": ["i agree with the timeline", "let us ship on friday"],
        "spk_1": ["let us review the quarterly budget", "we need lower latency"],
        "spk_2": ["please check the license audit"],
    }
    cp_res = compute_cpwer(ref_meeting, hyp_meeting, normalizer="whisper_en")
    out["E13-04"] = {
        "n_ref_words": cp_res["n_ref"],
        "unpermuted_wer_pct": round(cp_res["unpermuted_wer"] * 100.0, 2),
        "cpwer_pct": round(cp_res["cpwer"] * 100.0, 2),
        "n_sub": cp_res["n_sub"],
        "n_del": cp_res["n_del"],
        "n_ins": cp_res["n_ins"],
    }

    # -----------------------------------------------------------------------
    # Section 13.2 & 13.3: Four Evaluation Red Lines (MOS, SIM-o/r, DEAF, RTF)
    # -----------------------------------------------------------------------

    # E13-05: Red Line #1 — Cross-panel absolute MOS anchor drift vs paired CMOS
    # 5 systems with true quality [1.8, 2.5, 3.6, 4.3, 4.7]; System #2 (3.6) appears in BOTH panels
    true_q = [1.8, 2.5, 3.6, 4.3, 4.7]
    mos_res = simulate_cross_panel_mos_shift(
        true_q,
        panel_a_idx=[0, 1, 2],  # weak-anchor panel: System #2 is top of panel!
        panel_b_idx=[2, 3, 4],  # strong-anchor panel: System #2 is bottom of panel!
        rng=rng,
        n_raters=30,
    )
    out["E13-05"] = {
        "sys2_mos_weak_panel": round(mos_res["panel_a"][2]["mean_mos"], 3),
        "sys2_mos_strong_panel": round(mos_res["panel_b"][2]["mean_mos"], 3),
        "cross_panel_phantom_shift": round(mos_res["cross_panel_shifts"][2], 3),
        "paired_cmos_mean": round(mos_res["paired_cmos"]["cmos_mean"], 3),
        "paired_cmos_ci95_half": round(mos_res["paired_cmos"]["cmos_ci95_half"], 3),
    }

    # E13-06: Red Line #2A — SIM-o vs SIM-r coloration inflation & cross-codec rank inversion
    codec_a = simulate_sim_o_vs_sim_r(
        rng, n_utterances=120, dim=64,
        alpha_resyn=0.95, gamma_gen=0.78, eta_content=0.60, beta_coloration=0.10, noise_std=0.06,
    )
    codec_b = simulate_sim_o_vs_sim_r(
        rng, n_utterances=120, dim=64,
        alpha_resyn=0.72, gamma_gen=0.66, eta_content=0.55, beta_coloration=0.68, noise_std=0.06,
    )
    rank_inverted = (codec_a["mean_sim_o"] > codec_b["mean_sim_o"]) and (
        codec_b["mean_sim_r"] > codec_a["mean_sim_r"]
    )
    out["E13-06"] = {
        "codecA_sim_o": round(codec_a["mean_sim_o"], 4),
        "codecA_sim_r": round(codec_a["mean_sim_r"], 4),
        "codecB_sim_o": round(codec_b["mean_sim_o"], 4),
        "codecB_sim_r": round(codec_b["mean_sim_r"], 4),
        "codecB_theory_bias": round(codec_b["theory_bias"], 4),
        "rank_inverted_under_sim_r": bool(rank_inverted),
    }

    # E13-07: Red Line #2B — DEAF acoustic-vs-text conflict & AudioJudge order-flip bias
    judge_res = deaf_and_order_bias_audit(
        rng, n_pairs=200, text_dominance_weight=0.68, position_primacy_bias=0.42
    )
    out["E13-07"] = {
        "deaf_acoustic_faithfulness": round(judge_res["acoustic_faithfulness"], 4),
        "deaf_text_hijack_rate": round(judge_res["text_hijack_rate"], 4),
        "one_way_first_slot_rate": round(judge_res["one_way_first_slot_rate"], 4),
        "order_flip_rate": round(judge_res["order_flip_rate"], 4),
        "one_way_acc": round(judge_res["one_way_acc"], 4),
        "swapped_consensus_acc": round(judge_res["consensus_acc_on_decided"], 4),
    }

    # E13-08: Multi-turn reliability pass^k decay (Tau-Voice) & schema collapse multiplier
    p_text = 0.85
    p_voice_frontier = 0.796  # Gemini 4 Live Tau Voice v2
    p_voice_mid = 0.38        # Mid-tier full-duplex drop
    # VoiceAgentBench Qwen2.5-Omni 7B: TS = 99.75%, valid JSON PF = 0.51%
    out["E13-08"] = {
        "text_pass4": round(pass_power_k(p_text, 4), 4),
        "voice_frontier_pass4": round(pass_power_k(p_voice_frontier, 4), 4),
        "voice_mid_pass4": round(pass_power_k(p_voice_mid, 4), 4),
        "voice_frontier_pass8": round(pass_power_k(p_voice_frontier, 8), 4),
        "qwen25_omni_ts_to_pf_retention": round(0.51 / 99.75, 5),
    }

    # E13-09: Red Line #3 — Streaming vs Strictly Causal vs Hop-Normalized RTF trap
    # 80 ms hop, 320 ms window (4x overlap), 65 ms single-stream compute, 2-frame lookahead
    c1 = streaming_rtf_and_latency_audit(65.0, hop_ms=80.0, window_ms=320.0, lookahead_frames=2, concurrency=1)
    c6 = streaming_rtf_and_latency_audit(65.0, hop_ms=80.0, window_ms=320.0, lookahead_frames=2, concurrency=6)
    causal_c1 = streaming_rtf_and_latency_audit(4.4, hop_ms=80.0, window_ms=80.0, lookahead_frames=0, concurrency=1)
    out["E13-09"] = {
        "c1_rtf_hop": round(c1["rtf_hop"], 4),
        "c1_algo_latency_ms": round(c1["algo_latency_ms"], 1),
        "c1_strictly_causal": c1["strictly_causal"],
        "c6_rtf_hop": round(c6["rtf_hop"], 4),
        "c6_rtf_window_deceptive": round(c6["rtf_window_deceptive"], 4),
        "c6_deceptive_false_pass": c6["deceptive_realtime_false_pass"],
        "tmimi_causal_rtf": round(causal_c1["rtf_hop"], 4),
    }

    # -----------------------------------------------------------------------
    # Section 13.5 & 13.6: Four-Layer License Audit & Pareto Selection Tree
    # -----------------------------------------------------------------------

    # E13-10: Four-layer commercial license audit across 6 real-world stacks
    comm_pipecat_policy = {"commercial": True, "on_device_edge": False, "framework": "pipecat", "revenue_arr_usd": 2_000_000}
    stacks = {
        "qwen25_7b": [{"name": "Qwen2.5-Omni-7B"}],
        "qwen25_3b": [{"name": "Qwen2.5-Omni-3B"}],
        "f5_tts_emilia": [{"name": "F5-TTS"}],
        "qwen3_tts_clean": [{"name": "Qwen3-TTS-12Hz"}, {"name": "AudioSeal"}],
        "pipecat_livekit_td": [{"name": "livekit-turn-detector"}, {"name": "silero-vad"}],
        "pipecat_smart_turn": [{"name": "pipecat-smart-turn-v3"}, {"name": "silero-vad"}],
        "avatar_insightface": [{"name": "LivePortrait"}],
        "meeting_sortformer": [{"name": "NeMo-Parakeet-TDT-0.6B-v2"}, {"name": "NeMo-Sortformer"}],
    }
    verdicts = {k: evaluate_four_layer_license(v, comm_pipecat_policy)["overall_verdict"] for k, v in stacks.items()}
    out["E13-10"] = {
        "verdicts": verdicts,
        "n_blocked": sum(1 for v in verdicts.values() if v == "BLOCK"),
        "n_shippable": sum(1 for v in verdicts.values() if v != "BLOCK"),
    }

    # E13-11: Policy sensitivity sweep (Startup vs Enterprise ARR, Edge vs Cloud, LiveKit vs Pipecat)
    edge_pol = {"commercial": True, "on_device_edge": True, "framework": "custom", "allow_custom_aup": False}
    startup_pol = {"commercial": True, "revenue_arr_usd": 3_000_000, "allow_custom_aup": True}
    ent_pol = {"commercial": True, "revenue_arr_usd": 25_000_000, "allow_custom_aup": False}
    lk_pol = {"commercial": True, "framework": "livekit"}
    out["E13-11"] = {
        "ten_vad_edge": evaluate_four_layer_license([{"name": "TEN-VAD"}], edge_pol)["overall_verdict"],
        "silero_vad_edge": evaluate_four_layer_license([{"name": "silero-vad"}], edge_pol)["overall_verdict"],
        "ltx2_startup_3m": evaluate_four_layer_license([{"name": "LTX-2"}], startup_pol)["overall_verdict"],
        "ltx2_enterprise_25m": evaluate_four_layer_license([{"name": "LTX-2"}], ent_pol)["overall_verdict"],
        "gemma3n_strict_osi": evaluate_four_layer_license([{"name": "Gemma-3n"}], ent_pol)["overall_verdict"],
        "gemma4_strict_osi": evaluate_four_layer_license([{"name": "Gemma-4"}], ent_pol)["overall_verdict"],
        "livekit_td_on_livekit": evaluate_four_layer_license([{"name": "livekit-turn-detector"}], lk_pol)["overall_verdict"],
    }

    # E13-12: Hard-Constraint Pareto Selection — Scenarios S1 & S2
    scenarios = build_selection_scenarios()
    s1 = pareto_frontier_select(
        scenarios["S1_sub300ms_support_agent"]["candidates"],
        scenarios["S1_sub300ms_support_agent"]["constraints"],
        scenarios["S1_sub300ms_support_agent"]["objectives"],
    )
    s2 = pareto_frontier_select(
        scenarios["S2_offline_mobile_edge"]["candidates"],
        scenarios["S2_offline_mobile_edge"]["constraints"],
        scenarios["S2_offline_mobile_edge"]["objectives"],
    )
    out["E13-12"] = {
        "s1_rejected": s1["n_rejected"],
        "s1_pareto_names": s1["pareto_names"],
        "s2_rejected": s2["n_rejected"],
        "s2_pareto_names": s2["pareto_names"],
    }

    # E13-13: Hard-Constraint Pareto Selection — Scenarios S3 & S4
    s3 = pareto_frontier_select(
        scenarios["S3_studio_multilingual_tts"]["candidates"],
        scenarios["S3_studio_multilingual_tts"]["constraints"],
        scenarios["S3_studio_multilingual_tts"]["objectives"],
    )
    s4 = pareto_frontier_select(
        scenarios["S4_private_enterprise_meeting_asr"]["candidates"],
        scenarios["S4_private_enterprise_meeting_asr"]["constraints"],
        scenarios["S4_private_enterprise_meeting_asr"]["objectives"],
    )
    out["E13-13"] = {
        "s3_rejected": s3["n_rejected"],
        "s3_pareto_names": s3["pareto_names"],
        "s3_dominated": list(s3["dominated_by"].keys()),
        "s4_rejected": s4["n_rejected"],
        "s4_pareto_names": s4["pareto_names"],
        "s4_dominated": list(s4["dominated_by"].keys()),
    }

    # -----------------------------------------------------------------------
    # Section 13.7 [Advanced]: Bradley-Terry MLE + Bootstrap CI, Proxy Calibration, FAD_inf
    # -----------------------------------------------------------------------

    # E13-14: Bradley-Terry MLE exact KKT optimality & 200-resample Bootstrap 95% CI
    # 6-model Arena tournament with true strengths (models 1 & 2 intentionally near-tied!)
    true_beta = np.array([1.10, 0.42, 0.35, -0.15, -0.62, -1.10], dtype=np.float64)
    n_models = len(true_beta)
    rows = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            p_ij = 1.0 / (1.0 + math.exp(-(true_beta[i] - true_beta[j])))
            wins_i = int(rng.binomial(40, p_ij))
            for _ in range(wins_i):
                rows.append((i, j))
            for _ in range(40 - wins_i):
                rows.append((j, i))
    comparisons = np.asarray(rows, dtype=np.int64)
    bt_ci = bradley_terry_bootstrap_ci(comparisons, n_models=n_models, n_boot=200, seed=2026, l2_reg=0.0)
    # Exact unregularized MLE optimality check on aggregated matrix
    w_mat = np.zeros((n_models, n_models), dtype=np.float64)
    np.add.at(w_mat, (comparisons[:, 0], comparisons[:, 1]), 1.0)
    bt_exact = fit_bradley_terry_mle(w_mat, l2_reg=0.0)
    out["E13-14"] = {
        "n_matches": int(comparisons.shape[0]),
        "elo_rounded": [round(float(x), 1) for x in bt_ci["elo"]],
        "ci_widths": [round(float(x), 1) for x in bt_ci["ci_width"]],
        "mle_grad_inf_norm": float(f"{bt_exact['grad_inf_norm']:.2e}"),
        "top_vs_second_separated": bt_ci["adjacent_separable"][0]["ci_separated"],
        "second_vs_third_separated": bt_ci["adjacent_separable"][1]["ci_separated"],
    }

    # E13-15: Proxy calibration & ceiling compression (UTMOS vs TTSDS2 rank correlation)
    cal = proxy_calibration_and_ceiling_audit()
    out["E13-15"] = {
        "full_utmos_spearman": round(cal["full_utmos_spearman"], 4),
        "full_ttsds2_spearman": round(cal["full_ttsds2_spearman"], 4),
        "top4_utmos_spearman": round(cal["top4_utmos_spearman"], 4),
        "top4_utmos_kendall": round(cal["top4_utmos_kendall"], 4),
        "top4_ttsds2_spearman": round(cal["top4_ttsds2_spearman"], 4),
        "rmse_linear_all": round(cal["rmse_linear_all"], 4),
        "rmse_linear_top4": round(cal["rmse_linear_top4"], 4),
    }

    # E13-16: Unbiased FAD_inf extrapolation (1/n -> 0) & non-PSD rank-deficient safeguard
    # True Gaussian distributions in d=12: N(0, I) vs N(mu_shift, diag(std_g^2))
    d = 12
    mu_shift = np.zeros(d, dtype=np.float64)
    mu_shift[:4] = 0.5  # ||mu_r - mu_g||^2 = 4 * 0.25 = 1.0
    std_g = np.ones(d, dtype=np.float64)
    std_g[:4] = 1.25  # Tr(I + S_g - 2 S_g^{1/2}) = 4 * (1 + 1.5625 - 2.5) = 0.25 -> True FAD = 1.25
    true_fad = float(np.sum(mu_shift**2) + np.sum((1.0 - std_g) ** 2))

    emb_ref = rng.standard_normal((1600, d))
    emb_gen = rng.standard_normal((1600, d)) * std_g + mu_shift
    fad_small_n40 = float(np.mean([
        compute_fad_psd_safe(emb_ref[k * 40 : (k + 1) * 40], emb_gen[k * 40 : (k + 1) * 40])
        for k in range(8)
    ]))
    extrap = fad_inf_extrapolation(emb_ref, emb_gen, [100, 160, 250, 400, 800], rng, n_repeats=10)
    # Non-PSD / rank-deficient test (n=8 < d=12)
    small_diag = compute_fad_psd_safe(emb_ref[:8], emb_gen[:8], return_diagnostics=True)
    out["E13-16"] = {
        "true_fad": round(true_fad, 4),
        "fad_at_n40": round(fad_small_n40, 4),
        "fad_at_n800": round(extrap["fad_by_n"][-1], 4),
        "fad_inf_extrap": round(extrap["fad_inf"], 4),
        "bias_at_n40": round(fad_small_n40 - true_fad, 4),
        "error_fad_inf": round(abs(extrap["fad_inf"] - true_fad), 4),
        "r2_inv_n_fit": round(extrap["r2_linear_fit"], 4),
        "rank_def_n8_fad": round(small_diag["fad"], 4),
        "rank_def_min_eig_sym": float(f"{small_diag['min_eig_sym_prod']:.2e}"),
    }

    return out


def main() -> None:
    t0 = time.perf_counter()
    results = run_all_experiments()
    elapsed = time.perf_counter() - t0
    print(f"Chapter 13 Zero-GPU Experiments (E13-01..E13-16) completed in {elapsed:.3f} s")
    for key in sorted(results.keys()):
        print(f"  {key}: {results[key]}")


if __name__ == "__main__":
    main()
