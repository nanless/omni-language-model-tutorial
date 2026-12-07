"""Chapter 5 runnable zero-GPU experiments E05-01 through E05-18.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch05.chapter05_experiments
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    ctc_forward_logprob,
    stable_softmax,
)
from codes.chapters.ch05.core.ctc_rnnt_beam import (
    HotwordTrie,
    NEG_INF,
    StreamingPartialStabilizer,
    check_streaming_endpoint,
    compute_audio_attention_stats,
    compute_cer,
    compute_wer,
    ctc_greedy_decode,
    ctc_prefix_beam_search,
    hallucination_subspace_project,
    itn_require_forbid_audit,
    measure_partial_flicker,
    post_asr_itn_normalize,
    rnnt_brute_force_logprob,
    rnnt_forward_logprob,
    sanitize_cjk_reduplication,
    tcpgen_interpolate_probs,
    tdt_forward_logprob,
    tdt_greedy_decode_stats,
    verify_ctc_against_ch00,
)
from codes.chapters.ch05.core.s2st_waitk_diarize import (
    aam_softmax_loss,
    compute_al_laal,
    compute_cpwer,
    compute_der,
    compute_eer_and_mindcf,
    compute_tcpwer,
    cosine_similarity,
    emma_monotonic_expected_alpha,
    format_sot_sequence,
    pit_binary_cross_entropy,
    wait_k_read_write_schedule,
)


def run_all_experiments() -> dict[str, dict]:
    """Run E05-01..E05-18 deterministically on CPU (< 0.5 s) and return verified summaries."""
    out: dict[str, dict] = {}

    # E05-01: WER / CER edit distance & text-normalizer trap (Red Line #2)
    ref_en = "Hello, uh, it costs twenty dollars today."
    hyp_en = "hello it costs twenty dollars today"
    wer_raw = compute_wer(ref_en, hyp_en, normalize=False)
    wer_norm = compute_wer(ref_en, hyp_en, normalize=True)
    cer_zh = compute_cer("今天下午三点开会。", "今天下午四点开回。")
    out["E05-01"] = {
        "wer_raw_pct": round(100.0 * float(wer_raw["wer"]), 2),
        "wer_norm_pct": round(100.0 * float(wer_norm["wer"]), 2),
        "raw_sdi": [wer_raw["n_sub"], wer_raw["n_del"], wer_raw["n_ins"]],
        "cer_zh_pct": round(100.0 * float(cer_zh["cer"]), 2),
        "cer_sdi": [cer_zh["n_sub"], cer_zh["n_del"], cer_zh["n_ins"]],
    }

    # E05-02: CTC Greedy vs Prefix Beam counterexample & ch00.ctc_forward_logprob cross-check
    # 2-frame counterexample: P(blank)=0.55, P(a)=0.45 each frame
    probs_ce = np.array([[0.55, 0.45], [0.55, 0.45]], dtype=np.float64)
    lp_ce = np.log(probs_ce)
    g_res = ctc_greedy_decode(lp_ce, blank=0)
    b_res = ctc_prefix_beam_search(lp_ce, beam_width=4, blank=0)
    # Anchor 3-frame grid cross-check against ch00.ctc_forward_logprob
    probs_3f = np.array([[0.5, 0.5], [0.4, 0.6], [0.7, 0.3]], dtype=np.float64)
    lp_3f = np.log(probs_3f)
    ch00_chk = verify_ctc_against_ch00(lp_3f, targets=[1], blank=0)
    out["E05-02"] = {
        "greedy_tokens": g_res["tokens"],
        "greedy_best_path_prob": round(g_res["best_path_prob"], 6),
        "beam_top_tokens": b_res[0]["tokens"],
        "beam_top_prob": round(b_res[0]["acoustic_prob"], 6),
        "ch00_3f_prob": round(math.exp(ch00_chk["ch00_logprob"]), 6),
        "ch00_vs_beam_err": ch00_chk["abs_err"],
    }

    # E05-03: 2D (t, u) RNN-T Forward Lattice DP vs Exact Brute-Force & U > T Feasibility
    # Hand-calculable T=3, U=2 toy grid (V=3: 0=blank, 1=a, 2=b), C(4, 2) = 6 paths
    rng_r = np.random.default_rng(503)
    logits_3x2 = rng_r.standard_normal((3, 3, 3)) * 0.7
    lp_3x2 = np.log(stable_softmax(logits_3x2, axis=-1))
    dp_lp = float(rnnt_forward_logprob(lp_3x2, targets=[1, 2], blank=0))
    bf_res = rnnt_brute_force_logprob(lp_3x2, targets=[1, 2], blank=0)
    # Also verify U > T case (T=2, U=3) where CTC has 0 probability, but RNN-T is exact!
    logits_2x3 = rng_r.standard_normal((2, 4, 3)) * 0.6
    lp_2x3 = np.log(stable_softmax(logits_2x3, axis=-1))
    dp_ugt = float(rnnt_forward_logprob(lp_2x3, targets=[1, 2, 1], blank=0))
    bf_ugt = rnnt_brute_force_logprob(lp_2x3, targets=[1, 2, 1], blank=0)
    out["E05-03"] = {
        "t3_u2_n_paths": bf_res["n_paths"],
        "t3_u2_dp_prob": round(math.exp(dp_lp), 8),
        "t3_u2_dp_vs_bf_err": abs(dp_lp - bf_res["total_logprob"]),
        "u_gt_t_n_paths": bf_ugt["n_paths"],
        "u_gt_t_dp_vs_bf_err": abs(dp_ugt - bf_ugt["total_logprob"]),
    }

    # E05-04: TDT Token-and-Duration Transducer frame-skipping speedup & RNN-T degenerate limit
    # 1. Exact degenerate limit: durations=[0, 1], blank d=1, non-blank d=0 == RNN-T
    dur_nb = np.full((3, 3, 2), NEG_INF, dtype=np.float64)
    dur_nb[:, :, 0] = 0.0  # non-blank forces d=0
    dur_bl = np.full((3, 3, 2), NEG_INF, dtype=np.float64)
    dur_bl[:, :, 1] = 0.0  # blank forces d=1
    tdt_degen_lp = tdt_forward_logprob(lp_3x2, dur_nb, [1, 2], durations=[0, 1], blank=0, blank_dur_log_probs=dur_bl)
    # 2. Frame-skipping step count on a 100-frame (8.0 s @ 12.5 Hz) utterance with 16 tokens
    events = [(i + 1, i * 6 + 2, 4) for i in range(16)]  # 16 tokens, 4-frame acoustic span each
    skip_d4 = tdt_greedy_decode_stats(events, n_frames=100, max_dur=4)
    skip_d1 = tdt_greedy_decode_stats(events, n_frames=100, max_dur=1)
    out["E05-04"] = {
        "tdt_rnnt_degen_err": abs(tdt_degen_lp - dp_lp),
        "rnnt_joint_evals": skip_d4["rnnt_joint_evals"],
        "tdt_d4_joint_evals": skip_d4["tdt_joint_evals"],
        "tdt_d4_speedup_x": round(skip_d4["skip_speedup_x"], 3),
        "tdt_d4_reduction_pct": round(skip_d4["eval_reduction_pct"], 2),
        "tdt_d1_evals": skip_d1["tdt_joint_evals"],
    }

    # E05-05: Encoder-Projector-LLM length-mismatch rates & Open ASR Leaderboard Pareto frontier
    mel_hz = 100.0
    cnn_hz = mel_hz / 2.0  # Whisper/Conformer 2x conv -> 50 Hz
    proj4_hz = cnn_hz / 4.0  # 4x frame-splicing -> 12.5 Hz
    proj8_hz = cnn_hz / 8.0  # 8x FastConformer/adapter -> 6.25 Hz
    # Verified Open ASR Leaderboard snapshot (8-dataset English macro average WER %, RTFx)
    models = [
        {"name": "Qwen3-ASR-1.7B", "wer": 5.59, "rtfx": None},
        {"name": "Canary-Qwen-2.5B", "wer": 5.63, "rtfx": 418.28},
        {"name": "Granite-Speech-3.3-8B", "wer": 5.85, "rtfx": 31.0},
        {"name": "Parakeet-TDT-0.6B-v2", "wer": 6.05, "rtfx": 3386.02},
        {"name": "Parakeet-TDT-0.6B-v3", "wer": 6.32, "rtfx": 3332.74},
        {"name": "Whisper-large-v3", "wer": 7.44, "rtfx": 145.51},
        {"name": "Whisper-large-v3-turbo", "wer": 7.83, "rtfx": 200.0},
    ]
    timed = [m for m in models if m["rtfx"] is not None]
    pareto = [
        m["name"] for m in timed
        if not any(
            (o["wer"] <= m["wer"] and o["rtfx"] >= m["rtfx"])
            and (o["wer"] < m["wer"] or o["rtfx"] > m["rtfx"])
            for o in timed
        )
    ]
    out["E05-05"] = {
        "rates_hz": [mel_hz, cnn_hz, proj4_hz, proj8_hz],
        "tokens_per_30s_at_12p5hz": int(30.0 * proj4_hz),
        "tokens_per_30s_at_6p25hz": int(round(30.0 * proj8_hz)),
        "parakeet_vs_whisper_v3_speedup_x": round(3386.02 / 145.51, 2),
        "pareto_frontier_with_rtfx": pareto,
    }

    # E05-06: Streaming chunk latency (X-ASR multi-chunk) & 3-rule endpointing
    ep_init = check_streaming_endpoint(trailing_silence_s=1.85, has_decoded_speech=False, utterance_duration_s=1.85)
    ep_mid_pause = check_streaming_endpoint(trailing_silence_s=0.30, has_decoded_speech=True, utterance_duration_s=2.40)
    ep_trail = check_streaming_endpoint(trailing_silence_s=0.50, has_decoded_speech=True, utterance_duration_s=2.60)
    ep_cap = check_streaming_endpoint(trailing_silence_s=0.05, has_decoded_speech=True, utterance_duration_s=12.10)
    out["E05-06"] = {
        "rule1_trigger": ep_init["triggered_rule"],
        "mid_pause_endpoint": ep_mid_pause["endpoint"],
        "rule2_trigger": ep_trail["triggered_rule"],
        "rule3_trigger": ep_cap["triggered_rule"],
        "xasr_ls_other_wer_drop_160_to_960": round(8.75 - 6.77, 2),
    }

    # E05-07: Hotword shallow-fusion biasing rescue vs false-positive over-triggering & TCPGen
    # Vocab: 0=blank, 1='p', 2='a', 3='r', 4='b'
    # Hotword: (1, 2, 3) = "par". Acoustic clip 1 is ambiguous "bar" vs "par" (slightly favors 'b'=4).
    # Acoustic clip 2 is clearly "bar" (strongly favors 'b'=4).
    lp_ambig = np.log(np.array([
        [0.10, 0.38, 0.02, 0.02, 0.48],  # frame 0: 'b' (0.48) > 'p' (0.38)
        [0.10, 0.02, 0.84, 0.02, 0.02],  # frame 1: 'a'
        [0.10, 0.02, 0.02, 0.84, 0.02],  # frame 2: 'r'
    ], dtype=np.float64))
    lp_clear_non_hw = np.log(np.array([
        [0.05, 0.04, 0.01, 0.01, 0.89],  # frame 0: strongly 'b' (0.89) vs 'p' (0.04)
        [0.05, 0.01, 0.92, 0.01, 0.01],  # frame 1: 'a'
        [0.05, 0.01, 0.01, 0.92, 0.01],  # frame 2: 'r'
    ], dtype=np.float64))
    trie = HotwordTrie([(1, 2, 3)])
    base_ambig = ctc_prefix_beam_search(lp_ambig, beam_width=6, hotword_trie=trie, hotword_bonus=0.0)[0]["tokens"]
    mod_ambig = ctc_prefix_beam_search(lp_ambig, beam_width=6, hotword_trie=trie, hotword_bonus=0.5)[0]["tokens"]
    mod_clear = ctc_prefix_beam_search(lp_clear_non_hw, beam_width=6, hotword_trie=trie, hotword_bonus=0.5)[0]["tokens"]
    over_clear = ctc_prefix_beam_search(lp_clear_non_hw, beam_width=6, hotword_trie=trie, hotword_bonus=2.0)[0]["tokens"]
    p_tcp = tcpgen_interpolate_probs(
        p_base=np.array([0.05, 0.15, 0.10, 0.10, 0.60]),
        p_ptr=np.array([0.0, 0.95, 0.05, 0.0, 0.0]),
        p_gen=0.4,
    )
    out["E05-07"] = {
        "ambig_bonus0_tokens": base_ambig,
        "ambig_bonus0p5_rescued": mod_ambig,
        "non_hw_bonus0p5_safe": mod_clear,
        "non_hw_bonus2p0_false_trigger": over_clear,
        "tcpgen_p_hotword": round(float(p_tcp[1]), 4),
        "tcpgen_prob_sum": round(float(np.sum(p_tcp)), 12),
    }

    # E05-08: Silence hallucination probes (AUDIORATIO/AUDIOENTROPY) & Hallucination Space Projection
    # Speech frame attends 84% to focused audio keys; silence frame collapses to 12% uniform audio attention
    attn_speech = np.array([0.04, 0.10, 0.52, 0.14, 0.04, 0.08, 0.05, 0.03])  # first 5 are audio keys
    attn_silence = np.array([0.024, 0.024, 0.024, 0.024, 0.024, 0.40, 0.30, 0.18])
    probe_sp = compute_audio_attention_stats(attn_speech, n_audio_keys=5)
    probe_si = compute_audio_attention_stats(attn_silence, n_audio_keys=5)
    # Subspace projection: calibration lies strictly in dims 0..1; true speech lies in dims 2..7
    rng_h = np.random.default_rng(508)
    cal_nonspeech = np.zeros((24, 8), dtype=np.float64)
    cal_nonspeech[:, :2] = rng_h.standard_normal((24, 2)) * 2.5
    h_test = np.zeros((10, 8), dtype=np.float64)
    h_test[:, :2] = rng_h.standard_normal((10, 2)) * 1.5  # hallucination drift component
    h_test[:, 2:] = rng_h.standard_normal((10, 6)) * 1.0  # orthogonal genuine speech signal
    proj_res = hallucination_subspace_project(h_test, cal_nonspeech, rank=2)
    speech_part_before = float(np.mean(np.sum(h_test[:, 2:] ** 2, axis=-1)))
    speech_part_after = float(np.mean(np.sum(proj_res["steered"][:, 2:] ** 2, axis=-1)))
    out["E05-08"] = {
        "speech_audio_ratio": round(probe_sp["audio_ratio"], 4),
        "silence_audio_ratio": round(probe_si["audio_ratio"], 4),
        "speech_audio_norm_ent": round(probe_sp["audio_norm_entropy"], 4),
        "silence_audio_norm_ent": round(probe_si["audio_norm_entropy"], 4),
        "halluc_energy_before": round(proj_res["subspace_energy_before"], 4),
        "halluc_energy_after": round(proj_res["subspace_energy_after"], 12),
        "orth_speech_retained_pct": round(100.0 * speech_part_after / speech_part_before, 4),
    }

    # E05-09: Streaming LCP partial-hypothesis stabilizer & flicker suppression
    raw_stream = [
        "今天",
        "今天天",
        "今天甜气",
        "今天天气",
        "今天天气不",
        "今天天气不错",
        "今天天气布错",
        "今天天气不错，我",
        "今天天气不错，我们",
        "今天天气不错，我们出发",
        "今天天气不错，我们出发吧",
    ]
    stab = StreamingPartialStabilizer(window_size=4, min_votes=2)
    committed_trace = [stab.update(p)["committed"] for p in raw_stream]
    raw_flicker = measure_partial_flicker(raw_stream)
    stab_flicker = measure_partial_flicker(committed_trace)
    monotonic_ok = all(
        b.startswith(a) and len(b) >= len(a)
        for a, b in zip(committed_trace, committed_trace[1:])
    )
    out["E05-09"] = {
        "raw_rollbacks": raw_flicker["n_rollbacks"],
        "raw_backspaces": raw_flicker["total_backspaces"],
        "committed_rollbacks": stab_flicker["n_rollbacks"],
        "committed_backspaces": stab_flicker["total_backspaces"],
        "committed_final": committed_trace[-1],
        "strictly_monotonic": monotonic_ok,
    }

    # E05-10: CJK streaming boundary stutter sanitizer with SAFE_REDUPLICATION_CHARS whitelist
    glitch_in = "我我我想想查查电电脑，看看看爸爸妈妈慢慢走，谢谢！"
    sanitized = sanitize_cjk_reduplication(glitch_in)
    out["E05-10"] = {
        "input": glitch_in,
        "sanitized": sanitized,
        "preserved_valid_reduplications": all(w in sanitized for w in ("想想", "看看", "爸爸", "妈妈", "慢慢", "谢谢")),
        "removed_stutters": ("我我" not in sanitized and "查查" not in sanitized and "电电" not in sanitized and "看看看" not in sanitized),
    }

    # E05-11: Post-ASR DF-ASR REQUIRE-ITN vs FORBID-ITN rule verifier
    itn_cases = [
        {
            "spoken": "二零二六年十二月七日下午三点半，三五个人花了三百五十元。",
            "require_spans": ["2026年12月7日", "3:30", "350元"],
            "forbid_spans": ["三五个人"],
        },
        {
            "spoken": "他一心一意把错误率压低了百分之十二点五，万一失败还能重来。",
            "require_spans": ["12.5%"],
            "forbid_spans": ["一心一意", "万一"],
        },
    ]
    audit_guarded = itn_require_forbid_audit(itn_cases, respect_forbid_spans=True)
    audit_naive = itn_require_forbid_audit(itn_cases, respect_forbid_spans=False)
    sample_guarded = post_asr_itn_normalize(itn_cases[0]["spoken"], respect_forbid_spans=True)
    sample_naive = post_asr_itn_normalize(itn_cases[0]["spoken"], respect_forbid_spans=False)
    out["E05-11"] = {
        "guarded_require_acc": audit_guarded["require_acc"],
        "guarded_forbid_preserve": audit_guarded["forbid_preserve_rate"],
        "naive_forbid_preserve": audit_naive["forbid_preserve_rate"],
        "naive_over_norm_errors": audit_naive["over_norm_errors"],
        "sample_guarded": sample_guarded,
        "sample_naive": sample_naive,
    }

    # E05-12: Wait-k policy schedule & SOV -> SVO verb-anticipation blindness
    # 6-token Japanese/German-like SOV source: verb is at source position 6,
    # while English SVO target emits verb at target position 2!
    sched_k1 = wait_k_read_write_schedule(src_len=6, tgt_len=6, k=1, chunk_ms=320.0)
    sched_k3 = wait_k_read_write_schedule(src_len=6, tgt_len=6, k=3, chunk_ms=320.0)
    sched_k5 = wait_k_read_write_schedule(src_len=6, tgt_len=6, k=5, chunk_ms=320.0)
    out["E05-12"] = {
        "k1_g_at_verb2": sched_k1["g_steps"][1],
        "k3_g_at_verb2": sched_k3["g_steps"][1],
        "k5_g_at_verb2": sched_k5["g_steps"][1],
        "k1_sees_src_verb6": sched_k1["g_steps"][1] >= 6,
        "k3_sees_src_verb6": sched_k3["g_steps"][1] >= 6,
        "k5_sees_src_verb6": sched_k5["g_steps"][1] >= 6,
        "k5_first_token_lag_ms": sched_k5["first_token_lag_ms"],
    }

    # E05-13: AL_hyp vs AL_ref vs LAAL negative-lag loophole proof (under-gen & over-gen)
    # Reference |y*| = 10 over |X| = 10.0 s
    # Case A (Over-generation |y| = 20, d(t) = 0.5*t): breaks AL_ref (-4.25 s), LAAL = +0.50 s
    d_over = [0.5 * t for t in range(1, 21)]
    res_over = compute_al_laal(d_over, src_len=10.0, ref_len=10)
    # Case B (Under-generation |y| = 5, d(t) = [1, 2, 3, 4, 5]): breaks AL_hyp (-1.00 s), LAAL = +1.00 s
    d_under = [1.0, 2.0, 3.0, 4.0, 5.0]
    res_under = compute_al_laal(d_under, src_len=10.0, ref_len=10)
    # Case C (Exact-length Wait-3, |y| = |y*| = 10, |X| = 10): all three agree identically!
    d_wait3 = [float(min(t + 2, 10)) for t in range(1, 11)]
    res_exact = compute_al_laal(d_wait3, src_len=10.0, ref_len=10)
    out["E05-13"] = {
        "overgen_al_ref": round(float(res_over["al_ref"]), 4),
        "overgen_laal": round(float(res_over["laal"]), 4),
        "undergen_al_hyp": round(float(res_under["al_hyp"]), 4),
        "undergen_laal": round(float(res_under["laal"]), 4),
        "exact_wait3_laal": round(float(res_exact["laal"]), 4),
        "exact_all_equal": abs(float(res_exact["al_hyp"]) - float(res_exact["laal"])) < 1e-12,
    }

    # E05-14: EMMA singularity-free monotonic expected attention & Hibiki delayed-stream lag
    p_stop = np.array([
        [0.0, 0.8, 0.5, 0.9],  # exact zero at (0, 0) tests 0/0 stability!
        [0.0, 0.2, 0.7, 0.9],
        [0.0, 0.0, 0.3, 0.95],
    ], dtype=np.float64)
    emma_res = emma_monotonic_expected_alpha(p_stop)
    # Hibiki over 12.5 Hz Mimi (80 ms/frame): text-to-audio delay tau_a = 2 frames = 160 ms,
    # total streaming algorithmic delay = lookahead + tau_a
    mimi_frame_ms = 1000.0 / 12.5
    out["E05-14"] = {
        "emma_row_sums": [round(float(x), 6) for x in emma_res["row_sums"]],
        "emma_expected_src_pos": [round(float(x), 4) for x in emma_res["expected_src_pos"]],
        "emma_monotonic_pos": bool(np.all(np.diff(emma_res["expected_src_pos"]) >= -1e-12)),
        "hibiki_mimi_frame_ms": mimi_frame_ms,
        "hibiki_tau2_shift_ms": 2.0 * mimi_frame_ms,
    }

    # E05-15: Speaker cosine verification, AAM-Softmax angular margin & EER / minDCF
    # 3 speakers on unit circle with competing impostor near boundary:
    # Target prototype at 0 deg, embedding at 35 deg, nearby impostor at 75 deg (40 deg away), 3rd at 180 deg
    th = math.radians(35.0)
    w_cls = np.array([
        [1.0, 0.0],
        [math.cos(math.radians(75.0)), math.sin(math.radians(75.0))],
        [-1.0, 0.0],
    ])
    e_spk = np.array([[math.cos(th), math.sin(th)]])
    aam_m0 = aam_softmax_loss(e_spk, w_cls, labels=[0], scale=16.0, margin=0.0)
    aam_m02 = aam_softmax_loss(e_spk, w_cls, labels=[0], scale=16.0, margin=0.2)
    # Manual scaled cosine softmax reference at m=0
    ref_logits = 16.0 * (e_spk @ w_cls.T)[0]
    ref_ce = float(math.log(np.sum(np.exp(ref_logits - np.max(ref_logits)))) + np.max(ref_logits) - ref_logits[0])
    # Synthetic verification trial scores (genuine vs impostor cosine scores)
    rng_sv = np.random.default_rng(515)
    pos_scores = np.clip(rng_sv.normal(0.72, 0.10, size=200), -1.0, 1.0)
    neg_scores = np.clip(rng_sv.normal(0.28, 0.12, size=400), -1.0, 1.0)
    sv_metrics = compute_eer_and_mindcf(pos_scores, neg_scores, p_target=0.01)
    out["E05-15"] = {
        "cosine_m0_loss": round(float(aam_m0["loss"]), 6),
        "aam_m02_loss": round(float(aam_m02["loss"]), 6),
        "margin_penalty_delta": round(float(aam_m02["loss"] - aam_m0["loss"]), 6),
        "m0_degen_err": abs(float(aam_m0["loss"]) - ref_ce),
        "eer_pct": round(100.0 * sv_metrics["eer"], 2),
        "eer_threshold": round(sv_metrics["eer_threshold"], 4),
        "norm_mindcf": round(sv_metrics["norm_mindcf"], 4),
        "self_cos_sim": round(cosine_similarity(e_spk[0], w_cls[0]), 6),
    }

    # E05-16: 2-Speaker & 3-Speaker PIT Permutation Invariant Training vs Fixed-Order Collapse
    # Ground truth: Spk 0 active frames 0..4, Spk 1 active frames 3..7 (2-frame overlap at 3,4)
    y_2spk = np.array([
        [1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1], [0, 1],
    ], dtype=np.float64)
    # Model predicts accurately, EXCEPT tracks 0 and 1 are swapped!
    p_swapped = np.where(y_2spk[:, [1, 0]] > 0.5, 0.92, 0.08)
    pit_res = pit_binary_cross_entropy(p_swapped, y_2spk)
    out["E05-16"] = {
        "fixed_order_bce": round(float(pit_res["fixed_order_loss"]), 6),
        "pit_min_bce": round(float(pit_res["pit_loss"]), 6),
        "best_permutation": pit_res["best_permutation"],
        "loss_gap": round(float(pit_res["loss_gap"]), 6),
    }

    # E05-17: DER decomposition & single-speaker clustering irreducible overlap floor
    # 100 frames (1.0 s): Spk0=[0..59] (60f), Spk1=[40..99] (60f) -> 20 overlap frames, total_ref = 120f
    ref_ovl = np.zeros((100, 2), dtype=int)
    ref_ovl[0:60, 0] = 1
    ref_ovl[40:100, 1] = 1
    # Best possible single-speaker clustering can pick at most 1 speaker on frames 40..59 -> 20 missed frames!
    hyp_single = np.zeros((100, 2), dtype=int)
    hyp_single[0:50, 0] = 1
    hyp_single[50:100, 1] = 1
    der_single = compute_der(ref_ovl, hyp_single, frame_sec=0.01)
    # Powerset EEND handles overlap natively (even if tracks are permuted!)
    der_eend = compute_der(ref_ovl, ref_ovl[:, [1, 0]], frame_sec=0.01)
    out["E05-17"] = {
        "single_cluster_der_pct": round(100.0 * float(der_single["der"]), 2),
        "single_cluster_missed_pct": round(100.0 * float(der_single["missed_rate"]), 2),
        "single_cluster_conf_pct": round(100.0 * float(der_single["confusion_rate"]), 2),
        "powerset_eend_der_pct": round(100.0 * float(der_eend["der"]), 2),
    }

    # E05-18: SOT chronological serialization, cpWER loophole vs tcpWER time-collar audit
    sot_seq = format_sot_sequence([
        (2.1, "B", ["sure", "okay"]),
        (0.5, "A", ["hello", "please", "start"]),
        (4.0, "A", ["thanks"]),
    ])
    # cpWER loophole: Speaker A actually says "yes" at t=1.0s and "done" at t=25.0s,
    # whereas hypothesis swaps timestamps/misplaces "yes" at t=25.0s and "done" at t=26.0s!
    ref_timed = {
        "A": [("yes", 1.0), ("done", 25.0)],
        "B": [("start", 10.0), ("now", 11.0)],
    }
    hyp_timed = {
        "S1": [("yes", 24.5), ("done", 25.5)],  # "yes" is 23.5 s away from true t=1.0 s!
        "S2": [("start", 10.1), ("now", 11.2)],
    }
    ref_plain = {k: [w for w, _ in v] for k, v in ref_timed.items()}
    hyp_plain = {k: [w for w, _ in v] for k, v in hyp_timed.items()}
    cp = compute_cpwer(ref_plain, hyp_plain)
    tcp = compute_tcpwer(ref_timed, hyp_timed, collar_s=5.0)
    out["E05-18"] = {
        "sot_sequence": " ".join(sot_seq),
        "cpwer_pct": round(100.0 * float(cp["cpwer"]), 2),
        "tcpwer_5s_pct": round(100.0 * float(tcp["tcpwer"]), 2),
        "tcpwer_edits": tcp["edits"],
    }

    return out


def main() -> int:
    results = run_all_experiments()
    print("=== 第 5 章 18 道零 GPU 语音识别、同传与说话人实验（E05-01 ～ E05-18）===")
    for eid, payload in results.items():
        print(f"  {eid}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
