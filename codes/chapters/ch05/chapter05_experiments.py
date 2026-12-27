"""Chapter 4 (frozen package ch05) runnable zero-GPU experiments E04-01 through E04-20 (legacy aliases E05-01..E05-20).

Run from repository root:
    .venv/bin/python -m codes.chapters.ch05.chapter05_experiments
    .venv/bin/python -m codes.chapters.ch05.chapter05_experiments --list
    .venv/bin/python -m codes.chapters.ch05.chapter05_experiments --exercise E05-02 --trace
    .venv/bin/python -m codes.chapters.ch05.chapter05_experiments --tier 1 --lang en
    .venv/bin/python -m codes.chapters.ch05.chapter05_experiments --json
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Sequence

import numpy as np

from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec, format_trace_step
from codes.chapters.ch00.core.math_foundations import stable_softmax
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


@lru_cache(maxsize=1)
def _e05_03_fixtures() -> tuple[np.ndarray, np.ndarray, float]:
    """Cached deterministic toy 2D RNN-T/TDT lattices shared by E05-03 & E05-04."""
    rng_r = np.random.default_rng(503)
    logits_3x2 = rng_r.standard_normal((3, 3, 3)) * 0.7
    lp_3x2 = np.log(stable_softmax(logits_3x2, axis=-1))
    logits_2x3 = rng_r.standard_normal((2, 4, 3)) * 0.6
    lp_2x3 = np.log(stable_softmax(logits_2x3, axis=-1))
    dp_lp = float(rnnt_forward_logprob(lp_3x2, targets=[1, 2], blank=0))
    return lp_3x2, lp_2x3, dp_lp


def _run_e05_01(*, trace: bool = False, lang: str = "zh") -> dict:
    import re
    pair = ("Hello, uh, it costs twenty dollars today.", "hello it costs twenty dollars today")
    paper = {
        "raw": compute_wer(*pair, normalize=False),
        "normalized": compute_wer(*pair, normalize=True),
        "mandarin": compute_cer("今天下午三点开会。", "今天下午四点开回。"),
    }
    ref_en = "Dr. Smith paid $45 for 3 colour kits."
    hyp_en = "doctor smith uh paid forty five dollars for three color kits"
    wer_raw = compute_wer(ref_en, hyp_en, normalize=False)

    def _itn_uk_us(text: str) -> str:
        s = text.lower()
        for pat, rep in (
            (r"\bdr\.(?=\s|$)", "doctor"),
            (r"\$45\b", "forty five dollars"),
            (r"\b3\b", "three"),
            (r"\bcolour\b", "color"),
        ):
            s = re.sub(pat, rep, s)
        return re.sub(r"[^\w\s]", " ", s)

    ref_itn, hyp_itn = _itn_uk_us(ref_en), _itn_uk_us(hyp_en)
    wer_itn_keep_filler = compute_wer(ref_itn, hyp_itn, normalize=False)
    wer_norm = compute_wer(ref_itn, hyp_itn, normalize=True)
    cer_zh = compute_cer("周三上午九点复盘架构。", "周三上午十点复盘架沟。")
    if trace:
        p_raw, p_norm, p_zh = paper["raw"], paper["normalized"], paper["mandarin"]
        if lang == "en":
            print(format_trace_step(1, "Worked example raw vs normalized WER", f"raw={100.0 * float(p_raw['wer']):.2f}% (S={p_raw['n_sub']}, D={p_raw['n_del']}, I={p_raw['n_ins']}/{p_raw['n_ref']}) -> norm={100.0 * float(p_norm['wer']):.2f}% (disfluency/case resolved)"))
            print(format_trace_step(2, "Worked example Mandarin 8-char CER", f"{100.0 * float(p_zh['cer']):.2f}% (S={p_zh['n_sub']}, D={p_zh['n_del']}, I={p_zh['n_ins']} / {p_zh['n_ref']} chars)"))
            print(format_trace_step(3, "Extension raw WER (>100% due to ITN/UK-US/case/punct)", f"{100.0 * float(wer_raw['wer']):.2f}% (S={wer_raw['n_sub']}, D={wer_raw['n_del']}, I={wer_raw['n_ins']} / N={wer_raw['n_ref']})"))
            print(format_trace_step(4, "Extension ITN+US/UK normalized (keeping vs stripping 'uh')", f"{100.0 * float(wer_itn_keep_filler['wer']):.2f}% (1/9) -> {100.0 * float(wer_norm['wer']):.2f}%"))
            print(format_trace_step(5, "Extension Chinese 10-char CER", f"{100.0 * float(cer_zh['cer']):.2f}% (S={cer_zh['n_sub']}, D={cer_zh['n_del']}, I={cer_zh['n_ins']} / {cer_zh['n_ref']} chars)"))
        else:
            print(format_trace_step(1, "题面英文算例（原始 vs 归一化 WER）", f"原始={100.0 * float(p_raw['wer']):.2f}% (S={p_raw['n_sub']}, D={p_raw['n_del']}, I={p_raw['n_ins']}/{p_raw['n_ref']}) -> 归一化={100.0 * float(p_norm['wer']):.2f}%（大小写与口语词对齐后归零）"))
            print(format_trace_step(2, "题面中文算例（8 字 CER）", f"{100.0 * float(p_zh['cer']):.2f}% (S={p_zh['n_sub']}, D={p_zh['n_del']}, I={p_zh['n_ins']} / {p_zh['n_ref']} 字)"))
            print(format_trace_step(3, "扩展算例未归一化原始 WER（插入使 WER 超 100%）", f"{100.0 * float(wer_raw['wer']):.2f}% (S={wer_raw['n_sub']}, D={wer_raw['n_del']}, I={wer_raw['n_ins']} / N={wer_raw['n_ref']})"))
            print(format_trace_step(4, "扩展算例 ITN+美英拼写对齐（保留 vs 剔除口语词 'uh'）", f"{100.0 * float(wer_itn_keep_filler['wer']):.2f}% (1/9) -> {100.0 * float(wer_norm['wer']):.2f}%"))
            print(format_trace_step(5, "扩展算例中文 10 字 CER", f"{100.0 * float(cer_zh['cer']):.2f}% (S={cer_zh['n_sub']}, D={cer_zh['n_del']}, I={cer_zh['n_ins']} / {cer_zh['n_ref']} 字)"))
    return {
        "worked_example": paper,
        "wer_raw_pct": round(100.0 * float(wer_raw["wer"]), 2),
        "wer_itn_keep_filler_pct": round(100.0 * float(wer_itn_keep_filler["wer"]), 2),
        "wer_norm_pct": round(100.0 * float(wer_norm["wer"]), 2),
        "raw_sdi": [wer_raw["n_sub"], wer_raw["n_del"], wer_raw["n_ins"]],
        "cer_zh_pct": round(100.0 * float(cer_zh["cer"]), 2),
        "cer_sdi": [cer_zh["n_sub"], cer_zh["n_del"], cer_zh["n_ins"]],
    }


def _run_e05_02(*, trace: bool = False, lang: str = "zh") -> dict:
    probs_ce = np.array([[0.55, 0.45], [0.55, 0.45]], dtype=np.float64)
    lp_ce = np.log(probs_ce)
    g_res = ctc_greedy_decode(lp_ce, blank=0)
    b_res = ctc_prefix_beam_search(lp_ce, beam_width=4, blank=0)
    probs_3f = np.array([[0.5, 0.5], [0.4, 0.6], [0.7, 0.3]], dtype=np.float64)
    lp_3f = np.log(probs_3f)
    ch00_chk = verify_ctc_against_ch00(lp_3f, targets=[1], blank=0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Greedy path [0, 0]", f"tokens={g_res['tokens']}, single-path P = 0.55^2 = {g_res['best_path_prob']:.4f}"))
            print(format_trace_step(2, "Prefix beam merges (a,_)+(_,a)+(a,a)", f"tokens={b_res[0]['tokens']}, marginal P = {b_res[0]['acoustic_prob']:.4f} > 0.3025"))
            print(format_trace_step(3, "3-frame ch00.ctc_forward_logprob cross-check", f"P={math.exp(ch00_chk['ch00_logprob']):.6f}, |err|={ch00_chk['abs_err']:.2e}"))
        else:
            print(format_trace_step(1, "贪心单路径 [blank, blank]", f"tokens={g_res['tokens']}，概率 0.55^2 = {g_res['best_path_prob']:.4f}"))
            print(format_trace_step(2, "前缀束合并 (a,_)+(_,a)+(a,a)", f"tokens={b_res[0]['tokens']}，边缘概率 {b_res[0]['acoustic_prob']:.4f} 逆转胜出"))
            print(format_trace_step(3, "3 帧网格交叉核验 ch00.ctc_forward_logprob", f"P={math.exp(ch00_chk['ch00_logprob']):.6f}，|err|={ch00_chk['abs_err']:.2e}"))
    return {
        "greedy_tokens": g_res["tokens"],
        "greedy_best_path_prob": round(g_res["best_path_prob"], 6),
        "beam_top_tokens": b_res[0]["tokens"],
        "beam_top_prob": round(b_res[0]["acoustic_prob"], 6),
        "ch00_3f_prob": round(math.exp(ch00_chk["ch00_logprob"]), 6),
        "ch00_vs_beam_err": ch00_chk["abs_err"],
    }


def _run_e05_03(*, trace: bool = False, lang: str = "zh") -> dict:
    lp_3x2, lp_2x3, dp_lp = _e05_03_fixtures()
    bf_res = rnnt_brute_force_logprob(lp_3x2, targets=[1, 2], blank=0)
    dp_ugt = float(rnnt_forward_logprob(lp_2x3, targets=[1, 2, 1], blank=0))
    bf_ugt = rnnt_brute_force_logprob(lp_2x3, targets=[1, 2, 1], blank=0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "T=3, U=2 RNN-T lattice", f"C(4,2)={bf_res['n_paths']} paths, DP P={math.exp(dp_lp):.8f}, |DP-BF|={abs(dp_lp - bf_res['total_logprob']):.2e}"))
            print(format_trace_step(2, "T=2, U=3 (U > T, CTC-infeasible)", f"C(4,3)={bf_ugt['n_paths']} valid paths, |DP-BF|={abs(dp_ugt - bf_ugt['total_logprob']):.2e}"))
        else:
            print(format_trace_step(1, "T=3, U=2 RNN-T 格点", f"共 C(4,2)={bf_res['n_paths']} 条路径，DP P={math.exp(dp_lp):.8f}，|DP-BF|={abs(dp_lp - bf_res['total_logprob']):.2e}"))
            print(format_trace_step(2, "T=2, U=3 (U > T，CTC 不可行)", f"RNN-T 垂直发射 {bf_ugt['n_paths']} 条路径，|DP-BF|={abs(dp_ugt - bf_ugt['total_logprob']):.2e}"))
    return {
        "t3_u2_n_paths": bf_res["n_paths"],
        "t3_u2_dp_prob": round(math.exp(dp_lp), 8),
        "t3_u2_dp_vs_bf_err": abs(dp_lp - bf_res["total_logprob"]),
        "u_gt_t_n_paths": bf_ugt["n_paths"],
        "u_gt_t_dp_vs_bf_err": abs(dp_ugt - bf_ugt["total_logprob"]),
    }


def _run_e05_04(*, trace: bool = False, lang: str = "zh") -> dict:
    lp_3x2, _, dp_lp = _e05_03_fixtures()
    dur_nb = np.full((3, 3, 2), NEG_INF, dtype=np.float64)
    dur_nb[:, :, 0] = 0.0
    dur_bl = np.full((3, 3, 2), NEG_INF, dtype=np.float64)
    dur_bl[:, :, 1] = 0.0
    tdt_degen_lp = tdt_forward_logprob(
        lp_3x2, dur_nb, [1, 2], durations=[0, 1], blank=0, blank_dur_log_probs=dur_bl
    )
    spans = [(i + 1, 6 * i + 2, 4) for i in range(16)]
    one = tdt_greedy_decode_stats(spans, n_frames=100, max_dur=1)
    four = tdt_greedy_decode_stats(spans, n_frames=100, max_dur=4)
    paper = {
        "rnnt_joint_evals": four["rnnt_joint_evals"],
        "tdt_d1_evals": one["tdt_joint_evals"],
        "tdt_d4_evals": four["tdt_joint_evals"],
        "trailing_silence_frames": 100 - four["tdt_timestamps"][-1][2],
        "tdt_d4_speedup_x": round(four["skip_speedup_x"], 3),
        "tdt_d4_reduction_pct": round(four["eval_reduction_pct"], 2),
    }
    events = [(i + 1, i * 7 + 3, 1) for i in range(20)]
    skip_d3 = tdt_greedy_decode_stats(events, n_frames=150, max_dur=3)
    skip_d1 = tdt_greedy_decode_stats(events, n_frames=150, max_dur=1)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Degenerate limit (non-blank d=0, blank d=1)", f"|TDT - RNN-T| = {abs(tdt_degen_lp - dp_lp):.2e} (exact equivalence)"))
            print(format_trace_step(2, "Worked example (T=100, U=16, trailing silence=4 frames)", f"RNN-T={paper['rnnt_joint_evals']} -> TDT(D=1)={paper['tdt_d1_evals']} -> TDT(D=4)={paper['tdt_d4_evals']} evals"))
            print(format_trace_step(3, "Worked example TDT(D=4) speedup & load reduction", f"{paper['tdt_d4_speedup_x']:.3f}x faster (-{paper['tdt_d4_reduction_pct']:.2f}% joint network calls)"))
            print(format_trace_step(4, "Extension 6.0 s @ 25 Hz (T=150, U=20) joint evals", f"RNN-T={skip_d3['rnnt_joint_evals']} -> TDT(D=1)={skip_d1['tdt_joint_evals']} -> TDT(D=3)={skip_d3['tdt_joint_evals']} ({skip_d3['skip_speedup_x']:.3f}x, -{skip_d3['eval_reduction_pct']:.2f}%)"))
        else:
            print(format_trace_step(1, "退化极限校验（非空 d=0、空白 d=1）", f"|TDT - RNN-T| = {abs(tdt_degen_lp - dp_lp):.2e}（严格退化为经典 RNN-T）"))
            print(format_trace_step(2, "题面算例（T=100 帧, U=16 词，尾静音 4 帧）联合网调用", f"RNN-T={paper['rnnt_joint_evals']} 次 -> TDT(D=1)={paper['tdt_d1_evals']} 次 -> TDT(D=4)={paper['tdt_d4_evals']} 次"))
            print(format_trace_step(3, "题面算例 TDT(D=4) 跳帧加速与减载", f"加速 {paper['tdt_d4_speedup_x']:.3f}x，联合网调用减少 {paper['tdt_d4_reduction_pct']:.2f}%"))
            print(format_trace_step(4, "扩展算例 25 Hz 6.0 秒（T=150, U=20）联合网调用", f"RNN-T={skip_d3['rnnt_joint_evals']} -> TDT(D=1)={skip_d1['tdt_joint_evals']} -> TDT(D=3)={skip_d3['tdt_joint_evals']}（加速 {skip_d3['skip_speedup_x']:.3f}x，减载 {skip_d3['eval_reduction_pct']:.2f}%）"))
    return {
        "worked_example": paper,
        "tdt_rnnt_degen_err": abs(tdt_degen_lp - dp_lp),
        "rnnt_joint_evals": skip_d3["rnnt_joint_evals"],
        "tdt_d3_joint_evals": skip_d3["tdt_joint_evals"],
        "tdt_d3_speedup_x": round(skip_d3["skip_speedup_x"], 3),
        "tdt_d3_reduction_pct": round(skip_d3["eval_reduction_pct"], 2),
        "tdt_d1_evals": skip_d1["tdt_joint_evals"],
    }


def _run_e05_05(*, trace: bool = False, lang: str = "zh") -> dict:
    mel_hz = 100.0
    cnn_hz = mel_hz / 2.0
    proj4_hz = cnn_hz / 4.0
    proj8_hz = cnn_hz / 8.0
    # Six rows from Table 3 of https://arxiv.org/html/2510.06961v1 (legacy eight sets).
    # The Qwen card excludes TED-LIUM. Keep its mean out of both WER and RTFx comparisons.
    separate = {
        "name": "Qwen3-ASR-1.7B-hf",
        "hf_2026_06_26_avg7_wer_pct": 5.59,
        "source": "https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf",
    }
    timed = [
        {"name": "Canary-Qwen-2.5B", "wer": 5.63, "rtfx": 418.28},
        {"name": "Granite-Speech-3.3-8B", "wer": 5.74, "rtfx": 145.42},
        {"name": "Phi-4-Multimodal-Instruct", "wer": 6.02, "rtfx": 151.1},
        {"name": "Parakeet-TDT-0.6B-v2", "wer": 6.05, "rtfx": 3386.02},
        {"name": "Parakeet-TDT-0.6B-v3", "wer": 6.32, "rtfx": 3332.74},
        {"name": "Whisper-large-v3", "wer": 7.44, "rtfx": 145.51},
    ]
    pareto = [
        m["name"] for m in timed
        if not any(
            (o["wer"] <= m["wer"] and o["rtfx"] >= m["rtfx"])
            and (o["wer"] < m["wer"] or o["rtfx"] > m["rtfx"])
            for o in timed
        )
    ]
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Rate cascade", f"{mel_hz} Hz Mel -> {cnn_hz} Hz CNN -> {proj4_hz} Hz (4x) / {proj8_hz} Hz (8x)"))
            print(format_trace_step(2, "30 s audio token budget", f"{int(30.0 * proj4_hz)} @ 12.5 Hz vs {int(round(30.0 * proj8_hz))} @ 6.25 Hz"))
            print(format_trace_step(3, "Open ASR (8 sets)", f"{pareto}; Parakeet v2/Whisper-v3 = {3386.02 / 145.51:.2f}x"))
            print(format_trace_step(4, "Separate 7-set mean (no TED-LIUM)", separate))
        else:
            print(format_trace_step(1, "速率降采样链", f"{mel_hz} Hz Mel -> {cnn_hz} Hz CNN -> {proj4_hz} Hz (4x) / {proj8_hz} Hz (8x)"))
            print(format_trace_step(2, "30 秒音频 token 预算", f"12.5 Hz -> {int(30.0 * proj4_hz)} tokens；6.25 Hz -> {int(round(30.0 * proj8_hz))} tokens"))
            print(format_trace_step(3, "Open ASR 八集帕累托前沿", f"{pareto}；Parakeet v2/Whisper-v3 提速 {3386.02 / 145.51:.2f}x"))
            print(format_trace_step(4, "七集均值单列（不含 TED-LIUM）", separate))
    return {
        "rates_hz": [mel_hz, cnn_hz, proj4_hz, proj8_hz],
        "tokens_per_30s_at_12p5hz": int(30.0 * proj4_hz),
        "tokens_per_30s_at_6p25hz": int(round(30.0 * proj8_hz)),
        "parakeet_vs_whisper_v3_speedup_x": round(3386.02 / 145.51, 2),
        "pareto_frontier_with_rtfx": pareto,
        "legacy_8set": timed,
        "separate_7set": separate,
    }


def _run_e05_06(*, trace: bool = False, lang: str = "zh") -> dict:
    ep_init = check_streaming_endpoint(trailing_silence_s=1.85, has_decoded_speech=False, utterance_duration_s=1.85)
    ep_mid_pause = check_streaming_endpoint(trailing_silence_s=0.30, has_decoded_speech=True, utterance_duration_s=2.40)
    ep_trail = check_streaming_endpoint(trailing_silence_s=0.50, has_decoded_speech=True, utterance_duration_s=2.60)
    ep_cap = check_streaming_endpoint(trailing_silence_s=0.05, has_decoded_speech=True, utterance_duration_s=12.10)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Initial silence 1.85 s (no speech)", ep_init["triggered_rule"]))
            print(format_trace_step(2, "Mid-utterance pause 0.30 s vs tail 0.50 s", f"mid={ep_mid_pause['endpoint']}, tail={ep_trail['triggered_rule']}"))
            print(format_trace_step(3, "Hard duration cap 12.10 s", ep_cap["triggered_rule"]))
        else:
            print(format_trace_step(1, "无语音初始静音 1.85 s", ep_init["triggered_rule"]))
            print(format_trace_step(2, "句中停顿 0.30 s vs 句尾静音 0.50 s", f"句中={ep_mid_pause['endpoint']}，句尾={ep_trail['triggered_rule']}"))
            print(format_trace_step(3, "超长语句硬上限 12.10 s", ep_cap["triggered_rule"]))
    return {
        "rule1_trigger": ep_init["triggered_rule"],
        "mid_pause_endpoint": ep_mid_pause["endpoint"],
        "rule2_trigger": ep_trail["triggered_rule"],
        "rule3_trigger": ep_cap["triggered_rule"],
        "xasr_ls_other_wer_drop_160_to_960": round(8.75 - 6.77, 2),
    }


def _run_e05_07(*, trace: bool = False, lang: str = "zh") -> dict:
    lp_ambig = np.log(np.array([
        [0.10, 0.38, 0.02, 0.02, 0.48],
        [0.10, 0.02, 0.84, 0.02, 0.02],
        [0.10, 0.02, 0.02, 0.84, 0.02],
    ], dtype=np.float64))
    lp_clear_non_hw = np.log(np.array([
        [0.05, 0.04, 0.01, 0.01, 0.89],
        [0.05, 0.01, 0.92, 0.01, 0.01],
        [0.05, 0.01, 0.01, 0.92, 0.01],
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
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Ambiguous clip shallow fusion", f"bonus=0.0 -> {base_ambig} ('bar'); bonus=0.5 -> {mod_ambig} ('par' rescued)"))
            print(format_trace_step(2, "Clear non-hotword clip", f"bonus=0.5 -> {mod_clear} (safe); bonus=2.0 -> {over_clear} (false trigger!)"))
            print(format_trace_step(3, "TCPGen interpolation (p_gen=0.4)", f"P(hotword)={float(p_tcp[1]):.4f}, sum={float(np.sum(p_tcp)):.1f}"))
        else:
            print(format_trace_step(1, "模糊发音片段浅融合", f"bonus=0.0 -> {base_ambig}；bonus=0.5 -> {mod_ambig}（热词成功挽救）"))
            print(format_trace_step(2, "清晰非热词片段", f"bonus=0.5 -> {mod_clear}（安全）；bonus=2.0 -> {over_clear}（过偏置误触发！）"))
            print(format_trace_step(3, "TCPGen 指针门控 (p_gen=0.4)", f"热词首 token 概率 {float(p_tcp[1]):.4f}，分布和={float(np.sum(p_tcp)):.1f}"))
    return {
        "ambig_bonus0_tokens": base_ambig,
        "ambig_bonus0p5_rescued": mod_ambig,
        "non_hw_bonus0p5_safe": mod_clear,
        "non_hw_bonus2p0_false_trigger": over_clear,
        "tcpgen_p_hotword": round(float(p_tcp[1]), 4),
        "tcpgen_prob_sum": round(float(np.sum(p_tcp)), 12),
    }


def _run_e05_08(*, trace: bool = False, lang: str = "zh") -> dict:
    attn_speech = np.array([0.04, 0.10, 0.52, 0.14, 0.04, 0.08, 0.05, 0.03])
    attn_silence = np.array([0.024, 0.024, 0.024, 0.024, 0.024, 0.40, 0.30, 0.18])
    probe_sp = compute_audio_attention_stats(attn_speech, n_audio_keys=5)
    probe_si = compute_audio_attention_stats(attn_silence, n_audio_keys=5)
    rng_h = np.random.default_rng(508)
    cal_nonspeech = np.zeros((24, 8), dtype=np.float64)
    cal_nonspeech[:, :2] = rng_h.standard_normal((24, 2)) * 2.5
    h_test = np.zeros((10, 8), dtype=np.float64)
    h_test[:, :2] = rng_h.standard_normal((10, 2)) * 1.5
    h_test[:, 2:] = rng_h.standard_normal((10, 6)) * 1.0
    proj_res = hallucination_subspace_project(h_test, cal_nonspeech, rank=2)
    speech_part_before = float(np.mean(np.sum(h_test[:, 2:] ** 2, axis=-1)))
    speech_part_after = float(np.mean(np.sum(proj_res["steered"][:, 2:] ** 2, axis=-1)))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Speech frame attention probe", f"AUDIORATIO={probe_sp['audio_ratio']:.3f}, norm_ent={probe_sp['audio_norm_entropy']:.3f}"))
            print(format_trace_step(2, "Silence frame attention probe", f"AUDIORATIO={probe_si['audio_ratio']:.3f} (collapsed), norm_ent={probe_si['audio_norm_entropy']:.3f}"))
            print(format_trace_step(3, "Rank-2 orthogonal projection", f"halluc {proj_res['subspace_energy_before']:.4f} -> {proj_res['subspace_energy_after']:.2e}, speech kept={100.0 * speech_part_after / speech_part_before:.2f}%"))
        else:
            print(format_trace_step(1, "语音帧注意力探针", f"AUDIORATIO={probe_sp['audio_ratio']:.3f}，归一化熵={probe_sp['audio_norm_entropy']:.3f}"))
            print(format_trace_step(2, "静音帧注意力探针", f"AUDIORATIO={probe_si['audio_ratio']:.3f}（坍塌），归一化熵={probe_si['audio_norm_entropy']:.3f}（均匀分散）"))
            print(format_trace_step(3, "秩-2 正交投影", f"幻觉能量 {proj_res['subspace_energy_before']:.4f} -> {proj_res['subspace_energy_after']:.2e}，正交语音保留 {100.0 * speech_part_after / speech_part_before:.2f}%"))
    return {
        "speech_audio_ratio": round(probe_sp["audio_ratio"], 4),
        "silence_audio_ratio": round(probe_si["audio_ratio"], 4),
        "speech_audio_norm_ent": round(probe_sp["audio_norm_entropy"], 4),
        "silence_audio_norm_ent": round(probe_si["audio_norm_entropy"], 4),
        "halluc_energy_before": round(proj_res["subspace_energy_before"], 4),
        "halluc_energy_after": round(proj_res["subspace_energy_after"], 12),
        "orth_speech_retained_pct": round(100.0 * speech_part_after / speech_part_before, 4),
    }


def _run_e05_09(*, trace: bool = False, lang: str = "zh") -> dict:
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
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Raw streaming partials", f"{raw_flicker['n_rollbacks']} rollbacks, {raw_flicker['total_backspaces']} erased chars"))
            print(format_trace_step(2, "LCP committed prefix", f"{stab_flicker['n_rollbacks']} rollbacks, monotonic={monotonic_ok}, final='{committed_trace[-1]}'"))
        else:
            print(format_trace_step(1, "原始流式部分假设", f"{raw_flicker['n_rollbacks']} 次回滚，累计退格 {raw_flicker['total_backspaces']} 字"))
            print(format_trace_step(2, "LCP 稳定器已提交前缀", f"{stab_flicker['n_rollbacks']} 次回滚，严格单调={monotonic_ok}，终稿='{committed_trace[-1]}'"))
    return {
        "raw_rollbacks": raw_flicker["n_rollbacks"],
        "raw_backspaces": raw_flicker["total_backspaces"],
        "committed_rollbacks": stab_flicker["n_rollbacks"],
        "committed_backspaces": stab_flicker["total_backspaces"],
        "committed_final": committed_trace[-1],
        "strictly_monotonic": monotonic_ok,
    }


def _run_e05_10(*, trace: bool = False, lang: str = "zh") -> dict:
    glitch_in = "我我我想想查查电电脑，看看看爸爸妈妈慢慢走，谢谢！"
    sanitized = sanitize_cjk_reduplication(glitch_in)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Raw input", glitch_in))
            print(format_trace_step(2, "Sanitized output", f"{sanitized} (stutters collapsed; valid reduplications kept)"))
        else:
            print(format_trace_step(1, "清洗前文本", glitch_in))
            print(format_trace_step(2, "清洗后文本", f"{sanitized}（清除分块叠字，完整保留白名单叠词）"))
    return {
        "input": glitch_in,
        "sanitized": sanitized,
        "preserved_valid_reduplications": all(w in sanitized for w in ("想想", "看看", "爸爸", "妈妈", "慢慢", "谢谢")),
        "removed_stutters": ("我我" not in sanitized and "查查" not in sanitized and "电电" not in sanitized and "看看看" not in sanitized),
    }


def _run_e05_11(*, trace: bool = False, lang: str = "zh") -> dict:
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
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Guarded ITN (REQUIRE+FORBID)", f"req_acc={audit_guarded['require_acc']:.2f}, forbid_keep={audit_guarded['forbid_preserve_rate']:.2f} | {sample_guarded}"))
            print(format_trace_step(2, "Naive ITN (no FORBID guard)", f"forbid_keep={audit_naive['forbid_preserve_rate']:.2f} ({audit_naive['over_norm_errors']} errors) | {sample_naive}"))
        else:
            print(format_trace_step(1, "语义守卫 ITN", f"REQUIRE={audit_guarded['require_acc']:.2f}，FORBID 保护={audit_guarded['forbid_preserve_rate']:.2f} | {sample_guarded}"))
            print(format_trace_step(2, "朴素全替换 ITN", f"FORBID 保护跌至 {audit_naive['forbid_preserve_rate']:.2f}（{audit_naive['over_norm_errors']} 处过归一化）| {sample_naive}"))
    return {
        "guarded_require_acc": audit_guarded["require_acc"],
        "guarded_forbid_preserve": audit_guarded["forbid_preserve_rate"],
        "naive_forbid_preserve": audit_naive["forbid_preserve_rate"],
        "naive_over_norm_errors": audit_naive["over_norm_errors"],
        "sample_guarded": sample_guarded,
        "sample_naive": sample_naive,
    }


def _run_e05_12(*, trace: bool = False, lang: str = "zh") -> dict:
    sched_k1 = wait_k_read_write_schedule(src_len=6, tgt_len=6, k=1, chunk_ms=320.0)
    sched_k3 = wait_k_read_write_schedule(src_len=6, tgt_len=6, k=3, chunk_ms=320.0)
    sched_k5 = wait_k_read_write_schedule(src_len=6, tgt_len=6, k=5, chunk_ms=320.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Wait-1 schedule g(t)", f"{sched_k1['g_steps']} -> at verb t=2 sees g(2)={sched_k1['g_steps'][1]} < 6 (blind)"))
            print(format_trace_step(2, "Wait-3 schedule g(t)", f"{sched_k3['g_steps']} -> at verb t=2 sees g(2)={sched_k3['g_steps'][1]} < 6 (still blind)"))
            print(format_trace_step(3, "Wait-5 schedule g(t)", f"{sched_k5['g_steps']} -> sees verb 6, lag={sched_k5['first_token_lag_ms']:.0f} ms"))
        else:
            print(format_trace_step(1, "Wait-1 调度 g(t)", f"{sched_k1['g_steps']}（t=2 仅见第 {sched_k1['g_steps'][1]} 词，动词盲区）"))
            print(format_trace_step(2, "Wait-3 调度 g(t)", f"{sched_k3['g_steps']}（t=2 仅见第 {sched_k3['g_steps'][1]} 词，仍处盲区）"))
            print(format_trace_step(3, "Wait-5 调度 g(t)", f"{sched_k5['g_steps']}（t=2 见句尾动词，首词延迟 {sched_k5['first_token_lag_ms']:.0f} ms）"))
    return {
        "k1_g_at_verb2": sched_k1["g_steps"][1],
        "k3_g_at_verb2": sched_k3["g_steps"][1],
        "k5_g_at_verb2": sched_k5["g_steps"][1],
        "k1_sees_src_verb6": sched_k1["g_steps"][1] >= 6,
        "k3_sees_src_verb6": sched_k3["g_steps"][1] >= 6,
        "k5_sees_src_verb6": sched_k5["g_steps"][1] >= 6,
        "k5_first_token_lag_ms": sched_k5["first_token_lag_ms"],
    }


def _run_e05_13(*, trace: bool = False, lang: str = "zh") -> dict:
    d_over = [0.5 * t for t in range(1, 21)]
    res_over = compute_al_laal(d_over, src_len=10.0, ref_len=10)
    d_under = [1.0, 2.0, 3.0, 4.0, 5.0]
    res_under = compute_al_laal(d_under, src_len=10.0, ref_len=10)
    d_wait3 = [float(min(t + 2, 10)) for t in range(1, 11)]
    res_exact = compute_al_laal(d_wait3, src_len=10.0, ref_len=10)
    if trace:
        burst = compute_al_laal([1, 1, 1, 1, 5], src_len=5.0, ref_len=5)
        if lang == "en":
            print(format_trace_step(1, "Over-gen (|y|=20, |y*|=10)", f"AL_ref={res_over['al_ref']:.2f} s (<0 loophole) vs LAAL={res_over['laal']:+.2f} s"))
            print(format_trace_step(2, "Under-gen (|y|=5, |y*|=10)", f"AL_hyp={res_under['al_hyp']:.2f} s (<0 loophole) vs LAAL={res_under['laal']:+.2f} s"))
            print(format_trace_step(3, "Exact-len Wait-3 (|y|=|y*|=10)", f"AL_hyp == AL_ref == LAAL == {res_exact['laal']:.2f} s"))
        else:
            print(format_trace_step(1, "过生成 (|y|=20, |y*|=10)", f"AL_ref={res_over['al_ref']:.2f} s（负延迟漏洞）-> LAAL={res_over['laal']:+.2f} s"))
            print(format_trace_step(2, "欠生成 (|y|=5, |y*|=10)", f"AL_hyp={res_under['al_hyp']:.2f} s（负延迟漏洞）-> LAAL={res_under['laal']:+.2f} s"))
            print(format_trace_step(3, "等长 Wait-3 (|y|=|y*|=10)", f"三指标严格重合于 {res_exact['laal']:.2f} s"))
        label = "Equal lengths, early burst" if lang == "en" else "等长，提前成批发射"
        print(format_trace_step(4, label, f"LAAL={burst['laal']:+.2f} s"))
    return {
        "overgen_al_ref": round(float(res_over["al_ref"]), 4),
        "overgen_laal": round(float(res_over["laal"]), 4),
        "undergen_al_hyp": round(float(res_under["al_hyp"]), 4),
        "undergen_laal": round(float(res_under["laal"]), 4),
        "exact_wait3_laal": round(float(res_exact["laal"]), 4),
        "exact_all_equal": abs(float(res_exact["al_hyp"]) - float(res_exact["laal"])) < 1e-12,
    }


def _run_e05_14(*, trace: bool = False, lang: str = "zh") -> dict:
    p_stop = np.array([
        [0.0, 0.8, 0.5, 0.9],
        [0.0, 0.2, 0.7, 0.9],
        [0.0, 0.0, 0.3, 0.95],
    ], dtype=np.float64)
    emma_res = emma_monotonic_expected_alpha(p_stop)
    mimi_frame_ms = 1000.0 / 12.5
    if trace:
        if lang == "en":
            print(format_trace_step(1, "EMMA row sums (exact zeros p[:,0]=0)", [round(float(x), 4) for x in emma_res["row_sums"]]))
            print(format_trace_step(2, "Expected source positions", [round(float(x), 3) for x in emma_res["expected_src_pos"]]))
            print(format_trace_step(3, "Hibiki 12.5 Hz Mimi delay shift (tau_a=2)", f"{2.0 * mimi_frame_ms:.0f} ms ({mimi_frame_ms:.0f} ms/frame)"))
        else:
            print(format_trace_step(1, "EMMA 行和（含精确零概率无 0/0 NaN）", [round(float(x), 4) for x in emma_res["row_sums"]]))
            print(format_trace_step(2, "期望源位置（严格单调递增）", [round(float(x), 3) for x in emma_res["expected_src_pos"]]))
            print(format_trace_step(3, "Hibiki 12.5 Hz Mimi tau_a=2 偏移", f"{2.0 * mimi_frame_ms:.0f} ms（每帧 {mimi_frame_ms:.0f} ms）"))
    return {
        "emma_row_sums": [round(float(x), 6) for x in emma_res["row_sums"]],
        "emma_expected_src_pos": [round(float(x), 4) for x in emma_res["expected_src_pos"]],
        "emma_monotonic_pos": bool(np.all(np.diff(emma_res["expected_src_pos"]) >= -1e-12)),
        "hibiki_mimi_frame_ms": mimi_frame_ms,
        "hibiki_tau2_shift_ms": 2.0 * mimi_frame_ms,
    }


def _run_e05_15(*, trace: bool = False, lang: str = "zh") -> dict:
    th = math.radians(35.0)
    w_cls = np.array([
        [1.0, 0.0],
        [math.cos(math.radians(75.0)), math.sin(math.radians(75.0))],
        [-1.0, 0.0],
    ])
    e_spk = np.array([[math.cos(th), math.sin(th)]])
    aam_m0 = aam_softmax_loss(e_spk, w_cls, labels=[0], scale=16.0, margin=0.0)
    aam_m02 = aam_softmax_loss(e_spk, w_cls, labels=[0], scale=16.0, margin=0.2)
    ref_logits = 16.0 * (e_spk @ w_cls.T)[0]
    ref_ce = float(math.log(np.sum(np.exp(ref_logits - np.max(ref_logits)))) + np.max(ref_logits) - ref_logits[0])
    rng_sv = np.random.default_rng(515)
    pos_scores = np.clip(rng_sv.normal(0.72, 0.10, size=200), -1.0, 1.0)
    neg_scores = np.clip(rng_sv.normal(0.28, 0.12, size=400), -1.0, 1.0)
    sv_metrics = compute_eer_and_mindcf(pos_scores, neg_scores, p_target=0.01)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "AAM-Softmax m=0.0 (s=16)", f"loss={aam_m0['loss']:.6f}, |err vs cosine CE|={abs(float(aam_m0['loss']) - ref_ce):.2e}"))
            print(format_trace_step(2, "Angular margin m=0.2 rad", f"loss={aam_m02['loss']:.6f} (+{aam_m02['loss'] - aam_m0['loss']:.6f})"))
            print(format_trace_step(3, "SV trials (200 pos / 400 neg)", f"EER={100.0 * sv_metrics['eer']:.2f}% @ th={sv_metrics['eer_threshold']:.4f}, norm_minDCF={sv_metrics['norm_mindcf']:.4f}"))
        else:
            print(format_trace_step(1, "AAM-Softmax m=0.0 (s=16)", f"损失={aam_m0['loss']:.6f}，与余弦 CE 偏差 {abs(float(aam_m0['loss']) - ref_ce):.2e}"))
            print(format_trace_step(2, "施加角度间隔 m=0.2 rad", f"损失={aam_m02['loss']:.6f}（+{aam_m02['loss'] - aam_m0['loss']:.6f}）"))
            print(format_trace_step(3, "600 对声纹试次", f"EER={100.0 * sv_metrics['eer']:.2f}%（阈值 {sv_metrics['eer_threshold']:.4f}），norm_minDCF={sv_metrics['norm_mindcf']:.4f}"))
    return {
        "cosine_m0_loss": round(float(aam_m0["loss"]), 6),
        "aam_m02_loss": round(float(aam_m02["loss"]), 6),
        "margin_penalty_delta": round(float(aam_m02["loss"] - aam_m0["loss"]), 6),
        "m0_degen_err": abs(float(aam_m0["loss"]) - ref_ce),
        "eer_pct": round(100.0 * sv_metrics["eer"], 2),
        "eer_threshold": round(sv_metrics["eer_threshold"], 4),
        "norm_mindcf": round(sv_metrics["norm_mindcf"], 4),
        "self_cos_sim": round(cosine_similarity(e_spk[0], w_cls[0]), 6),
    }


def _run_e05_16(*, trace: bool = False, lang: str = "zh") -> dict:
    y_2spk = np.array([
        [1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1], [0, 1],
    ], dtype=np.float64)
    p_swapped = np.where(y_2spk[:, [1, 0]] > 0.5, 0.92, 0.08)
    pit_res = pit_binary_cross_entropy(p_swapped, y_2spk)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Fixed-order BCE on swapped tracks", f"{pit_res['fixed_order_loss']:.4f} (spurious penalty)"))
            print(format_trace_step(2, "PIT min over S!=2 permutations", f"perm={pit_res['best_permutation']} -> BCE={pit_res['pit_loss']:.4f} (gap={pit_res['loss_gap']:.4f})"))
        else:
            print(format_trace_step(1, "固定顺序 BCE（通道互换误罚）", f"{pit_res['fixed_order_loss']:.4f}"))
            print(format_trace_step(2, "PIT 枚举 2! 置换最小损失", f"最佳置换 {pit_res['best_permutation']} -> BCE={pit_res['pit_loss']:.4f}（差距 {pit_res['loss_gap']:.4f}）"))
    return {
        "fixed_order_bce": round(float(pit_res["fixed_order_loss"]), 6),
        "pit_min_bce": round(float(pit_res["pit_loss"]), 6),
        "best_permutation": pit_res["best_permutation"],
        "loss_gap": round(float(pit_res["loss_gap"]), 6),
    }


def _run_e05_17(*, trace: bool = False, lang: str = "zh") -> dict:
    ref_ovl = np.zeros((100, 2), dtype=int)
    ref_ovl[0:60, 0] = 1
    ref_ovl[40:100, 1] = 1
    hyp_single = np.zeros((100, 2), dtype=int)
    hyp_single[0:50, 0] = 1
    hyp_single[50:100, 1] = 1
    der_single = compute_der(ref_ovl, hyp_single, frame_sec=0.01)
    der_eend = compute_der(ref_ovl, ref_ovl[:, [1, 0]], frame_sec=0.01)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Single-speaker clustering (20 overlap / 120 ref)", f"DER={100.0 * der_single['der']:.2f}% (100% missed floor={100.0 * der_single['missed_rate']:.2f}%)"))
            print(format_trace_step(2, "Powerset EEND (permuted tracks)", f"DER={100.0 * der_eend['der']:.2f}%"))
        else:
            print(format_trace_step(1, "单人聚类（20 帧重叠 / 120 参考帧）", f"DER={100.0 * der_single['der']:.2f}%（全部源于漏检地板 {100.0 * der_single['missed_rate']:.2f}%）"))
            print(format_trace_step(2, "幂集 EEND（即使通道置换）", f"DER={100.0 * der_eend['der']:.2f}%"))
    return {
        "single_cluster_der_pct": round(100.0 * float(der_single["der"]), 2),
        "single_cluster_missed_pct": round(100.0 * float(der_single["missed_rate"]), 2),
        "single_cluster_conf_pct": round(100.0 * float(der_single["confusion_rate"]), 2),
        "powerset_eend_der_pct": round(100.0 * float(der_eend["der"]), 2),
    }


def _run_e05_18(*, trace: bool = False, lang: str = "zh") -> dict:
    sot_seq = format_sot_sequence([
        (2.1, "B", ["sure", "okay"]),
        (0.5, "A", ["hello", "please", "start"]),
        (4.0, "A", ["thanks"]),
    ])
    ref_timed = {
        "A": [("yes", 1.0), ("done", 25.0)],
        "B": [("start", 10.0), ("now", 11.0)],
    }
    hyp_timed = {
        "S1": [("yes", 24.5), ("done", 25.5)],
        "S2": [("start", 10.1), ("now", 11.2)],
    }
    ref_plain = {k: [w for w, _ in v] for k, v in ref_timed.items()}
    hyp_plain = {k: [w for w, _ in v] for k, v in hyp_timed.items()}
    cp = compute_cpwer(ref_plain, hyp_plain)
    tcp = compute_tcpwer(ref_timed, hyp_timed, collar_s=5.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "SOT chronological serialization", " ".join(sot_seq)))
            print(format_trace_step(2, "cpWER (time-blind loophole)", f"{100.0 * cp['cpwer']:.2f}% (misses 'yes' displaced by 23.5 s)"))
            print(format_trace_step(3, "tcpWER (collar=5.0 s)", f"{100.0 * tcp['tcpwer']:.2f}% ({tcp['edits']} edits catch timestamp displacement)"))
        else:
            print(format_trace_step(1, "SOT 起始时间串行化", " ".join(sot_seq)))
            print(format_trace_step(2, "cpWER（忽略时间漏洞）", f"{100.0 * cp['cpwer']:.2f}%（漏检漂移 23.5 s 的 'yes'）"))
            print(format_trace_step(3, "tcpWER（容差 5.0 s）", f"{100.0 * tcp['tcpwer']:.2f}%（{tcp['edits']} 次编辑抓获跨时段幻匹配）"))
    return {
        "sot_sequence": " ".join(sot_seq),
        "cpwer_pct": round(100.0 * float(cp["cpwer"]), 2),
        "tcpwer_5s_pct": round(100.0 * float(tcp["tcpwer"]), 2),
        "tcpwer_edits": tcp["edits"],
    }



def _run_e05_19(trace: bool = False, lang: str = "zh") -> dict:
    from codes.chapters.ch05.core.codeswitch_lal import code_switching_fertility_and_lid_drift
    res = code_switching_fertility_and_lid_drift()
    if trace:
        if lang == "en":
            print(format_trace_step(1, "ZH-EN code-switching mix index (CMI) & BPE fertility", f"CMI={res['cmi_zh_en_percent']:.1f}% (mixed-language burst triggers subword fragmentation)"))
            print(format_trace_step(2, "Monolingual LID drift vs frame-level LAL rescue", f"EN-minus-ZH margin flips from {res['mono_lid_margin_en_minus_zh']:+.3f} (homophone overwrite) to {res['lal_margin_en_minus_zh']:+.3f} (English preserved)"))
        else:
            print(format_trace_step(1, "中英混说语码混合指数 (CMI) 与 BPE 生育率膨胀", f"CMI={res['cmi_zh_en_percent']:.1f}%（跨语种切分触发子词碎片化）"))
            print(format_trace_step(2, "单语先验漂移对比帧级语言自适应 (LAL) 翻转", f"英文减中文打分边距由 {res['mono_lid_margin_en_minus_zh']:+.3f}（谐音误改为中文）翻转为 {res['lal_margin_en_minus_zh']:+.3f}（成功保住英文词）"))
    return res


def _run_e05_20(trace: bool = False, lang: str = "zh") -> dict:
    from codes.chapters.ch05.core.codeswitch_lal import compare_mer_vs_whitespace_wer
    res = compare_mer_vs_whitespace_wer(
        "请帮我 review 这份 latency 报告",
        "请帮我瑞维这份 latency 报告",
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Mixed-unit MER (CJK chars + English words)", f"MER={res['mer_pct']:.2f}% (fairly isolates the 1 misrecognized English word)"))
            print(format_trace_step(2, "Naive whitespace WER distortion on unspaced CJK", f"whitespace WER={res['whitespace_wer_pct']:.2f}% (inflated {res['whitespace_wer_pct'] / max(res['mer_pct'], 1e-9):.2f}x by glued Chinese characters)"))
        else:
            print(format_trace_step(1, "中英混说标准混合错误率（汉字按字 + 英文按词）", f"MER={res['mer_pct']:.2f}%（精准反映单处英文词谐音替换错误）"))
            print(format_trace_step(2, "粗糙空格分词 WER 失真对比", f"空格 WER 虚高至 {res['whitespace_wer_pct']:.2f}%（无空格汉字粘连导致错误率虚夸 {res['whitespace_wer_pct'] / max(res['mer_pct'], 1e-9):.2f} 倍）"))
    return res

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E04-01",
        aliases=("E05-01",),
        tier=1,
        title_zh="跨 100% 原始 WER 的货币/缩写/英美拼写归一化陷阱与中文 10 字 CER",
        title_en="Sub- and Super-100% WER Under Currency/Title/UK-US ITN & 10-Char Chinese CER",
        equations=(),
        epistemic="exact",
        fn=_run_e05_01,
        section="§4.1.1",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="观察 $45 -> forty five dollars 等口语展开如何让 0% 语义错误在未归一化时飙出 112.50% WER。",
        try_it_en="See how '$45' -> 'forty five dollars' inflates 0% semantic error into 112.50% raw WER.",
    ),
    ExerciseSpec(
        id="E04-02",
        aliases=("E05-02",),
        tier=2,
        title_zh="CTC 贪心失配反例与第 0 章前向 DP 交叉核验",
        title_en="CTC Greedy Mismatch Counterexample and Chapter 0 DP Cross-Check",
        equations=("Eq. 4-1", "Eq. 4-2"),
        epistemic="exact",
        fn=_run_e05_02,
        section="§4.1.1",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="调节空白概率参数 p_blank（默认 0.55），验证前缀束在 2 帧反例上合并 3 条路径实现边缘概率 0.6975 > 0.3025。",
        try_it_en="Sweep p_blank (default 0.55) to verify prefix beam merges 3 paths on the 2-frame grid (0.6975 vs 0.3025).",
    ),
    ExerciseSpec(
        id="E04-03",
        aliases=("E05-03",),
        tier=3,
        title_zh="二维 (t, u) RNN-T 前向格点 DP 与 U > T 可行性验证",
        title_en="2D (t, u) RNN-T Forward Lattice DP and U > T Feasibility",
        equations=("Eq. 4-3",),
        epistemic="exact",
        fn=_run_e05_03,
        section="§4.1.2",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="对比 2D DP 与全路径枚举在 T=3,U=2 及 CTC 不可行的 T=2,U=3 上的双精度一致性。",
        try_it_en="Compare 2D DP vs brute-force enumeration on T=3,U=2 and CTC-infeasible T=2,U=3.",
    ),
    ExerciseSpec(
        id="E04-04",
        aliases=("E05-04",),
        tier=2,
        title_zh="TDT 跳帧加速比与 RNN-T 精确退化极限",
        title_en="TDT Frame-Skipping Speedup and Exact RNN-T Degenerate Limit",
        equations=("Eq. 4-3", "Eq. 4-4"),
        epistemic="exact",
        fn=_run_e05_04,
        section="§4.1.3",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="将 TDT 时长头退化为非空 d=0、空白 d=1，核验其与 RNN-T 对数概率误差为 0。",
        try_it_en="Clamp TDT durations to d=0 (non-blank) / d=1 (blank) and verify 0.0 error vs RNN-T.",
    ),
    ExerciseSpec(
        id="E04-05",
        aliases=("E05-05",),
        tier=1,
        title_zh="Encoder–Projector–LLM 速率账本与 Open ASR 帕累托前沿",
        title_en="Encoder–Projector–LLM Rate Budget and Open ASR Pareto Frontier",
        equations=("Eq. 4-5",),
        epistemic="exact",
        fn=_run_e05_05,
        section="§4.1.4",
        kernel="ch05/chapter05_experiments.py",
        try_it_zh="检查 12.5 Hz 与 6.25 Hz 下 30 秒音频 token 预算及 Parakeet-TDT 相对 Whisper-v3 吞吐优势。",
        try_it_en="Inspect 30 s token budgets at 12.5 vs 6.25 Hz and Parakeet-TDT vs Whisper-v3 RTFx.",
    ),
    ExerciseSpec(
        id="E04-06",
        aliases=("E05-06",),
        tier=1,
        title_zh="流式三规则端点检测与 X-ASR 多块延迟–精度权衡",
        title_en="Streaming Three-Rule Endpointing and X-ASR Multi-Chunk Trade-Off",
        equations=("Eq. 4-6",),
        epistemic="exact",
        fn=_run_e05_06,
        section="§4.2.1",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="调整 rule2_s（句尾静音阈值），平衡句中停顿防误切与首字响应延迟。",
        try_it_en="Sweep rule2_s to trade off premature mid-sentence cuts against end-of-turn latency.",
    ),
    ExerciseSpec(
        id="E04-07",
        aliases=("E05-07",),
        tier=2,
        title_zh="热词前缀树浅融合挽救、过偏置误触发与 TCPGen 门控",
        title_en="Hotword Trie Shallow-Fusion Rescue, Over-Biasing, and TCPGen Gating",
        equations=("Eq. 4-7",),
        epistemic="exact",
        fn=_run_e05_07,
        section="§4.2.2",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="观察 bonus=0.5 挽救模糊热词且不伤非热词，而 bonus=2.0 导致清晰非热词误触发。",
        try_it_en="Observe bonus=0.5 rescuing ambiguous hotwords safely while bonus=2.0 false-triggers.",
    ),
    ExerciseSpec(
        id="E04-08",
        aliases=("E05-08",),
        tier=3,
        title_zh="静音幻觉注意力探针与幻觉空间正交投影",
        title_en="Silence Hallucination Attention Probes and Orthogonal Space Projection",
        equations=("Eq. 4-8",),
        epistemic="exact",
        fn=_run_e05_08,
        section="§4.2.3",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="配合 ch05_silence_halluc_trigger.wav，观察正交投影清零幻觉子空间同时 100% 保留正交语音。",
        try_it_en="Pair with ch05_silence_halluc_trigger.wav to see projection zero hallucination energy while preserving 100% speech.",
    ),
    ExerciseSpec(
        id="E04-09",
        aliases=("E05-09",),
        tier=3,
        title_zh="流式 LCP 部分假设稳定器与字幕闪回消除",
        title_en="Streaming LCP Partial-Hypothesis Stabilizer and Flicker Elimination",
        equations=("Eq. 4-9",),
        epistemic="exact",
        fn=_run_e05_09,
        section="§4.2.4",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="对比原始流式部分假设与 LCP+投票提交前缀，确认回滚次数由 4 次降至 0 次。",
        try_it_en="Compare raw streaming partials vs LCP+vote committed prefixes (rollbacks drop from 4 to 0).",
    ),
    ExerciseSpec(
        id="E04-10",
        aliases=("E05-10",),
        tier=1,
        title_zh="中文流式分块叠字清洗器与合法重叠词白名单",
        title_en="CJK Chunk-Boundary Stutter Sanitizer and Valid Reduplication Whitelist",
        equations=(),
        epistemic="exact",
        fn=_run_e05_10,
        section="§4.2.4",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="验证清洗器消除「我我我/查查/电电/看看看」并完好保留「想想/爸爸/妈妈/慢慢/谢谢」。",
        try_it_en="Verify stutters collapse while valid CJK reduplications remain intact.",
    ),
    ExerciseSpec(
        id="E04-11",
        aliases=("E05-11",),
        tier=2,
        title_zh="后 ASR 语义感知逆文本归一化（REQUIRE-ITN vs. FORBID-ITN）",
        title_en="Post-ASR Semantics-Aware ITN (REQUIRE-ITN vs. FORBID-ITN)",
        equations=(),
        epistemic="mechanistic_toy",
        fn=_run_e05_11,
        section="§4.2.4",
        kernel="ch05/core/ctc_rnnt_beam.py",
        try_it_zh="对比关闭 FORBID 掩码后的错改（如「35个人」「1心1意」），体会语义保护的重要性。",
        try_it_en="Inspect naive over-normalization corrupting Chinese idioms when FORBID guards are disabled.",
    ),
    ExerciseSpec(
        id="E04-12",
        aliases=("E05-12",),
        tier=4,
        title_zh="Wait-k 调度表与 SOV→SVO 动词盲区算术",
        title_en="Wait-k Schedule and SOV-to-SVO Verb Blind-Spot Arithmetic",
        equations=("Eq. 4-11",),
        epistemic="exact",
        fn=_run_e05_12,
        section="§4.3.2",
        kernel="ch05/core/s2st_waitk_diarize.py",
        try_it_zh="检查为何 6 词 SOV→SVO 句子中 Wait-1/Wait-3 在第 2 词动词位均盲区，需 Wait-5 才能看见动词。",
        try_it_en="Check why Wait-1/Wait-3 miss the clause-final SOV verb at target position 2 until Wait-5.",
    ),
    ExerciseSpec(
        id="E04-13",
        aliases=("E05-13",),
        tier=4,
        title_zh="AL_hyp、AL_ref 与 LAAL 的长度修正及成批发射反例",
        title_en="AL_hyp, AL_ref, LAAL and an Early-Burst Counterexample",
        equations=("Eq. 4-11",),
        epistemic="exact",
        fn=_run_e05_13,
        section="§4.3.2",
        kernel="ch05/core/s2st_waitk_diarize.py",
        try_it_zh="调节等待步数参数 wait_k（1–6，默认 3），并用 --trace 比较匀速与成批发射：长度相同时 LAAL 也可能为负。",
        try_it_en="Sweep wait_k (1-6, default 3) and use --trace to compare uniform vs. burst emissions: LAAL can be negative even at equal lengths.",
    ),
    ExerciseSpec(
        id="E04-14",
        aliases=("E05-14",),
        tier=4,
        title_zh="EMMA 无奇异点单调期望注意力与 Hibiki 延迟流时序",
        title_en="Singularity-Free EMMA Monotonic Attention and Hibiki Delayed Streams",
        equations=("Eq. 4-12",),
        epistemic="exact",
        fn=_run_e05_14,
        section="§4.3.3",
        kernel="ch05/core/s2st_waitk_diarize.py",
        try_it_zh="在含精确零概率 p_stop=0 的矩阵上运行 EMMA，验证零 NaN 与单调期望源位置。",
        try_it_en="Run EMMA on an exact-zero stop matrix to confirm zero NaNs and monotonic expected positions.",
    ),
    ExerciseSpec(
        id="E04-15",
        aliases=("E05-15",),
        tier=4,
        title_zh="声纹余弦验证、AAM-Softmax 角度间隔与 EER/minDCF",
        title_en="Cosine Verification, AAM-Softmax Angular Margin, and EER/minDCF",
        equations=("Eq. 4-13",),
        epistemic="exact",
        fn=_run_e05_15,
        section="§4.4.1",
        kernel="ch05/core/s2st_waitk_diarize.py",
        try_it_zh="比较 m=0.0 与 m=0.2 rad 的 ArcFace 损失差，并结合 ch05_speaker_a/b_ref.wav 理解余弦声纹分离。",
        try_it_en="Compare ArcFace loss at m=0 vs m=0.2 rad and inspect EER/minDCF thresholds.",
    ),
    ExerciseSpec(
        id="E04-16",
        aliases=("E05-16",),
        tier=4,
        title_zh="双说话人 PIT 置换不变损失对比固定顺序坍塌",
        title_en="Two-Speaker PIT Loss Versus Fixed-Order Channel Collapse",
        equations=("Eq. 4-14",),
        epistemic="exact",
        fn=_run_e05_16,
        section="§4.4.2",
        kernel="ch05/core/s2st_waitk_diarize.py",
        try_it_zh="调节正确通道置信度 p_high（默认 0.92），观察互换通道下固定顺序 BCE 暴涨而 PIT 自动对齐 [1, 0]。",
        try_it_en="Vary active-channel confidence p_high (default 0.92) to watch fixed-order BCE explode on swapped tracks while PIT aligns [1, 0].",
    ),
    ExerciseSpec(
        id="E04-17",
        aliases=("E05-17",),
        tier=4,
        title_zh="DER 三项拆解与单人聚类不可突破的重叠地板",
        title_en="Three-Term DER Decomposition and Single-Speaker Overlap Floor",
        equations=("Eq. 4-15",),
        epistemic="exact",
        fn=_run_e05_17,
        section="§4.4.3",
        kernel="ch05/core/s2st_waitk_diarize.py",
        try_it_zh="聆听 ch05_overlap_two_talkers.wav (0.92-1.62 s 重叠)，理解单人聚类 16.67% 漏检地板。",
        try_it_en="Listen to ch05_overlap_two_talkers.wav (0.92-1.62 s overlap) to hear the 16.67% clustering miss floor.",
    ),
    ExerciseSpec(
        id="E04-18",
        aliases=("E05-18",),
        tier=4,
        title_zh="SOT 起始时间串行化与 cpWER vs. tcpWER 容差审计",
        title_en="SOT Chronological Serialization and cpWER vs. tcpWER Audit",
        equations=("Eq. 4-14", "Eq. 4-15"),
        epistemic="exact",
        fn=_run_e05_18,
        section="§4.4.3",
        kernel="ch05/core/s2st_waitk_diarize.py",
        try_it_zh="对比 cpWER=0% 与 tcpWER(5 s)=50%，看清时间容差约束如何封堵跨时段幻匹配漏洞。",
        try_it_en="Contrast cpWER=0% vs tcpWER(5 s)=50% catching a 23.5 s displaced word match.",
    ),
    ExerciseSpec(
        id="E04-19",
        aliases=("E05-19",),
        tier=3,
        title_zh="语码转换 BPE 生育率膨胀、CMI 与帧级 LAL 边际翻转",
        title_en="Code-Switching BPE Fertility, CMI, and Frame-Level LAL Margin Flip",
        equations=("Eq. 4-10",),
        epistemic="mechanistic_toy",
        fn=_run_e05_19,
        section="§4.2.5",
        kernel="ch05/core/codeswitch_lal.py",
        try_it_zh="调节语言模型融合权重 gamma，定位单语先验触发谐音误改的临界阈值。",
        try_it_en="Sweep LM fusion weight gamma to find the threshold where monolingual priors overwrite English.",
    ),
    ExerciseSpec(
        id="E04-20",
        aliases=("E05-20",),
        tier=3,
        title_zh="中英混说混合错误率（MER）对比粗糙空格 WER 失真审计",
        title_en="Auditing Character+Word MER vs. Whitespace WER on ZH-EN Code-Switching",
        equations=("Eq. 4-10",),
        epistemic="exact",
        fn=_run_e05_20,
        section="§4.2.5",
        kernel="ch05/core/codeswitch_lal.py",
        try_it_zh="观察无空格汉字粘连如何令粗糙空格 WER 虚高至 60.0%（标准 MER 为 22.22%）。",
        try_it_en="Observe unspaced CJK concatenation inflating naive whitespace WER to 60.0% vs. 22.22% MER.",
    ),
)


def build_cli() -> ChapterCLI:
    """Build the unified Chapter 5 CLI runner."""
    return ChapterCLI(
        chapter_id="ch05",
        title_zh="第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能",
        title_en="Chapter 4: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Run E05-01..E05-20 deterministically on CPU (< 0.5 s) and return verified summaries."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
