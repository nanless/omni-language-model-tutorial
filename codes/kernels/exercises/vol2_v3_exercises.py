"""Isolated v3.0 fast exercise suite for Volume 2 (Ch10-Ch16, 38 exercises).

All exercise IDs use the unique ``V3-`` prefix and reuse isolated pure-NumPy
teaching kernels under ``codes/kernels/g18..g23`` plus deterministic repository
specimens under ``assets/configs/specimens/``. Zero GPU, zero network, pure
Python stdlib + NumPy.

Run from repository root:
    .venv/bin/python -m codes.kernels.exercises.vol2_v3_exercises --list
    .venv/bin/python -m codes.kernels.exercises.vol2_v3_exercises --exercise V3-E12-09 --trace
    .venv/bin/python -m codes.kernels.exercises.vol2_v3_exercises --lang en --json
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.kernels import (
    g18_bbpe_vocab_offset as g18,
    g19_tmrope_3d_interleaved as g19,
    g20_moe_modality_balance as g20,
    g21_gated_deltanet_wy as g21,
    g22_rope_decay_reinject as g22,
    g23_audiosae_sarsteer_svd as g23,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SPECIMEN_DIR = _REPO_ROOT / "assets" / "configs" / "specimens"


@lru_cache(maxsize=32)
def _load_json_specimen(filename: str) -> dict[str, Any]:
    return json.loads((_SPECIMEN_DIR / filename).read_text(encoding="utf-8"))


def _emit_trace(
    trace: bool,
    lang: str,
    steps: list[tuple[str, str, Any, str]],
) -> None:
    if not trace:
        return
    for idx, (lbl_zh, lbl_en, val, unit) in enumerate(steps, start=1):
        print(format_trace_step(idx, lbl_en if lang == "en" else lbl_zh, val, unit=unit))


# ===========================================================================
# Ch10: General Audio Understanding, CQT, CLAP Reversal & Weakly-Sup SED (4)
# ===========================================================================


def _run_v3_e10_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E10-08: Constant-Q Transform (CQT) logarithmic frequency grid & semitone resolution."""
    f_min = 32.70319566257483  # C1
    bins_per_octave = 12
    n_octaves = 7
    n_bins = bins_per_octave * n_octaves
    freqs = f_min * (2.0 ** (np.arange(n_bins, dtype=np.float64) / bins_per_octave))
    ratios = freqs[1:] / freqs[:-1]
    expected_semitone = 2.0 ** (1.0 / 12.0)
    max_ratio_err = float(np.max(np.abs(ratios - expected_semitone)))
    q_factor = 1.0 / (expected_semitone - 1.0)

    _emit_trace(
        trace,
        lang,
        [
            ("CQT 频点数 (7 八度 x 12 半音)", "CQT bin count (7 octaves x 12 semitones)", n_bins, "bins"),
            ("相邻半音频率比 2^(1/12) 最大误差", "Adjacent semitone ratio 2^(1/12) max err", max_ratio_err, ""),
            ("恒定品质因数 Q", "Constant quality factor Q", round(q_factor, 4), ""),
        ],
    )
    return {
        "n_bins": n_bins,
        "bins_per_octave": bins_per_octave,
        "f_min_hz": round(f_min, 4),
        "f_max_hz": round(float(freqs[-1]), 4),
        "semitone_ratio": round(expected_semitone, 6),
        "max_ratio_err": max_ratio_err,
        "q_factor": round(q_factor, 4),
    }


def _run_v3_e10_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E10-09: LALM five general-audio perceptual blind-spot diagnostic checklist."""
    # Deterministic benchmark probe scores (audio_acc, text_prior_acc)
    probes = {
        "temporal_reversal": (0.51, 0.50),
        "multi_source_count": (0.44, 0.25),
        "spatial_azimuth": (0.31, 0.25),
        "tempo_bpm": (0.48, 0.33),
        "micro_transient": (0.52, 0.50),
    }
    blind_threshold_pp = 10.0
    blind_spots: list[str] = []
    gains_pp: dict[str, float] = {}
    for name, (acc_a, acc_t) in probes.items():
        gain = round(100.0 * (acc_a - acc_t), 2)
        gains_pp[name] = gain
        if gain < blind_threshold_pp:
            blind_spots.append(name)

    _emit_trace(
        trace,
        lang,
        [
            ("五维感知探针增益 (pp)", "Five-axis perceptual gain over prior (pp)", gains_pp, "pp"),
            ("触发盲区警报维度 (<10 pp)", "Dimensions flagged as blind spots (<10 pp)", blind_spots, ""),
        ],
    )
    return {
        "probe_count": len(probes),
        "blind_threshold_pp": blind_threshold_pp,
        "blind_spot_count": len(blind_spots),
        "blind_spots": blind_spots,
        "gains_pp": gains_pp,
    }


def _run_v3_e10_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E10-10: Proof of CLAP mean-pooling temporal reversal blindness vs positional pooling."""
    rng = np.random.default_rng(1010)
    # First half: event A (dog bark); second half: event B (glass break)
    a_seg = rng.normal(loc=1.5, scale=0.3, size=(8, 16))
    b_seg = rng.normal(loc=-1.2, scale=0.3, size=(8, 16))
    seq_ab = np.concatenate([a_seg, b_seg], axis=0)
    seq_ba = np.concatenate([b_seg, a_seg], axis=0)

    def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

    mean_ab = seq_ab.mean(axis=0)
    mean_ba = seq_ba.mean(axis=0)
    cos_mean = cos_sim(mean_ab, mean_ba)

    # Position-aware ramp weight breaks permutation invariance
    w_pos = np.linspace(0.1, 1.0, seq_ab.shape[0], dtype=np.float64)[:, None]
    pos_ab = (w_pos * seq_ab).sum(axis=0) / w_pos.sum()
    pos_ba = (w_pos * seq_ba).sum(axis=0) / w_pos.sum()
    cos_pos = cos_sim(pos_ab, pos_ba)

    _emit_trace(
        trace,
        lang,
        [
            ("均值池化正序 vs 倒序余弦相似度 (恒=1.0)", "Mean-pooling forward vs reversed cosine (=1.0)", round(cos_mean, 12), ""),
            ("位置加权池化正序 vs 倒序余弦相似度 (<1.0)", "Position-weighted forward vs reversed cosine (<1.0)", round(cos_pos, 6), ""),
        ],
    )
    return {
        "mean_pool_reversal_cosine": round(cos_mean, 12),
        "mean_pool_is_order_blind": abs(cos_mean - 1.0) < 1e-12,
        "pos_pool_reversal_cosine": round(cos_pos, 6),
        "pos_pool_distinguishes_order": cos_pos < 0.9,
    }


def _run_v3_e10_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E10-11: Weakly-supervised SED four temporal pooling operators (1 active frame of 10)."""
    probs = np.array([0.9] + [0.1] * 9, dtype=np.float64)
    p_mean = float(np.mean(probs))
    p_lin_softmax = float(np.sum(probs**2) / np.sum(probs))
    w_exp = np.exp(probs)
    p_exp_softmax = float(np.sum(probs * w_exp) / np.sum(w_exp))
    p_max = float(np.max(probs))

    _emit_trace(
        trace,
        lang,
        [
            ("Mean Pooling (= 0.18, 稀释短瞬态)", "Mean pooling (= 0.18, dilutes short event)", round(p_mean, 6), ""),
            ("Linear-Softmax (= 0.50)", "Linear-Softmax (= 0.50)", round(p_lin_softmax, 6), ""),
            ("Exp-Softmax", "Exp-Softmax", round(p_exp_softmax, 6), ""),
            ("Max Pooling (= 0.90)", "Max pooling (= 0.90)", round(p_max, 6), ""),
        ],
    )
    return {
        "mean_pool": round(p_mean, 12),
        "linear_softmax_pool": round(p_lin_softmax, 12),
        "exp_softmax_pool": round(p_exp_softmax, 12),
        "max_pool": round(p_max, 12),
        "ordering_valid": p_mean < p_exp_softmax < p_lin_softmax < p_max,
    }


# ===========================================================================
# Ch11: Paralinguistics, Emotion, DPI 81.13%, z-norm & ASA (5)
# ===========================================================================


def _run_v3_e11_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E11-06: SD-Eval four-dimension paralinguistic destruction under text-only transcription."""
    dims = ("emotion", "accent", "age", "environment")
    # Bits of information preserved in clean lexical transcript alone (deterministic audit)
    total_bits_per_dim = 2.0  # 4 balanced classes per dimension = log2(4) = 2 bits
    preserved_bits = {"emotion": 0.20, "accent": 0.05, "age": 0.10, "environment": 0.00}
    total_bits = len(dims) * total_bits_per_dim
    total_preserved = sum(preserved_bits.values())
    retention_pct = 100.0 * total_preserved / total_bits
    destroyed_pct = 100.0 - retention_pct

    _emit_trace(
        trace,
        lang,
        [
            ("SD-Eval 四维总信息量", "SD-Eval 4-dim total entropy", total_bits, "bits"),
            ("纯文本转写留存信息率", "Text-only transcript retention pct", round(retention_pct, 2), "%"),
            ("纯文本转写信息损毁率", "Text-only paralinguistic destruction pct", round(destroyed_pct, 2), "%"),
        ],
    )
    return {
        "dimension_count": len(dims),
        "total_bits": total_bits,
        "preserved_bits": round(total_preserved, 4),
        "text_only_retention_pct": round(retention_pct, 4),
        "text_only_destroyed_pct": round(destroyed_pct, 4),
        "majority_destroyed": destroyed_pct > 90.0,
    }


def _run_v3_e11_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E11-07: Paralinguistic label-taxonomy conflict & VERA voice-tax decomposition."""
    # Voice tax = Acc(text_input) - Acc(spoken_input) across 3 deterministic tasks
    tasks = {
        "factual_qa": (0.86, 0.78),
        "multi_step_math": (0.82, 0.69),
        "prosody_disambiguation": (0.50, 0.84),
    }
    taxes_pp = {k: round(100.0 * (t - s), 2) for k, (t, s) in tasks.items()}
    mean_cognitive_tax_pp = round((taxes_pp["factual_qa"] + taxes_pp["multi_step_math"]) / 2.0, 2)
    prosody_bonus_pp = round(-taxes_pp["prosody_disambiguation"], 2)

    _emit_trace(
        trace,
        lang,
        [
            ("事实问答与推理平均语音税 (正值为损失)", "Mean cognitive voice tax (positive = drop)", mean_cognitive_tax_pp, "pp"),
            ("韵律消歧任务语音红利 (音频胜文本)", "Prosody disambiguation audio bonus", prosody_bonus_pp, "pp"),
        ],
    )
    return {
        "task_voice_tax_pp": taxes_pp,
        "mean_cognitive_voice_tax_pp": mean_cognitive_tax_pp,
        "prosody_audio_advantage_pp": prosody_bonus_pp,
        "audio_beats_text_on_prosody": prosody_bonus_pp > 0.0,
    }


def _run_v3_e11_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E11-08: Data Processing Inequality (DPI) irony information loss (81.13% at p=0.25)."""
    p_irony = 0.25
    h_y = 1.0  # balanced binary intent Y in {literal, ironic}
    h_binary = -(p_irony * math.log2(p_irony) + (1.0 - p_irony) * math.log2(1.0 - p_irony))
    mi_y_t = h_y - h_binary
    loss_pct = 100.0 * (1.0 - mi_y_t / h_y)

    _emit_trace(
        trace,
        lang,
        [
            ("反讽率 p=0.25 条件熵 H(Y|T)", "Conditional entropy H(Y|T) at p=0.25", round(h_binary, 6), "bits"),
            ("纯文本互信息上限 I(Y;T)", "Text-only mutual information upper bound I(Y;T)", round(mi_y_t, 6), "bits"),
            ("信息损失占比 (= 81.13%)", "Information loss percentage (= 81.13%)", round(loss_pct, 2), "%"),
        ],
    )
    return {
        "p_irony": p_irony,
        "h_y_bits": h_y,
        "h_y_given_text_bits": round(h_binary, 6),
        "mi_y_text_bits": round(mi_y_t, 6),
        "info_loss_pct": round(loss_pct, 2),
    }


def _run_v3_e11_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E11-09: Speaker-level f0 z-norm removing physiological pitch bias across speakers."""
    # Male speaker (mean ~120 Hz) vs female speaker (mean ~220 Hz), both calm->excited
    f0_male = np.array([110.0, 115.0, 120.0, 125.0, 130.0], dtype=np.float64)
    f0_female = np.array([200.0, 210.0, 220.0, 230.0, 240.0], dtype=np.float64)
    z_male = (f0_male - f0_male.mean()) / f0_male.std()
    z_female = (f0_female - f0_female.mean()) / f0_female.std()
    max_z_diff = float(np.max(np.abs(z_male - z_female)))
    raw_gap_hz = float(f0_female.mean() - f0_male.mean())

    _emit_trace(
        trace,
        lang,
        [
            ("归一化前跨性别基频均值差", "Raw cross-speaker mean f0 offset", raw_gap_hz, "Hz"),
            ("z-norm 后男/女声标准分数最大差 (= 0.0)", "Post z-norm male vs female max abs diff (= 0.0)", max_z_diff, ""),
            ("z-norm 后均值与标准差", "Post z-norm mean & std", (round(float(z_male.mean()), 12), round(float(z_male.std()), 12)), ""),
        ],
    )
    return {
        "raw_mean_gap_hz": raw_gap_hz,
        "z_male_mean": round(float(z_male.mean()), 12),
        "z_male_std": round(float(z_male.std()), 12),
        "z_female_mean": round(float(z_female.mean()), 12),
        "z_female_std": round(float(z_female.std()), 12),
        "cross_speaker_z_max_diff": max_z_diff,
        "physiological_bias_removed": max_z_diff < 1e-12,
    }


def _run_v3_e11_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E11-10: Four-track ASA disentangled representation orthogonality & crosstalk audit."""
    # Construct 4-track orthonormal basis (content, speaker, emotion, environment) + mild leakage test
    q_clean = np.eye(4, dtype=np.float64)
    gram_clean = q_clean @ q_clean.T
    off_diag_clean = float(np.max(np.abs(gram_clean - np.eye(4))))

    q_leaky = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.35, math.sqrt(1.0 - 0.35**2), 0.0],  # emotion leaks speaker pitch!
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    gram_leaky = q_leaky @ q_leaky.T
    off_diag_leaky = float(np.max(np.abs(gram_leaky - np.eye(4))))

    _emit_trace(
        trace,
        lang,
        [
            ("理想四轨正交串扰最大值", "Ideal 4-track orthogonal max crosstalk", off_diag_clean, ""),
            ("情感-说话人串扰样本最大非对角相关", "Emotion-speaker leaky max off-diagonal corr", round(off_diag_leaky, 4), ""),
        ],
    )
    return {
        "track_count": 4,
        "clean_max_crosstalk": off_diag_clean,
        "leaky_max_crosstalk": round(off_diag_leaky, 6),
        "crosstalk_alarm_triggered": off_diag_leaky > 0.15,
    }


# ===========================================================================
# Ch12: Omni Backbone Core Algorithms (G18, G19, G21, G20) (4)
# ===========================================================================


def _run_v3_e12_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E12-09: BBPE multimodal vocabulary offset concatenation & domain-masked softmax."""
    demo = g18.run_demo()
    gid = g18.encode_audio_token(q=3, k=42, v_txt=151936, v_audio=2048, num_codebooks=8)
    decoded = g18.decode_global_token(gid, v_txt=151936, v_audio=2048, num_codebooks=8)

    _emit_trace(
        trace,
        lang,
        [
            ("锚点全局 ID (151936 + 3*2048 + 42)", "Anchor global ID (151936 + 3*2048 + 42)", gid, ""),
            ("逆映射解码结果", "Decoded tuple (domain, q, k)", decoded, ""),
            ("非活跃域 Softmax 最大概率 (= 0.0)", "Inactive-domain max Softmax prob (= 0.0)", demo["masked_softmax_max_inactive_prob"], ""),
        ],
    )
    return {
        "anchor_global_id": int(gid),
        "anchor_decoded": [decoded[0], int(decoded[1]), int(decoded[2])],
        "total_vocab_size": int(demo["total_vocab_size"]),
        "bbpe_exact_roundtrip": bool(demo["bbpe_exact_roundtrip"]),
        "masked_softmax_max_inactive_prob": float(demo["masked_softmax_max_inactive_prob"]),
        "masked_softmax_active_sum": float(demo["masked_softmax_active_sum"]),
    }


def _run_v3_e12_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E12-10: Interleaved 3D TMRoPE wavelengths (6.40 s vs 112.52 h) & multi-turn IDs."""
    demo = g19.run_demo()
    prev_pos = np.array([[0, 0, 0], [10, 4, 6], [12, 8, 5]], dtype=np.int64)
    next_p0 = g19.next_turn_position_start(prev_pos)

    _emit_trace(
        trace,
        lang,
        [
            ("连续分块时间轴最大波长 (~6.40 s)", "Contiguous block-0 max temporal wavelength (~6.40 s)", demo["contiguous_block0_max_wavelength_sec"], "s"),
            ("交错布局 12.5 Hz 最大波长 (~112.52 h)", "Interleaved max wavelength at 12.5 Hz (~112.52 h)", demo["interleaved_max_wavelength_12p5hz_hours"], "h"),
            ("交错布局 13 Hz 最大波长 (~108.19 h)", "Interleaved max wavelength at 13 Hz (~108.19 h)", demo["interleaved_max_wavelength_13hz_hours"], "h"),
            ("多轮单射起始位置 1 + max(t,h,w)", "Next-turn monotone start 1 + max(t,h,w)", next_p0, ""),
        ],
    )
    return {
        "contiguous_max_wavelength_sec": float(demo["contiguous_block0_max_wavelength_sec"]),
        "interleaved_max_wavelength_12p5hz_hours": float(demo["interleaved_max_wavelength_12p5hz_hours"]),
        "interleaved_max_wavelength_13hz_hours": float(demo["interleaved_max_wavelength_13hz_hours"]),
        "interleaved_max_temporal_channel": int(demo["interleaved_max_temporal_channel"]),
        "next_turn_start_pos": int(next_p0),
    }


def _run_v3_e12_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E12-11: Gated DeltaNet targeted erasure (S1=[12.4, 3.2]) & WY chunkwise parity."""
    demo = g21.run_demo()

    _emit_trace(
        trace,
        lang,
        [
            ("手算定向擦写状态 S1 = [12.4, 3.2]", "Hand-worked erasure state S1 = [12.4, 3.2]", demo["hand_s1"], ""),
            ("验读 S1 dot k = 10.0", "Readout verification S1 dot k = 10.0", demo["hand_s1_dot_k"], ""),
            ("WY 块并行 vs 串行最大输出误差", "WY chunkwise vs recurrent max output error", demo["wy_max_output_error"], ""),
        ],
    )
    return {
        "hand_s1": [round(float(x), 12) for x in demo["hand_s1"]],
        "hand_s1_dot_k": round(float(demo["hand_s1_dot_k"]), 12),
        "wy_max_output_error": float(demo["wy_max_output_error"]),
        "wy_max_state_error": float(demo["wy_max_state_error"]),
        "wy_exact_parity": float(demo["wy_max_output_error"]) < 1e-12,
    }


def _run_v3_e12_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E12-12: Sparse MoE cross-modal load-balance masking (global 1.026 vs text 3.60)."""
    demo = g20.run_demo()

    _emit_trace(
        trace,
        lang,
        [
            ("90 视觉均衡 + 10 文本全塌全局均衡损失", "90-vision + 10-text collapse global balance loss", demo["exact_90_10_global_loss"], ""),
            ("视觉子模态损失 (= 1.0)", "Vision modality-only loss (= 1.0)", demo["exact_90_10_vision_loss"], ""),
            ("文本子模态损失 (= 3.6, 被全局掩盖)", "Text modality-only loss (= 3.6, masked globally)", demo["exact_90_10_text_loss"], ""),
        ],
    )
    return {
        "num_experts": int(demo["num_experts"]),
        "exact_global_loss": float(demo["exact_90_10_global_loss"]),
        "exact_vision_loss": float(demo["exact_90_10_vision_loss"]),
        "exact_text_loss": float(demo["exact_90_10_text_loss"]),
        "modality_balance_sum": float(demo["batch_90_10_modality_balance_loss"]),
        "global_masks_text_collapse": float(demo["exact_90_10_text_loss"]) > 3.0 * float(demo["exact_90_10_global_loss"]),
    }


# ===========================================================================
# Ch13: Flagship Omni Architectures & Specimen Config Diffs (6)
# ===========================================================================


def _run_v3_e13_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E13-06: Qwen3-Omni vs Qwen2.5-Omni repo config generational diff."""
    q3 = _load_json_specimen("01_qwen3_omni_config.json")
    q25 = _load_json_specimen("02_qwen2_5_omni_config.json")

    q3_tc = q3["thinker_config"]["text_config"]
    q25_tc = q25["thinker_config"]["text_config"]
    q3_ac = q3["thinker_config"]["audio_config"]
    q25_ac = q25["thinker_config"]["audio_config"]

    q3_mrope = list(q3_tc["rope_scaling"]["mrope_section"])
    q25_mrope = list(q25_tc["rope_scaling"]["mrope_section"])
    q3_interleaved = bool(q3_tc["rope_scaling"].get("interleaved", False))
    q25_interleaved = bool(q25_tc["rope_scaling"].get("interleaved", False))

    _emit_trace(
        trace,
        lang,
        [
            ("TMRoPE mrope_section 演进", "TMRoPE mrope_section shift", (q25_mrope, q3_mrope), ""),
            ("交错标志 interleaved (2.5 -> 3)", "Interleaved flag (2.5 -> 3)", (q25_interleaved, q3_interleaved), ""),
            ("Qwen3 Thinker MoE 专家配置", "Qwen3 Thinker MoE experts/top-k", (q3_tc["num_experts"], q3_tc["num_experts_per_tok"]), ""),
            ("AuT n_window (2.5 -> 3)", "AuT n_window (2.5 -> 3)", (q25_ac["n_window"], q3_ac["n_window"]), ""),
        ],
    )
    return {
        "qwen25_mrope_section": q25_mrope,
        "qwen3_mrope_section": q3_mrope,
        "qwen25_interleaved": q25_interleaved,
        "qwen3_interleaved": q3_interleaved,
        "qwen3_thinker_experts": int(q3_tc["num_experts"]),
        "qwen3_thinker_active_experts": int(q3_tc["num_experts_per_tok"]),
        "qwen25_aut_n_window": int(q25_ac["n_window"]),
        "qwen3_aut_n_window": int(q3_ac["n_window"]),
    }


def _run_v3_e13_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E13-07: Audio Flamingo 3 vs Qwen2-Audio-7B repo config audio-tower bridge diff."""
    af3 = _load_json_specimen("10_audio_flamingo_3_config.json")
    q2a = _load_json_specimen("11_qwen2_audio_7b_config.json")

    af3_audio_dim = int(af3["audio_config"]["hidden_size"])
    af3_text_dim = int(af3["text_config"]["hidden_size"])
    q2a_audio_dim = int(q2a["audio_config"]["d_model"])
    q2a_max_pos = int(q2a["text_config"]["max_position_embeddings"])
    af3_max_pos = int(af3["text_config"]["max_position_embeddings"])
    af3_vocab = int(af3["text_config"]["vocab_size"])
    q2a_vocab = int(q2a["vocab_size"])

    _emit_trace(
        trace,
        lang,
        [
            ("Audio Flamingo 3 音频/LLM 隐维", "Audio Flamingo 3 audio / LLM dim", (af3_audio_dim, af3_text_dim), ""),
            ("Qwen2-Audio-7B 音频塔维度与最大语境窗", "Qwen2-Audio-7B audio dim & max context", (q2a_audio_dim, q2a_max_pos), ""),
            ("词表对比 (AF3 vs Qwen2-Audio)", "Vocab comparison (AF3 vs Qwen2-Audio)", (af3_vocab, q2a_vocab), ""),
        ],
    )
    return {
        "af3_audio_dim": af3_audio_dim,
        "af3_text_dim": af3_text_dim,
        "q2a_audio_dim": q2a_audio_dim,
        "same_audio_encoder_dim": (af3_audio_dim == q2a_audio_dim),
        "af3_max_position_embeddings": af3_max_pos,
        "q2a_max_position_embeddings": q2a_max_pos,
        "af3_vocab_size": af3_vocab,
        "q2a_vocab_size": q2a_vocab,
    }


def _run_v3_e13_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E13-08: MiMo-Audio-7B repo config group_size=4 patch aggregation audit."""
    cfg = _load_json_specimen("15_mimo_audio_7b_config.json")
    group_size = int(cfg["group_size"])
    hidden_size = int(cfg["hidden_size"])
    vocab_size = int(cfg["vocab_size"])
    # 25 Hz audio codec tokens grouped by 4 -> 6.25 Hz LLM sequence rate
    codec_hz = 25.0
    grouped_hz = codec_hz / group_size

    _emit_trace(
        trace,
        lang,
        [
            ("MiMo-Audio group_size", "MiMo-Audio group_size", group_size, ""),
            ("25 Hz 码本分组后 LLM 序列速率", "Effective LLM rate from 25 Hz codec", grouped_hz, "Hz"),
            ("隐藏维度 / 词表规模", "Hidden size / vocab size", (hidden_size, vocab_size), ""),
        ],
    )
    return {
        "group_size": group_size,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "effective_llm_rate_hz_from_25hz": grouped_hz,
        "uses_local_transformer": bool(cfg.get("add_input_local_transformer", False)),
    }


def _run_v3_e13_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E13-09: Step-Audio-2-Mini, Kimi-Audio-7B & Fun-Audio-Chat-8B tri-config diff."""
    step2 = _load_json_specimen("13_step_audio_2_mini_config.json")
    kimi = _load_json_specimen("14_kimi_audio_7b_config.json")
    fun = _load_json_specimen("17_fun_audio_chat_8b_config.json")

    rows = {
        "step_audio_2_mini": {
            "hidden_size": int(step2["text_config"]["hidden_size"]),
            "vocab_size": int(step2["text_config"]["vocab_size"]),
            "max_pos": int(step2["text_config"]["max_position_embeddings"]),
        },
        "kimi_audio_7b": {
            "hidden_size": int(kimi["hidden_size"]),
            "vocab_size": int(kimi["vocab_size"]),
            "audio_out_vocab": int(kimi["kimia_audio_output_vocab"]),
        },
        "fun_audio_chat_8b": {
            "hidden_size": int(fun["text_config"]["hidden_size"]),
            "vocab_size": int(fun["text_config"]["vocab_size"]),
            "max_pos": int(fun["text_config"]["max_position_embeddings"]),
        },
    }

    _emit_trace(
        trace,
        lang,
        [
            ("三模型词表规模对比", "Tri-model vocab comparison", {k: v["vocab_size"] for k, v in rows.items()}, ""),
            ("Kimi-Audio 专用音频输出词表", "Kimi-Audio dedicated audio output vocab", rows["kimi_audio_7b"]["audio_out_vocab"], ""),
            ("Fun-Audio-Chat 语境窗长度", "Fun-Audio-Chat max position length", rows["fun_audio_chat_8b"]["max_pos"], "tokens"),
        ],
    )
    return {
        "model_count": 3,
        "fun_context_ratio_vs_step2": round(
            rows["fun_audio_chat_8b"]["max_pos"] / rows["step_audio_2_mini"]["max_pos"], 2
        ),
        "kimi_audio_output_vocab": rows["kimi_audio_7b"]["audio_out_vocab"],
        "models": rows,
    }


def _run_v3_e13_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E13-10: masked_scatter audio-slot identity & 4-stage multi-turn KV length ledger."""
    # Placeholders (<|AUDIO|> = -1) replaced via masked_scatter
    input_ids = np.array([101, 102, -1, -1, -1, -1, 103, 104], dtype=np.int64)
    mask = input_ids == -1
    n_slots = int(np.sum(mask))
    rng = np.random.default_rng(1310)
    txt_emb = rng.normal(size=(len(input_ids), 8))
    aud_emb = rng.normal(size=(n_slots, 8))
    merged = txt_emb.copy()
    merged[mask] = aud_emb
    scatter_err = float(np.max(np.abs(merged[mask] - aud_emb)))
    text_preserve_err = float(np.max(np.abs(merged[~mask] - txt_emb[~mask])))

    # 4-stage multi-turn cumulative KV sequence length: 13 -> 19 -> 24 -> 32
    stage_deltas = (13, 6, 5, 8)
    kv_cumulative = np.cumsum(stage_deltas).tolist()

    _emit_trace(
        trace,
        lang,
        [
            ("masked_scatter 音频槽位数与替换误差", "masked_scatter slot count & copy err", (n_slots, scatter_err), ""),
            ("非音频文本槽位零篡改误差", "Non-audio text slot preservation err", text_preserve_err, ""),
            ("4 阶段多轮 KV 长度累加序列", "4-stage multi-turn cumulative KV lengths", kv_cumulative, "tokens"),
        ],
    )
    return {
        "audio_slot_count": n_slots,
        "scatter_copy_max_err": scatter_err,
        "text_preserve_max_err": text_preserve_err,
        "stage_kv_lengths": kv_cumulative,
        "final_kv_length": int(kv_cumulative[-1]),
    }


def _run_v3_e13_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E13-11: Spatial AuT multi-channel frame-rate & 3D position-ID budget ledger."""
    dur_s = 10.0
    spatial_channels = 4  # FOA W/X/Y/Z
    base_hz = 12.5
    fused_tokens_per_s = base_hz  # channel-fused before LLM
    naive_concat_tokens_per_s = base_hz * spatial_channels
    fused_10s = int(fused_tokens_per_s * dur_s)
    naive_10s = int(naive_concat_tokens_per_s * dur_s)
    # 3D position spans for 10 s fused spatial audio + 20 text tokens
    prev_pos = np.array([[0, 0, 0], [fused_10s - 1, 1, 1]], dtype=np.int64)
    next_start = g19.next_turn_position_start(prev_pos)

    _emit_trace(
        trace,
        lang,
        [
            ("FOA 4 通道融合 vs 朴素拼接 10s token 数", "FOA 4-ch fused vs naive concat 10s tokens", (fused_10s, naive_10s), "tokens"),
            ("早期通道融合序列压缩比", "Early channel-fusion sequence compression", naive_10s / fused_10s, "x"),
            ("下一轮 TMRoPE 起始位置 ID", "Next-turn TMRoPE start position ID", next_start, ""),
        ],
    )
    return {
        "foa_channels": spatial_channels,
        "fused_tokens_10s": fused_10s,
        "naive_concat_tokens_10s": naive_10s,
        "sequence_compression_ratio": naive_10s / fused_10s,
        "next_turn_tmrope_start": int(next_start),
    }


# ===========================================================================
# Ch14: Edge Omni Models, MoLoRA & GQA KV Accounting (6)
# ===========================================================================


def _run_v3_e14_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E14-06: MiniCPM-o 4.5 repo config streaming chunk & audio pool step audit."""
    cfg = _load_json_specimen("05_minicpm_o_4_5_config.json")
    chunk_len_s = float(cfg["audio_chunk_length"])
    pool_step = int(cfg["audio_pool_step"])
    ac = cfg["audio_config"]
    enc_layers = int(ac["encoder_layers"])
    mels = int(ac["num_mel_bins"])
    # 1 s chunk -> 100 Mel -> 50 conv2 -> pool_step=5 -> 10 tokens per 1 s chunk
    tokens_per_chunk = int(100 // 2 // pool_step)

    _emit_trace(
        trace,
        lang,
        [
            ("流式切片时长 / 音频池化步长", "Streaming chunk length / audio pool step", (chunk_len_s, pool_step), ""),
            ("Whisper 编码层数 / Mel 维数", "Whisper encoder layers / Mel bins", (enc_layers, mels), ""),
            ("每秒切片输出 LLM 音频 token 数", "LLM audio tokens per 1 s chunk", tokens_per_chunk, "tok/s"),
        ],
    )
    return {
        "audio_chunk_length_s": chunk_len_s,
        "audio_pool_step": pool_step,
        "audio_encoder_layers": enc_layers,
        "num_mel_bins": mels,
        "tokens_per_1s_chunk": tokens_per_chunk,
    }


def _run_v3_e14_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E14-07: Phi-4-Multimodal repo config edge dimension & embedding table budget."""
    cfg = _load_json_specimen("06_phi4_multimodal_config.json")
    hidden = int(cfg["hidden_size"])
    vocab = int(cfg["vocab_size"])
    embed_params_m = vocab * hidden / 1e6
    embed_bf16_mib = (vocab * hidden * 2) / (1024**2)

    _emit_trace(
        trace,
        lang,
        [
            ("Phi-4-Multimodal 隐维 / 词表", "Phi-4-Multimodal hidden / vocab", (hidden, vocab), ""),
            ("词嵌入矩阵参数量", "Embedding matrix parameter count", round(embed_params_m, 2), "M"),
            ("BF16 词嵌入显存占用", "BF16 embedding memory", round(embed_bf16_mib, 2), "MiB"),
        ],
    )
    return {
        "hidden_size": hidden,
        "vocab_size": vocab,
        "embedding_params_million": round(embed_params_m, 4),
        "embedding_bf16_mib": round(embed_bf16_mib, 4),
    }


def _run_v3_e14_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E14-08: Voxtral-Mini-3B offline vs Voxtral-Mini-4B-Realtime repo config diff."""
    v3b = _load_json_specimen("07_voxtral_mini_3b_2507_config.json")
    v4b = _load_json_specimen("18_voxtral_mini_4b_realtime_2602_config.json")

    t3 = v3b["text_config"]
    t4 = v4b["text_config"]
    a3 = v3b["audio_config"]
    a4 = v4b["audio_config"]

    _emit_trace(
        trace,
        lang,
        [
            ("文本层数对比 (3B 离线 vs 4B 实时)", "Text layers (3B offline vs 4B realtime)", (t3["num_hidden_layers"], t4["num_hidden_layers"]), ""),
            ("音频注意力头数对比 (3B vs 4B 实时)", "Audio attention heads (3B vs 4B realtime)", (a3["num_attention_heads"], a4["num_attention_heads"]), ""),
            ("4B 实时新增延迟控制字段 default_num_delay_tokens", "4B realtime delay-token field", v4b["default_num_delay_tokens"], "tokens"),
        ],
    )
    return {
        "v3b_text_layers": int(t3["num_hidden_layers"]),
        "v4b_rt_text_layers": int(t4["num_hidden_layers"]),
        "v3b_audio_heads": int(a3["num_attention_heads"]),
        "v4b_rt_audio_heads": int(a4["num_attention_heads"]),
        "v4b_rt_delay_tokens": int(v4b["default_num_delay_tokens"]),
        "same_text_vocab": int(t3["vocab_size"]) == int(t4["vocab_size"]),
    }


def _run_v3_e14_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E14-09: Edge INT4 vs BF16 weight footprint and memory-bandwidth decode ceiling."""
    bw_gbps = 100.0  # e.g. Apple Silicon / edge LPDDR5X 100 GB/s
    models_b = {"edge_3b": 3.0, "edge_4b": 4.0, "edge_8b": 8.0}
    ledger: dict[str, dict[str, float]] = {}
    for name, params_b in models_b.items():
        bf16_gb = params_b * 2.0
        int4_gb = params_b * 0.55  # 4-bit weights + group scales/zeros (~0.55 B/param)
        tps_bf16 = bw_gbps / bf16_gb
        tps_int4 = bw_gbps / int4_gb
        ledger[name] = {
            "bf16_gb": round(bf16_gb, 3),
            "int4_gb": round(int4_gb, 3),
            "bw_ceiling_bf16_tps": round(tps_bf16, 2),
            "bw_ceiling_int4_tps": round(tps_int4, 2),
        }

    _emit_trace(
        trace,
        lang,
        [
            ("4B 模型 BF16 vs INT4 权重体积", "4B model BF16 vs INT4 footprint", (ledger["edge_4b"]["bf16_gb"], ledger["edge_4b"]["int4_gb"]), "GB"),
            ("100 GB/s 下 4B 解码理论速度上限 (INT4)", "4B INT4 decode ceiling at 100 GB/s", ledger["edge_4b"]["bw_ceiling_int4_tps"], "tok/s"),
        ],
    )
    return {
        "memory_bandwidth_gbps": bw_gbps,
        "int4_fits_8gb_for_8b_model": ledger["edge_8b"]["int4_gb"] < 8.0,
        "models": ledger,
    }


def _run_v3_e14_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E14-10: MoLoRA modality-isolated adapter zero text-drift verification."""
    rng = np.random.default_rng(1410)
    d, r = 8, 2
    w_base = rng.normal(scale=0.5, size=(d, d))
    a_aud = rng.normal(scale=0.4, size=(r, d))
    b_aud = rng.normal(scale=0.4, size=(d, r))
    scale = 2.0 / r

    x_txt = rng.normal(size=(4, d))
    x_aud = rng.normal(size=(4, d))

    def _molora_forward(x: np.ndarray, gate: np.ndarray) -> np.ndarray:
        return x @ w_base.T + gate[:, None] * scale * ((x @ a_aud.T) @ b_aud.T)

    # Unified modality-gated forward pass: gate=0 for text samples, gate=1 for audio samples
    gate_txt = np.zeros(x_txt.shape[0], dtype=np.float64)
    gate_aud = np.ones(x_aud.shape[0], dtype=np.float64)

    y_txt_base = x_txt @ w_base.T
    y_txt_molora = _molora_forward(x_txt, gate_txt)
    txt_drift = float(np.max(np.abs(y_txt_molora - y_txt_base)))

    y_aud_base = x_aud @ w_base.T
    y_aud_molora = _molora_forward(x_aud, gate_aud)
    aud_delta = float(np.max(np.abs(y_aud_molora - y_aud_base)))

    _emit_trace(
        trace,
        lang,
        [
            ("MoLoRA 文本分支最大输出漂移 (= 0.0)", "MoLoRA text-branch max output drift (= 0.0)", txt_drift, ""),
            ("MoLoRA 音频分支最大适配改变量 (> 0)", "MoLoRA audio-branch max adaptation delta (> 0)", round(aud_delta, 6), ""),
        ],
    )
    return {
        "text_branch_max_drift": txt_drift,
        "text_zero_drift_exact": txt_drift == 0.0,
        "audio_branch_max_delta": round(aud_delta, 6),
        "audio_branch_active": aud_delta > 0.1,
    }


def _run_v3_e14_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E14-11: Decoupled head_dim=128 GQA KV Cache ledger (10 min audio vs +2 fps video)."""
    # Anchor: 48 layers, 4 KV heads, head_dim=128, BF16 (2B), K+V (2) -> 98,304 B/token
    layers, kv_heads, head_dim, bytes_per_elem = 48, 4, 128, 2
    bytes_per_tok = 2 * layers * kv_heads * head_dim * bytes_per_elem  # 98,304 B

    dur_s = 600.0  # 10 min
    audio_hz = 12.5
    n_aud_tok = int(dur_s * audio_hz)  # 7,500 tokens
    audio_kv_mib = (n_aud_tok * bytes_per_tok) / (1024**2)  # exact 703.125 MiB

    # Overlay 2 fps video with 256 visual tokens/frame -> 307,200 visual tokens
    vid_tokens_per_frame = 256
    vid_fps = 2.0
    n_vid_tok = int(dur_s * vid_fps * vid_tokens_per_frame)
    total_kv_gib = ((n_aud_tok + n_vid_tok) * bytes_per_tok) / (1024**3)  # ~28.81 GiB
    video_to_audio_kv_ratio = (n_aud_tok + n_vid_tok) / n_aud_tok

    _emit_trace(
        trace,
        lang,
        [
            ("单 token KV 字节数 (48层/4头/128维/BF16)", "KV bytes per token (48L/4KV/128d/BF16)", bytes_per_tok, "B"),
            ("10 min 纯音频 KV 显存 (= 703.125 MiB)", "10 min audio-only KV cache (= 703.125 MiB)", round(audio_kv_mib, 4), "MiB"),
            ("叠加 2 fps 视频 10 min 总 KV (~28.81 GiB)", "10 min audio + 2 fps video KV (~28.81 GiB)", round(total_kv_gib, 4), "GiB"),
        ],
    )
    return {
        "kv_bytes_per_token": bytes_per_tok,
        "audio_tokens_10min": n_aud_tok,
        "audio_only_kv_mib": round(audio_kv_mib, 6),
        "video_tokens_10min": n_vid_tok,
        "audio_plus_video_kv_gib": round(total_kv_gib, 4),
        "video_overlay_expansion_ratio": round(video_to_audio_kv_ratio, 4),
    }


# ===========================================================================
# Ch15: Long-Audio Reasoning, Memory, SAKURA, RoPE Dilution & Crop-Zoom (6)
# ===========================================================================


def _run_v3_e15_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E15-07: Hour-long hierarchical audio memory token-budget conservation audit."""
    dur_s = 3600.0
    raw_hz = 12.5
    raw_tokens = int(dur_s * raw_hz)  # 45,000 tokens
    # 3-tier memory: 2 min working (1,500) + 58 min 16x compressed summary (2,719) + 64 anchor events (512)
    working_tok = int(120.0 * raw_hz)
    summary_tok = int(math.ceil((3480.0 * raw_hz) / 16.0))
    anchor_tok = 64 * 8
    total_hier = working_tok + summary_tok + anchor_tok
    context_limit = 8192
    compression = raw_tokens / total_hier

    _emit_trace(
        trace,
        lang,
        [
            ("1 小时原始 12.5 Hz 音频 token 数", "1-hour raw 12.5 Hz audio tokens", raw_tokens, "tokens"),
            ("三层分层记忆总占用 (工作+摘要+锚点)", "3-tier hierarchical memory total", total_hier, "tokens"),
            ("压缩倍率 / 是否适配 8K 上下文", "Compression ratio / fits 8K context", (round(compression, 2), total_hier <= context_limit), ""),
        ],
    )
    return {
        "raw_tokens_1hr": raw_tokens,
        "working_memory_tokens": working_tok,
        "summary_memory_tokens": summary_tok,
        "anchor_index_tokens": anchor_tok,
        "hierarchical_total_tokens": total_hier,
        "compression_ratio": round(compression, 4),
        "fits_8k_context": total_hier <= context_limit,
    }


def _run_v3_e15_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E15-08: SAKURA multi-hop audio reasoning conditional retention vs shortcut failure."""
    # 20 deterministic items: (hop1_perception_ok, hop2_reasoning_ok)
    hop1_ok = [1] * 14 + [0] * 6
    # Model A: grounded reasoning (12/14 when hop1 right, 1/6 when hop1 wrong)
    hop2_a = [1] * 12 + [0] * 2 + [1] * 1 + [0] * 5
    # Model B: text-shortcut guesser (7/14 when hop1 right, 5/6 when hop1 wrong!)
    hop2_b = [1] * 7 + [0] * 7 + [1] * 5 + [0] * 1

    def retention(h1: list[int], h2: list[int]) -> dict[str, float]:
        n1 = sum(h1)
        both = sum(a and b for a, b in zip(h1, h2))
        shortcut = sum((not a) and b for a, b in zip(h1, h2))
        n0 = len(h1) - n1
        return {
            "hop1_acc": round(n1 / len(h1), 4),
            "hop2_marginal": round(sum(h2) / len(h2), 4),
            "cond_retention": round(both / n1, 4),
            "wrong_hop1_lucky_rate": round(shortcut / n0, 4),
        }

    ra = retention(hop1_ok, hop2_a)
    rb = retention(hop1_ok, hop2_b)

    _emit_trace(
        trace,
        lang,
        [
            ("真听音模型条件保持率 P(hop2|hop1)", "Grounded model P(hop2|hop1)", ra["cond_retention"], ""),
            ("捷径模型条件保持率 vs 错感知蒙对率", "Shortcut model P(hop2|hop1) vs lucky rate", (rb["cond_retention"], rb["wrong_hop1_lucky_rate"]), ""),
        ],
    )
    return {
        "grounded_model": ra,
        "shortcut_model": rb,
        "grounded_beats_shortcut_retention": ra["cond_retention"] > rb["cond_retention"],
        "shortcut_flagged": rb["wrong_hop1_lucky_rate"] > 0.5,
    }


def _run_v3_e15_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E15-09: Long-audio <think> chain length & acoustic evidence anchor coverage gate."""
    chains = [
        {"id": "c1", "think_tokens": 180, "audio_anchors": 3, "min_anchors": 2},
        {"id": "c2", "think_tokens": 620, "audio_anchors": 0, "min_anchors": 2},  # ungrounded long think
        {"id": "c3", "think_tokens": 240, "audio_anchors": 2, "min_anchors": 2},
    ]
    max_unanchored_tokens = 400
    passed = 0
    flagged: list[str] = []
    for c in chains:
        ok = (c["audio_anchors"] >= c["min_anchors"]) and (c["think_tokens"] <= max_unanchored_tokens)
        if ok:
            passed += 1
        else:
            flagged.append(str(c["id"]))

    _emit_trace(
        trace,
        lang,
        [
            ("通过声学锚点覆盖门禁条数", "Chains passing anchor-coverage gate", f"{passed}/{len(chains)}", ""),
            ("拦截无声学锚点长思考链", "Flagged ungrounded long-think chains", flagged, ""),
        ],
    )
    return {
        "total_chains": len(chains),
        "passed_count": passed,
        "flagged_ids": flagged,
        "ungrounded_chain_caught": "c2" in flagged,
    }


def _run_v3_e15_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E15-10: Symmetric RoPE long-CoT audio-attention dilution & periodic reinjection recovery."""
    demo = g22.run_demo()
    # Explicit monotone decay check across k=10 -> 100 -> 400
    sim = g22.simulate_rope_attention_dilution(cot_steps=(10, 100, 400))
    shares = [float(x) for x in sim["baseline_audio_share"]]
    reinject_400 = float(sim["reinject_plus_bias_audio_share"][-1])

    _emit_trace(
        trace,
        lang,
        [
            ("物理对称 RoPE 核对称误差 (= 0.0)", "Symmetric RoPE kernel symmetry error (= 0.0)", demo["rope_symmetry_error"], ""),
            ("基线音频注意力份额 (k=10 -> 100 -> 400)", "Baseline audio attention share (k=10->100->400)", [round(s, 4) for s in shares], ""),
            ("周期重注+偏置在 k=400 恢复份额", "Reinjection + bias share at k=400", round(reinject_400, 4), ""),
        ],
    )
    return {
        "rope_symmetry_error": float(demo["rope_symmetry_error"]),
        "baseline_share_k10": round(shares[0], 6),
        "baseline_share_k100": round(shares[1], 6),
        "baseline_share_k400": round(shares[2], 6),
        "strictly_monotone_dilution": shares[0] > shares[1] > shares[2],
        "reinject_plus_bias_share_k400": round(reinject_400, 6),
        "recovery_gain_k400": round(reinject_400 - shares[2], 6),
    }


def _run_v3_e15_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E15-11: Counterfactual audio-masking gate Delta_blind = P_orig - max(P_0, P_noise)."""
    threshold = 0.25
    cases = {
        "true_acoustic_reasoning": {"p_orig": 0.91, "p_zero": 0.28, "p_noise": 0.31},
        "text_blind_guesser": {"p_orig": 0.88, "p_zero": 0.84, "p_noise": 0.82},
        "borderline_sample": {"p_orig": 0.62, "p_zero": 0.40, "p_noise": 0.45},
    }
    audited: dict[str, dict[str, Any]] = {}
    for name, c in cases.items():
        delta = c["p_orig"] - max(c["p_zero"], c["p_noise"])
        audited[name] = {
            "delta_blind_prob": round(delta, 4),
            "passes_acoustic_gate": delta >= threshold,
        }

    _emit_trace(
        trace,
        lang,
        [
            ("真听音推理 Delta_blind (>= 0.25 放行)", "True acoustic reasoning Delta_blind (>= 0.25)", audited["true_acoustic_reasoning"]["delta_blind_prob"], ""),
            ("文本盲猜器 Delta_blind (< 0.25 拦截)", "Text blind guesser Delta_blind (< 0.25)", audited["text_blind_guesser"]["delta_blind_prob"], ""),
        ],
    )
    return {
        "gate_threshold": threshold,
        "cases": audited,
        "true_reasoning_passed": audited["true_acoustic_reasoning"]["passes_acoustic_gate"],
        "blind_guesser_rejected": not audited["text_blind_guesser"]["passes_acoustic_gate"],
    }


def _run_v3_e15_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E15-12: Crop-and-Zoom 12.5 Hz vs 100 Hz peak resolution & 5-frame merge 400 ms conservation."""
    demo = g22.run_demo()
    # Dynamic frame merge: 5 identical frames of 80 ms each -> 1 merged frame preserving exact 400 ms
    feats = np.ones((5, 4), dtype=np.float64)
    dts = np.full(5, 80.0, dtype=np.float64)
    merged = g22.dynamic_frame_merge(feats, dts, similarity_threshold=0.95)
    merged_count = int(len(merged["merged_dt"]))
    merged_total_ms = float(merged["total_duration_merged"])

    _emit_trace(
        trace,
        lang,
        [
            ("12.5 Hz 粗扫 vs 100 Hz 精扫分辨峰数", "12.5 Hz coarse vs 100 Hz fine resolved peaks", (demo["coarse_12p5hz_resolved_peaks"], demo["fine_100hz_resolved_peaks"]), ""),
            ("5 帧 80 ms 动态合并后帧数与总时长", "5x80 ms dynamic merge output frames & total ms", (merged_count, merged_total_ms), "ms"),
        ],
    )
    return {
        "coarse_12p5hz_resolved_peaks": int(demo["coarse_12p5hz_resolved_peaks"]),
        "fine_100hz_resolved_peaks": int(demo["fine_100hz_resolved_peaks"]),
        "zoom_resolves_double_transient": int(demo["fine_100hz_resolved_peaks"]) == 2 and int(demo["coarse_12p5hz_resolved_peaks"]) == 1,
        "merged_frame_count": merged_count,
        "merged_duration_ms": round(merged_total_ms, 6),
        "duration_conserved_400ms": abs(merged_total_ms - 400.0) < 1e-12,
    }


# ===========================================================================
# Ch16: Mechanistic Interpretability, AudioSAE & SARSteer SVD (7)
# ===========================================================================


def _run_v3_e16_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E16-05: Cross-modal attention head localization (Audio-Sink / Acoustic-Retrieval / Text-Prior)."""
    # Score matrix per head: (sink_score, retrieval_score, text_prior_score)
    heads = {
        "L02H01": (0.88, 0.08, 0.04),
        "L14H07": (0.10, 0.82, 0.08),
        "L22H03": (0.05, 0.12, 0.83),
        "L15H11": (0.12, 0.79, 0.09),
    }
    labels = ("audio_sink", "acoustic_retrieval", "text_prior")
    classified = {h: labels[int(np.argmax(scores))] for h, scores in heads.items()}
    retrieval_heads = sorted(h for h, role in classified.items() if role == "acoustic_retrieval")

    _emit_trace(
        trace,
        lang,
        [
            ("4 个典型跨模态注意力头分类结果", "Classification of 4 cross-modal heads", classified, ""),
            ("定位出的声学检索头集合", "Localized acoustic-retrieval heads", retrieval_heads, ""),
        ],
    )
    return {
        "head_classifications": classified,
        "acoustic_retrieval_heads": retrieval_heads,
        "retrieval_head_count": len(retrieval_heads),
    }


def _run_v3_e16_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E16-06: Causal activation patching normalized recovery score audit."""
    logit_clean = 4.2
    logit_corrupt = -1.8
    span = logit_clean - logit_corrupt  # 6.0
    layer_patched = {"L04": -1.2, "L14": 2.7, "L26": -0.9}
    recoveries = {k: round((v - logit_corrupt) / span, 4) for k, v in layer_patched.items()}
    causal_peak = max(recoveries, key=lambda k: recoveries[k])

    _emit_trace(
        trace,
        lang,
        [
            ("Clean - Corrupt 对数几率差", "Clean minus corrupt logit span", span, ""),
            ("各层激活修补归一化恢复率", "Per-layer normalized recovery rate", recoveries, ""),
            ("关键因果瓶颈层", "Peak causal bottleneck layer", causal_peak, ""),
        ],
    )
    return {
        "logit_span": span,
        "normalized_recoveries": recoveries,
        "causal_peak_layer": causal_peak,
        "peak_recovery_over_70pct": recoveries[causal_peak] >= 0.70,
    }


def _run_v3_e16_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E16-07: Multi-head ablation monotonicity & minimal sufficient head-set coverage."""
    # Cumulative drop in acoustic accuracy as top-k retrieval heads are ablated
    k_grid = (0, 1, 2, 4, 8)
    acc_after_ablation = (0.90, 0.78, 0.61, 0.42, 0.31)
    drops = [round(acc_after_ablation[0] - a, 4) for a in acc_after_ablation]
    target_drop = 0.40
    min_k = next(k for k, d in zip(k_grid, drops) if d >= target_drop)
    monotone = all(acc_after_ablation[i] >= acc_after_ablation[i + 1] for i in range(len(acc_after_ablation) - 1))

    _emit_trace(
        trace,
        lang,
        [
            ("消融 Top-k 头后准确率曲线", "Accuracy curve after ablating top-k heads", list(acc_after_ablation), ""),
            ("达到 40 pp 性能坍塌所需最小头数", "Min heads needed for >= 40 pp drop", min_k, "heads"),
        ],
    )
    return {
        "k_grid": list(k_grid),
        "acc_curve": list(acc_after_ablation),
        "acc_drops": drops,
        "monotone_degradation": monotone,
        "min_sufficient_heads_40pp": min_k,
    }


def _run_v3_e16_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E16-08: AudioSAE L1 shrinkage (10->9) vs Top-1 (10) vs JumpReLU (10) comparison."""
    x = np.array([10.0, 0.5, -2.0], dtype=np.float64)
    z_l1 = g23.audiosae_encode(x, mode="l1", lambda_l1=1.0)
    z_top1 = g23.audiosae_encode(x, mode="topk", top_k=1)
    z_jump = g23.audiosae_encode(x, mode="jumprelu", jump_threshold=1.0)

    _emit_trace(
        trace,
        lang,
        [
            ("L1 软阈值编码 (存在幅值收缩 10 -> 9)", "L1 soft-threshold encoding (shrinkage 10 -> 9)", z_l1.tolist(), ""),
            ("Top-1 编码 (无幅值收缩 = 10)", "Top-1 encoding (zero shrinkage = 10)", z_top1.tolist(), ""),
            ("JumpReLU 门限编码 (保幅 = 10)", "JumpReLU threshold encoding (unbiased = 10)", z_jump.tolist(), ""),
        ],
    )
    return {
        "sae_l1_top": float(z_l1[0]),
        "sae_top1_top": float(z_top1[0]),
        "sae_jumprelu_top": float(z_jump[0]),
        "l1_shrinkage_bias": float(z_top1[0] - z_l1[0]),
        "jumprelu_zero_shrinkage": float(z_jump[0]) == 10.0 and float(z_jump[1]) == 0.0,
    }


def _run_v3_e16_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E16-09: SARSteer SVD orthogonal projection ablation & zero benign activation drift."""
    demo = g23.run_demo()

    _emit_trace(
        trace,
        lang,
        [
            ("3D 锚点 [0.8, 0.6, 0] 正交投影 -> [0, 1, 0]", "3D anchor [0.8, 0.6, 0] orthogonal proj -> [0, 1, 0]", demo["sarsteer_3d_v_perp"], ""),
            ("高维正交误差 ||Q_safe^T v_perp||_inf", "High-dim ortho error ||Q_safe^T v_perp||_inf", demo["sarsteer_hd_ortho_inf_error"], ""),
            ("良性样本激活漂移上界 (< 1e-12)", "Benign activation drift bound (< 1e-12)", demo["sarsteer_hd_benign_drift_inf"], ""),
        ],
    )
    return {
        "sarsteer_3d_v_perp": [round(float(x), 12) for x in demo["sarsteer_3d_v_perp"]],
        "sarsteer_hd_rank": int(demo["sarsteer_hd_rank"]),
        "sarsteer_hd_ortho_inf_error": float(demo["sarsteer_hd_ortho_inf_error"]),
        "sarsteer_hd_benign_drift_inf": float(demo["sarsteer_hd_benign_drift_inf"]),
        "zero_benign_drift": float(demo["sarsteer_hd_benign_drift_inf"]) < 1e-12,
    }


def _run_v3_e16_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E16-10: Deep-layer U-shaped cross-modal alignment law & linear CKA valley localization."""
    # Construct deterministic U-shaped audio-text representation alignment across 7 layer checkpoints
    layers = (0, 4, 8, 12, 16, 20, 24)
    rng = np.random.default_rng(1610)
    base_txt = rng.normal(size=(24, 8))
    noise_bank = rng.normal(size=(24, 8))
    # Shallow (high audio-specific gap) -> mid (deepest alignment/semantic convergence) -> late (modality readout divergence)
    # Wait: U-shape in modality distance == inverted-U in CKA similarity, or U-shape in CKA divergence
    mix_noise = (1.20, 0.65, 0.30, 0.15, 0.35, 0.70, 1.15)

    def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
        xc = x - x.mean(axis=0, keepdims=True)
        yc = y - y.mean(axis=0, keepdims=True)
        hsic = float(np.sum((xc.T @ yc) ** 2))
        nx = float(np.linalg.norm(xc.T @ xc, ord="fro"))
        ny = float(np.linalg.norm(yc.T @ yc, ord="fro"))
        return hsic / (nx * ny)

    cka_curve = [round(linear_cka(base_txt, base_txt + s * noise_bank), 4) for s in mix_noise]
    distance_curve = [round(1.0 - c, 4) for c in cka_curve]
    valley_idx = int(np.argmin(distance_curve))
    valley_layer = layers[valley_idx]

    _emit_trace(
        trace,
        lang,
        [
            ("各层线性 CKA 跨模态相似度", "Per-layer linear CKA cross-modal similarity", cka_curve, ""),
            ("U 形模态距离 (1 - CKA) 最低谷层", "U-shaped modality distance (1 - CKA) valley layer", valley_layer, ""),
        ],
    )
    return {
        "layers": list(layers),
        "linear_cka_curve": cka_curve,
        "modality_distance_u_curve": distance_curve,
        "valley_layer": valley_layer,
        "is_u_shaped_valley_interior": 0 < valley_idx < len(layers) - 1,
    }


def _run_v3_e16_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E16-11: Sparse autoencoder STE gradient pass-through & single-feature causal steering."""
    # Verify JumpReLU forward gating with STE unit gradient on active feature + causal intervention delta
    x = np.array([2.0, -1.0, 0.5, 1.5], dtype=np.float64)
    w_dec = np.eye(4, dtype=np.float64)
    z = g23.audiosae_encode(x, mode="jumprelu", jump_threshold=1.0)
    # STE gradient for JumpReLU: 1 on active features (z > 0), 0 on inactive
    grad_out = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ste_grad_in = grad_out * (z > 0.0).astype(np.float64)

    x_steered = g23.audiosae_intervene(x, z, w_dec, feature_idx=0, gamma=1.5)
    # Residual-preserving suppression: x_tilde = x - gamma * z[0] * d_0 => delta = -1.5 * 2.0 = -3.0
    delta_f0 = float(x_steered[0] - x[0])
    other_max_delta = float(np.max(np.abs(x_steered[1:] - x[1:])))

    _emit_trace(
        trace,
        lang,
        [
            ("JumpReLU 稀疏激活向量 z", "JumpReLU sparse activation vector z", z.tolist(), ""),
            ("STE 激活通道回传梯度", "STE active-channel backprop gradient", ste_grad_in.tolist(), ""),
            ("特征 0 抑制干预 gamma=1.5 精准改变量 (= -3.0)", "Feature-0 suppression intervention gamma=1.5 exact delta (= -3.0)", round(delta_f0, 6), ""),
            ("非目标特征零串扰误差 (= 0.0)", "Off-target feature crosstalk error (= 0.0)", other_max_delta, ""),
        ],
    )
    return {
        "active_feature_count": int(np.sum(z > 0.0)),
        "ste_grad_in": ste_grad_in.tolist(),
        "steered_feature0_delta": round(delta_f0, 12),
        "off_target_max_delta": other_max_delta,
        "causal_intervention_localized": abs(delta_f0 - (-3.0)) < 1e-12 and other_max_delta == 0.0,
    }


# ===========================================================================
# ChapterCLI registry builder (38 specs)
# ===========================================================================


def build_cli() -> ChapterCLI:
    specs: tuple[ExerciseSpec, ...] = (
        # Ch10 (4): V3-E10-08..11
        ExerciseSpec(
            id="V3-E10-08",
            tier=1,
            title_zh="CQT 恒 Q 变换对数频率网格与半音分辨力校验",
            title_en="CQT Logarithmic Frequency Grid & Semitone Resolution Audit",
            equations=("Eq. 10-1",),
            epistemic="exact",
            fn=_run_v3_e10_08,
            summary_zh="核验 7 个八度 84 频点 CQT 相邻频率比恒为 2^(1/12) 及品质因数 Q。",
            summary_en="Verifies 7-octave 84-bin CQT constant semitone ratio 2^(1/12) and quality factor Q.",
            section="§10.1",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E10-09",
            tier=2,
            title_zh="LALM 通用音频理解五大感知盲区诊断清单",
            title_en="LALM Five General-Audio Perceptual Blind-Spot Diagnostic Checklist",
            equations=("Eq. 10-2",),
            epistemic="exact",
            fn=_run_v3_e10_09,
            summary_zh="对比五维探针音频准确率与先验基线，检出低于 10 pp 增益的感知盲区。",
            summary_en="Compares 5-axis audio accuracy against text-prior baselines to flag <10 pp perceptual blind spots.",
            section="§10.2",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E10-10",
            tier=2,
            title_zh="CLAP 均值池化时序倒序盲区证明与位置加权对比",
            title_en="CLAP Mean-Pooling Temporal-Reversal Blindness Proof",
            equations=("Eq. 10-3",),
            epistemic="exact",
            fn=_run_v3_e10_10,
            summary_zh="证明交换前后半段音频后均值池化余弦恒为 1.0，位置加权池化可打破置换不变性。",
            summary_en="Proves mean pooling yields exact 1.0 cosine under half-swap reversal while positional weighting separates order.",
            section="§10.3",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E10-11",
            tier=3,
            title_zh="弱监督 SED 四种时序池化算子对比 (Mean / Linear-Softmax / Exp / Max)",
            title_en="Weakly-Supervised SED Four Temporal Pooling Operators Comparison",
            equations=("Eq. 10-4",),
            epistemic="exact",
            fn=_run_v3_e10_11,
            summary_zh="在 10 帧仅 1 帧 0.9 场景下验算 Mean=0.18、Linear-Softmax=0.50、Max=0.90 排序。",
            summary_en="Computes Mean=0.18, Linear-Softmax=0.50, Exp-Softmax, and Max=0.90 on a 1-of-10 active-frame clip.",
            section="§10.4",
            kernel="vol2_v3_exercises",
        ),
        # Ch11 (5): V3-E11-06..10
        ExerciseSpec(
            id="V3-E11-06",
            tier=1,
            title_zh="SD-Eval 四维副语言纯文本转写信息损毁校验",
            title_en="SD-Eval Four-Dimension Paralinguistic Text-Only Destruction Audit",
            equations=("Eq. 11-1",),
            epistemic="exact",
            fn=_run_v3_e11_06,
            summary_zh="量化情感/口音/年龄/环境四维在纯文本转写后的信息留存与 >90% 损毁。",
            summary_en="Quantifies text-only retention and >90% information destruction across emotion, accent, age, and environment.",
            section="§11.1",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E11-07",
            tier=2,
            title_zh="VERA 语音税与韵律消歧音频红利分解校验",
            title_en="VERA Voice-Tax vs Prosody-Disambiguation Advantage Decomposition",
            equations=("Eq. 11-2",),
            epistemic="exact",
            fn=_run_v3_e11_07,
            summary_zh="区分认知推理语音税（正损失）与韵律消歧音频红利（音频胜文本）。",
            summary_en="Separates cognitive voice tax (drop vs text) from prosodic disambiguation advantage (audio beats text).",
            section="§11.2",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E11-08",
            tier=2,
            title_zh="数据处理不等式 DPI 反讽信息损失闭式计算 (81.13%)",
            title_en="Data Processing Inequality (DPI) Irony Information Loss (81.13%)",
            equations=("Eq. 11-3",),
            epistemic="exact",
            fn=_run_v3_e11_08,
            summary_zh="在反讽率 p=0.25 下精确计算 I(Y;T)=0.18872 bit，信息损失 81.13%。",
            summary_en="Computes exact I(Y;T)=0.18872 bits at p_irony=0.25, proving 81.13% information loss.",
            section="§11.3",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E11-09",
            tier=3,
            title_zh="说话人基频 f0 跨性别 z-norm 归一化消偏验证",
            title_en="Cross-Speaker f0 z-Normalization Physiological Bias Removal",
            equations=("Eq. 11-4",),
            epistemic="exact",
            fn=_run_v3_e11_09,
            summary_zh="验证男/女声 100 Hz 生理基频偏移经说话人 z-norm 后零误差对齐。",
            summary_en="Verifies exact zero-error alignment after speaker-level z-norm removes a 100 Hz physiological f0 offset.",
            section="§11.4",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E11-10",
            tier=3,
            title_zh="ASA 四轨解耦表征正交性与情感-说话人串扰检定",
            title_en="Four-Track ASA Disentangled Orthogonality & Crosstalk Audit",
            equations=("Eq. 11-5",),
            epistemic="exact",
            fn=_run_v3_e11_10,
            summary_zh="检验内容/说话人/情感/环境四轨理想零串扰与情感-说话人泄露警报。",
            summary_en="Audits zero crosstalk on ideal 4-track orthonormal ASA representations and flags emotion-speaker leakage.",
            section="§11.5",
            kernel="vol2_v3_exercises",
        ),
        # Ch12 (4): V3-E12-09..12
        ExerciseSpec(
            id="V3-E12-09",
            tier=2,
            title_zh="BBPE 多模态词表偏移拼接与分域输出掩码",
            title_en="BBPE Multimodal Vocab Offset & Domain-Masked Softmax",
            equations=("Eq. 12-1", "Eq. 12-2"),
            epistemic="exact",
            fn=_run_v3_e12_09,
            summary_zh="核验 151,936 + 3*2,048 + 42 = 158,122 双向编解码及非活跃域 Softmax 精确 0.0。",
            summary_en="Verifies 151,936 + 3*2,048 + 42 = 158,122 roundtrip and exact 0.0 inactive-domain Softmax probability.",
            section="§12.1",
            kernel="codes/kernels/g18_bbpe_vocab_offset.py",
        ),
        ExerciseSpec(
            id="V3-E12-10",
            tier=3,
            title_zh="交错 3D TMRoPE 波长刻度 (6.40 s vs 112.52 h) 与多轮单射推进",
            title_en="Interleaved 3D TMRoPE Wavelengths (6.40 s vs 112.52 h) & Multi-Turn IDs",
            equations=("Eq. 12-3", "Eq. 12-4"),
            epistemic="exact",
            fn=_run_v3_e12_10,
            summary_zh="对比 B=1e6 下连续分块 6.40 s 与交错 112.52 h 波长上限及多轮 1+max(t,h,w) 推进。",
            summary_en="Contrasts contiguous 6.40 s vs interleaved 112.52 h max wavelength at B=1e6 and checks multi-turn 1+max(t,h,w).",
            section="§12.2",
            kernel="codes/kernels/g19_tmrope_3d_interleaved.py",
        ),
        ExerciseSpec(
            id="V3-E12-11",
            tier=3,
            title_zh="Gated DeltaNet 定向擦写与 WY 块并行精确等价",
            title_en="Gated DeltaNet Targeted Erasure & Chunkwise WY Parity",
            equations=("Eq. 12-5", "Eq. 12-6"),
            epistemic="exact",
            fn=_run_v3_e12_11,
            summary_zh="验证手算 S1=[12.4, 3.2]、验读 S1·k=10.0 及 WY 块并行与串行误差 < 1e-12。",
            summary_en="Verifies S1=[12.4, 3.2], readout S1·k=10.0, and chunkwise WY vs recurrent error < 1e-12.",
            section="§12.3",
            kernel="codes/kernels/g21_gated_deltanet_wy.py",
        ),
        ExerciseSpec(
            id="V3-E12-12",
            tier=3,
            title_zh="稀疏 MoE 跨模态负载均衡双病灶 (全局 1.026 掩盖文本 3.60)",
            title_en="Sparse MoE Modality-Balance Masking (Global 1.026 vs Text 3.60)",
            equations=("Eq. 12-7",),
            epistemic="exact",
            fn=_run_v3_e12_12,
            summary_zh="实证 90 视觉均衡 + 10 文本全塌专家 0 下全局损失 1.026 掩盖文本子项 3.60。",
            summary_en="Demonstrates global loss 1.026 masking text-only collapse loss 3.60 under a 90/10 vision-text mix.",
            section="§12.4",
            kernel="codes/kernels/g20_moe_modality_balance.py",
        ),
        # Ch13 (6): V3-E13-06..11
        ExerciseSpec(
            id="V3-E13-06",
            tier=1,
            title_zh="Qwen3-Omni vs Qwen2.5-Omni 仓内配置代际 Diff",
            title_en="Qwen3-Omni vs Qwen2.5-Omni Repo Config Generational Diff",
            equations=("Eq. 13-1",),
            epistemic="exact",
            fn=_run_v3_e13_06,
            summary_zh="解析双代配置，核验 mrope_section [16,24,24]->[24,20,20]、interleaved、MoE 128/8 与 AuT n_window。",
            summary_en="Diffs both configs verifying mrope_section [16,24,24]->[24,20,20], interleaved flag, 128/8 MoE, and AuT n_window.",
            section="§13.1",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E13-07",
            tier=2,
            title_zh="Audio Flamingo 3 vs Qwen2-Audio-7B 仓内配置音频塔桥接 Diff",
            title_en="Audio Flamingo 3 vs Qwen2-Audio-7B Repo Config Bridge Diff",
            equations=("Eq. 13-2",),
            epistemic="exact",
            fn=_run_v3_e13_07,
            summary_zh="核对两款 7B 音频大模型 1280->3584 桥接维度一致与词表规格差异。",
            summary_en="Checks shared 1280->3584 audio-to-LLM bridge dimensions and vocabulary differences across both configs.",
            section="§13.2",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E13-08",
            tier=2,
            title_zh="MiMo-Audio-7B 仓内配置 group_size=4 分组聚合核验",
            title_en="MiMo-Audio-7B Repo Config group_size=4 Aggregation Audit",
            equations=("Eq. 13-3",),
            epistemic="exact",
            fn=_run_v3_e13_08,
            summary_zh="解析 15_mimo_audio_7b_config.json，核验 group_size=4 将 25 Hz 码本压缩至 6.25 Hz。",
            summary_en="Parses 15_mimo_audio_7b_config.json confirming group_size=4 compresses 25 Hz tokens to 6.25 Hz.",
            section="§13.3",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E13-09",
            tier=2,
            title_zh="Step-Audio-2-Mini / Kimi-Audio-7B / Fun-Audio-Chat-8B 三配置对照",
            title_en="Step-Audio-2-Mini / Kimi-Audio-7B / Fun-Audio-Chat-8B Config Diff",
            equations=("Eq. 13-4",),
            epistemic="exact",
            fn=_run_v3_e13_09,
            summary_zh="横向核验三份仓内标本的词表规模、Kimi 音频输出词表与 262K 语境窗扩展比。",
            summary_en="Compares vocab sizes, Kimi audio output vocab (16,896), and 16x context window expansion across 3 configs.",
            section="§13.4",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E13-10",
            tier=3,
            title_zh="masked_scatter 音频槽位替换恒等与 4 阶段多轮 KV 长度账单",
            title_en="masked_scatter Slot Identity & 4-Stage Multi-Turn KV Ledger",
            equations=("Eq. 13-5",),
            epistemic="exact",
            fn=_run_v3_e13_10,
            summary_zh="验证音频槽位替换零误差、文本槽位零篡改及多轮 KV 13->19->24->32 精确累加。",
            summary_en="Verifies exact masked_scatter audio copy, zero text corruption, and 13->19->24->32 cumulative KV length.",
            section="§13.5",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E13-11",
            tier=4,
            title_zh="Spatial AuT FOA 4 通道早期融合与 3D 位置编码占用算账",
            title_en="Spatial AuT FOA 4-Channel Early Fusion & 3D Position Budget",
            equations=("Eq. 13-6",),
            epistemic="exact",
            fn=_run_v3_e13_11,
            summary_zh="量化 FOA 4 通道早期融合相对朴素拼接的 4x 序列压缩与 TMRoPE 跨轮衔接。",
            summary_en="Quantifies 4x sequence compression from early FOA 4-channel fusion and checks multi-turn TMRoPE start ID.",
            section="§13.6",
            kernel="codes/kernels/g19_tmrope_3d_interleaved.py",
        ),
        # Ch14 (6): V3-E14-06..11
        ExerciseSpec(
            id="V3-E14-06",
            tier=1,
            title_zh="MiniCPM-o 4.5 仓内配置流式切片与音频池化核验",
            title_en="MiniCPM-o 4.5 Repo Config Streaming Chunk & Pool-Step Audit",
            equations=("Eq. 14-1",),
            epistemic="exact",
            fn=_run_v3_e14_06,
            summary_zh="解析 05_minicpm_o_4_5_config.json，核验 1.0 s 切片、pool_step=5 与 10 tok/s 速率。",
            summary_en="Parses 05_minicpm_o_4_5_config.json confirming 1.0 s chunk, pool_step=5, and 10 tok/s output rate.",
            section="§14.1",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E14-07",
            tier=1,
            title_zh="Phi-4-Multimodal 仓内配置大词表端侧显存账单",
            title_en="Phi-4-Multimodal Repo Config Embedding Footprint Ledger",
            equations=("Eq. 14-2",),
            epistemic="exact",
            fn=_run_v3_e14_07,
            summary_zh="解析 06_phi4_multimodal_config.json，核算 200,064 x 3,072 词嵌入参数量与 BF16 显存。",
            summary_en="Parses 06_phi4_multimodal_config.json computing 200,064 x 3,072 embedding params and BF16 memory.",
            section="§14.2",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E14-08",
            tier=2,
            title_zh="Voxtral-Mini 3B 离线版 vs 4B 实时版仓内配置 Diff",
            title_en="Voxtral-Mini 3B Offline vs 4B Realtime Repo Config Diff",
            equations=("Eq. 14-3",),
            epistemic="exact",
            fn=_run_v3_e14_08,
            summary_zh="对比 07 与 18 号配置，核验文本层数、音频头数与实时延迟字段差异。",
            summary_en="Diffs specimens 07 and 18 verifying text layers, audio heads, and realtime delay-token parameter.",
            section="§14.3",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E14-09",
            tier=2,
            title_zh="端侧 3B/4B/8B INT4 vs BF16 显存占用与带宽解码天花板",
            title_en="Edge 3B/4B/8B INT4 vs BF16 Footprint & Bandwidth Decode Ceiling",
            equations=("Eq. 14-4",),
            epistemic="exact",
            fn=_run_v3_e14_09,
            summary_zh="核算 100 GB/s 端侧内存带宽下 3B/4B/8B 模型 INT4 体积与理论 tok/s 上限。",
            summary_en="Computes INT4/BF16 weight footprints and 100 GB/s memory-bandwidth decode ceilings for 3B/4B/8B edge models.",
            section="§14.4",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E14-10",
            tier=3,
            title_zh="MoLoRA 模态隔离低秩适配器零文本漂移验证",
            title_en="MoLoRA Modality-Isolated Adapter Zero Text-Drift Verification",
            equations=("Eq. 14-5",),
            epistemic="exact",
            fn=_run_v3_e14_10,
            summary_zh="验证文本路由完全屏蔽音频 LoRA 实现精确 0.0 漂移，同时音频分支正常激活。",
            summary_en="Verifies exact 0.0 text-branch drift when audio LoRA is gated out while audio branch adapts normally.",
            section="§14.5",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E14-11",
            tier=4,
            title_zh="head_dim=128 GQA 解耦 KV 算账 (10 min 纯音频 703.125 MiB vs 视频 28.81 GiB)",
            title_en="Decoupled head_dim=128 GQA KV Ledger (703.125 MiB Audio vs 28.81 GiB +Video)",
            equations=("Eq. 14-6",),
            epistemic="exact",
            fn=_run_v3_e14_11,
            summary_zh="精确复现 10 min 纯音频 KV=703.125 MiB，叠加 2 fps 视频膨胀至 ~28.81 GiB。",
            summary_en="Reproduces exact 703.125 MiB 10-min audio KV cache and ~28.81 GiB expansion with 2 fps video overlay.",
            section="§14.6",
            kernel="vol2_v3_exercises",
        ),
        # Ch15 (6): V3-E15-07..12
        ExerciseSpec(
            id="V3-E15-07",
            tier=1,
            title_zh="小时级长音频三层分层记忆 Token 预算守恒校验",
            title_en="Hour-Long Three-Tier Audio Memory Token-Budget Conservation",
            equations=("Eq. 15-1",),
            epistemic="exact",
            fn=_run_v3_e15_07,
            summary_zh="将 1 小时 45,000 原始音频 token 压缩至三层记忆预算并校验适配 8K 上下文。",
            summary_en="Compresses 45,000 1-hour audio tokens into 3-tier memory and verifies fit within an 8K context budget.",
            section="§15.1",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E15-08",
            tier=2,
            title_zh="SAKURA 多跳推理条件保持率与捷径蒙对率校验",
            title_en="SAKURA Multi-Hop Conditional Retention vs Shortcut-Guess Audit",
            equations=("Eq. 15-2",),
            epistemic="exact",
            fn=_run_v3_e15_08,
            summary_zh="对比真听音推理与文本捷径模型在 P(hop2|hop1) 与错感知蒙对率上的分歧。",
            summary_en="Contrasts grounded reasoning vs text-shortcut models on P(hop2|hop1) and wrong-hop1 lucky accuracy.",
            section="§15.2",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E15-09",
            tier=2,
            title_zh="长音频 <think> 推理链长度与声学锚点覆盖率门禁",
            title_en="Long-Audio <think> Chain Length & Acoustic Anchor Coverage Gate",
            equations=("Eq. 15-3",),
            epistemic="exact",
            fn=_run_v3_e15_09,
            summary_zh="拦截超长且零声学锚点的空转思考链，仅放行具备足够证据锚点的推理链。",
            summary_en="Flags overly long zero-anchor reasoning chains while passing acoustically anchored chains.",
            section="§15.3",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E15-10",
            tier=3,
            title_zh="物理对称 RoPE 长思考注意力稀释与周期重注恢复",
            title_en="Symmetric RoPE Long-CoT Dilution & Periodic Reinjection Recovery",
            equations=("Eq. 15-4", "Eq. 15-5"),
            epistemic="exact",
            fn=_run_v3_e15_10,
            summary_zh="验证 RoPE 核精确对称、k=10->100->400 单调衰减与周期重注+偏置显著恢复。",
            summary_en="Verifies symmetric RoPE kernel, monotone dilution from k=10 to 400, and recovery via periodic reinjection.",
            section="§15.4",
            kernel="codes/kernels/g22_rope_decay_reinject.py",
        ),
        ExerciseSpec(
            id="V3-E15-11",
            tier=3,
            title_zh="反事实遮音筛选门禁 Delta_blind >= 0.25 判定",
            title_en="Counterfactual Audio-Masking Gate (Delta_blind >= 0.25)",
            equations=("Eq. 15-6",),
            epistemic="exact",
            fn=_run_v3_e15_11,
            summary_zh="计算 P_orig - max(P_0, P_noise)，放行真听音推理并拦截文本盲猜器。",
            summary_en="Computes P_orig - max(P_0, P_noise) to pass grounded acoustic reasoning and reject blind text guessing.",
            section="§15.5",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E15-12",
            tier=4,
            title_zh="局部回听工具 (12.5 vs 100 Hz) 与 5 帧合并 400 ms 时长守恒",
            title_en="Crop-and-Zoom (12.5 vs 100 Hz) & 5-Frame Merge 400 ms Conservation",
            equations=("Eq. 15-7",),
            epistemic="exact",
            fn=_run_v3_e15_12,
            summary_zh="验证 100 Hz 精扫分辨双瞬态峰及 5 帧 80 ms 合并后精确保留 400 ms 时长账本。",
            summary_en="Verifies 100 Hz zoom resolves dual transient peaks and 5x80 ms dynamic merge conserves exact 400 ms duration.",
            section="§15.6",
            kernel="codes/kernels/g22_rope_decay_reinject.py",
        ),
        # Ch16 (7): V3-E16-05..11
        ExerciseSpec(
            id="V3-E16-05",
            tier=1,
            title_zh="跨模态注意力头定位 (Audio-Sink / Acoustic-Retrieval / Text-Prior)",
            title_en="Cross-Modal Attention Head Localization Audit",
            equations=("Eq. 16-1",),
            epistemic="exact",
            fn=_run_v3_e16_05,
            summary_zh="依据三类探针得分矩阵对跨模态头做确定性分类并提取声学检索头集合。",
            summary_en="Deterministically classifies cross-modal attention heads and extracts the acoustic-retrieval head set.",
            section="§16.1",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E16-06",
            tier=2,
            title_zh="因果激活修补归一化恢复率与瓶颈层定位",
            title_en="Causal Activation Patching Normalized Recovery & Bottleneck Layer",
            equations=("Eq. 16-2",),
            epistemic="exact",
            fn=_run_v3_e16_06,
            summary_zh="计算各层修补归一化恢复率 (score_patched - score_corrupt)/span，定位核心瓶颈层。",
            summary_en="Computes normalized activation-patching recovery per layer to identify the causal bottleneck layer.",
            section="§16.2",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E16-07",
            tier=2,
            title_zh="多头消融敏感度单调性与最小充分头集校验",
            title_en="Multi-Head Ablation Monotonicity & Minimal Sufficient Set Audit",
            equations=("Eq. 16-3",),
            epistemic="exact",
            fn=_run_v3_e16_07,
            summary_zh="检验 Top-k 声学检索头消融曲线单调退化，求得触发 40 pp 坍塌的最小头数。",
            summary_en="Checks monotone accuracy drop under top-k head ablation and finds minimal heads causing >= 40 pp collapse.",
            section="§16.3",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E16-08",
            tier=3,
            title_zh="AudioSAE 三种稀疏激活对比 (L1 收缩 vs Top-1 vs JumpReLU)",
            title_en="AudioSAE Sparse Coding Contrast (L1 Shrinkage vs Top-1 vs JumpReLU)",
            equations=("Eq. 16-4",),
            epistemic="exact",
            fn=_run_v3_e16_08,
            summary_zh="复现 L1 软阈值 10->9 幅值收缩偏差，验证 Top-1 与 JumpReLU 保持无偏幅值 10。",
            summary_en="Reproduces L1 shrinkage bias (10->9) and verifies unbiased magnitude 10 for Top-1 and JumpReLU.",
            section="§16.4",
            kernel="codes/kernels/g23_audiosae_sarsteer_svd.py",
        ),
        ExerciseSpec(
            id="V3-E16-09",
            tier=3,
            title_zh="SARSteer SVD 正交投影消融与零良性漂移验证",
            title_en="SARSteer SVD Orthogonal Ablation & Zero Benign Drift Audit",
            equations=("Eq. 16-5", "Eq. 16-6"),
            epistemic="exact",
            fn=_run_v3_e16_09,
            summary_zh="复现 3D [0.8,0.6,0]->[0,1,0] 及高维正交误差 <1e-12、良性样本漂移 <1e-12。",
            summary_en="Reproduces 3D [0.8,0.6,0]->[0,1,0] projection and high-dim orthogonality / benign drift < 1e-12.",
            section="§16.5",
            kernel="codes/kernels/g23_audiosae_sarsteer_svd.py",
        ),
        ExerciseSpec(
            id="V3-E16-10",
            tier=3,
            title_zh="深层 U 形跨模态对齐律与线性 CKA 低谷层定位",
            title_en="Deep-Layer U-Shaped Cross-Modal Alignment & Linear CKA Valley",
            equations=("Eq. 16-7",),
            epistemic="mechanistic_toy",
            fn=_run_v3_e16_10,
            summary_zh="计算 7 个层检点的线性 CKA 跨模态距离 (1-CKA)，定位中间语义汇聚低谷层。",
            summary_en="Computes linear CKA modality distance (1-CKA) across 7 layer checkpoints to locate the interior convergence valley.",
            section="§16.6",
            kernel="vol2_v3_exercises",
        ),
        ExerciseSpec(
            id="V3-E16-11",
            tier=4,
            title_zh="稀疏自编码器 STE 梯度直通与单特征局部因果干预",
            title_en="Sparse Autoencoder STE Backprop & Localized Single-Feature Steering",
            equations=("Eq. 16-8",),
            epistemic="exact",
            fn=_run_v3_e16_11,
            summary_zh="验证 JumpReLU 激活通道 STE 梯度回传与特征 0 抑制干预 (gamma=1.5, z[0]=2.0 -> delta=-3.0) 零非目标串扰。",
            summary_en="Verifies JumpReLU STE active-channel gradients and feature-0 suppression intervention (gamma=1.5, z[0]=2.0 -> delta=-3.0) with zero off-target crosstalk.",
            section="§16.7",
            kernel="codes/kernels/g23_audiosae_sarsteer_svd.py",
        ),
    )
    return ChapterCLI(
        chapter_id="vol2_v3",
        title_zh="第二卷 v3.0 隔离高速习题集（Ch10–Ch16，38 题）",
        title_en="Volume 2 v3.0 Isolated Fast Exercise Suite (Ch10-Ch16, 38 Exercises)",
        specs=specs,
    )


CLI = build_cli()

if __name__ == "__main__":
    CLI.run()
