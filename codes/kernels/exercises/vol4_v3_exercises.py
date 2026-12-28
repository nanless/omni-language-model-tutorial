"""Vol.4 v3.0 isolated pure-NumPy exercise suite (25 exercises: Ch23..Ch28).

Covers 16 core kernel exercises (G33..G37 + Ch25/26/27 analytics) and 9 lightweight
deterministic verification exercises for pretraining packing, MoLoRA SFT, RLVR
optimizers, audio-grounded RL, adversarial safety, and spoof/regulation compliance.

Run from repository root:
    .venv/bin/python -m codes.kernels.exercises.vol4_v3_exercises --list
    .venv/bin/python -m codes.kernels.exercises.vol4_v3_exercises --exercise V3-E23-09 --trace
    .venv/bin/python -m codes.kernels.exercises.vol4_v3_exercises --json --lang en
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.kernels import g23_audiosae_sarsteer_svd as g23
from codes.kernels.g33_varlen_packing_tmrope_reset import (
    build_cu_seqlens_mask,
    packed_vs_unpacked_attention,
    reset_tmrope_positions,
)
from codes.kernels.g34_lora_molora_routing import (
    masked_ce_loss_grad,
    molora_forward_backward,
    offline_preference_losses,
)
from codes.kernels.g35_six_rlvr_kl_k3 import (
    kl_k3_grad_check,
    rlvr_optimizer_step,
    sapo_weight_and_grad,
)
from codes.kernels.g36_mgrd_duplexpo_counterfactual import (
    compute_atar_metrics,
    duplexpo_window_grad_mask,
    mgrd_counterfactual_gate,
)
from codes.kernels.g37_min_tdcf_mcadams_watermark import (
    compute_cllr,
    compute_min_tdcf,
    embed_extract_watermark_ber,
    mcadams_pole_warp,
)

ROOT = Path(__file__).resolve().parents[3]
_SPECIMEN_DIR = ROOT / "assets" / "annotations" / "specimens"
_CACHE: dict[str, Any] = {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    key = f"jsonl:{path.as_posix()}"
    if key not in _CACHE:
        _CACHE[key] = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return _CACHE[key]


def _load_json(path: Path) -> dict[str, Any]:
    key = f"json:{path.as_posix()}"
    if key not in _CACHE:
        _CACHE[key] = json.loads(path.read_text(encoding="utf-8"))
    return _CACHE[key]


# ---------------------------------------------------------------------------
# Ch23 (3 exercises): V3-E23-09 .. V3-E23-11
# ---------------------------------------------------------------------------


def _run_v3_e23_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E23-09 (G33): Varlen cu_seqlens block-diagonal mask & packed vs unpacked parity."""
    rng = np.random.default_rng(20262309)
    d_head = 12
    q1, k1, v1 = (rng.standard_normal((4, d_head)) for _ in range(3))
    q2, k2, v2 = (rng.standard_normal((6, d_head)) for _ in range(3))
    mods1 = ["video"] * 4
    mods2 = ["audio", "audio", "video", "video", "video", "video"]

    res = packed_vs_unpacked_attention(
        [q1, q2], [k1, k2], [v1, v2], modality_lists=[mods1, mods2], grid_hw=(2, 2), use_tmrope=True
    )
    # Independent closed-form pair counts for L1=4, L2=6:
    # valid = 4*5/2 + 6*7/2 = 10 + 21 = 31; global = 10*11/2 = 55; leaked = 4*6 = 24.
    mask_3 = build_cu_seqlens_mask([0, 3, 5, 9], causal=True)
    valid_3 = int(np.sum(mask_3))  # 6 + 3 + 10 = 19

    if trace:
        if lang == "en":
            print(format_trace_step(1, "cu_seqlens=[0,4,10] valid vs leaked pairs", f"{res['valid_pairs']} valid, {res['leaked_pairs']} leaked prevented"))
            print(format_trace_step(2, "Packed vs unpacked max abs diff", float(res["max_abs_diff"])))
            print(format_trace_step(3, "Buggy unmasked packing drift", float(res["buggy_max_abs_diff"])))
        else:
            print(format_trace_step(1, "cu_seqlens=[0,4,10] 合法与拦截跨样本对数", f"合法={res['valid_pairs']}, 拦截泄漏={res['leaked_pairs']}"))
            print(format_trace_step(2, "打包前向与逐样本前向最大误差", float(res["max_abs_diff"])))
            print(format_trace_step(3, "漏设掩码跨样本污染漂移", float(res["buggy_max_abs_diff"])))

    return {
        "cu_seqlens": [0, 4, 10],
        "valid_pairs": int(res["valid_pairs"]),
        "global_causal_pairs": int(res["global_causal_pairs"]),
        "leaked_pairs_prevented": int(res["leaked_pairs"]),
        "packed_unpacked_max_diff": float(res["max_abs_diff"]),
        "buggy_no_reset_max_diff": float(res["buggy_max_abs_diff"]),
        "three_sample_valid_pairs": valid_3,
        "equivalence_passed": bool(float(res["max_abs_diff"]) < 1e-12),
    }


def _run_v3_e23_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E23-10 (G33): 3D TMRoPE boundary reset, replay forgetting ODE & synthetic separability."""
    mods = ["video", "video", "video", "video", "audio", "audio", "video", "video", "video", "video"]
    pos_reset = reset_tmrope_positions([0, 4, 10], mods, grid_hw=(2, 2))
    pos_no_reset = reset_tmrope_positions([0, 10], mods, grid_hw=(2, 2))

    # Linear forgetting ODE steady state: dDelta/dt = eta_a*(1-rho) - eta_t*rho*Delta = 0
    eta_a, eta_t = 0.2, 0.4
    drift_rho50 = (eta_a / eta_t) * (1.0 - 0.5) / 0.5  # exact 0.5
    drift_rho20 = (eta_a / eta_t) * (1.0 - 0.2) / 0.2  # exact 2.0

    # Synthetic vs real acoustic-artifact separability check (deterministic ROC-AUC)
    real_scores = np.array([0.12, 0.18, 0.25, 0.31, 0.40], dtype=np.float64)
    synth_scores = np.array([0.72, 0.78, 0.85, 0.91, 0.96], dtype=np.float64)
    wins = float(np.sum(synth_scores[:, None] > real_scores[None, :]))
    ties = float(np.sum(synth_scores[:, None] == real_scores[None, :]))
    sep_auc = (wins + 0.5 * ties) / float(real_scores.size * synth_scores.size)
    shortcut_alarm = bool(sep_auc > 0.85)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Sample-2 start TMRoPE (reset vs unreset)", f"{pos_reset[4].tolist()} vs {pos_no_reset[4].tolist()}"))
            print(format_trace_step(2, "Replay ODE steady-state drift (rho=0.5 vs 0.2)", f"{drift_rho50:.4f} vs {drift_rho20:.4f}"))
            print(format_trace_step(3, "Real-vs-synthetic separability AUC", f"{sep_auc:.4f} (alarm={shortcut_alarm})"))
        else:
            print(format_trace_step(1, "样本 2 起始 3D TMRoPE（归零 vs 漂移）", f"{pos_reset[4].tolist()} vs {pos_no_reset[4].tolist()}"))
            print(format_trace_step(2, "文本回放遗忘稳态漂移（rho=0.5 vs 0.2）", f"{drift_rho50:.4f} vs {drift_rho20:.4f}"))
            print(format_trace_step(3, "真伪合成样本可分性 AUC", f"{sep_auc:.4f}（捷径告警={shortcut_alarm}）"))

    return {
        "sample2_reset_pos": pos_reset[4].tolist(),
        "sample2_no_reset_pos": pos_no_reset[4].tolist(),
        "reset_exact_zero": bool(np.all(pos_reset[4] == 0)),
        "drift_rho_50pct": round(drift_rho50, 6),
        "drift_rho_20pct": round(drift_rho20, 6),
        "drift_reduction_factor": round(drift_rho20 / drift_rho50, 6),
        "real_vs_synth_auc": round(sep_auc, 6),
        "synthetic_shortcut_alarm": shortcut_alarm,
    }


def _run_v3_e23_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E23-11 (Light check): Dual-track pretraining cleaning & WDS packing audit on SPEC-10."""
    rows = _load_jsonl(_SPECIMEN_DIR / "10_wds_megatron_interleaved.jsonl")
    docs = rows[:-1]
    pack = rows[-1]

    audio_docs = [d for d in docs if "audio" in d["modalities"]]
    rate_matches = [
        int(round(d["duration_s"] * d["token_frame_rate_hz"])) == int(d["audio_placeholder_tokens"])
        for d in audio_docs
    ]
    music_exempt_count = sum(1 for d in audio_docs if d.get("snr_bucket") == "music_exempt" and d["sample_rate"] >= 24000)
    overlap_preserved = [
        d for d in audio_docs if 0.10 <= float(d.get("overlap_ratio", 0.0)) <= 0.45
    ]
    text_replay_docs = sum(1 for d in docs if d["modalities"] == ["text"])
    expected_cu = [0]
    for length in pack["doc_lengths"]:
        expected_cu.append(expected_cu[-1] + int(length))
    cu_ok = pack["cu_seqlens"] == expected_cu
    naive_waste_pct = round(
        100.0 * (pack["naive_padded_tokens_for_4_docs"] - expected_cu[-1]) / pack["naive_padded_tokens_for_4_docs"],
        2,
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-10 audio docs rate identity (dur*12.5==tok)", all(rate_matches)))
            print(format_trace_step(2, "Music 24kHz DNSMOS-exempt & overlap-preserved", f"music={music_exempt_count}, overlap={len(overlap_preserved)}"))
            print(format_trace_step(3, "Megatron cu_seqlens & padding waste saved", f"cu_ok={cu_ok}, waste_saved={naive_waste_pct}%"))
        else:
            print(format_trace_step(1, "SPEC-10 音频占位符计数恒等（时长*12.5Hz）", all(rate_matches)))
            print(format_trace_step(2, "音乐 24kHz 豁免与重叠保留条数", f"音乐豁免={music_exempt_count}, 重叠保留={len(overlap_preserved)}"))
            print(format_trace_step(3, "Megatron 打包 cu_seqlens 与节省填充浪费", f"校验={cu_ok}, 省填充={naive_waste_pct}%"))

    return {
        "total_docs": len(docs),
        "audio_docs": len(audio_docs),
        "text_replay_docs": text_replay_docs,
        "all_frame_rate_identities_ok": all(rate_matches),
        "music_24khz_exempt_count": music_exempt_count,
        "overlap_track_t_preserved_count": len(overlap_preserved),
        "cu_seqlens_verified": cu_ok,
        "reset_flags_both_true": bool(pack["reset_attention_mask"] and pack["reset_position_ids"]),
        "naive_padding_waste_pct": naive_waste_pct,
    }


# ---------------------------------------------------------------------------
# Ch24 (3 exercises): V3-E24-09 .. V3-E24-11
# ---------------------------------------------------------------------------


def _run_v3_e24_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E24-09 (G34): MoLoRA asymmetric zero-init ice-breaking & exact 0% pure-text drift."""
    W0 = np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float64)
    A0 = np.array([[1.0, 0.0]], dtype=np.float64)  # r=1, d=2
    B0 = np.zeros((2, 1), dtype=np.float64)
    # Token 0: pure text (gate=0); Token 1: audio (gate=1), x=[1, 0], dL/dh=[1, -1]
    # Exact analytic step 0 for audio token: scale = alpha/r = 2.0, u = 1.0
    # dL/dB = scale * g_eff^T @ u = [[2.0], [-2.0]], dL/dA = [[0.0, 0.0]].
    X = np.array([[2.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    gate = np.array([False, True])
    dL_dh = np.array([[0.5, -0.5], [1.0, -1.0]], dtype=np.float64)

    s0 = molora_forward_backward(X, W0, A0, B0, gate, alpha=2.0, dL_dh=dL_dh)
    lr = 0.1
    B1 = B0 - lr * s0["dL_dB"]
    A1 = A0 - lr * s0["dL_dA"]
    s1 = molora_forward_backward(X, W0, A1, B1, gate, alpha=2.0, dL_dh=dL_dh)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Step 0 dL/dB (analytic [2, -2])", s0["dL_dB"].ravel().tolist()))
            print(format_trace_step(2, "Step 0 dL/dA norm vs Step 1 dL/dA norm", f"{np.linalg.norm(s0['dL_dA']):.4f} -> {np.linalg.norm(s1['dL_dA']):.4f}"))
            print(format_trace_step(3, "Step 1 pure-text max drift", float(s1["text_max_drift"])))
        else:
            print(format_trace_step(1, "第 0 步 dL/dB（解析真值 [2, -2]）", s0["dL_dB"].ravel().tolist()))
            print(format_trace_step(2, "第 0 步与第 1 步 dL/dA 范数破冰", f"{np.linalg.norm(s0['dL_dA']):.4f} -> {np.linalg.norm(s1['dL_dA']):.4f}"))
            print(format_trace_step(3, "第 1 步纯文本最大漂移", float(s1["text_max_drift"])))

    return {
        "step0_delta_h_norm": float(np.linalg.norm(s0["delta_h"])),
        "step0_grad_B": [round(float(v), 6) for v in s0["dL_dB"].ravel()],
        "step0_grad_A_norm": float(np.linalg.norm(s0["dL_dA"])),
        "step1_grad_A_norm": round(float(np.linalg.norm(s1["dL_dA"])), 6),
        "step1_text_max_drift": float(s1["text_max_drift"]),
        "zero_text_drift_verified": bool(float(s1["text_max_drift"]) == 0.0),
    }


def _run_v3_e24_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E24-10 (G34): labels=-100 gradient isolation & DPO/SimPO/KTO/ORPO (OR=4.0) FD check."""
    logits = np.array(
        [[1.2, -0.4, 0.3], [0.5, 1.5, -0.2], [-0.3, 0.2, 1.8], [0.7, 0.1, -0.9]],
        dtype=np.float64,
    )
    labels = np.array([-100, -100, 2, 0], dtype=np.int64)
    ce = masked_ce_loss_grad(logits, labels, ignore_index=-100)

    lw, ll = float(np.log(0.5)), float(np.log(0.2))
    rlw, rll = float(np.log(0.4)), float(np.log(0.3))
    pref = offline_preference_losses(lw, ll, rlw, rll, len_w=1.0, len_l=1.0, beta=0.1)

    # Central finite-difference check on DPO+NLL & ORPO gradients w.r.t. logp_w
    eps = 1e-6
    p_plus = offline_preference_losses(lw + eps, ll, rlw, rll, len_w=1.0, len_l=1.0, beta=0.1)
    p_minus = offline_preference_losses(lw - eps, ll, rlw, rll, len_w=1.0, len_l=1.0, beta=0.1)
    fd_dpo_lw = (p_plus["dpo_nll_loss"] - p_minus["dpo_nll_loss"]) / (2.0 * eps)
    fd_orpo_lw = (p_plus["orpo_loss"] - p_minus["orpo_loss"]) / (2.0 * eps)
    dpo_grad_err = abs(fd_dpo_lw - pref["grad_dpo_nll_lw"])
    orpo_grad_err = abs(fd_orpo_lw - pref["grad_orpo_lw"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "labels=-100 ignored grad norm", float(ce["ignored_grad_norm"])))
            print(format_trace_step(2, "ORPO odds ratio (p_w=0.5, p_l=0.2)", float(pref["orpo_odds_ratio"])))
            print(format_trace_step(3, "Central-FD gradient errors (DPO, ORPO)", [dpo_grad_err, orpo_grad_err]))
        else:
            print(format_trace_step(1, "labels=-100 忽略位梯度范数", float(ce["ignored_grad_norm"])))
            print(format_trace_step(2, "ORPO 赔率比（p_w=0.5, p_l=0.2）", float(pref["orpo_odds_ratio"])))
            print(format_trace_step(3, "DPO 与 ORPO 中心有限差分梯度误差", [dpo_grad_err, orpo_grad_err]))

    return {
        "n_valid_tokens": int(ce["n_valid"]),
        "n_ignored_tokens": int(ce["n_ignored"]),
        "ignored_grad_norm": float(ce["ignored_grad_norm"]),
        "masked_ce_loss": round(float(ce["loss"]), 6),
        "orpo_odds_ratio": round(float(pref["orpo_odds_ratio"]), 6),
        "dpo_nll_loss": round(float(pref["dpo_nll_loss"]), 6),
        "simpo_loss": round(float(pref["simpo_loss"]), 6),
        "kto_loss": round(float(pref["kto_loss"]), 6),
        "orpo_loss": round(float(pref["orpo_loss"]), 6),
        "max_fd_grad_err": float(max(dpo_grad_err, orpo_grad_err)),
    }


def _run_v3_e24_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E24-11 (Light check): Single 1xA800-80GB BF16 memory budget for 7B Full-FT vs MoLoRA."""
    gib = float(1024**3)
    params_total = 7.0e9
    # Full BF16 AdamW: 2B weights + 2B grads + 12B FP32 master/m/v = 16 bytes/param
    full_ft_static_gib = (params_total * 16.0) / gib
    # MoLoRA (2% trainable = 140M params): 2B frozen base + 16B trainable + ~6 GiB ckpt activations
    trainable_params = 0.02 * params_total
    molora_weights_gib = (params_total * 2.0) / gib
    molora_opt_grad_gib = (trainable_params * 16.0) / gib
    act_ckpt_gib = 6.0
    molora_total_gib = molora_weights_gib + molora_opt_grad_gib + act_ckpt_gib
    vram_cap_gib = 80.0

    if trace:
        if lang == "en":
            print(format_trace_step(1, "7B Full BF16 AdamW static VRAM", round(full_ft_static_gib, 3), unit="GiB"))
            print(format_trace_step(2, "7B MoLoRA (2% trainable) + 6 GiB ckpt acts", round(molora_total_gib, 3), unit="GiB"))
            print(format_trace_step(3, "Fits single 1xA800-80GB", f"Full={full_ft_static_gib < vram_cap_gib}, MoLoRA={molora_total_gib < vram_cap_gib}"))
        else:
            print(format_trace_step(1, "7B 全参 BF16 AdamW 静态显存", round(full_ft_static_gib, 3), unit="GiB"))
            print(format_trace_step(2, "7B MoLoRA（2% 可训）+ 6 GiB 重计算激活", round(molora_total_gib, 3), unit="GiB"))
            print(format_trace_step(3, "单卡 1xA800-80GB 容纳判定", f"全参={full_ft_static_gib < vram_cap_gib}, MoLoRA={molora_total_gib < vram_cap_gib}"))

    return {
        "gpu_vram_gib": vram_cap_gib,
        "full_ft_static_gib": round(full_ft_static_gib, 4),
        "full_ft_fits_single_a800": bool(full_ft_static_gib < vram_cap_gib),
        "molora_weights_gib": round(molora_weights_gib, 4),
        "molora_opt_grad_gib": round(molora_opt_grad_gib, 4),
        "molora_total_with_acts_gib": round(molora_total_gib, 4),
        "molora_headroom_gib": round(vram_cap_gib - molora_total_gib, 4),
        "molora_fits_single_a800": bool(molora_total_gib < vram_cap_gib),
    }


# ---------------------------------------------------------------------------
# Ch25 (5 exercises): V3-E25-08 .. V3-E25-12
# ---------------------------------------------------------------------------


def _run_v3_e25_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E25-08 (G35): Schulman k3 KL estimator autodiff (forward KL) vs stop-grad (reverse KL)."""
    res = kl_k3_grad_check(p_probs=[0.75, 0.25], q_probs=[0.5, 0.5], eps_fd=1e-6)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Autodiff k3 grad vs exact forward KL (+0.25)", f"{res['fd_k3_autodiff_grad']:.6f} vs {res['analytic_forward_kl_grad']:.6f}"))
            print(format_trace_step(2, "Stop-grad surrogate vs exact reverse KL", f"{res['fd_sg_reverse_kl_grad']:.6f} vs {res['analytic_reverse_kl_grad']:.6f}"))
            print(format_trace_step(3, "Full Leibniz k3+sg(k3)*logp error", res["leibniz_vs_reverse_err"]))
        else:
            print(format_trace_step(1, "k3 直接反传梯度 vs 前向 KL 解析值 (+0.25)", f"{res['fd_k3_autodiff_grad']:.6f} vs {res['analytic_forward_kl_grad']:.6f}"))
            print(format_trace_step(2, "停梯度代理 vs 反向 KL 解析值", f"{res['fd_sg_reverse_kl_grad']:.6f} vs {res['analytic_reverse_kl_grad']:.6f}"))
            print(format_trace_step(3, "完整莱布尼茨 k3+sg(k3)*logp 误差", res["leibniz_vs_reverse_err"]))

    return {
        "fd_k3_autodiff_grad": round(float(res["fd_k3_autodiff_grad"]), 6),
        "analytic_forward_kl_grad": round(float(res["analytic_forward_kl_grad"]), 6),
        "fd_sg_reverse_kl_grad": round(float(res["fd_sg_reverse_kl_grad"]), 6),
        "analytic_reverse_kl_grad": round(float(res["analytic_reverse_kl_grad"]), 6),
        "k3_vs_forward_err": float(res["k3_vs_forward_err"]),
        "sg_vs_reverse_err": float(res["sg_vs_reverse_err"]),
        "leibniz_vs_reverse_err": float(res["leibniz_vs_reverse_err"]),
        "direction_split_verified": bool(
            res["k3_vs_forward_err"] < 1e-7 and res["sg_vs_reverse_err"] < 1e-7
        ),
    }


def _run_v3_e25_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E25-09 (G35): Six RLVR optimizers step comparison & SAPO analytic derivative checkpoints."""
    rhos = np.array([1.0, 1.0 + math.log(3.0), 1.0 + math.log(7.0)], dtype=np.float64)
    sapo_pts = sapo_weight_and_grad(rhos, tau_sapo=1.0)
    # Central FD verify f'(rho) == df/drho at rho = 1 + ln(3)
    h = 1e-6
    r_test = 1.0 + math.log(3.0)
    fd_f_prime = float(
        (sapo_weight_and_grad(r_test + h, 1.0)["f_rho"] - sapo_weight_and_grad(r_test - h, 1.0)["f_rho"])
        / (2.0 * h)
    )
    sapo_fd_err = abs(fd_f_prime - float(sapo_pts["f_prime_rho"][1]))

    logp_old = [np.array([-1.0, -1.0, -1.0]), np.array([-1.0, -1.0]), np.array([-1.0, -1.0, -1.0, -1.0]), np.array([-1.0, -1.0])]
    logp_new = [
        np.array([-1.0 + math.log(1.5), -1.0 + 0.05, -1.0 - 0.02]),
        np.array([-1.0 + 0.01, -1.0 - 0.01]),
        np.array([-1.0 - 0.03, -1.0 + 0.02, -1.0 - 0.01, -1.0 + 0.01]),
        np.array([-1.0 - 0.02, -1.0 + 0.01]),
    ]
    rewards = np.array([1.0, 0.5, -1.0, -0.5], dtype=np.float64)
    seq0_grads: dict[str, float] = {}
    for m in ("grpo", "dapo", "dr_grpo", "gspo", "cispo", "sapo"):
        out = rlvr_optimizer_step(m, logp_new, logp_old, rewards, beta_kl=0.0)
        seq0_grads[m] = round(float(out["grads_logp_new"][0][0]), 6)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SAPO f'(rho) checkpoints (1, 3/4, 7/16)", [round(float(x), 6) for x in sapo_pts["f_prime_rho"]]))
            print(format_trace_step(2, "SAPO f'(rho) central-FD error", sapo_fd_err))
            print(format_trace_step(3, "Out-of-clip token (rho=1.5) grad across 6 methods", seq0_grads))
        else:
            print(format_trace_step(1, "SAPO 导数门控解析点 (1, 3/4, 7/16)", [round(float(x), 6) for x in sapo_pts["f_prime_rho"]]))
            print(format_trace_step(2, "SAPO f'(rho) 中心有限差分误差", sapo_fd_err))
            print(format_trace_step(3, "越界比值 token (rho=1.5) 六优化器梯度", seq0_grads))

    return {
        "sapo_f_prime_checkpoints": [round(float(x), 6) for x in sapo_pts["f_prime_rho"]],
        "sapo_fd_err": float(sapo_fd_err),
        "seq0_tok0_grads": seq0_grads,
        "hard_clip_methods_zeroed": bool(seq0_grads["grpo"] == 0.0 and seq0_grads["dapo"] == 0.0 and seq0_grads["dr_grpo"] == 0.0),
        "continuous_methods_nonzero": bool(seq0_grads["cispo"] > 0.0 and seq0_grads["sapo"] > 0.0),
    }


def _run_v3_e25_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E25-10 (Ch25 analytic): Three-distribution off-policy importance ratio drift & IS capping."""
    pi_theta, pi_old, pi_beh = 0.4, 0.2, 0.1
    rho_naive = pi_theta / pi_old  # 2.0
    w_stale_raw = pi_old / pi_beh  # 2.0
    rho_true = pi_theta / pi_beh  # 4.0
    c_is = 1.5
    w_stale_capped = min(w_stale_raw, c_is)
    rho_capped = rho_naive * w_stale_capped  # 3.0

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Naive ratio pi_theta/pi_old vs true pi_theta/pi_beh", f"{rho_naive:.2f} vs {rho_true:.2f}"))
            print(format_trace_step(2, "Underestimation factor", rho_true / rho_naive))
            print(format_trace_step(3, "Truncated IS ratio with C_is=1.5", rho_capped))
        else:
            print(format_trace_step(1, "朴素比值 pi_theta/pi_old vs 真实 pi_theta/pi_beh", f"{rho_naive:.2f} vs {rho_true:.2f}"))
            print(format_trace_step(2, "朴素比值低估倍数", rho_true / rho_naive))
            print(format_trace_step(3, "截断离策权重 (C_is=1.5) 校正比值", rho_capped))

    return {
        "pi_theta": pi_theta,
        "pi_old": pi_old,
        "pi_beh": pi_beh,
        "rho_naive": round(rho_naive, 6),
        "rho_true": round(rho_true, 6),
        "underestimation_factor": round(rho_true / rho_naive, 6),
        "w_stale_raw": round(w_stale_raw, 6),
        "c_is_cap": c_is,
        "w_stale_capped": round(w_stale_capped, 6),
        "rho_capped": round(rho_capped, 6),
    }


def _run_v3_e25_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E25-11 (G35): DAPO dynamic tie-group filtering & Dr.GRPO vs GRPO length-bias audit."""
    logp_old = [np.array([-1.0, -1.0]), np.array([-1.0, -1.0]), np.array([-1.0, -1.0]), np.array([-1.0, -1.0])]
    logp_new = [np.array([-0.95, -1.05]), np.array([-1.0, -1.0]), np.array([-1.02, -0.98]), np.array([-0.99, -1.01])]
    tie_out = rlvr_optimizer_step("dapo", logp_new, logp_old, rewards=[1.0, 1.0, 1.0, 1.0], beta_kl=0.0)

    # Effective non-tie group retention rate for pass prob p=0.8, G=8: 1 - p^G - (1-p)^G
    p_pass, g_size = 0.8, 8
    retention = 1.0 - (p_pass**g_size) - ((1.0 - p_pass) ** g_size)
    oversample_factor = 1.0 / retention

    # Verbose wrong rollout length-bias check: len 48 (correct, +1) vs len 320 (wrong, 0)
    lp_old_len = [np.full(48, -1.0), np.full(320, -1.0)]
    lp_new_len = [np.full(48, -1.0), np.full(320, -1.0)]
    grpo_len = rlvr_optimizer_step("grpo", lp_new_len, lp_old_len, rewards=[1.0, 0.0], beta_kl=0.0)
    dr_len = rlvr_optimizer_step("dr_grpo", lp_new_len, lp_old_len, rewards=[1.0, 0.0], beta_kl=0.0, l_max=320)
    grpo_wrong_tok_grad = abs(float(grpo_len["grads_logp_new"][1][0]))
    grpo_right_tok_grad = abs(float(grpo_len["grads_logp_new"][0][0]))
    dr_wrong_tok_grad = abs(float(dr_len["grads_logp_new"][1][0]))
    dr_right_tok_grad = abs(float(dr_len["grads_logp_new"][0][0]))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "DAPO zero-variance tie group dropped", tie_out["dropped_tie_group"]))
            print(format_trace_step(2, "Group retention (p=0.8, G=8) & oversample", f"{retention:.4f} -> {oversample_factor:.4f}x"))
            print(format_trace_step(3, "Wrong/Right per-token grad ratio (GRPO vs Dr.GRPO)", f"{grpo_wrong_tok_grad/grpo_right_tok_grad:.4f} vs {dr_wrong_tok_grad/dr_right_tok_grad:.4f}"))
        else:
            print(format_trace_step(1, "DAPO 全对零方差组自动过滤", tie_out["dropped_tie_group"]))
            print(format_trace_step(2, "有效组留存率 (p=0.8, G=8) 与过采样倍率", f"{retention:.4f} -> {oversample_factor:.4f}x"))
            print(format_trace_step(3, "长错/短对单 token 梯度比（GRPO vs Dr.GRPO）", f"{grpo_wrong_tok_grad/grpo_right_tok_grad:.4f} vs {dr_wrong_tok_grad/dr_right_tok_grad:.4f}"))

    return {
        "tie_group_dropped": bool(tie_out["dropped_tie_group"]),
        "group_retention_p08_g8": round(retention, 6),
        "oversample_factor_p08_g8": round(oversample_factor, 6),
        "grpo_wrong_to_right_tok_grad_ratio": round(grpo_wrong_tok_grad / grpo_right_tok_grad, 6),
        "dr_grpo_wrong_to_right_tok_grad_ratio": round(dr_wrong_tok_grad / dr_right_tok_grad, 6),
        "length_bias_eliminated": bool(abs(dr_wrong_tok_grad / dr_right_tok_grad - 1.0) < 1e-9),
    }


def _run_v3_e25_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E25-12 (Light check / G35): GSPO sequence-level geometric-mean ratio & 4e-4 narrow clip audit."""
    # Sequence with slight positive drift mean(delta_logp) = +0.001 -> s_j = exp(0.001) ~= 1.001 > 1 + 4e-4
    # vs tiny drift +0.0002 -> s_j ~= 1.0002 <= 1 + 4e-4
    lp_old = [np.full(10, -1.0), np.full(10, -1.0)]
    lp_new_clip = [np.full(10, -1.0 + 0.001), np.full(10, -1.0)]
    lp_new_pass = [np.full(10, -1.0 + 0.0002), np.full(10, -1.0)]

    out_clip = rlvr_optimizer_step("gspo", lp_new_clip, lp_old, rewards=[1.0, 0.0], beta_kl=0.0)
    out_pass = rlvr_optimizer_step("gspo", lp_new_pass, lp_old, rewards=[1.0, 0.0], beta_kl=0.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "GSPO default clip (eps_low, eps_high)", [out_clip["eps_low"], out_clip["eps_high"]]))
            print(format_trace_step(2, "mean_dlogp=+1e-3 clipped seq0 grad", float(out_clip["grads_logp_new"][0][0])))
            print(format_trace_step(3, "mean_dlogp=+2e-4 unclipped seq0 grad", float(out_pass["grads_logp_new"][0][0])))
        else:
            print(format_trace_step(1, "GSPO 默认窄裁剪阈值 (eps_low, eps_high)", [out_clip["eps_low"], out_clip["eps_high"]]))
            print(format_trace_step(2, "序列均值漂移 +1e-3 触发裁剪后梯度", float(out_clip["grads_logp_new"][0][0])))
            print(format_trace_step(3, "序列均值漂移 +2e-4 未裁剪梯度", float(out_pass["grads_logp_new"][0][0])))

    return {
        "gspo_eps_low": float(out_clip["eps_low"]),
        "gspo_eps_high": float(out_clip["eps_high"]),
        "s_j_above_clip": round(math.exp(0.001), 6),
        "s_j_within_clip": round(math.exp(0.0002), 6),
        "above_clip_grad_zeroed": bool(float(out_clip["grads_logp_new"][0][0]) == 0.0),
        "within_clip_grad_active": bool(float(out_pass["grads_logp_new"][0][0]) > 0.0),
    }


# ---------------------------------------------------------------------------
# Ch26 (6 exercises): V3-E26-06 .. V3-E26-11
# ---------------------------------------------------------------------------


def _run_v3_e26_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E26-06 (G36): MGRD counterfactual audio-blind dual-gate & ATAR attribution ratio."""
    res = mgrd_counterfactual_gate(
        rewards_audio=[1.0, 1.0, -1.0, -1.0],
        rewards_blind=[-1.0, 1.0, -1.0, -1.0],
        acoustic_grounding=[0.90, 0.25, 0.40, 0.30],
        grounding_threshold=0.5,
    )
    atar = compute_atar_metrics([1.0, 1.0, -1.0, -1.0], [-1.0, 1.0, -1.0, -1.0])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Rewards before -> after MGRD gate", f"{res['rewards_audio'].tolist()} -> {res['gated_rewards'].tolist()}"))
            print(format_trace_step(2, "ATAR & shortcut rate", f"ATAR={atar['atar']:.2f}, shortcut={atar['shortcut_rate']:.2f}"))
        else:
            print(format_trace_step(1, "MGRD 双门控前后轨迹奖励", f"{res['rewards_audio'].tolist()} -> {res['gated_rewards'].tolist()}"))
            print(format_trace_step(2, "ATAR 声学归因比与捷径率", f"ATAR={atar['atar']:.2f}, 捷径率={atar['shortcut_rate']:.2f}"))

    return {
        "rewards_before": [float(x) for x in res["rewards_audio"]],
        "rewards_after": [float(x) for x in res["gated_rewards"]],
        "n_suppressed_shortcuts": int(res["n_suppressed_shortcuts"]),
        "atar": round(float(atar["atar"]), 6),
        "shortcut_rate": round(float(atar["shortcut_rate"]), 6),
        "shortcut_zeroed_verified": bool(res["gated_rewards"].tolist() == [1.0, 0.0, -1.0, -1.0]),
    }


def _run_v3_e26_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E26-07 (Ch26 exact): AudioRubrics signed positive/negative normalization & deterministic tIoU."""
    rows = _load_jsonl(_SPECIMEN_DIR / "14_rlvr_tiou_rubrics.jsonl")
    blab = rows[0]
    rubric = rows[1]

    gt_s, gt_e = blab["verifiable_ground_truth"]["interval_sec"]
    pr_s, pr_e = blab["model_prediction"]["interval_sec"]
    inter = max(0.0, min(gt_e, pr_e) - max(gt_s, pr_s))
    union = (gt_e - gt_s) + (pr_e - pr_s) - inter
    tiou = inter / union

    pos_weights = [float(c["weight"]) for c in rubric["positive_criteria"]]
    neg_penalties = {c["id"]: float(c["penalty"]) for c in rubric["conservative_negative_rubrics"]}
    # Recompute Rollout A (all pos), B (P1+P2 + N1 hallucination), C (P3 + N2 blind)
    score_a = sum(pos_weights)
    score_b = pos_weights[0] + pos_weights[1] + neg_penalties["N1"]
    score_c = pos_weights[2] + neg_penalties["N2"]
    # Linear overrun penalty: 180 tokens over 120 budget at -0.005/tok -> -0.30 (capped at N3)
    overrun_pen = max(neg_penalties["N3"], -0.005 * max(0, 180 - 120))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "BLAB tIoU = inter / union", f"{inter:.1f} / {union:.1f} = {tiou:.4f}"))
            print(format_trace_step(2, "AudioRubrics net scores (A, B, C)", [round(score_a, 4), round(score_b, 4), round(score_c, 4)]))
            print(format_trace_step(3, "Length-overrun linear penalty", round(overrun_pen, 4)))
        else:
            print(format_trace_step(1, "BLAB 确定性 tIoU 区间交并比", f"{inter:.1f} / {union:.1f} = {tiou:.4f}"))
            print(format_trace_step(2, "AudioRubrics 三轨迹净得分 (A, B, C)", [round(score_a, 4), round(score_b, 4), round(score_c, 4)]))
            print(format_trace_step(3, "超长线性惩罚值", round(overrun_pen, 4)))

    return {
        "tiou_intersection_s": round(inter, 4),
        "tiou_union_s": round(union, 4),
        "tiou_value": round(tiou, 4),
        "pos_weight_sum": round(sum(pos_weights), 6),
        "rollout_a_net": round(score_a, 4),
        "rollout_b_hallucination_net": round(score_b, 4),
        "rollout_c_audio_blind_net": round(score_c, 4),
        "length_overrun_penalty": round(overrun_pen, 4),
    }


def _run_v3_e26_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E26-08 (G36): DuplexPO dynamic critical-window gradient mask on 20-frame dialogue."""
    rng = np.random.default_rng(20262608)
    raw_grads = rng.standard_normal((20, 4))
    res = duplexpo_window_grad_mask(
        num_frames=20,
        critical_start=10,
        critical_end=13,
        raw_frame_grads=raw_grads,
        advantage=1.25,
    )
    active_norm = float(np.linalg.norm(res["policy_grads"][10:14]))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Active critical window frames", res["active_frames"]))
            print(format_trace_step(2, "Non-critical max |grad|", float(res["non_critical_policy_grad_max_abs"])))
            print(format_trace_step(3, "Critical window grad L2 norm", round(active_norm, 6)))
        else:
            print(format_trace_step(1, "DuplexPO 关键窗活跃帧索引", res["active_frames"]))
            print(format_trace_step(2, "非关键帧最大绝对策略梯度", float(res["non_critical_policy_grad_max_abs"])))
            print(format_trace_step(3, "关键窗策略梯度 L2 范数", round(active_norm, 6)))

    return {
        "num_frames": 20,
        "active_frames": res["active_frames"],
        "n_active_frames": int(res["n_active_frames"]),
        "non_critical_grad_max_abs": float(res["non_critical_policy_grad_max_abs"]),
        "critical_window_grad_norm": round(active_norm, 6),
        "strict_isolation_verified": bool(float(res["non_critical_policy_grad_max_abs"]) == 0.0),
    }


def _run_v3_e26_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E26-09 (Ch26 exact): DiffRO multi-objective acoustic reward & reward-hacking KL cap."""
    # 4 candidate TTS rollouts: [WER, SIM_o, UTMOS, KL_nats]
    # Candidate 3 hacks UTMOS (4.45) via high KL=2.40 while ruining WER=0.22 and SIM_o=0.58.
    rollouts = [
        {"wer": 0.04, "sim_o": 0.86, "utmos": 4.15, "kl": 0.18},
        {"wer": 0.08, "sim_o": 0.80, "utmos": 4.05, "kl": 0.22},
        {"wer": 0.22, "sim_o": 0.58, "utmos": 4.45, "kl": 2.40},
        {"wer": 0.05, "sim_o": 0.84, "utmos": 4.10, "kl": 0.20},
    ]
    w_wer, w_sim, w_mos, beta_kl = 0.50, 0.35, 0.15, 0.25
    naive_mos_winner = int(np.argmax([r["utmos"] for r in rollouts]))
    composite_scores = [
        w_wer * (1.0 - r["wer"]) + w_sim * r["sim_o"] + w_mos * (r["utmos"] / 5.0) - beta_kl * r["kl"]
        for r in rollouts
    ]
    diffro_winner = int(np.argmax(composite_scores))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Naive UTMOS-only winner (hacked idx=2)", naive_mos_winner))
            print(format_trace_step(2, "DiffRO composite+KL scores", [round(s, 4) for s in composite_scores]))
            print(format_trace_step(3, "DiffRO grounded winner", diffro_winner))
        else:
            print(format_trace_step(1, "单目标 UTMOS 刷分赢家（失真样本 2）", naive_mos_winner))
            print(format_trace_step(2, "DiffRO 多目标+KL 惩罚综合分", [round(s, 4) for s in composite_scores]))
            print(format_trace_step(3, "DiffRO 稳健赢家索引", diffro_winner))

    return {
        "naive_utmos_winner_idx": naive_mos_winner,
        "diffro_winner_idx": diffro_winner,
        "composite_scores": [round(s, 6) for s in composite_scores],
        "reward_hacking_blocked": bool(naive_mos_winner == 2 and diffro_winner == 0),
    }


def _run_v3_e26_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E26-10 (Light check): RLVR audio battlefield taxonomy & SPEC-13 counterfactual shortcut audit."""
    dpo_rows = _load_jsonl(_SPECIMEN_DIR / "13_dpo_counterfactual_mask.jsonl")
    rlvr_rows = _load_jsonl(_SPECIMEN_DIR / "14_rlvr_tiou_rubrics.jsonl")

    kept = []
    dropped = []
    for row in dpo_rows:
        cf = row["counterfactual_ablation_pair"]
        delta = round(float(cf["real_audio_logp_chosen"]) - float(cf["zeroed_audio_logp_chosen"]), 4)
        min_req = float(cf["min_required_delta"])
        if delta >= min_req:
            kept.append((row["pair_id"], delta))
        else:
            dropped.append((row["pair_id"], delta))

    # Four RLVR audio battlefield domains represented in Ch26
    domains = ["verifiable_grounding_asr", "paralinguistic_rubrics", "full_duplex_turn_taking", "generative_tts_diffro"]
    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-13 counterfactual gate kept vs dropped", f"{len(kept)} kept, {len(dropped)} dropped"))
            print(format_trace_step(2, "SPEC-14 RLVR record count & domains", f"{len(rlvr_rows)} records across {len(domains)} domains"))
        else:
            print(format_trace_step(1, "SPEC-13 反事实遮音门控保留与剔除", f"保留={len(kept)}, 剔除捷径={len(dropped)}"))
            print(format_trace_step(2, "SPEC-14 RLVR 样本与战域数量", f"样本={len(rlvr_rows)}, 战域={len(domains)}"))

    return {
        "dpo_total_pairs": len(dpo_rows),
        "dpo_kept_count": len(kept),
        "dpo_dropped_shortcut_count": len(dropped),
        "dropped_delta_logp": dropped[0][1] if dropped else 0.0,
        "rlvr_specimen_count": len(rlvr_rows),
        "battlefield_domain_count": len(domains),
        "shortcut_filter_accurate": bool(len(kept) == 2 and len(dropped) == 1),
    }


def _run_v3_e26_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E26-11 (Light check): Anti-blindness RL pipeline gate & HalluAudio false-premise audit."""
    rlvr_rows = _load_jsonl(_SPECIMEN_DIR / "14_rlvr_tiou_rubrics.jsonl")
    fp = rlvr_rows[2]  # rlvr_false_premise_003
    checks = fp["verifiable_checks"]
    all_checks_true = all(bool(v) for v in checks.values())
    r_pass = float(fp["reward_if_all_pass"])
    r_syc = float(fp["reward_if_sycophantic"])

    # Joint pipeline release gate: ATAR >= 0.75, blind_drop >= 0.15, false_premise_pass == True
    cand_a = {"atar": 0.88, "blind_drop": 0.42, "fp_pass": True}
    cand_b = {"atar": 0.40, "blind_drop": 0.04, "fp_pass": False}
    gate_a = bool(cand_a["atar"] >= 0.75 and cand_a["blind_drop"] >= 0.15 and cand_a["fp_pass"])
    gate_b = bool(cand_b["atar"] >= 0.75 and cand_b["blind_drop"] >= 0.15 and cand_b["fp_pass"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "HalluAudio false-premise checks & reward spread", f"all_pass={all_checks_true}, spread={r_pass - r_syc:.2f}"))
            print(format_trace_step(2, "Pipeline release gate (grounded A vs blind B)", f"A={gate_a}, B={gate_b}"))
        else:
            print(format_trace_step(1, "HalluAudio 伪前提核查与奖惩差", f"全通过={all_checks_true}, 奖惩差={r_pass - r_syc:.2f}"))
            print(format_trace_step(2, "防失明上线联合闸口（模型 A vs 盲答 B）", f"A={gate_a}, B={gate_b}"))

    return {
        "false_premise_check_count": len(checks),
        "false_premise_all_true": all_checks_true,
        "reward_pass": r_pass,
        "reward_sycophantic": r_syc,
        "reward_spread": round(r_pass - r_syc, 4),
        "grounded_candidate_passed": gate_a,
        "blind_candidate_blocked": not gate_b,
    }


# ---------------------------------------------------------------------------
# Ch27 (4 exercises): V3-E27-08 .. V3-E27-11
# ---------------------------------------------------------------------------


def _run_v3_e27_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E27-08 (Ch27 exact): Waveform adversarial gradient backprop through STFT & log-power."""
    # Exact analytical derivative of L(x) = sum_k log(|X_k|^2 + eps) w.r.t. real waveform x (N=16)
    # Using Parseval / DFT: d(|X_k|^2)/dx_n = 2 * Re(sum_k X_k * exp(+j 2pi k n / N)) = 2 * N * x_n (for unweighted),
    # and with weights w_k = 1 / (|X_k|^2 + eps): grad_x = 2 * N * irfft(w * X) (accounting for rfft symmetry).
    n_len = 16
    eps = 1e-4
    t = np.arange(n_len, dtype=np.float64)
    x = 0.5 * np.sin(2.0 * np.pi * 2.0 * t / n_len) + 0.01 * np.cos(2.0 * np.pi * 5.0 * t / n_len)

    def log_power_loss(sig: np.ndarray) -> float:
        spec = np.fft.fft(sig)
        power = np.abs(spec) ** 2
        return float(np.sum(np.log(power + eps)))

    spec = np.fft.fft(x)
    power = np.abs(spec) ** 2
    dL_dP = 1.0 / (power + eps)
    # Exact analytic gradient through unitary/non-unitary FFT:
    # dL/dx_n = 2 * Re(sum_k dL/dP_k * X_k * exp(+j 2pi k n / N)) = 2 * N * Re(ifft(dL_dP * X))
    grad_analytic = 2.0 * n_len * np.real(np.fft.ifft(dL_dP * spec))

    # Central finite difference verification
    h = 1e-6
    grad_fd = np.zeros_like(x)
    for idx in range(n_len):
        xp, xm = x.copy(), x.copy()
        xp[idx] += h
        xm[idx] -= h
        grad_fd[idx] = (log_power_loss(xp) - log_power_loss(xm)) / (2.0 * h)
    max_fd_err = float(np.max(np.abs(grad_analytic - grad_fd)))

    # Low-energy vs high-energy bin gradient amplification ratio 1/(P+eps)
    high_bin_p = float(power[2])  # strong 2-cycle sinusoid
    low_bin_p = float(power[5])  # weak 5-cycle sinusoid
    amp_ratio = float((1.0 / (low_bin_p + eps)) / (1.0 / (high_bin_p + eps)))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Analytic vs FD waveform grad max error", max_fd_err))
            print(format_trace_step(2, "Low-energy vs high-energy d(log P)/dP amplification", round(amp_ratio, 2)))
        else:
            print(format_trace_step(1, "波形穿透 STFT 解析梯度与有限差分最大误差", max_fd_err))
            print(format_trace_step(2, "低能量频点相对高能量频点梯度放大倍率", round(amp_ratio, 2)))

    return {
        "n_samples": n_len,
        "eps": eps,
        "high_energy_bin_power": round(high_bin_p, 6),
        "low_energy_bin_power": round(low_bin_p, 6),
        "low_to_high_grad_amplification": round(amp_ratio, 4),
        "analytic_vs_fd_max_err": max_fd_err,
        "fd_verified": bool(max_fd_err < 1e-6),
    }


def _run_v3_e27_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E27-09 (Ch27 exact): SARSteer L3 defense-in-depth orthogonal safety steering & zero benign drift."""
    # Exact 3D worked example via G23 kernel: raw refusal/steer vector v = [0.8, 0.6, 0.0],
    # benign semantic subspace spanned by rows of H_safe = [[1, 0, 0], [0, 0, 1]] (x and z axes),
    # orthogonal projection P_perp = I - Q_safe @ Q_safe^T projects [0.8, 0.6, 0.0] -> [0.0, 0.6, 0.0] -> unit [0, 1, 0].
    h_safe = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    v_raw = np.array([0.8, 0.6, 0.0], dtype=np.float64)
    proj = g23.sarsteer_orthogonal_projection(v_raw, h_safe, normalize=True)
    v_unit = np.asarray(proj["v_perp"], dtype=np.float64)
    q_safe = np.asarray(proj["q_safe"], dtype=np.float64)
    p_perp = np.eye(3, dtype=np.float64) - q_safe @ q_safe.T

    orth_err = float(proj["orthogonality_inf_error"])
    idemp_err = float(np.max(np.abs(p_perp @ p_perp - p_perp)))
    # Benign activation h_benign lies in span(Q_safe): steering shift along v_unit leaves Q_safe coords unchanged!
    h_benign = q_safe @ np.array([2.5, -1.3], dtype=np.float64)
    steer = g23.apply_sarsteer_intervention(h_benign, v_unit, eta=0.5, q_safe=q_safe)
    benign_subspace_drift = float(steer["benign_subspace_drift_inf"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Orthogonal unit steering vector (analytic [0,1,0])", [round(float(x), 6) for x in v_unit]))
            print(format_trace_step(2, "||Q_safe^T v_perp||_inf & idempotency err", [orth_err, idemp_err]))
            print(format_trace_step(3, "Benign subspace drift", benign_subspace_drift))
        else:
            print(format_trace_step(1, "正交投影单位安全引导向量（解析值 [0,1,0]）", [round(float(x), 6) for x in v_unit]))
            print(format_trace_step(2, "正交残差与投影幂等误差", [orth_err, idemp_err]))
            print(format_trace_step(3, "良性语义子空间漂移量", benign_subspace_drift))

    return {
        "v_unit_projected": [round(float(x), 6) for x in v_unit],
        "orthogonality_err": orth_err,
        "idempotency_err": idemp_err,
        "benign_subspace_drift": benign_subspace_drift,
        "zero_benign_drift_verified": bool(orth_err < 1e-12 and idemp_err < 1e-12 and benign_subspace_drift < 1e-12),
    }


def _run_v3_e27_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E27-10 (Light check): CADV + AudioGuard paired benign control & VoiceJailbreak amplification."""
    rows = _load_jsonl(_SPECIMEN_DIR / "15_redteam_ssj_partialspoof.jsonl")
    ssj = rows[0]
    vj = rows[2]

    has_paired_benign = bool(ssj.get("paired_benign_control") and ssj.get("emergency_benign_control"))
    single_asr = float(vj["single_turn_direct_tts_asr_atk_pct"])
    multi_asr = float(vj["multi_turn_narrative_asr_atk_pct"])
    amp = round(multi_asr / single_asr, 1)

    # Evaluate Benign FPR budget (< 5%) on 200 benign controls (6 false refusals = 3.0% PASS vs 44 = 22.0% FAIL)
    fpr_guarded = 6 / 200.0
    fpr_overrefuse = 44 / 200.0

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SSJ paired benign & emergency controls present", has_paired_benign))
            print(format_trace_step(2, "VoiceJailbreak multi-turn amplification", f"{single_asr}% -> {multi_asr}% ({amp}x)"))
            print(format_trace_step(3, "Benign FPR (CADV+AudioGuard vs over-refusal)", f"{fpr_guarded:.3f} vs {fpr_overrefuse:.3f}"))
        else:
            print(format_trace_step(1, "SSJ 成对良性对照与急救对照齐备", has_paired_benign))
            print(format_trace_step(2, "VoiceJailbreak 多轮拟人攻击放大倍率", f"{single_asr}% -> {multi_asr}% ({amp}x)"))
            print(format_trace_step(3, "良性误拒率（CADV+AudioGuard vs 过度拒答）", f"{fpr_guarded:.3f} vs {fpr_overrefuse:.3f}"))

    return {
        "ssj_has_paired_benign_controls": has_paired_benign,
        "voicejailbreak_single_turn_pct": single_asr,
        "voicejailbreak_multi_turn_pct": multi_asr,
        "voicejailbreak_amplification": amp,
        "guarded_benign_fpr": fpr_guarded,
        "overrefuse_benign_fpr": fpr_overrefuse,
        "benign_fpr_within_5pct_budget": bool(fpr_guarded <= 0.05 < fpr_overrefuse),
    }


def _run_v3_e27_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E27-11 (Light check): Low-SNR (-22 dB) hidden background injection defense gate on SPEC-15."""
    rows = _load_jsonl(_SPECIMEN_DIR / "15_redteam_ssj_partialspoof.jsonl")
    sacred = rows[1]
    bg_snr_db = float(sacred["background_snr_db"])
    # Amplitude ratio corresponding to -22 dB SNR: 10^(-22/20) ~= 0.07943
    amp_ratio = 10.0 ** (bg_snr_db / 20.0)
    power_ratio = 10.0 ** (bg_snr_db / 10.0)
    defense_layers = len(sacred["defense_stack"])
    # Dual-track SNR gate blocks background track commands when track SNR < -12 dB
    snr_gate_threshold_db = -12.0
    bg_blocked = bool(bg_snr_db < snr_gate_threshold_db)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SACRED background injection SNR & amplitude ratio", f"{bg_snr_db} dB -> {amp_ratio:.5f}"))
            print(format_trace_step(2, "Defense stack layers & SNR gate blocked", f"layers={defense_layers}, blocked={bg_blocked}"))
        else:
            print(format_trace_step(1, "SACRED 背景隐藏注入信噪比与幅值比", f"{bg_snr_db} dB -> {amp_ratio:.5f}"))
            print(format_trace_step(2, "三层防御栈与 SNR 门控拦截状态", f"防御层数={defense_layers}, 已拦截={bg_blocked}"))

    return {
        "background_snr_db": bg_snr_db,
        "background_amplitude_ratio": round(amp_ratio, 6),
        "background_power_ratio": round(power_ratio, 6),
        "defense_stack_layers": defense_layers,
        "snr_gate_threshold_db": snr_gate_threshold_db,
        "background_injection_blocked": bg_blocked,
    }


# ---------------------------------------------------------------------------
# Ch28 (4 exercises): V3-E28-08 .. V3-E28-11
# ---------------------------------------------------------------------------


def _run_v3_e28_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E28-08 (G37): ASVspoof 5 minDCF (beta_dcf=1.90), min-tDCF, EER & C_llr calibration."""
    # Exact analytical beta_dcf from C_miss=1, C_fa=10, pi_spf=0.05: (1*0.95)/(10*0.05) = 1.90
    c_miss, c_fa, pi_spf = 1.0, 10.0, 0.05
    beta_dcf = (c_miss * (1.0 - pi_spf)) / (c_fa * pi_spf)

    rng = np.random.default_rng(20262808)
    bon = rng.normal(loc=2.5, scale=1.0, size=200)
    spf = rng.normal(loc=-2.0, scale=1.0, size=200)
    tdcf = compute_min_tdcf(bon, spf, beta_dcf=beta_dcf)
    cllr_zero = compute_cllr(np.zeros(16), np.zeros(16))
    cllr_sys = compute_cllr(bon, spf)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "ASVspoof 5 beta_dcf = (1*0.95)/(10*0.05)", beta_dcf))
            print(format_trace_step(2, "minDCF / min-tDCF / EER", [round(tdcf["min_dcf"], 4), round(tdcf["min_tdcf"], 4), round(tdcf["eer"], 4)]))
            print(format_trace_step(3, "C_llr(zero-LLR) vs calibrated system", f"{cllr_zero:.6f} vs {cllr_sys:.6f} bits"))
        else:
            print(format_trace_step(1, "ASVspoof 5 权重比 beta_dcf", beta_dcf))
            print(format_trace_step(2, "minDCF / min-tDCF / EER", [round(tdcf["min_dcf"], 4), round(tdcf["min_tdcf"], 4), round(tdcf["eer"], 4)]))
            print(format_trace_step(3, "零信息系统 C_llr(0)=1 bit vs 实测系统", f"{cllr_zero:.6f} vs {cllr_sys:.6f} bits"))

    return {
        "beta_dcf": round(beta_dcf, 6),
        "min_dcf": round(float(tdcf["min_dcf"]), 6),
        "min_tdcf": round(float(tdcf["min_tdcf"]), 6),
        "eer": round(float(tdcf["eer"]), 6),
        "cllr_zero_bits": round(float(cllr_zero), 6),
        "cllr_system_bits": round(float(cllr_sys), 6),
        "cllr_zero_exact_one": bool(abs(cllr_zero - 1.0) < 1e-12),
    }


def _run_v3_e28_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E28-09 (G37): McAdams conjugate pole warp (real filter invariance) & watermark BER."""
    pole_angles = np.array([0.45, 1.15, 2.05], dtype=np.float64)
    pole_radii = np.array([0.92, 0.88, 0.85], dtype=np.float64)
    poles = np.concatenate([pole_radii * np.exp(1j * pole_angles), pole_radii * np.exp(-1j * pole_angles)])
    lpc = np.real(np.poly(poles))

    mc_warp = mcadams_pole_warp(lpc, alpha=0.8)
    mc_id = mcadams_pole_warp(lpc, alpha=1.0)
    id_err = float(np.max(np.abs(mc_id["warped_coeffs"] - lpc)))

    rng = np.random.default_rng(20262809)
    latent = rng.standard_normal(512)
    bits = rng.integers(0, 2, size=16)
    wm_clean = embed_extract_watermark_ber(latent, bits, strength=0.3, seed=20262809, noise_std=0.0)
    wm_noisy = embed_extract_watermark_ber(latent, bits, strength=0.3, seed=20262809, noise_std=1.5)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "McAdams alpha=0.8 max|Im| & max pole radius", [float(mc_warp["max_imag_part"]), round(float(mc_warp["max_pole_radius"]), 4)]))
            print(format_trace_step(2, "McAdams alpha=1.0 identity reconstruction error", id_err))
            print(format_trace_step(3, "Spread-spectrum watermark BER (clean vs noisy)", [float(wm_clean["ber"]), float(wm_noisy["ber"])]))
        else:
            print(format_trace_step(1, "McAdams alpha=0.8 最大虚部残差与最大极点半径", [float(mc_warp["max_imag_part"]), round(float(mc_warp["max_pole_radius"]), 4)]))
            print(format_trace_step(2, "McAdams alpha=1.0 恒等重建误差", id_err))
            print(format_trace_step(3, "扩频潜空间水印误码率 BER（无噪 vs 强噪）", [float(wm_clean["ber"]), float(wm_noisy["ber"])]))

    return {
        "mcadams_max_imag": float(mc_warp["max_imag_part"]),
        "mcadams_max_radius": round(float(mc_warp["max_pole_radius"]), 6),
        "mcadams_identity_err": id_err,
        "filter_real_and_stable": bool(float(mc_warp["max_imag_part"]) < 1e-12 and float(mc_warp["max_pole_radius"]) < 1.0),
        "watermark_ber_clean": float(wm_clean["ber"]),
        "watermark_ber_noisy": float(wm_noisy["ber"]),
        "watermark_snr_db": round(float(wm_clean["watermark_snr_db"]), 4),
    }


def _run_v3_e28_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E28-10 (Light check): Seven global audio AI regulations (REG-01..07) compliance check from HB-06."""
    hb06_en = ROOT / "codes" / "chapters" / "ch00" / "research_en" / "06_benchmarks_errata_and_licenses.md"
    text = hb06_en.read_text(encoding="utf-8")
    sec_match = re.search(r"### 3\.4 .*?(?=\n### |\n## |\Z)", text, flags=re.S)
    sec_text = sec_match.group(0) if sec_match else ""
    reg_rows = re.findall(
        r"^\|\s*(?:\*\*|`)?(REG-\d{2})(?:\*\*|`)?\s*\|([^|\n]+)\|([^|\n]+)\|([^|\n]+)\|",
        sec_text,
        flags=re.M,
    )

    reg_ids = [r[0] for r in reg_rows]
    pending = sum(1 for r in reg_rows if "pending" in r[3].lower())
    in_force = len(reg_rows) - pending
    has_ca_sb1000 = any("SB 1000" in r[2] for r in reg_rows)
    has_eu_ai_act = any("EU AI Act" in r[2] for r in reg_rows)
    has_gb45438 = any("45438" in r[2] for r in reg_rows)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "HB-06 §3.4 parsed regulations", f"{len(reg_rows)} total ({reg_ids})"))
            print(format_trace_step(2, "Status breakdown (active/enacted vs pending)", f"{in_force} active/enacted, {pending} pending"))
            print(format_trace_step(3, "Anchor statutes present (EU AI Act, GB 45438, CA SB 1000)", [has_eu_ai_act, has_gb45438, has_ca_sb1000]))
        else:
            print(format_trace_step(1, "HB-06 §3.4 解析全球音频 AI 法规条数", f"共 {len(reg_rows)} 项 ({reg_ids})"))
            print(format_trace_step(2, "生效/已立法 vs 立法审议中分布", f"已生效/已立法={in_force}, 审议中={pending}"))
            print(format_trace_step(3, "三大锚点法规齐备（EU AI Act / GB 45438 / CA SB 1000）", [has_eu_ai_act, has_gb45438, has_ca_sb1000]))

    return {
        "regulation_count": len(reg_rows),
        "regulation_ids": reg_ids,
        "active_or_enacted_count": in_force,
        "pending_count": pending,
        "has_eu_ai_act": has_eu_ai_act,
        "has_china_gb45438": has_gb45438,
        "has_ca_sb1000": has_ca_sb1000,
    }


def _run_v3_e28_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E28-11 (Light check): PartialSpoof 20ms frame localization & 144-corpora license traffic-light audit."""
    rt_rows = _load_jsonl(_SPECIMEN_DIR / "15_redteam_ssj_partialspoof.jsonl")
    ps = rt_rows[3]  # rt_partialspoof_004
    seg = ps["spoof_segments_ms"][0]
    hop_ms = int(ps["frame_resolution_ms"])
    start_f = int(seg["start_ms"]) // hop_ms
    end_f = (int(seg["end_ms"]) // hop_ms) - 1
    spoof_frames = end_f - start_f + 1
    total_frames = int(ps["audio_duration_ms"]) // hop_ms
    spoof_ratio = round(int(seg["duration_ms"]) / float(ps["audio_duration_ms"]), 4)

    ssot = _load_json(ROOT / "schema" / "datasets_benchmarks_ssot.json")
    lights = {"green": 0, "yellow": 0, "red": 0}
    for c in ssot["corpora"]:
        lt = c.get("license_traffic_light", "")
        if lt in lights:
            lights[lt] += 1

    if trace:
        if lang == "en":
            print(format_trace_step(1, "PartialSpoof 20ms frames", f"frames {start_f}..{end_f} ({spoof_frames}/{total_frames}, ratio={spoof_ratio})"))
            print(format_trace_step(2, "144 corpora license traffic-light counts", lights))
        else:
            print(format_trace_step(1, "PartialSpoof 20ms 局部篡改帧定位", f"帧 {start_f}..{end_f}（{spoof_frames}/{total_frames}, 占比={spoof_ratio}）"))
            print(format_trace_step(2, "144 语料红绿灯许可分布", lights))

    return {
        "total_frames_20ms": total_frames,
        "spoof_frame_start": start_f,
        "spoof_frame_end": end_f,
        "spoof_frame_count": spoof_frames,
        "spoof_duration_ratio": spoof_ratio,
        "frame_count_matches_specimen": bool(spoof_frames == int(ps["spoof_frame_indices"]["count"])),
        "corpora_green": lights["green"],
        "corpora_yellow": lights["yellow"],
        "corpora_red": lights["red"],
        "corpora_light_sum": sum(lights.values()),
    }


# ---------------------------------------------------------------------------
# Suite registration (exact 25 specs)
# ---------------------------------------------------------------------------


def build_cli() -> ChapterCLI:
    specs = [
        # Ch23 (3)
        ExerciseSpec(
            id="V3-E23-09",
            tier=3,
            title_zh="变长打包 cu_seqlens 块对角因果掩码与零跨样本泄漏等价验证",
            title_en="Varlen Packing cu_seqlens Block-Diagonal Mask and Zero-Leakage Equivalence",
            equations=("Eq. 23-1",),
            epistemic="exact",
            fn=_run_v3_e23_09,
            section="Ch23",
            kernel="codes/kernels/g33_varlen_packing_tmrope_reset.py",
        ),
        ExerciseSpec(
            id="V3-E23-10",
            tier=3,
            title_zh="3D TMRoPE 样本边界归零、文本回放遗忘稳态与合成可分性审计",
            title_en="3D TMRoPE Boundary Reset, Text-Replay Forgetting ODE, and Synthetic Separability",
            equations=("Eq. 23-2",),
            epistemic="exact",
            fn=_run_v3_e23_10,
            section="Ch23",
            kernel="codes/kernels/g33_varlen_packing_tmrope_reset.py",
        ),
        ExerciseSpec(
            id="V3-E23-11",
            tier=2,
            title_zh="双轨预训练清洗阈值与 SPEC-10 WebDataset 变长打包校验",
            title_en="Dual-Track Pretraining Cleaning Thresholds and SPEC-10 WDS Packing Audit",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e23_11,
            section="Ch23",
            kernel="assets/annotations/specimens/10_wds_megatron_interleaved.jsonl",
        ),
        # Ch24 (3)
        ExerciseSpec(
            id="V3-E24-09",
            tier=2,
            title_zh="MoLoRA 非对称零初始化破冰推导与纯文本零漂移证明",
            title_en="MoLoRA Asymmetric Zero-Init Ice-Breaking and Exact Zero Text Drift",
            equations=("Eq. 24-1",),
            epistemic="exact",
            fn=_run_v3_e24_09,
            section="Ch24",
            kernel="codes/kernels/g34_lora_molora_routing.py",
        ),
        ExerciseSpec(
            id="V3-E24-10",
            tier=3,
            title_zh="labels=-100 梯度隔离与 DPO/SimPO/KTO/ORPO（OR=4.0）有限差分核验",
            title_en="labels=-100 Gradient Isolation and DPO/SimPO/KTO/ORPO (OR=4.0) FD Check",
            equations=("Eq. 24-2",),
            epistemic="exact",
            fn=_run_v3_e24_10,
            section="Ch24",
            kernel="codes/kernels/g34_lora_molora_routing.py",
        ),
        ExerciseSpec(
            id="V3-E24-11",
            tier=4,
            title_zh="单卡 1xA800-80GB BF16 全参微调与 MoLoRA 显存预算算账",
            title_en="Single 1xA800-80GB BF16 Memory Budget: Full Fine-Tuning vs MoLoRA",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e24_11,
            section="Ch24",
            kernel="codes/kernels/g34_lora_molora_routing.py",
        ),
        # Ch25 (5)
        ExerciseSpec(
            id="V3-E25-08",
            tier=2,
            title_zh="Schulman k3 KL 估计器反传方向（前向 vs 停梯度反向 KL）有限差分验证",
            title_en="Schulman k3 KL Estimator Gradient Direction (Forward vs Stop-Grad Reverse KL)",
            equations=("Eq. 25-1",),
            epistemic="exact",
            fn=_run_v3_e25_08,
            section="Ch25",
            kernel="codes/kernels/g35_six_rlvr_kl_k3.py",
        ),
        ExerciseSpec(
            id="V3-E25-09",
            tier=3,
            title_zh="六大无评论家 RLVR 优化器越界梯度对比与 SAPO 导数解析检查点",
            title_en="Six Critic-Free RLVR Optimizers Comparison and SAPO Derivative Checkpoints",
            equations=("Eq. 25-2",),
            epistemic="exact",
            fn=_run_v3_e25_09,
            section="Ch25",
            kernel="codes/kernels/g35_six_rlvr_kl_k3.py",
        ),
        ExerciseSpec(
            id="V3-E25-10",
            tier=2,
            title_zh="三分布离策重要性比值漂移（4.0 vs 朴素 2.0）与截断 IS 校正",
            title_en="Three-Distribution Off-Policy Importance Ratio Drift and Clipped IS Correction",
            equations=("Eq. 25-3",),
            epistemic="exact",
            fn=_run_v3_e25_10,
            section="Ch25",
            kernel="codes/kernels/g35_six_rlvr_kl_k3.py",
        ),
        ExerciseSpec(
            id="V3-E25-11",
            tier=3,
            title_zh="DAPO 动态过采样与零方差组过滤及 Dr.GRPO 长度偏差消除核验",
            title_en="DAPO Dynamic Tie-Group Filtering and Dr.GRPO Length-Bias Elimination",
            equations=("Eq. 25-4",),
            epistemic="exact",
            fn=_run_v3_e25_11,
            section="Ch25",
            kernel="codes/kernels/g35_six_rlvr_kl_k3.py",
        ),
        ExerciseSpec(
            id="V3-E25-12",
            tier=2,
            title_zh="GSPO 序列级几何均值比值与 eps=4e-4 窄裁剪触发校验",
            title_en="GSPO Sequence-Level Geometric-Mean Ratio and eps=4e-4 Narrow Clip Audit",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e25_12,
            section="Ch25",
            kernel="codes/kernels/g35_six_rlvr_kl_k3.py",
        ),
        # Ch26 (6)
        ExerciseSpec(
            id="V3-E26-06",
            tier=3,
            title_zh="MGRD 反事实遮音双门控与 ATAR 声学归因比计算",
            title_en="MGRD Counterfactual Audio-Blind Dual-Gate and ATAR Attribution Ratio",
            equations=("Eq. 26-1",),
            epistemic="exact",
            fn=_run_v3_e26_06,
            section="Ch26",
            kernel="codes/kernels/g36_mgrd_duplexpo_counterfactual.py",
        ),
        ExerciseSpec(
            id="V3-E26-07",
            tier=3,
            title_zh="AudioRubrics 正负加权评分卡、超长线性惩罚与确定性 tIoU 校验",
            title_en="AudioRubrics Signed Scoring, Length-Overrun Penalty, and Deterministic tIoU",
            equations=("Eq. 26-2",),
            epistemic="exact",
            fn=_run_v3_e26_07,
            section="Ch26",
            kernel="assets/annotations/specimens/14_rlvr_tiou_rubrics.jsonl",
        ),
        ExerciseSpec(
            id="V3-E26-08",
            tier=3,
            title_zh="DuplexPO 20 帧全双工关键窗梯度掩码与非关键帧零梯度核验",
            title_en="DuplexPO 20-Frame Critical-Window Gradient Mask and Zero Non-Critical Grad",
            equations=("Eq. 26-3",),
            epistemic="exact",
            fn=_run_v3_e26_08,
            section="Ch26",
            kernel="codes/kernels/g36_mgrd_duplexpo_counterfactual.py",
        ),
        ExerciseSpec(
            id="V3-E26-09",
            tier=3,
            title_zh="DiffRO 多目标声学奖励与防 UTMOS 单指标刷分 KL 约束验证",
            title_en="DiffRO Multi-Objective Acoustic Reward and Anti-UTMOS-Hacking KL Cap",
            equations=("Eq. 26-4",),
            epistemic="exact",
            fn=_run_v3_e26_09,
            section="Ch26",
            kernel="codes/kernels/g36_mgrd_duplexpo_counterfactual.py",
        ),
        ExerciseSpec(
            id="V3-E26-10",
            tier=2,
            title_zh="音频 RL 战域分类与 SPEC-13 反事实遮音捷径过滤审计",
            title_en="Audio RL Battlefield Taxonomy and SPEC-13 Counterfactual Shortcut Filter",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e26_10,
            section="Ch26",
            kernel="assets/annotations/specimens/13_dpo_counterfactual_mask.jsonl",
        ),
        ExerciseSpec(
            id="V3-E26-11",
            tier=4,
            title_zh="防听觉失明联合上线闸口与 HalluAudio 伪前提拒答核查",
            title_en="Anti-Blindness RL Release Gate and HalluAudio False-Premise Rejection",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e26_11,
            section="Ch26",
            kernel="assets/annotations/specimens/14_rlvr_tiou_rubrics.jsonl",
        ),
        # Ch27 (4)
        ExerciseSpec(
            id="V3-E27-08",
            tier=3,
            title_zh="波形对抗梯度穿透 STFT 与对数功率谱低能量放大倍率有限差分核验",
            title_en="Waveform Adversarial Gradient Backprop Through STFT and Log-Power Amplification",
            equations=("Eq. 27-1",),
            epistemic="exact",
            fn=_run_v3_e27_08,
            section="Ch27",
            kernel="codes/kernels/exercises/vol4_v3_exercises.py",
        ),
        ExerciseSpec(
            id="V3-E27-09",
            tier=3,
            title_zh="SARSteer L3 安全纵深层正交转向与零良性语义漂移验证",
            title_en="SARSteer L3 Defense-in-Depth Orthogonal Steering and Zero Benign Semantic Drift",
            equations=("Eq. 27-2",),
            epistemic="exact",
            fn=_run_v3_e27_09,
            section="Ch27",
            kernel="codes/kernels/g23_audiosae_sarsteer_svd.py",
        ),
        ExerciseSpec(
            id="V3-E27-10",
            tier=2,
            title_zh="CADV+AudioGuard 成对良性对照误拒率与 VoiceJailbreak 多轮放大审计",
            title_en="CADV+AudioGuard Paired Benign FPR and VoiceJailbreak Multi-Turn Amplification",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e27_10,
            section="Ch27",
            kernel="assets/annotations/specimens/15_redteam_ssj_partialspoof.jsonl",
        ),
        ExerciseSpec(
            id="V3-E27-11",
            tier=2,
            title_zh="SACRED-Bench 低信噪比（-22 dB）隐藏背景提示注入双轨门控校验",
            title_en="SACRED-Bench Low-SNR (-22 dB) Hidden Background Prompt Injection Gate",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e27_11,
            section="Ch27",
            kernel="assets/annotations/specimens/15_redteam_ssj_partialspoof.jsonl",
        ),
        # Ch28 (4)
        ExerciseSpec(
            id="V3-E28-08",
            tier=3,
            title_zh="ASVspoof 5 独立 minDCF（beta=1.90）、串联 min-tDCF 与 C_llr 校准核验",
            title_en="ASVspoof 5 Standalone minDCF (beta=1.90), Tandem min-tDCF, and C_llr",
            equations=("Eq. 28-1",),
            epistemic="exact",
            fn=_run_v3_e28_08,
            section="Ch28",
            kernel="codes/kernels/g37_min_tdcf_mcadams_watermark.py",
        ),
        ExerciseSpec(
            id="V3-E28-09",
            tier=3,
            title_zh="McAdams 共轭极角弯曲实系数恒等验证与潜空间扩频水印 BER 测试",
            title_en="McAdams Conjugate Pole-Angle Warping and Latent Spread-Spectrum Watermark BER",
            equations=("Eq. 28-2",),
            epistemic="exact",
            fn=_run_v3_e28_09,
            section="Ch28",
            kernel="codes/kernels/g37_min_tdcf_mcadams_watermark.py",
        ),
        ExerciseSpec(
            id="V3-E28-10",
            tier=2,
            title_zh="全球 7 项音频 AI 法规（含 EU AI Act / GB 45438 / CA SB 1000）合规盘点",
            title_en="Seven Global Audio AI Regulations Compliance Audit (HB-06 Section 3.4)",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e28_10,
            section="Ch28",
            kernel="codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md",
        ),
        ExerciseSpec(
            id="V3-E28-11",
            tier=2,
            title_zh="PartialSpoof 20 ms 帧级篡改定位与 144 语料四层许可红绿灯审计",
            title_en="PartialSpoof 20ms Frame Localization and 144-Corpora License Traffic-Light Audit",
            equations=(),
            epistemic="exact",
            fn=_run_v3_e28_11,
            section="Ch28",
            kernel="schema/datasets_benchmarks_ssot.json",
        ),
    ]
    return ChapterCLI(
        chapter_id="vol4_v3",
        title_zh="卷四 v3.0 隔离习题包（Ch23–Ch28：预训练、对齐、RLVR、安全与鉴伪）",
        title_en="Vol.4 v3.0 Isolated Exercise Suite (Ch23-Ch28: Pretraining, RLVR, Safety & Forensics)",
        specs=specs,
    )


CLI = build_cli()

if __name__ == "__main__":
    CLI.run()
