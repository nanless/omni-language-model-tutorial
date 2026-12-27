"""Chapter 3 runnable zero-GPU experiments E03-01 through E03-20.

Run from repository root:
    .venv/bin/python -m codes.chapters.ch03.chapter03_experiments
    .venv/bin/python -m codes.chapters.ch03.chapter03_experiments --list
    .venv/bin/python -m codes.chapters.ch03.chapter03_experiments --exercise E03-04 --trace
    .venv/bin/python -m codes.chapters.ch03.chapter03_experiments --tier 4 --lang en
    .venv/bin/python -m codes.chapters.ch03.chapter03_experiments --json
"""
from __future__ import annotations

from collections.abc import Sequence
import copy
from functools import lru_cache
import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.chapters.ch00.core.math_foundations import conv1d_receptive_field
from codes.chapters.ch03.core.vocoder_gan_flow import (
    boundary_click_metric,
    causal_conv1d_stack_stream,
    complementary_hann_fade,
    feature_matching_loss,
    gan_hinge_discriminator_loss,
    gan_hinge_generator_loss,
    istft_streaming_tail_samples,
    multi_resolution_stft_loss,
    snake_activation,
    stitch_chunks_hard_cut,
    stitch_chunks_ola_crossfade,
    streaming_latency_budget_ms,
    transposed_conv1d_overlap_profile,
    upsampling_chain_product,
)
from codes.chapters.ch03.core.vq_rvq_fsq import (
    bsq_encode_decode,
    codec_bitrate_bps,
    codebook_utilization_and_perplexity,
    ema_codebook_update,
    fsq_encode_decode,
    fsq_indices_to_codes,
    l2_normalized_vq,
    lfq_encode_decode,
    merge_acoustic_bigram,
    merge_frame_runs,
    rotation_trick_forward_backward,
    rvq_encode_decode,
    simvq_forward_backward,
    split_rvq_encode_decode,
    swap_time_codebook_axes,
    vq_nearest_neighbors,
    vq_ste_forward_backward,
    wavlm_cosine_distillation_loss,
)


def _fit_kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 10) -> np.ndarray:
    idx = rng.choice(x.shape[0], size=k, replace=False)
    centers = x[idx].copy()
    for _ in range(iters):
        assign, _ = vq_nearest_neighbors(x, centers)
        for c in range(k):
            members = x[assign == c]
            if members.size > 0:
                centers[c] = np.mean(members, axis=0)
    return centers


@lru_cache(maxsize=1)
def _ch03_rng_checkpoints() -> dict[str, dict[str, Any]]:
    """Snapshot canonical bit-generator states per exercise so standalone & full runs match bit-for-bit."""
    rng = np.random.default_rng(202603)
    snaps: dict[str, dict[str, Any]] = {}

    def _snap(eid: str) -> None:
        snaps[eid] = copy.deepcopy(rng.bit_generator.state)

    # E03-04 draws
    _snap("E03-04")
    cb_init = rng.standard_normal((32, 4)) * 0.4
    cb_init[4:] += 6.0
    data_drift = rng.standard_normal((160, 4)) * 0.5
    ema_cnt = np.zeros(32, dtype=np.float64)
    ema_sum = cb_init.copy() * 1e-3
    cb_ema = cb_init.copy()
    for _ in range(4):
        idx_cur, _ = vq_nearest_neighbors(data_drift, cb_ema)
        upd = ema_codebook_update(
            data_drift, idx_cur, ema_cnt, ema_sum, decay=0.8, dead_threshold=1.5, rng=rng
        )
        cb_ema, ema_cnt, ema_sum = upd["codebook"], upd["ema_count"], upd["ema_sum"]

    # E03-05 draws
    _snap("E03-05")
    rng.standard_normal((16, 4))

    # E03-07 draws
    _snap("E03-07")
    rng.standard_normal((24, 16))
    rng.standard_normal((16, 8))
    rng.standard_normal((32, 8))

    # E03-08 draws
    _snap("E03-08")
    z_rvq = rng.standard_normal((128, 8))
    rem = z_rvq.copy()
    for _ in range(8):
        cb_q = _fit_kmeans(rem, k=8, rng=rng, iters=8)
        _, q_vec = vq_nearest_neighbors(rem, cb_q)
        rem = rem - q_vec

    # E03-09 draws
    _snap("E03-09")
    rng.standard_normal((32, 8))
    rng.standard_normal((64, 13))
    rng.standard_normal((64, 6))

    # E03-10 draws
    _snap("E03-10")
    z_mimi = rng.standard_normal((64, 8))
    _fit_kmeans(z_mimi[:, :4], k=8, rng=rng, iters=8)
    ac_rem = z_mimi[:, 4:].copy()
    for _ in range(3):
        c = _fit_kmeans(ac_rem, k=8, rng=rng, iters=8)
        _, qv = vq_nearest_neighbors(ac_rem, c)
        ac_rem = ac_rem - qv

    # E03-14 draws
    _snap("E03-14")
    rng.standard_normal((3, 40))
    rng.standard_normal((4, 3, 3))
    rng.standard_normal(4)
    rng.standard_normal((2, 4, 3))
    rng.standard_normal(2)

    # E03-17 draws
    _snap("E03-17")
    return snaps


def _rng_for(eid: str) -> np.random.Generator:
    """Return a fresh Generator initialized to the exact canonical state for ``eid``."""
    rng = np.random.default_rng(0)
    rng.bit_generator.state = copy.deepcopy(_ch03_rng_checkpoints()[eid])
    return rng


def _build_mimi_split_rvq_fixture() -> tuple[np.ndarray, dict[str, Any]]:
    """Pure helper constructing the deterministic Mimi Split-RVQ latent & result (shared by E03-10 & E03-18)."""
    rng = _rng_for("E03-10")
    z_mimi = rng.standard_normal((64, 8))
    w_in_sem = np.vstack([np.eye(4), np.zeros((4, 4))])
    w_out_sem = np.hstack([np.eye(4), np.zeros((4, 4))])
    w_in_ac = np.vstack([np.zeros((4, 4)), np.eye(4)])
    w_out_ac = np.hstack([np.zeros((4, 4)), np.eye(4)])
    sem_cb = _fit_kmeans(z_mimi[:, :4], k=8, rng=rng, iters=8)
    ac_cbs = []
    ac_rem = z_mimi[:, 4:].copy()
    for _ in range(3):
        c = _fit_kmeans(ac_rem, k=8, rng=rng, iters=8)
        ac_cbs.append(c)
        _, qv = vq_nearest_neighbors(ac_rem, c)
        ac_rem = ac_rem - qv
    split_res = split_rvq_encode_decode(
        z_mimi, w_in_sem, w_out_sem, sem_cb, w_in_ac, w_out_ac, ac_cbs
    )
    return z_mimi, split_res


def _run_causal_stream_fixture() -> float:
    """Pure helper running the 2-layer dilated causal Conv1D ring-buffer check (shared by E03-14 & E03-18)."""
    rng = _rng_for("E03-14")
    x_stream = rng.standard_normal((3, 40))
    w1 = rng.standard_normal((4, 3, 3)) * 0.4
    b1 = rng.standard_normal(4) * 0.1
    w2 = rng.standard_normal((2, 4, 3)) * 0.4
    b2 = rng.standard_normal(2) * 0.1
    _, _, max_stream_err = causal_conv1d_stack_stream(
        x_stream,
        layers=[(w1, b1, 1), (w2, b2, 2)],
        chunk_sizes=[1, 3, 5, 7, 11, 13],
    )
    return max_stream_err


def _run_ola_vs_hard_fixture() -> tuple[float, dict[str, float], dict[str, float]]:
    """Pure helper running hard-cut vs complementary Hann OLA seam check (shared by E03-15 & E03-18)."""
    fs = 16000
    w_out, w_in = complementary_hann_fade(128)
    unity_err = float(np.max(np.abs((w_out + w_in) - 1.0)))
    hop = 640
    ovl = 128
    chunks_hard = []
    chunks_ola = []
    for ci in range(4):
        phase_err = 0.75 * (ci % 2)
        t_h = (np.arange(hop, dtype=np.float64) + ci * hop) / fs
        chunks_hard.append(0.7 * np.sin(2.0 * np.pi * 240.0 * t_h + phase_err))
        t_o = (np.arange(hop + ovl, dtype=np.float64) + ci * hop) / fs
        chunks_ola.append(0.7 * np.sin(2.0 * np.pi * 240.0 * t_o + phase_err))
    sig_hard, b_hard = stitch_chunks_hard_cut(chunks_hard)
    sig_ola, b_ola = stitch_chunks_ola_crossfade(chunks_ola, overlap_len=ovl)
    m_hard = boundary_click_metric(sig_hard, b_hard, window=8)
    m_ola = boundary_click_metric(sig_ola, b_ola, window=8)
    return unity_err, m_hard, m_ola


# ---------------------------------------------------------------------------
# Standalone per-exercise runners (E03-01 .. E03-20)
# ---------------------------------------------------------------------------


def _run_e03_01(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-01: Multi-Resolution STFT loss sensitivity (identical vs phase-shifted vs distorted)."""
    fs = 16000
    t_arr = np.arange(2048, dtype=np.float64) / fs
    y_clean = 0.6 * np.sin(2.0 * np.pi * 220.0 * t_arr) + 0.3 * np.sin(2.0 * np.pi * 880.0 * t_arr)
    y_phase = 0.6 * np.sin(2.0 * np.pi * 220.0 * t_arr + 0.8) + 0.3 * np.sin(2.0 * np.pi * 880.0 * t_arr - 1.1)
    y_env = 0.6 * np.sin(2.0 * np.pi * 220.0 * t_arr) + 0.12 * np.sin(2.0 * np.pi * 1200.0 * t_arr)
    loss_same = multi_resolution_stft_loss(y_clean, y_clean)
    loss_phase = multi_resolution_stft_loss(y_clean, y_phase)
    loss_env = multi_resolution_stft_loss(y_clean, y_env)
    sc_ratio = float(loss_env["sc_loss"] / loss_phase["sc_loss"])
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Identical waveform MR-STFT loss", round(float(loss_same["total_loss"]), 8)))
            print(format_trace_step(2, "Pure phase-shift (+0.8/-1.1 rad) MR-STFT", f"SC={loss_phase['sc_loss']:.4f}, total={loss_phase['total_loss']:.4f}"))
            print(format_trace_step(3, "Harmonic envelope distortion (880->1200 Hz)", f"SC={loss_env['sc_loss']:.4f}, total={loss_env['total_loss']:.4f}"))
        else:
            print(format_trace_step(1, "完全相同波形 MR-STFT 损失", round(float(loss_same["total_loss"]), 8)))
            print(format_trace_step(2, "纯相位偏移 (+0.8/-1.1 rad) MR-STFT", f"SC={loss_phase['sc_loss']:.4f}, total={loss_phase['total_loss']:.4f}（幅度谱近乎不敏感）"))
            print(format_trace_step(3, "谱包络畸变 (880->1200 Hz) MR-STFT", f"SC={loss_env['sc_loss']:.4f}, total={loss_env['total_loss']:.4f}"))
        print(format_trace_step(4, "SC(env) / SC(phase)", round(sc_ratio, 6)))
    return {
        "sc_ratio": sc_ratio,
        "identical_total": round(float(loss_same["total_loss"]), 8),
        "phase_shift_sc": round(float(loss_phase["sc_loss"]), 4),
        "phase_shift_total": round(float(loss_phase["total_loss"]), 4),
        "envelope_shift_sc": round(float(loss_env["sc_loss"]), 4),
        "envelope_shift_total": round(float(loss_env["total_loss"]), 4),
    }


def _run_e03_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-02: GAN Hinge (discriminator margin + codec generator hinge) & Feature Matching."""
    d_real = np.array([1.2, 0.8, 0.5, 1.5])
    d_fake_bad = np.array([-0.9, -0.4, -1.3, -0.2])
    d_fake_good = np.array([0.8, 0.9, 1.1, 0.7])
    fm_real = [np.array([[1.0, -2.0], [0.5, 1.5]]), np.array([[0.8, 0.2]])]
    fm_fake = [np.array([[0.9, -1.8], [0.6, 1.4]]), np.array([[0.7, 0.3]])]
    d_loss = gan_hinge_discriminator_loss(d_real, d_fake_bad)
    g_weak = gan_hinge_generator_loss(d_fake_bad, variant="codec_hinge")
    g_strong = gan_hinge_generator_loss(d_fake_good, variant="codec_hinge")
    fm_loss = feature_matching_loss(fm_real, fm_fake, normalize=True)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Discriminator hinge loss (weak generator)", round(d_loss, 6)))
            print(format_trace_step(2, "Codec generator hinge: weak G vs strong G", f"{g_weak:.6f} -> {g_strong:.6f}"))
            print(format_trace_step(3, "Normalized 2-layer L1 feature matching loss", round(fm_loss, 6)))
        else:
            print(format_trace_step(1, "判别器 Hinge 损失 (弱生成器)", round(d_loss, 6)))
            print(format_trace_step(2, "编解码生成器 Hinge 损失 (弱 -> 强)", f"{g_weak:.6f} -> {g_strong:.6f}"))
            print(format_trace_step(3, "双层归一化 L1 特征匹配损失", round(fm_loss, 6)))
    return {
        "d_loss_weak_g": round(d_loss, 6),
        "g_loss_weak_codec_hinge": round(g_weak, 6),
        "g_loss_strong_codec_hinge": round(g_strong, 6),
        "fm_loss_norm": round(fm_loss, 6),
    }


def _run_e03_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-03: VQ-VAE STE forward equality & analytical vs numerical commitment gradient."""
    ze_toy = np.array([[1.2, -0.7], [-0.8, 0.9]])
    cb_toy = np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]])
    g_out = np.array([[0.5, -0.25], [0.1, 0.4]])
    vq_res = vq_ste_forward_backward(ze_toy, cb_toy, g_out, beta=0.25)
    eps_fd = 1e-6
    ze_p = ze_toy.copy(); ze_p[0, 0] += eps_fd
    ze_m = ze_toy.copy(); ze_m[0, 0] -= eps_fd
    fd_grad = (
        float(vq_ste_forward_backward(ze_p, cb_toy, g_out, beta=0.25)["loss_commitment"])
        - float(vq_ste_forward_backward(ze_m, cb_toy, g_out, beta=0.25)["loss_commitment"])
    ) / (2.0 * eps_fd)
    grad_err = abs(float(vq_res["grad_z_e_commit"][0, 0]) - fd_grad)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Nearest-neighbor indices & STE forward equality", f"idx={vq_res['indices'].tolist()}, max|z_q_ste - z_q|={float(np.max(np.abs(vq_res['z_q_ste'] - vq_res['z_q']))):.1e}"))
            print(format_trace_step(2, "Codebook & commitment MSE (beta=0.25)", f"L_cb={vq_res['loss_codebook']:.6f}, L_cmt={vq_res['loss_commitment']:.6f}"))
            print(format_trace_step(3, "Commitment grad analytic vs central FD", f"analytic={vq_res['grad_z_e_commit'][0,0]:.8f}, fd={fd_grad:.8f}, err={grad_err:.2e}"))
        else:
            print(format_trace_step(1, "最近邻索引与 STE 前向严格等价性", f"idx={vq_res['indices'].tolist()}, max|z_q_ste - z_q|={float(np.max(np.abs(vq_res['z_q_ste'] - vq_res['z_q']))):.1e}"))
            print(format_trace_step(2, "码本损失与承诺损失 (beta=0.25)", f"L_cb={vq_res['loss_codebook']:.6f}, L_cmt={vq_res['loss_commitment']:.6f}"))
            print(format_trace_step(3, "承诺损失解析梯度 vs 中心有限差分", f"解析={vq_res['grad_z_e_commit'][0,0]:.8f}, 差分={fd_grad:.8f}, 误差={grad_err:.2e}"))
    return {
        "indices": vq_res["indices"].tolist(),
        "forward_ste_diff": float(np.max(np.abs(vq_res["z_q_ste"] - vq_res["z_q"]))),
        "loss_codebook": round(float(vq_res["loss_codebook"]), 6),
        "commit_grad_err": grad_err,
    }


def _run_e03_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-04: Codebook collapse under drift vs EMA + dead-code expiration reset."""
    rng = _rng_for("E03-04")
    vocab = 32
    dim = 4
    cb_init = rng.standard_normal((vocab, dim)) * 0.4
    cb_init[4:] += 6.0  # Simulate 28 poorly initialized codes outside data manifold
    data_drift = rng.standard_normal((160, dim)) * 0.5
    idx_vanilla, _ = vq_nearest_neighbors(data_drift, cb_init)
    stat_before = codebook_utilization_and_perplexity(idx_vanilla, vocab)
    if trace:
        if lang == "en":
            print(format_trace_step(0, "Vanilla VQ (no reset, 28 codes stranded at +6.0)", f"active={int(stat_before['active_codes'])}/{vocab} ({stat_before['utilization']*100:.1f}%), PPL={stat_before['perplexity']:.3f}"))
        else:
            print(format_trace_step(0, "朴素 VQ（无复活，28 码字初始化在 +6.0 荒漠区）", f"活跃={int(stat_before['active_codes'])}/{vocab} ({stat_before['utilization']*100:.1f}%), 困惑度={stat_before['perplexity']:.3f}"))
    ema_cnt = np.zeros(vocab, dtype=np.float64)
    ema_sum = cb_init.copy() * 1e-3
    cb_ema = cb_init.copy()
    total_resets = 0
    for step in range(4):
        idx_cur, _ = vq_nearest_neighbors(data_drift, cb_ema)
        upd = ema_codebook_update(
            data_drift, idx_cur, ema_cnt, ema_sum, decay=0.8, dead_threshold=1.5, rng=rng
        )
        cb_ema = upd["codebook"]
        ema_cnt = upd["ema_count"]
        ema_sum = upd["ema_sum"]
        total_resets += int(upd["n_reset"])
        if trace:
            idx_s, _ = vq_nearest_neighbors(data_drift, cb_ema)
            st_s = codebook_utilization_and_perplexity(idx_s, vocab)
            lbl = f"EMA Step {step + 1} (reset={int(upd['n_reset'])})" if lang == "en" else f"EMA 第 {step + 1} 步 (复活 {int(upd['n_reset'])} 死码)"
            print(format_trace_step(step + 1, lbl, f"active={int(st_s['active_codes'])}/{vocab} ({st_s['utilization']*100:.1f}%), PPL={st_s['perplexity']:.3f}"))
    idx_after, _ = vq_nearest_neighbors(data_drift, cb_ema)
    stat_after = codebook_utilization_and_perplexity(idx_after, vocab)
    return {
        "util_before": round(stat_before["utilization"], 4),
        "ppl_before": round(stat_before["perplexity"], 3),
        "util_after": round(stat_after["utilization"], 4),
        "ppl_after": round(stat_after["perplexity"], 3),
        "total_resets": total_resets,
    }


def _run_e03_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-05: SimVQ linear reparameterization C_eff = C @ W (global update when only 1 code fires)."""
    rng = _rng_for("E03-05")
    basis_c = rng.standard_normal((16, 4))
    proj_w = np.eye(4, dtype=np.float64)
    z_single = basis_c[0:1] + np.array([[0.25, -0.15, 0.10, -0.20]])
    sim_res = simvq_forward_backward(z_single, basis_c, proj_w, np.ones_like(z_single), beta=0.25)
    direct_nonzero = int(np.sum(np.linalg.norm(sim_res["grad_c_eff_direct"], axis=1) > 1e-12))
    w_updated = proj_w - 0.5 * sim_res["grad_w"]
    c_eff_delta = np.linalg.norm((basis_c @ w_updated) - sim_res["c_eff"], axis=1)
    coupled_moved = int(np.sum(c_eff_delta > 1e-12))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Direct VQ nonzero rows when only code 0 fires", f"{direct_nonzero}/16"))
            print(format_trace_step(2, "SimVQ rows moved after 1 step on W (C_eff = C @ W)", f"{coupled_moved}/16 (100% globally coupled)"))
        else:
            print(format_trace_step(1, "仅 0 号码字命中时，直接 VQ 更新行数", f"{direct_nonzero}/16"))
            print(format_trace_step(2, "SimVQ 更新共享投影矩阵 W 后联动移动码字数", f"{coupled_moved}/16（全体码字协同旋转！）"))
    return {
        "direct_vq_updated_codes": direct_nonzero,
        "simvq_coupled_moved_codes": coupled_moved,
        "vocab_size": 16,
    }


def _run_e03_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-06: Rotation Trick (Fifty et al., ICLR 2025) exact orthogonality & forward equivalence."""
    ze_rot = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, -0.5]])
    zq_rot = np.array([[0.0, 1.5, 0.0], [-0.5, 1.2, 0.8]])
    g_rot = np.array([[1.0, 0.0, 0.0], [0.3, -0.7, 0.2]])
    rot_res = rotation_trick_forward_backward(ze_rot, zq_rot, g_rot)
    r0 = rot_res["rotations"][0]
    ortho_err = float(np.max(np.abs(r0.T @ r0 - np.eye(3))))
    fwd_err = float(np.max(np.abs(rot_res["z_q_rot"] - zq_rot)))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "SO(3) orthogonality ||R^T R - I||_inf & forward err", f"ortho={ortho_err:.2e}, fwd={fwd_err:.2e}"))
            print(format_trace_step(2, "Frame-0 scale lambda=||z_q||/||z_e|| & rotated grad", f"lambda={rot_res['scales'][0]:.4f}, grad={np.round(rot_res['grad_z_e'][0], 6).tolist()}"))
        else:
            print(format_trace_step(1, "SO(3) 正交误差 ||R^T R - I||_inf 与前向等价误差", f"正交={ortho_err:.2e}, 前向={fwd_err:.2e}"))
            print(format_trace_step(2, "第 0 帧模长比 lambda 与旋转反传梯度", f"lambda={rot_res['scales'][0]:.4f}, grad={np.round(rot_res['grad_z_e'][0], 6).tolist()}"))
    return {
        "ortho_err": ortho_err,
        "forward_err": fwd_err,
        "scale_frame0": round(float(rot_res["scales"][0]), 6),
        "grad_frame0": [round(float(v), 6) for v in rot_res["grad_z_e"][0]],
    }


def _run_e03_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-07: Factorized L2-normalized VQ (DAC) unit-sphere identity & scale invariance."""
    rng = _rng_for("E03-07")
    z_l2 = rng.standard_normal((24, 16))
    w_in = rng.standard_normal((16, 8)) / math.sqrt(16)
    cb_l2 = rng.standard_normal((32, 8))
    res_1x = l2_normalized_vq(z_l2, cb_l2, w_in=w_in)
    res_5x = l2_normalized_vq(5.0 * z_l2, cb_l2, w_in=w_in)
    euclid_check = np.sum((res_1x["u_hat"][:, None, :] - res_1x["cb_hat"][None, :, :]) ** 2, axis=-1)
    sphere_err = float(np.max(np.abs(euclid_check - res_1x["sq_dists"])))
    scale_match = bool(np.array_equal(res_1x["indices"], res_5x["indices"]))
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Unit-sphere identity max ||u-e||^2 - (2 - 2<u,e>)", sphere_err))
            print(format_trace_step(2, "Scale invariance (1x vs 5x latent indices identical)", scale_match))
        else:
            print(format_trace_step(1, "单位球面恒等式误差 ||u-e||^2 - (2 - 2<u,e>)", sphere_err))
            print(format_trace_step(2, "5 倍幅值缩放索引严格不变性", scale_match))
    return {
        "sphere_identity_err": sphere_err,
        "scale_invariant_match": scale_match,
    }


def _run_e03_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-08: Multi-stage RVQ residual energy decay & quantizer dropout (Q=1, 2, 4, 8)."""
    rng = _rng_for("E03-08")
    z_rvq = rng.standard_normal((128, 8))
    rvq_cbs = []
    rem = z_rvq.copy()
    for _ in range(8):
        cb_q = _fit_kmeans(rem, k=8, rng=rng, iters=8)
        rvq_cbs.append(cb_q)
        _, q_vec = vq_nearest_neighbors(rem, cb_q)
        rem = rem - q_vec
    rvq_full = rvq_encode_decode(z_rvq, rvq_cbs, active_quantizers=8)
    rvq_q4 = rvq_encode_decode(z_rvq, rvq_cbs, active_quantizers=4)
    tokens_qt = swap_time_codebook_axes(rvq_full["indices"])
    snrs = [round(rvq_full["stage_snr_db"][q - 1], 3) for q in (1, 2, 4, 8)]
    if trace:
        if lang == "en":
            print(format_trace_step(1, "RVQ SNR progression (Q=1, 2, 4, 8)", snrs, unit="dB"))
            print(format_trace_step(2, "N9 axis bridge (T, Q) -> (Q, T)", f"{rvq_full['indices'].shape} -> {tokens_qt.shape}"))
        else:
            print(format_trace_step(1, "8 级 RVQ 重建信噪比递进 (Q=1, 2, 4, 8)", snrs, unit="dB"))
            print(format_trace_step(2, "N9 张量轴序桥接 (T, Q) -> (Q, T)", f"{rvq_full['indices'].shape} -> {tokens_qt.shape}"))
    return {
        "snr_q1_q2_q4_q8_db": snrs,
        "truncation_q4_matches_full_stage4": abs(rvq_q4["stage_mse"][-1] - rvq_full["stage_mse"][3]) < 1e-12,
        "swapped_shape_qt": list(tokens_qt.shape),
    }


def _run_e03_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-09: 8D FSQ, 6D LFQ and 13D BSQ. Extensions use mixed radices, 16D LFQ and 18D BSQ."""
    rng = _rng_for("E03-09")
    fsq_1k_levels = [8, 5, 5, 5]
    fsq_4k_levels = [7, 5, 5, 5, 5]
    z_raw_8d = rng.standard_normal((32, 8)) * 1.4
    fsq_1k = fsq_encode_decode(z_raw_8d[:, :4], fsq_1k_levels)
    fsq_4k = fsq_encode_decode(z_raw_8d[:, :5], fsq_4k_levels)
    rt_1k = float(np.max(np.abs(fsq_indices_to_codes(fsq_1k["token_ids"], fsq_1k_levels) - fsq_1k["codes"])))
    rt_4k = float(np.max(np.abs(fsq_indices_to_codes(fsq_4k["token_ids"], fsq_4k_levels) - fsq_4k["codes"])))
    roundtrip_err = max(rt_1k, rt_4k)

    z_b13 = rng.standard_normal((64, 13))
    z_l6 = rng.standard_normal((64, 6)) * 2.0
    # Main exercise. Reuse these draws so the mixed-radix extensions keep their original inputs.
    fsq3 = fsq_encode_decode(z_raw_8d, [3] * 8)
    fsq4 = fsq_encode_decode(z_raw_8d, [4] * 8)
    decoded = fsq_indices_to_codes(fsq4["token_ids"], [4] * 8)
    bsq13 = bsq_encode_decode(z_b13)
    signs = 2.0 * ((np.arange(64)[:, None] >> np.arange(6)) & 1) - 1.0
    balanced = lfq_encode_decode(2.0 * signs, gamma=1.0)
    collapsed = lfq_encode_decode(np.full((64, 6), 2.0), gamma=1.0)
    primary = {
        "fsq_3x8_vocab": int(fsq3["vocab_size"]),
        "fsq_4x8_vocab": int(fsq4["vocab_size"]),
        "neucodec_50hz_bps": codec_bitrate_bps(50.0, [int(fsq4["vocab_size"])]),
        "neucodec_roundtrip_err": float(np.max(np.abs(decoded - fsq4["codes"]))),
        "bsq_l13_max_sq_err": float(bsq13["max_sq_error"]),
        "bsq_l13_bound": float(bsq13["theoretical_bound"]),
        "lfq_6d_balanced_loss": float(balanced["entropy_loss"]),
        "lfq_6d_collapsed_loss": float(collapsed["entropy_loss"]),
    }
    z_b18 = np.hstack([z_b13, z_l6[:, :5]])
    bsq_res = bsq_encode_decode(z_b18)
    e1_18 = np.zeros((1, 18), dtype=np.float64)
    e1_18[0, 0] = 1.0
    bsq_axis_worst = bsq_encode_decode(e1_18)
    bsq_min_cos = 1.0 / math.sqrt(18.0)
    bsq_max_chord = math.sqrt(2.0 * (1.0 - bsq_min_cos))

    z_lfq16 = np.hstack([z_l6, z_b13[:, :10]])
    lfq_uniform = lfq_encode_decode(z_lfq16, gamma=1.0)
    lfq_collapsed = lfq_encode_decode(np.ones((64, 16)) * 2.0, gamma=1.0)
    bps_fsq_1k = codec_bitrate_bps(25.0, [int(fsq_1k["vocab_size"])])
    bps_fsq_4k = codec_bitrate_bps(50.0, [int(fsq_4k["vocab_size"])])
    bps_lfq16 = codec_bitrate_bps(12.5, [2 ** 16])
    bps_bsq18 = codec_bitrate_bps(25.0, [2 ** 18])
    if trace:
        print(format_trace_step(1, "FSQ 8D / BSQ 13D / LFQ 6D",
                                ", ".join(f"{key}={value:.7g}" for key, value in primary.items())))
        if lang == "en":
            print(format_trace_step(2, "Mentzer FSQ [8,5,5,5]@25Hz & [7,5,5,5,5]@50Hz", f"V1={fsq_1k['vocab_size']} ({bps_fsq_1k:.4f} bps), V2={fsq_4k['vocab_size']} ({bps_fsq_4k:.4f} bps), err={roundtrip_err}"))
            print(format_trace_step(3, "LFQ 16-bit@12.5Hz & BSQ L=18@25Hz", f"LFQ={bps_lfq16:.1f} bps (V=65536), BSQ={bps_bsq18:.1f} bps (V=262144, chord<={bsq_max_chord:.6f}, sq<={bsq_res['theoretical_bound']:.6f})"))
            print(format_trace_step(4, "LFQ 16-bit entropy regularizer (active vs collapsed)", f"{lfq_uniform['entropy_loss']:.4f} < {lfq_collapsed['entropy_loss']:.4f}"))
        else:
            print(format_trace_step(2, "Mentzer 奇偶混合 FSQ [8,5,5,5]@25Hz 与 [7,5,5,5,5]@50Hz", f"V1={fsq_1k['vocab_size']} ({bps_fsq_1k:.4f} bps), V2={fsq_4k['vocab_size']} ({bps_fsq_4k:.4f} bps), 回环误差={roundtrip_err}"))
            print(format_trace_step(3, "LFQ 16-bit@12.5Hz 与 BSQ L=18@25Hz", f"LFQ={bps_lfq16:.1f} bps (V=65536), BSQ={bps_bsq18:.1f} bps (V=262144, 最坏弦长={bsq_max_chord:.6f}, 平方误差界={bsq_res['theoretical_bound']:.6f})"))
            print(format_trace_step(4, "LFQ 16-bit 熵正则对比 (均匀活跃 vs 坍缩常量)", f"{lfq_uniform['entropy_loss']:.4f} < {lfq_collapsed['entropy_loss']:.4f}"))
    return {
        **primary,
        "fsq_8555_levels": fsq_1k_levels,
        "fsq_8555_vocab": int(fsq_1k["vocab_size"]),
        "fsq_8555_bps_25hz": round(bps_fsq_1k, 4),
        "fsq_75555_levels": fsq_4k_levels,
        "fsq_75555_vocab": int(fsq_4k["vocab_size"]),
        "fsq_75555_bps_50hz": round(bps_fsq_4k, 4),
        "fsq_roundtrip_err": roundtrip_err,
        "lfq_16bit_vocab": 65536,
        "lfq_16bit_bps_12p5hz": round(bps_lfq16, 4),
        "bsq_l18_vocab": 262144,
        "bsq_l18_bps_25hz": round(bps_bsq18, 4),
        "bsq_l18_min_cos": round(bsq_min_cos, 6),
        "bsq_l18_max_chord": round(bsq_max_chord, 6),
        "bsq_l18_max_sq_err": round(float(bsq_res["max_sq_error"]), 6),
        "bsq_l18_axis_worst_sq_err": round(float(bsq_axis_worst["max_sq_error"]), 6),
        "bsq_l18_bound": round(float(bsq_res["theoretical_bound"]), 6),
        "lfq_uniform_lt_collapsed": bool(lfq_uniform["entropy_loss"] < lfq_collapsed["entropy_loss"]),
    }


def _run_e03_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-10: Mimi pre-attention RF vs simplified 5L & EnCodec (S=320, 75 Hz, 1438 samples)."""
    mimi_layers = [(7, 1, 1)]
    for stride in (4, 5, 6, 8):
        mimi_layers.extend([(3, 1, 1), (2 * stride, stride, 1)])
    mimi_layers.append((3, 1, 1))
    mimi_stride, mimi_rf = conv1d_receptive_field(mimi_layers)
    simple_stride, simple_rf = conv1d_receptive_field([(2 * s, s, 1) for s in (4, 5, 6, 8, 2)])
    geometry = {
        "mimi_pre_stride": mimi_stride,
        "mimi_pre_rf_samples": mimi_rf,
        "mimi_pre_hz": 24000.0 / mimi_stride,
        "mimi_total_stride": 2 * mimi_stride,
        "mimi_total_hz": 24000.0 / (2 * mimi_stride),
        "simplified_5l_stride": simple_stride,
        "simplified_5l_rf_samples": simple_rf,
    }
    encodec_seanet_10l = [
        (7, 1, 1),
        (3, 1, 1), (4, 2, 1),
        (3, 1, 1), (8, 4, 1),
        (3, 1, 1), (10, 5, 1),
        (3, 1, 1), (16, 8, 1),
        (3, 1, 1),
    ]
    enc_stride, enc_rf = conv1d_receptive_field(encodec_seanet_10l)
    z_mimi, split_res = _build_mimi_split_rvq_fixture()
    proj_p = np.vstack([np.eye(4), np.zeros((4, 4))])
    wavlm_tgt = z_mimi[:, :4]
    distill_loss = wavlm_cosine_distillation_loss(split_res["z_sem_hat"], proj_p, wavlm_tgt)
    if trace:
        print(format_trace_step(1, "Mimi / 5L", ", ".join(f"{k}={v}" for k, v in geometry.items())))
        if lang == "en":
            print(format_trace_step(2, "EnCodec 24 kHz 10L causal SEANet (strides 2x4x5x8)", f"S={enc_stride} ({24000.0/enc_stride:.1f} Hz), RF={enc_rf} smp ({enc_rf/24.0:.4f} ms)"))
            print(format_trace_step(3, "Parallel Split-RVQ recon MSE & WavLM cosine loss", f"MSE={split_res['recon_mse']:.6f}, L_distill={distill_loss:.6f}"))
        else:
            print(format_trace_step(2, "EnCodec 24 kHz 10层因果 SEANet (步幅 2x4x5x8)", f"S={enc_stride} ({24000.0/enc_stride:.1f} Hz), 感受野={enc_rf} 点 ({enc_rf/24.0:.4f} ms)"))
            print(format_trace_step(3, "并行 Split-RVQ 重建 MSE 与 WavLM 余弦蒸馏损失", f"MSE={split_res['recon_mse']:.6f}, L_distill={distill_loss:.6f}"))
    return {
        **geometry,
        "encodec_seanet_stride": enc_stride,
        "encodec_hz": round(24000.0 / enc_stride, 4),
        "encodec_rf_samples": enc_rf,
        "encodec_rf_ms": round(enc_rf / 24.0, 4),
        "split_rvq_mse": round(float(split_res["recon_mse"]), 6),
        "wavlm_cosine_distill_loss": round(distill_loss, 6),
    }


def _run_e03_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-11: Mimi variable-truncation Q in {32, 16, 8, 6} payload & semantic-share audit."""
    r_32 = codec_bitrate_bps(12.5, [2048] * 32)
    r_16 = codec_bitrate_bps(12.5, [2048] * 16)
    r_8 = codec_bitrate_bps(12.5, [2048] * 8)
    r_6 = codec_bitrate_bps(12.5, [2048] * 6)
    r_sem = codec_bitrate_bps(12.5, [2048])
    rates = {
        "qwen3_tts_12hz_bps": codec_bitrate_bps(12.5, [2048] * 16),
        "single_codec_bps": codec_bitrate_bps(24000.0 / 1024, [8192]),
        "s3tokenizer_bps": codec_bitrate_bps(25.0, [3 ** 8]),
        "s3tokenizer_fixed_bps": 25.0 * math.ceil(math.log2(3 ** 8)),
        "focalcodec_bps": codec_bitrate_bps(12.5, [2 ** 13]),
        "tadicodec_6hz_bps": round(codec_bitrate_bps(6.25, [2 ** 14]), 4),
    }
    res = {
        **rates,
        "mimi_32cb_kbps": round(r_32 / 1000.0, 4),
        "mimi_16cb_kbps": round(r_16 / 1000.0, 4),
        "mimi_8cb_kbps": round(r_8 / 1000.0, 4),
        "mimi_6cb_kbps": round(r_6 / 1000.0, 4),
        "mimi_32cb_bytes_per_s": round(r_32 / 8.0, 2),
        "mimi_16cb_bytes_per_s": round(r_16 / 8.0, 2),
        "mimi_8cb_bytes_per_s": round(r_8 / 8.0, 2),
        "sem_share_q32_pct": round(100.0 * r_sem / r_32, 4),
        "sem_share_q16_pct": round(100.0 * r_sem / r_16, 4),
        "sem_share_q8_pct": round(100.0 * r_sem / r_8, 4),
    }
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Mimi Q=32 / 16 / 8 / 6 @ 12.5 Hz", f"{res['mimi_32cb_kbps']} / {res['mimi_16cb_kbps']} / {res['mimi_8cb_kbps']} / {res['mimi_6cb_kbps']} kbps"))
            print(format_trace_step(2, "Qwen3-TTS / Single / S3 / Focal / TaDi (bps)", rates))
            print(format_trace_step(3, "Payload B/s & semantic CB0 share (Q=32/16/8)", f"{res['mimi_32cb_bytes_per_s']}/{res['mimi_16cb_bytes_per_s']}/{res['mimi_8cb_bytes_per_s']} B/s | sem={res['sem_share_q32_pct']}%/{res['sem_share_q16_pct']}%/{res['sem_share_q8_pct']}%"))
        else:
            print(format_trace_step(1, "Mimi 12.5 Hz 截断码本 Q=32/16/8/6 码率", f"{res['mimi_32cb_kbps']} / {res['mimi_16cb_kbps']} / {res['mimi_8cb_kbps']} / {res['mimi_6cb_kbps']} kbps"))
            print(format_trace_step(2, "Qwen3-TTS 与四款单流分词器理论码率 (bps)", rates))
            print(format_trace_step(3, "每秒载荷字节与语义第 0 层占比 (Q=32/16/8)", f"{res['mimi_32cb_bytes_per_s']}/{res['mimi_16cb_bytes_per_s']}/{res['mimi_8cb_bytes_per_s']} B/s | 语义占比={res['sem_share_q32_pct']}%/{res['sem_share_q16_pct']}%/{res['sem_share_q8_pct']}%"))
    return res


def _run_e03_12(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-12: Ultra-low fixed frame rate latency floor vs VFR merging & Acoustic BPE compression."""
    frame_rates = [50.0, 25.0, 12.5, 6.25, 5.0]
    floor_ms = {f"{fr:g}Hz": round(1000.0 / fr, 2) for fr in frame_rates}
    seq_fixed = [0, 0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 4, 5, 5, 0, 0, 0, 6, 7]
    vfr_units = merge_frame_runs(seq_fixed, max_run=4)
    tok_seq = [1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3]
    merged_seq = merge_acoustic_bigram(tok_seq, pair=(1, 2), new_id=100)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Fixed-rate algorithmic floor 1000/f_r", floor_ms))
            print(format_trace_step(2, f"VFR run-length merge ({len(seq_fixed)} -> {len(vfr_units)} units)", f"ratio={len(seq_fixed)/len(vfr_units):.4f}x"))
            print(format_trace_step(3, f"Acoustic BPE bigram (1,2)->100 ({len(tok_seq)} -> {len(merged_seq)} tokens)", f"ratio={len(tok_seq)/len(merged_seq):.4f}x"))
        else:
            print(format_trace_step(1, "固定帧率单帧物理延迟底线 1000/f_r (ms)", floor_ms))
            print(format_trace_step(2, f"变帧率 (VFR) 游程合并 ({len(seq_fixed)} -> {len(vfr_units)} 单元)", f"序列压缩比={len(seq_fixed)/len(vfr_units):.4f}x"))
            print(format_trace_step(3, f"声学 BPE 二元组 (1,2)->100 合并 ({len(tok_seq)} -> {len(merged_seq)} 步)", f"序列压缩比={len(tok_seq)/len(merged_seq):.4f}x"))
    return {
        "frame_floor_ms": floor_ms,
        "vfr_compression_ratio": round(len(seq_fixed) / len(vfr_units), 4),
        "bpe_compression_ratio": round(len(tok_seq) / len(merged_seq), 4),
    }


def _run_e03_13(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-13: Transposed Conv1D checkerboard aliasing vs divisible kernel & Snake activation."""
    prof_bad = transposed_conv1d_overlap_profile(n_in=8, kernel_size=5, stride=2)
    prof_good = transposed_conv1d_overlap_profile(n_in=8, kernel_size=4, stride=2)
    interior_bad = prof_bad[4:-4]
    interior_good = prof_good[4:-4]
    x_sn = np.linspace(-2.0, 2.0, 9)
    y_sn = snake_activation(x_sn, alpha=2.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "k=5, s=2 interior overlap (checkerboard!)", interior_bad.astype(int).tolist()))
            print(format_trace_step(2, "k=4, s=2 interior overlap (uniform)", interior_good.astype(int).tolist()))
            print(format_trace_step(3, "BigVGAN Snake(x, alpha=2.0) monotone check", f"f(0)={y_sn[4]:.6f}, strictly_inc={bool(np.all(np.diff(y_sn) > 0.0))}"))
        else:
            print(format_trace_step(1, "不可整除转置卷积 k=5, s=2 内部重叠计数（棋盘格混叠）", interior_bad.astype(int).tolist()))
            print(format_trace_step(2, "可整除转置卷积 k=4, s=2 内部重叠计数（均匀平滑）", interior_good.astype(int).tolist()))
            print(format_trace_step(3, "BigVGAN Snake(x, alpha=2.0) 周期激活单调性", f"f(0)={y_sn[4]:.6f}, 严格单调递增={bool(np.all(np.diff(y_sn) > 0.0))}"))
    return {
        "uneven_k5_s2_interior_min_max": [float(np.min(interior_bad)), float(np.max(interior_bad))],
        "divisible_k4_s2_interior_min_max": [float(np.min(interior_good)), float(np.max(interior_good))],
        "snake_zero_point": round(float(y_sn[4]), 6),
        "snake_monotone_nonneg_deriv": bool(np.all(np.diff(y_sn) > 0.0)),
    }


def _run_e03_14(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-14: Causal Conv1D 2-layer dilated ring-buffer streaming vs offline exact equivalence."""
    max_stream_err = _run_causal_stream_fixture()
    tail_len = istft_streaming_tail_samples(1024, 256)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Irregular chunk schedule [1, 3, 5, 7, 11, 13] max |offline - stream|", max_stream_err))
            print(format_trace_step(2, "Ring-buffer cache frames (k=3, d=1 & d=2)", [(3 - 1) * 1, (3 - 1) * 2]))
            print(format_trace_step(3, "Streaming iSTFT OLA tail (N_fft=1024, H=256)", tail_len, unit="samples"))
        else:
            print(format_trace_step(1, "非均匀分块 [1, 3, 5, 7, 11, 13] 流式与离线最大绝对误差", max_stream_err))
            print(format_trace_step(2, "双层空洞卷积环形缓存帧数 (k=3, d=1 与 d=2)", [(3 - 1) * 1, (3 - 1) * 2]))
            print(format_trace_step(3, "流式 iSTFT 重叠相加尾长 (N_fft=1024, H=256)", tail_len, unit="采样点"))
    return {
        "max_abs_err": max_stream_err,
        "cache_frames_l1_l2": [(3 - 1) * 1, (3 - 1) * 2],
        "istft_tail_n1024_h256": tail_len,
    }


def _run_e03_15(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-15: Chunk-boundary hard cut vs complementary Hann OLA crossfade (w_out + w_in = 1)."""
    unity_err, m_hard, m_ola = _run_ola_vs_hard_fixture()
    supp = m_hard["max_seam_diff"] / max(m_ola["max_seam_diff"], 1e-12)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Complementary Hann unity err max |w_out + w_in - 1|", unity_err))
            print(format_trace_step(2, "Hard cut vs 128-sample OLA max seam jump", f"{m_hard['max_seam_diff']:.4f} -> {m_ola['max_seam_diff']:.4f} ({supp:.2f}x suppression)"))
        else:
            print(format_trace_step(1, "互补 Hann 窗归一性误差 max |w_out + w_in - 1|", unity_err))
            print(format_trace_step(2, "硬拼接 vs 128 采样点 OLA 交叉淡化接缝跳变", f"{m_hard['max_seam_diff']:.4f} -> {m_ola['max_seam_diff']:.4f} (咔哒声压制 {supp:.2f}x)"))
    return {
        "ola_unity_err": unity_err,
        "hard_max_seam_diff": round(m_hard["max_seam_diff"], 4),
        "ola_max_seam_diff": round(m_ola["max_seam_diff"], 4),
        "click_suppression_x": round(supp, 2),
    }


def _run_e03_16(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-16: Streaming vocoder latency & upsampling chain (Qwen3-Omni Code2Wav vs DiT vs Mimi)."""
    code2wav_up = upsampling_chain_product([8, 5, 4, 3]) * upsampling_chain_product([2, 2])
    mimi_up = upsampling_chain_product([2, 8, 6, 5, 4])
    lat_mimi = streaming_latency_budget_ms(12.5, block_size_frames=1.0, lookahead_frames=0.0, acoustic_delay_frames=1.0)
    # Qwen3-TTS-12Hz 0.6B official 97 ms = LM TTFP 93 ms + decode 4 ms (arXiv:2601.15621, Table 2).
    lat_code2wav = {"total_latency_ms": 97.0, "algorithmic_latency_ms": 93.0, "compute_ms": 4.0}
    lat_cosy2 = streaming_latency_budget_ms(25.0, block_size_frames=1.0, lookahead_frames=3.0, compute_ms=20.0)
    # Qwen2.5-Omni DiT blocks are 50 Hz mel frames (HF dit_config repeats=2), 24 + 24 frames, ~80 ms ODE.
    lat_qwen25_dit = streaming_latency_budget_ms(50.0, block_size_frames=24.0, lookahead_frames=24.0, compute_ms=80.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Upsampling chains (Code2Wav vs Mimi)", f"{code2wav_up}x vs {mimi_up}x (12.5 Hz -> 24 kHz)"))
            print(format_trace_step(2, "First-packet latency comparison", f"Code2Wav={lat_code2wav['total_latency_ms']:.1f} ms | Mimi/Moshi={lat_mimi['algorithmic_latency_ms']:.1f} ms | CosyVoice2={lat_cosy2['algorithmic_latency_ms']:.1f} ms | Qwen2.5-DiT={lat_qwen25_dit['total_latency_ms']:.1f} ms"))
        else:
            print(format_trace_step(1, "上采样倍率链校验 (Code2Wav vs Mimi)", f"{code2wav_up}x vs {mimi_up}x (12.5 Hz -> 24 kHz)"))
            print(format_trace_step(2, "四类流式声码器首包延迟对比", f"Code2Wav={lat_code2wav['total_latency_ms']:.1f} ms | Mimi/Moshi={lat_mimi['algorithmic_latency_ms']:.1f} ms | CosyVoice2={lat_cosy2['algorithmic_latency_ms']:.1f} ms | Qwen2.5-DiT={lat_qwen25_dit['total_latency_ms']:.1f} ms"))
    return {
        "code2wav_upsample": code2wav_up,
        "mimi_upsample": mimi_up,
        "mimi_moshi_algo_ms": round(lat_mimi["algorithmic_latency_ms"], 2),
        "code2wav_tts_demo_ms": round(lat_code2wav["total_latency_ms"], 2),
        "cosyvoice2_algo_ms": round(lat_cosy2["algorithmic_latency_ms"], 2),
        "qwen25_dit_block_window_ms": round(lat_qwen25_dit["total_latency_ms"], 2),
    }


def _run_e03_17(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-17: Red Line #4 artifact probe — speech-trained codebook on speech vs music/sibilant OOD."""
    rng = _rng_for("E03-17")
    speech_train = np.hstack([rng.standard_normal((120, 4)) * 1.2, rng.standard_normal((120, 4)) * 0.1])
    speech_cb = _fit_kmeans(speech_train, k=16, rng=rng, iters=10)
    speech_test = np.hstack([rng.standard_normal((40, 4)) * 1.2, rng.standard_normal((40, 4)) * 0.1])
    music_ood = np.hstack([rng.standard_normal((40, 4)) * 0.8, rng.standard_normal((40, 4)) * 1.5])
    _, q_sp = vq_nearest_neighbors(speech_test, speech_cb)
    _, q_mu = vq_nearest_neighbors(music_ood, speech_cb)
    snr_speech = 10.0 * math.log10(float(np.mean(speech_test ** 2)) / max(float(np.mean((speech_test - q_sp) ** 2)), 1e-12))
    snr_music_ood = 10.0 * math.log10(float(np.mean(music_ood ** 2)) / max(float(np.mean((music_ood - q_mu) ** 2)), 1e-12))
    drop_db = snr_speech - snr_music_ood
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Speech-trained 16-codebook in-domain SNR", round(snr_speech, 3), unit="dB"))
            print(format_trace_step(2, "Music/sibilant OOD SNR & drop", f"{snr_music_ood:.3f} dB (drop = -{drop_db:.3f} dB)"))
        else:
            print(format_trace_step(1, "纯语音训练 16 码本在域内语音上的重建 SNR", round(snr_speech, 3), unit="dB"))
            print(format_trace_step(2, "面对音乐/高频擦音域外输入 SNR 骤降", f"{snr_music_ood:.3f} dB (跌落 -{drop_db:.3f} dB)"))
    return {
        "speech_in_domain_snr_db": round(snr_speech, 3),
        "music_ood_snr_db": round(snr_music_ood, 3),
        "ood_snr_drop_db": round(drop_db, 3),
    }


def _run_e03_18(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """E03-18: Standalone End-to-End Chapter 3 Capstone (decoupled from E03-10/14/15 local state)."""
    z_mimi, split_res = _build_mimi_split_rvq_fixture()
    max_stream_err = _run_causal_stream_fixture()
    _, m_hard, m_ola = _run_ola_vs_hard_fixture()
    fsq_cap = fsq_encode_decode(z_mimi[:, :6], [4, 4, 4, 4, 4, 4])
    cap_util = codebook_utilization_and_perplexity(fsq_cap["token_ids"], int(fsq_cap["vocab_size"]))
    cap_lat = streaming_latency_budget_ms(12.5, block_size_frames=1.0, lookahead_frames=0.0, compute_ms=17.0)
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Split-RVQ MSE & 6D FSQ [4]^6 active codes", f"MSE={split_res['recon_mse']:.6f}, active={int(cap_util['active_codes'])}/{int(fsq_cap['vocab_size'])}"))
            print(format_trace_step(2, "Causal Conv1D stream err & OLA vs Hard click ratio", f"err={max_stream_err:.2e}, click={m_ola['click_ratio']:.3f}x vs {m_hard['click_ratio']:.3f}x"))
            print(format_trace_step(3, "12.5 Hz E2E first-packet latency", round(cap_lat["total_latency_ms"], 2), unit="ms"))
        else:
            print(format_trace_step(1, "Split-RVQ 重建 MSE 与 6 维 FSQ [4]^6 活跃码字", f"MSE={split_res['recon_mse']:.6f}, 活跃={int(cap_util['active_codes'])}/{int(fsq_cap['vocab_size'])}"))
            print(format_trace_step(2, "因果 Conv1D 流式误差与 OLA 抗爆音比", f"误差={max_stream_err:.2e}, OLA 咔哒比={m_ola['click_ratio']:.3f}x vs 硬切 {m_hard['click_ratio']:.3f}x"))
            print(format_trace_step(3, "12.5 Hz 端到端首包延迟闭环", round(cap_lat["total_latency_ms"], 2), unit="ms"))
    return {
        "split_rvq_mse": round(float(split_res["recon_mse"]), 6),
        "fsq_active_codes": int(cap_util["active_codes"]),
        "causal_stream_err": max_stream_err,
        "ola_click_ratio": round(m_ola["click_ratio"], 3),
        "hard_click_ratio": round(m_hard["click_ratio"], 3),
        "e2e_12hz_ms": round(cap_lat["total_latency_ms"], 2),
    }


# ---------------------------------------------------------------------------
# Declarative Exercise Registry (aligned 1:1 with Ch 03 §3.6.3 T1-T4 Roadmap)
# ---------------------------------------------------------------------------


def _run_e03_19(trace: bool = False, lang: str = "zh") -> dict:
    from codes.chapters.ch03.core.tonal_pitch_collapse import hz_to_semitones, mandarin_four_tone_f0_contours
    c_male = mandarin_four_tone_f0_contours(n_frames=40, f_ref_hz=130.0)
    c_female = mandarin_four_tone_f0_contours(n_frames=40, f_ref_hz=230.0)
    err = max(
        float(np.max(np.abs(hz_to_semitones(c_male[t]["f0_hz"], 130.0) - hz_to_semitones(c_female[t]["f0_hz"], 230.0))))
        for t in ("T1_55", "T2_35", "T3_214", "T4_51")
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Mandarin 4-tone orthogonal moments (semitones)", f"T1_mean={c_male['T1_55']['mean_st']:.2f}, T2_slope={c_male['T2_35']['slope_st']:+.2f}, T3_curv={c_male['T3_214']['curv_st']:+.2f}, T4_slope={c_male['T4_51']['slope_st']:+.2f}", unit="st"))
            print(format_trace_step(2, "Speaker transposition check (male 130 Hz vs female 230 Hz)", f"T1 start={c_male['T1_55']['f0_hz'][0]:.2f} vs {c_female['T1_55']['f0_hz'][0]:.2f} Hz -> max semitone diff={err:.2e}", unit="st"))
        else:
            print(format_trace_step(1, "普通话四声正交多项式矩（半音刻度）", f"阴平均值={c_male['T1_55']['mean_st']:.2f}, 阳平斜率={c_male['T2_35']['slope_st']:+.2f}, 上声曲率={c_male['T3_214']['curv_st']:+.2f}, 去声斜率={c_male['T4_51']['slope_st']:+.2f}", unit="st"))
            print(format_trace_step(2, "跨说话人半音平移不变性（男 130 Hz vs 女 230 Hz）", f"阴平起频={c_male['T1_55']['f0_hz'][0]:.2f} vs {c_female['T1_55']['f0_hz'][0]:.2f} Hz -> 最大半音偏差={err:.2e}", unit="st"))
    return {
        "t1_mean_st": round(float(c_male["T1_55"]["mean_st"]), 4),
        "t2_slope_st": round(float(c_male["T2_35"]["slope_st"]), 4),
        "t3_curv_st": round(float(c_male["T3_214"]["curv_st"]), 4),
        "t4_slope_st": round(float(c_male["T4_51"]["slope_st"]), 4),
        "male_t1_hz": round(float(c_male["T1_55"]["f0_hz"][0]), 2),
        "female_t1_hz": round(float(c_female["T1_55"]["f0_hz"][0]), 2),
        "speaker_transposition_err_st": err,
    }


def _run_e03_20(trace: bool = False, lang: str = "zh") -> dict:
    from codes.chapters.ch03.core.tonal_pitch_collapse import simulate_tonal_quantization_collapse
    res = simulate_tonal_quantization_collapse(
        n_per_tone=30, f_ref_hz=160.0, n_semantic_clusters=4,
        pitch_weight_semantic=0.05, fsq_levels=(5, 5, 5), n_residual_codes=16, seed=1802,
    )
    if trace:
        if lang == "en":
            print(format_trace_step(1, "Low-bitrate semantic K-means baseline (pitch weight=0.05)", f"tone_acc={res['semantic_tone_acc']:.4f} (tone collapsed into semantic clusters)"))
            print(format_trace_step(2, "ToneUnit FSQ [5,5,5] vs Residual Pitch VQ (16 codes)", f"FSQ_acc={res['toneunit_fsq_tone_acc']:.4f} -> Residual_VQ_acc={res['residual_vq_tone_acc']:.4f} (pitch contour recovered)"))
        else:
            print(format_trace_step(1, "低码率语义 K-means 基线（基频权重 0.05）", f"四声辨识率={res['semantic_tone_acc']:.4f}（声调信息被语义聚类淹没）"))
            print(format_trace_step(2, "ToneUnit FSQ [5,5,5] 与残差基频 VQ (16 码字) 恢复对比", f"FSQ={res['toneunit_fsq_tone_acc']:.4f} -> 残差基频 VQ={res['residual_vq_tone_acc']:.4f}（声调辨义成功恢复）"))
    return res

EXERCISE_SPECS: tuple[ExerciseSpec, ...] = (
    ExerciseSpec(
        id="E03-01",
        tier=1,
        title_zh="多分辨率 STFT 损失对相移与包络畸变的敏感度",
        title_en="Multi-Resolution STFT Sensitivity to Phase Shift vs. Envelope Distortion",
        equations=("Eq. 3-1", "Eq. 3-2"),
        epistemic="exact",
        fn=_run_e03_01,
        section="§3.1.1",
        kernel="ch03/core/vocoder_gan_flow.py",
        try_it_zh="对比纯相移与谐波频率畸变的 MR-STFT 差距，理解为何波形 MSE 不可用作感知损失。",
        try_it_en="Compare phase-shift vs frequency-distortion MR-STFT to see why waveform MSE fails.",
    ),
    ExerciseSpec(
        id="E03-02",
        tier=1,
        title_zh="GAN Hinge 对抗目标与归一化特征匹配损失手算核验",
        title_en="Hand-Verified GAN Hinge Objectives & Normalized Feature Matching",
        equations=("Eq. 3-3", "Eq. 3-4"),
        epistemic="exact",
        fn=_run_e03_02,
        section="§3.1.2",
        kernel="ch03/core/vocoder_gan_flow.py",
        try_it_zh="将 d_fake_good 全部提到 1.2 以上，观察 codec_hinge 损失精确饱和归零。",
        try_it_en="Push all d_fake_good > 1.0 to observe exact hinge margin saturation at 0.0.",
    ),
    ExerciseSpec(
        id="E03-03",
        tier=1,
        title_zh="VQ-VAE 直通估计前向等价与承诺损失解析梯度验证",
        title_en="VQ-VAE STE Forward Equivalence & Analytical Commitment Gradient",
        equations=("Eq. 3-5",),
        epistemic="exact",
        fn=_run_e03_03,
        section="§3.1.3",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="改变承诺权重 beta（如 0.25 -> 1.0），确认解析梯度随 beta 严格线性缩放。",
        try_it_en="Scale beta from 0.25 to 1.0 and verify analytical gradient matches finite diff.",
    ),
    ExerciseSpec(
        id="E03-04",
        tier=1,
        title_zh="码本坍缩与 EMA 加死码过期重启机制修复",
        title_en="Codebook Collapse Under Drift & EMA Dead-Code Reset Recovery",
        equations=("Eq. 3-6", "Eq. 3-7"),
        epistemic="mechanistic_toy",
        fn=_run_e03_04,
        section="§3.1.3",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="把 dead_threshold 设为 None 关闭复活，观察困惑度永远卡在 3.595（87.5% 死码）。",
        try_it_en="Set dead_threshold=None to watch perplexity stay trapped at 3.595 (87.5% dead codes).",
    ),
    ExerciseSpec(
        id="E03-05",
        tier=1,
        title_zh="SimVQ 线性重参数化 C_eff = C W 的全局耦合更新",
        title_en="SimVQ Global Coupled Codebook Updates via C_eff = C W",
        equations=("Eq. 3-8",),
        epistemic="exact",
        fn=_run_e03_05,
        section="§3.1.3",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="观察仅 1 个码字命中时，SimVQ 凭借共享投影 W 让全部 16/16 有效码字协同移动。",
        try_it_en="See how 1 firing code moves all 16/16 effective codewords simultaneously via shared W.",
    ),
    ExerciseSpec(
        id="E03-06",
        tier=1,
        title_zh="Rotation Trick 正交旋转等价性与反向梯度转角验证",
        title_en="Rotation Trick Orthogonality, Forward Equivalence & Gradient Rotation",
        equations=("Eq. 3-9", "Eq. 3-10"),
        epistemic="exact",
        fn=_run_e03_06,
        section="§3.1.3",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="测试反平行向量 z_q = -2 * z_e，核验双 Householder 构造仍保持 det(R) = +1。",
        try_it_en="Test antipodal z_q = -2 * z_e and verify proper SO(D) rotation det(R) == +1.",
    ),
    ExerciseSpec(
        id="E03-07",
        tier=2,
        title_zh="DAC 因子化 L2 归一化 VQ 的球面恒等与尺度不变性",
        title_en="DAC Factorized L2-Normalized VQ Spherical Identity & Scale Invariance",
        equations=("Eq. 3-13",),
        epistemic="exact",
        fn=_run_e03_07,
        section="§3.2.2",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="把输入潜变量放大 100 倍，验证归一化到单位球面后最近邻索引保持 100% 不变。",
        try_it_en="Scale input latents by 100x and confirm unit-sphere nearest-neighbor IDs never change.",
    ),
    ExerciseSpec(
        id="E03-08",
        tier=2,
        title_zh="8 级 RVQ 残差信噪比递进、截断等价与轴序桥接",
        title_en="Eight-Stage RVQ SNR Decay, Truncation Equivalence & Axis Bridging",
        equations=("Eq. 3-12",),
        epistemic="mechanistic_toy",
        fn=_run_e03_08,
        section="§3.2.1",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="调整截断码本数 active_q（1–8），并配合试听 ch03_rvq_q1/q2/q4 WAV 验证前两级贡献最大、后级边际递减。",
        try_it_en="Sweep active_q (1-8) and listen to ch03_rvq_q1/q2/q4 WAVs to observe diminishing residual returns.",
    ),
    ExerciseSpec(
        id="E03-09",
        tier=2,
        title_zh="八维 FSQ、六维 LFQ 熵与十三维 BSQ 误差界",
        title_en="8D FSQ, 6D LFQ Entropy and 13D BSQ Bounds",
        equations=("Eq. 3-15", "Eq. 3-16", "Eq. 3-17"),
        epistemic="exact",
        fn=_run_e03_09,
        section="§3.2.4",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="对照三进制和四进制，再用混合进制、16 维 LFQ 与 18 维 BSQ 拓展。",
        try_it_en="Compare ternary and quaternary grids, then test mixed radices, 16D LFQ and 18D BSQ.",
    ),
    ExerciseSpec(
        id="E03-10",
        tier=3,
        title_zh="Mimi 注意力前十层感受野、并行 Split-RVQ 与 WavLM 蒸馏",
        title_en="Mimi Pre-Attention Receptive Field, Split-RVQ and WavLM Distillation",
        equations=("Eq. 3-18", "Eq. 3-19", "Eq. 3-20"),
        epistemic="mechanistic_toy",
        fn=_run_e03_10,
        section="§3.3.1",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="对比 Mimi 前十层、简化五层与 EnCodec 十层，区分步幅与感受野。",
        try_it_en="Compare stride and receptive field for Mimi, a simplified five-layer chain and EnCodec.",
    ),
    ExerciseSpec(
        id="E03-11",
        tier=3,
        title_zh="Mimi、Qwen 与四款单流码率",
        title_en="Mimi, Qwen and Four Single-Stream Bitrates",
        equations=("Eq. 3-11", "Eq. 3-21"),
        epistemic="exact",
        fn=_run_e03_11,
        section="§3.3.1",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="调整帧率参数 frame_rate_hz（默认 12.5 Hz），观察码率线性缩放，再核对 Mimi 32 层与 S3 整位打包扩展。",
        try_it_en="Vary frame_rate_hz (default 12.5 Hz) to watch linear bitrate scaling alongside S3 whole-bit rounding and Mimi 32-codebook extension.",
    ),
    ExerciseSpec(
        id="E03-12",
        tier=3,
        title_zh="超低固定帧率物理延迟底线、变帧率合并与声学 BPE 压缩",
        title_en="Ultra-Low Frame-Rate Latency Floors, VFR Merging & Acoustic BPE",
        equations=("Eq. 3-25", "Eq. 3-26"),
        epistemic="exact",
        fn=_run_e03_12,
        section="§3.4.1–3.4.3",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="观察 5 Hz 固定帧率强制带来 200 ms 单帧底线，而 VFR/BPE 可在保持高频率下压短序列。",
        try_it_en="See 5 Hz impose a 200 ms frame floor while VFR/BPE compress runs without huge frames.",
    ),
    ExerciseSpec(
        id="E03-13",
        tier=4,
        title_zh="转置卷积棋盘混叠与 BigVGAN Snake 周期激活单调性",
        title_en="Transposed-Conv1D Checkerboard Aliasing & BigVGAN Snake Activation",
        equations=("Eq. 3-27", "Eq. 3-28"),
        epistemic="exact",
        fn=_run_e03_13,
        section="§3.5.1",
        kernel="ch03/core/vocoder_gan_flow.py",
        try_it_zh="将 kernel_size 设为 stride 的整数倍 (4 % 2 == 0)，立即消除 2/3 交替棋盘格。",
        try_it_en="Choose kernel_size divisible by stride (4 % 2 == 0) to eliminate 2/3 checkerboard overlap.",
    ),
    ExerciseSpec(
        id="E03-14",
        tier=4,
        title_zh="两层空洞因果 Conv1D 环形缓存等价性与流式 iSTFT 尾长",
        title_en="Dilated Causal Conv1D Ring-Buffer Equivalence & Streaming iSTFT Tail",
        equations=("Eq. 3-29", "Eq. 3-30"),
        epistemic="exact",
        fn=_run_e03_14,
        section="§3.5.3",
        kernel="ch03/core/vocoder_gan_flow.py",
        try_it_zh="任意打乱 chunk_sizes 分块计划（含逐帧 B=1），离线与环形缓存流式输出始终双精度等价。",
        try_it_en="Try any chunk schedule (including B=1) and confirm machine-zero streaming drift.",
    ),
    ExerciseSpec(
        id="E03-15",
        tier=4,
        title_zh="块边界硬切 vs. 互补 Hann 窗 OLA 交叉淡化压制咔哒声",
        title_en="Chunk-Boundary Hard Cut vs. Complementary Hann OLA Crossfade",
        equations=("Eq. 3-31",),
        epistemic="exact",
        fn=_run_e03_15,
        section="§3.5.3",
        kernel="ch03/core/vocoder_gan_flow.py",
        try_it_zh="试听 ch03_chunk_hard_click.wav 与 ch03_chunk_ola_smooth.wav，对比 160 ms 节拍爆音消失。",
        try_it_en="Listen to ch03_chunk_hard_click.wav vs ch03_chunk_ola_smooth.wav for seam clicks.",
    ),
    ExerciseSpec(
        id="E03-16",
        tier=4,
        title_zh="流式声码器上采样链与四类旗舰系统首包延迟预算",
        title_en="Streaming Vocoder Upsampling Chains & First-Packet Latency Budgets",
        equations=("Eq. 3-32",),
        epistemic="exact",
        fn=_run_e03_16,
        section="§3.5.4",
        kernel="ch03/core/vocoder_gan_flow.py",
        try_it_zh="对比严格因果 Code2Wav (97 ms) 与 24+24 帧滑窗 DiT (1,040 ms) 的约 10.7 倍落差。",
        try_it_en="Compare causal Code2Wav (97 ms) against 24+24-frame sliding-window DiT (1,040 ms).",
    ),
    ExerciseSpec(
        id="E03-17",
        tier=4,
        title_zh="域外伪影探针——语音码本在音乐与强擦音上的失真跌落",
        title_en="Red Line #4 OOD Probe: Speech Codebooks on Music & Sibilants",
        equations=("Eq. 3-33",),
        epistemic="mechanistic_toy",
        fn=_run_e03_17,
        section="§3.6.1",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="观察纯语音训练码本面对高频/和弦域外输入时 SNR 骤跌，体会通用音频训练数据的必要性。",
        try_it_en="Observe SNR collapse when a speech-only codebook encounters high-band OOD music.",
    ),
    ExerciseSpec(
        id="E03-18",
        tier=4,
        title_zh="全章端到端综合闭环校验",
        title_en="End-to-End Chapter 3 Capstone: Quantization, Streaming & Latency",
        equations=("Eq. 3-15", "Eq. 3-19", "Eq. 3-30", "Eq. 3-31", "Eq. 3-32"),
        epistemic="mechanistic_toy",
        fn=_run_e03_18,
        section="§3.6.3",
        kernel="ch03/core/vq_rvq_fsq.py",
        try_it_zh="单独运行 --exercise E03-18 --trace，验证 Split-RVQ、FSQ、因果缓存、OLA 与 97 ms 闭环。",
        try_it_en="Run --exercise E03-18 --trace standalone to verify full quantization-to-streaming closure.",
    ),
    ExerciseSpec(
        id="E03-19",
        tier=3,
        title_zh="普通话四声正交多项式刻画与跨说话人半音不变性",
        title_en="Mandarin Four-Tone Orthogonal Moments & Speaker Semitone Invariance",
        equations=("Eq. 3-22",),
        epistemic="exact",
        fn=_run_e03_19,
        section="§3.3.4",
        kernel="ch03/core/tonal_pitch_collapse.py",
        try_it_zh="将 f_ref 改为儿童基频 300 Hz，核验跨说话人半音偏差仍保持机器零。",
        try_it_en="Set f_ref to 300 Hz and verify cross-speaker semitone error remains machine zero.",
    ),
    ExerciseSpec(
        id="E03-20",
        tier=3,
        title_zh="低码率语义量化声调坍塌 vs. ToneUnit FSQ 与残差基频恢复",
        title_en="Low-Bitrate Semantic Tone Collapse vs. ToneUnit FSQ & Residual Pitch VQ",
        equations=("Eq. 3-23", "Eq. 3-24"),
        epistemic="mechanistic_toy",
        fn=_run_e03_20,
        section="§3.3.4",
        kernel="ch03/core/tonal_pitch_collapse.py",
        try_it_zh="把语义基频权重 w_f0 从 0.05 调至 1.0，观察单码本何时恢复声调辨义。",
        try_it_en="Sweep pitch weight w_f0 from 0.05 to 1.0 to observe when single-stream VQ recovers tone.",
    ),
)


def build_cli() -> ChapterCLI:
    """Build the unified Chapter 3 CLI runner."""
    return ChapterCLI(
        chapter_id="ch03",
        title_zh="第 3 章 · 神经音频编解码器、离散分词与流式声码器",
        title_en="Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders",
        specs=EXERCISE_SPECS,
    )


def run_all_experiments() -> dict[str, dict]:
    """Run E03-01..E03-20 deterministically on CPU (< 0.5 s total)."""
    return {spec.id: spec.fn(trace=False, lang="zh") for spec in EXERCISE_SPECS}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting --list, --exercise, --tier, --trace, --json, --lang, --quiet."""
    return build_cli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
