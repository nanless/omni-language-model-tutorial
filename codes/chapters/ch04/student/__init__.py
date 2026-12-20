"""Chapter 4 student micro-lab registry (E04-02, E04-10, E04-16)."""
from __future__ import annotations

from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
from codes.chapters.ch04.core.attention_kv_cache import (
    GIB,
    TransformerKVSpec,
    compare_deltanet_vs_additive_overwrite,
    gated_deltanet_step,
    subsystem_kv_bytes,
)
from codes.chapters.ch04.core.delay_pattern import (
    generalized_delay_schedule,
    make_delay_offsets,
    verify_intraframe_causality,
)
from codes.chapters.ch04.core.rope_tmrope import rope_1d_vector, tmrope_3d_rotate
from . import stubs as _stubs


def student_run_e04_02(*, acoustic_delay: int = 1, trace: bool = False) -> dict[str, Any]:
    ad = int(acoustic_delay)
    d_musicgen = make_delay_offsets(8, mode="delay")
    d_moshi_t1 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=ad)
    d_moshi_t2 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=2)
    _, _, mg_all_causal = _stubs.todo_e04_02_delay_grid_and_causality(4, d_musicgen)
    _, m1_covered, _ = _stubs.todo_e04_02_delay_grid_and_causality(4, d_moshi_t1)
    grid_mg, _, _ = _stubs.todo_e04_02_delay_grid_and_causality(4, d_musicgen[:4])
    if trace:
        print(f"[E04-02] acoustic_delay={ad} covered={m1_covered}")
    return {
        "musicgen_q8_all_causal": bool(mg_all_causal),
        "musicgen_q8_lag_ms": (int(np.max(d_musicgen)) + 1) * 80.0,
        "moshi_tau1_covered_pairs": int(m1_covered),
        "moshi_tau1_lag_ms": (int(np.max(d_moshi_t1)) + 1) * 80.0,
        "moshi_tau2_lag_ms": (int(np.max(d_moshi_t2)) + 1) * 80.0,
        "toy_grid_shape": list(grid_mg.shape),
        "toy_grid_step3": grid_mg[3].tolist(),
    }


def _ref_e04_02(*, acoustic_delay: int = 1) -> dict[str, Any]:
    ad = int(acoustic_delay)
    d_musicgen = make_delay_offsets(8, mode="delay")
    d_moshi_t1 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=ad)
    d_moshi_t2 = make_delay_offsets(8, mode="moshi_acoustic", acoustic_delay=2)
    c_mg = verify_intraframe_causality(d_musicgen)
    c_m1 = verify_intraframe_causality(d_moshi_t1)
    grid_mg = generalized_delay_schedule(n_frames=4, delays=d_musicgen[:4])
    return {
        "musicgen_q8_all_causal": c_mg["strictly_causal_all_pairs"],
        "musicgen_q8_lag_ms": (int(c_mg["max_delay_frames"]) + 1) * 80.0,
        "moshi_tau1_covered_pairs": c_m1["covered_intraframe_pairs"],
        "moshi_tau1_lag_ms": (int(c_m1["max_delay_frames"]) + 1) * 80.0,
        "moshi_tau2_lag_ms": (int(np.max(d_moshi_t2)) + 1) * 80.0,
        "toy_grid_shape": list(grid_mg.shape),
        "toy_grid_step3": grid_mg[3].tolist(),
    }


def student_run_e04_10(*, pos_t: int = 37, trace: bool = False) -> dict[str, Any]:
    pt = int(pos_t)
    rng_r = np.random.default_rng(410)
    q_128 = rng_r.standard_normal(128)
    k_128 = rng_r.standard_normal(128)
    r1d = rope_1d_vector(q_128, pos=pt)
    r3d_txt = _stubs.todo_e04_10_tmrope_3d_rotate(q_128, pos_3d=(pt, pt, pt), mrope_section=(16, 24, 24))
    degen_err = float(np.max(np.abs(r1d - r3d_txt)))
    norm_err = abs(float(np.linalg.norm(r3d_txt)) - float(np.linalg.norm(q_128)))
    p_q = (10, 2, 3)
    p_k = (25, 5, 1)
    shift = (15, 4, 7)
    dot_a = float(
        np.dot(
            _stubs.todo_e04_10_tmrope_3d_rotate(q_128, p_q, (16, 24, 24)),
            _stubs.todo_e04_10_tmrope_3d_rotate(k_128, p_k, (16, 24, 24)),
        )
    )
    dot_b = float(
        np.dot(
            _stubs.todo_e04_10_tmrope_3d_rotate(q_128, tuple(a + b for a, b in zip(p_q, shift)), (16, 24, 24)),
            _stubs.todo_e04_10_tmrope_3d_rotate(k_128, tuple(a + b for a, b in zip(p_k, shift)), (16, 24, 24)),
        )
    )
    dot_err = abs(dot_a - dot_b)
    if trace:
        print(f"[E04-10] pos_t={pt} degen_err={degen_err:.2e}")
    return {
        "text_1d_degen_max_err": degen_err,
        "norm_preservation_err": norm_err,
        "rel_3d_shift_dot_err": dot_err,
    }


def _ref_e04_10(*, pos_t: int = 37) -> dict[str, Any]:
    pt = int(pos_t)
    rng_r = np.random.default_rng(410)
    q_128 = rng_r.standard_normal(128)
    k_128 = rng_r.standard_normal(128)
    r1d = rope_1d_vector(q_128, pos=pt)
    r3d_txt = tmrope_3d_rotate(q_128, pos_3d=(pt, pt, pt), mrope_section=(16, 24, 24))
    degen_err = float(np.max(np.abs(r1d - r3d_txt)))
    norm_err = abs(float(np.linalg.norm(r3d_txt)) - float(np.linalg.norm(q_128)))
    p_q = (10, 2, 3)
    p_k = (25, 5, 1)
    shift = (15, 4, 7)
    dot_a = float(np.dot(tmrope_3d_rotate(q_128, p_q), tmrope_3d_rotate(k_128, p_k)))
    dot_b = float(
        np.dot(
            tmrope_3d_rotate(q_128, tuple(a + b for a, b in zip(p_q, shift))),
            tmrope_3d_rotate(k_128, tuple(a + b for a, b in zip(p_k, shift))),
        )
    )
    dot_err = abs(dot_a - dot_b)
    return {
        "text_1d_degen_max_err": degen_err,
        "norm_preservation_err": norm_err,
        "rel_3d_shift_dot_err": dot_err,
    }


def student_run_e04_16(*, full_attn_layers: int = 12, trace: bool = False) -> dict[str, Any]:
    fal = int(full_attn_layers)
    k_u = np.array([0.6, 0.8, 0.0, 0.0])
    v_old = np.array([2.0, -1.0, 3.0, 0.5])
    v_new = np.array([-0.5, 4.0, 1.0, -2.0])
    ov = compare_deltanet_vs_additive_overwrite(k_u, v_old, v_new, alpha=1.0, beta=1.0)
    step_check = gated_deltanet_step(np.outer(v_old, k_u), k_u, v_new, k_u, alpha_t=0.9, beta_t=0.7)
    full_bytes, hybrid_bytes = _stubs.todo_e04_16_hybrid_kv_bytes(
        n_layers=48,
        full_attn_layers=fal,
        n_kv_heads=4,
        head_dim=128,
        seq_len=262144,
        bytes_per_elem=2,
        linear_heads=16,
        dk=128,
        dv=128,
        linear_bytes=4,
    )
    kv_saving_pct = 100.0 * (1.0 - float(hybrid_bytes) / float(full_bytes))
    if trace:
        print(f"[E04-16] full_layers={fal} saving={kv_saving_pct:.2f}%")
    return {
        "decomp_max_err": step_check["decomposition_max_err"],
        "additive_overwrite_err": round(float(ov["additive_l2_error"]), 6),
        "deltanet_overwrite_err": float(ov["deltanet_l2_error"]),
        "full_48L_256k_gib": round(float(full_bytes) / GIB, 4),
        "hybrid_3to1_256k_gib": round(float(hybrid_bytes) / GIB, 4),
        "hybrid_256k_vram_saving_pct": round(kv_saving_pct, 2),
    }


def _ref_e04_16(*, full_attn_layers: int = 12) -> dict[str, Any]:
    fal = int(full_attn_layers)
    k_u = np.array([0.6, 0.8, 0.0, 0.0])
    v_old = np.array([2.0, -1.0, 3.0, 0.5])
    v_new = np.array([-0.5, 4.0, 1.0, -2.0])
    ov = compare_deltanet_vs_additive_overwrite(k_u, v_old, v_new, alpha=1.0, beta=1.0)
    step_check = gated_deltanet_step(np.outer(v_old, k_u), k_u, v_new, k_u, alpha_t=0.9, beta_t=0.7)
    full_256k = subsystem_kv_bytes(
        TransformerKVSpec("full_48L", n_layers=48, n_kv_heads=4, head_dim=128, bytes_per_elem=2),
        seq_len=262144,
    )
    hybrid_256k = subsystem_kv_bytes(
        TransformerKVSpec(
            "hybrid_3to1_48L",
            n_layers=48,
            n_kv_heads=4,
            head_dim=128,
            bytes_per_elem=2,
            full_attn_layers=fal,
            linear_state_heads=16,
            linear_state_dk=128,
            linear_state_dv=128,
            linear_state_bytes=4,
        ),
        seq_len=262144,
    )
    kv_saving_pct = 100.0 * (1.0 - float(hybrid_256k["total_bytes"]) / float(full_256k["total_bytes"]))
    return {
        "decomp_max_err": step_check["decomposition_max_err"],
        "additive_overwrite_err": round(float(ov["additive_l2_error"]), 6),
        "deltanet_overwrite_err": float(ov["deltanet_l2_error"]),
        "full_48L_256k_gib": round(float(full_256k["total_gib"]), 4),
        "hybrid_3to1_256k_gib": round(float(hybrid_256k["total_gib"]), 4),
        "hybrid_256k_vram_saving_pct": round(kv_saving_pct, 2),
    }


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E04-02": StudentTaskSpec(
        id="E04-02",
        stub_file="codes/chapters/ch04/student/stubs.py",
        todo_fn_name="todo_e04_02_delay_grid_and_causality",
        fn=student_run_e04_02,
        ref_param_fn=_ref_e04_02,
        params=(
            ParamSpec(
                name="acoustic_delay",
                kind="int",
                default=1,
                min_val=0,
                max_val=8,
                desc_zh="Moshi 声学码本相对语义码本的延迟步数 tau",
                desc_en="Moshi acoustic-codebook delay offset tau in frames.",
            ),
        ),
        goal_zh="构建广义延迟调度网格并核验帧内码本因果顺序覆盖率。",
        goal_en="Build the generalized Delay Pattern grid and verify intra-frame causal ordering coverage.",
        hint_zh="码本 q 在步 s 预测帧 t = s - delays[q]，仅当 0 <= t < n_frames 时有效。",
        hint_en="Codebook q predicts frame t = s - delays[q] at step s whenever 0 <= t < n_frames.",
    ),
    "E04-10": StudentTaskSpec(
        id="E04-10",
        stub_file="codes/chapters/ch04/student/stubs.py",
        todo_fn_name="todo_e04_10_tmrope_3d_rotate",
        fn=student_run_e04_10,
        ref_param_fn=_ref_e04_10,
        params=(
            ParamSpec(
                name="pos_t",
                kind="int",
                default=37,
                min_val=0,
                max_val=1000,
                desc_zh="文本测试位置索引 (p_t, p_h, p_w) = (pos_t, pos_t, pos_t)",
                desc_en="Text position index for the (pos_t, pos_t, pos_t) 1D degeneration test.",
            ),
        ),
        goal_zh="实现 3D TMRoPE 分段旋转并验证一维退化、范数守恒与相对位移不变性。",
        goal_en="Implement 3D TMRoPE split-rotation and verify 1D degeneration, norm preservation, and shift invariance.",
        hint_zh="当 (p_t, p_h, p_w) 三轴相等时，3D TMRoPE 严格退化为标准 1D RoPE。",
        hint_en="When (p_t, p_h, p_w) are equal, 3D TMRoPE strictly degenerates to standard 1D RoPE.",
    ),
    "E04-16": StudentTaskSpec(
        id="E04-16",
        stub_file="codes/chapters/ch04/student/stubs.py",
        todo_fn_name="todo_e04_16_hybrid_kv_bytes",
        fn=student_run_e04_16,
        ref_param_fn=_ref_e04_16,
        params=(
            ParamSpec(
                name="full_attn_layers",
                kind="int",
                default=12,
                min_val=0,
                max_val=48,
                desc_zh="48 层混合架构中保留全注意力的层数",
                desc_en="Number of full-attention layers kept inside the 48-layer hybrid model.",
            ),
        ),
        goal_zh="核算全注意力 GQA 与混合线性状态架构在长上下文下的 KV 显存占用。",
        goal_en="Compute KV-cache VRAM bytes for full GQA vs hybrid full/linear attention at 256k context.",
        hint_zh="全注意力层 KV 随 seq_len 线性增长，而线性注意力状态大小与 seq_len 无关。",
        hint_en="Full-attention KV bytes scale linearly with seq_len whereas linear-attention state bytes remain constant.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
