"""Chapter 3 student micro-lab registry (E03-03, E03-08, E03-11)."""
from __future__ import annotations

import copy
from functools import lru_cache
import math
from typing import Any

import numpy as np

from codes.chapters.ch00.cli_runner import ParamSpec, StudentTaskSpec, StudentTodoError
from codes.chapters.ch03.core.vq_rvq_fsq import (
    codec_bitrate_bps,
    ema_codebook_update,
    rvq_encode_decode,
    swap_time_codebook_axes,
    vq_nearest_neighbors,
    vq_ste_forward_backward,
)
from . import stubs as _stubs


def _fit_kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 8) -> np.ndarray:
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
def _e03_08_fixture() -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    rng = np.random.default_rng(202603)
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
    rng.standard_normal((16, 4))
    rng.standard_normal((24, 16))
    rng.standard_normal((16, 8))
    rng.standard_normal((32, 8))
    snap = copy.deepcopy(rng.bit_generator.state)
    rng_8 = np.random.default_rng(0)
    rng_8.bit_generator.state = snap
    z_rvq = rng_8.standard_normal((128, 8))
    cbs: list[np.ndarray] = []
    rem = z_rvq.copy()
    for _ in range(8):
        cb_q = _fit_kmeans(rem, k=8, rng=rng_8, iters=8)
        cbs.append(cb_q)
        _, q_vec = vq_nearest_neighbors(rem, cb_q)
        rem = rem - q_vec
    return z_rvq, tuple(cbs)


def student_run_e03_03(*, beta: float = 0.25, trace: bool = False) -> dict[str, Any]:
    b_val = float(beta)
    ze_toy = np.array([[1.2, -0.7], [-0.8, 0.9]], dtype=np.float64)
    cb_toy = np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    g_out = np.array([[0.5, -0.25], [0.1, 0.4]], dtype=np.float64)
    vq_res = _stubs.todo_e03_03_vq_ste_step(ze_toy, cb_toy, g_out, beta=b_val)
    eps_fd = 1e-6
    ze_p = ze_toy.copy()
    ze_p[0, 0] += eps_fd
    ze_m = ze_toy.copy()
    ze_m[0, 0] -= eps_fd
    fd_grad = (
        float(_stubs.todo_e03_03_vq_ste_step(ze_p, cb_toy, g_out, beta=b_val)["loss_commitment"])
        - float(_stubs.todo_e03_03_vq_ste_step(ze_m, cb_toy, g_out, beta=b_val)["loss_commitment"])
    ) / (2.0 * eps_fd)
    grad_err = abs(float(vq_res["grad_z_e_commit"][0, 0]) - fd_grad)
    if trace:
        print(f"[E03-03] beta={b_val} grad_err={grad_err:.2e}")
    return {
        "indices": np.asarray(vq_res["indices"]).tolist(),
        "forward_ste_diff": float(np.max(np.abs(vq_res["z_q_ste"] - vq_res["z_q"]))),
        "loss_codebook": round(float(vq_res["loss_codebook"]), 6),
        "commit_grad_err": grad_err,
    }


def _ref_e03_03(*, beta: float = 0.25) -> dict[str, Any]:
    b_val = float(beta)
    ze_toy = np.array([[1.2, -0.7], [-0.8, 0.9]], dtype=np.float64)
    cb_toy = np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    g_out = np.array([[0.5, -0.25], [0.1, 0.4]], dtype=np.float64)
    vq_res = vq_ste_forward_backward(ze_toy, cb_toy, g_out, beta=b_val)
    eps_fd = 1e-6
    ze_p = ze_toy.copy()
    ze_p[0, 0] += eps_fd
    ze_m = ze_toy.copy()
    ze_m[0, 0] -= eps_fd
    fd_grad = (
        float(vq_ste_forward_backward(ze_p, cb_toy, g_out, beta=b_val)["loss_commitment"])
        - float(vq_ste_forward_backward(ze_m, cb_toy, g_out, beta=b_val)["loss_commitment"])
    ) / (2.0 * eps_fd)
    grad_err = abs(float(vq_res["grad_z_e_commit"][0, 0]) - fd_grad)
    return {
        "indices": vq_res["indices"].tolist(),
        "forward_ste_diff": float(np.max(np.abs(vq_res["z_q_ste"] - vq_res["z_q"]))),
        "loss_codebook": round(float(vq_res["loss_codebook"]), 6),
        "commit_grad_err": grad_err,
    }


def student_run_e03_08(*, active_q: int = 8, trace: bool = False) -> dict[str, Any]:
    aq = int(active_q)
    z_rvq, rvq_cbs = _e03_08_fixture()
    rvq_full = _stubs.todo_e03_08_rvq_loop(z_rvq, rvq_cbs, active_quantizers=aq)
    q_sub = min(4, aq)
    rvq_q4 = _stubs.todo_e03_08_rvq_loop(z_rvq, rvq_cbs, active_quantizers=q_sub)
    snrs = [round(float(rvq_full["stage_snr_db"][q - 1]), 3) for q in (1, 2, 4, 8) if q <= aq]
    if trace:
        print(f"[E03-08] active_q={aq} snrs={snrs}")
    return {
        "snr_q1_q2_q4_q8_db": snrs,
        "truncation_q4_matches_full_stage4": bool(
            abs(rvq_q4["stage_mse"][-1] - rvq_full["stage_mse"][q_sub - 1]) < 1e-12
        ),
        "swapped_shape_qt": list(np.asarray(rvq_full["tokens_qt"]).shape),
    }


def _ref_e03_08(*, active_q: int = 8) -> dict[str, Any]:
    aq = int(active_q)
    z_rvq, rvq_cbs = _e03_08_fixture()
    rvq_full = rvq_encode_decode(z_rvq, list(rvq_cbs), active_quantizers=aq)
    q_sub = min(4, aq)
    rvq_q4 = rvq_encode_decode(z_rvq, list(rvq_cbs), active_quantizers=q_sub)
    tokens_qt = swap_time_codebook_axes(rvq_full["indices"])
    snrs = [round(rvq_full["stage_snr_db"][q - 1], 3) for q in (1, 2, 4, 8) if q <= aq]
    return {
        "snr_q1_q2_q4_q8_db": snrs,
        "truncation_q4_matches_full_stage4": bool(
            abs(rvq_q4["stage_mse"][-1] - rvq_full["stage_mse"][q_sub - 1]) < 1e-12
        ),
        "swapped_shape_qt": list(tokens_qt.shape),
    }


def student_run_e03_11(*, frame_rate_hz: float = 12.5, trace: bool = False) -> dict[str, Any]:
    fr = float(frame_rate_hz)
    r_32 = _stubs.todo_e03_11_codec_bitrate_bps(fr, [2048] * 32)
    r_16 = _stubs.todo_e03_11_codec_bitrate_bps(fr, [2048] * 16)
    r_8 = _stubs.todo_e03_11_codec_bitrate_bps(fr, [2048] * 8)
    r_6 = _stubs.todo_e03_11_codec_bitrate_bps(fr, [2048] * 6)
    r_sem = _stubs.todo_e03_11_codec_bitrate_bps(fr, [2048])
    rates = {
        "qwen3_tts_12hz_bps": _stubs.todo_e03_11_codec_bitrate_bps(fr, [2048] * 16),
        "single_codec_bps": _stubs.todo_e03_11_codec_bitrate_bps(24000.0 / 1024, [8192]),
        "s3tokenizer_bps": _stubs.todo_e03_11_codec_bitrate_bps(25.0, [3 ** 8]),
        "s3tokenizer_fixed_bps": 25.0 * math.ceil(math.log2(3 ** 8)),
        "focalcodec_bps": _stubs.todo_e03_11_codec_bitrate_bps(fr, [2 ** 13]),
        "tadicodec_6hz_bps": round(_stubs.todo_e03_11_codec_bitrate_bps(fr / 2.0, [2 ** 14]), 4),
    }
    if trace:
        print(f"[E03-11] frame_rate={fr} Hz")
    return {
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


def _ref_e03_11(*, frame_rate_hz: float = 12.5) -> dict[str, Any]:
    fr = float(frame_rate_hz)
    r_32 = codec_bitrate_bps(fr, [2048] * 32)
    r_16 = codec_bitrate_bps(fr, [2048] * 16)
    r_8 = codec_bitrate_bps(fr, [2048] * 8)
    r_6 = codec_bitrate_bps(fr, [2048] * 6)
    r_sem = codec_bitrate_bps(fr, [2048])
    rates = {
        "qwen3_tts_12hz_bps": codec_bitrate_bps(fr, [2048] * 16),
        "single_codec_bps": codec_bitrate_bps(24000.0 / 1024, [8192]),
        "s3tokenizer_bps": codec_bitrate_bps(25.0, [3 ** 8]),
        "s3tokenizer_fixed_bps": 25.0 * math.ceil(math.log2(3 ** 8)),
        "focalcodec_bps": codec_bitrate_bps(fr, [2 ** 13]),
        "tadicodec_6hz_bps": round(codec_bitrate_bps(fr / 2.0, [2 ** 14]), 4),
    }
    return {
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


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E03-03": StudentTaskSpec(
        id="E03-03",
        stub_file="codes/chapters/ch03/student/stubs.py",
        todo_fn_name="todo_e03_03_vq_ste_step",
        fn=student_run_e03_03,
        ref_param_fn=_ref_e03_03,
        params=(
            ParamSpec(
                name="beta",
                kind="float",
                default=0.25,
                min_val=0.01,
                max_val=2.0,
                desc_zh="承诺损失权重系数 beta",
                desc_en="Commitment loss weight beta.",
            ),
        ),
        goal_zh="实现 VQ-VAE STE 前向等价替代与承诺损失解析梯度。",
        goal_en="Implement the VQ-VAE STE forward surrogate and analytical commitment gradient.",
        hint_zh="承诺损失对编码器输出 z_e 的解析梯度与 (z_e - z_q) 成正比。",
        hint_en="Commitment loss gradient with respect to z_e scales linearly with (z_e - z_q).",
    ),
    "E03-08": StudentTaskSpec(
        id="E03-08",
        stub_file="codes/chapters/ch03/student/stubs.py",
        todo_fn_name="todo_e03_08_rvq_loop",
        fn=student_run_e03_08,
        ref_param_fn=_ref_e03_08,
        params=(
            ParamSpec(
                name="active_q",
                kind="int",
                default=8,
                min_val=1,
                max_val=8,
                desc_zh="激活的 RVQ 量化器级数",
                desc_en="Number of active RVQ quantizer stages.",
            ),
        ),
        goal_zh="实现 8 级 RVQ 残差量化循环与 (T, Q) -> (Q, T) 轴序桥接。",
        goal_en="Implement the 8-stage RVQ residual quantization loop and (T, Q) to (Q, T) axis swap.",
        hint_zh="每一级量化当前残差并从残差中减去最近邻码字，前缀截断严格因果一致。",
        hint_en="Quantize the running residual at each stage and subtract the selected code vector.",
    ),
    "E03-11": StudentTaskSpec(
        id="E03-11",
        stub_file="codes/chapters/ch03/student/stubs.py",
        todo_fn_name="todo_e03_11_codec_bitrate_bps",
        fn=student_run_e03_11,
        ref_param_fn=_ref_e03_11,
        params=(
            ParamSpec(
                name="frame_rate_hz",
                kind="float",
                default=12.5,
                min_val=5.0,
                max_val=100.0,
                desc_zh="主干离散帧率 (Hz)",
                desc_en="Primary discrete tokenizer frame rate in Hz.",
            ),
        ),
        goal_zh="计算离散音频编解码器在可变截断码本数下的理论比特率。",
        goal_en="Compute discrete audio codec bitrates under variable codebook truncation.",
        hint_zh="比特率等于帧率乘以各级码本 log2(V_q) 之和。",
        hint_en="Bitrate equals frame rate multiplied by the sum of log2(V_q) across active codebooks.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
