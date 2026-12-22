"""Student micro-lab task registry for Chapter 10 (3 tasks: E10-02, E10-08, E10-11)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from codes.chapters.ch10.core.data_curriculum_mixer import voice_tax_replay_retention
from codes.chapters.ch10.core.grpo_dpo_diffro_toy import (
    dpo_duration_bias_demo,
    dpo_loss_and_grad,
    grpo_group_advantage_and_objective,
    grpo_zero_variance_collapse_sim,
)
from codes.chapters.ch10.student import stubs

try:
    from codes.chapters.ch00.cli_runner import (
        ParamSpec,
        StudentTaskSpec,
        StudentTodoError,
    )
except ImportError:
    from dataclasses import dataclass
    from typing import Callable

    StudentTodoError = stubs.StudentTodoError  # type: ignore[misc]

    @dataclass(frozen=True)
    class ParamSpec:
        name: str
        kind: str
        default: Any
        min_val: Any = None
        max_val: Any = None
        choices: tuple[Any, ...] = ()
        desc_zh: str = ""
        desc_en: str = ""

    @dataclass(frozen=True)
    class StudentTaskSpec:
        id: str
        stub_file: str
        todo_fn_name: str
        fn: Callable[..., Any]
        ref_param_fn: Callable[..., Any] | None = None
        params: tuple[ParamSpec, ...] = ()
        goal_zh: str = ""
        goal_en: str = ""
        hint_zh: str = ""
        hint_en: str = ""
        rtol: float = 1e-4
        atol: float = 1e-4


def _ref_e10_02(
    n_steps: int = 1000,
    gamma_forget: float = 0.0024,
    gamma_restore: float = 0.0060,
    gamma_audio: float = 0.0048,
) -> dict[str, Any]:
    rhos = np.array([0.0, 0.1, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    vt = voice_tax_replay_retention(
        rhos,
        n_steps=int(n_steps),
        gamma_forget=float(gamma_forget),
        gamma_restore=float(gamma_restore),
        gamma_audio=float(gamma_audio),
    )
    fine_rhos = np.linspace(0.0, 1.0, 101)
    vt_fine = voice_tax_replay_retention(
        fine_rhos,
        n_steps=int(n_steps),
        gamma_forget=float(gamma_forget),
        gamma_restore=float(gamma_restore),
        gamma_audio=float(gamma_audio),
    )
    return {
        "text_acc_rho00": round(float(vt["text_acc"][0]), 4),
        "audio_acc_rho00": round(float(vt["audio_acc"][0]), 4),
        "voice_tax_drop_rho00": round(float(vt["voice_tax_drop"][0]), 4),
        "text_acc_rho50": round(float(vt["text_acc"][3]), 4),
        "audio_acc_rho50": round(float(vt["audio_acc"][3]), 4),
        "voice_tax_drop_rho50": round(float(vt["voice_tax_drop"][3]), 4),
        "text_acc_rho100": round(float(vt["text_acc"][5]), 4),
        "audio_acc_rho100": round(float(vt["audio_acc"][5]), 4),
        "optimal_replay_ratio": round(float(vt_fine["optimal_replay_ratio"]), 2),
        "optimal_joint_score": round(float(vt_fine["optimal_joint_score"]), 4),
    }


def _ref_e10_08(
    beta: float = 0.2,
    len_w: int = 160,
    len_l: int = 80,
) -> dict[str, Any]:
    eps = 1e-6
    b = float(beta)
    dpo_toy = dpo_loss_and_grad(logp_w=-10.0, logp_l=-14.0, ref_logp_w=-12.0, ref_logp_l=-13.0, beta=b)
    dpo_ref = dpo_loss_and_grad(logp_w=-12.0, logp_l=-13.0, ref_logp_w=-12.0, ref_logp_l=-13.0, beta=b)
    num_gw = (
        dpo_loss_and_grad(-10.0 + eps, -14.0, -12.0, -13.0, beta=b)["loss"]
        - dpo_loss_and_grad(-10.0 - eps, -14.0, -12.0, -13.0, beta=b)["loss"]
    ) / (2.0 * eps)
    dur_bias = dpo_duration_bias_demo(len_w=int(len_w), len_l=int(len_l))
    return {
        "toy_margin": round(float(dpo_toy["margin"]), 6),
        "toy_loss": round(float(dpo_toy["loss"]), 6),
        "toy_grad_w": round(float(dpo_toy["grad_logp_w"]), 6),
        "grad_fd_err": abs(float(dpo_toy["grad_logp_w"]) - num_gw),
        "ref_limit_loss": round(float(dpo_ref["loss"]), 6),
        "ref_limit_err": abs(float(dpo_ref["loss"]) - math.log(2.0)),
        "raw_seq_gap_duration_bias": round(dur_bias["raw_seq_gap"], 2),
        "dpo_skewed_grad_w": dur_bias["dpo_skewed_grad_w"],
        "dpo_skewed_grad_l": dur_bias["dpo_skewed_grad_l"],
        "dpo_skewed_margin": round(dur_bias["dpo_skewed_margin"], 4),
    }


def _ref_e10_11(
    eps_clip: float = 0.2,
    beta_kl: float = 0.04,
    group_size: int = 8,
) -> dict[str, Any]:
    r_hand = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    lp_old_4 = np.full((4, 3), -2.0, dtype=np.float64)
    lp_new_4 = lp_old_4 + np.array([[0.10, 0.05, 0.00], [0.25, 0.00, 0.00], [-0.10, 0.00, 0.00], [-0.30, 0.00, 0.00]])
    lp_ref_4 = lp_old_4 - 0.05
    grpo_ok = grpo_group_advantage_and_objective(
        r_hand,
        lp_new_4,
        lp_old_4,
        token_logp_ref=lp_ref_4,
        eps_clip=float(eps_clip),
        beta_kl=float(beta_kl),
        delta_std=0.0,
    )
    grpo_tie = grpo_group_advantage_and_objective(
        np.ones(4), lp_new_4, lp_old_4, token_logp_ref=None, eps_clip=float(eps_clip), beta_kl=0.0
    )
    tie_kl = grpo_group_advantage_and_objective(
        np.ones(4), lp_new_4, lp_old_4, token_logp_ref=lp_ref_4, beta_kl=float(beta_kl)
    )
    coll = grpo_zero_variance_collapse_sim(
        np.array([0.05, 0.20, 0.50, 0.80, 0.95]), group_size=int(group_size), n_trials=2000, seed=2026
    )
    return {
        "hand_advantages": [round(float(x), 4) for x in grpo_ok["advantages"]],
        "hand_j_grpo": round(grpo_ok["j_grpo"], 6),
        "hand_mean_kl": round(grpo_ok["mean_kl"], 6),
        "hand_clipped_frac": round(grpo_ok["clipped_frac"], 4),
        "tie_zero_var_flag": grpo_tie["zero_variance_collapse"],
        "tie_with_kl_grad_norm": tie_kl["grad_l2_norm"],
        "tie_grad_norm": grpo_tie["grad_l2_norm"],
        "collapse_p05_g8": round(float(coll["analytic_collapse_prob"][0]), 4),
        "collapse_p50_g8": round(float(coll["analytic_collapse_prob"][2]), 4),
        "collapse_p95_g8": round(float(coll["analytic_collapse_prob"][4]), 4),
        "collapse_mc_max_err": round(coll["max_mc_err"], 4),
    }


def _call_e10_02(**kwargs: Any) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    return stubs.todo_e10_02_text_replay_pareto(**kwargs)


def _call_e10_08(
    beta: float = 0.2,
    len_w: int = 160,
    len_l: int = 80,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    eps = 1e-6
    b = float(beta)
    lw_i, ll_i = int(len_w), int(len_l)

    dpo_toy = stubs.todo_e10_08_dpo_margin_and_grad(-10.0, -14.0, -12.0, -13.0, beta=b)
    dpo_ref = stubs.todo_e10_08_dpo_margin_and_grad(-12.0, -13.0, -12.0, -13.0, beta=b)
    dpo_plus = stubs.todo_e10_08_dpo_margin_and_grad(-10.0 + eps, -14.0, -12.0, -13.0, beta=b)
    dpo_minus = stubs.todo_e10_08_dpo_margin_and_grad(-10.0 - eps, -14.0, -12.0, -13.0, beta=b)
    num_gw = (float(dpo_plus["loss"]) - float(dpo_minus["loss"])) / (2.0 * eps)

    # Duration-bias clip uses fixed beta_dpo=0.1 and skewed per-token reference rates (-1.02, -1.42)
    logp_w_dur = -1.10 * float(lw_i)
    logp_l_dur = -1.35 * float(ll_i)
    ref_w_dur = -1.02 * float(lw_i)
    ref_l_dur = -1.42 * float(ll_i)
    dpo_skew = stubs.todo_e10_08_dpo_margin_and_grad(logp_w_dur, logp_l_dur, ref_w_dur, ref_l_dur, beta=0.1)

    return {
        "toy_margin": round(float(dpo_toy["margin"]), 6),
        "toy_loss": round(float(dpo_toy["loss"]), 6),
        "toy_grad_w": round(float(dpo_toy["grad_logp_w"]), 6),
        "grad_fd_err": abs(float(dpo_toy["grad_logp_w"]) - num_gw),
        "ref_limit_loss": round(float(dpo_ref["loss"]), 6),
        "ref_limit_err": abs(float(dpo_ref["loss"]) - math.log(2.0)),
        "raw_seq_gap_duration_bias": round(logp_w_dur - logp_l_dur, 2),
        "dpo_skewed_grad_w": float(dpo_skew["grad_logp_w"]),
        "dpo_skewed_grad_l": float(dpo_skew["grad_logp_l"]),
        "dpo_skewed_margin": round(float(dpo_skew["margin"]), 4),
    }


def _call_e10_11(
    eps_clip: float = 0.2,
    beta_kl: float = 0.04,
    group_size: int = 8,
    **kwargs: Any,
) -> dict[str, Any]:
    kwargs.pop("trace", None)
    kwargs.pop("lang", None)
    r_hand = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    lp_old_4 = np.full((4, 3), -2.0, dtype=np.float64)
    lp_new_4 = lp_old_4 + np.array([[0.10, 0.05, 0.00], [0.25, 0.00, 0.00], [-0.10, 0.00, 0.00], [-0.30, 0.00, 0.00]])
    lp_ref_4 = lp_old_4 - 0.05

    grpo_ok = stubs.todo_e10_11_grpo_group_advantage(
        r_hand,
        lp_new_4,
        lp_old_4,
        token_logp_ref=lp_ref_4,
        eps_clip=float(eps_clip),
        beta_kl=float(beta_kl),
    )
    grpo_tie = stubs.todo_e10_11_grpo_group_advantage(
        np.ones(4, dtype=np.float64),
        lp_new_4,
        lp_old_4,
        token_logp_ref=None,
        eps_clip=float(eps_clip),
        beta_kl=0.0,
    )
    tie_kl = stubs.todo_e10_11_grpo_group_advantage(
        np.ones(4, dtype=np.float64),
        lp_new_4,
        lp_old_4,
        token_logp_ref=lp_ref_4,
        eps_clip=float(eps_clip),
        beta_kl=float(beta_kl),
    )
    pass_probs = np.array([0.05, 0.20, 0.50, 0.80, 0.95], dtype=np.float64)
    g = int(group_size)
    rng = np.random.default_rng(2026)
    analytic_collapse = pass_probs**g + (1.0 - pass_probs) ** g
    mc_collapse = np.zeros_like(pass_probs)
    for idx, p in enumerate(pass_probs):
        draws = rng.random((2000, g)) < float(p)
        sums = np.sum(draws, axis=1)
        mc_collapse[idx] = float(np.mean((sums == 0) | (sums == g)))
    max_mc_err = float(np.max(np.abs(analytic_collapse - mc_collapse)))

    return {
        "hand_advantages": [round(float(x), 4) for x in grpo_ok["advantages"]],
        "hand_j_grpo": round(float(grpo_ok["j_grpo"]), 6),
        "hand_mean_kl": round(float(grpo_ok["mean_kl"]), 6),
        "hand_clipped_frac": round(float(grpo_ok["clipped_frac"]), 4),
        "tie_zero_var_flag": bool(grpo_tie["zero_variance_collapse"]),
        "tie_with_kl_grad_norm": float(tie_kl["grad_l2_norm"]),
        "tie_grad_norm": float(grpo_tie["grad_l2_norm"]),
        "collapse_p05_g8": round(float(analytic_collapse[0]), 4),
        "collapse_p50_g8": round(float(analytic_collapse[2]), 4),
        "collapse_p95_g8": round(float(analytic_collapse[4]), 4),
        "collapse_mc_max_err": round(max_mc_err, 4),
    }


STUDENT_TASKS: dict[str, StudentTaskSpec] = {
    "E12-02": StudentTaskSpec(
        id="E12-02",
        stub_file="codes/chapters/ch10/student/stubs.py",
        todo_fn_name="todo_e10_02_text_replay_pareto",
        fn=_call_e10_02,
        ref_param_fn=_ref_e10_02,
        params=(
            ParamSpec("n_steps", "int", 1000, min_val=100, max_val=5000, desc_zh="继续预训练步数 S", desc_en="Continual pretraining steps S"),
            ParamSpec("gamma_forget", "float", 0.0024, min_val=0.0005, max_val=0.01, desc_zh="文本遗忘速率", desc_en="Text forgetting rate constant"),
            ParamSpec("gamma_restore", "float", 0.0060, min_val=0.001, max_val=0.02, desc_zh="文本回放恢复速率", desc_en="Text replay restoration rate constant"),
            ParamSpec("gamma_audio", "float", 0.0048, min_val=0.001, max_val=0.02, desc_zh="音频能力增长速率", desc_en="Audio capability growth rate constant"),
        ),
        goal_zh="求解双态文本回放遗忘曲线 ODE，并定位调和均值帕累托膝点。",
        goal_en="Solve the two-state text-replay forgetting ODE and locate the harmonic-mean Pareto knee.",
        hint_zh="先求稳态 r_eq 与指数松弛 r_txt(S)，再对 101 个候选回放比例取最大调和均值。",
        hint_en="Compute stationary retention r_eq and exponential relaxation r_txt(S), then maximize the harmonic mean over 101 replay ratios.",
    ),
    "E12-08": StudentTaskSpec(
        id="E12-08",
        stub_file="codes/chapters/ch10/student/stubs.py",
        todo_fn_name="todo_e10_08_dpo_margin_and_grad",
        fn=_call_e10_08,
        ref_param_fn=_ref_e10_08,
        params=(
            ParamSpec("beta", "float", 0.2, min_val=0.01, max_val=2.0, desc_zh="DPO 逆温度 beta", desc_en="DPO inverse temperature beta"),
            ParamSpec("len_w", "int", 160, min_val=20, max_val=400, desc_zh="胜者序列 token 长度", desc_en="Winning clip token length"),
            ParamSpec("len_l", "int", 80, min_val=20, max_val=400, desc_zh="败者序列 token 长度", desc_en="Losing clip token length"),
        ),
        goal_zh="推导并实现 DPO 隐式奖励边际、softplus 损失与解析梯度。",
        goal_en="Derive and implement DPO implicit reward margin, softplus loss, and analytic gradients.",
        hint_zh="用 logaddexp(0, x) 或 max(x, 0) + log1p(exp(-|x|)) 稳定计算 softplus。",
        hint_en="Use numerically stable softplus and compute exact analytic gradients w.r.t. logp_w and logp_l.",
    ),
    "E13-01": StudentTaskSpec(
        id="E13-01",
        stub_file="codes/chapters/ch10/student/stubs.py",
        todo_fn_name="todo_e10_11_grpo_group_advantage",
        fn=_call_e10_11,
        ref_param_fn=_ref_e10_11,
        params=(
            ParamSpec("eps_clip", "float", 0.2, min_val=0.05, max_val=0.5, desc_zh="PPO 裁剪阈值 eps", desc_en="PPO clip bound eps"),
            ParamSpec("beta_kl", "float", 0.04, min_val=0.0, max_val=0.5, desc_zh="Schulman k3 KL 权重", desc_en="Schulman k3 KL penalty weight"),
            ParamSpec("group_size", "int", 8, min_val=2, max_val=32, desc_zh="GRPO 采样组大小 G", desc_en="GRPO rollout group size G"),
        ),
        goal_zh="实现 GRPO 组相对优势 (ddof=0)、裁剪代理目标与 Schulman k3 KL 惩罚。",
        goal_en="Implement GRPO group-relative advantage (ddof=0), clipped surrogate objective, and Schulman k3 KL penalty.",
        hint_zh="方差严格为零时将优势置零；k3 = exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1。",
        hint_en="Zero out advantages when std == 0; use k3 = exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1.",
    ),
}

__all__ = ["ParamSpec", "STUDENT_TASKS", "StudentTaskSpec", "StudentTodoError"]
