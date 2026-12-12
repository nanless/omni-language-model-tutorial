"""Chapter 14 perceptual & proxy evaluation diagnostics: SIM-o/r, MOS drift, UTMOS/TTSDS2, DEAF/AudioJudge.

Textbook anchors:
    - Chapter 14 §14.2.2: Red Line #1 (cross-panel MOS drift vs. paired CMOS) &
                          Red Line #2B (DEAF acoustic blindness & AudioJudge order-flip bias)
    - Chapter 14 §14.3.3: SIM-o vs. SIM-r hypersphere codec-coloration bias — Eq. (14-6)–(14-7)
    - Chapter 14 §14.7.2: Proxy metric rank correlation (Spearman/Kendall) & near-human ceiling compression

Epistemic classification:
    - [Exact Algorithm] `spearman_rank_corr`, `kendall_tau_a`
    - [Mechanistic Toy] `simulate_sim_o_vs_sim_r`, `simulate_cross_panel_mos_shift`, `deaf_and_order_bias_audit`
    - [Stylized Curve]  `proxy_calibration_and_ceiling_audit`
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

__all__ = [
    "deaf_and_order_bias_audit",
    "kendall_tau_a",
    "proxy_calibration_and_ceiling_audit",
    "simulate_cross_panel_mos_shift",
    "simulate_sim_o_vs_sim_r",
    "spearman_rank_corr",
]


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalize every row of x with shape (..., D) onto the unit hypersphere."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)  # (..., 1)
    return x / np.maximum(norms, 1e-12)


def simulate_sim_o_vs_sim_r(
    rng: np.random.Generator,
    *,
    n_utterances: int = 80,
    dim: int = 64,
    alpha_resyn: float = 0.72,
    gamma_gen: float = 0.66,
    eta_content: float = 0.55,
    beta_coloration: float = 0.68,
    noise_std: float = 0.08,
) -> dict[str, float]:
    """[Mechanistic Toy] Hypersphere model of SIM-o (raw prompt) vs. SIM-r (resynthesized prompt).

    Anchors: Chapter 14 §14.3.3, Eq. (14-6)–(14-7).
    Analytical zero-noise identities (for orthogonal speaker u_s, content v_1, codec c):
        SIM-o = gamma / sqrt(gamma^2 + eta^2 + beta^2)
        SIM-r = (alpha * gamma + beta^2) / (sqrt(alpha^2 + beta^2) * sqrt(gamma^2 + eta^2 + beta^2))
    Shared codec coloration beta * c adds +beta^2 to SIM-r's numerator, creating
    systematic positive inflation and cross-codec rank inversions.
    """
    # Reserve axis 0 for shared codec coloration direction c; speaker/content span dims [1:].
    c_vec = np.zeros((1, dim), dtype=np.float64)  # (1, D)
    c_vec[0, 0] = 1.0

    # Random orthogonal speaker u_s and independent content v_1 in dims [1:]
    raw_u = rng.standard_normal((n_utterances, dim))  # (N, D)
    raw_u[:, 0] = 0.0
    u_spk = _unit_rows(raw_u)  # (N, D)

    raw_v = rng.standard_normal((n_utterances, dim))  # (N, D)
    raw_v[:, 0] = 0.0
    # Why: Gram-Schmidt orthogonalization ensures exact zero-noise agreement with Eq. (14-7).
    proj = np.sum(raw_v * u_spk, axis=1, keepdims=True) * u_spk  # (N, D)
    v_content = _unit_rows(raw_v - proj)  # (N, D)

    eps1 = rng.standard_normal((n_utterances, dim)) * (noise_std / math.sqrt(dim))  # (N, D)
    eps2 = rng.standard_normal((n_utterances, dim)) * (noise_std / math.sqrt(dim))  # (N, D)

    e_ref = u_spk  # (N, D)
    e_resyn = _unit_rows(alpha_resyn * u_spk + beta_coloration * c_vec + eps1)  # (N, D)
    e_gen = _unit_rows(gamma_gen * u_spk + eta_content * v_content + beta_coloration * c_vec + eps2)  # (N, D)

    sim_o = np.sum(e_gen * e_ref, axis=1)    # (N,)
    sim_r = np.sum(e_gen * e_resyn, axis=1)  # (N,)

    denom_gen = math.sqrt(gamma_gen**2 + eta_content**2 + beta_coloration**2)
    denom_resyn = math.sqrt(alpha_resyn**2 + beta_coloration**2)
    theo_sim_o = gamma_gen / denom_gen
    theo_sim_r = (alpha_resyn * gamma_gen + beta_coloration**2) / (denom_resyn * denom_gen)

    return {
        "mean_sim_o": float(np.mean(sim_o)),
        "mean_sim_r": float(np.mean(sim_r)),
        "mean_bias_r_minus_o": float(np.mean(sim_r - sim_o)),
        "std_sim_o": float(np.std(sim_o, ddof=1)),
        "std_sim_r": float(np.std(sim_r, ddof=1)),
        "theory_sim_o": float(theo_sim_o),
        "theory_sim_r": float(theo_sim_r),
        "theory_bias": float(theo_sim_r - theo_sim_o),
    }


def simulate_cross_panel_mos_shift(
    true_qualities: Sequence[float],
    panel_a_idx: Sequence[int],
    panel_b_idx: Sequence[int],
    rng: np.random.Generator,
    *,
    n_raters: int = 30,
    anchor_weight: float = 0.25,
    rater_sigma: float = 0.35,
) -> dict[str, Any]:
    """[Mechanistic Toy] Red Line #1: range-equalizing anchor drift across two MOS panels.

    Anchors: Chapter 14 §14.2.2 (Red Line #1, ITU-T P.800 ACR vs. paired CMOS).
    Under ACR, raters stretch ratings toward [1, 5] relative to the panel's stimulus span.
    Placing the same system inside a weak-anchor vs. strong-anchor panel creates a ~0.5+ pt
    phantom shift, whereas same-panel paired CMOS (-3..+3) preserves exact ordering.
    """
    q = np.asarray(true_qualities, dtype=np.float64)  # (M,)

    def _run_panel(indices: Sequence[int]) -> dict[int, dict[str, float]]:
        sub = q[list(indices)]  # (K,)
        p_min, p_max = float(np.min(sub)), float(np.max(sub))
        span = max(p_max - p_min, 1e-6)
        out: dict[int, dict[str, float]] = {}
        for idx in indices:
            # Why: range-equalized rating expectation mixes true quality with panel-relative stretch.
            rel_scaled = 1.3 + 3.4 * ((q[idx] - p_min) / span)
            mu = (1.0 - anchor_weight) * q[idx] + anchor_weight * rel_scaled
            ratings = np.clip(rng.normal(mu, rater_sigma, size=n_raters), 1.0, 5.0)  # (R,)
            mean_val = float(np.mean(ratings))
            se = float(np.std(ratings, ddof=1) / math.sqrt(n_raters))
            # t_{0.975, df=29} = 2.0452 (use 1.96 + small-sample correction for general n_raters)
            t_crit = 2.0452 if n_raters == 30 else 1.96 + 2.5 / max(n_raters - 1, 1)
            out[int(idx)] = {
                "mean_mos": mean_val,
                "ci95_half": float(t_crit * se),
                "expected_mu": float(mu),
            }
        return out

    panel_a = _run_panel(panel_a_idx)
    panel_b = _run_panel(panel_b_idx)

    shared = sorted(set(panel_a_idx).intersection(panel_b_idx))
    shifts = {
        idx: panel_a[idx]["mean_mos"] - panel_b[idx]["mean_mos"]
        for idx in shared
    }

    # Paired CMOS between first and last systems in panel_b (eliminates cross-panel anchor drift)
    sys_a, sys_b = int(panel_b_idx[0]), int(panel_b_idx[-1])
    true_diff = float(q[sys_b] - q[sys_a])
    cmos_samples = np.clip(
        rng.normal(1.2 * true_diff, 0.25, size=n_raters),  # (R,)
        -3.0,
        3.0,
    )
    cmos_mean = float(np.mean(cmos_samples))
    cmos_se = float(np.std(cmos_samples, ddof=1) / math.sqrt(n_raters))
    t_crit = 2.0452 if n_raters == 30 else 1.96 + 2.5 / max(n_raters - 1, 1)

    return {
        "panel_a": panel_a,
        "panel_b": panel_b,
        "shared_indices": shared,
        "cross_panel_shifts": shifts,
        "paired_cmos": {
            "sys_low": sys_a,
            "sys_high": sys_b,
            "true_diff": true_diff,
            "cmos_mean": cmos_mean,
            "cmos_ci95_half": float(t_crit * cmos_se),
        },
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute deterministic 1-based average ranks (handling ties cleanly) on (N,) array."""
    x = np.asarray(x, dtype=np.float64)  # (N,)
    order = np.argsort(x, kind="mergesort")  # (N,)
    ranks = np.empty_like(x, dtype=np.float64)  # (N,)
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """[Exact Algorithm] Exact Spearman rank correlation rho in [-1, 1] (§14.7.2)."""
    rx = _average_ranks(np.asarray(x, dtype=np.float64))  # (N,)
    ry = _average_ranks(np.asarray(y, dtype=np.float64))  # (N,)
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    denom = math.sqrt(float(np.sum(rx_c**2) * np.sum(ry_c**2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx_c * ry_c) / denom)


def kendall_tau_a(x: Sequence[float], y: Sequence[float]) -> float:
    """[Exact Algorithm] Exact Kendall tau-a rank correlation over all n(n-1)/2 pairs (§14.7.2)."""
    ax = np.asarray(x, dtype=np.float64)  # (N,)
    ay = np.asarray(y, dtype=np.float64)  # (N,)
    n = len(ax)
    if n < 2:
        return 0.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = ax[i] - ax[j]
            dy = ay[i] - ay[j]
            prod = dx * dy
            if prod > 0:
                conc += 1
            elif prod < 0:
                disc += 1
    total_pairs = n * (n - 1) // 2
    return float((conc - disc) / total_pairs)


def proxy_calibration_and_ceiling_audit() -> dict[str, Any]:
    """[Stylized Curve] Quantify neural MOS ceiling compression vs. multi-axis human preference.

    Anchors: Chapter 14 §14.7.2 (UTMOS ceiling inversion vs. TTSDS2 multi-factor alignment).
    Constructs an 8-system cohort spanning low-quality artifacts (MOS 2.4..3.9) and a
    near-human ceiling regime (MOS 4.06..4.65) where over-smoothed monotone TTS games
    UTMOS > 4.35 while losing in blind listening to expressive speech and human reference.
    """
    systems = [
        {"name": "LowBitrate-Vocoder", "human_mos": 2.45, "utmos": 2.38, "ttsds2": 58.2},
        {"name": "Noisy-Clone", "human_mos": 3.05, "utmos": 3.12, "ttsds2": 66.4},
        {"name": "Fast-NonAR-Base", "human_mos": 3.55, "utmos": 3.68, "ttsds2": 73.1},
        {"name": "Clean-Neutral-TTS", "human_mos": 3.92, "utmos": 4.08, "ttsds2": 78.5},
        {"name": "OverSmooth-Monotone", "human_mos": 4.06, "utmos": 4.38, "ttsds2": 77.2},
        {"name": "Balanced-AR-TTS", "human_mos": 4.28, "utmos": 4.29, "ttsds2": 83.4},
        {"name": "Expressive-Natural", "human_mos": 4.48, "utmos": 4.24, "ttsds2": 87.9},
        {"name": "Human-Reference", "human_mos": 4.65, "utmos": 4.18, "ttsds2": 91.6},
    ]
    h_all = [s["human_mos"] for s in systems]
    u_all = [s["utmos"] for s in systems]
    t_all = [s["ttsds2"] for s in systems]

    # Top-4 near-human ceiling regime (indices 4..7) where single-axis UTMOS inverts
    h_top = h_all[4:]
    u_top = u_all[4:]
    t_top = t_all[4:]

    u_arr = np.asarray(u_all, dtype=np.float64)  # (8,)
    h_arr = np.asarray(h_all, dtype=np.float64)  # (8,)
    slope, intercept = np.polyfit(u_arr, h_arr, 1)
    pred_linear = slope * u_arr + intercept  # (8,)
    rmse_linear_all = float(np.sqrt(np.mean((pred_linear - h_arr) ** 2)))
    rmse_linear_top4 = float(np.sqrt(np.mean((pred_linear[4:] - h_arr[4:]) ** 2)))

    return {
        "systems": systems,
        "full_utmos_spearman": spearman_rank_corr(u_all, h_all),
        "full_utmos_kendall": kendall_tau_a(u_all, h_all),
        "full_ttsds2_spearman": spearman_rank_corr(t_all, h_all),
        "top4_utmos_spearman": spearman_rank_corr(u_top, h_top),
        "top4_utmos_kendall": kendall_tau_a(u_top, h_top),
        "top4_ttsds2_spearman": spearman_rank_corr(t_top, h_top),
        "top4_ttsds2_kendall": kendall_tau_a(t_top, h_top),
        "linear_cal_slope": float(slope),
        "linear_cal_intercept": float(intercept),
        "rmse_linear_all": rmse_linear_all,
        "rmse_linear_top4": rmse_linear_top4,
    }


def deaf_and_order_bias_audit(
    rng: np.random.Generator,
    *,
    n_pairs: int = 120,
    text_dominance_weight: float = 0.68,
    position_primacy_bias: float = 0.42,
) -> dict[str, float]:
    """[Mechanistic Toy] Simulate DEAF (arXiv:2603.18048) & AudioJudge (2507.12705) biases.

    Anchors: Chapter 14 §14.2.2 (Red Line #2B: Audio-LLM judge acoustic blindness & swap check).
    1. Conflict probe: acoustic ground truth favors A (+1.0) while text transcript favors B (-1.0).
       A text-dominant Audio-LLM judge follows text whenever w_text > 0.5.
    2. Pairwise order-bias probe: judge logit = true_delta + primacy_bias (first slot favored).
       Running both (A, B) and (B, A) exposes flip inconsistency and removes directional bias.
    """
    # Part 1: DEAF acoustic-vs-text conflict trials
    acoustic_cue = rng.normal(1.0, 0.55, size=n_pairs)  # (N,) true acoustic evidence for class 1
    text_cue = rng.normal(-1.0, 0.55, size=n_pairs)     # (N,) conflicting transcript cue for class 0
    judge_score = (1.0 - text_dominance_weight) * acoustic_cue + text_dominance_weight * text_cue  # (N,)
    acoustic_faithfulness = float(np.mean(judge_score > 0.0))
    text_hijack_rate = 1.0 - acoustic_faithfulness

    # Part 2: AudioJudge pairwise A/B position bias
    true_delta = rng.normal(0.0, 0.65, size=n_pairs)  # (N,) >0 means A truly better than B
    noise_ab = rng.normal(0.0, 0.15, size=n_pairs)    # (N,)
    noise_ba = rng.normal(0.0, 0.15, size=n_pairs)    # (N,)

    # Forward order (A first, B second): first slot gets +position_primacy_bias
    vote_ab = (true_delta + position_primacy_bias + noise_ab) > 0.0  # (N,) bool
    # Swapped order (B first, A second): B gets +primacy -> A gets -primacy
    vote_ba_picks_a = (true_delta - position_primacy_bias + noise_ba) > 0.0  # (N,) bool

    # One-way accuracy & first-slot win rate
    true_a_wins = true_delta > 0.0  # (N,) bool
    one_way_acc = float(np.mean(vote_ab == true_a_wins))
    one_way_first_slot_rate = float(np.mean(vote_ab))

    # Why: keeping only order-consistent votes eliminates directional primacy bias at the cost of ties.
    consistent = vote_ab == vote_ba_picks_a  # (N,) bool
    order_flip_rate = float(np.mean(~consistent))
    consensus_acc_on_decided = float(
        np.mean(vote_ab[consistent] == true_a_wins[consistent])
    ) if np.any(consistent) else 0.0
    consensus_a_rate = float(np.mean(vote_ab[consistent])) if np.any(consistent) else 0.5

    return {
        "acoustic_faithfulness": acoustic_faithfulness,
        "text_hijack_rate": text_hijack_rate,
        "one_way_acc": one_way_acc,
        "one_way_first_slot_rate": one_way_first_slot_rate,
        "order_flip_rate": order_flip_rate,
        "consensus_decided_rate": float(np.mean(consistent)),
        "consensus_acc_on_decided": consensus_acc_on_decided,
        "consensus_a_rate": consensus_a_rate,
    }
