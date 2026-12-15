"""Chapter 13 pure-NumPy core: few-step flow-matching distillation & long-audio dynamic compute.

Textbook anchors: Chapter 13 (§13.4.1–§13.4.2), Equations (13-14)–(13-21).

Epistemic scope:
  - [Exact Algorithm]: Analytically solvable 2D curved spiral ODE flow map, explicit Euler &
    Midpoint (RK2) solvers, forward lower-endpoint MeanFlow average velocity & PDE identity
    (Eq. 13-17, 13-18), Shortcut binary self-consistency (Eq. 13-16), few-step NFE/RTFx table
    (Eq. 13-14..13-18), Triage closed-form pre-prefill ridge attention pruner (Eq. 13-19),
    AudioTETRIS geometric transition pruner (Eq. 13-20), and a two-group layer budget
    memory ratio (Eq. 13-21).
  - [Mechanistic Toy]: SPAR-K periodic alternating early-exit vs. naive early-exit KV drift
    recurrence (`spark_periodic_early_exit_sim`, §13.4.2).

Uses strict N2 continuous flow time tau in [0, 1] (endpoints tau_src, tau_dst).
"""
from __future__ import annotations

import math
from typing import Callable
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Analytically Solvable 2D Curved Flow + MeanFlow / Shortcut / LSD
# ---------------------------------------------------------------------------

def _rot2d(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def curved_flow_exact_map(
    z_src: np.ndarray,
    tau_src: float,
    tau_dst: float,
    z_target: np.ndarray,
    *,
    omega: float = 2.4,
    decay: float = 1.6,
) -> np.ndarray:
    """[Exact Algorithm] Exact two-time flow map X_{tau_src, tau_dst}(z_src) for a 2D spiral ODE (Ch. 13 §13.4.1, Eq. 13-14–13-18).

    Underlying linear time-invariant ODE toward target z_target:
        d(z - z_target) / dtau = (-decay * I + omega * J) (z - z_target),
    where J = [[0, -1], [1, 0]] is the 90-deg rotation generator.
    Exact solution over dt = tau_dst - tau_src:
        z(tau_dst) = z_target + exp(-decay * dt) * R(omega * dt) (z_src - z_target).
    Because the trajectory curves strongly (high omega), 1-2 step naive Euler suffers
    huge truncation overshoot, while exact MeanFlow / Shortcut / LSD flow maps jump
    directly along X_{tau_src, tau_dst} with zero discretization error.
    """
    z = np.asarray(z_src, dtype=np.float64)
    zt = np.asarray(z_target, dtype=np.float64)
    dt = float(tau_dst - tau_src)
    scale = math.exp(-decay * dt)
    rot = _rot2d(omega * dt)
    diff = z - zt
    if diff.ndim == 1:
        return zt + scale * (rot @ diff)
    return zt + scale * (diff @ rot.T)


def curved_flow_velocity(
    z: np.ndarray,
    tau: float,
    z_target: np.ndarray,
    *,
    omega: float = 2.4,
    decay: float = 1.6,
) -> np.ndarray:
    """[Exact Algorithm] Instantaneous spiral velocity v(z, tau) = (-decay*I + omega*J)(z - z_target) (Ch. 13 §13.4.1)."""
    _ = tau  # autonomous curved vector field
    z_arr = np.asarray(z, dtype=np.float64)
    zt = np.asarray(z_target, dtype=np.float64)
    a_mat = np.array([[-decay, -omega], [omega, -decay]], dtype=np.float64)
    diff = z_arr - zt
    if diff.ndim == 1:
        return a_mat @ diff
    return diff @ a_mat.T


def exact_meanflow_avg_velocity(
    z_src: np.ndarray,
    tau_src: float,
    tau_dst: float,
    z_target: np.ndarray,
    *,
    omega: float = 2.4,
    decay: float = 1.6,
) -> np.ndarray:
    """[Exact Algorithm] Forward lower-endpoint MeanFlow average velocity u(z_src, tau_src, tau_dst) (Ch. 13 §13.4.1, Eq. 13-17).

    Under Rule N2 (tau=0 noise z_0 -> tau=1 clean audio z_1, tau_src <= tau_dst):
        u(z(tau_src), tau_src, tau_dst) = (z(tau_dst) - z(tau_src)) / (tau_dst - tau_src)
                                        = (X_{tau_src, tau_dst}(z_src) - z_src) / (tau_dst - tau_src),
    so direct 1-step forward generation is z_1 = z_0 + u(z_0, 0, 1).
    As tau_dst -> tau_src, u converges cleanly to instantaneous velocity v(z_src, tau_src).
    """
    dt = float(tau_dst - tau_src)
    if abs(dt) < 1e-10:
        return curved_flow_velocity(z_src, tau_src, z_target, omega=omega, decay=decay)
    z_dst = curved_flow_exact_map(z_src, tau_src, tau_dst, z_target, omega=omega, decay=decay)
    return (z_dst - np.asarray(z_src, dtype=np.float64)) / dt


def verify_meanflow_identity(
    z_src: np.ndarray,
    tau_src: float,
    tau_dst: float,
    z_target: np.ndarray,
    *,
    omega: float = 2.4,
    decay: float = 1.6,
    eps: float = 1e-6,
) -> dict[str, float]:
    """[Exact Algorithm] Numerically verify forward lower-endpoint MeanFlow PDE Identity (Ch. 13 §13.4.1, Eq. 13-17–13-18).

        u(z, tau_src, tau_dst) = v(z, tau_src) + (tau_dst - tau_src) * (d/dtau_src) u(z, tau_src, tau_dst),
    where the total derivative along the forward flow at the lower endpoint is:
        (d/dtau_src) u = (partial_z u) @ v(z, tau_src) + partial_{tau_src} u.
    """
    z = np.asarray(z_src, dtype=np.float64)
    u_val = exact_meanflow_avg_velocity(z, tau_src, tau_dst, z_target, omega=omega, decay=decay)
    v_val = curved_flow_velocity(z, tau_src, z_target, omega=omega, decay=decay)

    # Central-difference total derivative along forward trajectory (z + eps*v, tau_src + eps)
    u_plus = exact_meanflow_avg_velocity(z + eps * v_val, tau_src + eps, tau_dst, z_target, omega=omega, decay=decay)
    u_minus = exact_meanflow_avg_velocity(z - eps * v_val, tau_src - eps, tau_dst, z_target, omega=omega, decay=decay)
    du_dtau_src = (u_plus - u_minus) / (2.0 * eps)

    rhs = v_val + (tau_dst - tau_src) * du_dtau_src
    residual = float(np.linalg.norm(u_val - rhs))
    return {
        "lhs_norm": float(np.linalg.norm(u_val)),
        "rhs_norm": float(np.linalg.norm(rhs)),
        "identity_residual": residual,
    }


def integrate_ode_euler(
    z0: np.ndarray,
    vel_fn: Callable[[np.ndarray, float], np.ndarray],
    n_steps: int,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> np.ndarray:
    """[Exact Algorithm] Explicit first-order Euler ODE integration returning trajectory `(n_steps + 1, ...)` (Ch. 13 §13.4.1)."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    dt = (tau_end - tau_start) / n_steps
    z = np.asarray(z0, dtype=np.float64).copy()
    traj = [z.copy()]
    for step in range(n_steps):
        tau = tau_start + step * dt
        z = z + dt * vel_fn(z, tau)
        traj.append(z.copy())
    return np.stack(traj, axis=0)


def integrate_ode_midpoint(
    z0: np.ndarray,
    vel_fn: Callable[[np.ndarray, float], np.ndarray],
    n_steps: int,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> np.ndarray:
    """[Exact Algorithm] Explicit second-order Midpoint (RK2) ODE integration returning `(n_steps + 1, ...)` (Ch. 13 §13.4.1)."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    dt = (tau_end - tau_start) / n_steps
    z = np.asarray(z0, dtype=np.float64).copy()
    traj = [z.copy()]
    for step in range(n_steps):
        tau = tau_start + step * dt
        k1 = vel_fn(z, tau)
        k2 = vel_fn(z + 0.5 * dt * k1, tau + 0.5 * dt)
        z = z + dt * k2
        traj.append(z.copy())
    return np.stack(traj, axis=0)


def shortcut_forward_avg_velocity(
    z_src: np.ndarray,
    tau_src: float,
    delta: float,
    z_target: np.ndarray,
    *,
    omega: float = 2.4,
    decay: float = 1.6,
) -> np.ndarray:
    """[Exact Algorithm] Forward Shortcut displacement velocity s(z_src, tau_src, delta) (Ch. 13 §13.4.1, Eq. 13-16)."""
    if abs(delta) < 1e-10:
        return curved_flow_velocity(z_src, tau_src, z_target, omega=omega, decay=decay)
    z_next = curved_flow_exact_map(z_src, tau_src, tau_src + delta, z_target, omega=omega, decay=decay)
    return (z_next - np.asarray(z_src, dtype=np.float64)) / delta


def verify_shortcut_binary_consistency(
    z_src: np.ndarray,
    tau_src: float,
    delta: float,
    z_target: np.ndarray,
    *,
    omega: float = 2.4,
    decay: float = 1.6,
) -> dict[str, float]:
    """[Exact Algorithm] Verify Shortcut binary self-consistency (Frans et al., arXiv:2410.12557; Ch. 13 §13.4.1, Eq. 13-16):
        s(z, tau, 2*delta) == 0.5 * [ s(z, tau, delta) + s(z + delta * s_1, tau + delta, delta) ].
    """
    s_double = shortcut_forward_avg_velocity(z_src, tau_src, 2.0 * delta, z_target, omega=omega, decay=decay)
    s_1 = shortcut_forward_avg_velocity(z_src, tau_src, delta, z_target, omega=omega, decay=decay)
    z_mid = np.asarray(z_src, dtype=np.float64) + delta * s_1
    s_2 = shortcut_forward_avg_velocity(z_mid, tau_src + delta, delta, z_target, omega=omega, decay=decay)
    s_composed = 0.5 * (s_1 + s_2)
    return {
        "double_step_norm": float(np.linalg.norm(s_double)),
        "composed_norm": float(np.linalg.norm(s_composed)),
        "consistency_err": float(np.linalg.norm(s_double - s_composed)),
    }


def few_step_distill_rtfx_table(
    step_ms: float = 3.2,
    hop_ms: float = 80.0,
) -> list[dict[str, float | str]]:
    """[Exact Algorithm] NFE, per-chunk latency, hop-normalized RTF, and RTFx across ODE / distillation regimes (Ch. 13 §13.4.1)."""
    if step_ms <= 0.0 or hop_ms <= 0.0:
        raise ValueError("step_ms and hop_ms must be positive")
    configs = [
        ("OT-CFM 16-step + CFG (2x)", 16, 2),
        ("OT-CFM 8-step + CFG (2x)", 8, 2),
        ("Rectified Flow 4-step (CFG-distilled)", 4, 1),
        ("IntMeanFlow / Shortcut 2-step (CFG-distilled)", 2, 1),
        ("Latent MeanFlow / LSD 1-step", 1, 1),
    ]
    base_nfe = 32.0
    rows: list[dict[str, float | str]] = []
    for name, steps, cfg_mult in configs:
        nfe = steps * cfg_mult
        lat_ms = nfe * step_ms
        rtf = lat_ms / hop_ms
        rows.append({
            "method": name,
            "ode_steps": float(steps),
            "cfg_mult": float(cfg_mult),
            "total_nfe": float(nfe),
            "chunk_ms": lat_ms,
            "rtf": rtf,
            "rtfx": 1.0 / rtf,
            "speedup_vs_16cfg_x": base_nfe / float(nfe),
        })
    return rows


# ---------------------------------------------------------------------------
# 2. Long-Audio Dynamic Token Pruning (Triage & AudioTETRIS) & Early Exit (SPAR-K)
# ---------------------------------------------------------------------------

def triage_closed_form_pruner(
    enc_train: np.ndarray,
    attn_train: np.ndarray,
    enc_test: np.ndarray,
    attn_test: np.ndarray,
    *,
    keep_ratio: float = 0.355,
    ridge_lambda: float = 1e-2,
    base_window_min: float = 22.0,
) -> dict[str, object]:
    """[Exact Algorithm] Triage (arXiv:2609.38878) closed-form pre-LLM linear attention pruner (Ch. 13 §13.4.2, Eq. 13-19).

    Fits w* = (H^T H + lambda I)^(-1) H^T a on calibration encoder states H -> aggregated
    LLM cross-layer attention scores a, scores incoming test frames BEFORE LLM prefill,
    drops bottom (1 - keep_ratio) redundant frames, and measures:
    - Out-of-sample R^2 and top-k attention mass capture
    - Effective audio window expansion: base_window_min / keep_ratio (e.g., 22 -> ~62 min)
    - Quadratic prefill attention FLOP reduction: 1 - keep_ratio^2
    """
    h_tr = np.asarray(enc_train, dtype=np.float64)  # (N_tr, D)
    a_tr = np.asarray(attn_train, dtype=np.float64).ravel()  # (N_tr,)
    h_te = np.asarray(enc_test, dtype=np.float64)  # (N_te, D)
    a_te = np.asarray(attn_test, dtype=np.float64).ravel()  # (N_te,)
    if h_tr.ndim != 2 or h_te.ndim != 2 or h_tr.shape[1] != h_te.shape[1]:
        raise ValueError("encoder features must be 2D arrays with matching feature dim")
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("keep_ratio must lie in (0, 1]")

    # Augment with bias column
    x_tr = np.concatenate([h_tr, np.ones((h_tr.shape[0], 1), dtype=np.float64)], axis=1)
    x_te = np.concatenate([h_te, np.ones((h_te.shape[0], 1), dtype=np.float64)], axis=1)
    d_aug = x_tr.shape[1]
    reg = ridge_lambda * np.eye(d_aug, dtype=np.float64)
    reg[-1, -1] = 0.0  # do not regularize intercept
    w_hat = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ a_tr)

    pred = x_te @ w_hat
    ss_res = float(np.sum((a_te - pred) ** 2))
    ss_tot = float(np.sum((a_te - float(np.mean(a_te))) ** 2)) + 1e-18
    r2 = 1.0 - ss_res / ss_tot

    n_test = h_te.shape[0]
    k_keep = max(1, int(round(n_test * keep_ratio)))
    kept_idx = np.sort(np.argsort(pred)[-k_keep:])
    positive_attn = np.maximum(a_te, 0.0)
    attn_mass_retained = float(np.sum(positive_attn[kept_idx])) / (float(np.sum(positive_attn)) + 1e-18)
    oracle_idx = np.argsort(a_te)[-k_keep:]
    oracle_mass = float(np.sum(positive_attn[oracle_idx])) / (float(np.sum(positive_attn)) + 1e-18)

    actual_keep = k_keep / float(n_test)
    expanded_window_min = base_window_min / actual_keep
    prefill_attn_flop_reduction_pct = 100.0 * (1.0 - actual_keep ** 2)
    return {
        "r2_test": r2,
        "k_keep": k_keep,
        "actual_keep_ratio": actual_keep,
        "attn_mass_retained_pct": 100.0 * attn_mass_retained,
        "oracle_mass_pct": 100.0 * oracle_mass,
        "base_window_min": base_window_min,
        "expanded_window_min": expanded_window_min,
        "prefill_attn_flop_reduction_pct": prefill_attn_flop_reduction_pct,
        "kept_indices": kept_idx,
    }


def audiotetris_transition_pruner(
    enc_feats: np.ndarray,
    consonant_mask: np.ndarray,
    *,
    keep_ratio: float = 0.25,
) -> dict[str, float]:
    """[Exact Algorithm] AudioTETRIS (arXiv:2610.13600) acoustic geometric transition pruner vs. uniform stride (Ch. 13 §13.4.2, Eq. 13-20).

    Computes local geometric transition signal:
        g_t = ||h_t - h_{t-1}||_2 + ||h_{t+1} - h_t||_2
    which spikes sharply at consonantal bursts / phoneme transitions and drops near zero
    during steady-state vowels or silence. Compares consonant-transition recall at
    75% token elimination (keep_ratio=0.25) against naive uniform stride downsampling.
    """
    h = np.asarray(enc_feats, dtype=np.float64)  # (T, D)
    cmask = np.asarray(consonant_mask, dtype=bool).ravel()  # (T,)
    if h.ndim != 2 or h.shape[0] != cmask.size or h.shape[0] < 4:
        raise ValueError("enc_feats (T, D) and consonant_mask (T,) must align with T >= 4")
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("keep_ratio must lie in (0, 1]")

    t_len = h.shape[0]
    diff_prev = np.zeros(t_len, dtype=np.float64)
    diff_next = np.zeros(t_len, dtype=np.float64)
    diff_prev[1:] = np.linalg.norm(h[1:] - h[:-1], axis=-1)
    diff_next[:-1] = np.linalg.norm(h[1:] - h[:-1], axis=-1)
    g_score = diff_prev + diff_next

    k_keep = max(1, int(round(t_len * keep_ratio)))
    tetris_idx = np.sort(np.argsort(g_score)[-k_keep:])
    # Sample one position from each of k equal intervals. Rounding a single
    # stride can otherwise underspend the baseline's frame budget.
    uniform_idx = np.arange(k_keep) * t_len // k_keep

    n_cons = max(1, int(np.sum(cmask)))
    tetris_cons_recall = float(np.sum(cmask[tetris_idx])) / float(n_cons)
    uniform_cons_recall = float(np.sum(cmask[uniform_idx])) / float(n_cons)

    total_transition_energy = float(np.sum(g_score)) + 1e-18
    tetris_energy_pct = 100.0 * float(np.sum(g_score[tetris_idx])) / total_transition_energy
    uniform_energy_pct = 100.0 * float(np.sum(g_score[uniform_idx])) / total_transition_energy
    return {
        "elimination_pct": 100.0 * (1.0 - k_keep / float(t_len)),
        "k_keep": float(k_keep),
        "tetris_consonant_recall_pct": 100.0 * tetris_cons_recall,
        "uniform_consonant_recall_pct": 100.0 * uniform_cons_recall,
        "tetris_transition_energy_pct": tetris_energy_pct,
        "uniform_transition_energy_pct": uniform_energy_pct,
    }


def spark_periodic_early_exit_sim(
    n_frames: int = 120,
    *,
    n_layers: int = 32,
    exit_layer: int = 16,
    refresh_period: int = 4,
    drift_per_shallow: float = 0.06,
    kv_decay_coupling: float = 0.94,
    refresh_reset_factor: float = 0.08,
    return_traces: bool = False,
) -> dict[str, float | list[float]]:
    """[Mechanistic Toy] SPAR-K (arXiv:2603.09215) periodic alternating early exit vs. naive early-exit KV drift (Ch. 13 §13.4.2).

    - Full-depth baseline: executes all `n_layers` every frame -> zero drift, 100% compute.
    - Naive early exit: exits at `exit_layer` continuously once local confidence is high ->
      missing upper-layer KV entries accumulate autoregressive drift e_t = kv_decay*e_{t-1} + drift.
    - SPAR-K periodic alternating schedule: every `refresh_period`-th frame runs full `n_layers`
      to recalibrate KV states (e_t <- refresh_reset_factor * e_{t-1}), bounding peak acoustic
      drift tightly while retaining major layer-compute savings.
    """
    if n_frames < 2 or n_layers < 2 or not (1 <= exit_layer < n_layers) or refresh_period < 2:
        raise ValueError("invalid layer/period parameters")

    # Naive continuous early exit (runs full depth on frame 0, then shallow exit_layer thereafter)
    naive_drift = np.zeros(n_frames, dtype=np.float64)
    naive_layers = np.full(n_frames, exit_layer, dtype=np.float64)
    naive_layers[0] = n_layers
    for t in range(1, n_frames):
        naive_drift[t] = kv_decay_coupling * naive_drift[t - 1] + drift_per_shallow

    # SPAR-K periodic full-depth refresh every `refresh_period` frames
    spark_drift = np.zeros(n_frames, dtype=np.float64)
    spark_layers = np.full(n_frames, exit_layer, dtype=np.float64)
    for t in range(n_frames):
        if t % refresh_period == 0:
            spark_layers[t] = n_layers
            spark_drift[t] = 0.0 if t == 0 else refresh_reset_factor * spark_drift[t - 1]
        else:
            spark_drift[t] = kv_decay_coupling * spark_drift[t - 1] + drift_per_shallow

    full_compute = float(n_frames * n_layers)
    naive_compute_saving_pct = 100.0 * (1.0 - float(np.sum(naive_layers)) / full_compute)
    spark_compute_saving_pct = 100.0 * (1.0 - float(np.sum(spark_layers)) / full_compute)

    result: dict[str, float | list[float]] = {
        "full_layers": float(n_layers),
        "exit_layer": float(exit_layer),
        "refresh_period": float(refresh_period),
        "naive_peak_drift": float(np.max(naive_drift)),
        "naive_mean_drift": float(np.mean(naive_drift)),
        "spark_peak_drift": float(np.max(spark_drift)),
        "spark_mean_drift": float(np.mean(spark_drift)),
        "drift_reduction_x": float(np.max(naive_drift)) / max(float(np.max(spark_drift)), 1e-12),
        "naive_compute_saving_pct": naive_compute_saving_pct,
        "spark_compute_saving_pct": spark_compute_saving_pct,
    }
    if return_traces:
        result.update(naive_drift=naive_drift.tolist(), spark_drift=spark_drift.tolist())
    return result


def audiokv_layered_compression_budget(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    *,
    shallow_layers: int = 8,
    shallow_keep_ratio: float = 0.25,
    deep_keep_ratio: float = 0.60,
    bytes_per_elem: int = 2,
) -> dict[str, float]:
    """Illustrative two-group KV retention budget (Ch. 13 §13.4.2, Eq. 13-21).

    The example fixes one retention fraction per layer group for a hand calculation.
    AudioKV (arXiv:2604.06694) allocates across attention heads. This simplified
    budget retains the historical function name and result keys for compatibility.
    """
    if not (0 <= shallow_layers <= n_layers):
        raise ValueError("shallow_layers must lie in [0, n_layers]")
    if not (0.0 < shallow_keep_ratio <= 1.0 and 0.0 < deep_keep_ratio <= 1.0):
        raise ValueError("keep ratios must lie in (0, 1]")
    bytes_per_layer_full = 2.0 * n_kv_heads * head_dim * seq_len * bytes_per_elem
    full_mib = (n_layers * bytes_per_layer_full) / (1024.0 ** 2)
    deep_layers = n_layers - shallow_layers
    comp_bytes = (shallow_layers * shallow_keep_ratio + deep_layers * deep_keep_ratio) * bytes_per_layer_full
    comp_mib = comp_bytes / (1024.0 ** 2)
    return {
        "full_kv_mib": full_mib,
        "audiokv_mib": comp_mib,
        "kv_memory_saving_pct": 100.0 * (1.0 - comp_mib / max(full_mib, 1e-12)),
        "effective_avg_keep_ratio": comp_mib / max(full_mib, 1e-12),
    }
