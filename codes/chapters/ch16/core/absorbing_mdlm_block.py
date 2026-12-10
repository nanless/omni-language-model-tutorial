"""Chapter 16 absorbing-mask discrete diffusion (MDLM), iterative unmasking, editing & Block Diffusion.

Textbook anchors:
    - Chapter 16 §16.3.1: Absorbing-mask forward kernel & schedules — Eq. (16-13)–(16-14)
    - Chapter 16 §16.3.2: Parallel unmasking (confidence / neg-entropy) & Block Diffusion — Eq. (16-15)–(16-16)
    - Chapter 16 §16.3.3: Omni-Diffusion tail position penalty & LLaDA-TTS word editing — Eq. (16-17)
    - Chapter 16 §16.4.2 & Appendix C §22.2: Continuous-time ELBO 2-token zero-gap theorem — Eq. (16-24)–(16-25)

Epistemic classification:
    - [Exact Algorithm] `absorbing_mask_schedule`, `absorbing_forward_corrupt`, `exact_vs_elbo_toy_mdm`,
      `llada_tts_edit_span_mask`, `block_diffusion_streaming_metrics`
    - [Mechanistic Toy] `discrete_diffusion_iterative_unmask` (coupled bidirectional denoiser)
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "absorbing_forward_corrupt",
    "absorbing_mask_schedule",
    "block_diffusion_streaming_metrics",
    "discrete_diffusion_iterative_unmask",
    "exact_vs_elbo_toy_mdm",
    "llada_tts_edit_span_mask",
]


# ---------------------------------------------------------------------------
# 1. Absorbing-Mask Schedules, Forward Corruption & Exact 2-Token ELBO
# ---------------------------------------------------------------------------


def absorbing_mask_schedule(
    tau: float | np.ndarray,
    schedule: str = "linear",
) -> dict[str, np.ndarray | float]:
    """[Exact Algorithm] Survival alpha_tau, alpha'_tau & ELBO weight w(tau) = -alpha'/(1-alpha).

    Anchors: Chapter 16 §16.3.1, Eq. (16-13)–(16-14). Supports tau in (0, 1] (scalar or array).
    """
    is_scalar = np.ndim(tau) == 0
    t_arr = np.asarray(tau, dtype=np.float64)
    if np.any((t_arr <= 0.0) | (t_arr > 1.0)):
        raise ValueError("diffusion time tau must lie in (0, 1]")

    if schedule == "linear":
        alpha = 1.0 - t_arr
        alpha_prime = -np.ones_like(t_arr)
    elif schedule == "cosine":
        # alpha_tau = cos(pi/2 * tau), smoothly decreasing from 1 at tau=0 to 0 at tau=1
        alpha = np.cos(0.5 * math.pi * t_arr)
        alpha_prime = -0.5 * math.pi * np.sin(0.5 * math.pi * t_arr)
    elif schedule == "cosine_sq":
        # alpha_tau = cos^2(pi/2 * tau) = 0.5 * (1 + cos(pi * tau))
        c = np.cos(0.5 * math.pi * t_arr)
        s = np.sin(0.5 * math.pi * t_arr)
        alpha = c * c
        alpha_prime = -math.pi * c * s
    else:
        raise ValueError(f"unsupported schedule: {schedule}")

    mask_prob = 1.0 - alpha
    elbo_weight = (-alpha_prime) / np.maximum(mask_prob, 1e-12)
    if is_scalar:
        return {
            "alpha": float(alpha),
            "mask_prob": float(mask_prob),
            "alpha_prime": float(alpha_prime),
            "elbo_weight": float(elbo_weight),
        }
    return {
        "alpha": alpha,
        "mask_prob": mask_prob,
        "alpha_prime": alpha_prime,
        "elbo_weight": elbo_weight,
    }


def absorbing_forward_corrupt(
    x0: np.ndarray,
    tau: float,
    mask_id: int,
    rng: np.random.Generator,
    schedule: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Independent absorbing forward kernel q(x_tau | x_0) (§16.3.1, Eq. 16-13)."""
    clean = np.asarray(x0, dtype=np.int64)  # (...)
    sched = absorbing_mask_schedule(tau, schedule=schedule)
    mask_prob = float(sched["mask_prob"])
    u = rng.random(clean.shape)             # (...)
    is_masked = u < mask_prob               # (...) bool
    x_tau = np.where(is_masked, mask_id, clean)
    return x_tau, is_masked


def exact_vs_elbo_toy_mdm(
    p_joint: np.ndarray,
    schedule: str = "linear",
    n_quad: int = 400,
) -> dict[str, float]:
    """[Exact Algorithm] Continuous-time absorbing-mask ELBO zero-gap theorem on 2-token p(x_1, x_2).

    Anchors: Chapter 16 §16.4.2 & Appendix C §22.2, Eq. (16-24)–(16-25).
    Proves numerically to ~1e-15:
      1. Bayes-optimal denoiser ELBO == exact H(X_1, X_2) for ANY valid monotone schedule alpha_tau.
      2. Factorized model q(x_1, x_2) = p(x_1)p(x_2) exceeds H(X_1, X_2) by exact MI I(X_1; X_2).
    """
    p = np.asarray(p_joint, dtype=np.float64)  # (V1, V2)
    if p.ndim != 2 or np.any(p < 0.0) or not math.isclose(float(np.sum(p)), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("p_joint must be a valid 2D probability distribution summing to 1")

    def _ent(probs: np.ndarray) -> float:
        nz = probs[probs > 1e-15]
        return float(-np.sum(nz * np.log(nz)))

    p1 = np.sum(p, axis=1)  # (V1,)
    p2 = np.sum(p, axis=0)  # (V2,)
    h_joint = _ent(p)
    h1 = _ent(p1)
    h2 = _ent(p2)
    h_1_given_2 = h_joint - h2
    h_2_given_1 = h_joint - h1
    mutual_info = h1 + h2 - h_joint

    # Why: Gauss-Legendre quadrature over (0, 1) avoids the tau=0 endpoint singularity while
    # achieving machine-precision integration across linear, cosine, and cosine_sq schedules.
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)  # (Q,), (Q,)
    taus = 0.5 * (nodes + 1.0)
    w_quad = 0.5 * weights
    sched = absorbing_mask_schedule(taus, schedule=schedule)
    alpha = np.asarray(sched["alpha"], dtype=np.float64)        # (Q,)
    mask_p = np.asarray(sched["mask_prob"], dtype=np.float64)   # (Q,)
    w_tau = np.asarray(sched["elbo_weight"], dtype=np.float64)  # (Q,)

    # Expected masked cross-entropy at diffusion time tau (Eq. 16-25):
    # - Only token 1 masked: mask_p * alpha -> H(X_1 | X_2)
    # - Only token 2 masked: alpha * mask_p -> H(X_2 | X_1)
    # - Both masked:         mask_p^2       -> H(X_1) + H(X_2)
    integrand_bayes = w_tau * (
        mask_p * alpha * (h_1_given_2 + h_2_given_1) + (mask_p ** 2) * (h1 + h2)
    )
    elbo_bayes = float(np.sum(w_quad * integrand_bayes))

    # Suboptimal factorized model q(x_{0,i} | x_tau) = p(x_i) ignores unmasked neighbor context
    integrand_fact = w_tau * (
        mask_p * alpha * (h1 + h2) + (mask_p ** 2) * (h1 + h2)
    )
    elbo_factorized = float(np.sum(w_quad * integrand_fact))

    return {
        "exact_nll_h_joint": h_joint,
        "mutual_info_nats": mutual_info,
        "elbo_bayes_optimal": elbo_bayes,
        "bayes_elbo_gap": abs(elbo_bayes - h_joint),
        "elbo_factorized": elbo_factorized,
        "factorized_excess_over_h_joint": elbo_factorized - h_joint,
        "expected_excess_mi": mutual_info,
    }


# ---------------------------------------------------------------------------
# 2. Iterative Parallel Unmasking, Omni-Diffusion Penalty & LLaDA-TTS Editing
# ---------------------------------------------------------------------------


def _coupled_bidirectional_logits(
    x_cur: np.ndarray,
    target_tokens: np.ndarray,
    vocab_size: int,
    mask_id: int,
    *,
    coupling_strength: float = 2.8,
    base_signal: float = 1.15,
    edit_anchor_boost: float = 1.0,
) -> np.ndarray:
    """Structured bidirectional denoiser logits (L, V) capturing local acoustic neighbor coupling."""
    seq_len = x_cur.size
    logits = np.zeros((seq_len, vocab_size), dtype=np.float64)  # (L, V)
    pos = np.arange(seq_len, dtype=np.float64)                  # (L,)
    base_mod = base_signal * (0.75 + 0.5 * np.abs(np.sin(0.65 * pos + 0.3)))

    for i in range(seq_len):
        tgt = int(target_tokens[i])
        logits[i, (tgt + 1) % vocab_size] += 0.55
        logits[i, (tgt - 1) % vocab_size] += 0.45

        neighbor_support = 0.0
        for nb in (i - 1, i + 1):
            if 0 <= nb < seq_len and x_cur[nb] != mask_id:
                if x_cur[nb] == target_tokens[nb]:
                    neighbor_support += 1.0
                else:
                    # Corrupted neighbor propagates a local coherence shift
                    err_shift = (int(x_cur[nb]) - int(target_tokens[nb])) % vocab_size
                    logits[i, (tgt + err_shift) % vocab_size] += 0.65
        logits[i, tgt] += base_mod[i] + edit_anchor_boost * coupling_strength * neighbor_support
    return logits


def discrete_diffusion_iterative_unmask(
    target_tokens: np.ndarray,
    vocab_size: int,
    mask_id: int,
    n_steps: int,
    *,
    schedule: str = "cosine",
    strategy: str = "confidence",
    temperature: float = 0.45,
    coupling_strength: float = 2.8,
    position_penalty_gamma: float = 0.0,
    tail_start: int = 100,
    edit_mask: np.ndarray | None = None,
    seed: int = 1509,
) -> dict:
    """[Mechanistic Toy] Parallel absorbing-mask discrete diffusion reverse unmasking (§16.3.2–3).

    Anchors: Chapter 16 §16.3.2–§16.3.3, Eq. (16-15), Eq. (16-17).
    Supports confidence / neg-entropy / random strategies, Omni-Diffusion tail position penalty,
    and LLaDA-TTS frozen-context span infilling via ``edit_mask``.
    """
    tgt = np.asarray(target_tokens, dtype=np.int64)  # (L,)
    seq_len = tgt.size
    if n_steps < 1 or vocab_size < 2 or temperature <= 0.0:
        raise ValueError("n_steps must be >= 1, vocab_size >= 2, and temperature > 0")

    rng = np.random.default_rng(seed)
    if edit_mask is None:
        active_mask = np.ones(seq_len, dtype=bool)           # (L,)
        x = np.full(seq_len, mask_id, dtype=np.int64)        # (L,)
    else:
        active_mask = np.asarray(edit_mask, dtype=bool)      # (L,)
        if active_mask.shape != tgt.shape:
            raise ValueError("edit_mask must match target_tokens shape")
        x = np.where(active_mask, mask_id, tgt).copy()

    total_to_unmask = int(np.sum(active_mask))
    unmask_order = np.full(seq_len, -1, dtype=np.int64)  # (L,) step index when unmasked
    step_history: list[dict[str, float | int]] = []

    for s in range(n_steps):
        masked_idx = np.flatnonzero(x == mask_id)  # (M_s,)
        if masked_idx.size == 0:
            break

        if s == n_steps - 1:
            target_remaining = 0
        else:
            tau_next = 1.0 - (s + 1) / n_steps
            sched_next = absorbing_mask_schedule(tau_next, schedule=schedule)
            target_remaining = int(round(total_to_unmask * float(sched_next["mask_prob"])))
            target_remaining = min(target_remaining, masked_idx.size - 1)
        k_unmask = max(1, masked_idx.size - target_remaining)

        logits = _coupled_bidirectional_logits(
            x, tgt, vocab_size, mask_id, coupling_strength=coupling_strength
        )  # (L, V)
        m_logits = logits[masked_idx]  # (M_s, V)
        # Why: separate unscaled probs (for confidence/entropy ranking) from temperature-scaled sampling.
        raw_shift = m_logits - np.max(m_logits, axis=-1, keepdims=True)
        raw_probs = np.exp(raw_shift)
        raw_probs /= np.sum(raw_probs, axis=-1, keepdims=True)

        samp_shift = (m_logits / temperature) - np.max(m_logits / temperature, axis=-1, keepdims=True)
        samp_probs = np.exp(samp_shift)
        samp_probs /= np.sum(samp_probs, axis=-1, keepdims=True)

        cdf = np.cumsum(samp_probs, axis=-1)  # (M_s, V)
        cdf[:, -1] = 1.0
        u = rng.random(masked_idx.size)[:, None]
        cands = np.argmax(cdf >= u, axis=-1)  # (M_s,)

        if strategy == "confidence":
            scores = raw_probs[np.arange(masked_idx.size), cands]
        elif strategy == "entropy":
            entropy = -np.sum(raw_probs * np.log(np.maximum(raw_probs, 1e-12)), axis=-1)
            scores = -entropy
        elif strategy == "random":
            scores = rng.random(masked_idx.size)
        else:
            raise ValueError(f"unsupported unmasking strategy: {strategy}")

        # Omni-Diffusion position penalty discourages premature tail unmasking (Eq. 16-17)
        if position_penalty_gamma > 0.0:
            penalty = np.where(
                masked_idx >= tail_start,
                position_penalty_gamma * (masked_idx / max(float(seq_len), 1.0)),
                0.0,
            )
            scores = scores - penalty

        keep_local = np.argsort(-scores)[:k_unmask]
        chosen_pos = masked_idx[keep_local]
        x[chosen_pos] = cands[keep_local]
        unmask_order[chosen_pos] = s

        step_history.append(
            {
                "step": s + 1,
                "unmasked_this_step": int(chosen_pos.size),
                "remaining_masked": int(np.sum(x == mask_id)),
                "mean_confidence": float(np.mean(raw_probs[keep_local, cands[keep_local]])),
            }
        )

    active_idx = np.flatnonzero(active_mask)
    token_acc = float(np.mean(x[active_idx] == tgt[active_idx])) if active_idx.size else 1.0
    if seq_len >= 2:
        true_diff = (tgt[1:] - tgt[:-1]) % vocab_size
        pred_diff = (x[1:] - x[:-1]) % vocab_size
        transition_acc = float(np.mean(pred_diff == true_diff))
    else:
        transition_acc = 1.0
    outside_changes = int(np.sum(x[~active_mask] != tgt[~active_mask])) if np.any(~active_mask) else 0
    return {
        "tokens": x,
        "token_accuracy": token_acc,
        "token_error_rate": 1.0 - token_acc,
        "transition_accuracy": transition_acc,
        "outside_changes": outside_changes,
        "unmask_order": unmask_order,
        "step_history": step_history,
    }


def llada_tts_edit_span_mask(
    seq_len: int,
    word_start: int,
    word_end: int,
    *,
    mode: str = "substitution",
    margin_sub: int = 5,
    margin_ins_del: int = 3,
) -> np.ndarray:
    """[Exact Algorithm] LLaDA-TTS (2603.26364) zero-shot edit mask with C=5 / S=3 margins (§16.3.3)."""
    if not (0 <= word_start < word_end <= seq_len):
        raise ValueError("require 0 <= word_start < word_end <= seq_len")
    margin = margin_sub if mode == "substitution" else margin_ins_del
    left = max(0, word_start - margin)
    right = min(seq_len, word_end + margin)
    mask = np.zeros(seq_len, dtype=bool)  # (L,)
    mask[left:right] = True
    return mask


# ---------------------------------------------------------------------------
# 3. Block Diffusion Streaming KV Cache & TTFA vs. Full Diffusion (§16.3.2)
# ---------------------------------------------------------------------------


def block_diffusion_streaming_metrics(
    seq_len: int = 128,
    block_size: int = 16,
    steps_per_block: int = 4,
    full_diff_steps: int = 32,
    frame_rate_hz: float = 12.5,
    prompt_len: int = 32,
    step_ms_base: float = 4.0,
    attn_quad_coeff_ms: float = 0.0004,
) -> dict[str, float | int | bool]:
    """[Exact Algorithm] Compare TTFA, total latency & KV-cached attention pairs (§16.3.2, Eq. 16-16).

    Dual-limit identities:
        - B=1, steps_per_block=1              -> exact Pure AR baseline
        - B=seq_len, S_blk=S_full, prompt=0   -> exact Full-Sequence Diffusion baseline
    """
    if seq_len < 1 or block_size < 1 or steps_per_block < 1 or full_diff_steps < 1:
        raise ValueError("sequence, block, and step parameters must be >= 1")

    n_blocks = int(math.ceil(seq_len / block_size))

    # 1. Full-sequence diffusion: zero KV cache; must finish all L tokens before emitting first frame
    full_ctx = prompt_len + seq_len
    full_attn_pairs_per_step = full_ctx * full_ctx
    full_total_attn_pairs = full_diff_steps * full_attn_pairs_per_step
    full_step_ms = step_ms_base + attn_quad_coeff_ms * full_attn_pairs_per_step
    full_total_ms = full_diff_steps * full_step_ms
    full_ttfa_ms = full_total_ms

    # 2. Block Diffusion: finalized prefix P_b = prompt + b*B is KV-cached; active block attends to P_b + B_b
    blk_total_attn_pairs = 0
    blk_total_ms = 0.0
    blk_ttfa_ms = 0.0
    for b in range(n_blocks):
        b_len = min(block_size, seq_len - b * block_size)
        prefix_len = prompt_len + b * block_size
        pairs_step = b_len * (prefix_len + b_len)
        blk_total_attn_pairs += steps_per_block * pairs_step
        b_ms = steps_per_block * (step_ms_base + attn_quad_coeff_ms * pairs_step)
        blk_total_ms += b_ms
        if b == 0:
            blk_ttfa_ms = b_ms + (b_len / frame_rate_hz) * 0.0

    # 3. Pure AR baseline (B=1, S_blk=1, KV cached)
    ar_total_attn_pairs = sum(1 * (prompt_len + t + 1) for t in range(seq_len))
    ar_ttfa_ms = step_ms_base + attn_quad_coeff_ms * (prompt_len + 1)
    ar_total_ms = sum(step_ms_base + attn_quad_coeff_ms * (prompt_len + t + 1) for t in range(seq_len))

    return {
        "n_blocks": n_blocks,
        "block_audio_ms": (block_size / frame_rate_hz) * 1000.0,
        "full_diff_ttfa_ms": full_ttfa_ms,
        "full_diff_total_ms": full_total_ms,
        "full_diff_attn_pairs": full_total_attn_pairs,
        "block_diff_ttfa_ms": blk_ttfa_ms,
        "block_diff_total_ms": blk_total_ms,
        "block_diff_attn_pairs": blk_total_attn_pairs,
        "ar_ttfa_ms": ar_ttfa_ms,
        "ar_total_ms": ar_total_ms,
        "ar_attn_pairs": ar_total_attn_pairs,
        "ttfa_speedup_block_vs_full": full_ttfa_ms / blk_ttfa_ms,
        "attn_flops_reduction_block_vs_full": full_total_attn_pairs / blk_total_attn_pairs,
    }
