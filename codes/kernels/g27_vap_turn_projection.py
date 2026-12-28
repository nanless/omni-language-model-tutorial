"""G27 (Ch18): Voice Activity Projection (VAP) 256-State Future Activity & Turn-Shift Marginalization.

Implements Ekstedt & Skantze's VAP discrete 2-second future activity projection:
- 4 non-uniform future bins ``[0.2 s, 0.4 s, 0.6 s, 0.8 s]`` per speaker
  (``2 * 4 = 8`` bits -> ``2^8 = 256`` joint binary states).
- Isomorphic 2-window (4-bit, 16-state) hand-calculation example:
  ``[0.10, 0.50, 0.20, 0.20] -> p_shift = 0.70 / 0.80 = 0.875``.
- Future-horizon marginalization ``p_shift`` distinguishes true turn handoffs
  from short near-window backchannel overlaps ("uh-huh" / "嗯") so pure
  backchannels do not falsely trigger turn barge-in.

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

import math
import numpy as np


VAP_HORIZON_BINS_SEC: tuple[float, float, float, float] = (0.2, 0.4, 0.6, 0.8)


def decode_vap_state_bits(
    state_id: int,
    n_bins: int = 4,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Decode an integer VAP state ID into ``(speaker_a_bits, speaker_b_bits)``.

    Bit layout (big-endian, total ``2 * n_bins`` bits):
    - Upper ``n_bins`` bits: Speaker A (index 0) bins ``[0 .. n_bins-1]``.
    - Lower ``n_bins`` bits: Speaker B (index 1) bins ``[0 .. n_bins-1]``.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    n_states = 1 << (2 * n_bins)
    if not isinstance(state_id, (int, np.integer)) or not (0 <= int(state_id) < n_states):
        raise ValueError(f"state_id must be an integer in [0, {n_states - 1}]")

    s = int(state_id)
    a_bits = tuple((s >> (2 * n_bins - 1 - k)) & 1 for k in range(n_bins))
    b_bits = tuple((s >> (n_bins - 1 - k)) & 1 for k in range(n_bins))
    return a_bits, b_bits


def encode_vap_state_bits(
    a_bits: tuple[int, ...] | list[int],
    b_bits: tuple[int, ...] | list[int],
) -> int:
    """Inverse of ``decode_vap_state_bits``: encode binary activity patterns to state ID."""
    if len(a_bits) != len(b_bits) or len(a_bits) < 1:
        raise ValueError("a_bits and b_bits must have equal length >= 1")
    val = 0
    for bit in (*a_bits, *b_bits):
        b = int(bit)
        if b not in (0, 1):
            raise ValueError("all activity bits must be 0 or 1")
        val = (val << 1) | b
    return val


def _infer_n_bins(n_states: int) -> int:
    if n_states < 4 or (n_states & (n_states - 1)) != 0:
        raise ValueError("probs length must be 2^(2*n_bins) (e.g. 16 or 256)")
    total_bits = int(round(math.log2(n_states)))
    if total_bits % 2 != 0:
        raise ValueError("probs length must have an even number of bits (2*n_bins)")
    return total_bits // 2


def vap_marginal_shift_prob(
    probs: np.ndarray,
    *,
    current_speaker: int = 0,
    future_bins: tuple[int, ...] | None = None,
    n_bins: int | None = None,
) -> dict[str, float]:
    """Marginalize VAP state probabilities into normalized turn-shift probability ``p_shift``.

    Under VAP ``p_future`` semantics, states are classified over the decisive
    ``future_bins`` (default: second half of the horizon, bins ``[2, 3]`` = ``0.6..2.0 s``
    for 256 states, or bin ``[1]`` for 16 states):
    - ``S_shift``: next speaker active in ``future_bins``, current speaker silent.
    - ``S_hold``: current speaker active in ``future_bins``, next speaker silent
      (includes near-window backchannel overlaps where next speaker stops before ``future_bins``).
    - Mutual silence / sustained future overlap are excluded from the conditional ratio:
      ``p_shift = P(S_shift) / (P(S_shift) + P(S_hold))``.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size < 4:
        raise ValueError("probs must be a 1D probability vector of length 2^(2*n_bins)")
    if not np.all(np.isfinite(p)) or np.any(p < -1e-12):
        raise ValueError("probs must be finite and non-negative")
    p = np.maximum(p, 0.0)
    total_prob = float(np.sum(p))
    if not math.isclose(total_prob, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"probs must sum to 1.0 (got {total_prob:.9f})")

    inferred_bins = _infer_n_bins(p.size)
    k_bins = inferred_bins if n_bins is None else int(n_bins)
    if (1 << (2 * k_bins)) != p.size:
        raise ValueError("n_bins does not match probs length")
    if current_speaker not in (0, 1):
        raise ValueError("current_speaker must be 0 or 1")

    f_bins = tuple(range(k_bins // 2, k_bins)) if future_bins is None else tuple(future_bins)
    if not f_bins or any(not (0 <= b < k_bins) for b in f_bins):
        raise ValueError("future_bins indices out of range")
    near_bins = tuple(b for b in range(k_bins) if b not in f_bins)

    # Vectorized bit decoding across all 2^(2*k_bins) states.
    states = np.arange(p.size, dtype=np.int64)
    a_mat = np.column_stack([(states >> (2 * k_bins - 1 - k)) & 1 for k in range(k_bins)])
    b_mat = np.column_stack([(states >> (k_bins - 1 - k)) & 1 for k in range(k_bins)])

    cur_mat, nxt_mat = (a_mat, b_mat) if current_speaker == 0 else (b_mat, a_mat)
    cur_fut = np.any(cur_mat[:, f_bins] == 1, axis=1)
    nxt_fut = np.any(nxt_mat[:, f_bins] == 1, axis=1)

    shift_mask = (~cur_fut) & nxt_fut
    hold_mask = cur_fut & (~nxt_fut)
    silence_mask = (~cur_fut) & (~nxt_fut)
    overlap_mask = cur_fut & nxt_fut

    if near_bins:
        nxt_near = np.any(nxt_mat[:, near_bins] == 1, axis=1)
        backchannel_hold_mask = hold_mask & nxt_near
    else:
        backchannel_hold_mask = np.zeros_like(hold_mask)

    p_shift_raw = float(np.sum(p[shift_mask]))
    p_hold_raw = float(np.sum(p[hold_mask]))
    p_silence = float(np.sum(p[silence_mask]))
    p_overlap = float(np.sum(p[overlap_mask]))
    p_backchannel_hold = float(np.sum(p[backchannel_hold_mask]))

    denom = p_shift_raw + p_hold_raw
    if denom > 0.0:
        p_shift = p_shift_raw / denom
        p_hold = p_hold_raw / denom
    else:
        p_shift = 0.5
        p_hold = 0.5

    return {
        "p_shift": float(p_shift),
        "p_hold": float(p_hold),
        "p_shift_raw": p_shift_raw,
        "p_hold_raw": p_hold_raw,
        "p_mutual_silence": p_silence,
        "p_mutual_overlap": p_overlap,
        "p_backchannel_hold": p_backchannel_hold,
        "total_prob": total_prob,
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


def run_demo() -> dict[str, object]:
    """Run G27 16-state hand-math check and 256-state backchannel vs shift verification."""
    # 1. Isomorphic 2-window (4-bit, 16-state) worked example:
    # [0.10 (Hold), 0.50 (Clean Shift), 0.20 (Handoff Shift), 0.20 (Mutual Silence)]
    # -> p_shift = (0.50 + 0.20) / (0.10 + 0.50 + 0.20) = 0.70 / 0.80 = 0.875
    probs_16 = np.zeros(16, dtype=np.float64)
    probs_16[encode_vap_state_bits((1, 1), (0, 0))] = 0.10  # A holds future bin 1
    probs_16[encode_vap_state_bits((0, 0), (1, 1))] = 0.50  # B takes floor cleanly
    probs_16[encode_vap_state_bits((1, 0), (0, 1))] = 0.20  # A finishes w0, B takes w1
    probs_16[encode_vap_state_bits((0, 0), (0, 0))] = 0.20  # Mutual silence (excluded)
    res_16 = vap_marginal_shift_prob(probs_16, current_speaker=0)

    # 2. Full 8-bit 256-state distribution: Pure Backchannel Overlap scenario
    # Speaker A holds all 4 bins (1,1,1,1); Speaker B briefly says "uh-huh" in near bins only.
    logits_bc = np.full(256, -8.0, dtype=np.float64)
    logits_bc[encode_vap_state_bits((1, 1, 1, 1), (1, 0, 0, 0))] = 2.6  # short 0.2 s backchannel
    logits_bc[encode_vap_state_bits((1, 1, 1, 1), (1, 1, 0, 0))] = 2.2  # 0.6 s backchannel
    logits_bc[encode_vap_state_bits((1, 1, 1, 1), (0, 0, 0, 0))] = 1.0  # pure hold
    logits_bc[encode_vap_state_bits((1, 0, 0, 0), (0, 1, 1, 1))] = -2.0  # unlikely shift
    probs_256_bc = _softmax(logits_bc)
    res_256_bc = vap_marginal_shift_prob(probs_256_bc, current_speaker=0)

    # 3. Full 8-bit 256-state distribution: Clean Turn Shift scenario
    logits_shift = np.full(256, -8.0, dtype=np.float64)
    logits_shift[encode_vap_state_bits((1, 0, 0, 0), (0, 1, 1, 1))] = 2.5
    logits_shift[encode_vap_state_bits((0, 0, 0, 0), (1, 1, 1, 1))] = 2.8
    logits_shift[encode_vap_state_bits((1, 1, 1, 1), (0, 0, 0, 0))] = -1.5
    probs_256_shift = _softmax(logits_shift)
    res_256_shift = vap_marginal_shift_prob(probs_256_shift, current_speaker=0)

    barge_in_threshold = 0.5
    return {
        "kernel_id": "G27",
        "horizon_bins_sec": list(VAP_HORIZON_BINS_SEC),
        "toy_16state": {
            "weights": [0.10, 0.50, 0.20, 0.20],
            "p_shift": res_16["p_shift"],
            "p_hold": res_16["p_hold"],
            "total_prob": res_16["total_prob"],
        },
        "backchannel_256state": {
            "total_prob": res_256_bc["total_prob"],
            "p_shift": res_256_bc["p_shift"],
            "p_backchannel_hold": res_256_bc["p_backchannel_hold"],
            "triggers_barge_in": bool(res_256_bc["p_shift"] >= barge_in_threshold),
        },
        "turn_shift_256state": {
            "total_prob": res_256_shift["total_prob"],
            "p_shift": res_256_shift["p_shift"],
            "triggers_barge_in": bool(res_256_shift["p_shift"] >= barge_in_threshold),
        },
    }


__all__ = [
    "VAP_HORIZON_BINS_SEC",
    "decode_vap_state_bits",
    "encode_vap_state_bits",
    "run_demo",
    "vap_marginal_shift_prob",
]
