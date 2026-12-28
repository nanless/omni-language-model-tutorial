"""G10: CTC Prefix Beam Search with (p_blank, p_non_blank) Tracking & Optional External LM.

Pure-NumPy zero-GPU teaching kernel implementing Hannun et al. (2014) log-domain
CTC Prefix Beam Search:
- Maintains per-prefix log probabilities (log_p_blank, log_p_non_blank) separately
  so repeat-token collapse vs blank-separated repetition is handled exactly.
- Supports optional external language model scoring (lm_fn) and length bonus
  applied solely to ranking/pruning without double-counting inside acoustic recursion.
- Demonstrates classic greedy-vs-prefix-beam divergence where summing equivalent
  CTC paths flips the top hypothesis.
"""

from __future__ import annotations

import json
from typing import Callable

import numpy as np

NEG_INF = -np.inf


def _logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    return float(np.logaddexp(a, b))


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    beam_size: int = 10,
    blank_id: int = 0,
    lm_fn: Callable[[tuple[int, ...]], float] | None = None,
    lm_weight: float = 0.0,
    length_bonus: float = 0.0,
) -> list[dict]:
    """Run log-domain CTC Prefix Beam Search.

    Args:
        log_probs: Array of shape (T, V), log probabilities per frame (rows sum to 1 in prob space).
        beam_size: Maximum number of prefixes kept after each time step (>= 1).
        blank_id: Index of <blank> token in [0, V-1].
        lm_fn: Optional callable mapping prefix tuple -> cumulative log P_LM(prefix).
        lm_weight: Weight alpha multiplying lm_fn(prefix) in hypothesis ranking.
        length_bonus: Weight beta multiplying len(prefix) in hypothesis ranking.

    Returns:
        List of hypothesis dicts sorted descending by combined score, each with:
        - prefix: tuple[int, ...]
        - log_p_blank: float
        - log_p_non_blank: float
        - acoustic_log_prob: float  (log(p_blank + p_non_blank))
        - lm_log_prob: float
        - score: float
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError(f"log_probs must be 2D (T, V), got shape {lp.shape}")
    T, V = lp.shape
    if T == 0:
        raise ValueError("log_probs must have T >= 1")
    if beam_size < 1:
        raise ValueError(f"beam_size must be >= 1, got {beam_size}")
    if not (0 <= blank_id < V):
        raise ValueError(f"blank_id={blank_id} out of range [0, {V - 1}]")

    # beam maps prefix -> (log_p_blank, log_p_non_blank)
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

    def _lm_score(prefix: tuple[int, ...]) -> float:
        if lm_fn is None or lm_weight == 0.0:
            return 0.0
        return float(lm_fn(prefix))

    def _combined_score(prefix: tuple[int, ...], lp_b: float, lp_nb: float) -> float:
        ac = _logaddexp(lp_b, lp_nb)
        return ac + lm_weight * _lm_score(prefix) + length_bonus * len(prefix)

    for t in range(T):
        lp_t = lp[t]
        next_beam: dict[tuple[int, ...], tuple[float, float]] = {}

        def _acc(pref: tuple[int, ...], add_b: float = NEG_INF, add_nb: float = NEG_INF) -> None:
            cur_b, cur_nb = next_beam.get(pref, (NEG_INF, NEG_INF))
            next_beam[pref] = (_logaddexp(cur_b, add_b), _logaddexp(cur_nb, add_nb))

        for prefix, (lp_b, lp_nb) in beam.items():
            lp_tot = _logaddexp(lp_b, lp_nb)
            last_tok = prefix[-1] if prefix else None

            # 1. Extend with <blank>: prefix stays unchanged, ends in blank.
            _acc(prefix, add_b=lp_tot + float(lp_t[blank_id]))

            # 2. Extend with each non-blank token c.
            for c in range(V):
                if c == blank_id:
                    continue
                lp_c = float(lp_t[c])
                if c == last_tok:
                    # Continuing non-blank collapses into same prefix.
                    if lp_nb != NEG_INF:
                        _acc(prefix, add_nb=lp_nb + lp_c)
                    # Transitioning from blank appends a duplicate token c.
                    if lp_b != NEG_INF:
                        _acc(prefix + (c,), add_nb=lp_b + lp_c)
                else:
                    # Both blank and non-blank endings append new token c.
                    _acc(prefix + (c,), add_nb=lp_tot + lp_c)

        # Prune to top beam_size by combined score (deterministic tie-break by prefix).
        ranked = sorted(
            next_beam.items(),
            key=lambda kv: (-_combined_score(kv[0], kv[1][0], kv[1][1]), kv[0]),
        )
        beam = dict(ranked[:beam_size])

    results: list[dict] = []
    for prefix, (lp_b, lp_nb) in beam.items():
        ac = _logaddexp(lp_b, lp_nb)
        lm_lp = float(lm_fn(prefix)) if lm_fn is not None else 0.0
        score = ac + lm_weight * lm_lp + length_bonus * len(prefix)
        results.append(
            {
                "prefix": prefix,
                "log_p_blank": float(lp_b),
                "log_p_non_blank": float(lp_nb),
                "acoustic_log_prob": float(ac),
                "acoustic_prob": float(np.exp(ac)),
                "lm_log_prob": lm_lp,
                "score": float(score),
            }
        )
    results.sort(key=lambda item: (-item["score"], item["prefix"]))
    return results


def ctc_greedy_decode(log_probs: np.ndarray, blank_id: int = 0) -> tuple[int, ...]:
    """Best-path greedy CTC decoding (argmax per frame, then collapse)."""
    lp = np.asarray(log_probs, dtype=np.float64)
    best_frames = np.argmax(lp, axis=-1)
    out: list[int] = []
    prev: int | None = None
    for tok in best_frames:
        t_int = int(tok)
        if t_int != prev:
            if t_int != blank_id:
                out.append(t_int)
            prev = t_int
    return tuple(out)


def run_demo() -> dict:
    """Demonstrate greedy vs prefix beam path merging and external LM rescoring."""
    # Classic 2-frame counterexample: vocab {0: <blank>, 1: 'a', 2: 'b'}
    # Frame 0: P(blank)=0.50, P(a)=0.40, P(b)=0.10
    # Frame 1: P(blank)=0.50, P(a)=0.40, P(b)=0.10
    # Greedy picks [blank, blank] -> () with prob 0.25.
    # Prefix beam merges [blank, a], [a, blank], [a, a] -> ('a',) with prob 0.20 + 0.20 + 0.16 = 0.56!
    probs = np.array(
        [
            [0.50, 0.40, 0.10],
            [0.50, 0.40, 0.10],
        ],
        dtype=np.float64,
    )
    log_probs = np.log(probs)
    greedy = ctc_greedy_decode(log_probs, blank_id=0)
    beam_no_lm = ctc_prefix_beam_search(log_probs, beam_size=10, blank_id=0)

    # External LM example favoring ('b',) over ('a',) on an ambiguous 2-frame input.
    probs_ambig = np.array(
        [
            [0.20, 0.42, 0.38],
            [0.70, 0.16, 0.14],
        ],
        dtype=np.float64,
    )
    lm_table = {
        (): -3.0,
        (1,): -4.0,
        (2,): -0.5,
        (1, 2): -2.5,
        (2, 1): -2.5,
    }

    def simple_lm(prefix: tuple[int, ...]) -> float:
        return lm_table.get(prefix, -6.0)

    beam_pure_ac = ctc_prefix_beam_search(np.log(probs_ambig), beam_size=8, blank_id=0)
    beam_with_lm = ctc_prefix_beam_search(
        np.log(probs_ambig),
        beam_size=8,
        blank_id=0,
        lm_fn=simple_lm,
        lm_weight=0.5,
    )

    return {
        "kernel_id": "G10",
        "title": "CTC Prefix Beam Search with (p_blank, p_non_blank) & External LM",
        "greedy_vs_beam_counterexample": {
            "greedy_prefix": list(greedy),
            "beam_top_prefix": list(beam_no_lm[0]["prefix"]),
            "beam_top_prob": beam_no_lm[0]["acoustic_prob"],
            "expected_top_prob": 0.56,
            "empty_prefix_prob": next(
                h["acoustic_prob"] for h in beam_no_lm if h["prefix"] == ()
            ),
        },
        "lm_fusion_example": {
            "pure_acoustic_top": list(beam_pure_ac[0]["prefix"]),
            "with_lm_top": list(beam_with_lm[0]["prefix"]),
            "with_lm_top_score": beam_with_lm[0]["score"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
