"""G11: External LM Shallow Fusion & Internal Language Model Estimation (ILME).

Pure-NumPy zero-GPU teaching kernel implementing N-best / prefix rescoring:
    S(y | x) = log P_ASR(y | x) - lam_ilm * log P_ILM(y)
               + lam_ext * log P_ELM(y) + beta_len * |y|

Includes:
- Exact homophone worked example (y1 generic high-prior, y2 target domain term,
  y3 rare hallucination trap) illustrating why moderate ILME beats pure ASR and
  why over-subtraction (lam_ilm > lam_ext) triggers rare-word hallucination alarm.
- Zero-encoder ILM log-probability estimator for AED/RNN-T decoders.
"""

from __future__ import annotations

import json
from typing import Mapping, Sequence

import numpy as np


def score_hypothesis(
    log_p_asr: float,
    log_p_ilm: float,
    log_p_elm: float,
    length: int,
    lam_ilm: float = 0.0,
    lam_ext: float = 0.0,
    beta_len: float = 0.0,
) -> dict[str, float]:
    """Compute decomposed Shallow Fusion + ILME score for a single hypothesis."""
    asr_term = float(log_p_asr)
    ilm_term = -float(lam_ilm) * float(log_p_ilm)
    elm_term = float(lam_ext) * float(log_p_elm)
    len_term = float(beta_len) * float(length)
    total = asr_term + ilm_term + elm_term + len_term
    return {
        "asr_term": asr_term,
        "ilm_subtraction_term": ilm_term,
        "elm_fusion_term": elm_term,
        "length_bonus_term": len_term,
        "total_score": total,
    }


def check_over_subtraction_alarm(
    lam_ilm: float,
    lam_ext: float,
    scored_candidates: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Detect over-subtraction regime where lam_ilm > lam_ext risks rare-token hallucination.

    When lam_ilm > lam_ext, the net prior weight (lam_ext - lam_ilm) becomes negative,
    rewarding hypotheses with extremely negative log P_ILM(y) (nonsense/rare tokens)
    more strongly than external LM penalizes them.
    """
    net_lm_weight = float(lam_ext) - float(lam_ilm)
    param_alarm = bool(lam_ilm > lam_ext)
    hallucination_winner = False
    if scored_candidates:
        top = scored_candidates[0]
        # Flag if top hypothesis has the worst acoustic score among candidates yet wins via ILM boost.
        min_asr = min(float(c["log_p_asr"]) for c in scored_candidates)
        if float(top["log_p_asr"]) <= min_asr and float(top["ilm_subtraction_term"]) > 0.0:
            hallucination_winner = True

    warning = param_alarm or hallucination_winner
    if param_alarm:
        reason = (
            f"OVER_SUBTRACTION_ALARM: lam_ilm ({lam_ilm:.3f}) > lam_ext ({lam_ext:.3f}); "
            f"net prior weight ({net_lm_weight:.3f}) < 0 rewards low-prior rare/hallucinated text."
        )
    elif hallucination_winner:
        reason = (
            "LOW_ACOUSTIC_WINNER_ALARM: top hypothesis has lowest acoustic log-prob "
            "and won primarily through ILM subtraction."
        )
    else:
        reason = "OK: lam_ilm <= lam_ext; prior balance is well-posed."

    return {
        "over_subtraction_alarm": warning,
        "param_rule_triggered": param_alarm,
        "hallucination_winner_detected": hallucination_winner,
        "net_lm_weight": net_lm_weight,
        "reason": reason,
    }


def rescore_hypotheses(
    candidates: Sequence[Mapping[str, object]],
    lam_ilm: float = 0.0,
    lam_ext: float = 0.0,
    beta_len: float = 0.0,
) -> dict[str, object]:
    """Rescore a list of N-best hypotheses under Shallow Fusion + ILME.

    Each candidate mapping must contain:
      - id (str)
      - text (str)
      - log_p_asr (float)
      - log_p_ilm (float)
      - log_p_elm (float)
      - length (int)
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    scored: list[dict[str, object]] = []
    for cand in candidates:
        parts = score_hypothesis(
            log_p_asr=float(cand["log_p_asr"]),
            log_p_ilm=float(cand["log_p_ilm"]),
            log_p_elm=float(cand["log_p_elm"]),
            length=int(cand["length"]),
            lam_ilm=lam_ilm,
            lam_ext=lam_ext,
            beta_len=beta_len,
        )
        entry = dict(cand)
        entry.update(parts)
        scored.append(entry)

    scored.sort(key=lambda item: (-float(item["total_score"]), str(item["id"])))
    alarm = check_over_subtraction_alarm(lam_ilm=lam_ilm, lam_ext=lam_ext, scored_candidates=scored)
    return {
        "lam_ilm": float(lam_ilm),
        "lam_ext": float(lam_ext),
        "beta_len": float(beta_len),
        "best_id": str(scored[0]["id"]),
        "best_text": str(scored[0]["text"]),
        "best_score": float(scored[0]["total_score"]),
        "ranked": scored,
        "alarm": alarm,
    }


def estimate_zero_encoder_ilm(
    zero_enc_logits: np.ndarray,
    token_ids: Sequence[int],
) -> float:
    """Estimate sequence log P_ILM(y) from decoder logits produced with zeroed encoder output.

    Args:
        zero_enc_logits: Array of shape (L, V), decoder step logits when h_enc = 0.
        token_ids: Target sequence of length L.

    Returns:
        Sum of log-softmax probabilities of token_ids under zero-encoder decoder.
    """
    logits = np.asarray(zero_enc_logits, dtype=np.float64)
    ids = [int(t) for t in token_ids]
    if logits.ndim != 2 or logits.shape[0] != len(ids):
        raise ValueError("zero_enc_logits shape must match (len(token_ids), V)")
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return float(np.sum(log_probs[np.arange(len(ids)), ids]))


def run_demo() -> dict:
    """Run homophone y1/y2/y3 worked example across pure ASR, balanced ILME, and over-subtraction."""
    candidates = [
        {
            "id": "y1",
            "text": "generic_homophone_hospital",
            "log_p_asr": -2.0,
            "log_p_ilm": -1.0,
            "log_p_elm": -5.0,
            "length": 2,
        },
        {
            "id": "y2",
            "text": "domain_homophone_pancreas",
            "log_p_asr": -2.4,
            "log_p_ilm": -4.0,
            "log_p_elm": -1.5,
            "length": 2,
        },
        {
            "id": "y3",
            "text": "rare_hallucination_trap",
            "log_p_asr": -5.0,
            "log_p_ilm": -10.0,
            "log_p_elm": -8.0,
            "length": 2,
        },
    ]

    pure_asr = rescore_hypotheses(candidates, lam_ilm=0.0, lam_ext=0.0, beta_len=0.0)
    balanced_ilme = rescore_hypotheses(candidates, lam_ilm=0.4, lam_ext=0.5, beta_len=0.0)
    over_sub = rescore_hypotheses(candidates, lam_ilm=0.8, lam_ext=0.2, beta_len=0.0)

    def _score_map(res: dict[str, object]) -> dict[str, float]:
        return {str(c["id"]): float(c["total_score"]) for c in res["ranked"]}  # type: ignore[index]

    return {
        "kernel_id": "G11",
        "title": "External LM Shallow Fusion & Internal LM Estimation (ILME)",
        "homophone_candidates": candidates,
        "pure_asr": {
            "best_id": pure_asr["best_id"],
            "scores": _score_map(pure_asr),
            "alarm": pure_asr["alarm"]["over_subtraction_alarm"],  # type: ignore[index]
        },
        "balanced_ilme": {
            "lam_ilm": 0.4,
            "lam_ext": 0.5,
            "best_id": balanced_ilme["best_id"],
            "scores": _score_map(balanced_ilme),
            "alarm": balanced_ilme["alarm"]["over_subtraction_alarm"],  # type: ignore[index]
        },
        "over_subtraction": {
            "lam_ilm": 0.8,
            "lam_ext": 0.2,
            "best_id": over_sub["best_id"],
            "scores": _score_map(over_sub),
            "alarm": over_sub["alarm"]["over_subtraction_alarm"],  # type: ignore[index]
            "alarm_reason": over_sub["alarm"]["reason"],  # type: ignore[index]
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
