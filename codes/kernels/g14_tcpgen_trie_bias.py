"""G14: TCPGen Prefix Trie Pointer Network & <OOB> Escape Gate Probability Conservation.

Pure-NumPy zero-GPU teaching kernel for Tree-Constrained Pointer Generator (TCPGen, Sun et al.):
- Organizes biasing hotwords as a subword prefix Trie T; at any decoded prefix, retrieves
  only valid next subword branches Y_valid(prefix).
- Computes raw pointer distribution over Y_valid union {<OOB>}.
- Losslessly returns the <OOB> escape probability mass to the base ASR model via:
      P_gen = (1 - p_ptr_gate) + p_ptr_gate * P_ptr_raw(<OOB>)
            = 1 - p_ptr_gate * (1 - P_ptr_raw(<OOB>))
      P_ptr_tilde(v) = P_ptr_raw(v) / (1 - P_ptr_raw(<OOB>))   for v in Y_valid (else 0)
      P_final(v) = P_gen * P_base(v) + (1 - P_gen) * P_ptr_tilde(v)
- Guarantees exact probability conservation sum_{v in V} P_final(v) == 1.0 even when
  Y_valid is empty or P_ptr_raw(<OOB>) -> 1.0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class _TrieNode:
    children: dict[int, "_TrieNode"] = field(default_factory=dict)
    is_end: bool = False


class BiasTrie:
    """Subword prefix Trie storing hotword biasing token sequences."""

    def __init__(self, hotword_sequences: Sequence[Sequence[int]] = ()) -> None:
        self.root = _TrieNode()
        self._count = 0
        for seq in hotword_sequences:
            self.insert(seq)

    def insert(self, token_seq: Sequence[int]) -> None:
        if not token_seq:
            return
        node = self.root
        for tok in token_seq:
            t_int = int(tok)
            if t_int not in node.children:
                node.children[t_int] = _TrieNode()
            node = node.children[t_int]
        if not node.is_end:
            node.is_end = True
            self._count += 1

    @property
    def num_hotwords(self) -> int:
        return self._count

    def valid_next_tokens(
        self,
        prefix: Sequence[int],
        reset_to_root_on_miss: bool = False,
    ) -> list[int]:
        """Return sorted valid next subword IDs from the current prefix node."""
        node = self.root
        for tok in prefix:
            t_int = int(tok)
            if t_int in node.children:
                node = node.children[t_int]
            elif reset_to_root_on_miss:
                node = self.root.children.get(t_int, self.root)
            else:
                return []
        return sorted(node.children.keys())


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def tcpgen_pointer_mix(
    p_base: np.ndarray,
    valid_tokens: Sequence[int],
    ptr_logits_valid: Sequence[float] | np.ndarray,
    ptr_logit_oob: float,
    raw_ptr_gate: float,
) -> dict[str, object]:
    """Compute one TCPGen decoding step with exact <OOB> mass conservation.

    Args:
        p_base: 1D array of shape (V,) representing base ASR distribution (sums to 1.0).
        valid_tokens: Sequence of valid next hotword token IDs from the Trie.
        ptr_logits_valid: Pointer attention logits aligned 1:1 with `valid_tokens`.
        ptr_logit_oob: Pointer attention logit for the <OOB> escape token.
        raw_ptr_gate: Raw pointer gate p_ptr_gate in [0, 1] before <OOB> adjustment.

    Returns:
        Dictionary containing:
        - p_final: (V,) final mixed distribution (sums to 1.0)
        - p_ptr_tilde: (V,) renormalized valid-only pointer distribution
        - p_ptr_raw_valid: dict[int, float] raw pointer probabilities on valid_tokens
        - p_oob: float raw pointer probability on <OOB>
        - p_gen: float effective base-model weight after returning <OOB> mass
        - oob_returned_mass: float exact mass raw_ptr_gate * p_oob returned to P_base
        - sum_p_final: float sum(p_final)
    """
    base = np.asarray(p_base, dtype=np.float64)
    if base.ndim != 1 or base.size == 0:
        raise ValueError("p_base must be a non-empty 1D probability vector")
    if np.any(base < -1e-12) or not np.isclose(np.sum(base), 1.0, atol=1e-9):
        raise ValueError("p_base must be a valid probability distribution summing to 1.0")
    if not (0.0 <= raw_ptr_gate <= 1.0):
        raise ValueError(f"raw_ptr_gate must be in [0, 1], got {raw_ptr_gate}")

    V = base.size
    valid = [int(t) for t in valid_tokens]
    if len(set(valid)) != len(valid):
        raise ValueError("valid_tokens must not contain duplicates")
    if any(t < 0 or t >= V for t in valid):
        raise ValueError(f"valid_tokens contains id outside [0, {V - 1}]")

    logits_valid = np.asarray(ptr_logits_valid, dtype=np.float64)
    if logits_valid.shape != (len(valid),):
        raise ValueError("ptr_logits_valid must match length of valid_tokens")

    p_ptr_tilde = np.zeros(V, dtype=np.float64)

    if len(valid) == 0:
        # No active Trie branch: <OOB> takes 100% of pointer mass => pure base model.
        p_oob = 1.0
        p_ptr_raw_valid: dict[int, float] = {}
        oob_returned_mass = float(raw_ptr_gate)
        p_gen = 1.0
        p_final = base.copy()
    else:
        combined_logits = np.concatenate([logits_valid, np.array([float(ptr_logit_oob)])])
        probs_ext = _softmax_1d(combined_logits)
        raw_valid_probs = probs_ext[:-1]
        p_oob = float(probs_ext[-1])
        p_ptr_raw_valid = {tok: float(prob) for tok, prob in zip(valid, raw_valid_probs)}

        oob_returned_mass = float(raw_ptr_gate * p_oob)
        valid_mass = float(np.sum(raw_valid_probs))  # == 1.0 - p_oob
        # Effective base weight: (1 - raw_ptr_gate) + raw_ptr_gate * p_oob
        p_gen = float((1.0 - raw_ptr_gate) + oob_returned_mass)

        if valid_mass > 1e-15:
            for tok, prob in zip(valid, raw_valid_probs):
                p_ptr_tilde[tok] = float(prob / valid_mass)
            p_final = p_gen * base + (1.0 - p_gen) * p_ptr_tilde
        else:
            p_gen = 1.0
            p_final = base.copy()

    return {
        "p_final": p_final,
        "p_ptr_tilde": p_ptr_tilde,
        "p_ptr_raw_valid": p_ptr_raw_valid,
        "p_oob": p_oob,
        "p_gen": p_gen,
        "oob_returned_mass": oob_returned_mass,
        "sum_p_final": float(np.sum(p_final)),
    }


def run_demo() -> dict:
    """Demonstrate Trie lookup, hotword rescue, <OOB> escape protection, and empty-branch fallback."""
    # Vocab: 0="ka", 1="li", 2="for", 3="nia", 4="car", 5="other"
    trie = BiasTrie(
        [
            [0, 1, 2, 3],  # "ka-li-for-nia"
            [0, 4],        # "ka-car"
        ]
    )

    # At prefix [0] ("ka"), Trie allows {1: "li", 4: "car"}.
    valid_after_ka = trie.valid_next_tokens([0])
    # Base ASR prefers token 5 ("other", 0.55) over target hotword token 1 ("li", 0.15).
    p_base = np.array([0.05, 0.15, 0.05, 0.05, 0.15, 0.55], dtype=np.float64)

    # Case A: Active hotword match (low <OOB> logit, high logit on token 1 "li").
    active = tcpgen_pointer_mix(
        p_base=p_base,
        valid_tokens=valid_after_ka,
        ptr_logits_valid=[3.0, 0.0],
        ptr_logit_oob=-2.0,
        raw_ptr_gate=0.60,
    )

    # Case B: <OOB> escape triggered (speaker is actually saying non-hotword token 5).
    # High <OOB> logit sends pointer probability mass cleanly back to p_base.
    oob_escape = tcpgen_pointer_mix(
        p_base=p_base,
        valid_tokens=valid_after_ka,
        ptr_logits_valid=[0.0, 0.0],
        ptr_logit_oob=8.0,
        raw_ptr_gate=0.60,
    )

    # Case C: Prefix [5] not in Trie -> valid_tokens empty -> pure base model.
    empty_valid = trie.valid_next_tokens([5])
    fallback = tcpgen_pointer_mix(
        p_base=p_base,
        valid_tokens=empty_valid,
        ptr_logits_valid=[],
        ptr_logit_oob=0.0,
        raw_ptr_gate=0.60,
    )

    return {
        "kernel_id": "G14",
        "title": "TCPGen Prefix Trie Pointer Network & <OOB> Escape Gate",
        "trie_valid_after_prefix_0": valid_after_ka,
        "case_active_hotword": {
            "base_argmax": int(np.argmax(p_base)),
            "final_argmax": int(np.argmax(active["p_final"])),
            "p_gen": float(active["p_gen"]),
            "p_oob": float(active["p_oob"]),
            "oob_returned_mass": float(active["oob_returned_mass"]),
            "sum_p_final": float(active["sum_p_final"]),
            "p_final_target_tok1": float(active["p_final"][1]),
        },
        "case_oob_escape": {
            "final_argmax": int(np.argmax(oob_escape["p_final"])),
            "p_gen": float(oob_escape["p_gen"]),
            "p_oob": float(oob_escape["p_oob"]),
            "oob_returned_mass": float(oob_escape["oob_returned_mass"]),
            "sum_p_final": float(oob_escape["sum_p_final"]),
            "l1_diff_to_base": float(np.sum(np.abs(oob_escape["p_final"] - p_base))),
        },
        "case_empty_branch_fallback": {
            "valid_tokens": empty_valid,
            "p_gen": float(fallback["p_gen"]),
            "sum_p_final": float(fallback["sum_p_final"]),
            "exact_base_match": bool(np.allclose(fallback["p_final"], p_base)),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
