"""G17 (Ch09): Powerset speaker diarization decoding, cpWER/tcpWER & DER decomposition.

Implements:
1. Canonical Powerset mutually exclusive speaker-combination mapping for up to
   ``S`` speakers and ``K`` simultaneous active speakers (for ``S=3, K=2``:
   1 silence + 3 single-speaker + 3 two-speaker overlap = 7 classes), with hard
   decoding, soft marginal speaker-activity back-projection, and pure
   single-speaker frame masking for clean embedding extraction.
2. Exact O(N^3) Hungarian minimum-weight bipartite assignment (pure NumPy/stdlib,
   zero SciPy dependency) for optimal speaker permutation.
3. Concatenated minimum-permutation Word Error Rate (``cpWER``) and
   time-constrained ``tcpWER`` (MeetEval collar semantics).
4. Diarization Error Rate (``DER = (MS + FA + SC) / T_ref``) three-way
   decomposition under optimal 1-to-1 speaker mapping.
"""
from __future__ import annotations

from itertools import combinations
import math
from typing import Mapping, Sequence

import numpy as np


def build_powerset_mapping(
    num_speakers: int = 3,
    max_overlap: int = 2,
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Construct the ``(C, S)`` binary mapping matrix for Powerset classes.

    Classes are ordered by active speaker count ``m = 0, 1, ..., max_overlap``
    and lexicographically within each cardinality. For ``S=3, K=2``, ``C = 7``:
    ``(), (0,), (1,), (2,), (0,1), (0,2), (1,2)``.
    """
    if num_speakers < 1:
        raise ValueError("num_speakers must be >= 1")
    if max_overlap < 0 or max_overlap > num_speakers:
        raise ValueError("max_overlap must satisfy 0 <= max_overlap <= num_speakers")

    class_tuples: list[tuple[int, ...]] = []
    for k in range(max_overlap + 1):
        class_tuples.extend(combinations(range(num_speakers), k))

    mapping = np.zeros((len(class_tuples), num_speakers), dtype=np.float64)
    for c_idx, spks in enumerate(class_tuples):
        for s in spks:
            mapping[c_idx, s] = 1.0
    return mapping, class_tuples


def powerset_decode(
    probs_or_logits: np.ndarray,
    *,
    num_speakers: int = 3,
    max_overlap: int = 2,
    is_logits: bool = False,
) -> dict[str, object]:
    """Decode Powerset class probabilities/logits into hard & soft speaker activity.

    Args:
        probs_or_logits: Array of shape ``(T, C)`` or ``(C,)``.
        num_speakers: Maximum local speakers ``S`` (default ``3``).
        max_overlap: Maximum simultaneous active speakers ``K`` (default ``2``).
        is_logits: If ``True``, apply numerically stable softmax first.

    Returns:
        Dictionary containing ``mapping_matrix``, ``class_tuples``,
        ``class_probs``, ``hard_class``, ``hard_activity``, ``soft_activity``,
        ``pure_single_mask``, ``pure_speaker_mask``, ``overlap_mask``, and
        ``silence_mask``.
    """
    arr = np.asarray(probs_or_logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
        squeezed = True
    elif arr.ndim == 2:
        squeezed = False
    else:
        raise ValueError("probs_or_logits must be a 1D or 2D array")

    if not np.all(np.isfinite(arr)):
        raise ValueError("probs_or_logits must contain only finite values")

    mapping, class_tuples = build_powerset_mapping(num_speakers, max_overlap)
    n_classes = mapping.shape[0]
    if arr.shape[1] != n_classes:
        raise ValueError(
            f"Expected {n_classes} powerset classes for S={num_speakers}, "
            f"K={max_overlap}, got {arr.shape[1]}"
        )

    if is_logits:
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        exp_v = np.exp(shifted)
        probs = exp_v / np.sum(exp_v, axis=1, keepdims=True)
    else:
        if np.any(arr < -1e-12):
            raise ValueError("Probabilities must be non-negative")
        probs = np.clip(arr, 0.0, None)
        row_sums = np.sum(probs, axis=1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise ValueError("Every frame probability distribution must have positive sum")
        probs = probs / row_sums

    hard_class = np.argmax(probs, axis=1)
    hard_activity = mapping[hard_class].astype(np.int64)
    soft_activity = np.clip(probs @ mapping, 0.0, 1.0)

    active_counts = np.sum(hard_activity, axis=1)
    pure_single_mask = active_counts == 1
    pure_speaker_mask = (hard_activity == 1) & pure_single_mask[:, None]
    overlap_mask = active_counts >= 2
    silence_mask = active_counts == 0

    if squeezed:
        return {
            "mapping_matrix": mapping,
            "class_tuples": class_tuples,
            "class_probs": probs[0],
            "hard_class": int(hard_class[0]),
            "hard_activity": hard_activity[0],
            "soft_activity": soft_activity[0],
            "pure_single_mask": bool(pure_single_mask[0]),
            "pure_speaker_mask": pure_speaker_mask[0],
            "overlap_mask": bool(overlap_mask[0]),
            "silence_mask": bool(silence_mask[0]),
        }

    return {
        "mapping_matrix": mapping,
        "class_tuples": class_tuples,
        "class_probs": probs,
        "hard_class": hard_class,
        "hard_activity": hard_activity,
        "soft_activity": soft_activity,
        "pure_single_mask": pure_single_mask,
        "pure_speaker_mask": pure_speaker_mask,
        "overlap_mask": overlap_mask,
        "silence_mask": silence_mask,
    }


def hungarian_min_assignment(
    cost_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve minimum-weight rectangular bipartite matching in O(N^3) (Kuhn-Munkres).

    Returns ``(row_ind, col_ind, total_cost)`` where ``row_ind`` is sorted in
    ascending order and ``total_cost == sum(cost_matrix[row_ind, col_ind])``.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost_matrix must be 2D")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0.0
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost_matrix must contain only finite values")

    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    # Standard 1-indexed Jonker-Volgenant / Hungarian shortest-augmenting-path solver
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = math.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(row_cost[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assigned_col = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            assigned_col[p[j] - 1] = j - 1

    rows = np.arange(n_rows, dtype=np.int64)
    cols = assigned_col
    if transposed:
        order = np.argsort(cols)
        rows, cols = cols[order], rows[order]
        total = float(np.sum(cost.T[rows, cols]))
    else:
        total = float(np.sum(cost[rows, cols]))
    return rows, cols, total


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Exact word-level Levenshtein edit distance (sub=1, del=1, ins=1)."""
    m, n = len(ref), len(hyp)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        r_word = ref[i - 1]
        for j in range(1, n + 1):
            sub_cost = 0 if r_word == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + sub_cost,
            )
        prev, curr = curr, prev
    return prev[n]


def _normalize_word_streams(
    streams: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    prefix: str,
) -> tuple[list[str], list[list[str]]]:
    if isinstance(streams, Mapping):
        keys = list(streams.keys())
        vals = [[str(w) for w in streams[k]] for k in keys]
        return keys, vals
    vals = [[str(w) for w in s] for s in streams]
    keys = [f"{prefix}_{i}" for i in range(len(vals))]
    return keys, vals


def _normalize_timed_token(tok: tuple) -> tuple[str, float, float]:
    if len(tok) == 2:
        w, t = tok
        t_f = float(t)
        return str(w), t_f, t_f
    if len(tok) == 3:
        w, ts, te = tok
        ts_f, te_f = float(ts), float(te)
        if te_f < ts_f:
            raise ValueError(f"Token end time {te_f} < start time {ts_f}")
        return str(w), ts_f, te_f
    raise ValueError("Each timed token must be (word, time) or (word, start, end)")


def _normalize_timed_streams(
    streams: Mapping[str, Sequence[tuple]] | Sequence[Sequence[tuple]],
    prefix: str,
) -> tuple[list[str], list[list[tuple[str, float, float]]]]:
    if isinstance(streams, Mapping):
        keys = list(streams.keys())
        vals = [[_normalize_timed_token(tok) for tok in streams[k]] for k in keys]
        return keys, vals
    vals = [[_normalize_timed_token(tok) for tok in s] for s in streams]
    keys = [f"{prefix}_{i}" for i in range(len(vals))]
    return keys, vals


def time_constrained_edit_distance(
    ref: Sequence[tuple[str, float, float]],
    hyp: Sequence[tuple[str, float, float]],
    collar: float = 5.0,
) -> int:
    """MeetEval time-constrained Levenshtein distance with collar ``Delta``.

    Two tokens ``(w_r, rs, re)`` and ``(w_h, hs, he)`` may align/substitute iff
    their intervals are within ``collar``: ``max(rs, hs) <= min(re, he) + collar``.
    For point timestamps ``rs == re == t_r, hs == he == t_h``, this reduces to
    ``|t_r - t_h| <= collar``.
    """
    if collar < 0.0 or not math.isfinite(collar):
        raise ValueError("collar must be finite and >= 0")
    m, n = len(ref), len(hyp)
    if m == 0:
        return n
    if n == 0:
        return m

    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    tol = collar + 1e-12
    for i in range(1, m + 1):
        curr[0] = i
        rw, rs, re = ref[i - 1]
        for j in range(1, n + 1):
            hw, hs, he = hyp[j - 1]
            best = min(prev[j] + 1, curr[j - 1] + 1)
            if max(rs, hs) <= min(re, he) + tol:
                sub = prev[j - 1] + (0 if rw == hw else 1)
                if sub < best:
                    best = sub
            curr[j] = best
        prev, curr = curr, prev
    return prev[n]


def compute_cpwer(
    ref_streams: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    hyp_streams: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
) -> dict[str, object]:
    """Compute concatenated minimum-permutation Word Error Rate (cpWER).

    Pads unmatched speaker streams with empty lists so mismatched speaker counts
    incur exact full deletion/insertion penalties, then solves the optimal
    speaker permutation with the Hungarian algorithm.
    """
    ref_keys, ref_vals = _normalize_word_streams(ref_streams, "ref")
    hyp_keys, hyp_vals = _normalize_word_streams(hyp_streams, "hyp")
    n_ref, n_hyp = len(ref_vals), len(hyp_vals)
    s_max = max(n_ref, n_hyp)
    total_ref_words = sum(len(s) for s in ref_vals)

    if s_max == 0:
        return {
            "cpwer": 0.0,
            "errors": 0,
            "ref_words": 0,
            "cost_matrix": np.zeros((0, 0), dtype=np.int64),
            "assignment": {},
        }

    padded_ref = ref_vals + [[] for _ in range(s_max - n_ref)]
    padded_hyp = hyp_vals + [[] for _ in range(s_max - n_hyp)]
    cost = np.zeros((s_max, s_max), dtype=np.int64)
    for i in range(s_max):
        for j in range(s_max):
            cost[i, j] = levenshtein_distance(padded_ref[i], padded_hyp[j])

    rows, cols, total_err = hungarian_min_assignment(cost)
    errors = int(round(total_err))
    cpwer = 0.0 if total_ref_words == 0 and errors == 0 else (
        float("inf") if total_ref_words == 0 else errors / float(total_ref_words)
    )

    assignment: dict[str, str | None] = {}
    for r, c in zip(rows.tolist(), cols.tolist()):
        if r < n_ref:
            assignment[ref_keys[r]] = hyp_keys[c] if c < n_hyp else None

    return {
        "cpwer": float(cpwer),
        "errors": errors,
        "ref_words": total_ref_words,
        "cost_matrix": cost,
        "assignment": assignment,
    }


def compute_tcpwer(
    ref_timed_streams: Mapping[str, Sequence[tuple]] | Sequence[Sequence[tuple]],
    hyp_timed_streams: Mapping[str, Sequence[tuple]] | Sequence[Sequence[tuple]],
    *,
    collar: float = 5.0,
) -> dict[str, object]:
    """Compute time-constrained minimum-permutation WER (tcpWER, MeetEval collar)."""
    ref_keys, ref_vals = _normalize_timed_streams(ref_timed_streams, "ref")
    hyp_keys, hyp_vals = _normalize_timed_streams(hyp_timed_streams, "hyp")
    n_ref, n_hyp = len(ref_vals), len(hyp_vals)
    s_max = max(n_ref, n_hyp)
    total_ref_words = sum(len(s) for s in ref_vals)

    if s_max == 0:
        return {
            "tcpwer": 0.0,
            "errors": 0,
            "ref_words": 0,
            "collar": float(collar),
            "cost_matrix": np.zeros((0, 0), dtype=np.int64),
            "assignment": {},
        }

    padded_ref = ref_vals + [[] for _ in range(s_max - n_ref)]
    padded_hyp = hyp_vals + [[] for _ in range(s_max - n_hyp)]
    cost = np.zeros((s_max, s_max), dtype=np.int64)
    for i in range(s_max):
        for j in range(s_max):
            cost[i, j] = time_constrained_edit_distance(
                padded_ref[i], padded_hyp[j], collar=collar
            )

    rows, cols, total_err = hungarian_min_assignment(cost)
    errors = int(round(total_err))
    tcpwer = 0.0 if total_ref_words == 0 and errors == 0 else (
        float("inf") if total_ref_words == 0 else errors / float(total_ref_words)
    )

    assignment: dict[str, str | None] = {}
    for r, c in zip(rows.tolist(), cols.tolist()):
        if r < n_ref:
            assignment[ref_keys[r]] = hyp_keys[c] if c < n_hyp else None

    return {
        "tcpwer": float(tcpwer),
        "errors": errors,
        "ref_words": total_ref_words,
        "collar": float(collar),
        "cost_matrix": cost,
        "assignment": assignment,
    }


def compute_der(
    ref_activity: np.ndarray,
    hyp_activity: np.ndarray,
    *,
    frame_durations: np.ndarray | float = 1.0,
) -> dict[str, object]:
    """Compute NIST-exact DER = (MS + FA + SC) / T_ref under optimal speaker mapping.

    Args:
        ref_activity: Binary ``(T, S_ref)`` array of active reference speakers.
        hyp_activity: Binary ``(T, S_hyp)`` array of active hypothesis speakers.
        frame_durations: Scalar duration per frame/segment or 1D array of shape ``(T,)``.

    Returns:
        Dictionary with ``der``, ``ms``, ``fa``, ``sc``, ``t_ref``,
        ``correct_duration``, ``overlap_matrix``, and ``mapping`` (ref -> hyp).
    """
    ref = (np.asarray(ref_activity, dtype=np.float64) > 0.5).astype(np.float64)
    hyp = (np.asarray(hyp_activity, dtype=np.float64) > 0.5).astype(np.float64)
    if ref.ndim != 2 or hyp.ndim != 2:
        raise ValueError("ref_activity and hyp_activity must be 2D arrays (T, S)")
    if ref.shape[0] != hyp.shape[0]:
        raise ValueError(
            f"Frame count mismatch: ref has {ref.shape[0]}, hyp has {hyp.shape[0]}"
        )

    n_frames, s_ref = ref.shape
    _, s_hyp = hyp.shape
    if np.ndim(frame_durations) == 0:
        w = np.full(n_frames, float(frame_durations), dtype=np.float64)
    else:
        w = np.asarray(frame_durations, dtype=np.float64)
        if w.shape != (n_frames,):
            raise ValueError("frame_durations must match number of frames T")
    if np.any(w < 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("frame_durations must be finite and non-negative")

    # Weighted co-occurrence overlap matrix O[r, h] = sum_t w_t * ref[t, r] * hyp[t, h]
    overlap = (ref * w[:, None]).T @ hyp
    s_max = max(s_ref, s_hyp)
    padded_overlap = np.zeros((s_max, s_max), dtype=np.float64)
    padded_overlap[:s_ref, :s_hyp] = overlap

    rows, cols, _ = hungarian_min_assignment(-padded_overlap)
    mapping: dict[int, int] = {}
    n_corr = np.zeros(n_frames, dtype=np.float64)
    for r, c in zip(rows.tolist(), cols.tolist()):
        if r < s_ref and c < s_hyp:
            mapping[r] = c
            n_corr += ref[:, r] * hyp[:, c]

    n_ref = np.sum(ref, axis=1)
    n_hyp = np.sum(hyp, axis=1)

    ms = float(np.sum(w * np.maximum(0.0, n_ref - n_hyp)))
    fa = float(np.sum(w * np.maximum(0.0, n_hyp - n_ref)))
    sc = float(np.sum(w * (np.minimum(n_ref, n_hyp) - n_corr)))
    t_ref = float(np.sum(w * n_ref))
    correct_duration = float(np.sum(w * n_corr))

    if t_ref == 0.0:
        der = 0.0 if (ms + fa + sc) == 0.0 else float("inf")
    else:
        der = (ms + fa + sc) / t_ref

    return {
        "der": float(der),
        "ms": ms,
        "fa": fa,
        "sc": sc,
        "t_ref": t_ref,
        "correct_duration": correct_duration,
        "overlap_matrix": overlap,
        "mapping": mapping,
    }


def run_demo() -> dict[str, object]:
    """Run deterministic G17 teaching demo covering Powerset, cpWER/tcpWER & DER."""
    # 1. Powerset 7-class (S=3, K=2) decoding: silence, pure spk0, spk0+1 overlap, pure spk2
    probs = np.array(
        [
            [0.85, 0.05, 0.03, 0.02, 0.02, 0.02, 0.01],  # silence
            [0.02, 0.80, 0.03, 0.02, 0.10, 0.02, 0.01],  # pure spk 0
            [0.01, 0.08, 0.07, 0.02, 0.76, 0.04, 0.02],  # overlap (0, 1)
            [0.03, 0.02, 0.02, 0.88, 0.01, 0.02, 0.02],  # pure spk 2
        ],
        dtype=np.float64,
    )
    ps = powerset_decode(probs, num_speakers=3, max_overlap=2, is_logits=False)

    # 2. Two-speaker swapped cpWER = 0.25 integer example (1 error / 4 ref words)
    ref_cp = {"A": ["hello", "world"], "B": ["good", "morning"]}
    hyp_cp = {"spk0": ["good", "evening"], "spk1": ["hello", "world"]}
    cp_res = compute_cpwer(ref_cp, hyp_cp)

    # 3. Cross-time hallucination trap (strictly monotone timestamps):
    # same hypothesis yields cpWER = 0.0 (ignores timing) vs tcpWER = 1.0 (collar = 5.0 s)
    ref_tcp = {"A": [("yes", 1.0), ("ok", 10.0)]}
    hyp_tcp = {"spk0": [("yes", 1.2), ("ok", 25.0)]}
    tcp_cp_res = compute_cpwer(
        {spk: [w for w, *_ in items] for spk, items in ref_tcp.items()},
        {spk: [w for w, *_ in items] for spk, items in hyp_tcp.items()},
    )
    tcp_res = compute_tcpwer(ref_tcp, hyp_tcp, collar=5.0)

    # 4. Four-segment overlapping DER = 0.75 integer example (MS=1, FA=1, SC=1, T_ref=4)
    # Seg 0: Ref={A}, Hyp={A} (correct)
    # Seg 1: Ref={A,B}, Hyp={A} (overlap -> MS=1)
    # Seg 2: Ref={B}, Hyp={A} (speaker confusion -> SC=1)
    # Seg 3: Ref={}, Hyp={B} (silence false alarm -> FA=1)
    ref_act = np.array(
        [
            [1, 0],
            [1, 1],
            [0, 1],
            [0, 0],
        ],
        dtype=np.float64,
    )
    hyp_act = np.array(
        [
            [1, 0],
            [1, 0],
            [1, 0],
            [0, 1],
        ],
        dtype=np.float64,
    )
    der_res = compute_der(ref_act, hyp_act, frame_durations=1.0)

    return {
        "kernel_id": "G17",
        "powerset_num_classes": int(ps["mapping_matrix"].shape[0]),
        "powerset_hard_class": ps["hard_class"].tolist(),
        "powerset_pure_single_frames": ps["pure_single_mask"].tolist(),
        "powerset_soft_activity_frame2": np.round(ps["soft_activity"][2], 4).tolist(),
        "cpwer_swapped_2spk": cp_res["cpwer"],
        "cpwer_swapped_errors": cp_res["errors"],
        "cpwer_swapped_ref_words": cp_res["ref_words"],
        "tcpwer_trap_cpwer": tcp_cp_res["cpwer"],
        "tcpwer_trap_tcpwer": tcp_res["tcpwer"],
        "der_4seg_overlap": der_res["der"],
        "der_ms": der_res["ms"],
        "der_fa": der_res["fa"],
        "der_sc": der_res["sc"],
        "der_t_ref": der_res["t_ref"],
    }


if __name__ == "__main__":
    print(run_demo())
