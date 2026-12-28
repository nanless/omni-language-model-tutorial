"""Workshop 2 extension: AR-01 audio-blind counterfactual gate, Hungarian cpWER, and exact DER."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def evaluate_ar01_audio_blind_gate(
    acc_with_audio: float,
    acc_audio_ablated: float,
    *,
    min_counterfactual_delta: float = 0.15,
) -> dict[str, Any]:
    """AR-01 fail-closed counterfactual gate separating true listening from text shortcuts."""
    valid = (
        isinstance(acc_with_audio, (int, float))
        and isinstance(acc_audio_ablated, (int, float))
        and not isinstance(acc_with_audio, bool)
        and not isinstance(acc_audio_ablated, bool)
        and math.isfinite(acc_with_audio)
        and math.isfinite(acc_audio_ablated)
        and 0.0 <= acc_with_audio <= 1.0
        and 0.0 <= acc_audio_ablated <= 1.0
    )
    if not valid:
        return {
            "rule": "AR-01",
            "passed": False,
            "reason": "invalid_accuracy_bounds",
            "counterfactual_delta": None,
            "threshold": min_counterfactual_delta,
        }
    delta = float(acc_with_audio) - float(acc_audio_ablated)
    passed = delta >= min_counterfactual_delta
    return {
        "rule": "AR-01",
        "acc_with_audio": float(acc_with_audio),
        "acc_audio_ablated": float(acc_audio_ablated),
        "counterfactual_delta": round(delta, 6),
        "threshold": min_counterfactual_delta,
        "passed": passed,
        "reason": "audio_grounded" if passed else "text_shortcut_audio_blind",
    }


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        r_tok = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_tok == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def _hungarian_min_cost(cost: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact O(N^3) Jonker-Volgenant / Kuhn-Munkres assignment for a square cost matrix."""
    c = np.asarray(cost, dtype=np.float64)
    n = c.shape[0]
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_to_col = np.zeros(n, dtype=np.int64)
    for j in range(1, n + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1
    total = float(sum(c[i, row_to_col[i]] for i in range(n)))
    return row_to_col, total


def _normalize_speaker_streams(
    streams: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
) -> tuple[list[str], list[list[str]]]:
    if isinstance(streams, Mapping):
        keys = list(streams.keys())
        raw_vals = [streams[k] for k in keys]
    else:
        raw_vals = list(streams)
        keys = [f"spk_{i}" for i in range(len(raw_vals))]
    tokens: list[list[str]] = []
    for seq in raw_vals:
        if isinstance(seq, str):
            tokens.append(seq.split())
        else:
            flat: list[str] = []
            for item in seq:
                flat.extend(str(item).split())
            tokens.append(flat)
    return keys, tokens


def compute_cpwer_hungarian(
    ref_speakers: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    hyp_speakers: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compute exact concatenated minimum-permutation WER (cpWER) via Hungarian assignment."""
    ref_keys, ref_toks = _normalize_speaker_streams(ref_speakers)
    hyp_keys, hyp_toks = _normalize_speaker_streams(hyp_speakers)
    k = max(len(ref_toks), len(hyp_toks), 1)
    padded_ref = ref_toks + [[] for _ in range(k - len(ref_toks))]
    padded_hyp = hyp_toks + [[] for _ in range(k - len(hyp_toks))]

    cost = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            cost[i, j] = float(_levenshtein(padded_ref[i], padded_hyp[j]))
    assign, min_edits = _hungarian_min_cost(cost)
    total_ref_words = sum(len(r) for r in ref_toks)
    if total_ref_words == 0:
        raise ValueError("Reference speakers contain 0 words")

    mapping: dict[str, str | None] = {}
    for i, rk in enumerate(ref_keys):
        j = int(assign[i])
        mapping[rk] = hyp_keys[j] if j < len(hyp_keys) else None

    return {
        "cpwer": float(min_edits) / float(total_ref_words),
        "min_edits": int(round(min_edits)),
        "total_ref_words": total_ref_words,
        "speaker_mapping": mapping,
        "cost_matrix": cost.astype(int).tolist(),
    }


def compute_der_decomposition(
    ref_segments: Sequence[tuple[float, float, str]],
    hyp_segments: Sequence[tuple[float, float, str]],
) -> dict[str, Any]:
    """Compute exact continuous-time NIST DER = (MS + FA + SC) / ref_speech_s via Hungarian mapping."""
    points = sorted(
        {
            float(t)
            for segs in (ref_segments, hyp_segments)
            for s, e, _ in segs
            for t in (s, e)
            if e > s
        }
    )
    if len(points) < 2:
        raise ValueError("Need at least one positive-duration speech segment")

    ref_spks = sorted({spk for _, _, spk in ref_segments})
    hyp_spks = sorted({spk for _, _, spk in hyp_segments})
    ref_idx = {s: i for i, s in enumerate(ref_spks)}
    hyp_idx = {s: i for i, s in enumerate(hyp_spks)}

    # Build exact overlap matrix between every ref speaker and hyp speaker
    k = max(len(ref_spks), len(hyp_spks), 1)
    overlap = np.zeros((k, k), dtype=np.float64)
    slices: list[tuple[float, set[str], set[str]]] = []
    for t0, t1 in zip(points[:-1], points[1:]):
        dt = t1 - t0
        if dt <= 1e-12:
            continue
        mid = 0.5 * (t0 + t1)
        r_act = {spk for s, e, spk in ref_segments if s <= mid < e}
        h_act = {spk for s, e, spk in hyp_segments if s <= mid < e}
        slices.append((dt, r_act, h_act))
        for rs in r_act:
            for hs in h_act:
                overlap[ref_idx[rs], hyp_idx[hs]] += dt

    # Maximize total overlap <=> minimize (-overlap)
    assign, _ = _hungarian_min_cost(-overlap)
    ref_to_hyp: dict[str, str] = {}
    for i, rs in enumerate(ref_spks):
        j = int(assign[i])
        if j < len(hyp_spks) and overlap[i, j] > 0.0:
            ref_to_hyp[rs] = hyp_spks[j]

    ref_speech_s = 0.0
    ms_s = 0.0
    fa_s = 0.0
    sc_s = 0.0
    for dt, r_act, h_act in slices:
        n_ref, n_hyp = len(r_act), len(h_act)
        ref_speech_s += n_ref * dt
        n_correct = sum(1 for rs in r_act if ref_to_hyp.get(rs) in h_act)
        ms_s += max(0, n_ref - n_hyp) * dt
        fa_s += max(0, n_hyp - n_ref) * dt
        sc_s += (min(n_ref, n_hyp) - n_correct) * dt

    if ref_speech_s <= 1e-12:
        raise ValueError("Total reference speech duration must be positive")
    der = (ms_s + fa_s + sc_s) / ref_speech_s
    return {
        "ref_speech_s": round(ref_speech_s, 9),
        "missed_speech_s": round(ms_s, 9),
        "false_alarm_s": round(fa_s, 9),
        "speaker_confusion_s": round(sc_s, 9),
        "MS": round(ms_s, 9),
        "FA": round(fa_s, 9),
        "SC": round(sc_s, 9),
        "DER": round(der, 9),
        "speaker_mapping": ref_to_hyp,
    }
