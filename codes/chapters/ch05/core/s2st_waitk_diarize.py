"""Chapter 5 pure-NumPy core for simultaneous speech translation & speaker intelligence.

Textbook Anchors:
- Ch 05 §5.3.2, Eq. (5-18)–(5-19): Wait-k policy schedule and AL_hyp / AL_ref / LAAL [Exact Algorithm]
- Ch 05 §5.3.3, Eq. (5-20): Singularity-free EMMA monotonic expected attention [Exact Algorithm]
- Ch 05 §5.4.1, Eq. (5-21)–(5-22): Cosine SV, AAM-Softmax (ArcFace) & EER/minDCF [Exact Algorithm]
- Ch 05 §5.4.2, Eq. (5-23): Exact factorial PIT BCE loss [Exact Algorithm]
- Ch 05 §5.4.3, Eq. (5-24)–(5-25): SOT chronological serialization, 3-term diarization DER, cpWER & tcpWER [Exact Algorithm]
"""
from __future__ import annotations

from itertools import permutations
import math
import numpy as np

from codes.chapters.ch05.core.ctc_rnnt_beam import sequence_edit_distance


# ---------------------------------------------------------------------------
# 1. Simultaneous Speech Translation: Wait-k, AL / LAAL & EMMA Attention
# ---------------------------------------------------------------------------

def wait_k_read_write_schedule(
    src_len: int,
    tgt_len: int,
    k: int,
    *,
    chunk_ms: float = 320.0,
) -> dict:
    """[Exact Algorithm] Deterministic Wait-k READ/WRITE policy schedule (Ma et al., STACL).

    Textbook anchor: Ch 05 §5.3.2, Eq. (5-18) (E05-12).
    Target token t in {1, ..., tgt_len} attends to source prefix g(t) = min(t + k - 1, src_len).
    """
    if src_len < 1 or tgt_len < 1 or k < 1:
        raise ValueError("src_len, tgt_len, and k must be >= 1")
    g_steps = [min(t + k - 1, src_len) for t in range(1, tgt_len + 1)]
    delays_ms = [float(g) * chunk_ms for g in g_steps]

    actions: list[str] = []
    read_so_far = 0
    for g in g_steps:
        while read_so_far < g:
            actions.append("READ")
            read_so_far += 1
        actions.append("WRITE")
    while read_so_far < src_len:
        actions.append("READ")
        read_so_far += 1

    return {
        "k": k,
        "g_steps": g_steps,
        "delays_ms": delays_ms,
        "actions": actions,
        "first_token_lag_ms": delays_ms[0],
    }


def compute_al_laal(
    delays: list[float] | np.ndarray,
    src_len: float,
    ref_len: int | None = None,
) -> dict[str, float | int]:
    """[Exact Algorithm] Compute exact AL_hyp, AL_ref, and Length-Adaptive Average Lagging (LAAL).

    Textbook anchor: Ch 05 §5.3.2, Eq. (5-19) (E05-13).
    References:
    - Ma et al. (2019, STACL): gamma_hyp = |y| / |X| (vulnerable to under-generation -> AL_hyp < 0).
    - SimulEval (2020): gamma_ref = |y*| / |X| (vulnerable to over-generation -> AL_ref < 0).
    - Papi et al. (2022, arXiv:2206.05807): LAAL uses gamma* = max(|y|, |y*|) / |X|,
      correcting the length bias. Early bursts can still yield a negative LAAL.
    """
    d = np.asarray(delays, dtype=np.float64)  # (|y|,) per-token emission delays d(t)
    if d.ndim != 1 or d.size < 1:
        raise ValueError("delays must be a non-empty 1D sequence")
    if not np.all(np.isfinite(d)) or np.any(d < 0) or np.any(np.diff(d) < 0):
        raise ValueError("emission delays must be finite, nonnegative and nondecreasing")
    if not math.isfinite(src_len) or src_len <= 0.0:
        raise ValueError("src_len must be finite and > 0")
    if ref_len is not None and (isinstance(ref_len, bool) or not isinstance(ref_len, (int, np.integer))):
        raise ValueError("ref_len must be an integer")
    tgt_len = int(d.size)
    y_star = tgt_len if ref_len is None else int(ref_len)
    if y_star < 1:
        raise ValueError("ref_len must be >= 1")

    # Cutoff tau(|X|): 1-based index of first target token emitted once all source is read
    tau = tgt_len
    for idx, val in enumerate(d, start=1):
        if val >= src_len - 1e-12:
            tau = idx
            break

    gamma_hyp = float(tgt_len) / float(src_len)
    gamma_ref = float(y_star) / float(src_len)
    gamma_laal = float(max(tgt_len, y_star)) / float(src_len)

    t_idx = np.arange(1, tau + 1, dtype=np.float64)
    d_slice = d[:tau]
    al_hyp = float(np.mean(d_slice - (t_idx - 1.0) / gamma_hyp))
    al_ref = float(np.mean(d_slice - (t_idx - 1.0) / gamma_ref))
    laal = float(np.mean(d_slice - (t_idx - 1.0) / gamma_laal))
    return {
        "tau": tau,
        "gamma_hyp": gamma_hyp,
        "gamma_ref": gamma_ref,
        "gamma_laal": gamma_laal,
        "al_hyp": al_hyp,
        "al_ref": al_ref,
        "laal": laal,
    }


def emma_monotonic_expected_alpha(p_stop: np.ndarray) -> dict[str, np.ndarray | float]:
    """[Exact Algorithm] Singularity-free MMA / EMMA expected monotonic attention distribution.

    Textbook anchor: Ch 05 §5.3.3, Eq. (5-20) (E05-14).
    Given Bernoulli write probabilities p_{i,j} in [0, 1] of shape (I, J),
    defines q_{i,j} = alpha_{i,j} / p_{i,j} to avoid 0/0 division when p_{i,j} == 0:
        q_{i,0} = alpha_{i-1,0}  (with alpha_{0,0} = 1 for i=0 init),
        q_{i,j} = (1 - p_{i,j-1}) * q_{i,j-1} + alpha_{i-1,j},
        alpha_{i,j} = p_{i,j} * q_{i,j}.
    """
    p = np.asarray(p_stop, dtype=np.float64)  # (I, J) stepwise write probabilities
    if p.ndim != 2 or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p_stop must be a 2D array with entries in [0, 1]")
    n_tgt, n_src = p.shape
    alpha = np.zeros((n_tgt, n_src), dtype=np.float64)  # (I, J) expected attention weights
    prev_alpha = np.zeros(n_src, dtype=np.float64)      # (J,) previous target step alpha_{i-1}
    prev_alpha[0] = 1.0

    for i in range(n_tgt):
        q_prev = 0.0
        for j in range(n_src):
            q_ij = prev_alpha[j] if j == 0 else ((1.0 - p[i, j - 1]) * q_prev + prev_alpha[j])
            alpha[i, j] = p[i, j] * q_ij
            q_prev = q_ij
        prev_alpha = alpha[i]

    row_sums = np.sum(alpha, axis=1)
    expected_pos = alpha @ np.arange(1, n_src + 1, dtype=np.float64) / np.maximum(row_sums, 1e-12)
    return {
        "alpha": alpha,
        "row_sums": row_sums,
        "expected_src_pos": expected_pos,
        "max_row_sum": float(np.max(row_sums)),
    }


# ---------------------------------------------------------------------------
# 2. Speaker Verification: Cosine Similarity, AAM-Softmax & EER / minDCF
# ---------------------------------------------------------------------------

def cosine_similarity(e1: np.ndarray, e2: np.ndarray) -> float:
    """[Exact Algorithm] Cosine similarity s(e1, e2) = (e1^T e2) / (||e1|| ||e2||) (Ch 05 §5.4.1)."""
    a = np.asarray(e1, dtype=np.float64).ravel()
    b = np.asarray(e2, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError("embeddings must be non-empty 1D vectors of equal length")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        raise ValueError("embeddings must have strictly positive L2 norm")
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def aam_softmax_loss(
    embeddings: np.ndarray,
    weights: np.ndarray,
    labels: list[int] | np.ndarray,
    *,
    scale: float = 30.0,
    margin: float = 0.2,
) -> dict[str, float | np.ndarray]:
    """[Exact Algorithm] Additive Angular Margin Softmax (ArcFace / AAM-Softmax, Deng et al. 1801.07698).

    Textbook anchor: Ch 05 §5.4.1, Eq. (5-21) (E05-15).
    embeddings: (N, D), weights: (C, D), labels: (N,) in [0, C-1].
    Replaces target logit s * cos(theta_y) with s * cos(theta_y + m).
    At margin=0.0, degenerates identically to scaled cosine Softmax.
    """
    e = np.asarray(embeddings, dtype=np.float64)  # (N, D)
    w = np.asarray(weights, dtype=np.float64)     # (C, D)
    y = np.asarray(labels, dtype=int)             # (N,)
    if e.ndim != 2 or w.ndim != 2 or e.shape[1] != w.shape[1]:
        raise ValueError("embeddings (N, D) and weights (C, D) must share width D")
    if y.shape != (e.shape[0],) or np.any(y < 0) or np.any(y >= w.shape[0]):
        raise ValueError("labels must have shape (N,) within [0, C-1]")
    if scale <= 0.0 or not math.isfinite(scale) or margin < 0.0 or not math.isfinite(margin) or margin >= math.pi:
        raise ValueError("require finite scale > 0 and 0 <= margin < pi")

    e_norm = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)  # (N, D) unit-sphere embeddings
    w_norm = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)  # (C, D) unit-sphere prototypes
    # Clip strictly inside (-1, 1) so arccos never hits NaN from floating-point overshoot
    cos_theta = np.clip(e_norm @ w_norm.T, -1.0 + 1e-12, 1.0 - 1e-12)         # (N, C)

    logits = scale * cos_theta.copy()
    row_idx = np.arange(e.shape[0])
    target_cos = cos_theta[row_idx, y]
    target_thetas = np.arccos(target_cos)
    # Standard ArcFace piecewise monotonic tail for theta_y + m > pi (Deng et al. 2019):
    # preserves strict monotonic decrease across the full [0, pi] angular domain.
    th = math.cos(math.pi - margin)
    mm = max(math.sin(math.pi - margin) * margin, 1.0 - math.cos(margin))
    margin_cos = np.where(target_cos >= th, np.cos(target_thetas + margin), target_cos - mm)
    logits[row_idx, y] = scale * margin_cos

    # Stable per-sample cross-entropy
    m_max = np.max(logits, axis=1, keepdims=True)
    log_z = m_max[:, 0] + np.log(np.sum(np.exp(logits - m_max), axis=1))
    per_sample_loss = log_z - logits[np.arange(e.shape[0]), y]

    return {
        "loss": float(np.mean(per_sample_loss)),
        "per_sample_loss": per_sample_loss,
        "logits": logits,
        "target_angles_rad": target_thetas,
    }


def compute_eer_and_mindcf(
    target_scores: list[float] | np.ndarray,
    nontarget_scores: list[float] | np.ndarray,
    *,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> dict[str, float]:
    """[Exact Algorithm] Equal Error Rate (EER) and Minimum Detection Cost Function (minDCF).

    Textbook anchor: Ch 05 §5.4.1, Eq. (5-22) (E05-15).
    Decision rule: accept iff score >= threshold.
    - P_fa(theta) = fraction of non-target scores >= theta.
    - P_fr(theta) = fraction of target scores < theta.
    """
    pos = np.asarray(target_scores, dtype=np.float64).ravel()
    neg = np.asarray(nontarget_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        raise ValueError("target_scores and nontarget_scores must both be non-empty")

    unique_vals = np.unique(np.concatenate([pos, neg]))
    # Include sentinel thresholds below min and above max
    thresholds = np.concatenate(([unique_vals[0] - 1.0], unique_vals, [unique_vals[-1] + 1.0]))

    p_fa = np.array([float(np.mean(neg >= th)) for th in thresholds], dtype=np.float64)
    p_fr = np.array([float(np.mean(pos < th)) for th in thresholds], dtype=np.float64)

    # Exact EER via linear interpolation where diff = p_fr - p_fa crosses 0
    diff = p_fr - p_fa
    eer = 1.0
    eer_thresh = float(thresholds[0])
    for idx in range(len(thresholds) - 1):
        if abs(diff[idx]) <= 1e-15:
            eer = float(0.5 * (p_fa[idx] + p_fr[idx]))
            eer_thresh = float(thresholds[idx])
            break
        if diff[idx] < 0.0 and diff[idx + 1] >= 0.0:
            denom = (p_fr[idx + 1] - p_fr[idx]) - (p_fa[idx + 1] - p_fa[idx])
            frac = (-diff[idx] / denom) if abs(denom) > 1e-15 else 0.5
            eer = float(p_fa[idx] + frac * (p_fa[idx + 1] - p_fa[idx]))
            eer_thresh = float(thresholds[idx] + frac * (thresholds[idx + 1] - thresholds[idx]))
            break

    dcf = c_miss * p_target * p_fr + c_fa * (1.0 - p_target) * p_fa
    best_i = int(np.argmin(dcf))
    c_default = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return {
        "eer": float(np.clip(eer, 0.0, 1.0)),
        "eer_threshold": eer_thresh,
        "mindcf": float(dcf[best_i]),
        "norm_mindcf": float(dcf[best_i] / max(c_default, 1e-12)),
        "mindcf_threshold": float(thresholds[best_i]),
    }


# ---------------------------------------------------------------------------
# 3. Multi-Speaker PIT, Diarization DER, SOT, cpWER & tcpWER
# ---------------------------------------------------------------------------

def pit_binary_cross_entropy(
    preds: np.ndarray,
    targets: np.ndarray,
    *,
    eps: float = 1e-7,
) -> dict:
    """[Exact Algorithm] Permutation Invariant Training (PIT) BCE loss over all S! permutations.

    Textbook anchor: Ch 05 §5.4.2, Eq. (5-23) (E05-16).
    preds, targets: shape (T, S), with preds in (0, 1) and targets in {0, 1}.
    Also returns naive fixed-order BCE loss to contrast permutation collapse.
    """
    p = np.clip(np.asarray(preds, dtype=np.float64), eps, 1.0 - eps)  # (T, S) clamped away from {0, 1}
    y = np.asarray(targets, dtype=np.float64)                         # (T, S) binary ground truth
    if p.ndim != 2 or p.shape != y.shape:
        raise ValueError("preds and targets must be 2D arrays of identical shape (T, S)")
    _, n_spk = p.shape
    if n_spk > 6:
        raise ValueError("Exact factorial PIT helper supports S <= 6")

    def _bce(p_mat: np.ndarray, y_mat: np.ndarray) -> float:
        return float(-np.mean(y_mat * np.log(p_mat) + (1.0 - y_mat) * np.log(1.0 - p_mat)))

    fixed_loss = _bce(p, y)
    best_loss = float("inf")
    best_perm = tuple(range(n_spk))
    for perm in permutations(range(n_spk)):
        loss_val = _bce(p[:, list(perm)], y)
        if loss_val < best_loss:
            best_loss = loss_val
            best_perm = perm

    return {
        "pit_loss": best_loss,
        "fixed_order_loss": fixed_loss,
        "best_permutation": list(best_perm),
        "loss_gap": fixed_loss - best_loss,
    }


def compute_der(
    ref_active: np.ndarray,
    hyp_active: np.ndarray,
    *,
    frame_sec: float = 0.01,
) -> dict[str, float | list[int]]:
    """[Exact Algorithm] Diarization Error Rate (DER) with optimal 1-to-1 speaker mapping.

    Textbook anchor: Ch 05 §5.4.3, Eq. (5-25) (E05-17).
    ref_active: (T, S_ref) binary activity matrix.
    hyp_active: (T, S_hyp) binary activity matrix.
    DER = (Missed + FalseAlarm + SpeakerConfusion) / TotalRefSpeech.
    """
    r = (np.asarray(ref_active) > 0).astype(int)  # (T, S_ref)
    h = (np.asarray(hyp_active) > 0).astype(int)  # (T, S_hyp)
    if r.ndim != 2 or h.ndim != 2 or r.shape[0] != h.shape[0]:
        raise ValueError("ref_active and hyp_active must be 2D with matching frame count T")
    t_len, s_ref = r.shape
    s_hyp = h.shape[1]
    s_max = max(s_ref, s_hyp)
    if s_max > 6:
        raise ValueError("Exact 1-to-1 mapping supports <= 6 speakers")

    r_pad = np.zeros((t_len, s_max), dtype=int)
    h_pad = np.zeros((t_len, s_max), dtype=int)
    r_pad[:, :s_ref] = r
    h_pad[:, :s_hyp] = h

    # Optimal 1-to-1 mapping maximizing frame-level matched active speaker count
    best_matches = -1
    best_perm = tuple(range(s_max))
    for perm in permutations(range(s_max)):
        matched = int(np.sum(r_pad & h_pad[:, list(perm)]))
        if matched > best_matches:
            best_matches = matched
            best_perm = perm

    h_mapped = h_pad[:, list(best_perm)]
    n_ref_t = np.sum(r_pad, axis=1)
    n_hyp_t = np.sum(h_mapped, axis=1)
    n_correct_t = np.sum(r_pad & h_mapped, axis=1)

    missed_frames = int(np.sum(np.maximum(n_ref_t - n_hyp_t, 0)))
    fa_frames = int(np.sum(np.maximum(n_hyp_t - n_ref_t, 0)))
    conf_frames = int(np.sum(np.minimum(n_ref_t, n_hyp_t) - n_correct_t))
    total_ref_frames = int(np.sum(n_ref_t))
    if total_ref_frames == 0:
        raise ValueError("Reference contains zero active speech frames")

    der = float(missed_frames + fa_frames + conf_frames) / float(total_ref_frames)
    return {
        "der": der,
        "missed_rate": float(missed_frames) / float(total_ref_frames),
        "false_alarm_rate": float(fa_frames) / float(total_ref_frames),
        "confusion_rate": float(conf_frames) / float(total_ref_frames),
        "missed_sec": missed_frames * frame_sec,
        "false_alarm_sec": fa_frames * frame_sec,
        "confusion_sec": conf_frames * frame_sec,
        "total_ref_sec": total_ref_frames * frame_sec,
        "best_mapping": list(best_perm[:s_ref]),
    }


def format_sot_sequence(
    utterances: list[tuple[float, str, list[str]]],
    *,
    sc_token: str = "<sc>",
    eos_token: str = "<eos>",
) -> list[str]:
    """[Exact Algorithm] Serialized Output Training (SOT, Kanda et al. arXiv:2003.12687) chronological serialization.

    Textbook anchor: Ch 05 §5.4.3, Eq. (5-24) (E05-18).
    utterances: list of (start_time_s, speaker_id, word_list).
    Orders utterances by start_time_s and joins with <sc> delimiter + <eos>.
    """
    ordered = sorted(utterances, key=lambda x: x[0])
    seq: list[str] = []
    for idx, (_, _, words) in enumerate(ordered):
        if idx > 0:
            seq.append(sc_token)
        seq.extend(words)
    seq.append(eos_token)
    return seq


def compute_cpwer(
    ref_by_spk: dict[str, list[str]],
    hyp_by_spk: dict[str, list[str]],
) -> dict[str, float | int | list[tuple[str, str]]]:
    """[Exact Algorithm] Concatenated minimum-permutation WER (cpWER, MeetEval arXiv:2307.11394; Ch 05 §5.4.3, E05-18)."""
    ref_keys = sorted(ref_by_spk.keys())
    hyp_keys = sorted(hyp_by_spk.keys())
    s_max = max(len(ref_keys), len(hyp_keys))
    if s_max == 0:
        return {"cpwer": 0.0, "edits": 0, "n_ref": 0, "mapping": []}

    r_list = [ref_by_spk[k] for k in ref_keys] + [[] for _ in range(s_max - len(ref_keys))]
    h_list = [hyp_by_spk[k] for k in hyp_keys] + [[] for _ in range(s_max - len(hyp_keys))]
    r_names = ref_keys + [f"<empty_ref_{i}>" for i in range(s_max - len(ref_keys))]
    h_names = hyp_keys + [f"<empty_hyp_{i}>" for i in range(s_max - len(hyp_keys))]

    total_ref = sum(len(ws) for ws in r_list)
    if total_ref == 0:
        raise ValueError("Reference has zero words")

    best_edits = 10**9
    best_perm = tuple(range(s_max))
    for perm in permutations(range(s_max)):
        edits = sum(
            int(sequence_edit_distance(r_list[i], h_list[perm[i]])["edits"])
            for i in range(s_max)
        )
        if edits < best_edits:
            best_edits = edits
            best_perm = perm

    mapping = [(r_names[i], h_names[best_perm[i]]) for i in range(s_max)]
    return {
        "cpwer": float(best_edits) / float(total_ref),
        "edits": best_edits,
        "n_ref": total_ref,
        "mapping": mapping,
    }


def _time_constrained_edit_distance(
    ref_timed: list[tuple[str, float]],
    hyp_timed: list[tuple[str, float]],
    collar_s: float,
) -> int:
    """[Exact Algorithm] Levenshtein DP with infinite match/sub cost when |t_ref - t_hyp| > collar_s (Eq. 5-25)."""
    n = len(ref_timed)
    m = len(hyp_timed)
    inf = 10**9
    dp = np.full((n + 1, m + 1), inf, dtype=int)  # (N+1, M+1) time-constrained edit table
    for i in range(n + 1):
        dp[i, 0] = i
    for j in range(m + 1):
        dp[0, j] = j

    for i in range(1, n + 1):
        rw, rt = ref_timed[i - 1]
        for j in range(1, m + 1):
            hw, ht = hyp_timed[j - 1]
            cost_del = dp[i - 1, j] + 1
            cost_ins = dp[i, j - 1] + 1
            # Forbid diagonal alignment outside the temporal collar so far-apart identical words cannot match
            if abs(rt - ht) <= collar_s + 1e-12:
                cost_sub = dp[i - 1, j - 1] + (0 if rw == hw else 1)
            else:
                cost_sub = inf
            dp[i, j] = min(cost_sub, cost_del, cost_ins)
    return int(dp[n, m])


def compute_tcpwer(
    ref_timed_by_spk: dict[str, list[tuple[str, float]]],
    hyp_timed_by_spk: dict[str, list[tuple[str, float]]],
    *,
    collar_s: float = 5.0,
) -> dict[str, float | int]:
    """[Exact Algorithm] Time-constrained minimum-permutation WER (tcpWER, MeetEval arXiv:2307.11394).

    Textbook anchor: Ch 05 §5.4.3, Eq. (5-25) (E05-18).
    Eliminates cpWER's loophole of matching identical words uttered far apart in time.
    """
    ref_keys = sorted(ref_timed_by_spk.keys())
    hyp_keys = sorted(hyp_timed_by_spk.keys())
    s_max = max(len(ref_keys), len(hyp_keys))
    r_list = [ref_timed_by_spk[k] for k in ref_keys] + [[] for _ in range(s_max - len(ref_keys))]
    h_list = [hyp_timed_by_spk[k] for k in hyp_keys] + [[] for _ in range(s_max - len(hyp_keys))]
    total_ref = sum(len(ws) for ws in r_list)
    if total_ref == 0:
        raise ValueError("Reference has zero words")

    best_edits = 10**9
    for perm in permutations(range(s_max)):
        edits = sum(
            _time_constrained_edit_distance(r_list[i], h_list[perm[i]], collar_s=collar_s)
            for i in range(s_max)
        )
        if edits < best_edits:
            best_edits = edits

    return {
        "tcpwer": float(best_edits) / float(total_ref),
        "edits": best_edits,
        "n_ref": total_ref,
        "collar_s": collar_s,
    }
