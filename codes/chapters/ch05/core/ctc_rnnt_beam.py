"""Chapter 5 pure-NumPy core for ASR decoding, streaming stabilization, and ITN.

Textbook Anchors:
- Ch 05 §5.1.1, Eq. (5-1)–(5-2): CTC collapse, greedy decode, and prefix beam search [Exact Algorithm]
- Ch 05 §5.1.2, Eq. (5-3)–(5-5): 2D (t, u) RNN-T forward lattice DP & brute-force verifier [Exact Algorithm]
- Ch 05 §5.1.3, Eq. (5-6)–(5-7): TDT factorized token-duration forward DP [Exact Algorithm] & skip counter [Mechanistic Toy]
- Ch 05 §5.2.1, Eq. (5-11): 3-rule streaming endpointing detector [Exact Algorithm]
- Ch 05 §5.2.2, Eq. (5-12): HotwordTrie shallow-fusion rollback & TCPGen pointer interpolation [Exact Algorithm]
- Ch 05 §5.2.3, Eq. (5-13)–(5-14): AUDIORATIO/AUDIOENTROPY probes & Hallucination Space Projection [Exact Algorithm]
- Ch 05 §5.2.4, Eq. (5-15): Streaming LCP stabilizer, CJK stutter sanitizer [Exact Algorithm] & ITN audit [Mechanistic Toy]

Reuses ch00.core.math_foundations.ctc_forward_logprob and stable_softmax.
"""
from __future__ import annotations

from collections import Counter, deque
from itertools import combinations
import math
import re
import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    ctc_forward_logprob,
    stable_softmax,
)

NEG_INF = -1e30


def _logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF / 2.0:
        return b
    if b <= NEG_INF / 2.0:
        return a
    m = a if a >= b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _logaddexp_many(vals: list[float]) -> float:
    valid = [v for v in vals if v > NEG_INF / 2.0]
    if not valid:
        return NEG_INF
    m = max(valid)
    return m + math.log(sum(math.exp(v - m) for v in valid))


# ---------------------------------------------------------------------------
# 1. Exact WER / CER Edit Distance & Text Normalization Audit
# ---------------------------------------------------------------------------

def sequence_edit_distance(ref: list[str], hyp: list[str]) -> dict[str, float | int]:
    """[Exact Algorithm] Wagner-Fischer Levenshtein alignment returning (N_S, N_D, N_I, N, err_rate).

    Textbook anchor: Ch 05 §5.5.2 (E05-01).
    Tie-breaking prioritizes exact match -> substitution -> deletion -> insertion
    for deterministic error attribution.
    """
    n = len(ref)
    m = len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=int)   # (N+1, M+1) minimum edit costs
    ops = np.zeros((n + 1, m + 1), dtype=int)  # (N+1, M+1) backpointers: 0=eq, 1=sub, 2=del, 3=ins
    for i in range(1, n + 1):
        dp[i, 0] = i
        ops[i, 0] = 2
    for j in range(1, m + 1):
        dp[0, j] = j
        ops[0, j] = 3

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost_sub = dp[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
            cost_del = dp[i - 1, j] + 1
            cost_ins = dp[i, j - 1] + 1
            best = min(cost_sub, cost_del, cost_ins)
            dp[i, j] = best
            if best == cost_sub:
                ops[i, j] = 0 if ref[i - 1] == hyp[j - 1] else 1
            elif best == cost_del:
                ops[i, j] = 2
            else:
                ops[i, j] = 3

    n_sub = n_del = n_ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = int(ops[i, j])
        if op == 0:
            i -= 1
            j -= 1
        elif op == 1:
            n_sub += 1
            i -= 1
            j -= 1
        elif op == 2:
            n_del += 1
            i -= 1
        else:
            n_ins += 1
            j -= 1

    err_rate = float(dp[n, m]) / float(n) if n > 0 else (0.0 if m == 0 else float("inf"))
    return {
        "n_sub": n_sub,
        "n_del": n_del,
        "n_ins": n_ins,
        "n_ref": n,
        "edits": int(dp[n, m]),
        "error_rate": err_rate,
    }


def compute_wer(ref_text: str, hyp_text: str, *, normalize: bool = False) -> dict[str, float | int]:
    """[Exact Algorithm] Compute Word Error Rate WER = (N_S + N_D + N_I) / N (Ch 05 §5.5.2, E05-01)."""
    def _norm(s: str) -> list[str]:
        if normalize:
            s = s.lower()
            s = re.sub(r"[^\w\s']", " ", s)
            s = re.sub(r"\b(?:uh|um)\b", " ", s)
        return [tok for tok in s.strip().split() if tok]

    res = sequence_edit_distance(_norm(ref_text), _norm(hyp_text))
    res["wer"] = res["error_rate"]
    return res


def compute_cer(ref_text: str, hyp_text: str, *, strip_spaces_and_punct: bool = True) -> dict[str, float | int]:
    """[Exact Algorithm] Compute Character Error Rate CER = (N_S + N_D + N_I) / N (Ch 05 §5.5.2, E05-01)."""
    def _chars(s: str) -> list[str]:
        if strip_spaces_and_punct:
            s = re.sub(r"[\s，。！？、；：“”‘’（）,.!?;:\"'()-]", "", s)
        return list(s)

    res = sequence_edit_distance(_chars(ref_text), _chars(hyp_text))
    res["cer"] = res["error_rate"]
    return res


# ---------------------------------------------------------------------------
# 2. CTC Collapse, Greedy Decode, Prefix Beam Search & Ch00 Cross-Check
# ---------------------------------------------------------------------------

def ctc_collapse(path: list[int], blank: int = 0) -> list[int]:
    """[Exact Algorithm] CTC collapsing map B(pi): merge consecutive repeats, then drop blanks (Ch 05 §5.1.1, Eq. 5-1)."""
    collapsed: list[int] = []
    prev = None
    for tok in path:
        if tok != prev:
            if tok != blank:
                collapsed.append(int(tok))
            prev = tok
    return collapsed


def ctc_greedy_decode(log_probs: np.ndarray, blank: int = 0) -> dict:
    """[Exact Algorithm] Framewise argmax CTC decoding vs. exact marginal probability (Ch 05 §5.1.1, Eq. 5-1)."""
    lp = np.asarray(log_probs, dtype=np.float64)  # (T, V) frame-level log-probabilities
    if lp.ndim != 2:
        raise ValueError("log_probs must have shape (T, V)")
    best_path = np.argmax(lp, axis=-1).tolist()
    best_path_logprob = float(np.sum(lp[np.arange(lp.shape[0]), best_path]))
    tokens = ctc_collapse(best_path, blank=blank)
    marginal_logprob = float(ctc_forward_logprob(lp, tokens, blank=blank))
    return {
        "raw_path": best_path,
        "tokens": tokens,
        "best_path_logprob": best_path_logprob,
        "best_path_prob": math.exp(best_path_logprob),
        "marginal_logprob": marginal_logprob,
        "marginal_prob": math.exp(marginal_logprob),
    }


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    beam_width: int = 5,
    blank: int = 0,
    hotword_trie: HotwordTrie | None = None,
    hotword_bonus: float = 0.0,
) -> list[dict]:
    """[Exact Algorithm] Log-space CTC Prefix Beam Search with hotword shallow fusion.

    Textbook anchor: Ch 05 §5.1.1, Eq. (5-2) & §5.2.2 (E05-02, E05-07).
    Maintains (log_p_blank, log_p_nonblank) per candidate prefix so colliding
    alignments merge in log-space before beam pruning and repeated identical
    tokens only split when separated by a blank.
    """
    lp = np.asarray(log_probs, dtype=np.float64)  # (T, V) log P(k | h_t)
    if lp.ndim != 2:
        raise ValueError("log_probs must have shape (T, V)")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    t_len, vocab_size = lp.shape

    # prefix -> (log_p_blank, log_p_nonblank, hw_bonus_accum)
    beams: dict[tuple[int, ...], tuple[float, float, float]] = {(): (0.0, NEG_INF, 0.0)}

    for t in range(t_len):
        next_beams: dict[tuple[int, ...], tuple[float, float, float]] = {}

        def _update(pref: tuple[int, ...], add_b: float, add_nb: float, bonus: float) -> None:
            if pref not in next_beams:
                next_beams[pref] = (add_b, add_nb, bonus)
            else:
                pb, pnb, prev_bonus = next_beams[pref]
                next_beams[pref] = (
                    _logaddexp(pb, add_b),
                    _logaddexp(pnb, add_nb),
                    max(prev_bonus, bonus),
                )

        for prefix, (pb, pnb, hw_acc) in beams.items():
            p_tot = _logaddexp(pb, pnb)
            # 1. Emit blank -> stays on same prefix
            _update(prefix, p_tot + float(lp[t, blank]), NEG_INF, hw_acc)

            # 2. Emit non-blank token k
            for k in range(vocab_size):
                if k == blank:
                    continue
                log_pk = float(lp[t, k])
                new_prefix = prefix + (k,)
                # Compute incremental shallow-fusion hotword score (with partial rollback)
                delta_hw = 0.0
                if hotword_trie is not None and hotword_bonus != 0.0:
                    delta_hw = hotword_trie.transition_delta(prefix, k, hotword_bonus)

                if prefix and prefix[-1] == k:
                    # Extending same token without intervening blank keeps prefix unchanged
                    _update(prefix, NEG_INF, pnb + log_pk, hw_acc)
                    # Extending same token AFTER a blank creates repeated token new_prefix
                    _update(new_prefix, NEG_INF, pb + log_pk, hw_acc + delta_hw)
                else:
                    _update(new_prefix, NEG_INF, p_tot + log_pk, hw_acc + delta_hw)

        # Rank by acoustic marginal log-prob + exact hotword trie score
        def _rank_key(kv):
            pref, (pb, pnb, _) = kv
            hw = hotword_trie.prefix_score(pref, hotword_bonus) if (hotword_trie is not None and hotword_bonus != 0.0) else 0.0
            return _logaddexp(pb, pnb) + hw

        ranked = sorted(next_beams.items(), key=_rank_key, reverse=True)
        beams = dict(ranked[:beam_width])

    results = []
    for prefix, (pb, pnb, hw_acc) in beams.items():
        ac_lp = _logaddexp(pb, pnb)
        # Apply end-of-utterance rollback if stuck on an incomplete hotword trie prefix
        final_hw = hw_acc
        if hotword_trie is not None and hotword_bonus != 0.0:
            final_hw = hotword_trie.final_score(prefix, hotword_bonus)
        results.append({
            "tokens": list(prefix),
            "acoustic_logprob": ac_lp,
            "acoustic_prob": math.exp(ac_lp),
            "hotword_bonus": final_hw,
            "total_score": ac_lp + final_hw,
        })
    results.sort(key=lambda r: r["total_score"], reverse=True)
    return results


def verify_ctc_against_ch00(log_probs: np.ndarray, targets: list[int], blank: int = 0) -> dict[str, float]:
    """Cross-verify CTC prefix beam exact marginal (infinite beam) against ch00.ctc_forward_logprob."""
    lp = np.asarray(log_probs, dtype=np.float64)
    ch00_lp = float(ctc_forward_logprob(lp, targets, blank=blank))
    max_beams = lp.shape[1] ** lp.shape[0]
    beam_res = ctc_prefix_beam_search(lp, beam_width=max(16, max_beams), blank=blank)
    matched = [r for r in beam_res if r["tokens"] == list(targets)]
    beam_lp = float(matched[0]["acoustic_logprob"]) if matched else NEG_INF
    return {
        "ch00_logprob": ch00_lp,
        "beam_logprob": beam_lp,
        "abs_err": abs(ch00_lp - beam_lp),
    }


# ---------------------------------------------------------------------------
# 3. 2D (t, u) RNN-T Forward Lattice DP, Brute-Force Verifier & Greedy Decode
# ---------------------------------------------------------------------------

def rnnt_forward_logprob(
    log_probs: np.ndarray,
    targets: list[int],
    blank: int = 0,
    *,
    return_alpha: bool = False,
) -> float | tuple[float, np.ndarray]:
    """[Exact Algorithm] 2D (t, u) RNN-T forward lattice DP in log space (Graves, 2012).

    Textbook anchor: Ch 05 §5.1.2, Eq. (5-3)–(5-5) (E05-03).
    Unlike 1D CTC, vertical label transitions do not consume acoustic frames, so
    U > T target sequences remain strictly feasible.

    Parameters
    ----------
    log_probs : ndarray of shape (T, U + 1, V)
        log P(k | t, u) for frame t in [0, T-1], emitted label count u in [0, U],
        and vocabulary token k in [0, V-1].
    targets : list[int] of length U
        Target non-blank token IDs (y_1, ..., y_U).
    blank : int
        Index of blank symbol in [0, V-1].
    """
    lp = np.asarray(log_probs, dtype=np.float64)  # (T, U+1, V) joint log-probabilities
    if lp.ndim != 3:
        raise ValueError("log_probs must have shape (T, U + 1, V)")
    t_len, u_plus_1, vocab_size = lp.shape
    u_len = len(targets)
    if u_plus_1 != u_len + 1:
        raise ValueError(f"Expected axis-1 length U+1={u_len + 1}, got {u_plus_1}")
    if any(tok == blank or not (0 <= tok < vocab_size) for tok in targets):
        raise ValueError("targets must be valid non-blank token indices")

    alpha = np.full((t_len, u_len + 1), NEG_INF, dtype=np.float64)  # (T, U+1) forward log-masses
    alpha[0, 0] = 0.0

    for t in range(t_len):
        for u in range(u_len + 1):
            if t == 0 and u == 0:
                continue
            cands: list[float] = []
            if t > 0:
                # Horizontal blank move: (t-1, u) -> (t, u) consumes one acoustic frame
                cands.append(float(alpha[t - 1, u]) + float(lp[t - 1, u, blank]))
            if u > 0:
                # Vertical label move: (t, u-1) -> (t, u) emits y_u without advancing t
                cands.append(float(alpha[t, u - 1]) + float(lp[t, u - 1, targets[u - 1]]))
            alpha[t, u] = _logaddexp_many(cands)

    # Final blank at top-right corner (T-1, U) terminates the utterance (Eq. 5-4)
    total_lp = float(alpha[t_len - 1, u_len]) + float(lp[t_len - 1, u_len, blank])
    if return_alpha:
        return total_lp, alpha
    return total_lp


def rnnt_brute_force_logprob(
    log_probs: np.ndarray,
    targets: list[int],
    blank: int = 0,
) -> dict:
    """Exact exhaustive enumeration over all C(T + U - 1, U) monotonic RNN-T paths.

    Intended for small toy lattices (e.g. T <= 6, U <= 5) to verify 2D DP independently.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    t_len = lp.shape[0]
    u_len = len(targets)
    n_moves = (t_len - 1) + u_len
    path_logprobs: list[float] = []
    # Choose which u_len moves out of n_moves are vertical label emissions
    for v_positions in combinations(range(n_moves), u_len):
        v_set = set(v_positions)
        t = 0
        u = 0
        acc = 0.0
        for step in range(n_moves):
            if step in v_set:
                acc += float(lp[t, u, targets[u]])
                u += 1
            else:
                acc += float(lp[t, u, blank])
                t += 1
        # Final terminating blank at (T - 1, U)
        acc += float(lp[t_len - 1, u_len, blank])
        path_logprobs.append(acc)

    total_lp = _logaddexp_many(path_logprobs)
    return {
        "n_paths": len(path_logprobs),
        "expected_comb": math.comb(t_len + u_len - 1, u_len),
        "total_logprob": total_lp,
        "total_prob": math.exp(total_lp),
    }


def rnnt_greedy_decode(
    joint_logprob_fn,
    n_frames: int,
    blank: int = 0,
    max_symbols_per_step: int = 5,
) -> dict:
    """Greedy streaming RNN-T decoding with per-frame vertical emission cap."""
    tokens: list[int] = []
    timestamps: list[tuple[int, int]] = []
    n_joint_evals = 0
    for t in range(n_frames):
        emitted_this_frame = 0
        while emitted_this_frame < max_symbols_per_step:
            lp = np.asarray(joint_logprob_fn(t, tuple(tokens)), dtype=np.float64)
            n_joint_evals += 1
            k = int(np.argmax(lp))
            if k == blank:
                break
            tokens.append(k)
            timestamps.append((k, t))
            emitted_this_frame += 1
    return {
        "tokens": tokens,
        "timestamps": timestamps,
        "n_joint_evals": n_joint_evals,
    }


# ---------------------------------------------------------------------------
# 4. Token-and-Duration Transducer (TDT) Forward DP & Duration-Skip Counter
# ---------------------------------------------------------------------------

def _tdt_frame_count(value: int, field: str, *, allow_zero: bool = False) -> int:
    """Keep frame arithmetic integral and avoid fixed-width overflow in t + d."""
    if (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
            or value < (0 if allow_zero else 1)):
        domain = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be a {domain} integer")
    return int(value)


def tdt_forward_logprob(
    tok_log_probs: np.ndarray,
    dur_log_probs: np.ndarray,
    targets: list[int],
    durations: list[int],
    blank: int = 0,
    blank_dur_log_probs: np.ndarray | None = None,
) -> float:
    """[Exact Algorithm] 2D (t, u) TDT forward lattice DP (Xu et al., arXiv:2304.06795).

    Textbook anchor: Ch 05 §5.1.3, Eq. (5-6)–(5-7) (E05-04).
    Factorized joint output: P(v, d | t, u) = P_tok(v | t, u) * P_dur(d | t, u).
    - Blank emissions require d >= 1 (advancing t -> t + d, u unchanged) to forbid
      infinite zero-duration blank self-loops.
    - Non-blank emissions allow d >= 0 (advancing t -> t + d, u -> u + 1);
      reaching terminal frame T is valid once the last target token u = U is emitted.
    When durations == [0, 1] with blank forced to d=1 and non-blank forced to d=0,
    this degenerates identically to standard RNN-T.
    """
    tlp = np.asarray(tok_log_probs, dtype=np.float64)  # (T, U+1, V) token log-probs
    dlp = np.asarray(dur_log_probs, dtype=np.float64)  # (T, U+1, |D|) duration log-probs
    t_len, u_plus_1, _ = tlp.shape
    u_len = len(targets)
    if u_plus_1 != u_len + 1:
        raise ValueError("tok_log_probs axis-1 must equal len(targets) + 1")
    if dlp.shape != (t_len, u_len + 1, len(durations)):
        raise ValueError("dur_log_probs must have shape (T, U + 1, len(durations))")

    # Reject backwards jumps before NumPy can wrap a negative index onto the terminal row.
    durations = [_tdt_frame_count(d, "duration", allow_zero=True) for d in durations]
    pos_d_indices = [idx for idx, d_val in enumerate(durations) if d_val >= 1]
    if not pos_d_indices:
        raise ValueError("durations must include at least one positive skip d >= 1")

    if blank_dur_log_probs is not None:
        bdlp = np.asarray(blank_dur_log_probs, dtype=np.float64)
        if bdlp.shape != dlp.shape:
            raise ValueError("blank_dur_log_probs must match dur_log_probs shape")
    else:
        # Renormalize dur_log_probs over positive durations d >= 1 for blanks;
        # leave cells where all positive durations are impossible (<= NEG_INF/2 or -inf) as NEG_INF.
        bdlp = np.full_like(dlp, NEG_INF)
        pos_slice = dlp[:, :, pos_d_indices]
        valid = np.isfinite(pos_slice) & (pos_slice > NEG_INF / 2.0)
        has_valid = np.any(valid, axis=-1, keepdims=True)
        safe_pos = np.where(valid, pos_slice, -np.inf)
        m = np.where(has_valid, np.max(safe_pos, axis=-1, keepdims=True), 0.0)
        diff = np.where(valid, pos_slice, 0.0) - m
        sum_exp = np.sum(
            np.where(valid, np.exp(np.where(valid, diff, 0.0)), 0.0),
            axis=-1,
            keepdims=True,
        )
        log_z = np.where(has_valid, np.log(np.maximum(sum_exp, 1e-300)), 0.0)
        bdlp[:, :, pos_d_indices] = np.where(valid, diff - log_z, NEG_INF)

    # alpha[t, u] of shape (T+1, U+1), where t == T is the absorbing terminal frame
    alpha = np.full((t_len + 1, u_len + 1), NEG_INF, dtype=np.float64)  # (T+1, U+1)
    alpha[0, 0] = 0.0

    for t in range(t_len):
        for u in range(u_len + 1):
            base = float(alpha[t, u])
            if base <= NEG_INF / 2.0:
                continue
            # 1. Blank transition: d >= 1, advancing t -> t + d
            b_lp = float(tlp[t, u, blank])
            for d_idx in pos_d_indices:
                d_val = durations[d_idx]
                t_next = t + d_val
                if t_next <= t_len and float(bdlp[t, u, d_idx]) > NEG_INF / 2.0:
                    score = base + b_lp + float(bdlp[t, u, d_idx])
                    alpha[t_next, u] = _logaddexp(float(alpha[t_next, u]), score)

            # 2. Non-blank transition: d >= 0, advancing (t, u) -> (t + d, u + 1)
            if u < u_len:
                y_lp = float(tlp[t, u, targets[u]])
                for d_idx, d_val in enumerate(durations):
                    t_next = t + d_val
                    # Stay within [0, T-1], or hit terminal (T, U) on final token with d >= 1
                    valid_land = (t_next < t_len) or (t_next == t_len and u + 1 == u_len and d_val >= 1)
                    if valid_land and float(dlp[t, u, d_idx]) > NEG_INF / 2.0:
                        score = base + y_lp + float(dlp[t, u, d_idx])
                        alpha[t_next, u + 1] = _logaddexp(float(alpha[t_next, u + 1]), score)

    return float(alpha[t_len, u_len])


def tdt_greedy_decode_stats(
    frame_events: list[tuple[int, int] | tuple[int, int, int]],
    n_frames: int,
    max_dur: int = 4,
    blank: int = 0,
) -> dict:
    """[Mechanistic Toy] Compare joint-network evaluations of RNN-T vs. TDT duration skipping.

    Textbook anchor: Ch 05 §5.1.3, Eq. (5-6)–(5-7) (E05-04).
    frame_events: sorted list of (token_id, onset_frame, span_frames) or (token_id, span_frames)
    modeled as ground-truth acoustic spans covering n_frames.
    """
    # The speed ratios need a nonempty input. Both branches must advance by at least one frame.
    n_frames = _tdt_frame_count(n_frames, "n_frames")
    max_dur = _tdt_frame_count(max_dur, "max_dur")
    # Build frame-by-frame ground truth map: each token occurs at onset and spans `dur` frames
    spans: list[tuple[int, int, int]] = []  # (tok, start, end_excl)
    cursor = 0
    for item in frame_events:
        if len(item) == 3:
            tok, start, dur = item
        else:
            tok, dur = item
            start = cursor
        end = min(start + dur, n_frames)
        if tok != blank and start < end:
            spans.append((int(tok), int(start), int(end)))
        cursor = end

    # Standard RNN-T: evaluates blank at every frame (T evals) + 1 eval per emitted token (U evals)
    rnnt_evals = n_frames + len(spans)

    # TDT greedy decoding with frame skipping up to max_dur per step
    span_by_start = {s: (tok, end) for tok, s, end in spans}
    span_intervals = sorted(spans, key=lambda x: x[1])

    def _next_onset_after(t_pos: int) -> int:
        for _, s, _ in span_intervals:
            if s > t_pos:
                return s
        return n_frames

    t = 0
    tdt_evals = 0
    tdt_tokens: list[tuple[int, int, int]] = []
    while t < n_frames:
        tdt_evals += 1
        if t in span_by_start:
            tok, end = span_by_start[t]
            skip = min(max_dur, max(1, end - t))
            tdt_tokens.append((tok, t, min(t + skip, n_frames)))
            t += skip
        else:
            # Blank skip up to next token onset or max_dur
            nxt = _next_onset_after(t)
            skip = min(max_dur, max(1, nxt - t))
            t += skip

    return {
        "n_frames": n_frames,
        "n_tokens": len(spans),
        "max_dur": max_dur,
        "rnnt_joint_evals": rnnt_evals,
        "tdt_joint_evals": tdt_evals,
        "skip_speedup_x": float(rnnt_evals) / float(tdt_evals),
        "eval_reduction_pct": 100.0 * (1.0 - float(tdt_evals) / float(rnnt_evals)),
        "tdt_timestamps": tdt_tokens,
    }


# ---------------------------------------------------------------------------
# 5. Hotword Trie Shallow Fusion & TCPGen Pointer Interpolation
# ---------------------------------------------------------------------------

class HotwordTrie:
    """[Exact Algorithm] Prefix trie over token sequences supporting shallow-fusion bonus & exact rollback.

    Textbook anchor: Ch 05 §5.2.2 (E05-07). Partial trie bonuses granted mid-word
    are rolled back at utterance end (final_score) if the hotword never completes.
    """

    def __init__(self, hotwords: list[tuple[int, ...]] | list[list[int]]) -> None:
        self.hotwords = {tuple(hw) for hw in hotwords if len(hw) > 0}
        self.prefixes: set[tuple[int, ...]] = {()}
        for hw in self.hotwords:
            for length in range(1, len(hw) + 1):
                self.prefixes.add(hw[:length])

    def _scan_state(self, seq: tuple[int, ...]) -> tuple[int, int]:
        """Return (completed_hotword_tokens, active_partial_prefix_len) without double-counting."""
        completed_tokens = 0
        cur: tuple[int, ...] = ()
        for tok in seq:
            cand = cur + (tok,)
            while cand and cand not in self.prefixes:
                cand = cand[1:]
            if cand in self.hotwords:
                completed_tokens += len(cand)
                cur = ()
            else:
                cur = cand
        return completed_tokens, len(cur)

    def prefix_score(self, seq: tuple[int, ...], bonus_per_tok: float) -> float:
        """Exact current shallow-fusion score (completed tokens + active partial prefix)."""
        c, a = self._scan_state(seq)
        return float(c + a) * bonus_per_tok

    def transition_delta(self, prefix: tuple[int, ...], next_tok: int, bonus_per_tok: float) -> float:
        """Incremental shallow-fusion score with rollback if an uncompleted trie path aborts."""
        return self.prefix_score(prefix + (next_tok,), bonus_per_tok) - self.prefix_score(prefix, bonus_per_tok)

    def final_score(self, seq: tuple[int, ...], bonus_per_tok: float) -> float:
        """Final shallow-fusion score counting ONLY fully completed hotwords (rolls back partials)."""
        completed_tokens, _ = self._scan_state(seq)
        return float(completed_tokens) * bonus_per_tok


def tcpgen_interpolate_probs(
    p_base: np.ndarray,
    p_ptr: np.ndarray,
    p_gen: float,
) -> np.ndarray:
    """[Exact Algorithm] TCPGen trie-constrained pointer interpolation (Sun et al., arXiv:2109.00627).

    Textbook anchor: Ch 05 §5.2.2, Eq. (5-12) (E05-07).
    P(y_u) = (1 - p_gen) * P_ptr(y_u) + p_gen * P_base(y_u), with p_gen in [0, 1].
    """
    if not (0.0 <= p_gen <= 1.0):
        raise ValueError("p_gen must lie in [0, 1]")
    pb = np.asarray(p_base, dtype=np.float64)  # (V,) base ASR distribution
    pp = np.asarray(p_ptr, dtype=np.float64)   # (V,) trie-constrained pointer distribution
    if pb.shape != pp.shape or pb.ndim != 1:
        raise ValueError("p_base and p_ptr must be 1D distributions of identical shape")
    return (1.0 - p_gen) * pp + p_gen * pb


# ---------------------------------------------------------------------------
# 6. Silence Hallucination Probes & Hallucination Space Projection (2609.04561)
# ---------------------------------------------------------------------------

def hallucination_subspace_project(
    hidden_states: np.ndarray,
    calibration_non_speech: np.ndarray,
    rank: int = 2,
) -> dict:
    """[Exact Algorithm] Training-free Hallucination Space Projection (arXiv:2609.04561).

    Textbook anchor: Ch 05 §5.2.3, Eq. (5-14) (E05-08).
    Estimates an orthonormal rank-r basis U from non-speech calibration decoder
    activations via SVD, then projects hidden states orthogonal to span(U):
        h' = P_perp h = (I - U U^T) h.
    Because P_perp is symmetric idempotent, any signal orthogonal to span(U)
    passes through with zero distortion while hallucination energy drops to 0.
    """
    h = np.asarray(hidden_states, dtype=np.float64)           # (N, D) test decoder hidden states
    cal = np.asarray(calibration_non_speech, dtype=np.float64)  # (N_cal, D) non-speech activations
    if h.ndim != 2 or cal.ndim != 2 or h.shape[1] != cal.shape[1]:
        raise ValueError("hidden_states and calibration_non_speech must be 2D with equal width")
    d = h.shape[1]
    if not (1 <= rank <= min(cal.shape[0], d)):
        raise ValueError("rank must satisfy 1 <= rank <= min(N_cal, D)")

    # Extract top-r right singular vectors of non-speech activations
    _, svals, vt = np.linalg.svd(cal, full_matrices=False)
    u_basis = vt[:rank].T  # (D, rank), orthonormal columns
    proj_mat = np.eye(d, dtype=np.float64) - u_basis @ u_basis.T  # (D, D) orthogonal projector P_perp
    h_steered = h @ proj_mat.T  # (N, D) steered hidden states

    subspace_energy_before = float(np.mean(np.sum((h @ u_basis) ** 2, axis=-1)))
    subspace_energy_after = float(np.mean(np.sum((h_steered @ u_basis) ** 2, axis=-1)))
    total_energy_before = float(np.mean(np.sum(h ** 2, axis=-1)))
    total_energy_after = float(np.mean(np.sum(h_steered ** 2, axis=-1)))
    return {
        "u_basis": u_basis,
        "proj_matrix": proj_mat,
        "singular_values": svals[:rank],
        "steered": h_steered,
        "subspace_energy_before": subspace_energy_before,
        "subspace_energy_after": subspace_energy_after,
        "retained_energy_ratio": total_energy_after / max(total_energy_before, 1e-12),
    }


def compute_audio_attention_stats(
    attn_weights: np.ndarray,
    n_audio_keys: int,
) -> dict[str, float]:
    """[Exact Algorithm] Inference-time SpeechLLM hallucination probes AUDIORATIO & AUDIOENTROPY.

    Textbook anchor: Ch 05 §5.2.3, Eq. (5-13) (E05-08).
    """
    w = np.asarray(attn_weights, dtype=np.float64)  # (K_total,) attention over [audio | text] keys
    if w.ndim != 1 or w.size < n_audio_keys or n_audio_keys < 1:
        raise ValueError("attn_weights must be 1D with length >= n_audio_keys >= 1")
    w = w / np.maximum(np.sum(w), 1e-12)
    audio_w = w[:n_audio_keys]
    audio_ratio = float(np.sum(audio_w))
    # Normalized entropy over audio keys
    p_a = audio_w / max(audio_ratio, 1e-12)
    nz = p_a > 1e-15
    entropy = float(-np.sum(p_a[nz] * np.log(p_a[nz])))
    norm_entropy = entropy / math.log(max(n_audio_keys, 2))
    return {
        "audio_ratio": audio_ratio,
        "audio_entropy_nats": entropy,
        "audio_norm_entropy": norm_entropy,
    }


# ---------------------------------------------------------------------------
# 7. Streaming Endpointing, LCP Partial Stabilizer & CJK Stutter Sanitizer
# ---------------------------------------------------------------------------

def check_streaming_endpoint(
    trailing_silence_s: float,
    has_decoded_speech: bool,
    utterance_duration_s: float,
    *,
    rule1_s: float = 1.8,
    rule2_s: float = 0.45,
    rule3_s: float = 12.0,
) -> dict[str, bool | str]:
    """[Exact Algorithm] 3-rule streaming ASR endpointing (sherpa-onnx / Zipformer pattern).

    Textbook anchor: Ch 05 §5.2.1, Eq. (5-11) (E05-06).
    - Rule 1: utterance contains NO decoded speech and silence >= rule1_s.
    - Rule 2: utterance HAS decoded speech and trailing silence >= rule2_s.
    - Rule 3: total utterance duration >= rule3_s (hard cap).
    """
    if utterance_duration_s >= rule3_s:
        return {"endpoint": True, "triggered_rule": "rule3_max_duration"}
    if not has_decoded_speech and trailing_silence_s >= rule1_s:
        return {"endpoint": True, "triggered_rule": "rule1_initial_silence"}
    if has_decoded_speech and trailing_silence_s >= rule2_s:
        return {"endpoint": True, "triggered_rule": "rule2_trailing_silence"}
    return {"endpoint": False, "triggered_rule": "none"}


def longest_common_prefix(strings: list[str]) -> str:
    """Exact character-level Longest Common Prefix across non-empty list of strings."""
    if not strings:
        return ""
    prefix = strings[0]
    for s in strings[1:]:
        limit = min(len(prefix), len(s))
        i = 0
        while i < limit and prefix[i] == s[i]:
            i += 1
        prefix = prefix[:i]
        if not prefix:
            break
    return prefix


class StreamingPartialStabilizer:
    """[Exact Algorithm] Monotonic LCP + frequency-vote streaming partial-hypothesis stabilizer.

    Textbook anchor: Ch 05 §5.2.4, Eq. (5-15) (E05-09).
    Maintains a sliding window of recent partial transcripts. Votes count complete hypotheses,
    not partial matches. Among extensions, prefer length, vote count, then recency.
    A full window also contributes its character-level longest common prefix.
    """

    def __init__(self, window_size: int = 4, min_votes: int = 2) -> None:
        if window_size < 2 or min_votes < 2:
            raise ValueError("window_size and min_votes must be >= 2")
        self.window_size = window_size
        self.min_votes = min_votes
        self._history: deque[str] = deque(maxlen=window_size)
        self.committed: str = ""

    def reset(self) -> None:
        self._history.clear()
        self.committed = ""

    def update(self, partial: str) -> dict[str, str]:
        self._history.append(partial)
        candidate = self.committed
        counts = Counter(self._history)
        last_seen: dict[str, int] = {}
        for idx, text in enumerate(self._history):
            last_seen[text] = idx

        # Evaluate ALL candidates meeting min_votes that monotonically extend self.committed
        eligible = [
            (len(text), cnt, last_seen[text], text)
            for text, cnt in counts.items()
            if cnt >= self.min_votes
            and text.startswith(self.committed)
            and len(text) > len(candidate)
        ]
        if eligible:
            _, _, _, candidate = max(eligible)

        if len(self._history) >= self.window_size:
            lcp = longest_common_prefix(list(self._history))
            if lcp.startswith(self.committed) and len(lcp) > len(candidate):
                candidate = lcp
        self.committed = candidate

        if partial.startswith(self.committed):
            unstable_tail = partial[len(self.committed):]
        else:
            lcp_cur = longest_common_prefix([self.committed, partial])
            if lcp_cur:
                # Partial shares utterance start but revised characters inside committed prefix:
                # expose only characters strictly beyond committed length (never duplicate prefix).
                unstable_tail = partial[len(self.committed):]
            else:
                # Check maximal suffix-prefix overlap (e.g., sliding-window rollover)
                overlap = 0
                max_k = min(len(self.committed), len(partial))
                for k in range(max_k, 0, -1):
                    if self.committed.endswith(partial[:k]):
                        overlap = k
                        break
                if overlap > 0:
                    unstable_tail = partial[overlap:]
                else:
                    # Complete divergence: never prepend full partial onto committed
                    unstable_tail = partial[len(self.committed):]

        return {
            "committed": self.committed,
            "unstable_tail": unstable_tail,
            "display": self.committed + unstable_tail,
        }


def measure_partial_flicker(partials: list[str]) -> dict[str, int | float]:
    """Count character rollbacks/revisions across consecutive streaming partial outputs."""
    rollbacks = 0
    total_backspaces = 0
    for prev, curr in zip(partials, partials[1:]):
        lcp = longest_common_prefix([prev, curr])
        erased = len(prev) - len(lcp)
        if erased > 0:
            rollbacks += 1
            total_backspaces += erased
    return {
        "n_steps": len(partials),
        "n_rollbacks": rollbacks,
        "total_backspaces": total_backspaces,
    }


SAFE_REDUPLICATION_CHARS: frozenset[str] = frozenset(
    "爸妈哥姐弟妹爷奶叔婆看试想问说听笑走跑慢慢高高兴兴明明白白干干净净谢刚常天年人个点"
    "小小大大好好多多少少清清楚楚简简单单"
)


def sanitize_cjk_reduplication(
    text: str,
    safe_chars: frozenset[str] = SAFE_REDUPLICATION_CHARS,
) -> str:
    """[Exact Algorithm] Collapse streaming boundary CJK stutter while whitelisting valid reduplications.

    Textbook anchor: Ch 05 §5.2.4 (E05-10).
    Rules:
    - Any CJK character repeated >= 3 times in a row collapses to 2 if in safe_chars, else 1.
    - A CJK character repeated exactly 2 times collapses to 1 UNLESS it is in safe_chars.
    - Non-CJK characters and digits are left untouched.
    """
    def _is_cjk(ch: str) -> bool:
        return "\u4e00" <= ch <= "\u9fff"

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        j = i + 1
        while j < n and text[j] == ch:
            j += 1
        run_len = j - i
        if _is_cjk(ch) and run_len >= 2:
            keep = 2 if ch in safe_chars else 1
            out.append(ch * keep)
        else:
            out.append(text[i:j])
        i = j
    return "".join(out)


# ---------------------------------------------------------------------------
# 8. Post-ASR Rule-Based ITN Verifier (DF-ASR REQUIRE-ITN vs FORBID-ITN)
# ---------------------------------------------------------------------------

_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}

DEFAULT_FORBID_ITN_SPANS: tuple[str, ...] = (
    "三五个人",
    "一心一意",
    "七上八下",
    "三言两语",
    "五湖四海",
    "万一",
    "一举两得",
    "三心二意",
)


def _parse_cn_int_under_10000(s: str) -> int:
    total = 0
    cur = 0
    for ch in s:
        if ch in _CN_DIGIT:
            cur = _CN_DIGIT[ch]
        elif ch == "十":
            total += (cur if cur > 0 else 1) * 10
            cur = 0
        elif ch == "百":
            total += (cur if cur > 0 else 1) * 100
            cur = 0
        elif ch == "千":
            total += (cur if cur > 0 else 1) * 1000
            cur = 0
    return total + cur


def post_asr_itn_normalize(
    text: str,
    *,
    respect_forbid_spans: bool = True,
    forbid_spans: tuple[str, ...] = DEFAULT_FORBID_ITN_SPANS,
) -> str:
    """[Mechanistic Toy] Deterministic Chinese Post-ASR ITN verifier (DF-ASR REQUIRE/FORBID-ITN).

    Textbook anchor: Ch 05 §5.2.4 (E05-11).
    When respect_forbid_spans=True, idioms and approximate expressions in forbid_spans
    are masked before formatting dates, percentages, currency amounts, and clock times.
    When respect_forbid_spans=False (naive counterexample), standalone digits inside
    idioms/approximations are blindly converted to Arabic numerals.
    """
    placeholders: dict[str, str] = {}
    work = text
    if respect_forbid_spans:
        for idx, span in enumerate(forbid_spans):
            if span in work:
                token = f"__FORBID_{idx}__"
                placeholders[token] = span
                work = work.replace(span, token)

    # 1. Year: 四位汉字年份 e.g. 二零二六年 -> 2026年
    def _rep_year(m: re.Match) -> str:
        digits = "".join(str(_CN_DIGIT[c]) for c in m.group(1))
        return f"{digits}年"

    work = re.sub(r"([零〇一二三四五六七八九]{4})年", _rep_year, work)

    # 2. Month & Day: 十二月七日 -> 12月7日
    work = re.sub(
        r"([一二三四五六七八九十]{1,3})(月|日|号)",
        lambda m: f"{_parse_cn_int_under_10000(m.group(1))}{m.group(2)}",
        work,
    )

    # 3. Percentage: 百分之十二点五 -> 12.5%
    def _rep_pct(m: re.Match) -> str:
        int_part = _parse_cn_int_under_10000(m.group(1))
        if m.group(2):
            frac = "".join(str(_CN_DIGIT[c]) for c in m.group(2))
            return f"{int_part}.{frac}%"
        return f"{int_part}%"

    work = re.sub(
        r"百分之([零一二三四五六七八九十百千]+)(?:点([零一二三四五六七八九]+))?",
        _rep_pct,
        work,
    )

    # 4. Currency / units: 三百五十元 -> 350元
    work = re.sub(
        r"([一二两三四五六七八九十百千零]+)(元|块|美元|公里|米|毫秒)",
        lambda m: f"{_parse_cn_int_under_10000(m.group(1))}{m.group(2)}",
        work,
    )

    # 5. Clock time: 三点半 -> 3:30, 八点十五分 -> 8:15
    work = re.sub(
        r"([一二两三四五六七八九十]{1,3})点半",
        lambda m: f"{_parse_cn_int_under_10000(m.group(1))}:30",
        work,
    )

    # Naive over-normalization (only triggered when forbid protection is disabled!)
    if not respect_forbid_spans:
        for cn_char, digit in _CN_DIGIT.items():
            if cn_char != "两":
                work = work.replace(cn_char, str(digit))

    for token, orig in placeholders.items():
        work = work.replace(token, orig)
    return work


def itn_require_forbid_audit(
    cases: list[dict],
    *,
    respect_forbid_spans: bool = True,
) -> dict[str, float | int]:
    """Evaluate REQUIRE-ITN formatting accuracy and FORBID-ITN preservation rate."""
    req_total = req_hit = 0
    forb_total = forb_hit = 0
    for item in cases:
        out = post_asr_itn_normalize(item["spoken"], respect_forbid_spans=respect_forbid_spans)
        for req_expected in item.get("require_spans", []):
            req_total += 1
            if req_expected in out:
                req_hit += 1
        for forb_expected in item.get("forbid_spans", []):
            forb_total += 1
            if forb_expected in out:
                forb_hit += 1
    return {
        "require_hit": req_hit,
        "require_total": req_total,
        "require_acc": float(req_hit) / float(max(req_total, 1)),
        "forbid_preserved": forb_hit,
        "forbid_total": forb_total,
        "forbid_preserve_rate": float(forb_hit) / float(max(forb_total, 1)),
        "over_norm_errors": forb_total - forb_hit,
    }
