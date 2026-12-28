"""G15: Plain DTW vs Blank-Constrained CTC Viterbi Forced Alignment.

Pure-NumPy zero-GPU teaching kernel contrasting:
1. Plain monotonic DTW alignment (`plain_dtw_align`): forces every frame (including silence
   and transition frames) to belong to a target token without any <blank> absorption state.
2. CTC Viterbi Forced Alignment (`ctc_viterbi_forced_align`): operates on the blank-interleaved
   trellis l = [<blank>, y_1, <blank>, ..., y_U, <blank>] with exact transition constraints:
   - Repeat tokens ("aa"): skipping intermediate <blank> (s-2 -> s) is STRICTLY FORBIDDEN.
   - Distinct tokens ("ab"): skipping intermediate <blank> (s-2 -> s) IS ALLOWED.
- Worked integer example: 4 frames for "aa" -> optimal state path [0, 1, 2, 3], total score -4.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np

NEG_INF = -np.inf


def plain_dtw_align(log_emission: np.ndarray, target: Sequence[int]) -> dict[str, object]:
    """Monotonic frame-to-token DTW forced alignment without <blank> states.

    Each frame t in [0, T-1] is assigned to a target index u in [0, U-1] under monotonic
    step constraint u_t in {u_{t-1}, u_{t-1} + 1}, starting at u_0 = 0 and ending at u_{T-1} = U-1.
    Maximizes total log-emission score.

    Args:
        log_emission: Array of shape (T, V), per-frame log scores over vocab.
        target: Non-empty sequence of target token IDs of length U <= T.

    Returns:
        Dictionary with best_score, target_index_path, token_path, token_spans, and dp table.
    """
    scores = np.asarray(log_emission, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"log_emission must be 2D (T, V), got {scores.shape}")
    T, V = scores.shape
    tgt = [int(x) for x in target]
    U = len(tgt)
    if U == 0:
        raise ValueError("target must be non-empty for plain DTW")
    if T < U:
        raise ValueError(f"T={T} must be >= U={U} for plain DTW")
    if any(x < 0 or x >= V for x in tgt):
        raise ValueError("target contains token id outside [0, V-1]")

    dp = np.full((T, U), NEG_INF, dtype=np.float64)
    back = np.full((T, U), -1, dtype=np.int64)
    dp[0, 0] = scores[0, tgt[0]]

    for t in range(1, T):
        for u in range(U):
            stay = dp[t - 1, u]
            step = dp[t - 1, u - 1] if u > 0 else NEG_INF
            if stay >= step and np.isfinite(stay):
                dp[t, u] = stay + scores[t, tgt[u]]
                back[t, u] = u
            elif np.isfinite(step):
                dp[t, u] = step + scores[t, tgt[u]]
                back[t, u] = u - 1

    path_u = [0] * T
    cur_u = U - 1
    for t in range(T - 1, -1, -1):
        path_u[t] = cur_u
        cur_u = int(back[t, cur_u]) if t > 0 else -1

    spans: list[tuple[int, int]] = []
    for u in range(U):
        frames = [t for t, idx in enumerate(path_u) if idx == u]
        spans.append((frames[0], frames[-1]))

    return {
        "best_score": float(dp[T - 1, U - 1]),
        "target_index_path": path_u,
        "token_path": [tgt[u] for u in path_u],
        "token_spans": spans,
        "dp": dp,
    }


def _min_ctc_frames(target: Sequence[int]) -> int:
    if not target:
        return 1
    repeats = sum(1 for i in range(1, len(target)) if int(target[i]) == int(target[i - 1]))
    return len(target) + repeats


def ctc_viterbi_forced_align(
    log_emission: np.ndarray,
    target: Sequence[int],
    blank_id: int = 0,
) -> dict[str, object]:
    """Compute exact max-score CTC forced alignment via Viterbi decoding on expanded trellis.

    Args:
        log_emission: Array of shape (T, V), per-frame log scores/probabilities.
        target: Sequence of non-blank target token IDs [y_1, ..., y_U].
        blank_id: Index of <blank> token in [0, V-1].

    Returns:
        Dictionary with:
        - best_score: float maximum path score
        - state_path: list[int] optimal path over expanded trellis states 0..2U
        - token_path: list[int] emitted symbols at each frame
        - expanded: list[int] blank-interleaved label sequence
        - token_spans: list[tuple[int, int]] (start_frame, end_frame) for each target token y_u
        - dp: np.ndarray of shape (T, 2U+1)
    """
    scores = np.asarray(log_emission, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"log_emission must be 2D (T, V), got {scores.shape}")
    T, V = scores.shape
    if T == 0:
        raise ValueError("log_emission must have T >= 1")
    if not (0 <= blank_id < V):
        raise ValueError(f"blank_id={blank_id} out of range [0, {V - 1}]")

    tgt = [int(x) for x in target]
    if any(x == blank_id for x in tgt):
        raise ValueError("target must not contain blank_id")
    if any(x < 0 or x >= V for x in tgt):
        raise ValueError("target contains token id outside [0, V-1]")
    min_t = _min_ctc_frames(tgt)
    if T < min_t:
        raise ValueError(f"T={T} frames insufficient for target (minimum required: {min_t})")

    expanded = [blank_id] * (2 * len(tgt) + 1)
    for idx, tok in enumerate(tgt):
        expanded[2 * idx + 1] = tok
    S = len(expanded)

    # Precompute legal skip-blank mask: allowed ONLY for non-blank l[s] != l[s-2].
    can_skip = [False] * S
    for s in range(2, S):
        if expanded[s] != blank_id and expanded[s] != expanded[s - 2]:
            can_skip[s] = True

    dp = np.full((T, S), NEG_INF, dtype=np.float64)
    back = np.full((T, S), -1, dtype=np.int64)

    dp[0, 0] = scores[0, expanded[0]]
    if S > 1:
        dp[0, 1] = scores[0, expanded[1]]

    for t in range(1, T):
        row = scores[t]
        prev = dp[t - 1]
        for s in range(S):
            best_prev_score = prev[s]
            best_prev_state = s
            if s >= 1 and prev[s - 1] > best_prev_score:
                best_prev_score = prev[s - 1]
                best_prev_state = s - 1
            if can_skip[s] and prev[s - 2] > best_prev_score:
                best_prev_score = prev[s - 2]
                best_prev_state = s - 2
            if np.isfinite(best_prev_score):
                dp[t, s] = best_prev_score + row[expanded[s]]
                back[t, s] = best_prev_state

    if S == 1:
        end_state = 0
    else:
        end_state = (S - 2) if dp[T - 1, S - 2] >= dp[T - 1, S - 1] else (S - 1)
    best_score = float(dp[T - 1, end_state])

    state_path = [0] * T
    cur_s = end_state
    for t in range(T - 1, -1, -1):
        state_path[t] = cur_s
        cur_s = int(back[t, cur_s]) if t > 0 else -1

    token_path = [expanded[s] for s in state_path]

    # Extract per-token frame span for each odd trellis state s = 2*u + 1.
    token_spans: list[tuple[int, int]] = []
    for u in range(len(tgt)):
        target_state = 2 * u + 1
        frames = [t for t, st in enumerate(state_path) if st == target_state]
        token_spans.append((frames[0], frames[-1]))

    return {
        "best_score": best_score,
        "state_path": state_path,
        "token_path": token_path,
        "expanded": expanded,
        "token_spans": token_spans,
        "dp": dp,
    }


def run_demo() -> dict:
    """Run the 4-frame 'aa' integer example ([0,1,2,3], score -4) plus 'aa' vs 'ab' and DTW comparison."""
    # 1. Worked 4-frame integer example for "aa" (target=[1, 1], blank=0).
    # Expanded states: 0=<blank>, 1=a, 2=<blank>, 3=a, 4=<blank>.
    # Optimal legal CTC path [0, 1, 2, 3] scores (-1) + (-1) + (-1) + (-1) = -4.
    log_em_aa_4f = np.array(
        [
            [-1.0, -3.0],  # t=0 favors <blank> -> s=0
            [-3.0, -1.0],  # t=1 favors a       -> s=1
            [-1.0, -3.0],  # t=2 favors <blank> -> s=2 (mandatory separator between 'a' and 'a')
            [-3.0, -1.0],  # t=3 favors a       -> s=3
        ],
        dtype=np.float64,
    )
    res_aa_4f = ctc_viterbi_forced_align(log_em_aa_4f, target=[1, 1], blank_id=0)

    # 2. Direct contrast: repeat "aa" (forbids skip-blank) vs distinct "ab" (allows skip-blank)
    # on a 3-frame matrix where <blank> has low score (-5) and non-blank tokens have high score (-1).
    log_em_contrast = np.array(
        [
            [-5.0, -1.0, -4.0],  # t=0: a
            [-5.0, -1.0, -1.0],  # t=1: a or b (blank penalized -5)
            [-5.0, -1.0, -1.0],  # t=2: a or b
        ],
        dtype=np.float64,
    )
    res_aa_3f = ctc_viterbi_forced_align(log_em_contrast, target=[1, 1], blank_id=0)
    res_ab_3f = ctc_viterbi_forced_align(log_em_contrast, target=[1, 2], blank_id=0)

    # 3. Plain DTW vs CTC Viterbi with leading & middle silence frames (blank=0, a=1, b=2).
    log_em_silence = np.array(
        [
            [-0.1, -4.0, -4.0],  # t=0: leading silence
            [-4.0, -0.1, -4.0],  # t=1: 'a'
            [-0.1, -4.0, -4.0],  # t=2: inter-word pause
            [-4.0, -4.0, -0.1],  # t=3: 'b'
            [-0.1, -4.0, -4.0],  # t=4: trailing silence
        ],
        dtype=np.float64,
    )
    dtw_res = plain_dtw_align(log_em_silence, target=[1, 2])
    ctc_sil_res = ctc_viterbi_forced_align(log_em_silence, target=[1, 2], blank_id=0)

    return {
        "kernel_id": "G15",
        "title": "Plain DTW vs Blank-Constrained CTC Viterbi Forced Alignment",
        "worked_4frame_aa": {
            "state_path": res_aa_4f["state_path"],
            "expected_state_path": [0, 1, 2, 3],
            "best_score": res_aa_4f["best_score"],
            "expected_score": -4.0,
            "token_path": res_aa_4f["token_path"],
            "token_spans": [list(sp) for sp in res_aa_4f["token_spans"]],  # type: ignore[union-attr]
        },
        "repeat_vs_distinct_skip_contrast": {
            "aa_state_path": res_aa_3f["state_path"],
            "aa_best_score": res_aa_3f["best_score"],
            "ab_state_path": res_ab_3f["state_path"],
            "ab_best_score": res_ab_3f["best_score"],
            "ab_skipped_blank_state2": 2 not in res_ab_3f["state_path"],  # type: ignore[operator]
            "aa_forced_through_blank_state2": 2 in res_aa_3f["state_path"],  # type: ignore[operator]
        },
        "dtw_vs_ctc_silence": {
            "dtw_token_spans": [list(sp) for sp in dtw_res["token_spans"]],  # type: ignore[union-attr]
            "ctc_token_spans": [list(sp) for sp in ctc_sil_res["token_spans"]],  # type: ignore[union-attr]
            "dtw_score": dtw_res["best_score"],
            "ctc_score": ctc_sil_res["best_score"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
