"""G33 (Ch23): Multimodal varlen packing `cu_seqlens` mask & 3D TMRoPE reset.

Pure-NumPy standalone teaching kernel demonstrating:
1. Block-diagonal causal attention masking from cumulative sequence lengths
   (`cu_seqlens`), preventing cross-sample attention leakage.
2. Per-sample 3D TMRoPE (Time, Height, Width) position-index reset at every
   `cu_seqlens` boundary for interleaved text/audio/video tokens.
3. Exact numerical equivalence (< 1e-12) between varlen-packed attention with
   3D TMRoPE reset and independent per-sample unpacked attention.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _validate_cu_seqlens(cu_seqlens: Sequence[int] | np.ndarray) -> np.ndarray:
    cu = np.asarray(cu_seqlens, dtype=np.int64)
    if cu.ndim != 1 or cu.size < 2:
        raise ValueError("cu_seqlens must be a 1-D array with at least 2 elements.")
    if int(cu[0]) != 0:
        raise ValueError("cu_seqlens must start at 0.")
    if np.any(np.diff(cu) < 0):
        raise ValueError("cu_seqlens must be non-decreasing.")
    return cu


def build_cu_seqlens_mask(
    cu_seqlens: Sequence[int] | np.ndarray,
    causal: bool = True,
) -> np.ndarray:
    """Build a (N, N) boolean block-diagonal attention mask from `cu_seqlens`.

    Parameters
    ----------
    cu_seqlens:
        Cumulative sequence boundaries, e.g. ``[0, 4, 10]`` for lengths ``L1=4, L2=6``.
    causal:
        If True, restrict each sample block to lower-triangular causal pairs ``j <= i``.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(N, N)`` where True marks an allowed (query, key) pair.
    """
    cu = _validate_cu_seqlens(cu_seqlens)
    total_len = int(cu[-1])
    if total_len == 0:
        return np.zeros((0, 0), dtype=bool)

    lengths = np.diff(cu)
    sample_ids = np.repeat(np.arange(lengths.size, dtype=np.int64), lengths)
    same_sample = sample_ids[:, None] == sample_ids[None, :]
    if not causal:
        return same_sample
    idx = np.arange(total_len, dtype=np.int64)
    return same_sample & (idx[None, :] <= idx[:, None])


def reset_tmrope_positions(
    cu_seqlens: Sequence[int] | np.ndarray,
    modality_types: Sequence[str | int] | np.ndarray | None = None,
    grid_hw: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Compute 3D TMRoPE ``(t, h, w)`` coordinates with hard reset per sample.

    For each packed sample slice ``[start, end)``:
    - Temporal cursor ``t_cursor`` strictly resets to ``0`` at ``start``.
    - Text/audio tokens (``"text"``/``"audio"`` or ``0``/``1``) advance 1D diagonal
      coordinates ``(t_cursor, t_cursor, t_cursor)`` by 1.
    - Contiguous video tokens (``"video"`` or ``2``) are laid out on ``grid_hw=(H, W)``
      spatial patches per frame; all ``H * W`` patches of a frame share ``t_cursor``
      with spatial coordinates ``(r, c)``, after which ``t_cursor`` advances by 1.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(N, 3)`` with columns ``(t, h, w)``.
    """
    cu = _validate_cu_seqlens(cu_seqlens)
    total_len = int(cu[-1])
    pos = np.zeros((total_len, 3), dtype=np.int64)
    if total_len == 0:
        return pos

    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError("grid_hw entries must be positive integers.")
    frame_patches = grid_h * grid_w

    if modality_types is None:
        mod_codes = np.zeros(total_len, dtype=np.int64)
    else:
        if len(modality_types) != total_len:
            raise ValueError(
                f"modality_types length {len(modality_types)} != total_len {total_len}."
            )
        code_map = {"text": 0, "txt": 0, "audio": 1, "aud": 1, "video": 2, "vid": 2}
        mod_codes = np.empty(total_len, dtype=np.int64)
        for i, m in enumerate(modality_types):
            if isinstance(m, (int, np.integer)):
                mod_codes[i] = int(m)
            else:
                key = str(m).strip().lower()
                if key not in code_map:
                    raise ValueError(f"Unknown modality token: {m!r}")
                mod_codes[i] = code_map[key]

    for s in range(cu.size - 1):
        start, end = int(cu[s]), int(cu[s + 1])
        t_cursor = 0
        i = start
        while i < end:
            if mod_codes[i] == 2:
                # Contiguous video run grouped into frames of H * W patches.
                run_start = i
                while i < end and mod_codes[i] == 2:
                    i += 1
                run_len = i - run_start
                for k in range(run_len):
                    frame_idx = k // frame_patches
                    within = k % frame_patches
                    r = within // grid_w
                    c = within % grid_w
                    pos[run_start + k, 0] = t_cursor + frame_idx
                    pos[run_start + k, 1] = r
                    pos[run_start + k, 2] = c
                n_frames = (run_len + frame_patches - 1) // frame_patches
                t_cursor += n_frames
            else:
                pos[i, 0] = t_cursor
                pos[i, 1] = t_cursor
                pos[i, 2] = t_cursor
                t_cursor += 1
                i += 1

    return pos


def apply_tmrope_3d(
    x: np.ndarray,
    pos_3d: np.ndarray,
    theta_base: float = 10000.0,
) -> np.ndarray:
    """Apply 3-axis (T, H, W) rotary embedding to tensor ``x`` of shape ``(N, D)``.

    ``D`` must be a positive multiple of 6 so each of the 3 axes receives ``D // 3``
    even channels (``D // 6`` rotary pairs).
    """
    arr = np.asarray(x, dtype=np.float64)
    pos = np.asarray(pos_3d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("x must have shape (N, D).")
    n_tok, d_head = arr.shape
    if pos.shape != (n_tok, 3):
        raise ValueError(f"pos_3d must have shape ({n_tok}, 3), got {pos.shape}.")
    if d_head <= 0 or d_head % 6 != 0:
        raise ValueError(f"d_head must be a positive multiple of 6, got {d_head}.")

    axis_dim = d_head // 3
    half_axis = axis_dim // 2
    inv_freq = 1.0 / (theta_base ** (np.arange(0, axis_dim, 2, dtype=np.float64) / axis_dim))

    out = np.empty_like(arr)
    for axis in range(3):
        c0 = axis * axis_dim
        c1 = c0 + axis_dim
        angles = pos[:, axis : axis + 1] * inv_freq[None, :]  # (N, half_axis)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        x_even = arr[:, c0 : c0 + half_axis]
        x_odd = arr[:, c0 + half_axis : c1]
        out[:, c0 : c0 + half_axis] = x_even * cos_a - x_odd * sin_a
        out[:, c0 + half_axis : c1] = x_even * sin_a + x_odd * cos_a
    return out


def _masked_sdpa(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable float64 scaled dot-product attention with boolean mask."""
    d_head = q.shape[-1]
    scale = 1.0 / np.sqrt(float(d_head))
    scores = (q @ k.T) * scale
    masked_scores = np.where(mask, scores, -np.inf)
    row_max = np.max(masked_scores, axis=-1, keepdims=True)
    shifted = np.where(mask, masked_scores - row_max, -np.inf)
    exp_s = np.where(mask, np.exp(shifted), 0.0)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    out = probs @ v
    return out, probs


def packed_vs_unpacked_attention(
    q_list: Sequence[np.ndarray],
    k_list: Sequence[np.ndarray],
    v_list: Sequence[np.ndarray],
    modality_lists: Sequence[Sequence[str | int]] | None = None,
    grid_hw: tuple[int, int] = (2, 2),
    theta_base: float = 10000.0,
    use_tmrope: bool = True,
) -> dict[str, object]:
    """Compare varlen-packed attention (with reset) against independent per-sample runs.

    Also computes the buggy no-`cu_seqlens` baseline (global causal mask without
    3D TMRoPE reset) to quantify cross-sample leakage and numerical drift.
    """
    if not (len(q_list) == len(k_list) == len(v_list) and len(q_list) > 0):
        raise ValueError("q_list, k_list, v_list must be non-empty and have equal length.")

    lengths = [int(np.asarray(q).shape[0]) for q in q_list]
    cu_seqlens = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    total_len = int(cu_seqlens[-1])

    q_packed = np.concatenate([np.asarray(q, dtype=np.float64) for q in q_list], axis=0)
    k_packed = np.concatenate([np.asarray(k, dtype=np.float64) for k in k_list], axis=0)
    v_packed = np.concatenate([np.asarray(v, dtype=np.float64) for v in v_list], axis=0)

    flat_mods: list[str | int] | None = None
    if modality_lists is not None:
        if len(modality_lists) != len(q_list):
            raise ValueError("modality_lists length must match number of samples.")
        flat_mods = [m for seq in modality_lists for m in seq]

    # 1. Correct varlen packed path: block-diagonal causal mask + per-sample TMRoPE reset.
    packed_mask = build_cu_seqlens_mask(cu_seqlens, causal=True)
    pos_reset = reset_tmrope_positions(cu_seqlens, flat_mods, grid_hw=grid_hw)
    if use_tmrope:
        q_rot = apply_tmrope_3d(q_packed, pos_reset, theta_base=theta_base)
        k_rot = apply_tmrope_3d(k_packed, pos_reset, theta_base=theta_base)
    else:
        q_rot, k_rot = q_packed, k_packed
    packed_out, packed_probs = _masked_sdpa(q_rot, k_rot, v_packed, packed_mask)

    # 2. Independent unpacked per-sample ground truth.
    unpacked_outs = []
    for s in range(len(q_list)):
        q_s = np.asarray(q_list[s], dtype=np.float64)
        k_s = np.asarray(k_list[s], dtype=np.float64)
        v_s = np.asarray(v_list[s], dtype=np.float64)
        l_s = q_s.shape[0]
        mask_s = build_cu_seqlens_mask([0, l_s], causal=True)
        mods_s = modality_lists[s] if modality_lists is not None else None
        pos_s = reset_tmrope_positions([0, l_s], mods_s, grid_hw=grid_hw)
        if use_tmrope:
            q_s_rot = apply_tmrope_3d(q_s, pos_s, theta_base=theta_base)
            k_s_rot = apply_tmrope_3d(k_s, pos_s, theta_base=theta_base)
        else:
            q_s_rot, k_s_rot = q_s, k_s
        out_s, _ = _masked_sdpa(q_s_rot, k_s_rot, v_s, mask_s)
        unpacked_outs.append(out_s)
    unpacked_concat = np.concatenate(unpacked_outs, axis=0)

    # 3. Buggy baseline: missing cu_seqlens (single global causal mask, no TMRoPE reset).
    global_causal_mask = build_cu_seqlens_mask([0, total_len], causal=True)
    pos_no_reset = reset_tmrope_positions([0, total_len], flat_mods, grid_hw=grid_hw)
    if use_tmrope:
        q_bug = apply_tmrope_3d(q_packed, pos_no_reset, theta_base=theta_base)
        k_bug = apply_tmrope_3d(k_packed, pos_no_reset, theta_base=theta_base)
    else:
        q_bug, k_bug = q_packed, k_packed
    buggy_out, _ = _masked_sdpa(q_bug, k_bug, v_packed, global_causal_mask)

    valid_pairs = int(np.sum(packed_mask))
    global_pairs = int(np.sum(global_causal_mask))
    leaked_pairs = global_pairs - valid_pairs
    max_abs_diff = float(np.max(np.abs(packed_out - unpacked_concat)))
    buggy_max_abs_diff = float(np.max(np.abs(buggy_out - unpacked_concat)))

    return {
        "cu_seqlens": cu_seqlens,
        "packed_mask": packed_mask,
        "pos_reset": pos_reset,
        "pos_no_reset": pos_no_reset,
        "packed_out": packed_out,
        "unpacked_out": unpacked_concat,
        "buggy_out": buggy_out,
        "packed_probs": packed_probs,
        "valid_pairs": valid_pairs,
        "global_causal_pairs": global_pairs,
        "leaked_pairs": leaked_pairs,
        "max_abs_diff": max_abs_diff,
        "buggy_max_abs_diff": buggy_max_abs_diff,
    }


def run_demo() -> dict[str, object]:
    """Run the Ch23 L1=4, L2=6 varlen packing & 3D TMRoPE reset demonstration."""
    rng = np.random.default_rng(202633)
    d_head = 12  # 3 axes * 4 channels = 2 rotary pairs per axis
    l1, l2 = 4, 6
    q1 = rng.standard_normal((l1, d_head))
    k1 = rng.standard_normal((l1, d_head))
    v1 = rng.standard_normal((l1, d_head))
    q2 = rng.standard_normal((l2, d_head))
    k2 = rng.standard_normal((l2, d_head))
    v2 = rng.standard_normal((l2, d_head))

    # Sample 1: 4 video patches (one 2x2 frame). Sample 2: 2 audio + 4 video patches.
    mods1 = ["video", "video", "video", "video"]
    mods2 = ["audio", "audio", "video", "video", "video", "video"]

    res = packed_vs_unpacked_attention(
        [q1, q2],
        [k1, k2],
        [v1, v2],
        modality_lists=[mods1, mods2],
        grid_hw=(2, 2),
        use_tmrope=True,
    )
    return {
        "kernel_id": "G33",
        "cu_seqlens": res["cu_seqlens"].tolist(),
        "valid_pairs": int(res["valid_pairs"]),
        "global_causal_pairs": int(res["global_causal_pairs"]),
        "leaked_pairs": int(res["leaked_pairs"]),
        "sample2_start_pos": res["pos_reset"][l1].tolist(),
        "sample2_no_reset_pos": res["pos_no_reset"][l1].tolist(),
        "max_abs_diff": float(res["max_abs_diff"]),
        "buggy_max_abs_diff": float(res["buggy_max_abs_diff"]),
    }


if __name__ == "__main__":
    print(run_demo())
