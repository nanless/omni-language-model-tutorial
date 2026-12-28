"""G19 (Ch12): Interleaved 3D TMRoPE with physical wall-clock wavelength anchoring.

Implements:
1. Physical RoPE channel wavelengths anchored at ``B_rope = 1e6``,
   ``dt_tick = 0.04 s`` (25 Hz base clock), and ``d_head = 128`` (64 rotary pairs):
   - Contiguous ``(16, 24, 24)`` temporal section 0 (channels ``j = 0..15``)
     reaches ``2 * pi * (1e6)^(15/64) * 0.04 = 6.4046 s`` (~``6.40 s``).
   - Interleaved ``(24, 20, 20)`` assigns the slowest channel ``j = 63`` to the
     temporal axis, giving ``2 * pi * (1e6)^(63/64) = 5,063,255.79`` position
     steps:
     * at 12.5 Hz AuT token step (2x downsample of 25 Hz, ``0.08 s/step``):
       ``112.5168 h`` (~``112.52 h``);
     * at 13 steps/s (``1/13 s/step``): ``108.1892 h`` (~``108.19 h``);
     * at raw 25 Hz tick step (``0.04 s/step``): ``56.2584 h``.
2. Interleaved and contiguous 3D TMRoPE rotary transforms plus explicit
   block-diagonal orthogonal rotation matrix construction (``R.T @ R == I``).
3. Multi-turn injective position advancement ``p_0 = 1 + max(p_t, p_h, p_w)``.
4. Exact verification of orthogonality, 3D relative-shift invariance, and
   exact degeneration of pure-audio/text ``(p, p, p)`` to 1D RoPE.
"""
from __future__ import annotations

import math

import numpy as np


def tmrope_axis_assignment(
    mrope_section: tuple[int, int, int] = (24, 20, 20),
    *,
    layout: str = "interleaved",
) -> np.ndarray:
    """Return length-``sum(mrope_section)`` array mapping each rotary pair to axis ``0(t), 1(h), 2(w)``.

    - ``layout="interleaved"`` (Qwen3-Omni style): round-robin ``t, h, w`` for
      ``min(s_h, s_w)`` cycles, placing leftover temporal pairs at the lowest
      frequencies (highest pair indices, including ``j = d_head // 2 - 1``).
    - ``layout="contiguous"`` (Qwen2.5-Omni style): contiguous blocks
      ``[t...t, h...h, w...w]``.
    """
    if len(mrope_section) != 3 or any(int(s) <= 0 for s in mrope_section):
        raise ValueError("mrope_section must be 3 positive integers (s_t, s_h, s_w)")
    s_t, s_h, s_w = (int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2]))
    total = s_t + s_h + s_w

    if layout == "contiguous":
        return np.concatenate(
            [
                np.full(s_t, 0, dtype=np.int64),
                np.full(s_h, 1, dtype=np.int64),
                np.full(s_w, 2, dtype=np.int64),
            ]
        )

    if layout == "interleaved":
        axes: list[int] = []
        rem = [s_t, s_h, s_w]
        while sum(rem) > 0:
            for axis in (0, 1, 2):
                if rem[axis] > 0:
                    axes.append(axis)
                    rem[axis] -= 1
        arr = np.asarray(axes, dtype=np.int64)
        assert arr.shape == (total,)
        return arr

    raise ValueError(f"Unsupported layout={layout!r}; expected 'interleaved' or 'contiguous'")


def tmrope_wavelengths_sec(
    d_head: int = 128,
    base: float = 1e6,
    dt_tick: float = 0.04,
    *,
    ticks_per_step: float = 1.0,
) -> np.ndarray:
    """Compute physical RoPE wavelength (in seconds) for each rotary pair ``j = 0 .. d_head/2 - 1``.

    With ``omega_j = base ** (-2 * j / d_head)``, one full ``2 * pi`` phase cycle
    spans ``lambda_steps(j) = 2 * pi / omega_j = 2 * pi * base ** (2 * j / d_head)``
    position steps, corresponding to ``lambda_steps(j) * dt_tick * ticks_per_step`` seconds.
    """
    if d_head <= 0 or d_head % 2 != 0:
        raise ValueError("d_head must be a positive even integer")
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError("base must be finite and positive")
    if dt_tick <= 0.0 or not math.isfinite(dt_tick):
        raise ValueError("dt_tick must be finite and positive")
    if ticks_per_step <= 0.0 or not math.isfinite(ticks_per_step):
        raise ValueError("ticks_per_step must be finite and positive")

    j = np.arange(d_head // 2, dtype=np.float64)
    wavelength_steps = 2.0 * math.pi * (base ** (2.0 * j / float(d_head)))
    return wavelength_steps * (dt_tick * ticks_per_step)


def apply_rope_1d(
    x: np.ndarray,
    pos: float | np.ndarray,
    *,
    base: float = 1e6,
) -> np.ndarray:
    """Standard 1D RoPE on ``x (..., d_head)`` for reference degeneration checks."""
    v = np.asarray(x, dtype=np.float64)
    if v.ndim < 1 or v.shape[-1] == 0 or v.shape[-1] % 2 != 0:
        raise ValueError("Last dimension of x must be a positive even integer")
    if not np.all(np.isfinite(v)):
        raise ValueError("x must contain only finite values")
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError("base must be finite and positive")

    d_head = v.shape[-1]
    j = np.arange(d_head // 2, dtype=np.float64)
    inv_freq = base ** (-2.0 * j / float(d_head))

    p = np.asarray(pos, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("pos must be finite")
    angles = p[..., None] * inv_freq
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    out = np.empty_like(v)
    out[..., 0::2] = v[..., 0::2] * cos_a - v[..., 1::2] * sin_a
    out[..., 1::2] = v[..., 0::2] * sin_a + v[..., 1::2] * cos_a
    return out


def apply_tmrope_3d(
    x: np.ndarray,
    pos_3d: tuple[float, float, float] | np.ndarray,
    *,
    mrope_section: tuple[int, int, int] = (24, 20, 20),
    base: float = 1e6,
    layout: str = "interleaved",
) -> np.ndarray:
    """Apply 3D TMRoPE (interleaved by default) to ``x (..., d_head)``.

    Args:
        x: Input array of shape ``(..., d_head)``.
        pos_3d: Coordinate ``(p_t, p_h, p_w)`` of shape ``(3,)`` or broadcastable
            ``(..., 3)`` matching ``x.shape[:-1]``.
        mrope_section: Pair counts ``(s_t, s_h, s_w)`` summing to ``d_head // 2``.
        base: RoPE base frequency ``B_rope`` (default ``1e6``).
        layout: ``"interleaved"`` (default) or ``"contiguous"``.
    """
    v = np.asarray(x, dtype=np.float64)
    if v.ndim < 1 or v.shape[-1] == 0 or v.shape[-1] % 2 != 0:
        raise ValueError("Last dimension of x must be a positive even integer")
    if not np.all(np.isfinite(v)):
        raise ValueError("x must contain only finite values")
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError("base must be finite and positive")

    d_head = v.shape[-1]
    n_pairs = d_head // 2
    axes = tmrope_axis_assignment(mrope_section, layout=layout)
    if axes.shape[0] != n_pairs:
        raise ValueError(
            f"sum(mrope_section)={axes.shape[0]} must equal d_head // 2 = {n_pairs}"
        )

    p = np.asarray(pos_3d, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] != 3 or not np.all(np.isfinite(p)):
        raise ValueError("pos_3d must have last dimension 3 with finite coordinates")

    j = np.arange(n_pairs, dtype=np.float64)
    inv_freq = base ** (-2.0 * j / float(d_head))
    pos_per_pair = np.take(p, axes, axis=-1)
    angles = pos_per_pair * inv_freq
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    out = np.empty_like(v)
    out[..., 0::2] = v[..., 0::2] * cos_a - v[..., 1::2] * sin_a
    out[..., 1::2] = v[..., 0::2] * sin_a + v[..., 1::2] * cos_a
    return out


def build_tmrope_matrix(
    pos_3d: tuple[float, float, float] | np.ndarray,
    *,
    d_head: int = 128,
    mrope_section: tuple[int, int, int] = (24, 20, 20),
    base: float = 1e6,
    layout: str = "interleaved",
) -> np.ndarray:
    """Explicit ``(d_head, d_head)`` block-diagonal 3D TMRoPE rotation matrix ``R(p)``."""
    p = np.asarray(pos_3d, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("pos_3d must be a finite 3-element vector")
    axes = tmrope_axis_assignment(mrope_section, layout=layout)
    n_pairs = d_head // 2
    if d_head % 2 != 0 or axes.shape[0] != n_pairs:
        raise ValueError("d_head must be even and equal 2 * sum(mrope_section)")

    j = np.arange(n_pairs, dtype=np.float64)
    inv_freq = base ** (-2.0 * j / float(d_head))
    angles = p[axes] * inv_freq
    mat = np.zeros((d_head, d_head), dtype=np.float64)
    for idx in range(n_pairs):
        c = math.cos(float(angles[idx]))
        s = math.sin(float(angles[idx]))
        r = 2 * idx
        mat[r, r] = c
        mat[r, r + 1] = -s
        mat[r + 1, r] = s
        mat[r + 1, r + 1] = c
    return mat


def next_turn_position_start(prev_positions_3d: np.ndarray) -> int:
    """Multi-turn injective position advancement: ``p_0 = 1 + max(p_t, p_h, p_w)``."""
    arr = np.asarray(prev_positions_3d, dtype=np.float64)
    if arr.size == 0:
        return 0
    if arr.shape[-1] != 3 or not np.all(np.isfinite(arr)):
        raise ValueError("prev_positions_3d must have last dimension 3 with finite values")
    return 1 + int(math.floor(float(np.max(arr))))


def run_demo() -> dict[str, object]:
    """Run deterministic G19 teaching demo verifying wavelengths, orthogonality & invariance."""
    d_head = 128
    base = 1e6
    dt_tick = 0.04

    # 1. Wavelength anchors (B_rope = 1e6, d_head = 128)
    wl_25hz_tick = tmrope_wavelengths_sec(d_head=d_head, base=base, dt_tick=dt_tick, ticks_per_step=1.0)
    wl_12p5hz_step = tmrope_wavelengths_sec(d_head=d_head, base=base, dt_tick=dt_tick, ticks_per_step=2.0)
    wl_13hz_step = tmrope_wavelengths_sec(d_head=d_head, base=base, dt_tick=1.0 / 13.0, ticks_per_step=1.0)

    interleaved_axes = tmrope_axis_assignment((24, 20, 20), layout="interleaved")
    contiguous_axes = tmrope_axis_assignment((16, 24, 24), layout="contiguous")
    max_t_idx_interleaved = int(np.max(np.where(interleaved_axes == 0)[0]))
    max_t_idx_contiguous = int(np.max(np.where(contiguous_axes == 0)[0]))

    # 2. Orthogonality R.T @ R == I
    p_q = (33.0, 4.0, 8.0)
    p_k = (57.0, 1.0, 12.0)
    r_mat = build_tmrope_matrix(p_q, d_head=d_head, mrope_section=(24, 20, 20), base=base)
    ortho_err = float(np.max(np.abs(r_mat.T @ r_mat - np.eye(d_head))))

    # 3. Relative-shift invariance & pure-audio (p, p, p) -> 1D RoPE degeneration
    rng = np.random.default_rng(19)
    q = rng.standard_normal(d_head)
    k = rng.standard_normal(d_head)
    dot_orig = float(np.dot(apply_tmrope_3d(q, p_q), apply_tmrope_3d(k, p_k)))
    shift = np.array([120.0, 7.0, -3.0])
    dot_shifted = float(
        np.dot(
            apply_tmrope_3d(q, np.asarray(p_q) + shift),
            apply_tmrope_3d(k, np.asarray(p_k) + shift),
        )
    )
    dot_rel = float(np.dot(q, apply_tmrope_3d(k, np.asarray(p_k) - np.asarray(p_q))))
    rel_shift_err = max(abs(dot_orig - dot_shifted), abs(dot_orig - dot_rel))

    p_audio = 42.0
    degen_err = float(
        np.max(
            np.abs(
                apply_tmrope_3d(q, (p_audio, p_audio, p_audio), base=base)
                - apply_rope_1d(q, p_audio, base=base)
            )
        )
    )

    # 4. Multi-turn injective start p_0 = 1 + max(p_t, p_h, p_w)
    turn1_coords = np.array([[8, 0, 0], [33, 4, 8], [57, 57, 57], [45, 63, 12]])
    p0_next = next_turn_position_start(turn1_coords)

    return {
        "kernel_id": "G19",
        "base": base,
        "dt_tick_sec": dt_tick,
        "interleaved_max_temporal_channel": max_t_idx_interleaved,
        "contiguous_max_temporal_channel": max_t_idx_contiguous,
        "contiguous_block0_max_wavelength_sec": round(float(wl_25hz_tick[max_t_idx_contiguous]), 4),
        "interleaved_max_wavelength_12p5hz_hours": round(float(wl_12p5hz_step[max_t_idx_interleaved]) / 3600.0, 4),
        "interleaved_max_wavelength_13hz_hours": round(float(wl_13hz_step[max_t_idx_interleaved]) / 3600.0, 4),
        "interleaved_max_wavelength_25hz_tick_hours": round(float(wl_25hz_tick[max_t_idx_interleaved]) / 3600.0, 4),
        "channel0_wavelength_sec": round(float(wl_25hz_tick[0]), 4),
        "ortho_max_error": ortho_err,
        "relative_shift_error": float(rel_shift_err),
        "pure_audio_1d_degen_error": degen_err,
        "next_turn_p0": p0_next,
    }


if __name__ == "__main__":
    print(run_demo())
