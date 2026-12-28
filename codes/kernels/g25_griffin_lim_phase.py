"""G25 (Ch17): Griffin-Lim & Fast Griffin-Lim Phase Reconstruction.

Demonstrates alternating projections between the fixed-magnitude manifold
``P_A(Z) = A * Z / |Z|`` and the consistent STFT subspace ``P_C = S S^+``:
- Worked ``3-4-5`` Pythagorean example: ``A = 5``, ``Z = 1.5 + 2.0j -> 3.0 + 4.0j``.
- Exact Moore-Penrose STFT/iSTFT frame pair guaranteeing monotonically
  non-increasing full-spectrum consistency error under classic Griffin-Lim.
- Fast Griffin-Lim (Perraudin et al. 2013) momentum acceleration comparison on
  a 16 kHz ``440 Hz + 880 Hz`` dual-tone test signal.

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

import numpy as np


def _hann_window(n_fft: int) -> np.ndarray:
    """Periodic Hann window satisfying constant-overlap-add for w^2 at 75% overlap."""
    n = np.arange(n_fft, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(n_fft))


def _rfft_full_frobenius(spec: np.ndarray, n_fft: int) -> float:
    """Exact full-FFT Frobenius norm computed directly from a one-sided rfft matrix."""
    sq = np.abs(spec) ** 2
    if n_fft % 2 == 0:
        # Interior bins appear twice in the full Hermitian-symmetric spectrum.
        total = np.sum(sq[0, :]) + np.sum(sq[-1, :]) + 2.0 * np.sum(sq[1:-1, :])
    else:
        total = np.sum(sq[0, :]) + 2.0 * np.sum(sq[1:, :])
    return float(np.sqrt(max(float(total), 0.0)))


def project_magnitude(
    spec: np.ndarray | complex,
    target_mag: np.ndarray | float,
    eps: float = 1e-12,
) -> np.ndarray | complex:
    """Project complex STFT value(s) onto target magnitude while preserving phase.

    For ``|Z| > eps``, returns ``A * (Z / |Z|)``. Where ``|Z| <= eps``, maps to
    zero-phase ``A + 0j`` without division-by-zero warnings or NaNs.
    """
    is_scalar = np.ndim(spec) == 0 and np.ndim(target_mag) == 0
    z = np.asarray(spec, dtype=np.complex128)
    a = np.asarray(target_mag, dtype=np.float64)
    if np.any(a < 0.0) or not np.all(np.isfinite(a)):
        raise ValueError("target_mag must be finite and non-negative")
    mag = np.abs(z)
    safe_mag = np.where(mag > eps, mag, 1.0)
    unit_phase = np.where(mag > eps, z / safe_mag, 1.0 + 0.0j)
    projected = a * unit_phase
    if is_scalar:
        return complex(projected.item())
    return projected


def stft(
    signal: np.ndarray,
    n_fft: int = 256,
    hop_length: int = 64,
    window: np.ndarray | None = None,
) -> np.ndarray:
    """Unitary-scaled centered STFT analysis operator ``S: R^N -> C^{(n_fft//2+1) x T}``."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("signal must be a non-empty 1D array")
    if n_fft < 2 or hop_length < 1 or hop_length > n_fft:
        raise ValueError("invalid n_fft or hop_length")
    win = _hann_window(n_fft) if window is None else np.asarray(window, dtype=np.float64)
    if win.shape != (n_fft,):
        raise ValueError("window shape must match (n_fft,)")

    pad = n_fft // 2
    x_pad = np.pad(x, (pad, pad), mode="constant", constant_values=0.0)
    n_frames = 1 + (x_pad.size - n_fft) // hop_length
    # Ensure the entire padded signal is covered by frames.
    rem = (x_pad.size - n_fft) % hop_length
    if rem != 0:
        x_pad = np.pad(x_pad, (0, hop_length - rem), mode="constant", constant_values=0.0)
        n_frames += 1

    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    frames = x_pad[idx] * win[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1, norm="ortho").T
    return spec


def _overlap_add_vectorized(
    frames: np.ndarray,
    win: np.ndarray,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized weighted overlap-add for frames of shape (n_frames, n_fft)."""
    n_frames, n_fft = frames.shape
    total_len = n_fft + hop_length * (n_frames - 1)
    y = np.zeros(total_len, dtype=np.float64)
    w_sq = np.zeros(total_len, dtype=np.float64)
    weighted = frames * win[None, :]
    win2 = win * win

    if n_fft % hop_length == 0:
        n_overlap = n_fft // hop_length
        span = n_frames * hop_length
        w_blocks = weighted.reshape(n_frames, n_overlap, hop_length)
        win2_blocks = win2.reshape(n_overlap, hop_length)
        for s in range(n_overlap):
            start = s * hop_length
            y[start : start + span] += w_blocks[:, s, :].reshape(-1)
            w_sq[start : start + span] += np.tile(win2_blocks[s], n_frames)
    else:
        idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
        np.add.at(y, idx, weighted)
        np.add.at(w_sq, idx, np.broadcast_to(win2[None, :], frames.shape))
    return y, w_sq


def istft(
    spec: np.ndarray,
    n_fft: int = 256,
    hop_length: int = 64,
    length: int | None = None,
    window: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Moore-Penrose pseudoinverse ``S^+ = (S^* S)^{-1} S^*`` of ``stft``."""
    z = np.asarray(spec, dtype=np.complex128)
    if z.ndim != 2 or z.shape[0] != n_fft // 2 + 1:
        raise ValueError("spec must have shape (n_fft // 2 + 1, n_frames)")
    win = _hann_window(n_fft) if window is None else np.asarray(window, dtype=np.float64)
    if win.shape != (n_fft,):
        raise ValueError("window shape must match (n_fft,)")

    frames = np.fft.irfft(z.T, n=n_fft, axis=1, norm="ortho")
    y, w_sq = _overlap_add_vectorized(frames, win, hop_length)

    pad = n_fft // 2
    end = y.size - pad if length is None else pad + length
    if end > y.size:
        raise ValueError("requested length exceeds STFT span")
    y_crop = y[pad:end]
    denom = w_sq[pad:end]
    safe_denom = np.where(denom > 1e-12, denom, 1.0)
    return np.where(denom > 1e-12, y_crop / safe_denom, 0.0)


def spectral_convergence(
    spec_mag: np.ndarray,
    target_mag: np.ndarray,
    n_fft: int = 256,
) -> float:
    """Relative full-spectrum Frobenius consistency error ``|| |X| - A ||_F / ||A||_F``."""
    diff = np.abs(np.asarray(spec_mag, dtype=np.float64)) - np.asarray(target_mag, dtype=np.float64)
    num = _rfft_full_frobenius(diff, n_fft)
    den = _rfft_full_frobenius(np.asarray(target_mag, dtype=np.float64), n_fft)
    return float(num / max(den, 1e-15))


_ORTHO_RFFT_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _ortho_rfft_matrices(n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached exact matrix forms of ``rfft(..., norm='ortho')`` and ``irfft(..., norm='ortho')``."""
    cached = _ORTHO_RFFT_CACHE.get(n_fft)
    if cached is not None:
        return cached
    n_bins = n_fft // 2 + 1
    k = np.arange(n_bins, dtype=np.float64)[:, None]
    n = np.arange(n_fft, dtype=np.float64)[None, :]
    scale = 1.0 / np.sqrt(float(n_fft))
    w_fwd = scale * np.exp(-2j * np.pi * k * n / float(n_fft))  # (n_bins, n_fft)
    w_inv = w_fwd.conj().T.copy()  # (n_fft, n_bins)
    if n_fft % 2 == 0:
        w_inv[:, 1:-1] *= 2.0
    else:
        w_inv[:, 1:] *= 2.0
    mats = (w_fwd.T.copy(), w_inv.T.copy())  # fwd_T: (n_fft, n_bins), inv_T: (n_bins, n_fft)
    _ORTHO_RFFT_CACHE[n_fft] = mats
    return mats


def griffin_lim(
    target_mag: np.ndarray,
    *,
    n_iter: int = 30,
    n_fft: int = 256,
    hop_length: int = 64,
    length: int | None = None,
    momentum: float = 0.0,
    seed: int = 0,
) -> dict[str, object]:
    """Run Griffin-Lim (``momentum=0.0``) or Fast Griffin-Lim (``momentum>0``).

    Returns reconstructed waveform, final STFT, and per-iteration spectral
    convergence error history ``sc_history`` of length ``n_iter``.
    """
    a = np.asarray(target_mag, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != n_fft // 2 + 1:
        raise ValueError("target_mag must have shape (n_fft // 2 + 1, n_frames)")
    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")
    if not (0.0 <= momentum < 1.0):
        raise ValueError("momentum must lie in [0.0, 1.0)")

    rng = np.random.default_rng(seed)
    init_phase = rng.uniform(-np.pi, np.pi, size=a.shape)
    win = _hann_window(n_fft)
    n_frames = a.shape[1]
    pad = n_fft // 2
    total_len = n_fft + hop_length * (n_frames - 1)
    end = total_len - pad if length is None else pad + length
    sig_len = end - pad

    # Precompute constant OLA denominator, Parseval weights, and exact rfft matrices once.
    _, w_sq = _overlap_add_vectorized(np.zeros((n_frames, n_fft), dtype=np.float64), win, hop_length)
    denom = w_sq[pad:end]
    valid_denom = denom > 1e-12
    inv_denom = np.where(valid_denom, 1.0 / np.where(valid_denom, denom, 1.0), 0.0)

    pw = np.full((1, a.shape[0]), 2.0, dtype=np.float64)
    pw[0, 0] = 1.0
    if n_fft % 2 == 0:
        pw[0, -1] = 1.0
    a_t = np.ascontiguousarray(a.T)  # (n_frames, n_bins)
    target_norm = max(float(np.sqrt(np.sum(pw * (a_t * a_t)))), 1e-15)

    use_matmul = n_fft <= 256
    if use_matmul:
        fwd_t, inv_t = _ortho_rfft_matrices(n_fft)
        win_fwd_r = np.ascontiguousarray((win[:, None] * fwd_t).real)
        win_fwd_i = np.ascontiguousarray((win[:, None] * fwd_t).imag)
        inv_win_r = np.ascontiguousarray((inv_t * win[None, :]).real)
        inv_win_i = np.ascontiguousarray((inv_t * win[None, :]).imag)

    x_pad_buf = np.zeros(total_len, dtype=np.float64)
    frame_idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    divisible_hop = (n_fft % hop_length) == 0
    n_overlap = n_fft // hop_length if divisible_hop else 0
    span = n_frames * hop_length

    z_cur_r = a_t * np.cos(init_phase.T)
    z_cur_i = a_t * np.sin(init_phase.T)
    prev_r: np.ndarray | None = None
    prev_i: np.ndarray | None = None
    sc_history: list[float] = []
    waveform = np.zeros(sig_len, dtype=np.float64)
    y_buf = np.zeros(total_len, dtype=np.float64)

    for _ in range(n_iter):
        mag = np.hypot(z_cur_r, z_cur_i)
        nonzero = mag > 1e-12
        inv_mag = np.where(nonzero, a_t / np.where(nonzero, mag, 1.0), 0.0)
        z_mag_r = np.where(nonzero, z_cur_r * inv_mag, a_t)
        z_mag_i = np.where(nonzero, z_cur_i * inv_mag, 0.0)

        if use_matmul:
            weighted = z_mag_r @ inv_win_r - z_mag_i @ inv_win_i
        else:
            weighted = np.fft.irfft(z_mag_r + 1j * z_mag_i, n=n_fft, axis=1, norm="ortho") * win[None, :]

        y_buf.fill(0.0)
        if divisible_hop:
            w_blocks = weighted.reshape(n_frames, n_overlap, hop_length)
            for s in range(n_overlap):
                start = s * hop_length
                y_buf[start : start + span] += w_blocks[:, s, :].reshape(-1)
        else:
            np.add.at(y_buf, frame_idx, weighted)

        waveform = y_buf[pad:end] * inv_denom
        x_pad_buf.fill(0.0)
        x_pad_buf[pad:end] = waveform
        framed = x_pad_buf[frame_idx]

        if use_matmul:
            proj_r = framed @ win_fwd_r
            proj_i = framed @ win_fwd_i
        else:
            z_p = np.fft.rfft(framed * win[None, :], n=n_fft, axis=1, norm="ortho")
            proj_r = z_p.real
            proj_i = z_p.imag

        diff = np.hypot(proj_r, proj_i) - a_t
        sc_history.append(float(np.sqrt(np.sum(pw * (diff * diff))) / target_norm))

        if momentum > 0.0 and prev_r is not None and prev_i is not None:
            z_cur_r = proj_r + momentum * (proj_r - prev_r)
            z_cur_i = proj_i + momentum * (proj_i - prev_i)
        else:
            z_cur_r = proj_r
            z_cur_i = proj_i
        prev_r = proj_r
        prev_i = proj_i

    final_spec = (prev_r + 1j * prev_i).T if (prev_r is not None and prev_i is not None) else None
    diffs = np.diff(np.asarray(sc_history, dtype=np.float64))
    monotone_non_increasing = bool(np.all(diffs <= 1e-12)) if diffs.size > 0 else True
    return {
        "waveform": waveform,
        "final_spec": final_spec,
        "sc_history": sc_history,
        "initial_sc": sc_history[0],
        "final_sc": sc_history[-1],
        "monotone_non_increasing": monotone_non_increasing,
        "max_step_increase": float(np.max(diffs)) if diffs.size > 0 else 0.0,
    }


def fast_griffin_lim(
    target_mag: np.ndarray,
    *,
    n_iter: int = 30,
    n_fft: int = 256,
    hop_length: int = 64,
    length: int | None = None,
    momentum: float = 0.99,
    seed: int = 0,
) -> dict[str, object]:
    """Fast Griffin-Lim (Perraudin et al. 2013) with Nesterov-style momentum."""
    return griffin_lim(
        target_mag,
        n_iter=n_iter,
        n_fft=n_fft,
        hop_length=hop_length,
        length=length,
        momentum=momentum,
        seed=seed,
    )


def run_demo() -> dict[str, object]:
    """Run G25 worked 3-4-5 example and 16 kHz 440+880 Hz 30-step verification."""
    # 1. Exact 3-4-5 Pythagorean projection example: A=5, Z=1.5+2.0j -> 3.0+4.0j
    z_in = 1.5 + 2.0j
    z_proj = project_magnitude(z_in, 5.0)

    # 2. 16 kHz 440 Hz + 880 Hz dual-tone phase recovery (512 samples = 32 ms)
    sr = 16000
    n_samples = 512
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    dual_tone = 0.6 * np.sin(2.0 * np.pi * 440.0 * t) + 0.4 * np.sin(2.0 * np.pi * 880.0 * t)

    n_fft = 128
    hop_length = 32
    target_spec = stft(dual_tone, n_fft=n_fft, hop_length=hop_length)
    target_mag = np.abs(target_spec)

    gla = griffin_lim(
        target_mag,
        n_iter=30,
        n_fft=n_fft,
        hop_length=hop_length,
        length=n_samples,
        momentum=0.0,
        seed=42,
    )
    fgla = fast_griffin_lim(
        target_mag,
        n_iter=30,
        n_fft=n_fft,
        hop_length=hop_length,
        length=n_samples,
        momentum=0.99,
        seed=42,
    )

    return {
        "kernel_id": "G25",
        "pythagorean_345": {
            "A": 5.0,
            "Z_in": [float(z_in.real), float(z_in.imag)],
            "Z_out": [float(z_proj.real), float(z_proj.imag)],
            "abs_out": float(abs(z_proj)),
        },
        "dual_tone_16khz": {
            "sr": sr,
            "freqs_hz": [440.0, 880.0],
            "n_samples": n_samples,
            "n_iter": 30,
            "gla_initial_sc": float(gla["initial_sc"]),
            "gla_final_sc": float(gla["final_sc"]),
            "gla_monotone_non_increasing": bool(gla["monotone_non_increasing"]),
            "gla_max_step_increase": float(gla["max_step_increase"]),
            "fgla_final_sc": float(fgla["final_sc"]),
        },
    }


__all__ = [
    "fast_griffin_lim",
    "griffin_lim",
    "istft",
    "project_magnitude",
    "run_demo",
    "spectral_convergence",
    "stft",
]
