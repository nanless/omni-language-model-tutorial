"""G26 (Ch18): WebRTC AEC3 Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF)
with 2B Overlap-Save and Geigel Double-Talk Detector (DTD).

Demonstrates:
- Exact 2B Overlap-Save partitioned linear convolution matching time-domain
  ``np.convolve`` to machine precision (``< 1e-12``).
- Constrained-gradient PBFDAF echo cancellation with bin-wise power normalization.
- Geigel DTD freezing filter weights during double-talk barge-in so ERLE stays
  high and the echo filter does not diverge (contrasted with DTD disabled).

Pure Python stdlib + NumPy, CPU-only, deterministic.
"""
from __future__ import annotations

import math
import numpy as np


def overlap_save_linear_conv(
    x: np.ndarray,
    h: np.ndarray,
    block_size: int = 64,
) -> np.ndarray:
    """Exact linear convolution via P-partition 2B Overlap-Save in the frequency domain.

    Matches ``np.convolve(x, h)[:len(x)]`` to machine precision (``< 1e-12``).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    if x_arr.ndim != 1 or h_arr.ndim != 1 or x_arr.size == 0 or h_arr.size == 0:
        raise ValueError("x and h must be non-empty 1D arrays")
    if block_size < 2:
        raise ValueError("block_size must be >= 2")

    n_sig = x_arr.size
    n_fft = 2 * block_size
    n_bins = block_size + 1
    n_parts = int(math.ceil(h_arr.size / float(block_size)))

    # Partition impulse response into P blocks of length B, zero-padded to 2B.
    h_padded = np.zeros(n_parts * block_size, dtype=np.float64)
    h_padded[: h_arr.size] = h_arr
    h_blocks = h_padded.reshape(n_parts, block_size)
    h_spec = np.fft.rfft(
        np.concatenate([h_blocks, np.zeros((n_parts, block_size), dtype=np.float64)], axis=1),
        n=n_fft,
        axis=1,
    )

    # Pad input signal to an integer number of blocks.
    n_blocks = int(math.ceil(n_sig / float(block_size)))
    x_padded = np.zeros(n_blocks * block_size, dtype=np.float64)
    x_padded[:n_sig] = x_arr

    # Frequency-domain delay line of past P input spectra (each from a 2B window).
    x_delay = np.zeros((n_parts, n_bins), dtype=np.complex128)
    prev_block = np.zeros(block_size, dtype=np.float64)
    x_2b = np.zeros(n_fft, dtype=np.float64)
    y_out = np.zeros(n_blocks * block_size, dtype=np.float64)
    use_matmul = block_size <= 64
    if use_matmul:
        w_fwd, w_inv_last_b, _, _, _ = _get_rfft_operators(block_size)

    for m in range(n_blocks):
        cur_block = x_padded[m * block_size : (m + 1) * block_size]
        x_2b[:block_size] = prev_block
        x_2b[block_size:] = cur_block
        prev_block = cur_block

        if n_parts > 1:
            x_delay[1:] = x_delay[:-1]
        if use_matmul:
            x_delay[0] = w_fwd @ x_2b
            y_spec = np.sum(h_spec * x_delay, axis=0)
            y_out[m * block_size : (m + 1) * block_size] = (w_inv_last_b @ y_spec).real
        else:
            x_delay[0] = np.fft.rfft(x_2b, n=n_fft)
            y_spec = np.sum(h_spec * x_delay, axis=0)
            y_time = np.fft.irfft(y_spec, n=n_fft)
            y_out[m * block_size : (m + 1) * block_size] = y_time[block_size:]

    return y_out[:n_sig]


def _compute_erle_db(true_echo: np.ndarray, est_echo: np.ndarray, eps: float = 1e-12) -> float:
    """True echo return loss enhancement: 10*log10(E[y_echo^2] / E[(y_echo - y_hat)^2])."""
    echo_pow = float(np.sum(true_echo ** 2))
    res_pow = float(np.sum((true_echo - est_echo) ** 2))
    if echo_pow <= eps:
        return 0.0
    return float(10.0 * math.log10(echo_pow / max(res_pow, eps)))


_RFFT_MAT_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_rfft_operators(block_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached exact DFT operators for 2B Overlap-Save and causal gradient projection."""
    cached = _RFFT_MAT_CACHE.get(block_size)
    if cached is not None:
        return cached
    n_fft = 2 * block_size
    n_bins = block_size + 1
    k = np.arange(n_bins, dtype=np.float64)[:, None]
    n = np.arange(n_fft, dtype=np.float64)[None, :]
    w_fwd = np.exp(-2j * np.pi * k * n / float(n_fft))  # (n_bins, 2B)
    w_inv = w_fwd.conj().T / float(n_fft)               # (2B, n_bins)
    w_inv[:, 1:-1] *= 2.0
    w_inv_last_b = w_inv[block_size:, :]                # (B, n_bins) for Overlap-Save tail
    w_fwd_last_b = w_fwd[:, block_size:]                # (n_bins, B) for [0_B, e_blk]
    # Exact causal constraint: irfft(G)[:B] = (G @ w_inv_first_b_t).real, then rfft([g, 0_B]) = g @ w_fwd_first_b_t
    w_inv_first_b_t = w_inv[:block_size, :].T.copy()    # (n_bins, B)
    w_fwd_first_b_t = w_fwd[:, :block_size].T.copy()    # (B, n_bins)
    ops = (w_fwd, w_inv_last_b, w_fwd_last_b, w_inv_first_b_t, w_fwd_first_b_t)
    _RFFT_MAT_CACHE[block_size] = ops
    return ops


def pbfdaf_aec_run(
    far_end: np.ndarray,
    mic: np.ndarray,
    *,
    block_size: int = 64,
    n_partitions: int = 4,
    step_size: float = 0.5,
    power_smooth: float = 0.85,
    reg: float = 1e-4,
    enable_dtd: bool = True,
    dtd_threshold: float = 0.5,
    dtd_hangover_blocks: int = 2,
    true_echo: np.ndarray | None = None,
) -> dict[str, object]:
    """Run constrained-gradient PBFDAF AEC with optional Geigel Double-Talk Detector.

    Parameters
    ----------
    far_end : 1D array
        Loudspeaker reference signal ``x[n]``.
    mic : 1D array
        Microphone signal ``d[n] = echo[n] + near_end[n] + noise[n]``.
    block_size : int
        Block length ``B`` (FFT length is ``2B`` for 50% overlap-save).
    n_partitions : int
        Number of frequency-domain filter partitions ``P`` (tail length ``L = P*B``).
    step_size : float
        Normalized frequency-domain NLMS step size ``mu`` in ``(0, 1]``.
    enable_dtd : bool
        When True, freezes weight updates whenever Geigel ratio exceeds ``dtd_threshold``.
    true_echo : optional 1D array
        Ground-truth echo component for computing clean true-echo ERLE during double-talk.
    """
    x_arr = np.asarray(far_end, dtype=np.float64)
    d_arr = np.asarray(mic, dtype=np.float64)
    if x_arr.ndim != 1 or d_arr.ndim != 1 or x_arr.size != d_arr.size or x_arr.size == 0:
        raise ValueError("far_end and mic must be non-empty 1D arrays of equal length")
    if block_size < 2 or n_partitions < 1:
        raise ValueError("invalid block_size or n_partitions")

    n_sig = x_arr.size
    n_fft = 2 * block_size
    n_bins = block_size + 1
    filter_len = n_partitions * block_size
    n_blocks = int(math.ceil(n_sig / float(block_size)))

    x_pad = np.zeros(n_blocks * block_size, dtype=np.float64)
    d_pad = np.zeros(n_blocks * block_size, dtype=np.float64)
    x_pad[:n_sig] = x_arr
    d_pad[:n_sig] = d_arr

    # Adaptive weights W[p, k] and input spectral delay line X[p, k].
    weights = np.zeros((n_partitions, n_bins), dtype=np.complex128)
    x_delay = np.zeros((n_partitions, n_bins), dtype=np.complex128)
    psd = np.full(n_bins, reg, dtype=np.float64)

    prev_x = np.zeros(block_size, dtype=np.float64)
    far_ring = np.zeros(filter_len, dtype=np.float64)

    y_est = np.zeros(n_blocks * block_size, dtype=np.float64)
    error_sig = np.zeros(n_blocks * block_size, dtype=np.float64)
    dtd_flags = np.zeros(n_blocks, dtype=bool)
    geigel_ratios = np.zeros(n_blocks, dtype=np.float64)

    use_matmul = block_size <= 64
    if use_matmul:
        w_fwd, w_inv_last_b, w_fwd_last_b, w_inv_first_b_t, w_fwd_first_b_t = _get_rfft_operators(block_size)
    else:
        e_2b = np.zeros(n_fft, dtype=np.float64)
        grad_2b = np.zeros((n_partitions, n_fft), dtype=np.float64)

    x_2b = np.zeros(n_fft, dtype=np.float64)
    hangover = 0

    for m in range(n_blocks):
        s0 = m * block_size
        s1 = s0 + block_size
        x_blk = x_pad[s0:s1]
        d_blk = d_pad[s0:s1]

        # Shift far-end time ring buffer for Geigel DTD span L = P * B.
        if n_partitions > 1:
            far_ring[:-block_size] = far_ring[block_size:]
        far_ring[-block_size:] = x_blk

        # 2B Overlap-Save echo prediction.
        x_2b[:block_size] = prev_x
        x_2b[block_size:] = x_blk
        prev_x = x_blk
        if n_partitions > 1:
            x_delay[1:] = x_delay[:-1]

        if use_matmul:
            x_delay[0] = w_fwd @ x_2b
            y_spec = np.sum(weights * x_delay, axis=0)
            y_blk = (w_inv_last_b @ y_spec).real
        else:
            x_delay[0] = np.fft.rfft(x_2b, n=n_fft)
            y_spec = np.sum(weights * x_delay, axis=0)
            y_blk = np.fft.irfft(y_spec, n=n_fft)[block_size:]

        e_blk = d_blk - y_blk
        y_est[s0:s1] = y_blk
        error_sig[s0:s1] = e_blk

        # Geigel Double-Talk Detector: max|d_block| / max|x_{n..n-L+1}|.
        far_peak = float(np.max(np.abs(far_ring)))
        mic_peak = float(np.max(np.abs(d_blk)))
        ratio = mic_peak / (far_peak + 1e-12)
        geigel_ratios[m] = ratio

        is_dt = False
        if enable_dtd:
            if ratio > dtd_threshold:
                hangover = dtd_hangover_blocks
                is_dt = True
            elif hangover > 0:
                hangover -= 1
                is_dt = True
        dtd_flags[m] = is_dt

        # Smoothed total far-end power across all partitions.
        inst_pow = np.sum(x_delay.real * x_delay.real + x_delay.imag * x_delay.imag, axis=0)
        psd = power_smooth * psd + (1.0 - power_smooth) * inst_pow

        if not is_dt:
            if use_matmul:
                e_spec = w_fwd_last_b @ e_blk
                norm_e = (step_size * e_spec) / (psd + reg)
                grad_spec = norm_e[None, :] * np.conj(x_delay)
                grad_time = (grad_spec @ w_inv_first_b_t).real
                weights += grad_time @ w_fwd_first_b_t
            else:
                e_2b[block_size:] = e_blk
                e_spec = np.fft.rfft(e_2b, n=n_fft)
                norm_e = (step_size * e_spec) / (psd + reg)
                grad_spec = norm_e[None, :] * np.conj(x_delay)
                grad_2b[:, :block_size] = np.fft.irfft(grad_spec, n=n_fft, axis=1)[:, :block_size]
                weights += np.fft.rfft(grad_2b, n=n_fft, axis=1)

    # Reconstruct time-domain impulse response from partitioned weights.
    w_time = np.fft.irfft(weights, n=n_fft, axis=1)[:, :block_size].reshape(-1)

    y_est_out = y_est[:n_sig]
    err_out = error_sig[:n_sig]

    result: dict[str, object] = {
        "echo_est": y_est_out,
        "error": err_out,
        "weights_time": w_time,
        "dtd_flags": dtd_flags,
        "dtd_frozen_blocks": int(np.sum(dtd_flags)),
        "geigel_ratios": geigel_ratios,
    }
    if true_echo is not None:
        te = np.asarray(true_echo, dtype=np.float64)
        result["overall_erle_db"] = _compute_erle_db(te, y_est_out)
    else:
        result["overall_erle_db"] = _compute_erle_db(d_arr, y_est_out)
    return result


def run_demo() -> dict[str, object]:
    """Run G26 2B Overlap-Save exactness check and DTD freeze vs divergence demo."""
    rng = np.random.default_rng(7)
    block_size = 32
    n_partitions = 2
    filter_len = block_size * n_partitions

    # Synthetic room echo path (attenuated causal RIR, peak gain < 0.35 so Geigel tau=0.5 separates echo vs DT).
    t_idx = np.arange(filter_len, dtype=np.float64)
    h_true = rng.normal(0.0, 1.0, size=filter_len) * np.exp(-t_idx / 20.0)
    h_true *= 0.28 / max(float(np.sum(np.abs(h_true))), 1e-12)

    # 1. Exactness check of 2B Overlap-Save linear convolution vs np.convolve.
    x_probe = rng.normal(0.0, 1.0, size=256)
    y_os = overlap_save_linear_conv(x_probe, h_true, block_size=block_size)
    y_ref = np.convolve(x_probe, h_true)[: x_probe.size]
    conv_max_err = float(np.max(np.abs(y_os - y_ref)))

    # 2. Three-phase AEC scenario:
    # Phase 1 (blocks 0..23): far-end only -> converge (> 30 dB)
    # Phase 2 (blocks 24..35): strong near-end double-talk barge-in
    # Phase 3 (blocks 36..41): post-barge-in far-end only -> measure residual ERLE
    n_blocks = 42
    n_samples = n_blocks * block_size
    far_end = rng.normal(0.0, 0.5, size=n_samples)
    true_echo = overlap_save_linear_conv(far_end, h_true, block_size=block_size)

    near_end = np.zeros(n_samples, dtype=np.float64)
    dt_start = 24 * block_size
    dt_end = 36 * block_size
    t_dt = np.arange(dt_end - dt_start, dtype=np.float64) / 16000.0
    near_end[dt_start:dt_end] = 1.6 * np.sin(2.0 * np.pi * 320.0 * t_dt) + rng.normal(
        0.0, 0.45, size=dt_end - dt_start
    )

    mic = true_echo + near_end + rng.normal(0.0, 1e-4, size=n_samples)

    with_dtd = pbfdaf_aec_run(
        far_end,
        mic,
        block_size=block_size,
        n_partitions=n_partitions,
        step_size=0.70,
        power_smooth=0.70,
        enable_dtd=True,
        dtd_threshold=0.5,
        true_echo=true_echo,
    )
    without_dtd = pbfdaf_aec_run(
        far_end,
        mic,
        block_size=block_size,
        n_partitions=n_partitions,
        step_size=0.70,
        power_smooth=0.70,
        enable_dtd=False,
        true_echo=true_echo,
    )

    p1 = slice(18 * block_size, 24 * block_size)
    p2 = slice(dt_start, dt_end)
    p3 = slice(dt_end, n_samples)

    erle_converged_db = _compute_erle_db(true_echo[p1], with_dtd["echo_est"][p1])
    erle_dt_with_dtd = _compute_erle_db(true_echo[p2], with_dtd["echo_est"][p2])
    erle_dt_without_dtd = _compute_erle_db(true_echo[p2], without_dtd["echo_est"][p2])
    erle_post_with_dtd = _compute_erle_db(true_echo[p3], with_dtd["echo_est"][p3])
    erle_post_without_dtd = _compute_erle_db(true_echo[p3], without_dtd["echo_est"][p3])

    return {
        "kernel_id": "G26",
        "overlap_save_max_err": conv_max_err,
        "erle_converged_db": erle_converged_db,
        "erle_during_dt_with_dtd_db": erle_dt_with_dtd,
        "erle_during_dt_without_dtd_db": erle_dt_without_dtd,
        "erle_post_dt_with_dtd_db": erle_post_with_dtd,
        "erle_post_dt_without_dtd_db": erle_post_without_dtd,
        "dtd_frozen_blocks": int(with_dtd["dtd_frozen_blocks"]),
        "dtd_erle_gain_db": erle_dt_with_dtd - erle_dt_without_dtd,
    }


__all__ = [
    "overlap_save_linear_conv",
    "pbfdaf_aec_run",
    "run_demo",
]
