"""G26 (Ch18): WebRTC AEC3 Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF),
GCC-PHAT Delay Estimator, Main+Shadow Dual-Filter Takeover, and Wiener NLP + CNG.

Demonstrates:
- Exact 2B Overlap-Save partitioned linear convolution matching time-domain
  ``np.convolve`` to machine precision (``< 1e-12``).
- GCC-PHAT coarse acoustic delay estimator (``aec3_delay_estimator_gcc``).
- Constrained-gradient PBFDAF echo cancellation with Geigel DTD (``pbfdaf_aec_run``).
- WebRTC AEC3 Main+Shadow dual-filter competitive takeover (``aec3_main_shadow_run``):
  Shadow adapts continuously with aggressive step size and atomically overwrites Main
  weights whenever its residual error beats Main, rapidly recovering ERLE after sudden
  RIR echo-path changes even when single-filter Geigel DTD freezes permanently.
- Post-filter coherence-based Wiener Nonlinear Processor + Comfort Noise Generator
  (``aec3_nlp_wiener_cng``).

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


def aec3_delay_estimator_gcc(
    far_end: np.ndarray,
    mic_signal: np.ndarray,
    max_lag: int = 256,
    *,
    causal_only: bool = False,
    eps: float = 1e-12,
) -> dict[str, object]:
    """Estimate coarse loudspeaker-to-microphone acoustic delay via GCC-PHAT.

    Sign convention:
        If ``mic_signal[n] = far_end[n - d]`` (positive causal acoustic delay ``d >= 0``),
        the returned ``delay_samples`` equals ``+d``.
    """
    x_arr = np.asarray(far_end, dtype=np.float64)
    d_arr = np.asarray(mic_signal, dtype=np.float64)
    if x_arr.ndim != 1 or d_arr.ndim != 1 or x_arr.size == 0 or d_arr.size == 0:
        raise ValueError("far_end and mic_signal must be non-empty 1D arrays")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(d_arr))):
        raise ValueError("far_end and mic_signal must contain finite values")
    if max_lag < 0:
        raise ValueError("max_lag must be >= 0")

    n_min = min(x_arr.size, d_arr.size)
    lag_bound = min(int(max_lag), n_min - 1)
    n_lin = x_arr.size + d_arr.size - 1
    n_fft = 1 << (max(n_lin - 1, 1).bit_length())

    x_spec = np.fft.rfft(x_arr, n=n_fft)
    d_spec = np.fft.rfft(d_arr, n=n_fft)
    cross = d_spec * np.conj(x_spec)
    mag = np.abs(cross)
    cross_phat = np.where(mag > float(eps), cross / (mag + float(eps)), 0.0 + 0.0j)
    cc_full = np.fft.irfft(cross_phat, n=n_fft)

    if causal_only:
        lags = np.arange(0, lag_bound + 1, dtype=np.int64)
        gcc_vals = cc_full[: lag_bound + 1].copy()
    else:
        lags = np.arange(-lag_bound, lag_bound + 1, dtype=np.int64)
        if lag_bound > 0:
            gcc_vals = np.concatenate([cc_full[n_fft - lag_bound :], cc_full[: lag_bound + 1]])
        else:
            gcc_vals = cc_full[:1].copy()

    best_idx = int(np.argmax(gcc_vals))
    delay_samples = int(lags[best_idx])
    peak_val = float(gcc_vals[best_idx])

    causal_vals = cc_full[: lag_bound + 1]
    causal_delay = int(np.argmax(causal_vals))
    mean_abs = float(np.mean(np.abs(gcc_vals))) + float(eps)

    return {
        "delay_samples": delay_samples,
        "causal_delay_samples": causal_delay,
        "peak_value": peak_val,
        "peak_to_mean_ratio": float(peak_val / mean_abs),
        "lags": lags,
        "gcc_phat": gcc_vals,
    }


def aec3_main_shadow_run(
    far_end: np.ndarray,
    mic: np.ndarray,
    *,
    block_size: int = 64,
    n_partitions: int = 4,
    mu_main: float = 0.35,
    mu_shadow: float = 0.75,
    power_smooth: float = 0.80,
    err_smooth: float = 0.75,
    reg: float = 1e-4,
    enable_main_dtd: bool = True,
    dtd_threshold: float = 0.5,
    dtd_hangover_blocks: int = 2,
    takeover_ratio: float = 0.75,
    takeover_hold_blocks: int = 2,
    shadow_reset_ratio: float = 2.5,
    true_echo: np.ndarray | None = None,
) -> dict[str, object]:
    """Run WebRTC AEC3 Main+Shadow dual-filter PBFDAF with competitive atomic takeover.

    Architecture:
    - **Main filter** uses conservative step ``mu_main`` and optional Geigel DTD freeze
      to remain stable during near-end double-talk.
    - **Shadow filter** uses aggressive step ``mu_shadow`` and **never** freezes under
      Geigel DTD, continuously tracking sudden RIR / acoustic-path changes.
    - Whenever Shadow's smoothed residual error drops below ``takeover_ratio * err_main``
      (and genuinely cancels microphone energy) for ``takeover_hold_blocks`` consecutive
      blocks, Shadow atomically copies its frequency-domain weights into Main.
    - If Shadow diverges badly during double-talk while Main cancels well, Shadow is
      reset back to Main's weights.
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

    w_main = np.zeros((n_partitions, n_bins), dtype=np.complex128)
    w_shadow = np.zeros((n_partitions, n_bins), dtype=np.complex128)
    x_delay = np.zeros((n_partitions, n_bins), dtype=np.complex128)
    psd = np.full(n_bins, reg, dtype=np.float64)

    prev_x = np.zeros(block_size, dtype=np.float64)
    far_ring = np.zeros(filter_len, dtype=np.float64)

    y_main_out = np.zeros(n_blocks * block_size, dtype=np.float64)
    e_main_out = np.zeros(n_blocks * block_size, dtype=np.float64)
    y_shadow_out = np.zeros(n_blocks * block_size, dtype=np.float64)
    e_shadow_out = np.zeros(n_blocks * block_size, dtype=np.float64)
    main_dtd_flags = np.zeros(n_blocks, dtype=bool)
    takeover_blocks: list[int] = []
    shadow_reset_blocks: list[int] = []

    use_matmul = block_size <= 64
    if use_matmul:
        w_fwd, w_inv_last_b, w_fwd_last_b, w_inv_first_b_t, w_fwd_first_b_t = _get_rfft_operators(
            block_size
        )
    else:
        e_2b = np.zeros(n_fft, dtype=np.float64)
        grad_2b = np.zeros((n_partitions, n_fft), dtype=np.float64)

    x_2b = np.zeros(n_fft, dtype=np.float64)
    hangover = 0
    err_main_ema = 1e-6
    err_shadow_ema = 1e-6
    mic_ema = 1e-6
    far_ema = 1e-6
    shadow_win_streak = 0

    def _pbfdaf_update(weights: np.ndarray, err_blk: np.ndarray, mu: float) -> None:
        if use_matmul:
            e_spec = w_fwd_last_b @ err_blk
            norm_e = (mu * e_spec) / (psd + reg)
            grad_spec = norm_e[None, :] * np.conj(x_delay)
            grad_time = (grad_spec @ w_inv_first_b_t).real
            weights += grad_time @ w_fwd_first_b_t
        else:
            e_2b[block_size:] = err_blk
            e_spec = np.fft.rfft(e_2b, n=n_fft)
            norm_e = (mu * e_spec) / (psd + reg)
            grad_spec = norm_e[None, :] * np.conj(x_delay)
            grad_2b[:, :block_size] = np.fft.irfft(grad_spec, n=n_fft, axis=1)[:, :block_size]
            weights += np.fft.rfft(grad_2b, n=n_fft, axis=1)

    for m in range(n_blocks):
        s0 = m * block_size
        s1 = s0 + block_size
        x_blk = x_pad[s0:s1]
        d_blk = d_pad[s0:s1]

        if n_partitions > 1:
            far_ring[:-block_size] = far_ring[block_size:]
        far_ring[-block_size:] = x_blk

        x_2b[:block_size] = prev_x
        x_2b[block_size:] = x_blk
        prev_x = x_blk
        if n_partitions > 1:
            x_delay[1:] = x_delay[:-1]

        if use_matmul:
            x_delay[0] = w_fwd @ x_2b
            y_main_blk = (w_inv_last_b @ np.sum(w_main * x_delay, axis=0)).real
            y_shad_blk = (w_inv_last_b @ np.sum(w_shadow * x_delay, axis=0)).real
        else:
            x_delay[0] = np.fft.rfft(x_2b, n=n_fft)
            y_main_blk = np.fft.irfft(np.sum(w_main * x_delay, axis=0), n=n_fft)[block_size:]
            y_shad_blk = np.fft.irfft(np.sum(w_shadow * x_delay, axis=0), n=n_fft)[block_size:]

        e_main_blk = d_blk - y_main_blk
        e_shad_blk = d_blk - y_shad_blk

        y_main_out[s0:s1] = y_main_blk
        e_main_out[s0:s1] = e_main_blk
        y_shadow_out[s0:s1] = y_shad_blk
        e_shadow_out[s0:s1] = e_shad_blk

        # Track smoothed block energies.
        e_m_pow = float(np.sum(e_main_blk * e_main_blk))
        e_s_pow = float(np.sum(e_shad_blk * e_shad_blk))
        d_pow = float(np.sum(d_blk * d_blk))
        x_pow = float(np.sum(x_blk * x_blk))
        err_main_ema = err_smooth * err_main_ema + (1.0 - err_smooth) * e_m_pow
        err_shadow_ema = err_smooth * err_shadow_ema + (1.0 - err_smooth) * e_s_pow
        mic_ema = err_smooth * mic_ema + (1.0 - err_smooth) * d_pow
        far_ema = err_smooth * far_ema + (1.0 - err_smooth) * x_pow

        # Geigel DTD applies ONLY to Main filter; Shadow adapts unconditionally.
        far_peak = float(np.max(np.abs(far_ring)))
        mic_peak = float(np.max(np.abs(d_blk)))
        ratio = mic_peak / (far_peak + 1e-12)
        is_dt = False
        if enable_main_dtd:
            if ratio > dtd_threshold:
                hangover = dtd_hangover_blocks
                is_dt = True
            elif hangover > 0:
                hangover -= 1
                is_dt = True
        main_dtd_flags[m] = is_dt

        inst_pow = np.sum(x_delay.real * x_delay.real + x_delay.imag * x_delay.imag, axis=0)
        psd = power_smooth * psd + (1.0 - power_smooth) * inst_pow

        # Shadow always adapts; Main adapts conservatively when not frozen by DTD.
        _pbfdaf_update(w_shadow, e_shad_blk, float(mu_shadow))
        if not is_dt:
            _pbfdaf_update(w_main, e_main_blk, float(mu_main))

        # Competitive atomic takeover check (Shadow -> Main) or divergence reset (Main -> Shadow).
        if far_ema > 1e-7:
            shadow_wins = (
                err_shadow_ema < float(takeover_ratio) * err_main_ema
                and err_shadow_ema < 0.90 * mic_ema
            )
            if shadow_wins:
                shadow_win_streak += 1
                if shadow_win_streak >= int(takeover_hold_blocks):
                    w_main[:] = w_shadow.copy()
                    err_main_ema = err_shadow_ema
                    takeover_blocks.append(m)
                    shadow_win_streak = 0
            else:
                shadow_win_streak = 0
                if (
                    err_shadow_ema > float(shadow_reset_ratio) * err_main_ema
                    and err_main_ema < 0.50 * mic_ema
                ):
                    w_shadow[:] = w_main.copy()
                    err_shadow_ema = err_main_ema
                    shadow_reset_blocks.append(m)

    w_main_time = np.fft.irfft(w_main, n=n_fft, axis=1)[:, :block_size].reshape(-1)
    w_shadow_time = np.fft.irfft(w_shadow, n=n_fft, axis=1)[:, :block_size].reshape(-1)
    y_m = y_main_out[:n_sig]
    e_m = e_main_out[:n_sig]
    y_s = y_shadow_out[:n_sig]
    e_s = e_shadow_out[:n_sig]

    ref_echo = d_arr if true_echo is None else np.asarray(true_echo, dtype=np.float64)
    return {
        "echo_est": y_m,
        "error": e_m,
        "shadow_echo_est": y_s,
        "shadow_error": e_s,
        "weights_main_time": w_main_time,
        "weights_shadow_time": w_shadow_time,
        "main_dtd_flags": main_dtd_flags,
        "takeover_blocks": takeover_blocks,
        "takeover_count": len(takeover_blocks),
        "shadow_reset_blocks": shadow_reset_blocks,
        "overall_erle_db": _compute_erle_db(ref_echo, y_m),
        "shadow_erle_db": _compute_erle_db(ref_echo, y_s),
    }


def aec3_nlp_wiener_cng(
    error_signal: np.ndarray,
    echo_est: np.ndarray,
    *,
    n_fft: int = 256,
    hop_length: int = 128,
    over_subtraction: float = 1.5,
    min_gain: float = 0.05,
    cng_level: float = 1e-3,
    smooth: float = 0.7,
    seed: int = 0,
    eps: float = 1e-12,
) -> dict[str, object]:
    """Post-filter AEC3 coherence-based Wiener NLP residual suppressor + Comfort Noise Generator.

    Uses squared spectral coherence ``gamma^2(t, f) = |S_ey|^2 / (S_ee * S_yy)`` between
    linear-AEC error ``e[n]`` and estimated echo ``y_hat[n]`` to estimate residual echo
    PSD without attenuating uncorrelated near-end speech:
    ``G(t, f) = clip(1 - over_subtraction * gamma^2(t, f), min_gain, 1.0)``.
    When strong suppression occurs (``G < 1``), injects low-level comfort noise scaled by
    ``cng_level * sqrt(1 - G^2)`` to prevent abrupt dead-air pumping.
    """
    e_arr = np.asarray(error_signal, dtype=np.float64)
    y_arr = np.asarray(echo_est, dtype=np.float64)
    if e_arr.ndim != 1 or y_arr.ndim != 1 or e_arr.size != y_arr.size or e_arr.size == 0:
        raise ValueError("error_signal and echo_est must be non-empty 1D arrays of equal length")
    if not (np.all(np.isfinite(e_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("error_signal and echo_est must be finite")
    if n_fft < 8 or hop_length < 1 or hop_length > n_fft:
        raise ValueError("invalid n_fft or hop_length")
    if not (0.0 <= min_gain <= 1.0):
        raise ValueError("min_gain must lie in [0, 1]")

    n_sig = e_arr.size
    win = np.hanning(n_fft + 1)[:-1]
    pad_len = max(n_fft, int(math.ceil(max(n_sig - n_fft, 0) / float(hop_length))) * hop_length + n_fft)
    e_pad = np.zeros(pad_len, dtype=np.float64)
    y_pad = np.zeros(pad_len, dtype=np.float64)
    e_pad[:n_sig] = e_arr
    y_pad[:n_sig] = y_arr

    n_frames = 1 + (pad_len - n_fft) // hop_length
    n_bins = n_fft // 2 + 1
    rng = np.random.default_rng(int(seed))

    s_ee = np.zeros(n_bins, dtype=np.float64)
    s_yy = np.zeros(n_bins, dtype=np.float64)
    s_ey = np.zeros(n_bins, dtype=np.complex128)
    gains = np.ones((n_frames, n_bins), dtype=np.float64)

    suppressed_acc = np.zeros(pad_len, dtype=np.float64)
    cng_acc = np.zeros(pad_len, dtype=np.float64)
    win_acc = np.zeros(pad_len, dtype=np.float64)

    alpha = float(smooth)
    w_sq = 1.0
    for t in range(n_frames):
        s0 = t * hop_length
        s1 = s0 + n_fft
        ef = np.fft.rfft(e_pad[s0:s1] * win, n=n_fft)
        yf = np.fft.rfft(y_pad[s0:s1] * win, n=n_fft)

        p_e = ef.real * ef.real + ef.imag * ef.imag
        p_y = yf.real * yf.real + yf.imag * yf.imag
        cross_ey = ef * np.conj(yf)
        if t == 0:
            s_ee = p_e.copy()
            s_yy = p_y.copy()
            s_ey = cross_ey.copy()
            w_sq = 1.0
        else:
            s_ee = alpha * s_ee + (1.0 - alpha) * p_e
            s_yy = alpha * s_yy + (1.0 - alpha) * p_y
            s_ey = alpha * s_ey + (1.0 - alpha) * cross_ey
            w_sq = (alpha * alpha) * w_sq + (1.0 - alpha) * (1.0 - alpha)

        coh_sq = (s_ey.real * s_ey.real + s_ey.imag * s_ey.imag) / (s_ee * s_yy + float(eps))
        coh_sq = np.clip(coh_sq, 0.0, 1.0)
        # Subtract exact finite-sample EMA coherence noise floor w_sq = sum_i w_i^2.
        if w_sq >= 0.999:
            coh_eff = np.zeros_like(coh_sq)
        else:
            coh_eff = np.clip((coh_sq - w_sq) / (1.0 - w_sq), 0.0, 1.0)
        g_t = np.clip(1.0 - float(over_subtraction) * coh_eff, float(min_gain), 1.0)
        gains[t] = g_t

        frame_sup = np.fft.irfft(ef * g_t, n=n_fft) * win
        suppressed_acc[s0:s1] += frame_sup

        if cng_level > 0.0:
            cng_scale = np.sqrt(np.maximum(0.0, 1.0 - g_t * g_t))
            noise_time = rng.normal(0.0, float(cng_level), size=n_fft)
            noise_spec = np.fft.rfft(noise_time * win, n=n_fft) * cng_scale
            cng_acc[s0:s1] += np.fft.irfft(noise_spec, n=n_fft) * win

        win_acc[s0:s1] += win * win

    norm = np.maximum(win_acc, float(eps))
    suppressed = (suppressed_acc / norm)[:n_sig]
    cng_sig = (cng_acc / norm)[:n_sig]
    output = suppressed + cng_sig

    in_pow = float(np.sum(e_arr * e_arr))
    sup_pow = float(np.sum(suppressed * suppressed))
    suppression_db = (
        float(10.0 * math.log10(in_pow / max(sup_pow, float(eps)))) if in_pow > float(eps) else 0.0
    )

    return {
        "output": output,
        "suppressed_no_cng": suppressed,
        "cng_signal": cng_sig,
        "wiener_gains": gains,
        "mean_gain": float(np.mean(gains)),
        "suppression_db": suppression_db,
    }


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
    "aec3_delay_estimator_gcc",
    "aec3_main_shadow_run",
    "aec3_nlp_wiener_cng",
    "overlap_save_linear_conv",
    "pbfdaf_aec_run",
    "run_demo",
]
