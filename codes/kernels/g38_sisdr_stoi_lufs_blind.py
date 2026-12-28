"""G38 (Ch31): Scale-invariant SI-SDR, short-time STOI, ITU-R BS.1770 K-weighted gated LUFS & AR-01.

Pure-NumPy standalone teaching kernel demonstrating:
1. Scale-invariant SDR (SI-SDR): worked example ``s=[2, 0], s_hat=[4, 2] -> alpha=2.0,
   SI-SDR = 10*log10(4) ~= 6.0206 dB`` with exact 10x scaling invariance (``< 1e-12``).
2. Short-time objective intelligibility proxy (STOI, Taal et al. 2011) in 1/3-octave
   bands with SDR-clipped segment Pearson correlation.
3. ITU-R BS.1770-4 K-weighted two-stage gated loudness (absolute ``-70 LUFS`` + relative
   ``-10 dB`` gate) showing exact rejection of ``-30 dB`` silent/noise windows.
4. ``AR-01`` audio-blind gain gate distinguishing true acoustic grounding from text shortcuts.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_si_sdr(
    reference: Sequence[float] | np.ndarray,
    estimate: Sequence[float] | np.ndarray,
    zero_mean: bool = False,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute scale-invariant signal-to-distortion ratio (SI-SDR) in dB.

    Formula:
        ``alpha = <s_hat, s> / ||s||^2``
        ``s_target = alpha * s``, ``e_noise = s_hat - s_target``
        ``SI-SDR = 10 * log10(||s_target||^2 / ||e_noise||^2)``

    Worked example (``zero_mean=False``):
        ``s = [2, 0], s_hat = [4, 2]`` -> ``alpha = 2.0``, ``s_target = [4, 0]``,
        ``e_noise = [0, 2]``, ``SI-SDR = 10 * log10(16 / 4) = 6.0205999... dB``.
    """
    s = np.asarray(reference, dtype=np.float64).ravel()
    s_hat = np.asarray(estimate, dtype=np.float64).ravel()
    if s.size == 0 or s.shape != s_hat.shape:
        raise ValueError("reference and estimate must be non-empty 1-D arrays of equal length.")

    if zero_mean:
        s = s - np.mean(s)
        s_hat = s_hat - np.mean(s_hat)

    ref_energy = float(np.dot(s, s))
    if ref_energy <= 0.0:
        raise ValueError("reference signal must have strictly positive energy.")

    alpha = float(np.dot(s_hat, s) / ref_energy)
    s_target = alpha * s
    e_noise = s_hat - s_target
    target_energy = float(np.dot(s_target, s_target))
    noise_energy = float(np.dot(e_noise, e_noise))

    si_sdr_db = float(10.0 * np.log10((target_energy + eps) / (noise_energy + eps)))
    return {
        "alpha": alpha,
        "si_sdr_db": si_sdr_db,
        "target_energy": target_energy,
        "noise_energy": noise_energy,
    }


def compute_stoi_proxy(
    reference: Sequence[float] | np.ndarray,
    estimate: Sequence[float] | np.ndarray,
    fs: int = 10000,
    frame_len: int = 256,
    hop: int = 128,
    n_bands: int = 15,
    n_frames_seg: int = 30,
    beta_db: float = -15.0,
) -> float:
    """Compute short-time objective intelligibility (STOI) over 1/3-octave envelopes.

    Implements Taal et al. (2011) short-time envelope correlation:
    1. Hann-windowed STFT with 50% overlap.
    2. 15 one-third-octave bands starting at 150 Hz.
    3. Normalization & lower-SDR clipping (``beta_db = -15 dB``) per ``N``-frame segment.
    4. Mean Pearson correlation across all active bands and segments.
    """
    x = np.asarray(reference, dtype=np.float64).ravel()
    y = np.asarray(estimate, dtype=np.float64).ravel()
    if x.size < frame_len or x.shape != y.shape:
        raise ValueError(f"Signals must have equal length >= frame_len ({frame_len}).")

    n_frames = 1 + (x.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = np.hanning(frame_len)
    X_spec = np.abs(np.fft.rfft(x[idx] * win, axis=-1)) ** 2  # (T, F)
    Y_spec = np.abs(np.fft.rfft(y[idx] * win, axis=-1)) ** 2  # (T, F)

    # 1/3-octave filterbank matrix (n_bands, F)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / float(fs))
    f_center = 150.0 * (2.0 ** (np.arange(n_bands) / 3.0))
    f_low = f_center * (2.0 ** (-1.0 / 6.0))
    f_high = f_center * (2.0 ** (1.0 / 6.0))
    fb = np.zeros((n_bands, freqs.size), dtype=np.float64)
    for b in range(n_bands):
        mask = (freqs >= f_low[b]) & (freqs < f_high[b])
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(freqs - f_center[b])))
            mask[nearest] = True
        fb[b, mask] = 1.0

    # Band RMS envelopes: shape (n_bands, T)
    X_env = np.sqrt(fb @ X_spec.T + 1e-24)
    Y_env = np.sqrt(fb @ Y_spec.T + 1e-24)

    seg_len = min(int(n_frames_seg), n_frames)
    if seg_len < 2:
        raise ValueError("Need at least 2 STFT frames to compute STOI correlation.")
    n_segs = n_frames - seg_len + 1
    clip_factor = 1.0 + 10.0 ** (-float(beta_db) / 20.0)

    # Vectorized segment extraction via stride-less fancy indexing: (n_bands, n_segs, seg_len)
    seg_idx = np.arange(seg_len)[None, :] + np.arange(n_segs)[:, None]
    X_seg = X_env[:, seg_idx]
    Y_seg = Y_env[:, seg_idx]

    x_norm = np.linalg.norm(X_seg, axis=-1, keepdims=True) + 1e-12
    y_norm = np.linalg.norm(Y_seg, axis=-1, keepdims=True) + 1e-12
    alpha = x_norm / y_norm
    Y_prime = np.minimum(alpha * Y_seg, clip_factor * X_seg)

    X_c = X_seg - np.mean(X_seg, axis=-1, keepdims=True)
    Y_c = Y_prime - np.mean(Y_prime, axis=-1, keepdims=True)
    denom = np.linalg.norm(X_c, axis=-1) * np.linalg.norm(Y_c, axis=-1)
    valid = denom > 1e-12
    if not np.any(valid):
        return 0.0
    corr = np.sum(X_c * Y_c, axis=-1)[valid] / denom[valid]
    return float(np.mean(corr))


def _k_weighting_biquads(fs: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return ITU-R BS.1770-4 Stage-1 (high-shelf) and Stage-2 (RLB high-pass) biquads."""
    if int(fs) == 48000:
        b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
        a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
        b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
        a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)
        return (b1, a1), (b2, a2)

    # Bilinear transform generalization (De Man 2018) matching BS.1770-4 at 48 kHz.
    fs_f = float(fs)
    # Stage 1: pre-filter high shelf
    db = 3.999843853973347
    f0 = 1681.974450955533
    q = 0.7071752369554196
    k = np.tan(np.pi * f0 / fs_f)
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array(
        [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        dtype=np.float64,
    )
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0], dtype=np.float64)

    # Stage 2: RLB high-pass
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k2 = np.tan(np.pi * f0_hp / fs_f)
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array(
        [
            1.0,
            2.0 * (k2 * k2 - 1.0) / (1.0 + k2 / q_hp + k2 * k2),
            (1.0 - k2 / q_hp + k2 * k2) / (1.0 + k2 / q_hp + k2 * k2),
        ],
        dtype=np.float64,
    )
    return (b1, a1), (b2, a2)


def _apply_k_weighting_fft(signal: np.ndarray, fs: int) -> np.ndarray:
    """Apply exact two-stage K-weighting IIR filter via zero-padded FFT convolution.

    Zero-padding past the Stage-2 RLB impulse decay tail (``>= 8192`` samples at 48 kHz)
    matches time-domain direct-form recursion to ``< 1e-13`` while running in sub-millisecond
    pure NumPy.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    (b1, a1), (b2, a2) = _k_weighting_biquads(fs)
    pad_tail = max(2048, int(0.20 * fs))
    n_fft = 1 << int(np.ceil(np.log2(x.size + pad_tail)))
    omega = 2.0 * np.pi * np.fft.rfftfreq(n_fft)
    z1 = np.exp(-1j * omega)
    z2 = z1 * z1
    h1 = (b1[0] + b1[1] * z1 + b1[2] * z2) / (a1[0] + a1[1] * z1 + a1[2] * z2)
    h2 = (b2[0] + b2[1] * z1 + b2[2] * z2) / (a2[0] + a2[1] * z1 + a2[2] * z2)
    y = np.fft.irfft(np.fft.rfft(x, n=n_fft) * (h1 * h2), n=n_fft)
    return y[: x.size]


def compute_gated_lufs(
    signal: Sequence[float] | np.ndarray,
    fs: int = 16000,
    block_sec: float = 0.4,
    overlap: float = 0.75,
    abs_gate_lufs: float = -70.0,
    rel_gate_db: float = -10.0,
) -> dict[str, object]:
    """Compute ITU-R BS.1770-4 K-weighted loudness with absolute & relative gating.

    Returns ungated, absolute-gated, and relative-gated LUFS alongside block-count
    diagnostics confirming how quiet windows (e.g. ``-30 dB`` below active speech) are
    rejected by the ``-10 dB`` relative gate.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    block_len = int(round(float(block_sec) * int(fs)))
    hop = max(1, int(round(block_len * (1.0 - float(overlap)))))
    if block_len <= 0 or x.size < block_len:
        raise ValueError(f"Signal length {x.size} must be >= one gating block ({block_len} samples).")

    y_k = _apply_k_weighting_fft(x, fs=int(fs))
    n_blocks = 1 + (y_k.size - block_len) // hop
    # Exact O(N) block mean-square via prefix sums (zero 2-D frame-copy overhead).
    csum = np.empty(y_k.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(y_k * y_k, out=csum[1:])
    starts = np.arange(n_blocks, dtype=np.int64) * hop
    block_ms = (csum[starts + block_len] - csum[starts]) / float(block_len)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_ms, 1e-24))

    ungated_lufs = float(-0.691 + 10.0 * np.log10(max(float(np.mean(block_ms)), 1e-24)))

    abs_keep = block_lufs > float(abs_gate_lufs)
    n_abs = int(np.sum(abs_keep))
    if n_abs == 0:
        return {
            "ungated_lufs": ungated_lufs,
            "abs_gated_lufs": -np.inf,
            "rel_threshold_lufs": -np.inf,
            "gated_lufs": -np.inf,
            "n_blocks_total": n_blocks,
            "n_blocks_abs_kept": 0,
            "n_blocks_rel_kept": 0,
            "n_blocks_rel_rejected": 0,
            "block_lufs": block_lufs,
        }

    abs_mean_ms = float(np.mean(block_ms[abs_keep]))
    abs_gated_lufs = float(-0.691 + 10.0 * np.log10(max(abs_mean_ms, 1e-24)))
    rel_threshold = abs_gated_lufs + float(rel_gate_db)

    rel_keep = abs_keep & (block_lufs > rel_threshold)
    n_rel = int(np.sum(rel_keep))
    if n_rel == 0:
        gated_lufs = abs_gated_lufs
    else:
        rel_mean_ms = float(np.mean(block_ms[rel_keep]))
        gated_lufs = float(-0.691 + 10.0 * np.log10(max(rel_mean_ms, 1e-24)))

    return {
        "ungated_lufs": ungated_lufs,
        "abs_gated_lufs": abs_gated_lufs,
        "rel_threshold_lufs": rel_threshold,
        "gated_lufs": gated_lufs,
        "n_blocks_total": n_blocks,
        "n_blocks_abs_kept": n_abs,
        "n_blocks_rel_kept": n_rel,
        "n_blocks_rel_rejected": n_abs - n_rel,
        "block_lufs": block_lufs,
    }


def ar01_audio_blind_gate(
    acc_with_audio: float,
    acc_audio_blind: float,
    min_gain: float = 0.10,
    max_blind_acc: float = 0.60,
) -> dict[str, object]:
    """Evaluate the ``AR-01`` audio-blind gain gate against text-shortcut benchmarks.

    Computes ``audio_gain = acc_with_audio - acc_audio_blind`` and normalized reliance
    ``audio_dependency_ratio = audio_gain / max(acc_with_audio, 1e-12)``.
    Passes only when ``audio_gain >= min_gain`` and ``acc_audio_blind <= max_blind_acc``.
    """
    a_aud = float(acc_with_audio)
    a_bld = float(acc_audio_blind)
    gain = a_aud - a_bld
    ratio = gain / max(a_aud, 1e-12)
    passed = bool((gain >= float(min_gain)) and (a_bld <= float(max_blind_acc)))
    return {
        "acc_with_audio": a_aud,
        "acc_audio_blind": a_bld,
        "audio_gain": gain,
        "audio_dependency_ratio": ratio,
        "passed": passed,
    }


def run_demo() -> dict[str, object]:
    """Run Ch31 SI-SDR (6.0206 dB + 10x invariance), STOI, gated LUFS (-30 dB window), and AR-01."""
    # 1. SI-SDR worked example + 10x scaling invariance
    s = np.array([2.0, 0.0], dtype=np.float64)
    s_hat = np.array([4.0, 2.0], dtype=np.float64)
    sdr1 = compute_si_sdr(s, s_hat)
    sdr10 = compute_si_sdr(s, 10.0 * s_hat)

    # 2. Short-time STOI proxy on modulated speech-like multi-tone
    rng = np.random.default_rng(202638)
    fs_stoi = 10000
    t_stoi = np.arange(4800, dtype=np.float64) / fs_stoi
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t_stoi)
    clean = env * (
        0.5 * np.sin(2.0 * np.pi * 350.0 * t_stoi)
        + 0.35 * np.sin(2.0 * np.pi * 1100.0 * t_stoi)
        + 0.25 * np.sin(2.0 * np.pi * 2600.0 * t_stoi)
    )
    noisy = clean + 0.15 * rng.standard_normal(clean.size)
    stoi_clean = compute_stoi_proxy(clean, clean, fs=fs_stoi)
    stoi_noisy = compute_stoi_proxy(clean, noisy, fs=fs_stoi)

    # 3. Gated LUFS: 0.8s active 1 kHz tone + 0.8s quiet window (-30 dB below active)
    fs_lufs = 8000
    t_seg = np.arange(int(0.8 * fs_lufs), dtype=np.float64) / fs_lufs
    active = 0.2 * np.sin(2.0 * np.pi * 1000.0 * t_seg)
    quiet = active * (10.0 ** (-30.0 / 20.0))  # -30 dB quiet window (still > -70 LUFS)
    combined = np.concatenate([active, quiet])
    lufs_active_only = compute_gated_lufs(active, fs=fs_lufs)
    lufs_combined = compute_gated_lufs(combined, fs=fs_lufs)

    # 4. AR-01 audio-blind gate
    ar01_grounded = ar01_audio_blind_gate(0.84, 0.32)
    ar01_shortcut = ar01_audio_blind_gate(0.84, 0.79)

    return {
        "kernel_id": "G38",
        "si_sdr_alpha": float(sdr1["alpha"]),
        "si_sdr_db": float(sdr1["si_sdr_db"]),
        "si_sdr_10x_diff": abs(float(sdr10["si_sdr_db"]) - float(sdr1["si_sdr_db"])),
        "stoi_clean": float(stoi_clean),
        "stoi_noisy": float(stoi_noisy),
        "lufs_active_only": float(lufs_active_only["gated_lufs"]),
        "lufs_combined_ungated": float(lufs_combined["ungated_lufs"]),
        "lufs_combined_gated": float(lufs_combined["gated_lufs"]),
        "lufs_rel_rejected_blocks": int(lufs_combined["n_blocks_rel_rejected"]),
        "ar01_grounded_passed": bool(ar01_grounded["passed"]),
        "ar01_shortcut_passed": bool(ar01_shortcut["passed"]),
    }


if __name__ == "__main__":
    print(run_demo())
