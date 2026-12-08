"""Chapter 0 pure-NumPy numerical core for Gates 1A, 1B, and 2 (zero GPU).

Every function implements one foundational mathematical primitive taught in
chapters/00_math-foundations.md with explicit array shapes and finite guards.
"""
from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------------------
# Gate 1A: Sampling, PCM/SQNR, Decibels, Softmax, Cross-Entropy, KL, PPL
# ---------------------------------------------------------------------------

def pcm_sqnr_db(bits: int) -> float:
    """Theoretical full-scale sinusoid SQNR in dB for uniform B-bit PCM."""
    if not isinstance(bits, int) or bits < 1:
        raise ValueError("bits must be a positive integer")
    return 6.020599913279624 * bits + 1.7609125905568124


def power_db(power_ratio: float) -> float:
    """Convert a strictly positive power ratio to decibels (10 log10)."""
    if power_ratio <= 0.0 or not math.isfinite(power_ratio):
        raise ValueError("power_ratio must be finite and strictly positive")
    return 10.0 * math.log10(power_ratio)


def amp_db(amp_ratio: float) -> float:
    """Convert a strictly positive equal-impedance amplitude ratio to dB (20 log10)."""
    if amp_ratio <= 0.0 or not math.isfinite(amp_ratio):
        raise ValueError("amp_ratio must be finite and strictly positive")
    return 20.0 * math.log10(amp_ratio)


def stable_softmax(logits: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature T_temp > 0."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and strictly positive")
    raw = np.asarray(logits)
    if np.iscomplexobj(raw):
        raise ValueError("logits must be finite real numbers")
    x = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("logits must be finite real numbers")
    with np.errstate(over="ignore", under="ignore"):
        shifted = (x - np.max(x, axis=axis, keepdims=True)) / temperature
        exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def cross_entropy(logits: np.ndarray, target_index: int) -> float:
    """Cross-entropy loss -log softmax(logits)[target_index] in nats."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("logits must be 1D")
    if not (0 <= target_index < x.shape[0]):
        raise ValueError("target_index out of bounds")
    m = float(np.max(x))
    log_z = m + math.log(float(np.sum(np.exp(x - m))))
    return float(log_z - x[target_index])


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Discrete KL divergence D_KL(p || q) in nats."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1:
        raise ValueError("p and q must be 1D arrays of identical shape")
    if np.any(p_arr < 0.0) or np.any(q_arr < 0.0):
        raise ValueError("probabilities must be non-negative")
    if not math.isclose(float(np.sum(p_arr)), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("p must sum to 1")
    if not math.isclose(float(np.sum(q_arr)), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("q must sum to 1")
    mask = p_arr > 0.0
    if np.any(q_arr[mask] <= 0.0):
        raise ValueError("q must be strictly positive wherever p > 0")
    return float(np.sum(p_arr[mask] * np.log(p_arr[mask] / q_arr[mask])))


def perplexity(mean_nll_nats: float) -> float:
    """Perplexity exp(mean_nll_nats)."""
    if not math.isfinite(mean_nll_nats):
        raise ValueError("mean_nll_nats must be finite")
    return math.exp(mean_nll_nats)


# ---------------------------------------------------------------------------
# Gate 1B: STFT/COLA, Mel Filterbank, Conv1D Receptive Field, Attention/GQA,
#          KV Cache Bytes, 1D RoPE & 3D TMRoPE
# ---------------------------------------------------------------------------

def hann_window(win_length: int, *, periodic: bool = True) -> np.ndarray:
    """Periodic (DFT-even) or symmetric Hann window."""
    if win_length < 2:
        raise ValueError("win_length must be >= 2")
    denom = win_length if periodic else (win_length - 1)
    n = np.arange(win_length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)


def stft_1d(signal: np.ndarray, n_fft: int = 400, hop_length: int = 160,
            win_length: int | None = None) -> np.ndarray:
    """Single-channel real STFT returning shape (n_fft // 2 + 1, n_frames)."""
    raw = np.asarray(signal)
    if raw.ndim != 1 or np.iscomplexobj(raw):
        raise ValueError("signal must be a 1D real array")
    x = np.asarray(raw, dtype=np.float64)
    wl = win_length or n_fft
    if wl > n_fft or hop_length < 1:
        raise ValueError("require 1 <= hop_length and win_length <= n_fft")
    if x.size < wl:
        raise ValueError("signal shorter than win_length")
    win = hann_window(wl, periodic=True)
    n_frames = 1 + (x.size - wl) // hop_length
    frames = np.zeros((n_frames, n_fft), dtype=np.float64)
    for ell in range(n_frames):
        start = ell * hop_length
        frames[ell, :wl] = x[start : start + wl] * win
    return np.fft.rfft(frames, n=n_fft, axis=1).T


def istft_1d(spec: np.ndarray, hop_length: int = 160, win_length: int | None = None,
             length: int | None = None) -> np.ndarray:
    """Overlap-add inverse STFT with squared-window COLA normalization."""
    s = np.asarray(spec, dtype=np.complex128)
    if s.ndim != 2:
        raise ValueError("spec must have shape (n_bins, n_frames)")
    n_fft = (s.shape[0] - 1) * 2
    wl = win_length or n_fft
    n_frames = s.shape[1]
    if n_frames < 1 or hop_length < 1 or wl > n_fft:
        raise ValueError("require n_frames >= 1, hop_length >= 1, and win_length <= n_fft")
    win = hann_window(wl, periodic=True)
    out_len = wl + hop_length * (n_frames - 1)
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    time_frames = np.fft.irfft(s.T, n=n_fft, axis=1)[:, :wl]
    for ell in range(n_frames):
        start = ell * hop_length
        y[start : start + wl] += time_frames[ell] * win
        wsum[start : start + wl] += win * win
    nz = wsum > 1e-12
    y[nz] /= wsum[nz]
    if length is not None:
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or int(length) < 0:
            raise ValueError("length must be a non-negative integer")
        target_len = int(length)
        if y.size > target_len:
            return y[:target_len]
        if y.size < target_len:
            return np.pad(y, (0, target_len - y.size), mode="constant")
    return y


def hz_to_mel_htk(freq_hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def mel_to_hz_htk(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int = 40,
                   f_min: float = 0.0, f_max: float | None = None) -> np.ndarray:
    """HTK triangular Mel filterbank of shape (n_mels, n_fft // 2 + 1)."""
    fmax = (sample_rate / 2.0) if f_max is None else f_max
    if not (0.0 <= f_min < fmax <= sample_rate / 2.0):
        raise ValueError("require 0 <= f_min < f_max <= fs / 2")
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    mel_pts = np.linspace(float(hz_to_mel_htk(f_min)), float(hz_to_mel_htk(fmax)), n_mels + 2)
    hz_pts = mel_to_hz_htk(mel_pts)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def log_mel_spectrogram(signal: np.ndarray, sample_rate: int = 16000, n_fft: int = 400,
                        hop_length: int = 160, n_mels: int = 40, eps: float = 1e-10) -> np.ndarray:
    """Log-Mel power spectrogram of shape (n_mels, n_frames)."""
    spec = stft_1d(signal, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    power = np.abs(spec) ** 2
    fb = mel_filterbank(sample_rate, n_fft, n_mels=n_mels)
    return np.log(np.maximum(fb @ power, eps))


def conv1d_receptive_field(layers: list[tuple[int, int, int]]) -> tuple[int, int]:
    """Return (cumulative_stride, receptive_field_samples) for [(kernel, stride, dilation), ...]."""
    rf = 1
    cum_stride = 1
    for k, s, d in layers:
        if k < 1 or s < 1 or d < 1:
            raise ValueError("kernel, stride, dilation must be >= 1")
        rf = rf + (k - 1) * d * cum_stride
        cum_stride *= s
    return cum_stride, rf


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, *, causal: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Single-head scaled dot-product self- or cross-attention.

    Shapes: q (T_q, d_k), k (T_k, d_k), v (T_k, d_v).
    Returns: (output (T_q, d_v), weights (T_q, T_k)).
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    d_k = q_arr.shape[-1]
    scores = (q_arr @ k_arr.T) / math.sqrt(d_k)
    if causal:
        t_q, t_k = scores.shape
        mask = np.triu(np.ones((t_q, t_k), dtype=bool), k=1)
        scores = np.where(mask, -1e30, scores)
    weights = stable_softmax(scores, axis=-1)
    return weights @ v_arr, weights


def gqa_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, *, causal: bool = False
) -> np.ndarray:
    """Grouped-Query Attention: q (H_q, T_q, d_k), k (H_kv, T_k, d_k), v (H_kv, T_k, d_v)."""
    h_q = q.shape[0]
    h_kv = k.shape[0]
    if h_q % h_kv != 0:
        raise ValueError("H_q must be divisible by H_kv")
    group = h_q // h_kv
    out = np.zeros((h_q, q.shape[1], v.shape[2]), dtype=np.float64)
    for h in range(h_q):
        kv_idx = h // group
        out[h], _ = scaled_dot_product_attention(q[h], k[kv_idx], v[kv_idx], causal=causal)
    return out


def kv_cache_bytes(
    n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int,
    batch_size: int = 1, bytes_per_elem: int = 2
) -> int:
    """Exact KV cache footprint in bytes: 2 * L * B * H_kv * S * d_h * b."""
    return 2 * n_layers * batch_size * n_kv_heads * seq_len * head_dim * bytes_per_elem


def rope_1d(x: np.ndarray, pos: int, base: float = 10000.0) -> np.ndarray:
    """Apply 1D Rotary Position Embedding to even-dimensional vector x at position pos."""
    v = np.asarray(x, dtype=np.float64)
    if v.ndim != 1 or v.size % 2 != 0:
        raise ValueError("x must be a 1D vector of even length")
    d = v.size
    idx = np.arange(0, d, 2, dtype=np.float64)
    theta = pos / (base ** (idx / d))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    out = np.empty_like(v)
    out[0::2] = v[0::2] * cos_t - v[1::2] * sin_t
    out[1::2] = v[0::2] * sin_t + v[1::2] * cos_t
    return out


def tmrope_3d_position_ids(audio_seconds: float, audio_hz: float = 25.0,
                           video_fps: float = 2.0, tick_ms: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute wall-clock temporal IDs for audio and video streams under TMRoPE.

    Uses nearest-tick IEEE rounding (``np.round``) as introduced in Ch 0 E00-10;
    for causal floor-bin scheduling ``floor(tau / tick_ms)``, see Ch 4
    ``codes.chapters.ch04.core.rope_tmrope.wallclock_tick_id``.
    """
    n_aud = int(round(audio_seconds * audio_hz))
    n_vid = int(round(audio_seconds * video_fps))
    aud_t = np.round((np.arange(n_aud) / audio_hz) * (1000.0 / tick_ms)).astype(int)
    vid_t = np.round((np.arange(n_vid) / video_fps) * (1000.0 / tick_ms)).astype(int)
    return aud_t, vid_t


# ---------------------------------------------------------------------------
# Gate 2: VQ/RVQ/FSQ, CTC Forward DP, Delay Pattern & OT-CFM / CFG
# ---------------------------------------------------------------------------

def vq_quantize(z: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor vector quantization: z (T, D), codebook (K, D)."""
    z_arr = np.asarray(z, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    dists = np.sum((z_arr[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
    indices = np.argmin(dists, axis=-1)
    return indices, cb[indices]


def rvq_encode_decode(z: np.ndarray, codebooks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Multi-stage Residual Vector Quantization: returns indices (T, Q) and recon (T, D)."""
    residual = np.asarray(z, dtype=np.float64).copy()
    recon = np.zeros_like(residual)
    all_idx = []
    for cb in codebooks:
        idx, q_vec = vq_quantize(residual, cb)
        recon += q_vec
        residual -= q_vec
        all_idx.append(idx)
    return np.stack(all_idx, axis=1), recon


def fsq_quantize(z: np.ndarray, levels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Finite Scalar Quantization (Mentzer et al.): bounded tanh -> round to L_d >= 2 levels."""
    z_arr = np.asarray(z, dtype=np.float64)
    raw_lv = np.asarray(levels)
    if (
        raw_lv.ndim != 1
        or raw_lv.size == 0
        or not np.issubdtype(raw_lv.dtype, np.integer)
        or np.any(raw_lv < 2)
    ):
        raise ValueError("levels must be a non-empty 1D sequence of integers >= 2")
    lv_int = raw_lv.astype(int)
    lv = lv_int.astype(np.float64)
    if z_arr.ndim < 1 or z_arr.shape[-1] != lv.size:
        raise ValueError("last dimension of z must match len(levels)")
    half_width = (lv - 1.0) / 2.0
    bounded = np.tanh(z_arr) * half_width
    # Shift BEFORE rounding so even levels (e.g., L_d=2,4) populate all L_d bins symmetrically
    digits = np.clip(np.round(bounded + half_width).astype(int), 0, lv_int - 1)
    quant = digits.astype(np.float64) - half_width
    strides = np.ones(lv.size, dtype=int)
    for i in range(lv.size - 2, -1, -1):
        strides[i] = strides[i + 1] * int(lv_int[i + 1])
    token_ids = digits @ strides
    return token_ids, quant / half_width


def ctc_forward_logprob(log_probs: np.ndarray, targets: list[int], blank: int = 0) -> float:
    """Exact CTC log-probability log P(targets | log_probs) via forward DP.

    log_probs shape: (T, V), already log-softmaxed along axis=-1.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    t_len = lp.shape[0]
    ext = [blank]
    for tok in targets:
        ext.extend([tok, blank])
    s_len = len(ext)
    neg_inf = -1e30
    alpha = np.full((t_len, s_len), neg_inf, dtype=np.float64)
    alpha[0, 0] = lp[0, ext[0]]
    if s_len > 1:
        alpha[0, 1] = lp[0, ext[1]]

    def logaddexp_many(vals: list[float]) -> float:
        m = max(vals)
        if m <= neg_inf / 2:
            return neg_inf
        return m + math.log(sum(math.exp(v - m) for v in vals if v > neg_inf / 2))

    for t in range(1, t_len):
        for s in range(s_len):
            cands = [alpha[t - 1, s]]
            if s >= 1:
                cands.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                cands.append(alpha[t - 1, s - 2])
            alpha[t, s] = logaddexp_many(cands) + lp[t, ext[s]]
    end_vals = [alpha[t_len - 1, s_len - 1]]
    if s_len >= 2:
        end_vals.append(alpha[t_len - 1, s_len - 2])
    return logaddexp_many(end_vals)


def delay_pattern_schedule(n_steps: int, n_codebooks: int) -> np.ndarray:
    """MusicGen delay pattern matrix of shape (n_steps + n_codebooks - 1, n_codebooks).

    Entry (step, q) holds the source time index t >= 0 or -1 for padding/delay slot.
    """
    total = n_steps + n_codebooks - 1
    grid = np.full((total, n_codebooks), -1, dtype=int)
    for q in range(n_codebooks):
        for t in range(n_steps):
            grid[t + q, q] = t
    return grid


def cfg_velocity(v_cond: np.ndarray, v_uncond: np.ndarray, w_cfg: float) -> np.ndarray:
    """Classifier-Free Guidance velocity: v_uncond + w_cfg * (v_cond - v_uncond)."""
    return np.asarray(v_uncond, dtype=np.float64) + w_cfg * (
        np.asarray(v_cond, dtype=np.float64) - np.asarray(v_uncond, dtype=np.float64)
    )


def ot_cfm_euler_1d(x0: float, x1: float, n_steps: int = 4) -> np.ndarray:
    """Integrate exact OT-CFM constant velocity u_t = x1 - x0 from tau=0 to 1 via Euler."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    dt = 1.0 / n_steps
    traj = np.empty(n_steps + 1, dtype=np.float64)
    traj[0] = x0
    vel = x1 - x0
    for step in range(n_steps):
        traj[step + 1] = traj[step] + dt * vel
    return traj
