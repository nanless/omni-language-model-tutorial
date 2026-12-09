"""Chapter 3 pure-NumPy neural vocoder, loss, and streaming DSP core (zero GPU).

Pedagogical Map (Ch 03 §3.1 & §3.5, ``chapters/03_neural-codecs-tokenizers.md``):
- §3.1.1 (Eq. 3-1..3-2): Multi-Resolution STFT spectral convergence & log-magnitude L1 loss.
- §3.1.2 (Eq. 3-3..3-4): GAN Hinge (SoundStream/EnCodec/Mimi vs Lim-Ye) & Feature Matching loss.
- §3.5.1 (Eq. 3-24..3-26): Transposed-Conv1D checkerboard overlap profile, BigVGAN Snake
  periodic activation, and iSTFT streaming tail length ``N_fft - H``.
- §3.5.3 (Eq. 3-27..3-28): Strictly causal dilated Conv1D offline vs per-layer ring-buffer
  streaming equivalence, and complementary Hann OLA crossfade ``w_out + w_in == 1``.
- §3.5.4 (Eq. 3-29): Upsampling chain verifier & streaming vocoder latency budget decomposition.

Epistemic Layer:
- ``[Exact Algorithm]`` across all spectral losses, causal ring-buffer states, OLA stitching,
  and latency budget calculations.
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch00.core.math_foundations import hann_window, stft_1d


def _as_1d_float(arr: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    out = np.asarray(raw, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


# ---------------------------------------------------------------------------
# 1. Multi-Resolution STFT (MR-STFT) Loss
# ---------------------------------------------------------------------------

def stft_magnitude(
    signal: np.ndarray,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
) -> np.ndarray:
    """Compute STFT linear magnitude |S[k, ell]| of shape (n_fft // 2 + 1, n_frames)."""
    x = _as_1d_float(signal, "signal")
    spec = stft_1d(x, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    return np.abs(spec)


def single_resolution_stft_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 128,
    win_length: int | None = None,
    eps: float = 1e-7,
) -> dict[str, float]:
    """[Exact Algorithm] Single-resolution spectral convergence + log-mag L1 loss (Ch 03 §3.1.1, Eq. 3-1)."""
    yt = _as_1d_float(y_true, "y_true")
    yp = _as_1d_float(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have identical 1D shape")
    mag_t = stft_magnitude(yt, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    mag_p = stft_magnitude(yp, n_fft=n_fft, hop_length=hop_length, win_length=win_length)

    num = float(np.linalg.norm(mag_t - mag_p, ord="fro"))
    den = float(np.linalg.norm(mag_t, ord="fro")) + eps
    sc_loss = num / den
    log_mag_loss = float(np.mean(np.abs(np.log(mag_t + eps) - np.log(mag_p + eps))))
    return {
        "n_fft": float(n_fft),
        "hop_length": float(hop_length),
        "sc_loss": sc_loss,
        "log_mag_loss": log_mag_loss,
        "total_loss": sc_loss + log_mag_loss,
    }


def multi_resolution_stft_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    resolutions: tuple[tuple[int, int, int], ...] = (
        (256, 64, 256),
        (512, 128, 512),
        (1024, 256, 1024),
    ),
    eps: float = 1e-7,
) -> dict[str, float | list[dict[str, float]]]:
    """[Exact Algorithm] Multi-Resolution STFT loss across (n_fft, hop, win) scales (Ch 03 §3.1.1, Eq. 3-2)."""
    if not resolutions:
        raise ValueError("resolutions must be non-empty")
    per_scale = [
        single_resolution_stft_loss(y_true, y_pred, n_fft=nf, hop_length=hp, win_length=wl, eps=eps)
        for nf, hp, wl in resolutions
    ]
    mean_sc = float(np.mean([r["sc_loss"] for r in per_scale]))
    mean_mag = float(np.mean([r["log_mag_loss"] for r in per_scale]))
    return {
        "sc_loss": mean_sc,
        "log_mag_loss": mean_mag,
        "total_loss": mean_sc + mean_mag,
        "per_scale": per_scale,
    }


# ---------------------------------------------------------------------------
# 2. GAN Hinge Loss & Feature Matching Loss
# ---------------------------------------------------------------------------

def gan_hinge_discriminator_loss(d_real: np.ndarray, d_fake: np.ndarray) -> float:
    """[Exact Algorithm] Discriminator hinge loss ``E[max(0, 1-D(x))] + E[max(0, 1+D(x_hat))]`` (Ch 03 §3.1.2, Eq. 3-3)."""
    r = np.asarray(d_real, dtype=np.float64)
    f = np.asarray(d_fake, dtype=np.float64)
    if r.size == 0 or f.size == 0 or not (np.all(np.isfinite(r)) and np.all(np.isfinite(f))):
        raise ValueError("discriminator scores must be non-empty finite arrays")
    return float(np.mean(np.maximum(0.0, 1.0 - r)) + np.mean(np.maximum(0.0, 1.0 + f)))


def gan_hinge_generator_loss(d_fake: np.ndarray, *, variant: str = "codec_hinge") -> float:
    """[Exact Algorithm] Generator adversarial hinge loss (Ch 03 §3.1.2, Eq. 3-3).

    ``variant='codec_hinge'`` (SoundStream / EnCodec / Mimi): ``E[max(0, 1 - D(x_hat))]``.
    ``variant='standard_hinge'`` (Lim & Ye 2017): ``-E[D(x_hat)]``.
    """
    f = np.asarray(d_fake, dtype=np.float64)
    if f.size == 0 or not np.all(np.isfinite(f)):
        raise ValueError("d_fake must be a non-empty finite array")
    if variant == "codec_hinge":
        return float(np.mean(np.maximum(0.0, 1.0 - f)))
    if variant == "standard_hinge":
        return float(-np.mean(f))
    raise ValueError("variant must be 'codec_hinge' or 'standard_hinge'")


def feature_matching_loss(
    real_features: list[np.ndarray],
    fake_features: list[np.ndarray],
    *,
    normalize: bool = True,
    eps: float = 1e-8,
) -> float:
    """[Exact Algorithm] Normalized L1 discriminator feature-matching loss (Ch 03 §3.1.2, Eq. 3-4)."""
    if not real_features or len(real_features) != len(fake_features):
        raise ValueError("real_features and fake_features must be non-empty lists of equal length")
    terms = []
    for rf, ff in zip(real_features, fake_features):
        r = np.asarray(rf, dtype=np.float64)
        f = np.asarray(ff, dtype=np.float64)
        if r.shape != f.shape or r.size == 0:
            raise ValueError("paired feature maps must be non-empty and identically shaped")
        l1 = float(np.mean(np.abs(r - f)))
        if normalize:
            denom = float(np.mean(np.abs(r))) + eps
            terms.append(l1 / denom)
        else:
            terms.append(l1)
    return float(np.mean(terms))


# ---------------------------------------------------------------------------
# 3. Transposed Conv Checkerboard Aliasing & BigVGAN Snake Activation
# ---------------------------------------------------------------------------

def transposed_conv1d_overlap_profile(n_in: int, kernel_size: int, stride: int) -> np.ndarray:
    """[Exact Algorithm] Output overlap multiplicity of a 1D transposed conv (Ch 03 §3.5.1, Eq. 3-24).

    When ``kernel_size % stride != 0``, interior samples receive unequal kernel overlaps,
    injecting periodic checkerboard spectral replicas at ``f_s / stride``.
    """
    if n_in < 2 or kernel_size < 1 or stride < 1:
        raise ValueError("require n_in >= 2, kernel_size >= 1, stride >= 1")
    out_len = (n_in - 1) * stride + kernel_size
    profile = np.zeros(out_len, dtype=np.float64)
    for t in range(n_in):
        start = t * stride
        profile[start : start + kernel_size] += 1.0
    return profile


def snake_activation(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """[Exact Algorithm] BigVGAN Snake activation ``x + sin^2(alpha * x) / alpha`` (Ch 03 §3.5.1, Eq. 3-25).

    Derivative ``1 + sin(2*alpha*x) >= 0`` everywhere guarantees global monotonicity while
    providing a learnable periodic inductive bias for harmonic audio synthesis.
    """
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError("alpha must be finite and strictly positive")
    arr = np.asarray(x, dtype=np.float64)
    return arr + (np.sin(alpha * arr) ** 2) / alpha


# ---------------------------------------------------------------------------
# 4. Causal Conv1D Offline vs. Per-Layer Ring-Buffer Streaming Equivalence
# ---------------------------------------------------------------------------

def causal_conv1d_offline(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    dilation: int = 1,
) -> np.ndarray:
    """[Exact Algorithm] Strictly causal 1D convolution with left-only padding ``(K - 1) * d`` (Ch 03 §3.5.3, Eq. 3-27).

    Shapes: ``x (C_in, T)``, ``weight (C_out, C_in, K)``, ``bias (C_out,)`` -> ``y (C_out, T)``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    if x_arr.ndim != 2 or w_arr.ndim != 3:
        raise ValueError("x must be (C_in, T) and weight must be (C_out, C_in, K)")
    c_in, t_len = x_arr.shape
    c_out, w_cin, k_size = w_arr.shape
    if c_in != w_cin or dilation < 1 or k_size < 1:
        raise ValueError("channel mismatch or invalid kernel/dilation")

    pad_left = (k_size - 1) * dilation
    x_pad = np.pad(x_arr, ((0, 0), (pad_left, 0)), mode="constant", constant_values=0.0)
    y = np.zeros((c_out, t_len), dtype=np.float64)
    for k in range(k_size):
        offset = k * dilation
        # x_pad[:, offset : offset + t_len] aligns tap k with causal index t - (K-1-k)*d
        y += w_arr[:, :, k] @ x_pad[:, offset : offset + t_len]
    if bias is not None:
        b = np.asarray(bias, dtype=np.float64)
        if b.shape != (c_out,):
            raise ValueError("bias must have shape (C_out,)")
        y += b[:, None]
    return y


class CausalConv1DStreamState:
    """[Exact Algorithm] Per-layer ring-buffer cache of length ``(K - 1) * d`` (Ch 03 §3.5.3, Eq. 3-27)."""

    def __init__(
        self,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        dilation: int = 1,
    ) -> None:
        w = np.asarray(weight, dtype=np.float64)
        if w.ndim != 3 or dilation < 1:
            raise ValueError("weight must be (C_out, C_in, K) and dilation >= 1")
        self.weight = w
        self.c_out, self.c_in, self.k_size = w.shape
        self.dilation = int(dilation)
        self.cache_len = (self.k_size - 1) * self.dilation
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64)
        if self.bias is not None and self.bias.shape != (self.c_out,):
            raise ValueError("bias must have shape (C_out,)")
        # Ring buffer stores the trailing (K - 1) * dilation input frames
        self.buffer = np.zeros((self.c_in, self.cache_len), dtype=np.float64)

    def reset(self) -> None:
        self.buffer.fill(0.0)

    def step(self, chunk: np.ndarray) -> np.ndarray:
        """Process incoming chunk of shape (C_in, B) and return causal output (C_out, B)."""
        x_chunk = np.asarray(chunk, dtype=np.float64)
        if x_chunk.ndim != 2 or x_chunk.shape[0] != self.c_in or x_chunk.shape[1] < 1:
            raise ValueError(f"chunk must have shape ({self.c_in}, B) with B >= 1")
        b_len = x_chunk.shape[1]
        window = np.concatenate([self.buffer, x_chunk], axis=1)
        y = np.zeros((self.c_out, b_len), dtype=np.float64)
        for k in range(self.k_size):
            offset = k * self.dilation
            y += self.weight[:, :, k] @ window[:, offset : offset + b_len]
        if self.bias is not None:
            y += self.bias[:, None]
        if self.cache_len > 0:
            self.buffer = window[:, -self.cache_len :].copy()
        return y


def causal_conv1d_stack_stream(
    x: np.ndarray,
    layers: list[tuple[np.ndarray, np.ndarray | None, int]],
    chunk_sizes: list[int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """[Exact Algorithm] Verify offline causal Conv1D stack == chunked ring-buffer stream (Ch 03 §3.5.3, Eq. 3-27)."""
    x_arr = np.asarray(x, dtype=np.float64)
    if sum(chunk_sizes) != x_arr.shape[1]:
        raise ValueError("sum(chunk_sizes) must equal input time length T")

    # Offline reference
    off = x_arr
    for w, b, d in layers:
        off = causal_conv1d_offline(off, w, b, dilation=d)

    # Streaming ring-buffer execution
    states = [CausalConv1DStreamState(w, b, dilation=d) for w, b, d in layers]
    outs = []
    pos = 0
    for csz in chunk_sizes:
        cur = x_arr[:, pos : pos + csz]
        pos += csz
        for st in states:
            cur = st.step(cur)
        outs.append(cur)
    streamed = np.concatenate(outs, axis=1)
    max_err = float(np.max(np.abs(off - streamed)))
    return off, streamed, max_err


# ---------------------------------------------------------------------------
# 5. Chunk-Boundary Hard Cut vs. Complementary OLA Crossfade (w_out + w_in = 1)
# ---------------------------------------------------------------------------

def complementary_hann_fade(fade_len: int) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Complementary half-Hann weights ``w_out + w_in == 1`` (Ch 03 §3.5.3, Eq. 3-28)."""
    if not isinstance(fade_len, (int, np.integer)) or int(fade_len) < 2:
        raise ValueError("fade_len must be an integer >= 2")
    n = np.arange(int(fade_len), dtype=np.float64)  # (L_ovl,)
    # Half-sample offset (n + 0.5)/L ensures symmetric endpoints strictly inside (0, 1) with exact unity sum.
    w_in = 0.5 * (1.0 - np.cos(np.pi * (n + 0.5) / float(fade_len)))
    w_out = 1.0 - w_in
    return w_out, w_in


def stitch_chunks_hard_cut(chunks: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """[Exact Algorithm] Directly concatenate non-overlapping chunks (Ch 03 §3.5.3, Eq. 3-28 baseline)."""
    if not chunks:
        raise ValueError("chunks must be non-empty")
    clean = [_as_1d_float(c, "chunk") for c in chunks]
    boundaries: list[int] = []
    cursor = 0
    for c in clean[:-1]:
        cursor += c.size
        boundaries.append(cursor)
    return np.concatenate(clean), boundaries


def stitch_chunks_ola_crossfade(
    chunks: list[np.ndarray],
    overlap_len: int,
) -> tuple[np.ndarray, list[int]]:
    """[Exact Algorithm] Stitch overlapping chunks via complementary Hann OLA crossfade (Ch 03 §3.5.3, Eq. 3-28)."""
    if not chunks:
        raise ValueError("chunks must be non-empty")
    clean = [_as_1d_float(c, "chunk") for c in chunks]
    if overlap_len < 2 or any(c.size <= overlap_len for c in clean):
        raise ValueError("require overlap_len >= 2 and every chunk strictly longer than overlap_len")

    w_out, w_in = complementary_hann_fade(overlap_len)
    total_len = sum(c.size for c in clean) - overlap_len * (len(clean) - 1)
    out = np.zeros(total_len, dtype=np.float64)
    out[: clean[0].size] = clean[0]
    cursor = clean[0].size
    seam_centers: list[int] = []

    for nxt in clean[1:]:
        start = cursor - overlap_len
        out[start:cursor] = out[start:cursor] * w_out + nxt[:overlap_len] * w_in
        tail = nxt[overlap_len:]
        out[cursor : cursor + tail.size] = tail
        seam_centers.append(start + overlap_len // 2)
        cursor += tail.size
    return out, seam_centers


def boundary_click_metric(
    signal: np.ndarray,
    boundary_indices: list[int],
    *,
    window: int = 16,
) -> dict[str, float]:
    """[Exact Algorithm] First-difference click discontinuity ratio at chunk seams (Ch 03 §3.5.3, Eq. 3-28)."""
    y = _as_1d_float(signal, "signal")
    if y.size < 4:
        raise ValueError("signal too short")
    diff = np.abs(np.diff(y))
    med_diff = float(np.median(diff)) + 1e-12
    seam_peaks = []
    for idx in boundary_indices:
        lo = max(0, idx - window)
        hi = min(diff.size, idx + window)
        if lo < hi:
            seam_peaks.append(float(np.max(diff[lo:hi])))
    max_seam_diff = float(max(seam_peaks)) if seam_peaks else 0.0
    mean_seam_diff = float(np.mean(seam_peaks)) if seam_peaks else 0.0
    return {
        "max_seam_diff": max_seam_diff,
        "mean_seam_diff": mean_seam_diff,
        "interior_median_diff": med_diff,
        "click_ratio": max_seam_diff / med_diff,
    }


# ---------------------------------------------------------------------------
# 6. Algorithmic Latency & Upsampling Chain Calculators
# ---------------------------------------------------------------------------

def upsampling_chain_product(rates: list[int] | tuple[int, ...]) -> int:
    """[Exact Algorithm] Cumulative upsampling/downsampling product across stages (Ch 03 §3.5.4, Eq. 3-29)."""
    if not rates or any(not isinstance(r, (int, np.integer)) or int(r) < 1 for r in rates):
        raise ValueError("rates must be a non-empty sequence of positive integers")
    prod = 1
    for r in rates:
        prod *= int(r)
    return prod


def streaming_latency_budget_ms(
    frame_rate_hz: float,
    *,
    block_size_frames: float = 1.0,
    lookahead_frames: float = 0.0,
    acoustic_delay_frames: float = 0.0,
    compute_ms: float = 0.0,
) -> dict[str, float]:
    """[Exact Algorithm] Streaming codec/vocoder latency decomposition in ms (Ch 03 §3.5.4, Eq. 3-29)."""
    if frame_rate_hz <= 0.0 or not math.isfinite(frame_rate_hz):
        raise ValueError("frame_rate_hz must be finite and positive")
    if min(block_size_frames, lookahead_frames, acoustic_delay_frames, compute_ms) < 0.0:
        raise ValueError("latency frame/ms terms must be non-negative")
    t_frame_ms = 1000.0 / frame_rate_hz
    chunk_ms = block_size_frames * t_frame_ms
    lookahead_ms = lookahead_frames * t_frame_ms
    delay_ms = acoustic_delay_frames * t_frame_ms
    algo_ms = chunk_ms + lookahead_ms + delay_ms
    return {
        "frame_period_ms": t_frame_ms,
        "chunk_buffer_ms": chunk_ms,
        "lookahead_ms": lookahead_ms,
        "acoustic_delay_ms": delay_ms,
        "algorithmic_latency_ms": algo_ms,
        "compute_ms": float(compute_ms),
        "total_latency_ms": algo_ms + float(compute_ms),
    }


def istft_streaming_tail_samples(n_fft: int, hop_length: int) -> int:
    """[Exact Algorithm] Persistent OLA tail buffer length ``N_fft - H`` for streaming iSTFT (Ch 03 §3.5.1, Eq. 3-26)."""
    if n_fft < 2 or hop_length < 1 or hop_length > n_fft:
        raise ValueError("require 1 <= hop_length <= n_fft and n_fft >= 2")
    return int(n_fft - hop_length)
