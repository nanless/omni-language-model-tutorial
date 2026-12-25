"""Chapter 13 pure-NumPy core: uniform symmetric/asymmetric INT8/INT4 quantization,
per-tensor vs. per-channel SQNR, second-order Hessian sensitivity & bit allocation,
and the Three-Subsystem Heterogeneous Quantization Law simulators.

Textbook anchors: Chapter 13 (§13.3.1–§13.3.4), Equations (13-9)–(13-13).

Epistemic scope:
  - [Exact Algorithm]: Symmetric & asymmetric uniform quantization (Eq. 13-9, 13-10),
    per-tensor vs. per-channel SQNR & SI-SDR (Eq. 13-11), diagonal second-order Hessian
    sensitivity & exact DP mixed-precision knapsack allocator (Eq. 13-12), and BigVGAN
    periodic Snake activation (Eq. 13-13).
  - [Mechanistic Toy]: Three-Subsystem Heterogeneous Quantization simulators —
    1) LLM backbone lexical-vs-paralinguistic subspace gap ("Lexical Blindspot", arXiv:2609.26823)
    2) Audio encoder 32-band orthonormal DCT-II W4A8 vs. W4A4 noisy-fricative proxy
    3) 2-channel polyphase + Snake vocoder full-INT4 metallic buzz cliff vs. T-Mimi mixed precision.
"""
from __future__ import annotations

import math
import numpy as np

from codes.chapters.ch00.core.math_foundations import pcm_sqnr_db


# ---------------------------------------------------------------------------
# 1. Uniform Symmetric & Asymmetric Quantization + Per-Tensor / Per-Channel SQNR
# ---------------------------------------------------------------------------

def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """[Exact Algorithm] Signal-to-Quantization-Noise Ratio in dB (Ch. 13 §13.3.1, Eq. 13-11)."""
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    if r.shape != a.shape:
        raise ValueError("ref and approx must have identical shapes")
    sig_pow = float(np.sum(r ** 2))
    err_pow = float(np.sum((r - a) ** 2))
    if err_pow <= 1e-30:
        return 120.0
    if sig_pow <= 1e-30:
        return -120.0
    return 10.0 * math.log10(sig_pow / err_pow)


def compute_si_sdr_db(ref: np.ndarray, est: np.ndarray) -> float:
    """[Exact Algorithm] Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB (Ch. 13 §13.3.3–§13.3.4)."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    e = np.asarray(est, dtype=np.float64).ravel()
    if r.shape != e.shape or r.size == 0:
        raise ValueError("ref and est must be non-empty arrays of identical length")
    r0 = r - float(np.mean(r))
    e0 = e - float(np.mean(e))
    r_energy = float(np.dot(r0, r0))
    if r_energy <= 1e-30:
        raise ValueError("reference signal has zero variance")
    proj = (float(np.dot(e0, r0)) / r_energy) * r0
    noise = e0 - proj
    num = float(np.dot(proj, proj))
    den = float(np.dot(noise, noise))
    if num <= 1e-30:
        return -120.0
    if den <= 1e-12 * num:
        return 120.0
    return 10.0 * math.log10(num / den)


def high_freq_buzz_ratio_db(
    ref: np.ndarray,
    est: np.ndarray,
    sample_rate: int = 16000,
    cutoff_hz: float = 3500.0,
) -> float:
    """[Exact Algorithm] High-frequency error-to-reference energy ratio above cutoff_hz in dB (Ch. 13 §13.3.3–§13.3.4)."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    e = np.asarray(est, dtype=np.float64).ravel()
    if r.shape != e.shape or r.size < 16:
        raise ValueError("ref and est must match and have >= 16 samples")
    freqs = np.fft.rfftfreq(r.size, d=1.0 / sample_rate)
    hf_mask = freqs >= cutoff_hz
    ref_spec = np.fft.rfft(r)
    err_spec = np.fft.rfft(e - r)
    ref_hf = float(np.sum(np.abs(ref_spec[hf_mask]) ** 2)) + 1e-18
    err_hf = float(np.sum(np.abs(err_spec[hf_mask]) ** 2)) + 1e-18
    return 10.0 * math.log10(err_hf / ref_hf)


def uniform_quantize_symmetric(
    x: np.ndarray,
    bits: int,
    *,
    axis: int | None = None,
) -> dict[str, np.ndarray | float]:
    """[Exact Algorithm] Symmetric signed uniform quantization onto [-q_max, +q_max] (Ch. 13 §13.3.1, Eq. 13-9 & 13-11).

    When `axis` is None, uses per-tensor scaling; when `axis` is set (e.g., axis=0 for
    output channels of shape (C_out, C_in)), computes one scale per slice along `axis`.
    """
    if not isinstance(bits, int) or bits < 2 or bits > 16:
        raise ValueError("bits must be an integer in [2, 16]")
    arr = np.asarray(x, dtype=np.float64)
    q_max = float((1 << (bits - 1)) - 1)
    if axis is None:
        amax = float(np.max(np.abs(arr)))
        scale = max(amax / q_max, 1e-12)
        q = np.clip(np.round(arr / scale), -q_max, q_max).astype(np.int32)
        deq = q.astype(np.float64) * scale
    else:
        reduce_axes = tuple(i for i in range(arr.ndim) if i != (axis % arr.ndim))
        amax = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
        scale = np.maximum(amax / q_max, 1e-12)
        q = np.clip(np.round(arr / scale), -q_max, q_max).astype(np.int32)
        deq = q.astype(np.float64) * scale

    mse = float(np.mean((arr - deq) ** 2))
    sqnr = compute_sqnr_db(arr, deq)
    return {
        "q": q,
        "dequant": deq,
        "scale": scale,
        "mse": mse,
        "sqnr_db": sqnr,
        "theoretical_sinusoid_sqnr_db": pcm_sqnr_db(bits),
    }


def uniform_quantize_asymmetric(
    x: np.ndarray,
    bits: int,
    *,
    axis: int | None = None,
) -> dict[str, np.ndarray | float]:
    """[Exact Algorithm] Asymmetric unsigned affine quantization onto [0, 2^B - 1] with zero-point z_p (Ch. 13 §13.3.1, Eq. 13-10).

    Why asymmetric rescues ReLU activations: signed symmetric quantization wastes half its integer
    bins on empty negative values; shifting by `z_p` recovers ~1 full bit (+6 dB SQNR).
    """
    if not isinstance(bits, int) or bits < 2 or bits > 16:
        raise ValueError("bits must be an integer in [2, 16]")
    arr = np.asarray(x, dtype=np.float64)
    q_max = float((1 << bits) - 1)
    # Physical zero must be representable for one-sided activations.
    axes = None if axis is None else tuple(i for i in range(arr.ndim) if i != axis % arr.ndim)
    low = np.minimum(0., np.min(arr, axis=axes, keepdims=axis is not None))
    high = np.maximum(0., np.max(arr, axis=axes, keepdims=axis is not None))
    scale = np.where(high == low, 1.0, (high - low) / q_max)
    zp = np.clip(np.rint(-low / scale), 0., q_max)
    # Round ties to even before adding the integer offset (Eq. 13-10).
    q = np.clip(np.rint(arr / scale) + zp, 0., q_max).astype(np.int32)
    deq = (q.astype(np.float64) - zp) * scale
    if axis is None:
        scale, zp = float(scale), float(zp)

    mse = float(np.mean((arr - deq) ** 2))
    sqnr = compute_sqnr_db(arr, deq)
    return {
        "q": q,
        "dequant": deq,
        "scale": scale,
        "zero_point": zp,
        "mse": mse,
        "sqnr_db": sqnr,
    }


def per_tensor_vs_per_channel_sqnr(
    weights: np.ndarray,
    bits: int = 4,
) -> dict[str, float]:
    """[Exact Algorithm] Compare per-tensor vs. per-channel symmetric SQNR on (C_out, C_in) (Ch. 13 §13.3.1, Eq. 13-9 & 13-11)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("weights must be a 2D matrix (C_out, C_in)")
    pt = uniform_quantize_symmetric(w, bits=bits, axis=None)
    pc = uniform_quantize_symmetric(w, bits=bits, axis=0)
    return {
        "bits": float(bits),
        "per_tensor_sqnr_db": float(pt["sqnr_db"]),
        "per_channel_sqnr_db": float(pc["sqnr_db"]),
        "sqnr_gain_db": float(pc["sqnr_db"]) - float(pt["sqnr_db"]),
        "per_tensor_mse": float(pt["mse"]),
        "per_channel_mse": float(pc["mse"]),
    }


def ternary_1_6bit_stats(
    weights: np.ndarray,
    *,
    threshold_ratio: float = 0.7,
    packed_weights_per_byte: int = 5,
    model_params_billions: float = 1.7,
    unquantized_overhead_mb: float = 152.0,
) -> dict[str, np.ndarray | float | int]:
    """[Exact Algorithm] Symmetric ternary {-1, 0, +1} quantization & 1.6-bit (5-trit/byte) storage accounting.

    Models KittenTTS 2 (1.7B, ~492 MB) and BitNet b1.58 ternary weight packing:
      - Information-theoretic floor: ``log2(3) ≈ 1.5849625`` bit/weight.
      - Byte-aligned packing: ``3^5 = 243 <= 256`` packs 5 ternary weights into 1 byte
        (``8 / 5 = 1.60`` bit/weight, ``99.06%`` packing efficiency, ``10x`` smaller than FP16).
      - Closed-form optimal nonzero scale ``alpha* = mean(|w_i| for q_i != 0)`` minimizes
        ``||W - alpha * Q||_F^2`` for threshold ``tau = threshold_ratio * mean(|W|)``.
    """
    arr = np.asarray(weights, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("weights must be a non-empty array of finite values")
    if threshold_ratio < 0.0 or not math.isfinite(threshold_ratio):
        raise ValueError("threshold_ratio must be finite and non-negative")
    if not isinstance(packed_weights_per_byte, int) or packed_weights_per_byte < 1:
        raise ValueError("packed_weights_per_byte must be a positive integer")
    if 3 ** packed_weights_per_byte > 256:
        raise ValueError("3**packed_weights_per_byte exceeds 1-byte capacity (256); max is 5")
    if model_params_billions <= 0.0 or unquantized_overhead_mb < 0.0:
        raise ValueError("model_params_billions must be positive and overhead non-negative")

    abs_w = np.abs(arr)
    absmean = float(np.mean(abs_w))
    threshold = threshold_ratio * absmean

    q_ternary = np.zeros(arr.shape, dtype=np.int8)
    pos_mask = arr > threshold
    neg_mask = arr < -threshold
    q_ternary[pos_mask] = 1
    q_ternary[neg_mask] = -1

    nz_mask = q_ternary != 0
    alpha = float(np.mean(abs_w[nz_mask])) if np.any(nz_mask) else 0.0
    dequant = q_ternary.astype(np.float64) * alpha

    mse = float(np.mean((arr - dequant) ** 2))
    sqnr = compute_sqnr_db(arr, dequant)

    entropy_bits = math.log2(3.0)
    packed_bits = 8.0 / float(packed_weights_per_byte)
    packing_efficiency_pct = 100.0 * entropy_bits / packed_bits

    raw_bytes_for_tensor = int(math.ceil(arr.size / float(packed_weights_per_byte)))
    fp16_bytes_for_tensor = int(arr.size * 2)
    packed_weights_mb = (model_params_billions * 1e9 / float(packed_weights_per_byte)) / 1e6
    packed_weights_mib = (model_params_billions * 1e9 / float(packed_weights_per_byte)) / (1024.0 ** 2)
    estimated_total_model_mb = packed_weights_mb + unquantized_overhead_mb

    return {
        "q_ternary": q_ternary,
        "dequant": dequant,
        "scale_alpha": alpha,
        "threshold": threshold,
        "mse": mse,
        "sqnr_db": sqnr,
        "zero_sparsity": float(np.mean(q_ternary == 0)),
        "pos_fraction": float(np.mean(pos_mask)),
        "neg_fraction": float(np.mean(neg_mask)),
        "theoretical_bits_per_weight": entropy_bits,
        "packed_bits_per_weight": packed_bits,
        "packed_weights_per_byte": packed_weights_per_byte,
        "states_per_byte": int(3 ** packed_weights_per_byte),
        "packing_efficiency_pct": packing_efficiency_pct,
        "fp16_compression_ratio": 16.0 / packed_bits,
        "tensor_packed_bytes": raw_bytes_for_tensor,
        "tensor_fp16_bytes": fp16_bytes_for_tensor,
        "model_params_billions": float(model_params_billions),
        "packed_weights_mb": packed_weights_mb,
        "packed_weights_mib": packed_weights_mib,
        "estimated_total_model_mb": estimated_total_model_mb,
    }


# ---------------------------------------------------------------------------
# 2. Second-Order Hessian Sensitivity & Optimal Mixed-Precision Allocation
# ---------------------------------------------------------------------------

def hessian_quantization_loss(
    weights: np.ndarray,
    hessian_diag: np.ndarray,
    bits: int,
) -> dict[str, float]:
    """[Exact Algorithm] Diagonal second-order Taylor perturbation bound dL ~ 0.5 sum_j H_jj dw_j^2 (Ch. 13 §13.3.1, Eq. 13-12)."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    h = np.asarray(hessian_diag, dtype=np.float64).ravel()
    if w.shape != h.shape or np.any(h < 0.0):
        raise ValueError("hessian_diag must match weights shape and be non-negative")
    qres = uniform_quantize_symmetric(w, bits=bits)
    dw = qres["dequant"] - w
    delta_loss = 0.5 * float(np.sum(h * (dw ** 2)))
    return {
        "bits": float(bits),
        "delta_loss": delta_loss,
        "sqnr_db": float(qres["sqnr_db"]),
    }


def hessian_mixed_precision_allocator(
    layer_weights: list[np.ndarray],
    layer_hessian_diags: list[np.ndarray],
    avg_bit_budget: float,
    candidate_bits: tuple[int, ...] = (4, 8, 16),
) -> dict[str, object]:
    """[Exact Algorithm] Exact DP mixed-precision allocator minimizing total Hessian loss (Ch. 13 §13.3.1, Eq. 13-12).

    Solves the discrete multiple-choice knapsack problem over candidate bit-widths so
    high-curvature waveform-adjacent layers receive higher precision while low-curvature
    inner layers stay compact under the same average bit budget.
    """
    n_layers = len(layer_weights)
    if n_layers == 0 or n_layers != len(layer_hessian_diags):
        raise ValueError("layer_weights and layer_hessian_diags must be non-empty of equal length")
    sorted_bits = tuple(sorted(candidate_bits))
    sizes = [int(np.asarray(w).size) for w in layer_weights]
    total_params = float(sum(sizes))
    if avg_bit_budget < sorted_bits[0]:
        raise ValueError("avg_bit_budget below minimum candidate bit-width")

    losses: list[dict[int, float]] = []
    for w, h in zip(layer_weights, layer_hessian_diags):
        losses.append({b: hessian_quantization_loss(w, h, b)["delta_loss"] for b in sorted_bits})

    budget_bits_total = int(math.floor(avg_bit_budget * total_params + 1e-9))

    # DP mapping total_used_bits -> (min_loss, bit_assignment_tuple)
    dp: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for i in range(n_layers):
        nxt_dp: dict[int, tuple[float, tuple[int, ...]]] = {}
        for used_b, (cur_loss, assign) in dp.items():
            for b in sorted_bits:
                nb = used_b + sizes[i] * b
                if nb > budget_bits_total:
                    continue
                nl = cur_loss + losses[i][b]
                prev = nxt_dp.get(nb)
                if prev is None or nl < prev[0] - 1e-15:
                    nxt_dp[nb] = (nl, assign + (b,))
        dp = nxt_dp
        if not dp:
            raise ValueError("no feasible bit allocation satisfies avg_bit_budget")

    best_used_bits, (mixed_loss, best_assign_tuple) = min(dp.items(), key=lambda kv: (kv[1][0], kv[0]))
    assigned = list(best_assign_tuple)

    unif_b = max(b for b in sorted_bits if b <= avg_bit_budget + 1e-9)
    uniform_loss = sum(losses[i][unif_b] for i in range(n_layers))
    return {
        "assigned_bits": assigned,
        "effective_avg_bits": best_used_bits / total_params,
        "mixed_total_delta_loss": mixed_loss,
        "uniform_bits": unif_b,
        "uniform_total_delta_loss": uniform_loss,
        "loss_reduction_x": uniform_loss / max(mixed_loss, 1e-18),
    }


# ---------------------------------------------------------------------------
# 3. Three-Subsystem Heterogeneous Quantization Sensitivity Simulators
# ---------------------------------------------------------------------------

def snake_activation(x: np.ndarray, alpha: float = 4.0) -> np.ndarray:
    """[Exact Algorithm] BigVGAN periodic Snake activation x + (1/alpha) sin^2(alpha x) (Ch. 13 §13.3.4, Eq. 13-13)."""
    if alpha <= 0.0:
        raise ValueError("alpha must be strictly positive")
    arr = np.asarray(x, dtype=np.float64)
    return arr + (np.sin(alpha * arr) ** 2) / alpha


def simulate_llm_lexical_blindspot(
    bits_list: tuple[int, ...] = (16, 7, 6, 4),
    *,
    n_samples: int = 400,
    seed: int = 1208,
) -> list[dict[str, float]]:
    """[Mechanistic Toy] Illustrate the 6/7-bit LLM Lexical Blindspot (arXiv:2609.26823v2; Ch. 13 §13.3.2).

    Discrete semantic/lexical classification sits on wide-margin directions that stay
    intact at 6 bits, whereas fine continuous prosody / emotion cues live in low-energy
    orthogonal subspaces that degrade rapidly. The 4-bit sweep is a book-level
    extrapolation beyond the paper's 6/7-bit experimental scope.
    """
    rng = np.random.default_rng(seed)
    d = 32
    # 4 lexical classes (wide margin along dims 0..3) and 4 emotion classes (subtle prosody dims 4..7)
    lex_labels = rng.integers(0, 4, size=n_samples)  # (N,)
    emo_labels = rng.integers(0, 4, size=n_samples)  # (N,)

    # Hidden states: strong lexical projection (amp 2.4) + subtle prosodic projection (amp 0.36) + shared noise
    h_base = rng.standard_normal((n_samples, d)) * 0.16  # (N, D)
    for i in range(n_samples):
        h_base[i, lex_labels[i]] += 2.40
        h_base[i, 4 + emo_labels[i]] += 0.36

    # Linear backbone projection W (d x d) mixing lexical + prosodic channels with realistic dynamic range
    w_proj = np.eye(d, dtype=np.float64) * 0.90 + rng.standard_normal((d, d)) * 0.12
    # Add two outlier lexical weight columns (classic LLM activation/weight outlier structure)
    w_proj[:, 0] *= 3.2
    w_proj[:, 1] *= 2.8

    # Downstream heads calibrated on FP64 reference features
    h_ref = h_base @ w_proj
    w_lex = np.linalg.pinv(w_proj)[:, :4]
    w_emo = np.linalg.pinv(w_proj)[:, 4:8]

    ref_lex_acc = float(np.mean(np.argmax(h_ref @ w_lex, axis=-1) == lex_labels))
    ref_emo_acc = float(np.mean(np.argmax(h_ref @ w_emo, axis=-1) == emo_labels))

    rows: list[dict[str, float]] = []
    for bits in bits_list:
        if bits >= 16:
            w_q = w_proj
            h_q = h_ref
        else:
            # Per-tensor / coarse block quantization of backbone weights + activations
            w_q = uniform_quantize_symmetric(w_proj, bits=bits, axis=None)["dequant"]
            h_in_q = uniform_quantize_symmetric(h_base, bits=max(bits, 6), axis=None)["dequant"]
            h_q = h_in_q @ w_q
        lex_acc = float(np.mean(np.argmax(h_q @ w_lex, axis=-1) == lex_labels))
        emo_acc = float(np.mean(np.argmax(h_q @ w_emo, axis=-1) == emo_labels))
        rows.append({
            "bits": float(bits),
            "lexical_acc_pct": 100.0 * lex_acc,
            "lexical_drop_pp": 100.0 * (lex_acc - ref_lex_acc),
            "emotion_acc_pct": 100.0 * emo_acc,
            "emotion_drop_pp": 100.0 * (emo_acc - ref_emo_acc),
            "weight_sqnr_db": compute_sqnr_db(w_proj, w_q),
        })
    return rows


def simulate_encoder_w4a8_vs_w4a4(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    snr_db: float = 8.0,
    seed: int = 1209,
) -> dict[str, object]:
    """[Mechanistic Toy] Audio Encoder (Conformer/Whisper) W4A8 vs. W4A4 noisy fricative degradation (Ch. 13 §13.3.3).

    Models an orthogonal filterbank/encoder block where activations carry high-crest-factor
    acoustic frames (vowels + high-frequency fricatives + noise):
    - W4A8: 4-bit per-channel weights + 8-bit activations -> near-lossless fricative fidelity.
    - W4A4: 4-bit per-channel weights + 4-bit activations -> coarse 15-level activation floor
      wipes out weak high-frequency fricatives (4-7 kHz) and elevates spectral distortion.
    """
    sig = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    rng = np.random.default_rng(seed)

    # Frame into overlapping 32-sample analysis windows (orthogonal DCT-like bank)
    frame_len = 32
    hop = 16
    n_frames = 1 + (sig.size - frame_len) // hop
    if n_frames < 4:
        raise ValueError("signal too short for encoder simulation")

    # Add stationary noise at target SNR for noisy-speech evaluation
    raw_noise = rng.standard_normal(sig.size)
    p_sig = float(np.mean(sig ** 2)) + 1e-12
    p_noise = float(np.mean(raw_noise ** 2)) + 1e-12
    noisy = sig + raw_noise * math.sqrt((p_sig / (10.0 ** (snr_db / 10.0))) / p_noise)

    # Orthonormal DCT-II matrix W_enc (32 x 32)
    k = np.arange(frame_len, dtype=np.float64)[:, None]
    n = np.arange(frame_len, dtype=np.float64)[None, :]
    w_enc = np.cos(math.pi * (n + 0.5) * k / frame_len)
    w_enc[0, :] *= math.sqrt(1.0 / frame_len)
    w_enc[1:, :] *= math.sqrt(2.0 / frame_len)

    # Analysis window (root-Hann for exact OLA reconstruction)
    win = np.sin(math.pi * (np.arange(frame_len) + 0.5) / frame_len)

    def _run_encoder_precision(x_in: np.ndarray, w_bits: int | None, a_bits: int | None) -> tuple[np.ndarray, np.ndarray]:
        w_used = w_enc if w_bits is None else uniform_quantize_symmetric(w_enc, bits=w_bits, axis=0)["dequant"]
        # Extract frames
        idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = x_in[idx] * win[None, :]
        acts = frames @ w_used.T  # (n_frames, 32)
        if a_bits is not None:
            # Global per-tensor activation quantization (mirrors static/coarse PTQ activation cliff)
            acts = uniform_quantize_symmetric(acts, bits=a_bits, axis=None)["dequant"]
        recon_frames = (acts @ w_used) * win[None, :]
        y = np.zeros_like(x_in)
        wsum = np.zeros_like(x_in)
        for f_i in range(n_frames):
            s0 = f_i * hop
            y[s0 : s0 + frame_len] += recon_frames[f_i]
            wsum[s0 : s0 + frame_len] += win ** 2
        nz = wsum > 1e-12
        y[nz] /= wsum[nz]
        return y, acts

    y_fp32, a_fp32 = _run_encoder_precision(noisy, None, None)
    y_w4a8, a_w4a8 = _run_encoder_precision(noisy, 4, 8)
    y_w4a4, a_w4a4 = _run_encoder_precision(noisy, 4, 4)

    # Measure high-frequency fricative band (3.5-7.5 kHz) distortion relative to FP32 encoder output
    hf_w4a8 = high_freq_buzz_ratio_db(y_fp32, y_w4a8, sample_rate=sample_rate, cutoff_hz=3500.0)
    hf_w4a4 = high_freq_buzz_ratio_db(y_fp32, y_w4a4, sample_rate=sample_rate, cutoff_hz=3500.0)

    return {
        "y_fp32": y_fp32,
        "y_w4a8": y_w4a8,
        "y_w4a4": y_w4a4,
        "w4a8_act_sqnr_db": compute_sqnr_db(a_fp32, a_w4a8),
        "w4a4_act_sqnr_db": compute_sqnr_db(a_fp32, a_w4a4),
        "w4a8_si_sdr_db": compute_si_sdr_db(y_fp32, y_w4a8),
        "w4a4_si_sdr_db": compute_si_sdr_db(y_fp32, y_w4a4),
        "w4a8_fricative_err_db": hf_w4a8,
        "w4a4_fricative_err_db": hf_w4a4,
    }


def simulate_vocoder_quant_cliff(
    ref_wave: np.ndarray,
    *,
    sample_rate: int = 16000,
    bits_inner: int = 8,
    bits_tail: int = 32,
    snake_alpha: float = 5.0,
) -> dict[str, object]:
    """[Mechanistic Toy] Neural vocoder inner-layer vs. waveform-adjacent tail quantization cliff (Ch. 13 §13.3.4, Eq. 13-13).

    Architecture mirrors a compact residual upsampling + Snake vocoder (T-Mimi / BigVGAN):
    - Inner latent projection (10 residual blocks compressed into a clean spectral-domain stage)
    - Waveform-adjacent tail stage: 2x upsampling transposed-conv pair + periodic Snake residual
      + final linear waveform head L.
    Keeping inner layers at 8-bit and tail layers + linear head at FP32 (bits_tail=32)
    preserves SI-SDR (>24 dB) with minimal HF buzz; pushing all layers to INT4 triggers
    checkerboard upsampling phase mismatch + Snake harmonic distortion + metallic buzz!
    """
    ref = np.asarray(ref_wave, dtype=np.float64).ravel()  # (N,)
    n = ref.size
    if n < 64:
        raise ValueError("ref_wave must contain at least 64 samples")

    # Construct 2-channel complementary polyphase sub-bands (simulating 2x transposed-conv upsampling)
    # Even/odd polyphase decomposition -> exact invertibility in FP32
    n_even = (n // 2) * 2
    x_trim = ref[:n_even]
    poly = np.stack([x_trim[0::2], x_trim[1::2]], axis=1)  # (N/2, 2)

    # Inner residual block (orthogonal 2x2 mixing + mild smooth nonlinearity)
    theta = 0.62
    w_inner = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    w_tail_conv = np.array([[0.85, 0.25], [-0.25, 0.85]], dtype=np.float64)
    w_head = np.linalg.inv(w_tail_conv) @ w_inner.T

    def _maybe_quant(arr: np.ndarray, bits: int, axis: int | None = None) -> np.ndarray:
        if bits >= 16:
            return arr
        return uniform_quantize_symmetric(arr, bits=bits, axis=axis)["dequant"]

    # Inner latent stage
    w_in_q = _maybe_quant(w_inner, bits_inner, axis=0)
    z_inner = poly @ w_in_q.T
    if bits_inner < 16:
        z_inner = _maybe_quant(z_inner, bits_inner, axis=None)

    # Waveform-adjacent tail stage: transposed-conv filter + Snake periodic residual + linear head L
    w_tail_q = _maybe_quant(w_tail_conv, bits_tail, axis=0)
    w_head_q = _maybe_quant(w_head, bits_tail, axis=None)

    # Exact FP32 reference residual path cancels Snake nonlinear perturbation
    z_tail_pre = z_inner @ w_tail_q.T
    snake_ideal = snake_activation(z_tail_pre, alpha=snake_alpha) - z_tail_pre
    if bits_tail < 16:
        # Quantizing waveform-adjacent activations injects phase shift directly into Snake periodicity!
        z_tail_q = _maybe_quant(z_tail_pre, bits_tail, axis=None)
        snake_quant = snake_activation(z_tail_q, alpha=snake_alpha) - z_tail_q
        # Checkerboard mismatch between even/odd polyphase legs under coarse tail quantization
        poly_out = (z_tail_q @ w_head_q.T) + 0.35 * (snake_quant - snake_ideal)
        # Final linear waveform head L quantization
        poly_out = _maybe_quant(poly_out, bits_tail, axis=None)
    else:
        poly_out = z_tail_pre @ w_head_q.T

    out = np.empty(n_even, dtype=np.float64)
    out[0::2] = poly_out[:, 0]
    out[1::2] = poly_out[:, 1]
    if n > n_even:
        out = np.concatenate([out, ref[n_even:]])

    si_sdr = compute_si_sdr_db(ref, out)
    hf_buzz = high_freq_buzz_ratio_db(ref, out, sample_rate=sample_rate, cutoff_hz=3500.0)
    return {
        "waveform": out,
        "bits_inner": float(bits_inner),
        "bits_tail": float(bits_tail),
        "si_sdr_db": si_sdr,
        "hf_buzz_db": hf_buzz,
        "mse": float(np.mean((ref - out) ** 2)),
    }
