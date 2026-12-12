"""Appendix A pure-NumPy numerical & cross-repository convention traps (E20-01..E20-15).

Textbook anchor: Appendix A (``chapters/20_appendix-symbols-math.md``):
  - §20.1–§20.2 (N1–N9 global notation, tensor-axis bridge & Eq. (20-1)–(20-6)):
    HTK vs. Slaney Mel, even-level FSQ pre-shift rounding, (B, Q, T) vs. (B, T, Q)
    axis order, OT-CFM vs. DDPM velocity sign, CFG w vs. (w - 1), hop-normalized
    RTF, and binary MiB/GiB vs. decimal MB/GB conversions.
  - §20.4 (formula quick-reference cards, Eq. (20-7)–(20-18)):
    Log-Mel floor clamp, causal Conv1d left padding, RVQ/GQA/RoPE identities,
    CTC blank-collapse path mapping, SIM-o vs. SIM-r, and Whisper WER normalization.
  - §20.5 (E20-01..E20-15): Quantitative buggy-vs.-safe comparisons (Fig. 83).

Epistemic classification:
  - [Exact Algorithm]: All 15 trap verifiers (``trap_01_softmax_overflow`` through
    ``trap_15_whisper_normalizer_wer``) and ``run_all_traps`` implement exact
    closed-form identities, finite-precision IEEE-754 behaviors, or exact discrete
    algorithms directly transferable to production PyTorch/JAX/C++ codebases.

Zero-GPU deterministic implementations; each trap exposes both the buggy baseline
and the canonical safe fix.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from codes.chapters.ch14.core.text_normalization import whisper_style_normalize


# ---------------------------------------------------------------------------
# E20-01: Softmax overflow (float16 / float64 naive exp vs max-shifted LSE)
# ---------------------------------------------------------------------------
def trap_01_softmax_overflow() -> dict[str, Any]:
    """[Exact Algorithm] Compare naive exp(z)/sum(exp(z)) overflow AND two-step log(softmax(z)) fp32 underflow vs. fused log_softmax.

    Textbook anchor: Appendix A §20.5.1 (E20-01); Ch 00 §0.1.2, Eq. (0-3).
    """
    base_logits = np.array([2.0, 1.0, 0.0], dtype=np.float64)  # shape: (V=3,)
    shifted_fp16 = (base_logits + 100.0).astype(np.float16)  # shape: (3,)
    shifted_fp64 = base_logits + 1000.0  # shape: (3,)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        naive_fp16 = np.exp(shifted_fp16) / np.sum(np.exp(shifted_fp16))
        naive_fp64 = np.exp(shifted_fp64) / np.sum(np.exp(shifted_fp64))

        # Two-step log(softmax(z)) underflow trap in float32 on rare audio token z = [0.0, -105.0]
        # exp(-105.0) ~= 2.51e-46 < float32 subnormal floor 1.40e-45 -> rounds to exact 0.0f -> -log(0.0f) = +inf!
        underflow_logits_f32 = np.array([0.0, -105.0], dtype=np.float32)
        p_twostep_f32 = np.exp(underflow_logits_f32) / np.sum(np.exp(underflow_logits_f32))
        nll_twostep_f32 = float(-np.log(p_twostep_f32[1]))

    def stable_softmax(z: np.ndarray) -> np.ndarray:
        z64 = np.asarray(z, dtype=np.float64)
        z_shift = z64 - np.max(z64, axis=-1, keepdims=True)
        ex = np.exp(z_shift)
        return ex / np.sum(ex, axis=-1, keepdims=True)

    def fused_log_softmax_f32(z_f32: np.ndarray) -> np.ndarray:
        m = np.max(z_f32)
        shifted = z_f32 - m
        return shifted - np.float32(np.log(np.sum(np.exp(shifted))))

    fused_nll_f32 = float(-fused_log_softmax_f32(underflow_logits_f32)[1])
    exact_nll_f64 = float(105.0 + math.log1p(math.exp(-105.0)))

    ref_probs = stable_softmax(base_logits)
    safe_fp16 = stable_softmax(shifted_fp16)
    safe_fp64 = stable_softmax(shifted_fp64)

    return {
        "id": "E20-01",
        "naive_fp16_has_nan": bool(np.any(np.isnan(naive_fp16))),
        "naive_fp64_has_nan": bool(np.any(np.isnan(naive_fp64))),
        "twostep_fp32_underflow_is_inf": bool(math.isinf(nll_twostep_f32)),
        "fused_fp32_nll_target1": round(fused_nll_f32, 6),
        "fused_fp32_underflow_err": abs(fused_nll_f32 - exact_nll_f64),
        "ref_probs": [round(float(v), 6) for v in ref_probs],
        "safe_fp16_max_err": float(np.max(np.abs(safe_fp16 - ref_probs))),
        "safe_fp64_max_err": float(np.max(np.abs(safe_fp64 - ref_probs))),
        "fp16_overflow_threshold": round(float(math.log(float(np.finfo(np.float16).max))), 4),
    }


# ---------------------------------------------------------------------------
# E20-02: Log-Mel epsilon underflow & silence dynamic-range / gradient blowup
# ---------------------------------------------------------------------------
def trap_02_log_mel_eps_underflow() -> dict[str, Any]:
    """[Exact Algorithm] Compare log(0), additive tiny eps=1e-12, and floor clamp max(E, 1e-5).

    Textbook anchor: Appendix A §20.4.1 Eq. (20-8), §20.5.1 (E20-02).
    """
    # Mel energy vector: speech active frames + exact digital silence frame (0.0), shape: (T=4,)
    mel_energy = np.array([1.0, 0.25, 1e-4, 0.0], dtype=np.float64)

    with np.errstate(divide="ignore"):
        naive_log = np.log(mel_energy)

    eps_tiny = 1e-12
    eps_floor = 1e-5
    log_tiny = np.log(mel_energy + eps_tiny)  # shape: (4,)
    # Why clamp instead of +1e-12: avoids -27.6 nat silence cliff & 1e12 silence gradient blowup.
    log_clamped = np.log(np.maximum(mel_energy, eps_floor))  # shape: (4,)

    # Derivative d log(E + eps) / dE = 1 / (E + eps) at E = 0
    grad_tiny_at_zero = 1.0 / eps_tiny
    # For clamp max(E, eps_floor), gradient is 0 inside the dead silence floor
    grad_clamped_at_zero = 0.0

    # Dynamic range across active speech vs silence
    range_tiny = float(np.max(log_tiny) - np.min(log_tiny))
    range_clamped = float(np.max(log_clamped) - np.min(log_clamped))

    # Effect on per-utterance standardization (CMVN) of active speech frames
    active_tiny_z = (log_tiny[:3] - np.mean(log_tiny)) / (np.std(log_tiny) + 1e-8)
    active_clamp_z = (log_clamped[:3] - np.mean(log_clamped)) / (np.std(log_clamped) + 1e-8)

    return {
        "id": "E20-02",
        "naive_has_neg_inf": bool(np.any(np.isneginf(naive_log))),
        "log_tiny_silence": round(float(log_tiny[-1]), 4),
        "log_clamped_silence": round(float(log_clamped[-1]), 4),
        "dynamic_range_tiny_nats": round(range_tiny, 4),
        "dynamic_range_clamped_nats": round(range_clamped, 4),
        "grad_tiny_at_zero": grad_tiny_at_zero,
        "grad_clamped_at_zero": grad_clamped_at_zero,
        "cmvn_speech_shift_l2": round(float(np.linalg.norm(active_tiny_z - active_clamp_z)), 6),
    }


# ---------------------------------------------------------------------------
# E20-03: HTK vs Slaney Mel scale & filterbank normalization shift
# ---------------------------------------------------------------------------
def _mel_filterbank_htk(
    sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    fmax = sr / 2.0 if fmax is None else fmax
    m_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(f_c - f_l, 1e-12)
        down = (f_r - freqs) / max(f_r - f_c, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb, hz_pts[1:-1]


def _mel_filterbank_slaney(
    sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    fmax = sr / 2.0 if fmax is None else fmax
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f: float) -> float:
        if f < min_log_hz:
            return f / f_sp
        return min_log_mel + math.log(f / min_log_hz) / logstep

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        out = np.empty_like(m, dtype=np.float64)
        lin = m < min_log_mel
        out[lin] = m[lin] * f_sp
        out[~lin] = min_log_hz * np.exp(logstep * (m[~lin] - min_log_mel))
        return out

    m_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(m_pts)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(f_c - f_l, 1e-12)
        down = (f_r - freqs) / max(f_r - f_c, 1e-12)
        # Slaney area normalization: 2 / (f_r - f_l)
        enorm = 2.0 / max(f_r - f_l, 1e-12)
        fb[m] = enorm * np.maximum(0.0, np.minimum(up, down))
    return fb, hz_pts[1:-1]


def trap_03_htk_vs_slaney_mel_shift() -> dict[str, Any]:
    """[Exact Algorithm] Quantify center-frequency shift and log-Mel mismatch between HTK and Slaney (Whisper).

    Textbook anchor: Appendix A §20.2.2 Eq. (20-1), §20.5.1 (E20-03).
    """
    sr, n_fft, n_mels = 16000, 512, 80
    # fb_*: (n_mels=80, n_fft//2+1=257) triangular Mel filterbanks; c_*: (80,) center freqs in Hz
    fb_htk, c_htk = _mel_filterbank_htk(sr, n_fft, n_mels)
    fb_sla, c_sla = _mel_filterbank_slaney(sr, n_fft, n_mels)

    # Synthetic multi-formant voiced frame (f0=140 Hz, F1=700 Hz, F2=1200 Hz, F3=2500 Hz)
    t = np.arange(n_fft, dtype=np.float64) / sr  # shape: (n_fft=512,)
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))  # shape: (512,) periodic Hann
    sig = np.zeros(n_fft, dtype=np.float64)  # shape: (512,)
    for h in range(1, 25):
        fh = 140.0 * h
        env = (
            1.0 / math.sqrt(1.0 + ((fh - 700.0) / 50.0) ** 2)
            + 0.7 / math.sqrt(1.0 + ((fh - 1200.0) / 70.0) ** 2)
            + 0.4 / math.sqrt(1.0 + ((fh - 2500.0) / 100.0) ** 2)
        )
        sig += env * np.sin(2.0 * np.pi * fh * t)
    sig /= np.max(np.abs(sig))
    pow_spec = np.abs(np.fft.rfft(sig * win, n=n_fft)) ** 2  # shape: (n_fft//2+1=257,)

    # Why mismatch matters: Slaney is linear below 1 kHz + area-normalized, shifting both band IDs & scale.
    lm_htk = np.log(np.maximum(fb_htk @ pow_spec, 1e-10))  # shape: (80,)
    lm_sla = np.log(np.maximum(fb_sla @ pow_spec, 1e-10))  # shape: (80,)

    max_center_diff_hz = float(np.max(np.abs(c_htk - c_sla)))
    low_band_idx = int(np.argmax(np.abs(c_htk - c_sla)))
    mae_log_mel = float(np.mean(np.abs(lm_htk - lm_sla)))
    # Peak band index shift for F1=700 Hz
    peak_htk = int(np.argmax(lm_htk[:30]))
    peak_sla = int(np.argmax(lm_sla[:30]))

    return {
        "id": "E20-03",
        "max_center_diff_hz": round(max_center_diff_hz, 2),
        "max_diff_band_index": low_band_idx,
        "band_10_htk_hz": round(float(c_htk[10]), 2),
        "band_10_slaney_hz": round(float(c_sla[10]), 2),
        "f1_peak_band_htk": peak_htk,
        "f1_peak_band_slaney": peak_sla,
        "log_mel_mae_nats": round(mae_log_mel, 4),
    }


# ---------------------------------------------------------------------------
# E20-04: Even-level FSQ pre-shift rounding trap
# ---------------------------------------------------------------------------
def trap_04_even_fsq_preshift_rounding() -> dict[str, Any]:
    """[Exact Algorithm] Compare buggy post-shift vs. canonical pre-shift FSQ rounding for even L=4.

    Textbook anchor: Appendix A §20.2.2 Eq. (20-2), §20.5.1 (E20-04).
    """
    L = 4
    half_w = (L - 1.0) / 2.0  # 1.5; even L places canonical levels at half-integers {-1.5, -0.5, +0.5, +1.5}
    z = np.linspace(-6.0, 6.0, 2001, dtype=np.float64)  # shape: (2001,)
    bounded = np.tanh(z) * half_w  # shape: (2001,), strictly inside (-1.5, +1.5)

    # Buggy 1 (round BEFORE shifting): np.round((-1.5, +1.5)) only yields {-1, 0, +1} (3 levels!)
    naive_pre_round = np.round(bounded)
    naive_unique = np.unique(naive_pre_round)

    # Buggy 2 (scale by L/2=2.0 before round): yields {-2, -1, 0, +1, +2} (5 levels, index overflow!)
    naive_overshoot_unique = np.unique(np.round((L / 2.0) * np.tanh(z)))

    # Canonical Ch 0 pre-shift before rounding: bounded + half_w in (0, 3) -> round gives {0, 1, 2, 3}
    preshift_digits = np.clip(np.round(bounded + half_w).astype(int), 0, L - 1)
    preshift_unique = np.unique(preshift_digits)
    preshift_quant = preshift_digits.astype(np.float64) - half_w  # {-1.5, -0.5, +0.5, +1.5}
    # Check symmetry on symmetric domain excluding exact midpoint tie z=0
    z_sym = z[z != 0.0]
    q_sym = np.clip(np.round(np.tanh(z_sym) * half_w + half_w).astype(int), 0, L - 1) - half_w
    preshift_mean_symmetry_err = abs(float(np.mean(q_sym)))

    # Mentzer et al. (2309.15505) shift=atanh(0.5/half_l) variant: also maps z=0 cleanly off the 0.5 cliff
    eps = 1e-3
    half_l = (L - 1.0) * (1.0 - eps) / 2.0
    offset = 0.5
    shift = math.atanh(offset / half_l)
    mentzer_codes = np.round(np.tanh(z + shift) * half_l - offset)
    mentzer_unique = np.unique(mentzer_codes)
    mentzer_zero_val = float(math.tanh(0.0 + shift) * half_l - offset)

    # 4D codebook utilization loss under buggy post-shift: (3/4)^4 = 81/256 -> 68.36% dead codes!
    dead_code_pct_4d = (1.0 - (naive_unique.size / float(L)) ** 4) * 100.0

    return {
        "id": "E20-04",
        "target_levels": L,
        "naive_postshift_unique_count": int(naive_unique.size),
        "naive_postshift_unique_vals": [float(v) for v in naive_unique],
        "naive_overshoot_unique_count": int(naive_overshoot_unique.size),
        "preshift_unique_count": int(preshift_unique.size),
        "preshift_quant_vals": [float(v) for v in np.unique(preshift_quant)],
        "preshift_mean_symmetry_err": round(preshift_mean_symmetry_err, 8),
        "mentzer_unique_count": int(mentzer_unique.size),
        "mentzer_zero_input_val": round(mentzer_zero_val, 8),
        "dead_code_pct_4d_buggy": round(dead_code_pct_4d, 4),
    }


# ---------------------------------------------------------------------------
# E20-05: (B, T, Q) vs (B, Q, T) tensor axis reshape vs swapaxes bug
# ---------------------------------------------------------------------------
def trap_05_tensor_axis_btq_vs_bqt() -> dict[str, Any]:
    """[Exact Algorithm] Demonstrate silent corruption when reshaping (B, Q, T) -> (B, T, Q) instead of transpose.

    Textbook anchor: Appendix A §20.2.1 (N9), §20.4.2 Eq. (20-10), §20.5.1 (E20-05).
    """
    rng = np.random.default_rng(2026)
    B, Q, T, D = 2, 8, 8, 16  # Square Q=T=8 makes reshape silently succeed without ValueError!

    # Synthetic multi-stage RVQ embeddings: coarse q=0 has scale 1.0, deeper q decay geometrically
    scales = np.array([1.0 * (0.65 ** q) for q in range(Q)], dtype=np.float64)  # shape: (Q=8,)
    # Codebooks shape: (Q=8, V=16, D=16)
    V = 16
    codebooks = np.stack([rng.normal(0.0, scales[q], size=(V, D)) for q in range(Q)], axis=0)

    # Canonical EnCodec / Mimi codec output layout, shape: (B=2, Q=8, T=8)
    codes_bqt = rng.integers(0, V, size=(B, Q, T))

    def decode_btq(codes_btq: np.ndarray) -> np.ndarray:
        # Why decode expects (B, T, Q): sums per-codebook embeddings over q for each frame t -> (B, T, D).
        out = np.zeros((B, T, D), dtype=np.float64)  # shape: (B, T, D)
        for q in range(Q):
            out += codebooks[q][codes_btq[:, :, q]]
        return out

    # Correct bridge: swapaxes(1, 2) preserves semantic index pairing -> shape: (B, T, Q)
    codes_correct_btq = np.swapaxes(codes_bqt, 1, 2)
    # Buggy bridge: reshape(B, T, Q) reads C-order memory linearly, scrambling codebook & time axes!
    codes_buggy_btq = codes_bqt.reshape(B, T, Q)

    z_ref = decode_btq(codes_correct_btq)
    z_bug = decode_btq(codes_buggy_btq)

    sig_pow = float(np.mean(z_ref ** 2))
    err_pow = float(np.mean((z_ref - z_bug) ** 2))
    snr_bug_db = 10.0 * math.log10(sig_pow / max(err_pow, 1e-15))
    mismatch_rate = float(np.mean(codes_correct_btq != codes_buggy_btq))
    exact_roundtrip_err = float(np.max(np.abs(z_ref - decode_btq(np.transpose(codes_bqt, (0, 2, 1))))))

    return {
        "id": "E20-05",
        "shape_bqt": [B, Q, T],
        "reshape_silent_mismatch_rate": round(mismatch_rate, 4),
        "buggy_reshape_snr_db": round(snr_bug_db, 4),
        "swapaxes_roundtrip_err": exact_roundtrip_err,
    }


# ---------------------------------------------------------------------------
# E20-06: OT-CFM tau: 0 -> 1 vs DDPM t: 1 -> 0 velocity sign flip
# ---------------------------------------------------------------------------
def trap_06_otcfm_vs_ddpm_sign_flip() -> dict[str, Any]:
    """[Exact Algorithm] Show exact endpoint divergence when mixing OT-CFM (noise->data) and DDPM (data->noise) signs.

    Textbook anchor: Appendix A §20.2.2 Eq. (20-3), §20.4.3 Eq. (20-14), §20.5.2 (E20-06).
    """
    x0_noise = np.array([-1.0, 0.5], dtype=np.float64)  # shape: (2,)
    x1_data = np.array([2.0, -1.5], dtype=np.float64)  # shape: (2,)
    # Why sign flip doubles chord error: integrating -(x1 - x0) from x0 lands at 2*x0 - x1, 2*||x1 - x0|| away.
    v_otcfm = x1_data - x0_noise  # Canonical N2: tau: 0 (noise) -> 1 (data), shape: (2,)
    v_ddpm_style = x0_noise - x1_data  # Reverse convention: u = eps - x_data, shape: (2,)

    n_steps = 4
    dt = 1.0 / n_steps

    # Correct OT-CFM Euler: x_{k+1} = x_k + dt * v_otcfm
    x_ok = x0_noise.copy()
    for _ in range(n_steps):
        x_ok = x_ok + dt * v_otcfm

    # Buggy sign-flip integration: feeds v_ddpm_style into +dt Euler loop -> lands at 2*x0 - x1!
    x_flipped = x0_noise.copy()
    for _ in range(n_steps):
        x_flipped = x_flipped + dt * v_ddpm_style

    # Correct DDPM-convention reverse integration: x_{k+1} = x_k - dt * v_ddpm_style
    x_ddpm_ok = x0_noise.copy()
    for _ in range(n_steps):
        x_ddpm_ok = x_ddpm_ok - dt * v_ddpm_style

    err_ok = float(np.linalg.norm(x_ok - x1_data))
    err_ddpm_ok = float(np.linalg.norm(x_ddpm_ok - x1_data))
    err_flipped = float(np.linalg.norm(x_flipped - x1_data))
    expected_flipped_err = 2.0 * float(np.linalg.norm(x1_data - x0_noise))

    return {
        "id": "E20-06",
        "otcfm_endpoint_err": err_ok,
        "ddpm_correct_sign_err": err_ddpm_ok,
        "sign_flip_endpoint_err": round(err_flipped, 6),
        "theoretical_2x_chord_err": round(expected_flipped_err, 6),
        "x_flipped": [round(float(v), 4) for v in x_flipped],
    }


# ---------------------------------------------------------------------------
# E20-07: CFG w vs (w - 1) parameterization mismatch
# ---------------------------------------------------------------------------
def trap_07_cfg_w_vs_w_minus_1() -> dict[str, Any]:
    """[Exact Algorithm] Compare Form A: v_u + w*(v_c - v_u) vs. Form B: v_c + alpha*(v_c - v_u) where alpha = w - 1.

    Textbook anchor: Appendix A §20.2.2 Eq. (20-4), §20.5.2 (E20-07).
    """
    v_u = np.array([0.4, -0.2], dtype=np.float64)  # shape: (2,) unconditional velocity
    v_c = np.array([1.6, 0.8], dtype=np.float64)  # shape: (2,) conditional velocity

    def cfg_form_a(w: float) -> np.ndarray:
        return v_u + w * (v_c - v_u)

    def cfg_form_b(alpha: float) -> np.ndarray:
        return v_c + alpha * (v_c - v_u)

    # Identity: Form A(w) == Form B(w - 1)
    w_target = 3.0
    v_a = cfg_form_a(w_target)
    v_b_converted = cfg_form_b(w_target - 1.0)

    # Buggy pass: user passes w=3.0 directly into Form B -> effective w_eff = 4.0!
    v_b_buggy = cfg_form_b(w_target)
    # Unguided bug: user passes w=1.0 into Form B expecting unguided -> effective w_eff = 2.0!
    v_unguided_buggy = cfg_form_b(1.0)

    return {
        "id": "E20-07",
        "w_target": w_target,
        "converted_equivalence_err": float(np.linalg.norm(v_a - v_b_converted)),
        "buggy_effective_w": w_target + 1.0,
        "buggy_velocity_l2_err": round(float(np.linalg.norm(v_b_buggy - v_a)), 6),
        "unguided_pass_w1_to_form_b_err": round(float(np.linalg.norm(v_unguided_buggy - v_c)), 6),
        "norm_v_a": round(float(np.linalg.norm(v_a)), 6),
        "norm_v_buggy": round(float(np.linalg.norm(v_b_buggy)), 6),
    }


# ---------------------------------------------------------------------------
# E20-08: Streaming RTF normalized by window duration vs hop duration
# ---------------------------------------------------------------------------
def trap_08_rtf_window_vs_hop() -> dict[str, Any]:
    """[Exact Algorithm] Expose false real-time claim when dividing compute time by overlapping window instead of hop.

    Textbook anchor: Appendix A §20.2.2 Eq. (20-5) (N7), §20.5.2 (E20-08).
    """
    t_comp_ms = 100.0
    d_win_ms = 320.0
    d_hop_ms = 80.0
    stream_sec = 10.0

    # Why hop-normalized RTF governs stability: new audio arrives every d_hop_ms, not every d_win_ms.
    rtf_wrong_win = t_comp_ms / d_win_ms
    rtf_true_hop = t_comp_ms / d_hop_ms
    n_hops = int(round((stream_sec * 1000.0) / d_hop_ms))
    # Queue lag accumulated after stream_sec of continuous input
    queue_lag_ms = max(0.0, (t_comp_ms - d_hop_ms) * n_hops)

    return {
        "id": "E20-08",
        "rtf_wrong_window": round(rtf_wrong_win, 4),
        "rtfx_wrong_window": round(1.0 / rtf_wrong_win, 4),
        "rtf_true_hop": round(rtf_true_hop, 4),
        "rtfx_true_hop": round(1.0 / rtf_true_hop, 4),
        "false_realtime_claim": bool(rtf_wrong_win < 1.0 and rtf_true_hop > 1.0),
        "accumulated_queue_lag_10s_ms": round(queue_lag_ms, 2),
    }


# ---------------------------------------------------------------------------
# E20-09: Binary MiB/GiB vs decimal MB/GB VRAM and kbps vs KiB/s miscount
# ---------------------------------------------------------------------------
def trap_09_binary_mib_vs_decimal_mb() -> dict[str, Any]:
    """[Exact Algorithm] Quantify 7.37% GiB-vs-GB VRAM error and 8.192x kbps-vs-KiB/s bitrate confusion.

    Textbook anchor: Appendix A §20.2.2 Eq. (20-6) (N8), §20.5.2 (E20-09).
    """
    # Example: 7B FP16 weights + KV cache on a 24 GiB GPU
    raw_bytes = int(24.5 * (1000 ** 3))  # 24.5 decimal GB
    size_gb_decimal = raw_bytes / (1000 ** 3)
    size_gib_binary = raw_bytes / (1024 ** 3)

    # Reverse OOM scenario: engineer budgets 23.0 GiB (24.696 GB) thinking "23 < 24 GB"
    alloc_bytes = int(23.0 * (1024 ** 3))
    alloc_gb = alloc_bytes / (1000 ** 3)
    gpu_24gb_decimal_bytes = 24 * (1000 ** 3)
    oom_margin_mib = (gpu_24gb_decimal_bytes - alloc_bytes) / (1024 ** 2)

    gib_over_gb_ratio = (1024 ** 3) / (1000 ** 3)
    mib_over_mb_ratio = (1024 ** 2) / (1000 ** 2)

    # Bitrate vs binary byte-rate confusion: 1.1 kbps (Mimi 8-CB)
    bitrate_kbps = 1.1
    true_bytes_per_sec = bitrate_kbps * 1000.0 / 8.0
    wrong_kib_per_sec_bytes = bitrate_kbps * 1024.0  # treating kbps as KiB/s!
    bitrate_confusion_factor = wrong_kib_per_sec_bytes / true_bytes_per_sec

    return {
        "id": "E20-09",
        "gib_vs_gb_pct": round((gib_over_gb_ratio - 1.0) * 100.0, 4),
        "mib_vs_mb_pct": round((mib_over_mb_ratio - 1.0) * 100.0, 4),
        "raw_24p5_gb_in_gib": round(size_gib_binary, 4),
        "alloc_23_gib_in_gb": round(alloc_gb, 4),
        "oom_if_24gb_decimal_mib": round(oom_margin_mib, 2),
        "mimi_1p1kbps_true_Bps": round(true_bytes_per_sec, 2),
        "kbps_vs_KiBps_error_factor": round(bitrate_confusion_factor, 4),
    }


# ---------------------------------------------------------------------------
# E20-10: SIM-o (original prompt) vs SIM-r (codec-reconstructed prompt) mismatch
# ---------------------------------------------------------------------------
def trap_10_sim_o_vs_sim_r_mismatch() -> dict[str, Any]:
    """[Exact Algorithm] Demonstrate how SIM-r masks shared codec channel drift and inflates speaker similarity.

    Textbook anchor: Appendix A §20.4.4 Eq. (20-18), §20.5.2 (E20-10).
    """
    rng = np.random.default_rng(2026)
    dim = 192
    # Unit speaker embedding of original clean prompt, shape: (D=192,)
    e_orig = rng.normal(0.0, 1.0, size=dim)
    e_orig /= np.linalg.norm(e_orig)

    # Why Gram-Schmidt orthogonalization: cleanly isolates shared codec coloration from true speaker identity.
    # Systematic low-bitrate codec coloration orthogonal to true speaker vector, shape: (192,)
    codec_bias = rng.normal(0.0, 1.0, size=dim)
    codec_bias -= np.dot(codec_bias, e_orig) * e_orig
    codec_bias /= np.linalg.norm(codec_bias)

    # Independent synthesis drift orthogonal to both
    syn_noise = rng.normal(0.0, 1.0, size=dim)
    syn_noise -= np.dot(syn_noise, e_orig) * e_orig
    syn_noise -= np.dot(syn_noise, codec_bias) * codec_bias
    syn_noise /= np.linalg.norm(syn_noise)

    # Reconstructed prompt through the same codec: carries alpha * codec_bias
    alpha_codec = 0.55
    e_recon = e_orig + alpha_codec * codec_bias
    e_recon /= np.linalg.norm(e_recon)

    # Synthesized utterance decoded through the same codec: carries alpha_codec + synthesis error
    beta_syn = 0.40
    e_gen = e_orig + alpha_codec * codec_bias + beta_syn * syn_noise
    e_gen /= np.linalg.norm(e_gen)

    sim_o = float(np.dot(e_gen, e_orig))
    sim_r = float(np.dot(e_gen, e_recon))
    inflation = sim_r - sim_o

    # Analytical values:
    # sim_o = 1 / sqrt(1 + alpha^2 + beta^2)
    # sim_r = (1 + alpha^2) / (sqrt(1 + alpha^2) * sqrt(1 + alpha^2 + beta^2)) = sqrt(1 + alpha^2) * sim_o
    analytic_sim_o = 1.0 / math.sqrt(1.0 + alpha_codec ** 2 + beta_syn ** 2)
    analytic_sim_r = math.sqrt(1.0 + alpha_codec ** 2) * analytic_sim_o

    return {
        "id": "E20-10",
        "sim_o": round(sim_o, 6),
        "sim_r": round(sim_r, 6),
        "sim_r_inflation": round(inflation, 6),
        "analytic_match_err": float(abs(sim_o - analytic_sim_o) + abs(sim_r - analytic_sim_r)),
    }


# ---------------------------------------------------------------------------
# E20-11: CTC blank-collapse order (merge-then-strip vs strip-then-merge)
# ---------------------------------------------------------------------------
def trap_11_ctc_blank_collapse_order() -> dict[str, Any]:
    """[Exact Algorithm] Verify canonical CTC B(pi) (merge repeats BEFORE removing blank) vs. buggy reverse order.

    Textbook anchor: Appendix A §20.4.3 Eq. (20-13), §20.5.3 (E20-11).
    """
    blank = "_"

    def ctc_collapse_correct(path: list[str]) -> str:
        # Why merge before stripping blank: blank acts as separator so repeated letters ("a", "_", "a") survive as "aa".
        merged: list[str] = []
        for tok in path:
            if not merged or tok != merged[-1]:
                merged.append(tok)
        return "".join(tok for tok in merged if tok != blank)

    def ctc_collapse_buggy(path: list[str]) -> str:
        stripped = [tok for tok in path if tok != blank]
        merged: list[str] = []
        for tok in stripped:
            if not merged or tok != merged[-1]:
                merged.append(tok)
        return "".join(merged)

    cases = [
        (["a", "a", "_"], "a"),
        (["a", "_", "a"], "aa"),
        (["h", "e", "l", "l", "_", "l", "o"], "hello"),
        (["b", "o", "_", "o", "k"], "book"),
    ]
    correct_outputs = [ctc_collapse_correct(p) for p, _ in cases]
    buggy_outputs = [ctc_collapse_buggy(p) for p, _ in cases]
    expected_outputs = [exp for _, exp in cases]

    return {
        "id": "E20-11",
        "correct_matches_expected": bool(correct_outputs == expected_outputs),
        "buggy_corrupt_count": int(sum(b != e for b, e in zip(buggy_outputs, expected_outputs))),
        "double_a_correct": correct_outputs[1],
        "double_a_buggy": buggy_outputs[1],
        "hello_correct": correct_outputs[2],
        "hello_buggy": buggy_outputs[2],
        "book_correct": correct_outputs[3],
        "book_buggy": buggy_outputs[3],
    }


# ---------------------------------------------------------------------------
# E20-12: Causal vs symmetric Conv1d future lookahead leak
# ---------------------------------------------------------------------------
def trap_12_causal_vs_symmetric_conv1d() -> dict[str, Any]:
    """[Exact Algorithm] Compare 3-layer dilated Conv1d under causal left-padding vs. symmetric same-padding.

    Textbook anchor: Appendix A §20.4.1 Eq. (20-9), §20.5.3 (E20-12).
    """
    rng = np.random.default_rng(2026)
    T = 40
    x = rng.normal(0.0, 1.0, size=T)  # shape: (T=40,)
    x_perturbed = x.copy()  # shape: (40,)
    t0 = 20
    x_perturbed[t0 + 1] += 5.0  # Single impulse
    x_step = x.copy()
    x_step[t0 + 1 :] += 5.0  # Sustained step, same onset and amplitude

    layers = [(3, 1), (3, 2), (3, 4)]  # (kernel_size, dilation)
    kernels = [rng.normal(0.0, 0.5, size=k) for k, _ in layers]  # list of 3 arrays, each shape: (k=3,)

    def run_conv_stack(sig: np.ndarray, causal: bool) -> np.ndarray:
        h = sig.copy()  # shape: (T,)
        for (k, d), w in zip(layers, kernels):
            pad_total = (k - 1) * d
            # Why P_left=(k-1)*d, P_right=0: Eq. (20-9) guarantees y[t] depends only on x[<= t].
            if causal:
                padded = np.pad(h, (pad_total, 0), mode="constant")  # shape: (T + pad_total,)
            else:
                pad_l = pad_total // 2
                pad_r = pad_total - pad_l
                padded = np.pad(h, (pad_l, pad_r), mode="constant")  # shape: (T + pad_total,)
            out = np.zeros_like(h)  # shape: (T,)
            for j in range(k):
                out += w[j] * padded[j * d : j * d + h.size]
            h = out
        return h

    y_c1 = run_conv_stack(x, causal=True)
    y_c2 = run_conv_stack(x_perturbed, causal=True)
    y_s1 = run_conv_stack(x, causal=False)
    y_s2 = run_conv_stack(x_perturbed, causal=False)

    causal_future_leak = float(np.max(np.abs(y_c1[: t0 + 1] - y_c2[: t0 + 1])))
    sym_future_leak = float(np.max(np.abs(y_s1[: t0 + 1] - y_s2[: t0 + 1])))
    step_c = (run_conv_stack(x_step, causal=True) - y_c1)[: t0 + 1]
    step_s = (run_conv_stack(x_step, causal=False) - y_s1)[: t0 + 1]
    # Exact symmetric lookahead radius = sum((k-1)*d/2) = 1 + 2 + 4 = 7 samples
    sym_lookahead_samples = sum(((k - 1) * d) // 2 for k, d in layers)
    # Count how many past/present indices <= t0 were contaminated
    contaminated_indices = int(np.sum(np.abs(y_s1[: t0 + 1] - y_s2[: t0 + 1]) > 1e-12))

    return {
        "id": "E20-12",
        "causal_future_leak_max": causal_future_leak,
        "symmetric_future_leak_max": round(sym_future_leak, 6),
        "symmetric_lookahead_samples": sym_lookahead_samples,
        "symmetric_contaminated_past_steps": contaminated_indices,
        "causal_step_leak_max": float(np.max(np.abs(step_c))),
        "symmetric_step_leak_max": round(float(np.max(np.abs(step_s))), 6),
        "symmetric_step_contaminated_past_steps": int(np.count_nonzero(np.abs(step_s) > 1e-12)),
    }


# ---------------------------------------------------------------------------
# E20-13: RoPE frequency base theta mismatch (10,000 vs 1,000,000)
# ---------------------------------------------------------------------------
def _apply_rope(vec: np.ndarray, pos: int, theta_base: float) -> np.ndarray:
    """Apply 1D rotary position embedding to a single head vector (Appendix A Eq. (20-12))."""
    d = vec.size
    idx = np.arange(0, d, 2, dtype=np.float64)  # shape: (d/2,)
    inv_freq = 1.0 / (theta_base ** (idx / d))  # shape: (d/2,)
    angles = pos * inv_freq  # shape: (d/2,)
    c, s = np.cos(angles), np.sin(angles)  # shape: (d/2,)
    x_even, x_odd = vec[0::2], vec[1::2]  # shape: (d/2,)
    out = np.empty_like(vec, dtype=np.float64)  # shape: (d,)
    out[0::2] = x_even * c - x_odd * s
    out[1::2] = x_even * s + x_odd * c
    return out


def trap_13_rope_theta_base_mismatch() -> dict[str, Any]:
    """[Exact Algorithm] Quantify attention score corruption when mixing RoPE theta=10,000 vs. theta=1,000,000.

    Textbook anchor: Appendix A §20.4.2 Eq. (20-12), §20.5.3 (E20-13).
    """
    rng = np.random.default_rng(2026)
    d = 64
    q = rng.normal(0.0, 1.0, size=d) / math.sqrt(d)  # shape: (d=64,)
    k = q.copy()  # shape: (64,); identical semantic vector so true score peaks when aligned

    # Positions spanning 5-minute 25 Hz audio context (7,500 tokens)
    m_pos = 4000
    lags = [0, 16, 128, 1024, 3000]
    scores_1m = []
    scores_10k = []
    for lag in lags:
        n_pos = m_pos - lag
        s_1m = float(np.dot(_apply_rope(q, m_pos, 1_000_000.0), _apply_rope(k, n_pos, 1_000_000.0)))
        s_10k = float(np.dot(_apply_rope(q, m_pos, 10_000.0), _apply_rope(k, n_pos, 10_000.0)))
        scores_1m.append(s_1m)
        scores_10k.append(s_10k)

    # Also test mixed-base bug: Q rotated with 1e6, K cached with 1e4 (breaks relative invariance!)
    dot_mixed_a = float(np.dot(_apply_rope(q, 100, 1_000_000.0), _apply_rope(k, 100, 10_000.0)))
    dot_mixed_b = float(np.dot(_apply_rope(q, 500, 1_000_000.0), _apply_rope(k, 500, 10_000.0)))
    dot_same_a = float(np.dot(_apply_rope(q, 100, 1_000_000.0), _apply_rope(k, 100, 1_000_000.0)))
    dot_same_b = float(np.dot(_apply_rope(q, 500, 1_000_000.0), _apply_rope(k, 500, 1_000_000.0)))

    return {
        "id": "E20-13",
        "score_lag_1024_theta_1m": round(scores_1m[3], 6),
        "score_lag_1024_theta_10k": round(scores_10k[3], 6),
        "score_lag_3000_theta_1m": round(scores_1m[4], 6),
        "score_lag_3000_theta_10k": round(scores_10k[4], 6),
        "same_base_shift_invariance_err": abs(dot_same_a - dot_same_b),
        "mixed_base_shift_invariance_err": round(abs(dot_mixed_a - dot_mixed_b), 6),
    }


# ---------------------------------------------------------------------------
# E20-14: GQA KV-head broadcast mistake (repeat vs tile)
# ---------------------------------------------------------------------------
def trap_14_gqa_kv_head_broadcast() -> dict[str, Any]:
    """[Exact Algorithm] Expose head-pairing corruption from np.tile(KV) instead of np.repeat(KV) in GQA.

    Textbook anchor: Appendix A §20.4.2 Eq. (20-12), §20.5.3 (E20-14).
    """
    rng = np.random.default_rng(2026)
    n_q, n_kv, seq_len, d_k = 8, 2, 6, 4
    group_size = n_q // n_kv

    Q = rng.normal(0.0, 1.0, size=(n_q, seq_len, d_k))  # shape: (n_q=8, T=6, d_k=4)
    K = rng.normal(0.0, 1.0, size=(n_kv, seq_len, d_k))  # shape: (n_kv=2, T=6, d_k=4)
    # Distinct value signatures per KV head so mismatch is unambiguous, shape: (n_kv=2, T=6, d_k=4)
    V = np.stack(
        [np.full((seq_len, d_k), 1.0), np.full((seq_len, d_k), -3.0)],
        axis=0,
    )

    def attn(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) / math.sqrt(d_k)  # shape: (n_q, T, T)
        mask = np.triu(np.full((seq_len, seq_len), -1e9), k=1)  # shape: (T, T) causal upper mask
        scores = scores + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= np.sum(w, axis=-1, keepdims=True)
        return np.matmul(w, v)  # shape: (n_q, T, d_k)

    # Why repeat not tile: contiguous query-head groups [0..3] must share KV 0 and [4..7] share KV 1.
    K_rep = np.repeat(K, group_size, axis=0)  # shape: (n_q=8, T=6, d_k=4)
    V_rep = np.repeat(V, group_size, axis=0)  # shape: (8, 6, 4)
    out_correct = attn(Q, K_rep, V_rep)

    # Buggy broadcast: np.tile interleaves [0, 1, 0, 1, 0, 1, 0, 1], corrupting 4 of 8 query heads!
    K_tile = np.tile(K, (group_size, 1, 1))  # shape: (8, 6, 4)
    V_tile = np.tile(V, (group_size, 1, 1))  # shape: (8, 6, 4)
    out_buggy = attn(Q, K_tile, V_tile)

    per_head_err = np.max(np.abs(out_correct - out_buggy), axis=(1, 2))
    corrupted_heads = [int(h) for h in range(n_q) if per_head_err[h] > 1e-9]

    return {
        "id": "E20-14",
        "n_q_heads": n_q,
        "n_kv_heads": n_kv,
        "corrupted_query_heads": corrupted_heads,
        "corrupted_head_count": len(corrupted_heads),
        "max_abs_err": round(float(np.max(per_head_err)), 6),
        "correct_head1_val": round(float(out_correct[1, 0, 0]), 4),
        "buggy_head1_val": round(float(out_buggy[1, 0, 0]), 4),
    }


# ---------------------------------------------------------------------------
# E20-15: Whisper text normalizer WER inflation / phantom gap
# ---------------------------------------------------------------------------
def _levenshtein(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Exact Wagner-Fischer DP returning (substitutions, deletions, insertions)."""
    m, n = len(ref), len(hyp)
    dp = np.zeros((m + 1, n + 1), dtype=np.int64)  # shape: (m+1, n+1) edit-distance table
    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    # Backtrace S, D, I
    i, j = m, n
    sub = dele = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                sub += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return sub, dele, ins


def _norm_basic(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s']", " ", text.lower())
    return cleaned.split()


def _norm_custom_seven_rules(text: str) -> list[str]:
    """Seven hand-written rules tailored to the E20-15 sentence pair.

    Why: this is deliberately not Whisper's official EnglishTextNormalizer and
    not the generic ``whisper_style_normalize`` of §14.3.2. It exists only to
    show that a per-example rule set can drive WER down to 0.00%.
    """
    s = text.lower()
    replacements = [
        (r"\bgonna\b", "going to"),
        (r"\bwanna\b", "want to"),
        (r"\bcolour\b", "color"),
        (r"\bdr\.(?=\s|$)", "doctor"),
        (r"\btwo thousand twenty six\b", "2026"),
        (r"\btwenty dollars\b", "$20"),
        (r"\buh\b|\bum\b", ""),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    s = re.sub(r"[^\w\s$]", " ", s)
    return s.split()


def trap_15_whisper_normalizer_wer() -> dict[str, Any]:
    """[Exact Algorithm] Quantify phantom WER swings across Raw, Basic, custom-7-rule, and generic §14.3.2 normalizers.

    Textbook anchor: Appendix A §20.4.4 Eq. (20-18), §20.5.3 (E20-15).
    """
    ref = "In 2026, Dr. Lee is going to buy the color kit for $20."
    hyp = "in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"

    raw_ref, raw_hyp = ref.split(), hyp.split()
    s_raw, d_raw, i_raw = _levenshtein(raw_ref, raw_hyp)
    wer_raw = (s_raw + d_raw + i_raw) / len(raw_ref)

    b_ref, b_hyp = _norm_basic(ref), _norm_basic(hyp)
    s_b, d_b, i_b = _levenshtein(b_ref, b_hyp)
    wer_basic = (s_b + d_b + i_b) / len(b_ref)

    c_ref, c_hyp = _norm_custom_seven_rules(ref), _norm_custom_seven_rules(hyp)
    s_c, d_c, i_c = _levenshtein(c_ref, c_hyp)
    wer_custom = (s_c + d_c + i_c) / len(c_ref)

    g_ref = whisper_style_normalize(ref).split()
    g_hyp = whisper_style_normalize(hyp).split()
    s_g, d_g, i_g = _levenshtein(g_ref, g_hyp)
    wer_generic = (s_g + d_g + i_g) / len(g_ref)

    return {
        "id": "E20-15",
        "wer_raw_pct": round(wer_raw * 100.0, 2),
        "wer_basic_pct": round(wer_basic * 100.0, 2),
        "wer_custom_rules_pct": round(wer_custom * 100.0, 2),
        "wer_generic_rules_pct": round(wer_generic * 100.0, 2),
        "custom_swing_pp": round((wer_raw - wer_custom) * 100.0, 2),
        "generic_swing_pp": round((wer_raw - wer_generic) * 100.0, 2),
        "raw_edits": {"S": s_raw, "D": d_raw, "I": i_raw, "N": len(raw_ref)},
        "custom_edits": {"S": s_c, "D": d_c, "I": i_c, "N": len(c_ref)},
        "generic_edits": {"S": s_g, "D": d_g, "I": i_g, "N": len(g_ref)},
    }


def run_all_traps() -> dict[str, dict[str, Any]]:
    """[Exact Algorithm] Run all 15 Appendix A numerical traps (E20-01..E20-15) deterministically.

    Textbook anchor: Appendix A §20.5 (E20-01..E20-15), Eq. (20-1)–(20-18).
    """
    fns = [
        trap_01_softmax_overflow,
        trap_02_log_mel_eps_underflow,
        trap_03_htk_vs_slaney_mel_shift,
        trap_04_even_fsq_preshift_rounding,
        trap_05_tensor_axis_btq_vs_bqt,
        trap_06_otcfm_vs_ddpm_sign_flip,
        trap_07_cfg_w_vs_w_minus_1,
        trap_08_rtf_window_vs_hop,
        trap_09_binary_mib_vs_decimal_mb,
        trap_10_sim_o_vs_sim_r_mismatch,
        trap_11_ctc_blank_collapse_order,
        trap_12_causal_vs_symmetric_conv1d,
        trap_13_rope_theta_base_mismatch,
        trap_14_gqa_kv_head_broadcast,
        trap_15_whisper_normalizer_wer,
    ]
    out: dict[str, dict[str, Any]] = {}
    for fn in fns:
        res = fn()
        out[res["id"]] = res
    return out
