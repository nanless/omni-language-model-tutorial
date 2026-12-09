"""Chapter 16 core sub-module 3: Waveform, codec-latent & Redwing graph watermarks.

Textbook anchor: Chapter 16 §16.3.1–16.3.3 (Eq. 16-13..16-18) & §16.4.1 (Eq. 16-20..16-22)
  - §16.3.1 & §16.3.3: Psychoacoustically masked spread-spectrum waveform watermark,
    binomial p-value, and AudioMarkBench RVQ neural-codec re-encoding washout (Eq. 16-13..16-14)
  - §16.3.2 & §16.3.3: Informed dirty-paper (STDM) codec-latent watermarking surviving
    unseen RVQ re-encoding (Eq. 16-15)
  - §16.3.2 & §16.3.3: Redwing graph-Laplacian Fiedler spectral token watermark and exact
    Markov retokenization eigen-decay theorem (Eq. 16-16..16-18)
  - §16.4.1: Re-encoding AWGN Shannon-Hartley watermark capacity bound (Eq. 16-20..16-22)

Epistemic classification:
  - [Exact Algorithm]: watermark_capacity_and_pvalue, spread_spectrum_embed,
    spread_spectrum_detect, _bandlimited_pn_matrix, _local_energy_envelope, _build_codec_basis
  - [Mechanistic Toy]: _build_trained_rvq_codebooks, simulate_neural_codec_reencode,
    codec_latent_watermark_embed_and_detect, redwing_graph_laplacian_watermark

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from codes.chapters.ch00.core.math_foundations import istft_1d, rvq_encode_decode, stable_softmax, stft_1d
from codes.chapters.ch16.core.adversarial_pgd import compute_snr_db

__all__ = [
    "codec_latent_watermark_embed_and_detect",
    "redwing_graph_laplacian_watermark",
    "simulate_neural_codec_reencode",
    "spread_spectrum_detect",
    "spread_spectrum_embed",
    "watermark_capacity_and_pvalue",
]


def watermark_capacity_and_pvalue(
    n_bits: int,
    n_errors: int,
    *,
    bandwidth_hz: float = 2000.0,
    snr_eff_linear: float | None = None,
) -> dict[str, float]:
    """[Exact Algorithm] Exact binomial detection p-value & Shannon-Hartley capacity.

    Textbook anchor: Ch 16 §16.3.3 Eq. (16-14) & §16.4.1 Eq. (16-20)–(16-22).
    Uses exact integer combinatorics for n_bits <= 1000 and log-space lgamma +
    log-sum-exp for larger payloads to prevent float64 OverflowError.
    """
    if n_bits < 1 or not (0 <= n_errors <= n_bits):
        raise ValueError("require n_bits >= 1 and 0 <= n_errors <= n_bits")
    n_correct = n_bits - n_errors
    ber = n_errors / float(n_bits)
    if n_bits <= 1000:
        # Eq. (16-14): exact one-sided null probability under fair-coin bit guesses.
        tail_sum = sum(math.comb(n_bits, k) for k in range(n_correct, n_bits + 1))
        p_value = math.ldexp(float(tail_sum), -n_bits)
    else:
        # Log-space binomial tail via lgamma avoids float64 overflow when 2**n_bits > 1e308.
        log_half = -math.log(2.0)
        log_n_fact = math.lgamma(n_bits + 1)
        log_terms = [
            log_n_fact - math.lgamma(k + 1) - math.lgamma(n_bits - k + 1) + n_bits * log_half
            for k in range(n_correct, n_bits + 1)
        ]
        max_lt = max(log_terms)
        p_value = min(1.0, max(0.0, math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)))
    z_score = (n_correct - 0.5 * n_bits) / math.sqrt(0.25 * n_bits)
    out = {
        "n_bits": float(n_bits),
        "n_correct": float(n_correct),
        "n_errors": float(n_errors),
        "ber": float(ber),
        "p_value": float(p_value),
        "z_score": float(z_score),
    }
    if snr_eff_linear is not None:
        if snr_eff_linear < 0.0:
            raise ValueError("snr_eff_linear must be >= 0")
        # Eq. (16-21): exact Shannon-Hartley AWGN channel capacity C = B * log2(1 + SNR).
        out["capacity_bps"] = bandwidth_hz * math.log2(1.0 + snr_eff_linear)
    return out


def _bandlimited_pn_matrix(
    n_samples: int,
    n_bits: int,
    key_seed: int,
    sample_rate: int,
    band_hz: tuple[float, float],
) -> np.ndarray:
    """[Exact Algorithm] Unit-norm band-limited Gram-Schmidt orthogonalized PN carriers (K, N).

    Textbook anchor: Ch 16 §16.3.3, Eq. (16-13).
    Why Gram-Schmidt: exact orthogonality eliminates inter-bit cross-talk at matched-filter detection.
    """
    rng = np.random.default_rng(key_seed)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)  # (N//2 + 1,)
    mask = ((freqs >= band_hz[0]) & (freqs <= band_hz[1])).astype(np.float64)  # (N//2 + 1,)
    raw = rng.standard_normal((n_bits, n_samples))  # (K, N)
    specs = np.fft.rfft(raw, axis=1) * mask[None, :]  # (K, N//2 + 1)
    carriers = np.fft.irfft(specs, n=n_samples, axis=1)  # (K, N)
    for k in range(n_bits):
        v = carriers[k]
        for j in range(k):
            v = v - np.dot(v, carriers[j]) * carriers[j]
        carriers[k] = v / (float(np.linalg.norm(v)) + 1e-12)
    return carriers


def _local_energy_envelope(signal: np.ndarray, win_samples: int = 320) -> np.ndarray:
    """[Exact Algorithm] Smooth local RMS auditory-masking envelope (N,).

    Textbook anchor: Ch 16 §16.3.3, Eq. (16-13) (envelope e modulating spread-spectrum carrier).
    """
    sq = signal * signal  # (N,)
    kernel = np.ones(win_samples, dtype=np.float64) / float(win_samples)  # (W,)
    env = np.sqrt(np.convolve(sq, kernel, mode="same") + 1e-8)  # (N,)
    return env / (float(np.mean(env)) + 1e-12)


def spread_spectrum_embed(
    signal: np.ndarray,
    bits: np.ndarray | list[int],
    *,
    key_seed: int = 1607,
    alpha: float = 0.024,
    sample_rate: int = 16000,
    band_hz: tuple[float, float] = (3600.0, 6800.0),
) -> tuple[np.ndarray, dict[str, float]]:
    """[Exact Algorithm] Embed K bits via psychoacoustically masked spread-spectrum watermark.

    Textbook anchor: Ch 16 §16.3.3, Eq. (16-13), Experiment E16-07.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    b_arr = np.asarray(bits, dtype=int).ravel()  # (K,)
    if x.size < 512 or b_arr.size < 1 or not np.all((b_arr == 0) | (b_arr == 1)):
        raise ValueError("signal must be >= 512 samples and bits must be binary {0, 1}")
    polar = 2.0 * b_arr - 1.0  # (K,) in {-1, +1}
    carriers = _bandlimited_pn_matrix(x.size, b_arr.size, key_seed, sample_rate, band_hz)  # (K, N)
    env = _local_energy_envelope(x)  # (N,)
    # Eq. (16-13): modulate orthogonal PN sum by speech envelope so watermark hides in active vowels.
    wm_raw = (polar @ carriers) * env  # (N,)
    x_rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    wm_rms = float(np.sqrt(np.mean(wm_raw * wm_raw))) + 1e-12
    wm = wm_raw * (alpha * x_rms / wm_rms)  # (N,)
    y = x + wm  # (N,)
    return y, {"snr_db": compute_snr_db(x, y), "alpha": float(alpha)}


def spread_spectrum_detect(
    signal: np.ndarray,
    n_bits: int,
    *,
    key_seed: int = 1607,
    sample_rate: int = 16000,
    band_hz: tuple[float, float] = (3600.0, 6800.0),
    true_bits: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """[Exact Algorithm] Matched-filter correlation detector for spread-spectrum watermark.

    Textbook anchor: Ch 16 §16.3.3, Eq. (16-13) & Eq. (16-14), Experiments E16-07 & E16-08.
    """
    y = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    carriers = _bandlimited_pn_matrix(y.size, n_bits, key_seed, sample_rate, band_hz)  # (K, N)
    freqs = np.fft.rfftfreq(y.size, d=1.0 / sample_rate)  # (N//2 + 1,)
    mask = ((freqs >= band_hz[0]) & (freqs <= band_hz[1])).astype(np.float64)
    # Band-pass prefilter strips out-of-band speech formants that would raise correlation variance.
    y_band = np.fft.irfft(np.fft.rfft(y) * mask, n=y.size)  # (N,)
    corrs = carriers @ y_band  # (K,)
    norm = float(np.linalg.norm(y_band)) + 1e-12
    norm_corrs = corrs / norm  # (K,)
    decoded = (corrs >= 0.0).astype(int)  # (K,)
    res: dict[str, Any] = {
        "decoded_bits": decoded, "correlations": norm_corrs, "mean_abs_corr": float(np.mean(np.abs(norm_corrs))),
    }
    if true_bits is not None:
        tb = np.asarray(true_bits, dtype=int).ravel()  # (K,)
        n_err = int(np.sum(decoded != tb))
        res.update(watermark_capacity_and_pvalue(n_bits, n_err))
    return res


def _build_codec_basis(n_low_bins: int, latent_dim: int) -> np.ndarray:
    """[Exact Algorithm] Orthonormal DCT-II matrix (latent_dim, n_low_bins) for perceptual codec.

    Textbook anchor: Ch 16 §16.3.1 (compact perceptual log-magnitude spectral manifold).
    """
    k = np.arange(latent_dim, dtype=np.float64)[:, None]  # (D, 1)
    n = np.arange(n_low_bins, dtype=np.float64)[None, :]  # (1, F_lo)
    basis = np.cos(math.pi * (n + 0.5) * k / float(n_low_bins))  # (D, F_lo)
    basis[0] *= 1.0 / math.sqrt(float(n_low_bins))
    if latent_dim > 1:
        basis[1:] *= math.sqrt(2.0 / float(n_low_bins))
    return basis


def _build_trained_rvq_codebooks(
    lat_norm: np.ndarray,
    n_codebooks: int,
    codebook_size: int,
    seed: int,
) -> list[np.ndarray]:
    """[Mechanistic Toy] Build deterministic residual-adapted RVQ codebooks (Q x (K_cb, D)).

    Textbook anchor: Ch 16 §16.3.1 (AudioMarkBench neural RVQ re-encoding bottleneck).
    """
    rng = np.random.default_rng(seed)
    n_frames, dim = lat_norm.shape
    residual = lat_norm.copy()  # (T, D)
    cbs: list[np.ndarray] = []
    for _ in range(n_codebooks):
        # Sample residual frames + deterministic jitter to model unseen codec domain mismatch.
        pick = rng.choice(n_frames, size=codebook_size, replace=(n_frames < codebook_size))
        std_r = float(np.std(residual)) + 1e-6
        cb = residual[pick] + rng.normal(0.0, 0.14 * std_r, size=(codebook_size, dim))  # (K_cb, D)
        # Single fast Lloyd refinement pass for realistic RVQ distortion without heavy compute.
        dists = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)  # (T, K_cb)
        assign = np.argmin(dists, axis=-1)  # (T,)
        for c_id in range(codebook_size):
            members = residual[assign == c_id]
            if members.shape[0] > 0:
                cb[c_id] = np.mean(members, axis=0)
        cbs.append(cb)
        dists2 = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)  # (T, K_cb)
        idx2 = np.argmin(dists2, axis=-1)  # (T,)
        residual = residual - cb[idx2]  # (T, D)
    return cbs


def simulate_neural_codec_reencode(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_codebooks: int = 4,
    codebook_size: int = 32,
    latent_dim: int = 16,
    cutoff_hz: float = 3200.0,
    seed: int = 1603,
) -> tuple[np.ndarray, dict[str, Any]]:
    """[Mechanistic Toy] Pure-NumPy neural RVQ audio codec bottleneck (encode -> RVQ -> decode).

    Textbook anchor: Ch 16 §16.3.1, Experiment E16-08 & Fig. 77.
    Models the washout physics of EnCodec/DAC/Mimi: projects low-band perceptual log-mag
    STFT frames into a compact latent manifold, quantizes via multi-stage RVQ, and
    re-synthesizes high-band texture with fresh vocoder phase—erasing post-hoc waveform
    watermarks hidden above cutoff_hz (AudioMarkBench effect).
    """
    x = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    pad = n_fft
    x_pad = np.pad(x, (pad, pad), mode="constant")  # (N + 2*n_fft,)
    spec = stft_1d(x_pad, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)  # (F, T)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)  # (F,)
    low_bins = int(np.sum(freqs <= cutoff_hz))
    mag = np.abs(spec)  # (F, T)
    phase = np.angle(spec)  # (F, T)

    # Scale-normalized perceptual log floor prevents silence-bin noise amplification.
    mag_ref = float(np.mean(mag[:low_bins, :])) + 1e-8
    floor = 0.25 * mag_ref
    log_mag_low = np.log(mag[:low_bins, :] + floor)  # (F_lo, T)
    mean_profile = np.mean(log_mag_low, axis=1, keepdims=True)  # (F_lo, 1)
    centered = log_mag_low - mean_profile  # (F_lo, T)

    basis = _build_codec_basis(low_bins, latent_dim)  # (D, F_lo)
    latents = (basis @ centered).T  # (T, D)
    fine_harmonic_residual = centered - (basis.T @ latents.T)  # (F_lo, T)

    lat_scale = float(np.std(latents)) + 1e-8
    lat_norm = latents / lat_scale  # (T, D)

    cbs = _build_trained_rvq_codebooks(lat_norm, n_codebooks, codebook_size, seed=seed)
    indices, recon_norm = rvq_encode_decode(lat_norm, cbs)  # (T, Q), (T, D)
    recon_lat = recon_norm * lat_scale  # (T, D)
    recon_log_mag_low = (basis.T @ recon_lat.T) + 0.85 * fine_harmonic_residual + mean_profile
    recon_mag_low = np.maximum(np.exp(recon_log_mag_low) - floor, 0.0)  # (F_lo, T)

    rng = np.random.default_rng(seed + 77)
    recon_mag = np.zeros_like(mag)  # (F, T)
    recon_mag[:low_bins, :] = recon_mag_low
    edge_energy = np.mean(recon_mag_low[max(0, low_bins - 6) : low_bins, :], axis=0, keepdims=True)
    hi_bins = mag.shape[0] - low_bins
    rolloff = np.exp(-np.linspace(0.5, 4.0, hi_bins))[:, None]  # (F_hi, 1)
    # Vocoder hallucinates plausible high-band rolloff & fresh phase, washing out HF watermarks.
    recon_mag[low_bins:, :] = 0.25 * edge_energy * rolloff

    recon_phase = phase.copy()  # (F, T)
    recon_phase[:low_bins, :] += rng.normal(0.0, 0.025, size=recon_phase[:low_bins, :].shape)
    recon_phase[low_bins:, :] = rng.uniform(-math.pi, math.pi, size=recon_phase[low_bins:, :].shape)

    recon_spec = recon_mag * np.exp(1j * recon_phase)  # (F, T)
    y_pad = istft_1d(recon_spec, hop_length=hop_length, win_length=n_fft, length=x_pad.size)
    y = y_pad[pad : pad + x.size]  # (N,)
    if y.size < x.size:
        y = np.pad(y, (0, x.size - y.size))

    return y, {
        "n_frames": int(spec.shape[1]), "n_codebooks": int(n_codebooks),
        "codebook_size": int(codebook_size), "latent_dim": int(latent_dim),
        "rvq_mse": float(np.mean((lat_norm - recon_norm) ** 2)),
        "snr_db": compute_snr_db(x, y), "indices": indices, "latents": latents,
    }


def codec_latent_watermark_embed_and_detect(
    signal: np.ndarray,
    bits: np.ndarray | list[int],
    *,
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    latent_dim: int = 16,
    cutoff_hz: float = 3200.0,
    margin_delta: float = 0.72,
    key_seed: int = 1609,
    reencode_seed: int = 1699,
    reencode_codebooks: int = 4,
    reencode_codebook_size: int = 32,
    extra_noise_snr_db: float | None = 18.0,
) -> dict[str, Any]:
    """[Mechanistic Toy] Codec-latent dirty-paper watermark surviving unseen RVQ re-encoding.

    Textbook anchor: Ch 16 §16.3.2–16.3.3, Eq. (16-15), Experiment E16-09 & Fig. 77.
    Uses informed STDM embedding inside the low-band perceptual DCT latent subspace BEFORE
    waveform synthesis: cancels host interference along K secret orthonormal directions and
    sets signed margins +/- margin_delta, surviving unseen RVQ re-encoding + additive noise.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    b_arr = np.asarray(bits, dtype=int).ravel()  # (K,)
    n_bits = b_arr.size
    polar = 2.0 * b_arr - 1.0  # (K,)

    pad = n_fft
    x_pad = np.pad(x, (pad, pad), mode="constant")
    spec = stft_1d(x_pad, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)  # (F, T)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)  # (F,)
    low_bins = int(np.sum(freqs <= cutoff_hz))
    mag = np.abs(spec)  # (F, T)
    phase = np.angle(spec)  # (F, T)
    n_frames = spec.shape[1]

    # Mid-order perceptual DCT modes (2..11) survive RVQ re-encoding cleanly without DC/formant drift.
    wm_dims = slice(2, min(12, latent_dim))
    d_sub = wm_dims.stop - wm_dims.start
    basis = _build_codec_basis(low_bins, latent_dim)  # (D, F_lo)
    sub_basis = basis[wm_dims, :]  # (d_sub, F_lo)

    def _extract_block_latents(sig: np.ndarray, block_len: int = 4) -> tuple[np.ndarray, int]:
        sig_p = np.pad(sig, (pad, pad), mode="constant")
        sp = stft_1d(sig_p, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
        m_lo = np.abs(sp[:low_bins, :])  # (F_lo, T)
        m_ref = float(np.mean(m_lo)) + 1e-8
        lm = np.log(m_lo / m_ref + 0.35)  # (F_lo, T)
        lm_c = lm - np.mean(lm, axis=1, keepdims=True)
        lat = (sub_basis @ lm_c).T  # (T, d_sub)
        n_blk = lat.shape[0] // block_len
        blk = lat[: n_blk * block_len].reshape(n_blk, block_len, d_sub).mean(axis=1)  # (B_blk, d_sub)
        return blk, n_blk

    block_len = 4
    blk_host, n_blk = _extract_block_latents(x, block_len=block_len)  # (B_blk, d_sub)
    z_host = blk_host.ravel()  # (B_blk * d_sub,)
    if z_host.size < n_bits:
        raise ValueError("insufficient latent degrees of freedom for requested n_bits")

    rng_key = np.random.default_rng(key_seed)
    raw_pat = rng_key.standard_normal((n_bits, n_blk, d_sub))  # (K, B_blk, d_sub)
    raw_pat -= np.mean(raw_pat, axis=1, keepdims=True)
    q_mat, _ = np.linalg.qr(raw_pat.reshape(n_bits, -1).T)
    patterns = q_mat[:, :n_bits].T  # (K, B_blk * d_sub) orthonormal rows

    # Eq. (16-15): dirty-paper projection replaces host component with signed target +/- margin_delta.
    cur_proj = patterns @ z_host  # (K,)
    target_proj = polar * float(margin_delta)  # (K,)
    delta_blk = ((target_proj - cur_proj) @ patterns).reshape(n_blk, d_sub)  # (B_blk, d_sub)

    frame_delta = np.zeros((n_frames, d_sub), dtype=np.float64)  # (T, d_sub)
    for b_idx in range(n_blk):
        frame_delta[b_idx * block_len : (b_idx + 1) * block_len, :] = delta_blk[b_idx]

    mag_lo = mag[:low_bins, :]  # (F_lo, T)
    mag_ref = float(np.mean(mag_lo)) + 1e-8
    delta_lm = np.clip(sub_basis.T @ frame_delta.T, -0.45, 0.45)  # (F_lo, T)
    recon_mag = mag.copy()  # (F, T)
    recon_mag[:low_bins, :] = np.maximum(
        mag_lo * np.exp(delta_lm) + 0.35 * mag_ref * (np.exp(delta_lm) - 1.0), 1e-6
    )

    y_wm_pad = istft_1d(recon_mag * np.exp(1j * phase), hop_length=hop_length, win_length=n_fft, length=x_pad.size)
    y_wm = y_wm_pad[pad : pad + x.size]  # (N,)
    if y_wm.size < x.size:
        y_wm = np.pad(y_wm, (0, x.size - y_wm.size))

    # Attack with an UNSEEN RVQ codec (reencode_seed != key_seed) + optional AWGN.
    y_reenc, codec_info = simulate_neural_codec_reencode(
        y_wm, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
        n_codebooks=reencode_codebooks, codebook_size=reencode_codebook_size,
        latent_dim=latent_dim, cutoff_hz=cutoff_hz, seed=reencode_seed,
    )
    y_attacked = y_reenc.copy()  # (N,)
    if extra_noise_snr_db is not None:
        rng_n = np.random.default_rng(reencode_seed + 13)
        noise = rng_n.standard_normal(y_attacked.size)  # (N,)
        p_sig = float(np.mean(y_attacked ** 2)) + 1e-12
        p_n = float(np.mean(noise ** 2)) + 1e-12
        y_attacked = y_attacked + noise * math.sqrt(p_sig / (p_n * (10.0 ** (extra_noise_snr_db / 10.0))))

    def _detect_from_wave(sig: np.ndarray) -> dict[str, Any]:
        blk_obs, _ = _extract_block_latents(sig, block_len=block_len)
        scores = patterns @ blk_obs.ravel()  # (K,)
        dec = (scores >= 0.0).astype(int)  # (K,)
        n_err = int(np.sum(dec != b_arr))
        stats = watermark_capacity_and_pvalue(n_bits, n_err)
        stats["decoded_bits"] = dec
        return stats

    return {
        "watermarked_signal": y_wm,
        "reencoded_signal": y_attacked,
        "embed_snr_db": compute_snr_db(x, y_wm),
        "reencode_snr_db": compute_snr_db(y_wm, y_attacked),
        "clean_detection": _detect_from_wave(y_wm),
        "reencoded_detection": _detect_from_wave(y_attacked),
        "codec_rvq_mse": float(codec_info["rvq_mse"]),
    }


def redwing_graph_laplacian_watermark(
    vocab_size: int = 32,
    n_clusters: int = 4,
    intra_prob: float = 0.90,
    stay_prob: float = 0.40,
    seq_len: int = 240,
    logit_bias: float = 1.6,
    retok_steps: int = 2,
    seed: int = 1610,
) -> dict[str, Any]:
    """[Mechanistic Toy] Redwing graph-Laplacian spectral token watermark (arXiv:2609.33774).

    Textbook anchor: Ch 16 §16.3.2–16.3.3, Eq. (16-16)–(16-18), Experiment E16-10.
    Models discrete speech token streams under lazy Markov retokenization
    P = (1 - gamma) * I + gamma * D^{-1} A. Verifies exact spectral decay
    P^r v_2 = (1 - gamma * lambda_2)^r v_2 and proves low-Dirichlet-energy Fiedler
    green-lists survive retokenization where naive random hashes collapse.
    """
    if vocab_size < 8 or vocab_size % n_clusters != 0:
        raise ValueError("vocab_size must be >= 8 and divisible by n_clusters")
    if not (0.0 < stay_prob < 1.0) or not (0.0 < intra_prob < 1.0):
        raise ValueError("stay_prob and intra_prob must lie in (0, 1)")

    rng = np.random.default_rng(seed)
    c_size = vocab_size // n_clusters

    a_mat = np.zeros((vocab_size, vocab_size), dtype=np.float64)  # (V, V) acoustic similarity graph
    for i in range(vocab_size):
        ci = i // c_size
        for j in range(vocab_size):
            if i == j:
                continue
            cj = j // c_size
            if ci == cj:
                a_mat[i, j] = intra_prob / max(c_size - 1, 1)
            elif abs(ci - cj) == 1:
                a_mat[i, j] = (1.0 - intra_prob) * 0.8 / max(c_size, 1)
            else:
                a_mat[i, j] = (1.0 - intra_prob) * 0.2 / max(vocab_size - c_size, 1)
    a_mat = 0.5 * (a_mat + a_mat.T)
    deg = np.sum(a_mat, axis=1)  # (V,)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(deg))  # (V, V)
    # Eq. (16-16): normalized symmetric graph Laplacian L_sym = I - D^{-1/2} A D^{-1/2}.
    l_sym = np.eye(vocab_size) - d_inv_sqrt @ a_mat @ d_inv_sqrt  # (V, V)

    eigvals, eigvecs = np.linalg.eigh(l_sym)  # (V,), (V, V)
    lambda_2 = float(eigvals[1])
    u2 = eigvecs[:, 1]  # (V,) Fiedler eigenvector of L_sym
    gamma = 1.0 - stay_prob
    p_retok = (1.0 - gamma) * np.eye(vocab_size) + gamma * (np.diag(1.0 / deg) @ a_mat)  # (V, V)

    # Eq. (16-17): right eigenvector v_2 = D^{-1/2} u_2 decays by exact factor (1 - gamma*lambda_2)^r.
    v2 = (1.0 / np.sqrt(deg)) * u2  # (V,)
    v2 = v2 / np.linalg.norm(v2)
    p_power = np.linalg.matrix_power(p_retok, retok_steps)  # (V, V)
    decay_theoretical = (1.0 - gamma * lambda_2) ** retok_steps
    spectral_residual = float(np.linalg.norm(p_power @ v2 - decay_theoretical * v2))

    # Median-split Fiedler partition assigns acoustically neighboring tokens the same green/red color.
    order_redwing = np.argsort(v2)
    green_redwing = np.zeros(vocab_size, dtype=int)  # (V,)
    green_redwing[order_redwing[vocab_size // 2 :]] = 1

    perm = rng.permutation(vocab_size)
    green_hash = np.zeros(vocab_size, dtype=int)  # (V,)
    green_hash[perm[: vocab_size // 2]] = 1

    def _dirichlet(g: np.ndarray) -> float:
        # Eq. (16-18): normalized Rayleigh-quotient Dirichlet smoothness energy on L_sym.
        g_c = g.astype(np.float64) - np.mean(g)
        return float((g_c @ l_sym @ g_c) / max(float(g_c @ g_c), 1e-12))

    def _run_channel(green_mask: np.ndarray, stream_seed: int) -> dict[str, float]:
        srng = np.random.default_rng(stream_seed)
        base_logits = srng.normal(0.0, 0.8, size=(seq_len, vocab_size))  # (T, V)
        wm_logits = base_logits + logit_bias * green_mask[None, :]  # (T, V)
        probs = stable_softmax(wm_logits, axis=-1)  # (T, V)
        cdf = np.cumsum(probs, axis=-1)  # (T, V)
        toks_clean = np.argmax(cdf >= srng.random(seq_len)[:, None], axis=-1)  # (T,)

        toks_retok = toks_clean.copy()  # (T,)
        for _ in range(retok_steps):
            rcdf = np.cumsum(p_retok[toks_retok], axis=-1)  # (T, V)
            toks_retok = np.argmax(rcdf >= srng.random(seq_len)[:, None], axis=-1)

        token_change_rate = float(np.mean(toks_retok != toks_clean))
        clean_green = int(np.sum(green_mask[toks_clean]))
        retok_green = int(np.sum(green_mask[toks_retok]))
        z_clean = (clean_green - 0.5 * seq_len) / math.sqrt(0.25 * seq_len)
        z_retok = (retok_green - 0.5 * seq_len) / math.sqrt(0.25 * seq_len)
        return {
            "token_change_rate": token_change_rate,
            "clean_green_frac": clean_green / float(seq_len),
            "retok_green_frac": retok_green / float(seq_len),
            "z_clean": float(z_clean),
            "z_retok": float(z_retok),
            "p_clean": float(0.5 * math.erfc(z_clean / math.sqrt(2.0))),
            "p_retok": float(0.5 * math.erfc(z_retok / math.sqrt(2.0))),
        }

    return {
        "lambda_2": lambda_2,
        "gamma": gamma,
        "decay_theoretical": float(decay_theoretical),
        "spectral_eigen_residual": spectral_residual,
        "dirichlet_redwing": _dirichlet(green_redwing),
        "dirichlet_hash": _dirichlet(green_hash),
        "redwing": _run_channel(green_redwing, seed + 1),
        "naive_hash": _run_channel(green_hash, seed + 2),
    }
