"""G37 (Ch28): ASVspoof 5 minDCF / min-tDCF, C_llr, latent watermark BER & McAdams pole warp.

Pure-NumPy standalone teaching kernel demonstrating:
1. ASVspoof 5 standalone ``minDCF`` (with canonical ``beta_dcf = 1.90``, arising from
   ``C_miss=1, C_fa=10, pi_spf=0.05 -> (1 * 0.95) / (10 * 0.05) = 1.90``) and tandem
   ``min-tDCF`` plus EER.
2. Calibration cost ``C_llr`` in bits (verified at the uninformative zero-LLR system
   ``C_llr(0) = 1.0 bit``).
3. McAdams conjugate pole-angle warping ``phi' = sign(phi) * |phi|^alpha`` on LPC
   all-pole filters, preserving exact real-valued filter coefficients (``max|Im| < 1e-12``)
   and pole-radius stability.
4. Orthogonal spread-spectrum latent watermark embedding and BER extraction under noise.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _det_curve(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (P_miss, P_fa, thresholds) across all unique score cutpoints.

    Convention: higher score means more likely bonafide; accept as bonafide iff ``score >= thr``.
    """
    bon = np.asarray(bonafide_scores, dtype=np.float64).ravel()
    spf = np.asarray(spoof_scores, dtype=np.float64).ravel()
    if bon.size == 0 or spf.size == 0:
        raise ValueError("bonafide_scores and spoof_scores must both be non-empty.")

    all_scores = np.concatenate([bon, spf])
    uniq = np.unique(all_scores)
    # Include sentinel thresholds below min and above max so (P_miss=0, P_fa=1)
    # and (P_miss=1, P_fa=0) operating points are always evaluated.
    thresholds = np.concatenate(([-np.inf], uniq, [np.inf]))

    bon_sorted = np.sort(bon)
    spf_sorted = np.sort(spf)
    # P_miss(t) = P(bon < t); P_fa(t) = P(spf >= t) = 1 - P(spf < t).
    p_miss = np.searchsorted(bon_sorted, thresholds, side="left") / float(bon.size)
    p_fa = 1.0 - np.searchsorted(spf_sorted, thresholds, side="left") / float(spf.size)
    return p_miss, p_fa, thresholds


def compute_min_tdcf(
    bonafide_scores: Sequence[float] | np.ndarray,
    spoof_scores: Sequence[float] | np.ndarray,
    beta_dcf: float = 1.90,
    asv_params: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute ASVspoof 5 ``minDCF`` (``beta_dcf=1.90``), tandem ``min-tDCF``, and EER.

    Standalone ASVspoof 5 ``minDCF``:
        ``DCF_norm(t) = (beta_dcf * P_miss(t) + P_fa(t)) / min(beta_dcf, 1.0)``
    where ``beta_dcf = C_miss * (1 - pi_spf) / (C_fa * pi_spf)`` (``1.90`` for
    ``C_miss=1, C_fa=10, pi_spf=0.05``). A trivial accept-all or reject-all system
    achieves ``DCF_norm = 1.0``.

    Tandem ``min-tDCF`` (Kinnunen et al.):
        ``C1 = pi_tar * (C_miss_cm - C_miss_asv * P_miss_asv) - pi_non * C_fa_asv * P_fa_asv``
        ``C2 = C_fa_cm * pi_spoof * P_fa_spoof_asv``
        ``tDCF_norm(t) = (C1 * P_miss_cm(t) + C2 * P_fa_cm(t)) / min(C1, C2)``
    """
    if beta_dcf <= 0.0:
        raise ValueError("beta_dcf must be strictly positive.")

    p_miss, p_fa, thresholds = _det_curve(
        np.asarray(bonafide_scores, dtype=np.float64),
        np.asarray(spoof_scores, dtype=np.float64),
    )

    # 1. Standalone ASVspoof 5 minDCF
    dcf_norm = (float(beta_dcf) * p_miss + p_fa) / min(float(beta_dcf), 1.0)
    idx_dcf = int(np.argmin(dcf_norm))
    min_dcf = float(dcf_norm[idx_dcf])

    # 2. Tandem min-tDCF with standard ASVspoof default ASV operating point
    params = {
        "p_tar": 0.9405,
        "p_non": 0.0095,
        "p_spoof": 0.05,
        "c_miss_cm": 1.0,
        "c_fa_cm": 10.0,
        "c_miss_asv": 1.0,
        "c_fa_asv": 10.0,
        "p_miss_asv": 0.05,
        "p_fa_asv": 0.01,
        "p_fa_spoof_asv": 0.30,
    }
    if asv_params is not None:
        params.update(asv_params)

    c1 = (
        params["p_tar"] * (params["c_miss_cm"] - params["c_miss_asv"] * params["p_miss_asv"])
        - params["p_non"] * params["c_fa_asv"] * params["p_fa_asv"]
    )
    c2 = params["c_fa_cm"] * params["p_spoof"] * params["p_fa_spoof_asv"]
    if c1 <= 0.0 or c2 <= 0.0:
        raise ValueError(f"Tandem tDCF weights must be positive, got C1={c1}, C2={c2}.")

    tdcf_norm = (c1 * p_miss + c2 * p_fa) / min(c1, c2)
    idx_tdcf = int(np.argmin(tdcf_norm))
    min_tdcf = float(tdcf_norm[idx_tdcf])

    # 3. Equal Error Rate (EER) via closest crossing of P_miss and P_fa
    idx_eer = int(np.argmin(np.abs(p_miss - p_fa)))
    eer = float(0.5 * (p_miss[idx_eer] + p_fa[idx_eer]))

    return {
        "beta_dcf": float(beta_dcf),
        "min_dcf": min_dcf,
        "opt_threshold_dcf": float(thresholds[idx_dcf]),
        "min_dcf_p_miss": float(p_miss[idx_dcf]),
        "min_dcf_p_fa": float(p_fa[idx_dcf]),
        "min_tdcf": min_tdcf,
        "opt_threshold_tdcf": float(thresholds[idx_tdcf]),
        "tdcf_c1": float(c1),
        "tdcf_c2": float(c2),
        "eer": eer,
    }


def compute_cllr(
    bonafide_llrs: Sequence[float] | np.ndarray,
    spoof_llrs: Sequence[float] | np.ndarray,
) -> float:
    """Compute log-likelihood-ratio calibration cost ``C_llr`` in bits.

    ``C_llr = (1 / (2 ln 2)) * (mean(ln(1 + exp(-l_bon))) + mean(ln(1 + exp(+l_spf))))``
    Properties:
    - Uninformative system (all LLRs = 0): ``C_llr(0) == 1.0 bit``.
    - Perfect separation (``+inf`` / ``-inf``): ``C_llr -> 0.0 bit``.
    - Miscalibrated / inverted system: ``C_llr > 1.0 bit``.
    """
    bon = np.asarray(bonafide_llrs, dtype=np.float64).ravel()
    spf = np.asarray(spoof_llrs, dtype=np.float64).ravel()
    if bon.size == 0 or spf.size == 0:
        raise ValueError("bonafide_llrs and spoof_llrs must both be non-empty.")

    c_bon = float(np.mean(np.logaddexp(0.0, -bon)))
    c_spf = float(np.mean(np.logaddexp(0.0, spf)))
    return float(0.5 * (c_bon + c_spf) / np.log(2.0))


def mcadams_pole_warp(
    lpc_coeffs: Sequence[float] | np.ndarray,
    alpha: float = 0.8,
) -> dict[str, object]:
    """Warp complex-conjugate LPC pole angles by McAdams exponent ``alpha``.

    For each pole ``p_k = r_k * exp(j * phi_k)``:
    - Real poles (``|Im(p_k)| <= 1e-12``) are left untouched.
    - Complex-conjugate poles have angles warped via ``phi'_k = sign(phi_k) * |phi_k|^alpha``,
      clipped strictly inside ``(0, pi)`` while preserving conjugate pairing and radius ``r_k``.
    - Reconstructing the polynomial ``np.poly(warped_poles)`` guarantees a real-valued
      all-pole filter with ``max(|Im(a')|) < 1e-12``.
    """
    a = np.asarray(lpc_coeffs, dtype=np.float64).ravel()
    if a.size < 2 or abs(float(a[0])) < 1e-12:
        raise ValueError("lpc_coeffs must be a length >= 2 polynomial with non-zero leading term.")
    if alpha <= 0.0:
        raise ValueError("McAdams exponent alpha must be strictly positive.")

    a_norm = a / a[0]
    poles = np.roots(a_norm)
    radii = np.abs(poles)
    angles = np.angle(poles)

    is_complex = np.abs(np.imag(poles)) > 1e-12
    warped_angles = angles.copy()
    abs_ang = np.abs(angles[is_complex])
    new_abs_ang = np.clip(abs_ang ** float(alpha), 1e-6, np.pi - 1e-6)
    warped_angles[is_complex] = np.sign(angles[is_complex]) * new_abs_ang

    warped_poles = radii * np.exp(1j * warped_angles)
    warped_poly_complex = np.poly(warped_poles) * a[0]
    max_imag = float(np.max(np.abs(np.imag(warped_poly_complex))))
    warped_coeffs_real = np.real(warped_poly_complex).astype(np.float64)

    return {
        "alpha": float(alpha),
        "orig_poles": poles,
        "warped_poles": warped_poles,
        "warped_coeffs_complex": warped_poly_complex,
        "warped_coeffs": warped_coeffs_real,
        "max_imag_part": max_imag,
        "max_pole_radius": float(np.max(np.abs(warped_poles))),
    }


def embed_extract_watermark_ber(
    latent: Sequence[float] | np.ndarray,
    bits: Sequence[int] | np.ndarray,
    strength: float = 0.25,
    seed: int = 202637,
    noise_std: float = 0.0,
) -> dict[str, object]:
    """Embed and extract a spread-spectrum latent watermark and compute BER.

    Uses zero-mean bipolar orthogonal chips per bit over disjoint latent slices, with
    optional additive Gaussian channel perturbation (modeling neural re-encoding).
    """
    z = np.asarray(latent, dtype=np.float64).ravel()
    b = np.asarray(bits, dtype=np.int64).ravel()
    if b.size == 0 or np.any((b != 0) & (b != 1)):
        raise ValueError("bits must be a non-empty binary array of 0/1.")
    n_bits = int(b.size)
    chip_len = z.size // n_bits
    if chip_len < 4:
        raise ValueError(f"Latent length {z.size} too small for {n_bits} bits (need >= 4 dims/bit).")

    usable = chip_len * n_bits
    rng = np.random.default_rng(int(seed))
    carriers = rng.choice([-1.0, 1.0], size=(n_bits, chip_len)).astype(np.float64)
    # Remove host projection along each bit carrier (informed / zero-interference embedding)
    # so clean channel extraction achieves exact 0% BER at moderate watermark strength.
    z_blocks = z[:usable].reshape(n_bits, chip_len).copy()
    symbols = (2 * b - 1).astype(np.float64)  # {-1, +1}
    proj = np.sum(z_blocks * carriers, axis=1, keepdims=True) / float(chip_len)
    delta = (float(strength) * symbols[:, None] - proj) * carriers
    z_wm_blocks = z_blocks + delta

    z_wm = z.copy()
    z_wm[:usable] = z_wm_blocks.ravel()

    # Optional channel noise
    if noise_std > 0.0:
        noise = rng.normal(0.0, float(noise_std), size=z_wm.shape)
        z_rx = z_wm + noise
    else:
        z_rx = z_wm.copy()

    rx_blocks = z_rx[:usable].reshape(n_bits, chip_len)
    corr = np.sum(rx_blocks * carriers, axis=1) / float(chip_len)
    recovered_bits = (corr >= 0.0).astype(np.int64)
    n_errors = int(np.sum(recovered_bits != b))
    ber = float(n_errors / n_bits)

    sig_power = float(np.mean(z**2)) + 1e-12
    wm_power = float(np.mean((z_wm - z) ** 2)) + 1e-12
    snr_db = float(10.0 * np.log10(sig_power / wm_power))

    return {
        "watermarked_latent": z_wm,
        "recovered_bits": recovered_bits,
        "correlations": corr,
        "n_bit_errors": n_errors,
        "ber": ber,
        "watermark_snr_db": snr_db,
    }


def run_demo() -> dict[str, object]:
    """Run Ch28 minDCF/min-tDCF (beta_dcf=1.90), C_llr(0)=1, McAdams warp, and watermark demo."""
    rng = np.random.default_rng(202637)
    bon_scores = rng.normal(loc=2.5, scale=1.0, size=200)
    spf_scores = rng.normal(loc=-2.0, scale=1.0, size=200)
    tdcf_res = compute_min_tdcf(bon_scores, spf_scores, beta_dcf=1.90)

    cllr_zero = compute_cllr(np.zeros(16), np.zeros(16))
    cllr_system = compute_cllr(bon_scores, spf_scores)

    # Stable 6th-order LPC polynomial formed from 3 conjugate pole pairs inside unit circle.
    pole_angles = np.array([0.45, 1.15, 2.05], dtype=np.float64)
    pole_radii = np.array([0.92, 0.88, 0.85], dtype=np.float64)
    poles = np.concatenate(
        [pole_radii * np.exp(1j * pole_angles), pole_radii * np.exp(-1j * pole_angles)]
    )
    lpc = np.real(np.poly(poles))
    mc_res = mcadams_pole_warp(lpc, alpha=0.8)

    latent = rng.standard_normal(512)
    bits = rng.integers(0, 2, size=16)
    wm_clean = embed_extract_watermark_ber(latent, bits, strength=0.3, noise_std=0.0)
    wm_noisy = embed_extract_watermark_ber(latent, bits, strength=0.3, noise_std=1.5)

    return {
        "kernel_id": "G37",
        "beta_dcf": float(tdcf_res["beta_dcf"]),
        "min_dcf": float(tdcf_res["min_dcf"]),
        "min_tdcf": float(tdcf_res["min_tdcf"]),
        "eer": float(tdcf_res["eer"]),
        "cllr_zero_bits": float(cllr_zero),
        "cllr_system_bits": float(cllr_system),
        "mcadams_max_imag": float(mc_res["max_imag_part"]),
        "mcadams_max_radius": float(mc_res["max_pole_radius"]),
        "watermark_ber_clean": float(wm_clean["ber"]),
        "watermark_ber_noisy": float(wm_noisy["ber"]),
    }


if __name__ == "__main__":
    print(run_demo())
