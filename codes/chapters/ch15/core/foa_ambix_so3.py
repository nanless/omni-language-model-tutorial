"""Chapter 15 AmbiX First-Order Ambisonics (FOA), SO(3) Wigner-D equivariance & binaural decoding.

Textbook anchors:
    - Chapter 15 §15.3.1: Woodworth spherical-head ITD cone of confusion — Eq. (15-11)
    - Chapter 15 §15.3.1: AmbiX (ACN/SN3D) FOA encoding, active intensity 3D DOA & diffuseness — Eq. (15-12)–(15-15)
    - Chapter 15 §15.3.2: Mono-downmix zero Fisher information & independent-codec phase collapse — Eq. (15-16)–(15-18)
    - Chapter 15 §15.4.1: SO(3) Wigner-D 4x4 rotation equivariance & energy invariance — Eq. (15-20)–(15-24)

Epistemic classification:
    - [Exact Algorithm] `unit_direction_vector`, `encode_foa_ambix`, `foa_active_intensity_doa`,
      `foa_diffuseness`, `angular_error_deg`, `so3_rotation_matrix`, `foa_ambix_rotation_matrix`,
      `rotate_foa_ambix`, `check_so3_foa_equivariance`, `woodworth_itd_seconds`, `decode_foa_to_binaural`
    - [Mechanistic Toy] `evaluate_foa_mono_and_phase_collapse`
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = [
    "angular_error_deg",
    "check_so3_foa_equivariance",
    "decode_foa_to_binaural",
    "encode_foa_ambix",
    "evaluate_foa_mono_and_phase_collapse",
    "foa_active_intensity_doa",
    "foa_ambix_rotation_matrix",
    "foa_diffuseness",
    "rotate_foa_ambix",
    "so3_rotation_matrix",
    "unit_direction_vector",
    "woodworth_itd_seconds",
]

# ---------------------------------------------------------------------------
# 1. First-Order Ambisonics (AmbiX ACN/SN3D), Active Intensity DOA & Collapse
# ---------------------------------------------------------------------------


def unit_direction_vector(azimuth_deg: float, elevation_deg: float = 0.0) -> np.ndarray:
    """[Exact Algorithm] 3D arrival unit vector u = [cos(el)cos(az), cos(el)sin(az), sin(el)]^T (3,).

    Convention (§15.3.1): az=0 deg front (+x), az=+90 deg left (+y), el=+90 deg up (+z).
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    return np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )


def encode_foa_ambix(
    mono_signal: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
) -> np.ndarray:
    """[Exact Algorithm] Encode mono signal (N,) into 4-ch AmbiX (ACN/SN3D) FOA (4, N) (Eq. 15-12).

    SN3D normalization:
        Y_0^0  = 1                -> W_FOA (ACN 0)
        Y_1^-1 = cos(el)*sin(az)  -> Y     (ACN 1)
        Y_1^0  = sin(el)          -> Z     (ACN 2)
        Y_1^+1 = cos(el)*cos(az)  -> X     (ACN 3)
    """
    sig = np.asarray(mono_signal, dtype=np.float64).ravel()  # (N,)
    u = unit_direction_vector(azimuth_deg, elevation_deg)    # (3,)
    gains = np.array([1.0, u[1], u[2], u[0]], dtype=np.float64)  # (4,)
    return gains[:, None] * sig[None, :]  # (4, N)


def _stft_multichannel(signals: np.ndarray, n_fft: int = 512, hop: int = 256) -> np.ndarray:
    """Pure-NumPy Hann-windowed multichannel STFT: (C, N) -> (C, F, L)."""
    x = np.asarray(signals, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    n_ch, n_sig = x.shape  # (C, N)
    if n_sig < n_fft:
        pad = np.zeros((n_ch, n_fft - n_sig), dtype=np.float64)
        x = np.concatenate([x, pad], axis=1)
        n_sig = n_fft
    n_frames = 1 + (n_sig - n_fft) // hop
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft))  # (n_fft,)
    out = np.empty((n_ch, n_fft // 2 + 1, n_frames), dtype=np.complex128)  # (C, F, L)
    for l_idx in range(n_frames):
        s0 = l_idx * hop
        seg = x[:, s0 : s0 + n_fft] * win[None, :]  # (C, n_fft)
        out[:, :, l_idx] = np.fft.rfft(seg, n=n_fft, axis=1)
    return out


def foa_active_intensity_doa(
    foa_acn: np.ndarray,
    n_fft: int = 512,
    hop: int = 256,
) -> dict:
    """[Exact Algorithm] Estimate 3D DOA and diffuseness from AmbiX FOA (4, N) (§15.3.1, Eq. 15-13–15).

    Active intensity vector: I_a[k, l] = Re(W_FOA^*[k, l] * [X[k, l], Y[k, l], Z[k, l]]^T).
    """
    arr = np.asarray(foa_acn, dtype=np.float64)  # (4, N)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError("foa_acn must have shape (4, N) in ACN order [W_FOA, Y, Z, X]")
    spec = _stft_multichannel(arr, n_fft=n_fft, hop=hop)  # (4, F, L)
    w_s, y_s, z_s, x_s = spec[0], spec[1], spec[2], spec[3]

    # Sum real cross-spectral active intensity across the full time-frequency grid
    ix = float(np.sum(np.real(np.conj(w_s) * x_s)))
    iy = float(np.sum(np.real(np.conj(w_s) * y_s)))
    iz = float(np.sum(np.real(np.conj(w_s) * z_s)))
    i_vec = np.array([ix, iy, iz], dtype=np.float64)  # (3,)
    i_norm = float(np.linalg.norm(i_vec))

    energy_w = float(np.sum(np.abs(w_s) ** 2))
    energy_v = float(np.sum(np.abs(x_s) ** 2 + np.abs(y_s) ** 2 + np.abs(z_s) ** 2))
    total_e = 0.5 * (energy_w + energy_v)
    diffuseness = float(np.clip(1.0 - i_norm / (total_e + 1e-18), 0.0, 1.0))

    az_deg = math.degrees(math.atan2(iy, ix))
    el_deg = math.degrees(math.atan2(iz, math.hypot(ix, iy)))
    u_hat = i_vec / (i_norm + 1e-18)  # (3,)

    return {
        # Zero intensity has no direction. Keep the numeric angles as placeholders.
        "direction_valid": bool(i_norm > 1e-12 * total_e),
        "intensity_vec": i_vec,
        "unit_doa": u_hat,
        "azimuth_deg": round(az_deg, 4),
        "elevation_deg": round(el_deg, 4),
        "diffuseness": round(diffuseness, 6),
        "energy_density": total_e,
    }


def foa_diffuseness(foa_acn: np.ndarray, n_fft: int = 512, hop: int = 256) -> float:
    """[Exact Algorithm] Global sound-field diffuseness psi in [0, 1] (Eq. 15-15)."""
    return foa_active_intensity_doa(foa_acn, n_fft=n_fft, hop=hop)["diffuseness"]


def angular_error_deg(u_true: np.ndarray, u_est: np.ndarray) -> float:
    """[Exact Algorithm] Great-circle 3D angular error (deg) between two unit vectors (3,)."""
    u1 = np.asarray(u_true, dtype=np.float64)
    u2 = np.asarray(u_est, dtype=np.float64)
    cos_val = float(np.clip(np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2) + 1e-18), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def evaluate_foa_mono_and_phase_collapse(
    azimuth_deg: float = 45.0,
    elevation_deg: float = 20.0,
    phase_jitter_deg_list: Sequence[float] = (0.0, 20.0, 45.0, 90.0),
    sample_rate: int = 16000,
    duration_s: float = 0.32,
    seed: int = 1408,
) -> dict:
    """[Mechanistic Toy] Quantify mono W_FOA collapse, scalar-average ambiguity & codec phase jitter.

    Anchors: Chapter 15 §15.3.2, Eq. (15-16)–(15-18).
    Verifies Fisher info == 0 under W_FOA-only downmix, exact 30 deg vs 60 deg scalar-average
    degeneracy, and analytical artificial diffuseness psi_art(sigma) = 1 - (sin(sigma)/sigma)^2.
    """
    rng = np.random.default_rng(seed)
    n_sig = int(round(sample_rate * duration_s))
    sig = rng.standard_normal(n_sig)  # (N,)
    foa = encode_foa_ambix(sig, azimuth_deg, elevation_deg)  # (4, N)
    u_true = unit_direction_vector(azimuth_deg, elevation_deg)  # (3,)

    # Full 4-ch FOA recovery
    full_est = foa_active_intensity_doa(foa)
    full_err = angular_error_deg(u_true, full_est["unit_doa"])

    # Mono W_FOA-only downmix: dW_FOA/d(az, el) == 0 -> Fisher information == 0 (Eq. 15-16)
    w_only = foa[0]
    w_only_alt = encode_foa_ambix(sig, azimuth_deg + 115.0, -35.0)[0]
    w_only_diff_l2 = float(np.linalg.norm(w_only - w_only_alt))

    # Scalar 4-ch average downmix: g(az, el) = (1 + u_x + u_y + u_z)/4 is symmetric under x <-> y!
    g_orig = float((1.0 + np.sum(u_true)) / 4.0)
    alt_az = 90.0 - azimuth_deg
    alt_foa = encode_foa_ambix(sig, alt_az, elevation_deg)
    avg_diff_l2 = float(np.linalg.norm(np.mean(foa, axis=0) - np.mean(alt_foa, axis=0)))
    foa_30 = encode_foa_ambix(sig, 30.0, 15.0)
    foa_60 = encode_foa_ambix(sig, 60.0, 15.0)
    avg_ambiguity_30_vs_60_err = float(np.linalg.norm(np.mean(foa_30, axis=0) - np.mean(foa_60, axis=0)))

    # Independent per-channel STFT phase distortion (simulates per-channel neural codec compression)
    spec = _stft_multichannel(foa)  # (4, F, L)
    phase_rows = []
    for jit_deg in phase_jitter_deg_list:
        jit_rad = math.radians(jit_deg)
        if jit_rad == 0.0:
            s_j = spec
        else:
            dphi = rng.uniform(-jit_rad, jit_rad, size=spec.shape)  # (4, F, L)
            s_j = spec * np.exp(1j * dphi)
        w_s, y_s, z_s, x_s = s_j[0], s_j[1], s_j[2], s_j[3]
        ix = float(np.sum(np.real(np.conj(w_s) * x_s)))
        iy = float(np.sum(np.real(np.conj(w_s) * y_s)))
        iz = float(np.sum(np.real(np.conj(w_s) * z_s)))
        i_vec = np.array([ix, iy, iz], dtype=np.float64)
        i_norm = float(np.linalg.norm(i_vec))
        e_tot = 0.5 * float(
            np.sum(np.abs(w_s) ** 2 + np.abs(x_s) ** 2 + np.abs(y_s) ** 2 + np.abs(z_s) ** 2)
        )
        psi = float(np.clip(1.0 - i_norm / (e_tot + 1e-18), 0.0, 1.0))
        # Why: E[cos(Delta phi_v - Delta phi_w)] = (sin(a)/a)^2 for independent Uniform[-a, a] errors (Eq. 15-18).
        sinc_sq = 1.0 if jit_rad == 0.0 else (math.sin(jit_rad) / jit_rad) ** 2
        phase_rows.append(
            {
                "phase_jitter_deg": float(jit_deg),
                "doa_err_deg": round(angular_error_deg(u_true, i_vec / (i_norm + 1e-18)), 3),
                "measured_diffuseness": round(psi, 4),
                "theory_diffuseness": round(1.0 - sinc_sq, 4),
                "intensity_retention": round(i_norm / (e_tot + 1e-18), 4),
            }
        )

    return {
        "true_az_deg": azimuth_deg,
        "true_el_deg": elevation_deg,
        "full_foa_az_deg": full_est["azimuth_deg"],
        "full_foa_el_deg": full_est["elevation_deg"],
        "full_foa_err_deg": round(full_err, 6),
        "full_foa_diffuseness": full_est["diffuseness"],
        "mono_w_only_diff_l2": round(w_only_diff_l2, 12),
        "mono_w_fisher_info": 0.0,
        "scalar_avg_gain": round(g_orig, 6),
        "scalar_avg_30_vs_60_diff_l2": round(avg_ambiguity_30_vs_60_err, 12),
        "scalar_avg_alt_diff_l2": round(avg_diff_l2, 12),
        "independent_codec_phase_sweep": phase_rows,
    }


# ---------------------------------------------------------------------------
# 2. SO(3) Wigner-D 3D Rotation Equivariance & Binaural Rendering (§15.4.1)
# ---------------------------------------------------------------------------


def so3_rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """[Exact Algorithm] Intrinsic Z-Y-X rotation R = R_z(yaw) R_y(pitch) R_x(roll) in SO(3) (3, 3) (Eq. 15-20)."""
    a = math.radians(yaw_deg)
    b = math.radians(pitch_deg)
    g = math.radians(roll_deg)
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cg, -sg], [0.0, sg, cg]], dtype=np.float64)
    return rz @ ry @ rx  # (3, 3)


# Permutation mapping Cartesian [X, Y, Z]^T -> ACN dipole order [Y, Z, X]^T (Eq. 15-21)
_P_ACN = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)  # (3, 3)


def foa_ambix_rotation_matrix(r_so3: np.ndarray) -> np.ndarray:
    """[Exact Algorithm] 4x4 Wigner-D order-0+1 rotation matrix D_AmbiX(R) (Eq. 15-21)."""
    r = np.asarray(r_so3, dtype=np.float64)  # (3, 3)
    if r.shape != (3, 3):
        raise ValueError("r_so3 must have shape (3, 3)")
    d_mat = np.eye(4, dtype=np.float64)  # (4, 4)
    d_mat[1:, 1:] = _P_ACN @ r @ _P_ACN.T
    return d_mat


def rotate_foa_ambix(foa_acn: np.ndarray, r_so3: np.ndarray) -> np.ndarray:
    """[Exact Algorithm] Apply exact SO(3) rotation to AmbiX FOA tensor (4, N) -> (4, N) (Eq. 15-21)."""
    arr = np.asarray(foa_acn, dtype=np.float64)  # (4, N)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError("foa_acn must have shape (4, N)")
    return foa_ambix_rotation_matrix(r_so3) @ arr  # (4, N)


def check_so3_foa_equivariance(
    azimuth_deg: float = 35.0,
    elevation_deg: float = 15.0,
    yaw1_deg: float = 40.0,
    pitch1_deg: float = -20.0,
    roll1_deg: float = 15.0,
    yaw2_deg: float = -55.0,
    pitch2_deg: float = 25.0,
    roll2_deg: float = -10.0,
    seed: int = 1411,
) -> dict:
    """[Exact Algorithm] Verify SO(3) orthogonality, homomorphism, intensity equivariance & invariants.

    Anchors: Chapter 15 §15.4.1, Eq. (15-20)–(15-24).
    """
    rng = np.random.default_rng(seed)
    sig = rng.standard_normal(2048)
    foa = encode_foa_ambix(sig, azimuth_deg, elevation_deg)  # (4, 2048)

    r1 = so3_rotation_matrix(yaw1_deg, pitch1_deg, roll1_deg)
    r2 = so3_rotation_matrix(yaw2_deg, pitch2_deg, roll2_deg)
    d1 = foa_ambix_rotation_matrix(r1)
    d2 = foa_ambix_rotation_matrix(r2)
    d12 = foa_ambix_rotation_matrix(r2 @ r1)

    ortho_err = float(np.max(np.abs(d1.T @ d1 - np.eye(4))))
    det_d1 = float(np.linalg.det(d1))
    homomorphism_err = float(np.max(np.abs(d12 - (d2 @ d1))))

    base_doa = foa_active_intensity_doa(foa)
    foa_rot = rotate_foa_ambix(foa, r1)
    rot_doa = foa_active_intensity_doa(foa_rot)

    # Active intensity equivariance: I_a(D(R) b) == R I_a(b) (Eq. 15-23)
    equivariance_err = float(np.linalg.norm(rot_doa["intensity_vec"] - (r1 @ base_doa["intensity_vec"])))
    rel_equivariance_err = equivariance_err / (float(np.linalg.norm(base_doa["intensity_vec"])) + 1e-18)
    energy_rel_err = abs(rot_doa["energy_density"] - base_doa["energy_density"]) / (
        base_doa["energy_density"] + 1e-18
    )
    diffuseness_err = abs(rot_doa["diffuseness"] - base_doa["diffuseness"])

    return {
        "ortho_err": ortho_err,
        "det_d1": round(det_d1, 12),
        "homomorphism_err": homomorphism_err,
        "intensity_rel_equivariance_err": rel_equivariance_err,
        "energy_rel_err": energy_rel_err,
        "diffuseness_err": diffuseness_err,
        "orig_az_el_deg": [base_doa["azimuth_deg"], base_doa["elevation_deg"]],
        "rotated_az_el_deg": [rot_doa["azimuth_deg"], rot_doa["elevation_deg"]],
    }


def woodworth_itd_seconds(
    azimuth_deg: float,
    head_radius_m: float = 0.0875,
    sound_speed: float = 343.0,
) -> float:
    """[Exact Algorithm] Woodworth spherical-head ITD (positive = Left ear leads) (§15.3.1, Eq. 15-11).

    Why: lateral angle alpha = arcsin(sin(az)) in [-pi/2, +pi/2] explicitly exposes the
    front-back cone of confusion where az and (180 - az) yield identical ITD.
    """
    az = math.radians(azimuth_deg)
    lateral = math.asin(max(-1.0, min(1.0, math.sin(az))))
    return (head_radius_m / sound_speed) * (lateral + math.sin(lateral))


def _apply_fractional_delay_and_head_shadow(
    sig: np.ndarray,
    delay_s: float,
    shadow_db_hf: float,
    sample_rate: int,
) -> np.ndarray:
    """Exact FFT fractional delay + 1st-order spherical-head shelf attenuation above ~1.2 kHz."""
    n = sig.size
    n_fft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)  # (n_fft//2 + 1,)
    spec = np.fft.rfft(sig, n=n_fft)                     # (n_fft//2 + 1,)
    phase_ramp = np.exp(-1j * 2.0 * np.pi * freqs * delay_s)
    fc = 1200.0
    hf_frac = (freqs / fc) ** 2 / (1.0 + (freqs / fc) ** 2)
    gain_db = shadow_db_hf * (0.28 + 0.72 * hf_frac)
    mag = 10.0 ** (gain_db / 20.0)
    return np.fft.irfft(spec * phase_ramp * mag, n=n_fft)[:n]  # (N,)


def decode_foa_to_binaural(
    foa_acn: np.ndarray,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, np.ndarray]:
    """[Exact Algorithm] Decode 4-ch AmbiX FOA (4, N) to stereo binaural ears ((N,), (N,)).

    Uses 4 symmetric virtual horizontal loudspeakers (+/-45 deg, +/-135 deg) with Woodworth
    ITD + contralateral spherical-head shadowing (§15.3.1 & §15.3.2).
    Key invariant: mono [W_FOA, 0, 0, 0] decodes identically to Left == Right (ITD=0, ILD=0).
    """
    arr = np.asarray(foa_acn, dtype=np.float64)  # (4, N)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError("foa_acn must have shape (4, N)")
    w_ch, y_ch, _z_ch, x_ch = arr[0], arr[1], arr[2], arr[3]
    n_sig = w_ch.size

    speakers_deg = (45.0, -45.0, 135.0, -135.0)
    left = np.zeros(n_sig, dtype=np.float64)   # (N,)
    right = np.zeros(n_sig, dtype=np.float64)  # (N,)

    for phi_deg in speakers_deg:
        phi = math.radians(phi_deg)
        s_v = 0.25 * (w_ch + math.sqrt(2.0) * (math.cos(phi) * x_ch + math.sin(phi) * y_ch))
        itd = woodworth_itd_seconds(phi_deg)
        # Why: +0.6 ms causal offset ensures both d_left and d_right remain strictly non-negative.
        base_delay = 0.0006
        d_left = base_delay - 0.5 * itd
        d_right = base_delay + 0.5 * itd
        lat = math.sin(phi)
        back_tint = -1.2 if math.cos(phi) < 0.0 else 0.0
        sh_left = (1.5 * max(lat, 0.0) - 7.5 * max(-lat, 0.0)) + back_tint
        sh_right = (1.5 * max(-lat, 0.0) - 7.5 * max(lat, 0.0)) + back_tint
        left += _apply_fractional_delay_and_head_shadow(s_v, d_left, sh_left, sample_rate)
        right += _apply_fractional_delay_and_head_shadow(s_v, d_right, sh_right, sample_rate)

    return left, right
