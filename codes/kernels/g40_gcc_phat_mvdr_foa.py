"""G40 (Ch37): GCC-PHAT sign convention (k_lag), 2-mic half-wavelength MVDR & FOA SO(3) rotation.

Pure-NumPy standalone teaching kernel demonstrating:
1. ``GCC-PHAT`` with corrected cross-spectrum sign
   ``R_PHAT = X2 * conj(X1) / (|X2 * conj(X1)| + eps)`` using discrete lag index
   ``k_lag`` (strictly avoiding bare flow-time symbols): when ``x2[n] = x1[n - 2]``,
   the correlation peak lands exactly at ``k_lag = +2``.
2. Two-microphone half-wavelength (``d = lambda / 2``) MVDR beamformer with broadside
   target ``a_s = [1, 1]`` and endfire interferer ``a_i = [1, -1]`` yielding exact weights
   ``w = [0.5, 0.5]`` satisfying distortionless response ``w^H a_s = 1`` and exact null
   ``w^H a_i = 0``.
3. First-order Ambisonics (FOA, AmbiX ACN/SN3D order ``[W, Y, Z, X]``) ``SO(3)``
   rotation preserving total and per-frame energy, omnidirectional pressure ``W``, and
   active-intensity vector equivariance.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def gcc_phat_tdoa(
    x1: Sequence[float] | np.ndarray,
    x2: Sequence[float] | np.ndarray,
    max_lag: int | None = None,
    eps: float = 1e-12,
) -> dict[str, object]:
    """Estimate integer sample lag ``k_lag`` between ``x1`` and ``x2`` via GCC-PHAT.

    Sign convention:
        ``R_PHAT = X2 * conj(X1) / (|X2 * conj(X1)| + eps)``
    If ``x2[n] = x1[n - k_0]`` (channel 2 arrives ``k_0`` samples later than channel 1),
    then ``X2(w) = X1(w) * exp(-j w k_0)``, so ``R_PHAT(w) = exp(-j w k_0)`` and its
    inverse DFT peaks precisely at ``k_lag = +k_0``.
    """
    s1 = np.asarray(x1, dtype=np.float64).ravel()
    s2 = np.asarray(x2, dtype=np.float64).ravel()
    if s1.size == 0 or s1.shape != s2.shape:
        raise ValueError("x1 and x2 must be non-empty 1-D arrays of equal length.")

    n_sig = s1.size
    n_fft = 1 << int(np.ceil(np.log2(2 * n_sig)))
    X1 = np.fft.rfft(s1, n=n_fft)
    X2 = np.fft.rfft(s2, n=n_fft)
    cross_spec = X2 * np.conj(X1)
    r_phat = cross_spec / (np.abs(cross_spec) + float(eps))
    cc_circ = np.fft.irfft(r_phat, n=n_fft)

    # Shift circular correlation so k_lag runs continuously from -(n_fft//2) to +(n_fft//2 - 1).
    cc_shifted = np.fft.fftshift(cc_circ)
    lags = np.arange(-(n_fft // 2), n_fft // 2, dtype=np.int64)

    if max_lag is not None:
        m = int(max_lag)
        if m < 0:
            raise ValueError("max_lag must be non-negative.")
        keep = np.abs(lags) <= m
        lags = lags[keep]
        cc_shifted = cc_shifted[keep]

    peak_idx = int(np.argmax(cc_shifted))
    k_lag = int(lags[peak_idx])
    peak_val = float(cc_shifted[peak_idx])

    return {
        "k_lag": k_lag,
        "peak_value": peak_val,
        "lags": lags,
        "cc": cc_shifted,
        "n_fft": n_fft,
    }


def mvdr_beamformer_weights(
    steering_target: Sequence[complex] | np.ndarray,
    noise_cov: np.ndarray,
    diag_load: float = 0.0,
) -> dict[str, object]:
    """Compute exact MVDR beamformer weights ``w = R_nn^{-1} a_s / (a_s^H R_nn^{-1} a_s)``.

    Guarantees distortionless constraint ``w^H a_s == 1`` while minimizing output noise
    power ``w^H R_nn w``.
    """
    a_s = np.asarray(steering_target, dtype=np.complex128).ravel()
    R_nn = np.asarray(noise_cov, dtype=np.complex128)
    m = a_s.size
    if m == 0 or R_nn.shape != (m, m):
        raise ValueError(f"noise_cov must have shape ({m}, {m}).")

    R_reg = R_nn + float(diag_load) * np.eye(m, dtype=np.complex128)
    inv_a = np.linalg.solve(R_reg, a_s)
    denom = complex(np.vdot(a_s, inv_a))
    if abs(denom) < 1e-18:
        raise ValueError("Singular denominator a_s^H R_nn^{-1} a_s.")
    w = inv_a / denom
    target_resp = complex(np.vdot(w, a_s))
    output_noise_power = float(np.real(np.vdot(w, R_nn @ w)))

    return {
        "weights": w,
        "target_response": target_resp,
        "output_noise_power": output_noise_power,
    }


def euler_zyx_rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build a 3x3 ``SO(3)`` rotation matrix ``R = R_z(yaw) @ R_y(pitch) @ R_x(roll)``."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def foa_ambix_rotation_matrix(R_xyz: np.ndarray) -> np.ndarray:
    """Build the 4x4 AmbiX (ACN ``[W, Y, Z, X]``) FOA block-diagonal rotation matrix.

    Given ``R_xyz in SO(3)`` acting on Cartesian ``(x, y, z)``, maps the ``l=1`` dipole
    channels ``(Y, Z, X)`` via permutation ``P`` satisfying ``(y, z, x)^T = P (x, y, z)^T``:
        ``D_AmbiX(R) = block_diag(1, P @ R_xyz @ P^T)``.
    """
    R = np.asarray(R_xyz, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError("R_xyz must have shape (3, 3).")
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_r = float(np.linalg.det(R))
    if orth_err > 1e-8 or abs(det_r - 1.0) > 1e-8:
        raise ValueError(f"R_xyz must lie in SO(3); got orth_err={orth_err}, det={det_r}.")

    # Permutation from (x, y, z) -> (y, z, x)
    P = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    D = np.eye(4, dtype=np.float64)
    D[1:, 1:] = P @ R @ P.T
    return D


def foa_so3_rotate(
    foa_signal: np.ndarray,
    R_xyz: np.ndarray,
) -> dict[str, object]:
    """Rotate 4-channel AmbiX FOA signal ``(4, T)`` by ``R_xyz in SO(3)`` and check invariants.

    Verifies:
    - Exact total & per-frame energy conservation.
    - Omnidirectional channel ``W`` invariance.
    - Active intensity vector ``I_xyz = mean(W * [X, Y, Z])`` exact ``SO(3)`` equivariance.
    """
    sig = np.asarray(foa_signal, dtype=np.float64)
    if sig.ndim != 2 or sig.shape[0] != 4:
        raise ValueError("foa_signal must have shape (4, T) in AmbiX order [W, Y, Z, X].")

    D = foa_ambix_rotation_matrix(R_xyz)
    rot = D @ sig

    frame_energy_before = np.sum(sig**2, axis=0)
    frame_energy_after = np.sum(rot**2, axis=0)
    total_energy_before = float(np.sum(frame_energy_before))
    total_energy_after = float(np.sum(frame_energy_after))

    # Active intensity proxy in Cartesian (x, y, z) order from AmbiX [W=0, Y=1, Z=2, X=3].
    def _intensity_xyz(b: np.ndarray) -> np.ndarray:
        w_ch = b[0]
        return np.array(
            [np.mean(w_ch * b[3]), np.mean(w_ch * b[1]), np.mean(w_ch * b[2])],
            dtype=np.float64,
        )

    i_before = _intensity_xyz(sig)
    i_after = _intensity_xyz(rot)
    i_expected = np.asarray(R_xyz, dtype=np.float64) @ i_before

    return {
        "D_ambix": D,
        "rotated_signal": rot,
        "total_energy_before": total_energy_before,
        "total_energy_after": total_energy_after,
        "total_energy_err": abs(total_energy_after - total_energy_before),
        "max_frame_energy_err": float(np.max(np.abs(frame_energy_after - frame_energy_before))),
        "w_channel_max_err": float(np.max(np.abs(rot[0] - sig[0]))),
        "intensity_before_xyz": i_before,
        "intensity_after_xyz": i_after,
        "intensity_equivariance_err": float(np.max(np.abs(i_after - i_expected))),
    }


def run_demo() -> dict[str, object]:
    """Run Ch37 GCC-PHAT (k_lag=+2), 2-mic half-wavelength MVDR (w=[0.5, 0.5]), and FOA SO(3) demo."""
    rng = np.random.default_rng(202640)

    # 1. GCC-PHAT: x2[n] = x1[n - 2] -> k_lag = +2
    n_len = 256
    x1 = rng.standard_normal(n_len)
    x2 = np.zeros_like(x1)
    x2[2:] = x1[:-2]
    gcc_res = gcc_phat_tdoa(x1, x2, max_lag=32)

    # 2. Two-mic half-wavelength MVDR: a_s = [1, 1], a_i = [1, -1]
    a_s = np.array([1.0, 1.0], dtype=np.complex128)
    a_i = np.array([1.0, -1.0], dtype=np.complex128)
    R_nn = 10.0 * np.outer(a_i, np.conj(a_i)) + 0.1 * np.eye(2, dtype=np.complex128)
    mvdr_res = mvdr_beamformer_weights(a_s, R_nn)
    w = mvdr_res["weights"]
    resp_s = complex(np.vdot(w, a_s))
    resp_i = complex(np.vdot(w, a_i))

    # 3. FOA SO(3) rotation energy conservation & intensity equivariance
    R = euler_zyx_rotation(yaw=0.7, pitch=-0.35, roll=0.4)
    foa = rng.standard_normal((4, 128))
    foa_res = foa_so3_rotate(foa, R)

    return {
        "kernel_id": "G40",
        "gcc_phat_k_lag": int(gcc_res["k_lag"]),
        "mvdr_weights_real": [float(v) for v in np.real(w)],
        "mvdr_target_response": float(np.real(resp_s)),
        "mvdr_interferer_response_abs": float(abs(resp_i)),
        "foa_total_energy_err": float(foa_res["total_energy_err"]),
        "foa_max_frame_energy_err": float(foa_res["max_frame_energy_err"]),
        "foa_intensity_equivariance_err": float(foa_res["intensity_equivariance_err"]),
    }


if __name__ == "__main__":
    print(run_demo())
