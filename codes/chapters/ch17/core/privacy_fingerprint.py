"""Chapter 17 core sub-module 4: PeakNetFP fingerprinting, McAdams privacy & compliance.

Textbook anchor: Chapter 17 §17.3.4 (Eq. 17-19) & §17.5 (Eq. 17-26..17-29)
  - §17.3.4: PeakNetFP sparse spectral peak constellation, time-scale-invariant triad
    hashes (Eq. 17-19), phase-vocoder time-stretch, and retrieval benchmark
  - §17.5.1–17.5.2: McAdams coefficient LPC pole-warping speaker anonymization
    (Eq. 17-26..17-28) and VoicePrivacy privacy-utility curve (Eq. 17-29)
  - §17.5.3: 2026-12-07 global audio AI statutory compliance matrix auditor

Epistemic classification:
  - [Exact Algorithm]: extract_spectral_peaks, build_peak_landmark_hashes,
    time_stretch_signal, _levinson_durbin, mcadams_anonymize, audit_global_audio_compliance
  - [Mechanistic Toy]: evaluate_fingerprint_retrieval, _speaker_mel_profile,
    evaluate_mcadams_privacy_utility_curve

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    hann_window,
    istft_1d,
    log_mel_spectrogram,
    stft_1d,
)
from codes.chapters.ch17.core.latent_watermarks import _local_energy_envelope
from codes.chapters.ch17.core.spoof_tdcf_hysteresis import compute_roc_eer

__all__ = [
    "audit_global_audio_compliance",
    "audit_global_audio_compliance_2026_12_25",
    "build_peak_landmark_hashes",
    "evaluate_fingerprint_retrieval",
    "evaluate_mcadams_privacy_utility_curve",
    "extract_spectral_peaks",
    "mcadams_anonymize",
    "time_stretch_signal",
]


# ---------------------------------------------------------------------------
# Pillar D: Neural Audio Fingerprinting (PeakNetFP, arXiv:2506.21086)
# ---------------------------------------------------------------------------

def extract_spectral_peaks(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    f_min_hz: float = 200.0,
    f_max_hz: float = 5500.0,
    neighborhood: tuple[int, int] = (3, 4),
    top_k: int = 16,
) -> np.ndarray:
    """[Exact Algorithm] Sparse 2D time-frequency peak extractor -> (M, 3) [frame, bin, log_mag].

    Textbook anchor: Ch 17 §17.3.4, Experiment E17-12.
    Uses sliding_window_view for vectorized 2D local-maxima detection without SciPy.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    spec = stft_1d(x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)  # (F, T)
    log_mag = np.log(np.abs(spec) + 1e-6)  # (F, T)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)  # (F,)
    b_lo = int(np.searchsorted(freqs, f_min_hz))
    b_hi = int(np.searchsorted(freqs, f_max_hz))
    sub = log_mag[b_lo:b_hi, :]  # (F_sub, T)
    n_f, n_t = sub.shape
    df, dt = neighborhood
    if n_f <= 2 * df or n_t <= 2 * dt:
        return np.zeros((0, 3), dtype=np.float64)

    # Separable 2D morphological dilation via sliding windows finds exact neighborhood maxima.
    f_win = np.lib.stride_tricks.sliding_window_view(sub, 2 * df + 1, axis=0)
    max_f = np.max(f_win, axis=-1)
    ft_win = np.lib.stride_tricks.sliding_window_view(max_f, 2 * dt + 1, axis=1)
    local_max = np.max(ft_win, axis=-1)  # (F_sub - 2*df, T - 2*dt)

    center = sub[df : n_f - df, dt : n_t - dt]
    peak_floor = float(np.max(center)) - 3.0
    is_peak = (center >= local_max - 1e-12) & (center >= peak_floor)
    f_idx, t_idx = np.where(is_peak)
    if f_idx.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    vals = center[f_idx, t_idx]  # (P,)
    order = np.argsort(-vals)[:top_k]
    out = np.column_stack((t_idx[order] + dt, f_idx[order] + b_lo + df, vals[order])).astype(np.float64)  # (M, 3)
    chron = np.lexsort((out[:, 1], out[:, 0]))
    return out[chron]


def build_peak_landmark_hashes(
    peaks: np.ndarray,
    *,
    fan_out: int = 5,
    dt_range: tuple[int, int] = (2, 24),
    freq_quant: int = 2,
    ratio_quant: float = 0.28,
) -> dict[str, set[tuple[int, ...]]]:
    """[Exact Algorithm] Build exact-dt Shazam hashes AND time-scale-invariant PeakNetFP triads.

    Textbook anchor: Ch 17 §17.3.4, Eq. (17-19), Experiment E17-12.
    Triads encode (f1_q, f2_q, f3_q, round(log((t3 - t1)/(t2 - t1)) / ratio_quant)):
    under uniform pitch-preserving time stretch t' = s * t, the scale factor s cancels identically!
    """
    p = np.asarray(peaks, dtype=np.float64)  # (M, 3)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("peaks must have shape (M, 3)")
    shazam_hashes: set[tuple[int, ...]] = set()
    peaknet_triads: set[tuple[int, ...]] = set()

    n_p = p.shape[0]
    times = p[:, 0].astype(int)  # (M,)
    fqs = (p[:, 1].astype(int)) // freq_quant  # (M,)

    for i in range(n_p):
        t1, f1 = int(times[i]), int(fqs[i])
        shazam_cnt = 0
        for j in range(i + 1, n_p):
            dt1 = int(times[j]) - t1
            f2 = int(fqs[j])
            if dt_range[0] <= dt1 <= dt_range[1] and shazam_cnt < fan_out:
                shazam_hashes.add((f1, f2, dt1))
                shazam_cnt += 1
            if dt1 >= 3:
                for k in range(j + 1, n_p):
                    dt2 = int(times[k]) - t1
                    if dt2 > dt1 + 2:
                        # Eq. (17-19): log time-interval ratio is invariant to uniform tempo scaling.
                        ratio_bin = int(round(math.log(dt2 / float(dt1)) / ratio_quant))
                        peaknet_triads.add((f1, f2, int(fqs[k]), ratio_bin))

    return {"shazam": shazam_hashes, "peaknet_invariant": peaknet_triads}


def time_stretch_signal(
    signal: np.ndarray,
    rate: float,
    *,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """[Exact Algorithm] Pitch-preserving STFT phase-vocoder time-stretch (rate > 1 = faster).

    Textbook anchor: Ch 17 §17.3.4, Experiment E17-12.
    Why phase accumulation: unwrapping instantaneous frequency deviation dphi preserves
    pitch harmonic continuity while compressing or expanding event timing by rate.
    """
    if rate <= 0.0 or not math.isfinite(rate):
        raise ValueError("rate must be finite and > 0")
    x = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    if abs(rate - 1.0) < 1e-12:
        return x.copy()
    spec = stft_1d(x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)  # (F, T_in)
    n_bins, n_frames = spec.shape
    time_steps = np.arange(0.0, n_frames - 1.0, rate, dtype=np.float64)  # (T_out,)
    n_out = time_steps.size
    out_spec = np.zeros((n_bins, n_out), dtype=np.complex128)  # (F, T_out)
    omega = 2.0 * math.pi * hop_length * np.arange(n_bins, dtype=np.float64) / float(n_fft)  # (F,)
    phase_acc = np.angle(spec[:, 0])  # (F,)

    for idx, t_pos in enumerate(time_steps):
        k0 = int(math.floor(t_pos))
        k1 = min(k0 + 1, n_frames - 1)
        frac = t_pos - k0
        mag = (1.0 - frac) * np.abs(spec[:, k0]) + frac * np.abs(spec[:, k1])  # (F,)
        dphi = np.angle(spec[:, k1]) - np.angle(spec[:, k0]) - omega
        dphi = dphi - 2.0 * math.pi * np.round(dphi / (2.0 * math.pi))
        phase_acc = phase_acc + omega + dphi
        out_spec[:, idx] = mag * np.exp(1j * phase_acc)

    return istft_1d(out_spec, hop_length=hop_length, win_length=n_fft)


def evaluate_fingerprint_retrieval(
    db_signals: list[np.ndarray],
    stretch_rates: list[float],
    *,
    snr_db: float = 12.0,
    sample_rate: int = 16000,
    seed: int = 1612,
) -> dict[str, Any]:
    """[Mechanistic Toy] Benchmark exact-dt Shazam vs. PeakNetFP triads under time-stretch.

    Textbook anchor: Ch 17 §17.3.4, Eq. (17-19), Experiment E17-12.
    """
    if len(db_signals) < 2:
        raise ValueError("need at least 2 database tracks")
    rng = np.random.default_rng(seed)
    db_index = [
        build_peak_landmark_hashes(extract_spectral_peaks(sig, sample_rate=sample_rate))
        for sig in db_signals
    ]

    per_rate: list[dict[str, float]] = []
    for rate in stretch_rates:
        shazam_hits = 0
        peaknet_hits = 0
        for track_id, sig in enumerate(db_signals):
            q_sig = time_stretch_signal(sig, rate=rate)
            noise = rng.standard_normal(q_sig.size)
            p_sig = float(np.mean(q_sig * q_sig)) + 1e-12
            p_n = float(np.mean(noise * noise)) + 1e-12
            q_noisy = q_sig + noise * math.sqrt(p_sig / (p_n * (10.0 ** (snr_db / 10.0))))

            q_hashes = build_peak_landmark_hashes(extract_spectral_peaks(q_noisy, sample_rate=sample_rate))
            s_scores = [len(q_hashes["shazam"] & entry["shazam"]) for entry in db_index]
            p_scores = [
                len(q_hashes["peaknet_invariant"] & entry["peaknet_invariant"]) for entry in db_index
            ]
            if max(s_scores) > 0 and int(np.argmax(s_scores)) == track_id:
                shazam_hits += 1
            if max(p_scores) > 0 and int(np.argmax(p_scores)) == track_id:
                peaknet_hits += 1

        n_tracks = float(len(db_signals))
        per_rate.append(
            {
                "rate": float(rate),
                "shazam_top1": shazam_hits / n_tracks,
                "peaknet_top1": peaknet_hits / n_tracks,
            }
        )

    return {
        "n_tracks": len(db_signals),
        "snr_db": float(snr_db),
        "per_rate": per_rate,
        "mean_shazam_top1": float(np.mean([r["shazam_top1"] for r in per_rate])),
        "mean_peaknet_top1": float(np.mean([r["peaknet_top1"] for r in per_rate])),
    }


# ---------------------------------------------------------------------------
# Pillar E: Voice Privacy (McAdams LPC Pole Warping) & 2026-12 Compliance Audit
# ---------------------------------------------------------------------------

def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """[Exact Algorithm] Levinson-Durbin Yule-Walker solver -> LPC a = [1, a_1, ..., a_P].

    Textbook anchor: Ch 17 §17.5.2, Eq. (17-26).
    Clamping reflection coefficients inside [-0.985, 0.985] guarantees all LPC poles stay
    strictly inside the unit circle (minimum-phase stability).
    """
    a = np.zeros(order + 1, dtype=np.float64)  # (P+1,)
    a[0] = 1.0
    err = float(r[0])
    if err <= 1e-12:
        return a
    for m in range(1, order + 1):
        acc = float(r[m]) + float(np.dot(a[1:m], r[m - 1 : 0 : -1]))
        refl = max(-0.985, min(0.985, -acc / max(err, 1e-12)))
        a_prev = a[1:m].copy()
        a[1:m] = a_prev + refl * a_prev[::-1]
        a[m] = refl
        err *= max(1.0 - refl * refl, 1e-8)
    return a


def mcadams_anonymize(
    signal: np.ndarray,
    *,
    alpha: float = 0.80,
    lpc_order: int = 12,
    frame_len: int = 320,
    hop_length: int = 160,
) -> np.ndarray:
    """[Exact Algorithm] VoicePrivacy McAdams coefficient voice anonymization via LPC pole warping.

    Textbook anchor: Ch 17 §17.5.2, Eq. (17-26)–(17-28), Experiment E17-13.
    Applies vocal-tract pole-warping transfer function H(w) = A(w) / A_warped(w) where
    complex conjugate LPC pole angles warp as phi_k -> phi_k^alpha (preserving pole radii r_k).
    Strictly reduces to the exact identity operator at alpha = 1.0 (max error < 1e-13).
    """
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError("alpha must be finite and > 0")
    if lpc_order < 2 or hop_length < 1 or frame_len < lpc_order + 4:
        raise ValueError("invalid LPC frame parameters")
    x = np.asarray(signal, dtype=np.float64).ravel()  # (N,)
    if x.size < frame_len:
        raise ValueError("signal shorter than frame_len")

    pad = frame_len
    x_pad = np.pad(x, (pad, pad), mode="constant")
    win = hann_window(frame_len, periodic=True)  # (L,)
    n_frames = 1 + (x_pad.size - frame_len) // hop_length
    n_fft = max(512, 1 << (frame_len - 1).bit_length())
    out_pad = np.zeros_like(x_pad)
    w_sum = np.zeros_like(x_pad)

    is_identity = abs(alpha - 1.0) < 1e-12

    for ell in range(n_frames):
        s0 = ell * hop_length
        frame = x_pad[s0 : s0 + frame_len] * win  # (L,)
        energy = float(np.dot(frame, frame))
        if energy < 1e-12 or is_identity:
            y_frame = frame
        else:
            ac = np.correlate(frame, frame, mode="full")[frame_len - 1 : frame_len + lpc_order]  # (P+1,)
            ac[0] *= 1.0 + 1e-5  # tiny diagonal loading stabilizes ill-conditioned silent frames
            a = _levinson_durbin(ac, lpc_order)  # (P+1,)
            poles = np.roots(a)  # (P,) complex
            # Eq. (17-27): preserve real poles, warp complex conjugate pole angles phi -> phi^alpha.
            r_p = np.minimum(np.abs(poles), 0.975)
            ang = np.angle(poles)
            is_real = np.abs(poles.imag) < 1e-9
            phi_new = np.clip(np.abs(ang) ** alpha, 0.04, math.pi - 0.04)
            warped = np.where(
                is_real,
                poles.real.astype(np.complex128),
                r_p * np.exp(1j * np.sign(ang) * phi_new),
            )
            a_warped = np.real(np.poly(warped))  # (P+1,)

            # Eq. (17-28): frequency-domain vocal-tract ratio filtering A(e^jw) / A_warped(e^jw).
            x_spec = np.fft.rfft(frame, n=n_fft)
            a_spec = np.fft.rfft(a, n=n_fft)
            aw_spec = np.fft.rfft(a_warped, n=n_fft)
            y_frame = np.fft.irfft(x_spec * (a_spec / aw_spec), n=n_fft)[:frame_len]

            rms_in = math.sqrt(energy / frame_len)
            rms_out = float(np.sqrt(np.mean(y_frame * y_frame))) + 1e-12
            y_frame = y_frame * (rms_in / rms_out)

        out_pad[s0 : s0 + frame_len] += y_frame
        w_sum[s0 : s0 + frame_len] += win

    nz = w_sum > 1e-12
    out_pad[nz] /= w_sum[nz]
    return out_pad[pad : pad + x.size]


def _speaker_mel_profile(sig: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """[Mechanistic Toy] Mean-centered 64-bin log-Mel spectral envelope proxy for ASV cosine.

    Textbook anchor: Ch 17 §17.5.2 (zero-GPU substitute for neural ECAPA-TDNN voiceprint).
    """
    lm = log_mel_spectrogram(sig, sample_rate=sample_rate, n_fft=400, hop_length=160, n_mels=64)  # (64, T)
    energy = np.mean(lm, axis=0)  # (T,)
    active = lm[:, energy >= float(np.percentile(energy, 50))]  # (64, T_act)
    vec = np.mean(active, axis=1)  # (64,)
    vec = vec - np.mean(vec)
    return vec / (float(np.linalg.norm(vec)) + 1e-12)


def evaluate_mcadams_privacy_utility_curve(
    enroll_a: list[np.ndarray],
    trials_a: list[np.ndarray],
    trials_impostor: list[np.ndarray],
    alphas: list[float],
    *,
    sample_rate: int = 16000,
) -> list[dict[str, float]]:
    """[Mechanistic Toy] Trace ignorant-attacker ASV EER vs. intelligibility proxy across alpha.

    Textbook anchor: Ch 17 §17.5.2, Eq. (17-29), Experiment E17-13.
    Follows VoicePrivacy Challenge ignorant-attacker protocol: ASV enrolls on ORIGINAL
    speaker A recordings and scores ANONYMIZED trials from A against ORIGINAL impostors.
    """
    if not enroll_a or not trials_a or not trials_impostor:
        raise ValueError("enroll_a, trials_a, and trials_impostor must be non-empty")
    ref_emb = np.mean([_speaker_mel_profile(s, sample_rate) for s in enroll_a], axis=0)  # (64,)
    ref_emb = ref_emb / (float(np.linalg.norm(ref_emb)) + 1e-12)
    imp_scores = [float(np.dot(ref_emb, _speaker_mel_profile(s, sample_rate))) for s in trials_impostor]
    orig_embs_a = [_speaker_mel_profile(s, sample_rate) for s in trials_a]
    orig_envs_a = [_local_energy_envelope(s, win_samples=320) for s in trials_a]

    rows: list[dict[str, float]] = []
    for alpha in alphas:
        target_scores: list[float] = []
        intel_vals: list[float] = []
        for idx, s in enumerate(trials_a):
            anon = mcadams_anonymize(s, alpha=float(alpha))
            emb = _speaker_mel_profile(anon, sample_rate)  # (64,)
            target_scores.append(float(np.dot(ref_emb, emb)))
            env_anon = _local_energy_envelope(anon, win_samples=320)
            c_env = max(0.0, float(np.corrcoef(orig_envs_a[idx], env_anon)[0, 1]))
            c_spec = max(0.0, float(np.dot(orig_embs_a[idx], emb)))
            # Eq. (17-29): rhythm/envelope persists while formant shift degrades lexical utility.
            intel_vals.append(0.55 * c_env + 0.45 * c_spec)

        all_scores = np.asarray(target_scores + imp_scores, dtype=np.float64)
        all_labels = np.asarray([1] * len(target_scores) + [0] * len(imp_scores), dtype=int)
        roc = compute_roc_eer(all_scores, all_labels)
        rows.append(
            {
                "alpha": float(alpha),
                "asv_eer": float(roc["eer"]),
                "same_spk_cosine": float(np.mean(target_scores)),
                "impostor_cosine": float(np.mean(imp_scores)),
                "intelligibility_proxy": float(np.mean(intel_vals)),
            }
        )
    return rows


def audit_global_audio_compliance(
    profile: dict[str, Any],
    *,
    as_of_date: str = "2026-12-07",
) -> dict[str, Any]:
    """[Exact Algorithm] Deterministic global audio AI regulatory compliance auditor (2026-12-07).

    Textbook anchor: Ch 17 §17.5.3, Experiment E17-14.
    Encodes verified statutory rules as of 2026-12-07: EU AI Act Art. 5 & Art. 50
    (legacy grace expired 2026-12-02), China CAC Labeling Measures & GB 45438-2025,
    US FCC TCPA AI Voice Ruling, Illinois BIPA Sec. 15, Tennessee ELVIS Act, and the
    pending US Federal NO FAKES Act (S.4591 / H.R.8915, advisory only — not yet law).
    """
    regions = {str(r).upper() for r in profile.get("regions", [])}
    findings: list[dict[str, str]] = []
    advisories: list[dict[str, str]] = []

    if "EU" in regions:
        if profile.get("emotion_recognition") and profile.get("context") in {"workplace", "education"}:
            findings.append(
                {
                    "statute": "EU AI Act Art. 5 (in force 2025-02-02)",
                    "severity": "PROHIBITED",
                    "issue": "Emotion recognition in workplace or educational settings is strictly banned.",
                }
            )
        if profile.get("generates_synthetic_audio"):
            has_c2pa = bool(profile.get("has_c2pa_metadata"))
            has_wm = bool(profile.get("has_robust_watermark"))
            if not has_c2pa and not has_wm:
                findings.append(
                    {
                        "statute": "EU AI Act Art. 50(2) (in force 2026-08-02; grace expired 2026-12-02)",
                        "severity": "NON_COMPLIANT",
                        "issue": "Missing any machine-readable provenance mark (neither C2PA metadata nor robust audio watermark).",
                    }
                )
            elif not (has_c2pa and has_wm):
                findings.append(
                    {
                        "statute": "EU AI Act Art. 50(2) & EU Code of Practice on AI Transparency (2026-08-02)",
                        "severity": "HIGH_RISK_SINGLE_LAYER",
                        "issue": (
                            "Single-layer marking only (e.g., C2PA without codec-resilient watermark); "
                            "EU Code of Practice recommends multilayer C2PA + robust watermark because container metadata strips easily."
                        ),
                    }
                )
        if profile.get("is_conversational_agent") and not profile.get("discloses_ai_at_onset"):
            findings.append(
                {
                    "statute": "EU AI Act Art. 50(1) (in force 2026-08-02)",
                    "severity": "NON_COMPLIANT",
                    "issue": "Voice agent must disclose artificial nature at the point of interaction.",
                }
            )

    if "CN" in regions:
        if profile.get("generates_synthetic_audio"):
            if not (profile.get("has_explicit_notice") and profile.get("has_gb45438_implicit_metadata")):
                findings.append(
                    {
                        "statute": "China CAC Labeling Measures & GB 45438-2025 (in force 2025-09-01)",
                        "severity": "NON_COMPLIANT",
                        "issue": "Requires both explicit user-facing notice and GB 45438-2025 implicit metadata.",
                    }
                )

    if "US" in regions:
        is_2026_12_25_rules = str(as_of_date) >= "2026-12-25"
        if profile.get("outbound_ai_calls") and not profile.get("prior_express_consent"):
            findings.append(
                {
                    "statute": "US FCC TCPA AI Voice Ruling ($500-$1,500/call)",
                    "severity": "NON_COMPLIANT",
                    "issue": "Outbound AI-synthesized voice calls require prior express consent.",
                }
            )
        if profile.get("stores_voiceprint_biometrics") and not profile.get("bipa_written_release"):
            bipa_statute = (
                "Illinois BIPA Section 15 (as amended by SB 2979: per-person single recovery)"
                if is_2026_12_25_rules
                else "Illinois BIPA Section 15"
            )
            bipa_issue = (
                "Collecting/storing voiceprint biometrics requires written release and retention policy "
                "(under SB 2979, statutory damages accrue once per aggrieved person rather than per scan)."
                if is_2026_12_25_rules
                else "Collecting/storing voiceprint biometrics requires written release and retention policy."
            )
            findings.append(
                {
                    "statute": bipa_statute,
                    "severity": "NON_COMPLIANT",
                    "issue": bipa_issue,
                }
            )
        if profile.get("clones_third_party_voice") and not profile.get("voice_rights_license"):
            findings.append(
                {
                    "statute": "Tennessee ELVIS Act (in force 2024-07-01)",
                    "severity": "NON_COMPLIANT",
                    "issue": "Unauthorized commercial AI voice cloning violates state voice publicity rights.",
                }
            )
            advisories.append(
                {
                    "bill": "US Federal NO FAKES Act (S.4591 / H.R.8915)",
                    "status": "PENDING_NOT_ENACTED",
                    "note": (
                        f"Unanimously passed Senate Judiciary on 2026-06-18; still pending full "
                        f"Congressional passage as of {as_of_date} (prepare DMCA-style takedown hooks)."
                    ),
                }
            )

        if is_2026_12_25_rules:
            # California SB 1000 (signed 2026-09-30) repealed the 1M MAU threshold from SB 942 / AB 853.
            # Public verification portals such as SynthID.com satisfy the free public detection tool rule.
            is_ca_covered = bool(profile.get("ca_sb942_covered_provider", True))
            if profile.get("generates_synthetic_audio") and is_ca_covered:
                has_latent = bool(profile.get("has_latent_disclosure")) or (
                    bool(profile.get("has_c2pa_metadata")) and bool(profile.get("has_robust_watermark"))
                )
                has_detector = bool(profile.get("has_free_detection_tool")) or bool(
                    profile.get("uses_synthid_public_portal")
                )
                if not (has_detector and has_latent):
                    findings.append(
                        {
                            "statute": "California SB 1000 (amending SB 942 / AB 853, signed 2026-09-30; 1M MAU threshold repealed)",
                            "severity": "NON_COMPLIANT",
                            "issue": (
                                "California SB 1000 repealed the 1M monthly-user exemption: any generative audio "
                                "provider serving California must offer a free public detection tool (e.g. SynthID.com "
                                "or equivalent) and embed latent provenance disclosures."
                            ),
                        }
                    )
        else:
            is_ca_sb942_covered = bool(profile.get("ca_sb942_covered_provider")) or (
                int(profile.get("monthly_users", 0) or 0) >= 1_000_000
            )
            if profile.get("generates_synthetic_audio") and is_ca_sb942_covered:
                has_latent = bool(profile.get("has_latent_disclosure")) or (
                    bool(profile.get("has_c2pa_metadata")) and bool(profile.get("has_robust_watermark"))
                )
                if not (bool(profile.get("has_free_detection_tool")) and has_latent):
                    findings.append(
                        {
                            "statute": "California SB 942 as amended by AB 853 (in force 2026-08-02)",
                            "severity": "NON_COMPLIANT",
                            "issue": (
                                "Covered large generative AI provider (>=1M monthly users) must offer a free "
                                "public AI detection tool and embed latent provenance disclosures."
                            ),
                        }
                    )

    if str(as_of_date) >= "2026-12-25":
        c2pa_ver = str(profile.get("c2pa_version", "") or "").strip()
        if profile.get("has_c2pa_metadata") and c2pa_ver and c2pa_ver < "2.5":
            advisories.append(
                {
                    "standard": "C2PA 2.5 (released 2026-10)",
                    "status": "UPGRADE_RECOMMENDED",
                    "note": (
                        f"Declared C2PA {c2pa_ver} predates C2PA 2.5 (which builds on 2.2 soft-binding APIs "
                        "and 2.3 native OGG Vorbis audio manifest embedding)."
                    ),
                }
            )
        if profile.get("uses_synthid_public_portal"):
            advisories.append(
                {
                    "portal": "SynthID.com (public verification portal)",
                    "status": "PUBLICLY_AVAILABLE",
                    "note": "Google SynthID.com is open to the public for watermark verification as of 2026-12-25.",
                }
            )

    if any(f["severity"] == "PROHIBITED" for f in findings):
        verdict = "PROHIBITED"
    elif any(f["severity"] == "NON_COMPLIANT" for f in findings):
        verdict = "NON_COMPLIANT"
    elif any(f["severity"] == "HIGH_RISK_SINGLE_LAYER" for f in findings):
        verdict = "HIGH_RISK_SINGLE_LAYER"
    else:
        verdict = "COMPLIANT"

    result: dict[str, Any] = {
        "as_of_date": as_of_date,
        "verdict": verdict,
        "n_violations": len(findings),
        "violations": findings,
        "pending_legislation_advisories": advisories,
        "no_fakes_act_status": "PENDING_NOT_ENACTED",
    }
    if str(as_of_date) >= "2026-12-25":
        result["framework_updates_2026_12_25"] = {
            "ca_sb1000_mau_threshold_repealed": True,
            "bipa_sb2979_damages_basis": "per_person_single_recovery",
            "c2pa_latest_version": "2.5",
            "c2pa_supports_soft_binding_and_ogg": True,
            "synthid_public_portal": "https://synthid.com",
        }
    return result


def audit_global_audio_compliance_2026_12_25(profile: dict[str, Any]) -> dict[str, Any]:
    """[Exact Algorithm] Convenience wrapper applying 2026-12-25 statutory rules.

    Reflects California SB 1000 (1M MAU exemption repealed), Illinois BIPA SB 2979
    (per-person single recovery), C2PA 2.5 (2.2 soft-binding + 2.3 OGG audio + 2.5 spec),
    and the public SynthID.com verification portal.
    """
    return audit_global_audio_compliance(profile, as_of_date="2026-12-25")
