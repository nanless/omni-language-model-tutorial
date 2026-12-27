"""Generate 10 deterministic Chapter 19 audio demonstrations + MANIFEST.json (zero GPU).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio
    .venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --check
    .venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --guide
"""
from __future__ import annotations

import argparse
import hashlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from codes.chapters.audio_inputs import fade_edges, generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch19.core.tonal_clinical_bio_toy import (
    bearing_bpfo_hz,
    envelope_spectrum_bpfo_probe,
    mandarin_four_tone_f0_contours,
    respiratory_acoustic_features,
    synthesize_bearing_signal,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202618

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch19_mandarin_4tones_clean.wav",
    "ch19_mandarin_4tones_collapsed.wav",
    "ch19_stutter_block_prolong.wav",
    "ch19_dysarthric_slurred.wav",
    "ch19_respiratory_dry_cough.wav",
    "ch19_respiratory_wheeze.wav",
    "ch19_birdsong_fm_chirp.wav",
    "ch19_birdsong_aliased_8k.wav",
    "ch19_bearing_healthy.wav",
    "ch19_bearing_fault_bpfo.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


REAL_AUDIO_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"


def _load_real_wav(
    filename: str,
    n_samples: int | None = None,
    *,
    start_s: float = 0.0,
    peak_target: float | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Load a deterministic 16 kHz mono PCM16 slice from assets/audio/real_voice/downloaded/."""
    wav_path = REAL_AUDIO_DIR / filename
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != sample_rate or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16 kHz mono PCM16 real source: {wav_path}")
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    s0 = max(0, int(round(start_s * sample_rate)))
    seg = data[s0:].copy() if n_samples is None else data[s0 : s0 + n_samples].copy()
    if n_samples is not None and seg.size < n_samples:
        seg = np.pad(seg, (0, n_samples - seg.size))
    seg -= float(np.mean(seg))
    if peak_target is not None:
        peak = float(np.max(np.abs(seg))) + 1e-12
        seg = peak_target * (seg / peak)
    return seg


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Deterministic Levinson-Durbin LPC recursion returning stabilized filter a[0..order]."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0])
    if err <= 1e-12:
        return a
    for k in range(1, order + 1):
        acc = float(r[k]) + float(np.dot(a[1:k], r[k - 1 : 0 : -1]))
        refl = float(np.clip(-acc / (err + 1e-18), -0.95, 0.95))
        a_prev = a[1:k].copy()
        a[1:k] = a_prev + refl * a_prev[::-1]
        a[k] = refl
        err *= max(1.0 - refl * refl, 1e-6)
    return a


def _resynth_real_syllable_lpc(
    real_seg: np.ndarray,
    f0_hz_traj: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    order: int = 18,
    frame_len: int = 320,
    hop: int = 80,
) -> np.ndarray:
    """Zero-phase real vocal-tract LPC vocoder preserving real syllable formants & envelope
    from zh_four_tones.wav while locking f0 cleanly to the target tonal contour.
    """
    n = f0_hz_traj.size
    src = np.interp(np.linspace(0.0, real_seg.size - 1, n), np.arange(real_seg.size), real_seg)
    pre = np.diff(src, prepend=src[0] * 0.95) + 0.05 * src

    # Rosenberg glottal pulse train with continuous phase
    phase = np.cumsum(f0_hz_traj / sample_rate)
    frac = phase - np.floor(phase)
    tp, tn = 0.40, 0.16
    exc = np.zeros(n, dtype=np.float64)
    m1 = frac < tp
    exc[m1] = 0.5 * math.pi / tp * np.sin(math.pi * frac[m1] / tp)
    m2 = (frac >= tp) & (frac < tp + tn)
    exc[m2] = -0.5 * math.pi / tn * np.sin(math.pi * (frac[m2] - tp) / tn)
    exc = (exc - float(np.mean(exc))) / (float(np.std(exc)) + 1e-12)

    win = np.hanning(frame_len)
    out = np.zeros(n, dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)
    n_fft = 1024

    for s0 in range(0, max(1, n - frame_len + 1), hop):
        s1 = s0 + frame_len
        if s1 > n:
            break
        fr = pre[s0:s1] * win
        ac = np.correlate(fr, fr, mode="full")[frame_len - 1 : frame_len + order]
        ac[0] *= 1.005
        a = _levinson_durbin(ac, order)
        # Zero-phase magnitude |1 / A(e^jw)| preserves real speaker vocal-tract formants with zero phase drift
        h_mag = np.minimum(1.0 / (np.abs(np.fft.rfft(a, n=n_fft)) + 1e-6), 22.0)
        ex_f = exc[s0:s1] * win
        y_f = np.fft.irfft(np.fft.rfft(ex_f, n=n_fft) * h_mag, n=n_fft)[:frame_len]
        tgt_rms = math.sqrt(float(np.mean((src[s0:s1] * win) ** 2))) + 1e-9
        cur_rms = math.sqrt(float(np.mean((y_f * win) ** 2))) + 1e-9
        y_f = y_f * (tgt_rms / cur_rms)
        out[s0:s1] += y_f * win
        norm[s0:s1] += win ** 2

    out = out / np.maximum(norm, 1e-6)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    env = np.clip(u / 0.05, 0.0, 1.0) * np.clip((1.0 - u) / 0.05, 0.0, 1.0)
    return out * env


def _build_real_mandarin_4tones_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
    f_ref_hz: float = 160.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Mandarin 4-tone clean vs collapsed quartet from real recorded zh_four_tones.wav (ma1-ma4)."""
    zt = _load_real_wav("zh_four_tones.wav", None, start_s=0.0, peak_target=0.82)
    real_syls = [
        zt[int(0.05 * sample_rate) : int(0.70 * sample_rate)],
        zt[int(1.24 * sample_rate) : int(1.88 * sample_rate)],
        zt[int(2.58 * sample_rate) : int(3.24 * sample_rate)],
        zt[int(3.92 * sample_rate) : int(4.38 * sample_rate)],
    ]
    windows_s = [(0.08, 0.58), (0.72, 1.22), (1.36, 1.86), (2.00, 2.50)]
    tone_keys = ("T1_55", "T2_35", "T3_214", "T4_51")

    clean = np.zeros(n_samples, dtype=np.float64)
    collapsed = np.zeros(n_samples, dtype=np.float64)
    f0_flat_hz = 192.0

    for (t0, t1), tkey, rsyl in zip(windows_s, tone_keys, real_syls):
        s0 = int(round(t0 * sample_rate))
        s1 = int(round(t1 * sample_rate))
        seg_n = s1 - s0
        contours = mandarin_four_tone_f0_contours(n_frames=seg_n, f_ref_hz=f_ref_hz)
        f0_clean = np.asarray(contours[tkey]["f0_hz"], dtype=np.float64)
        f0_flat = np.full(seg_n, f0_flat_hz, dtype=np.float64)
        clean[s0:s1] = _resynth_real_syllable_lpc(rsyl, f0_clean, sample_rate)
        collapsed[s0:s1] = _resynth_real_syllable_lpc(rsyl, f0_flat, sample_rate)

    return fade_edges(clean, sample_rate), fade_edges(collapsed, sample_rate)


def _time_stretch_real_speech(sig: np.ndarray, target_len: int, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    """Deterministic phase-vocoder time stretch preserving pitch while slowing/stretching real speech."""
    win = np.sqrt(np.hanning(n_fft + 1)[:-1])
    x_pad = np.pad(sig, (hop, n_fft))
    n_in_frames = 1 + (x_pad.size - n_fft) // hop
    stft_in = np.zeros((n_in_frames, n_fft // 2 + 1), dtype=np.complex128)
    for idx in range(n_in_frames):
        s0 = idx * hop
        stft_in[idx] = np.fft.rfft(x_pad[s0 : s0 + n_fft] * win, n=n_fft)

    n_out_frames = max(2, 1 + (target_len + hop) // hop)
    out = np.zeros(target_len + hop + n_fft, dtype=np.float64)
    norm = np.zeros(target_len + hop + n_fft, dtype=np.float64)
    omega = 2.0 * math.pi * np.arange(n_fft // 2 + 1) * hop / n_fft
    phase_acc = np.angle(stft_in[0]).copy()

    for j in range(n_out_frames):
        pos = j * (n_in_frames - 1) / max(n_out_frames - 1, 1)
        i0 = min(n_in_frames - 2, int(pos))
        frac = pos - i0
        mag = (1.0 - frac) * np.abs(stft_in[i0]) + frac * np.abs(stft_in[i0 + 1])
        dphi = np.angle(stft_in[i0 + 1]) - np.angle(stft_in[i0]) - omega
        dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi
        phase_acc += omega + dphi
        y_fr = np.fft.irfft(mag * np.exp(1j * phase_acc), n=n_fft) * win
        s0 = j * hop
        out[s0 : s0 + n_fft] += y_fr
        norm[s0 : s0 + n_fft] += win ** 2

    return out[hop : hop + target_len] / np.maximum(norm[hop : hop + target_len], 1e-12)


def _synth_formant_segment(
    f0_traj_hz: np.ndarray,
    formants_traj: list[tuple[np.ndarray, float]],
    sample_rate: int,
    *,
    breathiness: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize voiced harmonic speech segment with time-varying f_0 and formants."""
    n = f0_traj_hz.size
    phase = 2.0 * math.pi * np.cumsum(f0_traj_hz) / sample_rate
    max_harm = min(26, int((sample_rate * 0.44) / max(float(np.min(f0_traj_hz)), 80.0)))
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, max_harm + 1):
        fh = h * f0_traj_hz
        spec_env = np.zeros(n, dtype=np.float64)
        for fc_arr, bw in formants_traj:
            spec_env += 1.0 / (1.0 + ((fh - fc_arr) / bw) ** 2)
        sig += (spec_env / (h ** 0.78)) * np.sin(h * phase)

    if breathiness > 0.0 and rng is not None:
        raw = rng.standard_normal(n)
        hp = np.diff(raw, prepend=raw[0])
        sig += breathiness * hp

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    env = np.sin(math.pi * u) ** 0.65
    sig *= env
    return sig


def synthesize_mandarin_4tones_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
    f_ref_hz: float = 160.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize Mandarin /ma/ 4-tone clean quartet vs coarse-quantization collapsed quartet."""
    rng = np.random.default_rng(SEED + 1)
    # 4 syllables cleanly spaced across 2.56 s (each 0.50 s)
    windows_s = [(0.08, 0.58), (0.72, 1.22), (1.36, 1.86), (2.00, 2.50)]
    tone_keys = ("T1_55", "T2_35", "T3_214", "T4_51")

    clean = np.zeros(n_samples, dtype=np.float64)
    collapsed = np.zeros(n_samples, dtype=np.float64)

    # /a/ vowel formants (constant across both clean & collapsed to prove segmental preservation)
    vowel_a = [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)]
    # Collapsed semantic centroid flattens lexical f_0 to mean across the 4 tones (~192 Hz)
    f0_flat_hz = 192.0

    for (t0, t1), tkey in zip(windows_s, tone_keys):
        s0 = int(round(t0 * sample_rate))
        s1 = int(round(t1 * sample_rate))
        seg_n = s1 - s0
        contours = mandarin_four_tone_f0_contours(n_frames=seg_n, f_ref_hz=f_ref_hz)
        f0_clean = np.asarray(contours[tkey]["f0_hz"], dtype=np.float64)
        f0_flat = np.full(seg_n, f0_flat_hz, dtype=np.float64)

        formants_seg = [(np.full(seg_n, fc, dtype=np.float64), bw) for fc, bw in vowel_a]

        # Short nasal /m/ onset murmur (first 45 ms)
        m_len = min(int(round(0.045 * sample_rate)), seg_n // 3)
        nasal_formants = [
            (np.full(m_len, 280.0, dtype=np.float64), 70.0),
            (np.full(m_len, 1150.0, dtype=np.float64), 130.0),
        ]
        m_clean = 0.45 * _synth_formant_segment(f0_clean[:m_len], nasal_formants, sample_rate)
        m_flat = 0.45 * _synth_formant_segment(f0_flat[:m_len], nasal_formants, sample_rate)

        v_clean = _synth_formant_segment(f0_clean, formants_seg, sample_rate, breathiness=0.015, rng=rng)
        v_flat = _synth_formant_segment(f0_flat, formants_seg, sample_rate, breathiness=0.015, rng=rng)

        clean[s0 : s0 + m_len] += m_clean
        clean[s0:s1] += v_clean
        collapsed[s0 : s0 + m_len] += m_flat
        collapsed[s0:s1] += v_flat

    return clean, collapsed


def synthesize_stutter_and_dysarthric_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (1) stuttering 1.25 s silent block + prolongation and (2) dysarthric slurred speech
    directly from real human voice recordings (zh_male_clean.wav / en_calm_slow.wav).
    """
    rng = np.random.default_rng(SEED + 2)
    t_all = np.arange(n_samples, dtype=np.float64) / sample_rate

    # 1. Stuttering speech from real zh_male_clean.wav:
    #    [0.06, 0.46] real onset syllable -> [0.46, 1.71] 1.25 s silent glottal block
    #    -> [1.71, 2.01] tense prolonged fricative -> [1.98, 2.50] stretched real vowel with tension tremor
    stutter = 0.0018 * rng.standard_normal(n_samples)  # Quiet room noise floor (< -50 dBFS)
    s0, s1 = int(round(0.06 * sample_rate)), int(round(0.46 * sample_rate))
    n1 = s1 - s0
    onset_real = _load_real_wav("zh_male_clean.wav", n1, start_s=0.30, peak_target=0.80)
    stutter[s0:s1] += onset_real * (np.sin(math.pi * np.linspace(0.0, 1.0, n1)) ** 0.55)

    # Prolonged fricative burst [1.71, 2.01] s (300 ms tense /s/ prolongation)
    p0, p1 = int(round(1.71 * sample_rate)), int(round(2.01 * sample_rate))
    np_len = p1 - p0
    raw_f = rng.standard_normal(np_len)
    spec_f = np.fft.rfft(raw_f)
    freqs_f = np.fft.rfftfreq(np_len, d=1.0 / sample_rate)
    bp_f = np.exp(-0.5 * ((freqs_f - 4800.0) / 950.0) ** 2)
    fric = np.fft.irfft(spec_f * bp_f, n=np_len)
    fric /= float(np.max(np.abs(fric))) + 1e-12
    stutter[p0:p1] += 0.36 * fric * (np.sin(math.pi * np.linspace(0.0, 1.0, np_len)) ** 0.5)

    # Prolonged real voiced syllable [1.98, 2.50] s (520 ms phase-vocoder stretched with 6 Hz tension tremor)
    v0, v1 = int(round(1.98 * sample_rate)), int(round(2.50 * sample_rate))
    nv_len = v1 - v0
    prol_src = _load_real_wav("zh_male_clean.wav", int(0.30 * sample_rate), start_s=0.72, peak_target=0.82)
    prol_stretched = _time_stretch_real_speech(prol_src, nv_len)
    prol_stretched /= float(np.max(np.abs(prol_stretched))) + 1e-12
    tremor = 0.88 + 0.12 * np.sin(2.0 * math.pi * 6.0 * np.linspace(0.0, nv_len / sample_rate, nv_len))
    stutter[v0:v1] += 0.80 * prol_stretched * tremor * (np.sin(math.pi * np.linspace(0.0, 1.0, nv_len)) ** 0.55)

    # 2. Dysarthric slurred speech from real en_calm_slow.wav:
    #    1.55x slowed rate + centralized vowel-space formant compression toward schwa + subtle 5 Hz tremor
    dys = 0.0018 * rng.standard_normal(n_samples)
    d0, d1 = int(round(0.12 * sample_rate)), int(round(2.44 * sample_rate))
    nd = d1 - d0
    src_dys = _load_real_wav("en_calm_slow.wav", int(round(1.50 * sample_rate)), start_s=0.35, peak_target=0.82)
    slowed = _time_stretch_real_speech(src_dys, nd)
    # Spectral centralization & consonant-boundary blurring (shrink vowel space toward neutral schwa)
    sp_d = np.fft.rfft(slowed)
    fr_d = np.fft.rfftfreq(nd, d=1.0 / sample_rate)
    schwa_bias = (
        0.55
        + 0.45 / (1.0 + ((fr_d - 520.0) / 260.0) ** 2)
        + 0.45 / (1.0 + ((fr_d - 1450.0) / 360.0) ** 2)
    )
    hf_rolloff = 1.0 / np.sqrt(1.0 + (fr_d / 2100.0) ** 4)
    slurred = np.fft.irfft(sp_d * schwa_bias * hf_rolloff, n=nd)
    # Mild Parkinsonian 5.2 Hz amplitude micro-tremor & soft breathy turbulence
    trem = 0.86 + 0.14 * np.sin(2.0 * math.pi * 5.2 * t_all[d0:d1])
    breath = 0.025 * np.diff(rng.standard_normal(nd), prepend=0.0)
    slurred = slurred / (float(np.max(np.abs(slurred))) + 1e-12) * 0.78
    u_d = np.linspace(0.0, 1.0, nd, dtype=np.float64)
    dys[d0:d1] += (slurred * trem + breath) * (np.sin(math.pi * u_d) ** 0.35)

    return fade_edges(stutter, sample_rate), fade_edges(dys, sample_rate)


def synthesize_respiratory_cough_and_wheeze(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize mechanism-verification (1) dry cough impulsive bursts and (2) ~450 Hz monophonic wheeze.

    Uses a tighter 3-burst dry-cough paroxysm over [0.18, 2.20] s (~45% silence) and physically
    calibrated relative wheeze amplitude so both clips share one export gain with <= 7 dB RMS gap
    (preventing loudness shock) while preserving high cough kurtosis (>20) and narrowband wheeze tonality.
    """
    rng = np.random.default_rng(SEED + 3)

    # 1. Dry cough: 3 clear staccato explosive glottal bursts + broadband expulsive tails across ~2.2 s
    cough = 0.0025 * rng.standard_normal(n_samples)
    cough_onsets_s = (0.14, 0.90, 1.66)
    for idx_c, onset_s in enumerate(cough_onsets_s):
        s0 = int(round(onset_s * sample_rate))
        ev_len = int(round(0.62 * sample_rate))
        s1 = min(n_samples, s0 + ev_len)
        ln = s1 - s0
        te = np.arange(ln, dtype=np.float64) / sample_rate
        # Sharp explosive glottal spike (high kurtosis > 20) + broadband expulsive breath rush (~45% silence)
        env_spike = (1.0 - np.exp(-te / 0.0025)) * np.exp(-te / 0.026)
        env_tail = (1.0 - np.exp(-te / 0.018)) * np.exp(-te / 0.24) * (1.0 - (te / (ln / sample_rate)) ** 4)
        raw_n = rng.standard_normal(ln)
        spec_n = np.fft.rfft(raw_n)
        freqs_n = np.fft.rfftfreq(ln, d=1.0 / sample_rate)
        # Broadband vocal-tract cough resonance (400-3400 Hz)
        tract_filt = (
            1.0 / np.sqrt(1.0 + ((freqs_n - 850.0) / 580.0) ** 2)
            + 0.80 / np.sqrt(1.0 + ((freqs_n - 2150.0) / 760.0) ** 2)
        )
        tract_filt[0] = 0.0
        burst_turb = np.fft.irfft(spec_n * tract_filt, n=ln)
        burst_turb /= float(np.std(burst_turb)) + 1e-12
        # Initial glottal impulse thump (14 ms)
        thump = np.exp(-te / 0.014) * np.sin(2.0 * math.pi * 240.0 * te)
        amp_scale = 1.00 if idx_c < 2 else 0.94
        raw_ev = amp_scale * (
            env_spike * (0.48 * burst_turb + 0.72 * thump)
            + 0.095 * env_tail * burst_turb
        )
        cough[s0:s1] += 1.05 * np.tanh(raw_ev / 1.05)

    # 2. Expiratory wheeze: continuous ~450 Hz monophonic airway oscillation over gentle turbulent airflow
    # Physically calibrated below peak explosive cough level so shared-gain RMS gap stays <= 7 dB
    wheeze = 0.0008 * rng.standard_normal(n_samples)
    w0, w1 = int(round(0.16 * sample_rate)), int(round(2.40 * sample_rate))
    nw = w1 - w0
    tw = np.arange(nw, dtype=np.float64) / sample_rate
    u_w = np.linspace(0.0, 1.0, nw, dtype=np.float64)
    env_w = (np.sin(math.pi * u_w) ** 0.70) * (0.88 + 0.12 * np.sin(2.0 * math.pi * 0.85 * tw))

    # Dominant ~450 Hz monophonic wheeze with gentle expiratory glide + soft 2nd harmonic
    f_w1 = 450.0 + 22.0 * np.sin(math.pi * u_w)
    ph1 = 2.0 * math.pi * np.cumsum(f_w1) / sample_rate
    tonal_wheeze = 0.25 * np.sin(ph1) + 0.055 * np.sin(2.0 * ph1 + 0.35)

    # Soft bandpass turbulent breath backdrop
    breath_raw = rng.standard_normal(nw)
    sp_b = np.fft.rfft(breath_raw)
    fr_b = np.fft.rfftfreq(nw, d=1.0 / sample_rate)
    bp_b = np.exp(-0.5 * ((fr_b - 900.0) / 550.0) ** 2)
    breath = np.fft.irfft(sp_b * bp_b, n=nw)
    breath /= float(np.max(np.abs(breath))) + 1e-12
    wheeze[w0:w1] += env_w * (tonal_wheeze + 0.022 * breath)

    return cough, wheeze


def synthesize_birdsong_and_aliased_pair(
    n_samples: int = N_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Real wild nightingale near-field recording (bio_birdsong_real.wav, >85% energy >4 kHz)
    vs naive 8 kHz Nyquist-aliased foldover without anti-aliasing filter.
    """
    # Slice [1.44, 4.00] s contains high-frequency wild nightingale trills (~90% energy >= 4 kHz)
    clean_bird = _load_real_wav("bio_birdsong_real.wav", n_samples, start_s=1.44, peak_target=0.85)

    # Naive 8 kHz capture without anti-aliasing filter: subsample every 2nd sample (f_s = 8 kHz, Nyquist = 4 kHz)
    # and reconstruct back to 16 kHz via ideal 3.95 kHz LPF (keeps the folded [0, 4 kHz] aliased image!)
    decim = clean_bird[::2]
    up = np.zeros(n_samples, dtype=np.float64)
    up[::2] = 2.0 * decim
    spec_u = np.fft.rfft(up)
    freqs_u = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    spec_u[freqs_u > 3950.0] = 0.0
    aliased_bird = np.fft.irfft(spec_u, n=n_samples)

    return clean_bird, aliased_bird


def _encode_pcm16_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _signal_stats(sig: np.ndarray) -> tuple[float, float]:
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    peak = float(np.max(np.abs(sig))) + 1e-12
    return round(20.0 * math.log10(rms), 3), round(20.0 * math.log10(peak), 3)


def _highband_energy_ratio(sig: np.ndarray, cutoff_hz: float = 4000.0, sample_rate: int = SAMPLE_RATE) -> float:
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size))) ** 2
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / sample_rate)
    return float(np.sum(spec[freqs >= cutoff_hz]) / (np.sum(spec) + 1e-18))


def synthesize_all_ch19_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 10 deterministic Chapter 19 WAVs + MANIFEST dict using real recordings."""
    # Group A: Mandarin 4-tone clean vs coarse semantic quantization f_0 collapse (real zh_four_tones.wav)
    tonal_clean, tonal_collapsed = _build_real_mandarin_4tones_pair(N_SAMPLES, SAMPLE_RATE)
    group_a_raw = {
        "ch19_mandarin_4tones_clean.wav": tonal_clean,
        "ch19_mandarin_4tones_collapsed.wav": tonal_collapsed,
    }
    gain_a = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_a_raw.values()), 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    # Group B: Accessibility — Stuttering block/prolongation vs Dysarthric slurred formants (real speech)
    stutter_sig, dys_sig = synthesize_stutter_and_dysarthric_pair(N_SAMPLES, SAMPLE_RATE)
    group_b_raw = {
        "ch19_stutter_block_prolong.wav": stutter_sig,
        "ch19_dysarthric_slurred.wav": dys_sig,
    }
    gain_b = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_b_raw.values()), 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    # Group C: Clinical respiratory mechanism demo (dry cough vs expiratory wheeze; non-clinical)
    cough_sig, wheeze_sig = synthesize_respiratory_cough_and_wheeze(N_SAMPLES, SAMPLE_RATE)
    group_c_raw = {
        "ch19_respiratory_dry_cough.wav": fade_edges(cough_sig, SAMPLE_RATE),
        "ch19_respiratory_wheeze.wav": fade_edges(wheeze_sig, SAMPLE_RATE),
    }
    gain_c = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_c_raw.values()), 1e-12), 6)
    group_c = {k: v * gain_c for k, v in group_c_raw.items()}

    # Group D: Real wild nightingale birdsong (bio_birdsong_real.wav) vs 8 kHz Nyquist-aliased foldover
    bird_clean, bird_aliased = synthesize_birdsong_and_aliased_pair(N_SAMPLES, SAMPLE_RATE)
    group_d_raw = {
        "ch19_birdsong_fm_chirp.wav": fade_edges(bird_clean, SAMPLE_RATE),
        "ch19_birdsong_aliased_8k.wav": fade_edges(bird_aliased, SAMPLE_RATE),
    }
    gain_d = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_d_raw.values()), 1e-12), 6)
    group_d = {k: v * gain_d for k, v in group_d_raw.items()}

    # Group E: Real CWRU SKF 6205 rotating bearing healthy (97.mat) vs BPFO outer-race fault (135.mat)
    bpfo = bearing_bpfo_hz(n_balls=9, shaft_hz=30.0, ball_diam_mm=8.2, pitch_diam_mm=40.0, contact_angle_deg=0.0)
    bear_healthy = _load_real_wav("ind_machine_healthy_real.wav", N_SAMPLES, start_s=0.0, peak_target=0.72)
    bear_fault = _load_real_wav("ind_machine_fault_real.wav", N_SAMPLES, start_s=0.0, peak_target=0.82)
    group_e_raw = {
        "ch19_bearing_healthy.wav": fade_edges(bear_healthy, SAMPLE_RATE),
        "ch19_bearing_fault_bpfo.wav": fade_edges(bear_fault, SAMPLE_RATE),
    }
    gain_e = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_e_raw.values()), 1e-12), 6)
    group_e = {k: v * gain_e for k, v in group_e_raw.items()}

    # Compute acoustic diagnostics for MANIFEST
    cough_feat = respiratory_acoustic_features(group_c["ch19_respiratory_dry_cough.wav"], SAMPLE_RATE)
    wheeze_feat = respiratory_acoustic_features(group_c["ch19_respiratory_wheeze.wav"], SAMPLE_RATE)
    bird_hi_clean = round(_highband_energy_ratio(group_d["ch19_birdsong_fm_chirp.wav"], 4000.0, SAMPLE_RATE), 4)
    bird_hi_alias = round(_highband_energy_ratio(group_d["ch19_birdsong_aliased_8k.wav"], 4000.0, SAMPLE_RATE), 4)
    bear_h_probe = envelope_spectrum_bpfo_probe(group_e["ch19_bearing_healthy.wav"], SAMPLE_RATE, bpfo)
    bear_f_probe = envelope_spectrum_bpfo_probe(group_e["ch19_bearing_fault_bpfo.wav"], SAMPLE_RATE, bpfo)

    all_signals = {**group_a, **group_b, **group_c, **group_d, **group_e}
    meta_desc = {
        "ch19_mandarin_4tones_clean.wav": (
            "tonal_f0_collapse",
            gain_a,
            "16 kHz Mandarin /ma/ 4-tone clean quartet derived from real zh_four_tones.wav vocal tract (T1 55, T2 35, T3 214, T4 51)",
        ),
        "ch19_mandarin_4tones_collapsed.wav": (
            "tonal_f0_collapse",
            gain_a,
            "Same real zh_four_tones.wav vocal tract flattened to constant f0=192 Hz by coarse semantic quantization (tone collapse)",
        ),
        "ch19_stutter_block_prolong.wav": (
            "accessibility_atypical",
            gain_b,
            "Stuttered real speech (zh_male_clean.wav): 0.40 s onset + 1.25 s silent glottal block + 0.80 s prolongation",
        ),
        "ch19_dysarthric_slurred.wav": (
            "accessibility_atypical",
            gain_b,
            "Dysarthric-degraded real speech (en_calm_slow.wav): 1.55x slowed rate, centralized schwa-biased formants, subtle tremor",
        ),
        "ch19_respiratory_dry_cough.wav": (
            "clinical_respiratory",
            gain_c,
            "Dry cough acoustic mechanism demo (3 staccato explosive broadband bursts at 0.14, 0.90, 1.66 s; non-clinical)",
        ),
        "ch19_respiratory_wheeze.wav": (
            "clinical_respiratory",
            gain_c,
            "Expiratory wheeze acoustic mechanism demo (continuous ~450 Hz monophonic airway oscillation, whole-clip RMS gap; non-clinical)",
        ),
        "ch19_birdsong_fm_chirp.wav": (
            "bioacoustic_highfreq",
            gain_d,
            "16 kHz real wild nightingale near-field recording (bio_birdsong_real.wav) with >85% energy above 4 kHz",
        ),
        "ch19_birdsong_aliased_8k.wav": (
            "bioacoustic_highfreq",
            gain_d,
            "Same real wild nightingale recording decimated to 8 kHz without anti-aliasing filter (4.0-8.0 kHz folded below 4 kHz)",
        ),
        "ch19_bearing_healthy.wav": (
            "industrial_bearing",
            gain_e,
            "Real CWRU SKF 6205 healthy rotating bearing acoustic vibration (ind_machine_healthy_real.wav / 97.mat)",
        ),
        "ch19_bearing_fault_bpfo.wav": (
            "industrial_bearing",
            gain_e,
            "Real CWRU SKF 6205 outer-race BPFO fault bearing vibration (ind_machine_fault_real.wav / 135.mat, ~107.3 Hz BPFO)",
        ),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        sig = all_signals[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        group_name, gain_val, desc = meta_desc[fname]
        entry: dict = {
            "filename": fname,
            "group": group_name,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": gain_val,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": desc,
        }
        if fname == "ch19_stutter_block_prolong.wav":
            blk = sig[int(0.50 * SAMPLE_RATE) : int(1.68 * SAMPLE_RATE)]
            blk_rms, _ = _signal_stats(blk)
            entry["silent_block_window_s"] = [0.46, 1.71]
            entry["silent_block_duration_s"] = 1.25
            entry["silent_block_rms_dbfs"] = blk_rms
        elif fname == "ch19_respiratory_dry_cough.wav":
            entry["cough_burst_times_s"] = [0.14, 0.90, 1.66]
            entry["excess_kurtosis"] = round(cough_feat["excess_kurtosis"], 3)
            entry["spectral_flatness"] = round(cough_feat["spectral_flatness"], 4)
        elif fname == "ch19_respiratory_wheeze.wav":
            entry["wheeze_fundamental_hz"] = 450.0
            entry["excess_kurtosis"] = round(wheeze_feat["excess_kurtosis"], 3)
            entry["tonal_peak_to_median_db"] = round(wheeze_feat["tonal_peak_to_median_db"], 3)
        elif fname == "ch19_birdsong_fm_chirp.wav":
            entry["energy_above_4khz_ratio"] = bird_hi_clean
        elif fname == "ch19_birdsong_aliased_8k.wav":
            entry["energy_above_4khz_ratio"] = bird_hi_alias
        elif fname == "ch19_bearing_healthy.wav":
            entry["bpfo_1x_snr_db"] = round(bear_h_probe["bpfo_1x_snr_db"], 3)
            entry["excess_kurtosis"] = round(bear_h_probe["waveform_excess_kurtosis"], 3)
        elif fname == "ch19_bearing_fault_bpfo.wav":
            entry["bpfo_hz"] = round(bpfo, 3)
            entry["bpfo_1x_snr_db"] = round(bear_f_probe["bpfo_1x_snr_db"], 3)
            entry["excess_kurtosis"] = round(bear_f_probe["waveform_excess_kurtosis"], 3)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch19",
        "generator": "codes/chapters/ch19/examples/generate_ch19_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "tonal_f0_collapse": gain_a,
            "accessibility_atypical": gain_b,
            "clinical_respiratory": gain_c,
            "bioacoustic_highfreq": gain_d,
            "industrial_bearing": gain_e,
        },
        "physical_diagnostics": {
            "cough_excess_kurtosis": round(cough_feat["excess_kurtosis"], 3),
            "wheeze_excess_kurtosis": round(wheeze_feat["excess_kurtosis"], 3),
            "cough_spectral_flatness": round(cough_feat["spectral_flatness"], 4),
            "wheeze_tonal_peak_to_median_db": round(wheeze_feat["tonal_peak_to_median_db"], 3),
            "birdsong_clean_gt4khz_ratio": bird_hi_clean,
            "birdsong_aliased_gt4khz_ratio": bird_hi_alias,
            "bearing_bpfo_hz": round(bpfo, 3),
            "bearing_healthy_bpfo_snr_db": round(bear_h_probe["bpfo_1x_snr_db"], 3),
            "bearing_fault_bpfo_snr_db": round(bear_f_probe["bpfo_1x_snr_db"], 3),
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch18_assets = synthesize_all_ch19_assets


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wav-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def generate_audio(output_dir: Path = AUDIO_DIR) -> dict:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    wav_bytes_map, manifest = synthesize_all_ch19_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch19_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def _load_or_synthesize_manifest(output_dir: Path = AUDIO_DIR) -> dict:
    manifest_path = output_dir / MANIFEST_NAME
    if manifest_path.exists():
        return strict_json_loads(manifest_path.read_bytes())
    _, manifest = synthesize_all_ch19_assets()
    return manifest


def format_listening_guide(lang: str = "zh", output_dir: Path = AUDIO_DIR) -> str:
    """Return concise 3-sentence blind-listening guides for all 5 Chapter 20 (package ch19) audio groups."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    manifest = _load_or_synthesize_manifest(output_dir)
    by_name = {item["filename"]: item for item in manifest["files"]}
    gains = manifest["shared_group_gains"]
    pdiag = manifest["physical_diagnostics"]
    f_stut = by_name["ch19_stutter_block_prolong.wav"]
    f_cough = by_name["ch19_respiratory_dry_cough.wav"]
    f_wheeze = by_name["ch19_respiratory_wheeze.wav"]
    f_bird = by_name["ch19_birdsong_fm_chirp.wav"]
    f_alias = by_name["ch19_birdsong_aliased_8k.wav"]
    f_bh = by_name["ch19_bearing_healthy.wav"]
    f_bf = by_name["ch19_bearing_fault_bpfo.wav"]
    rms_gap_resp = abs(f_cough["rms_dbfs"] - f_wheeze["rms_dbfs"])
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 20 章盲听指南（组内共享导出增益，16 kHz 单声道，真实语音/夜莺/CWRU 轴承 + 呼吸机制探针）===",
                "",
                f"[组 A：普通话四声基频量化坍缩（共享增益 = {gains['tonal_f0_collapse']:.4f}，母源 zh_four_tones.wav）]",
                "  文件：ch19_mandarin_4tones_clean.wav -> ch19_mandarin_4tones_collapsed.wav",
                "  1. 先播放 ch19_mandarin_4tones_clean.wav 再播放 ch19_mandarin_4tones_collapsed.wav，跟踪 0.08、0.72、1.36 与 2.00 s 四个基于真实四声声道包络（zh_four_tones.wav）合成的 /ma/ 音节。",
                "  2. 辨听清晰的阴平/阳平/上声/去声（T1 55 / T2 35 / T3 214 / T4 51）音高曲线如何在坍缩片段中扁平化为四个完全相同的 192 Hz 机械单音。",
                "  3. 以英语为中心的语义 K-means 会丢弃声调基频变化，因此声调语言模型需要显式音高监督或残差 f0 码本（ToneUnit FSQ）。",
                "",
                f"[组 B：口吃静音卡顿 vs. 构音障碍共振峰含糊（共享增益 = {gains['accessibility_atypical']:.4f}，母源 zh_male_clean.wav + en_calm_slow.wav）]",
                "  文件：ch19_stutter_block_prolong.wav -> ch19_dysarthric_slurred.wav",
                f"  1. 播放 ch19_stutter_block_prolong.wav（基于真实普通话男声 zh_male_clean.wav），注意 0.46-1.71 s 长达 {f_stut['silent_block_duration_s']:.2f} s 的静音声门阻塞（静音段 RMS = {f_stut['silent_block_rms_dbfs']:.2f} dBFS）及 1.71 s 后的拖长擦音与颤音元音，再播放 ch19_dysarthric_slurred.wav（0.12-2.44 s，基于真实慢速英文 en_calm_slow.wav）。",
                "  2. 对比口吃片段中的紧绷停顿与擦音拖长，以及构音障碍片段中 1.55x 放慢、向央元音集中且带 5.2 Hz 轻微震颤的闷糊过渡。",
                "  3. 常规 600 ms VAD 截断会过早打断口吃阻塞，而集中化的元音空间会降低 ASR 可懂度，因此需要更有耐心的自适应轮次切换与异常语音适配。",
                "",
                f"[组 C：临床呼吸声机制演示 — 干咳 vs. 呼气相哮鸣音（共享增益 = {gains['clinical_respiratory']:.4f}，纯物理机理探针、非临床录音）]",
                "  文件：ch19_respiratory_dry_cough.wav -> ch19_respiratory_wheeze.wav",
                "  1. 在相同增益下先播放 ch19_respiratory_dry_cough.wav（0.14、0.90 与 1.66 s 三次爆发性干咳），再播放 ch19_respiratory_wheeze.wav（0.16-2.40 s 连续呼气相）。",
                f"  2. 对比干咳短促的宽带气流爆破（实测超额峭度 = {pdiag['cough_excess_kurtosis']:.3f}，频谱平坦度 = {pdiag['cough_spectral_flatness']:.4f}）与哮鸣音连续平滑的约 450 Hz 单音哨响（超额峭度 = {pdiag['wheeze_excess_kurtosis']:.3f}，窄带峰中值比 = {pdiag['wheeze_tonal_peak_to_median_db']:.3f} dB，整段 RMS 差 = {rms_gap_resp:.2f} dB <= 7 dB）。",
                "  3. 时域冲击性（峭度）与窄带频谱调性可清晰区分两类呼吸事件，但真实临床部署仍须排除麦克风与设备混杂。",
                "",
                f"[组 D：真实野生夜莺高频鸣唱 vs. 8 kHz 无抗混叠折返（共享增益 = {gains['bioacoustic_highfreq']:.4f}，母源 bio_birdsong_real.wav）]",
                "  文件：ch19_birdsong_fm_chirp.wav -> ch19_birdsong_aliased_8k.wav",
                "  1. 固定音量依次播放 ch19_birdsong_fm_chirp.wav（16 kHz 真实野生夜莺近场录音 bio_birdsong_real.wav，2.56 s）与 ch19_birdsong_aliased_8k.wav（同一段夜莺录音未经抗混叠滤波直接 8 kHz 抽取）。",
                f"  2. 原始录音中高亢清脆的夜莺高频颤音有 {100.0 * f_bird['energy_above_4khz_ratio']:.2f}% 的能量集中在 >= 4 kHz（整段单汉宁窗统计）；无抗混叠 8 kHz 抽取后 >= 4 kHz 能量占比降至 {100.0 * f_alias['energy_above_4khz_ratio']:.2f}%，原本 4-8 kHz 鸣叫全部不可逆地向下折返到 0-4 kHz，听感变得低沉畸变且音高走向反转。",
                "  3. 面向语音的 8-16 kHz 前端与粗粒度高频 Mel 滤波器会混叠或模糊生物声学叫声，因此需要宽带高分辨率频谱编码器（Perch 2.0）。",
                "",
                f"[组 E：真实 CWRU SKF 6205 工业旋转轴承 — 健康 vs. 外圈 BPFO 故障（共享增益 = {gains['industrial_bearing']:.4f}，母源 ind_machine_healthy_real.wav + ind_machine_fault_real.wav）]",
                "  文件：ch19_bearing_healthy.wav -> ch19_bearing_fault_bpfo.wav",
                "  1. 在完整的 2.56 s 稳态旋转窗口内先后播放 ch19_bearing_healthy.wav（CWRU 健康轴承 97.mat）与 ch19_bearing_fault_bpfo.wav（CWRU 外圈故障轴承 135.mat）。",
                f"  2. 对比健康轴承平稳的旋转振动底噪（超额峭度 = {f_bh['excess_kurtosis']:.3f}，BPFO 1x 包络 SNR = {pdiag['bearing_healthy_bpfo_snr_db']:.2f} dB）与故障轴承清晰的周期金属冲击调制（超额峭度 = {f_bf['excess_kurtosis']:.3f}，BPFO = {pdiag['bearing_bpfo_hz']:.3f} Hz，包络 1x SNR 跃升至 {pdiag['bearing_fault_bpfo_snr_db']:.2f} dB）。",
                "  3. 解调高频载波包络可在工厂噪声下准确提取运动学 BPFO 故障谱线，支撑工业声学异常检测（DCASE）。",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 20 Blind-Listening Guide (Shared Per-Group Gain, 16 kHz, Real Speech/Nightingale/CWRU Bearing + Respiratory Probes) ===",
            "",
            f"[Group A: Mandarin 4-Tone Pitch Quantization Collapse (shared gain = {gains['tonal_f0_collapse']:.4f}, source: zh_four_tones.wav)]",
            "  Files: ch19_mandarin_4tones_clean.wav -> ch19_mandarin_4tones_collapsed.wav",
            "  1. Play ch19_mandarin_4tones_clean.wav then ch19_mandarin_4tones_collapsed.wav, tracking the four /ma/ syllables at 0.08, 0.72, 1.36, and 2.00 s resynthesized from real vocal-tract envelopes (zh_four_tones.wav).",
            "  2. Notice how the clear level-rising-dipping-falling pitch contours (T1 55 / T2 35 / T3 214 / T4 51) flatten into four identical robotic 192 Hz syllables in the collapsed clip.",
            "  3. English-centric semantic K-means discards lexical f0 variation, which is why tonal speech models require explicit pitch supervision or residual f0 codebooks (ToneUnit FSQ).",
            "",
            f"[Group B: Stuttering Silent Block vs. Dysarthric Formant Slurring (shared gain = {gains['accessibility_atypical']:.4f}, sources: zh_male_clean.wav + en_calm_slow.wav)]",
            "  Files: ch19_stutter_block_prolong.wav -> ch19_dysarthric_slurred.wav",
            f"  1. Play ch19_stutter_block_prolong.wav (derived from real Mandarin speech zh_male_clean.wav) and notice the {f_stut['silent_block_duration_s']:.2f} s silent glottal block across 0.46-1.71 s (block RMS = {f_stut['silent_block_rms_dbfs']:.2f} dBFS) before prolonged frication and stretched voiced vowel at 1.71 s, then play ch19_dysarthric_slurred.wav (0.12-2.44 s, from en_calm_slow.wav).",
            "  2. Listen for the tense mid-word silence and fricative stretch in the stutter clip versus the 1.55x slowed, muffled, centralized vowel transitions with subtle 5.2 Hz tremor in the dysarthric clip.",
            "  3. Standard 600 ms VAD cutoffs prematurely interrupt stuttering blocks while centralized vowel spaces shrink ASR intelligibility, motivating patient adaptive turn-taking and disordered-speech adaptation.",
            "",
            f"[Group C: Clinical Respiratory Dry Cough vs. Expiratory Wheeze (shared gain = {gains['clinical_respiratory']:.4f}, Non-Clinical Mechanism Probe)]",
            "  Files: ch19_respiratory_dry_cough.wav -> ch19_respiratory_wheeze.wav",
            "  1. Play ch19_respiratory_dry_cough.wav (three explosive bursts at 0.14, 0.90, and 1.66 s) then ch19_respiratory_wheeze.wav (continuous breath across 0.16-2.40 s) at identical gain.",
            f"  2. Contrast the sharp broadband dry-cough blasts (excess kurtosis = {pdiag['cough_excess_kurtosis']:.3f}, spectral flatness = {pdiag['cough_spectral_flatness']:.4f}) against the continuous ~450 Hz whistling wheeze (excess kurtosis = {pdiag['wheeze_excess_kurtosis']:.3f}, peak-to-median = {pdiag['wheeze_tonal_peak_to_median_db']:.3f} dB, whole-clip RMS gap = {rms_gap_resp:.2f} dB <= 7 dB).",
            "  3. Time-domain impulsiveness (kurtosis) and narrowband spectral tonality separate respiratory events cleanly, yet real clinical deployment must de-confound microphone/device shortcuts.",
            "",
            f"[Group D: Real Wild Nightingale Birdsong vs. 8 kHz Nyquist Aliasing (shared gain = {gains['bioacoustic_highfreq']:.4f}, source: bio_birdsong_real.wav)]",
            "  Files: ch19_birdsong_fm_chirp.wav -> ch19_birdsong_aliased_8k.wav",
            "  1. Play ch19_birdsong_fm_chirp.wav (16 kHz real wild nightingale near-field recording bio_birdsong_real.wav, 2.56 s) then ch19_birdsong_aliased_8k.wav (same recording decimated to 8 kHz without an anti-aliasing filter).",
            f"  2. In the 16 kHz recording, {100.0 * f_bird['energy_above_4khz_ratio']:.2f}% of spectral energy sits at >= 4 kHz (single clip-wide Hann window); naive 8 kHz decimation drives >= 4 kHz share to {100.0 * f_alias['energy_above_4khz_ratio']:.2f}%, folding 4-8 kHz trills irreversibly below 4 kHz into lower, pitch-inverted artifacts.",
            "  3. Speech-centric 8-16 kHz front-ends and coarse high-frequency Mel bins alias or smear bioacoustic calls, motivating wideband high-resolution spectral encoders (Perch 2.0).",
            "",
            f"[Group E: Real CWRU SKF 6205 Industrial Bearing Healthy vs. Outer-Race BPFO Fault (shared gain = {gains['industrial_bearing']:.4f}, sources: ind_machine_healthy_real.wav + ind_machine_fault_real.wav)]",
            "  Files: ch19_bearing_healthy.wav -> ch19_bearing_fault_bpfo.wav",
            "  1. Play ch19_bearing_healthy.wav (CWRU healthy bearing 97.mat) then ch19_bearing_fault_bpfo.wav (CWRU outer-race fault 135.mat) across the full 2.56 s steady-state rotation window.",
            f"  2. Contrast the steady healthy vibration floor (excess kurtosis = {f_bh['excess_kurtosis']:.3f}, BPFO 1x envelope SNR = {pdiag['bearing_healthy_bpfo_snr_db']:.2f} dB) against the periodic metallic fault modulation (excess kurtosis = {f_bf['excess_kurtosis']:.3f}, BPFO = {pdiag['bearing_bpfo_hz']:.3f} Hz, 1x envelope SNR jumping to {pdiag['bearing_fault_bpfo_snr_db']:.2f} dB).",
            "  3. Demodulating the high-frequency carrier envelope reveals the exact kinematic BPFO fault line even under factory noise, powering industrial acoustic anomaly detection (DCASE).",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print concise 3-sentence blind-listening instructions")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (zh or en)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide(args.lang, output_dir=args.output_dir))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch19 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    diag = manifest["physical_diagnostics"]
    print(
        f"  Cough kurt={diag['cough_excess_kurtosis']:.2f} vs Wheeze tonal={diag['wheeze_tonal_peak_to_median_db']:.2f} dB"
        f" | Bird >4kHz: clean={diag['birdsong_clean_gt4khz_ratio']:.3f} vs aliased={diag['birdsong_aliased_gt4khz_ratio']:.3f}"
        f" | Bearing BPFO SNR: healthy={diag['bearing_healthy_bpfo_snr_db']:.2f} vs fault={diag['bearing_fault_bpfo_snr_db']:.2f} dB"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<36} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
