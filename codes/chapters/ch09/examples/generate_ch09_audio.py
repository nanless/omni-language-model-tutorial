"""Generate 4 deterministic Chapter 9 audio demonstrations + MANIFEST.json (zero GPU).

Group A (emilia_s1_s6_cleaning, shared export gain):
    - ch09_wild_noisy_bgm_clipped.wav   : Real Mandarin female speech mixed with real cafe babble, piano bed, 60 Hz hum, and hard digital clipping; background continues after speech (3.20 s).
    - ch09_emilia_cleaned_speech.wav    : Clean real Mandarin female speech reference prepared before interference and clipping (1.92 s).

Group B (recursive_model_collapse, shared export gain):
    - ch09_collapse_gen0_natural_prosody.wav : Real expressive English speech with full natural bandwidth and dynamic prosody (2.56 s).
    - ch09_collapse_gen8_monotone.wav        : Multi-generation recursive low-pass, spectral smearing, and dynamic-flattening degradation of the same real speech (2.56 s).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio
    .venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --check
    .venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --guide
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

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)

SAMPLE_RATE = 16000
SEED = 2026101

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
REAL_VOICE_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch09_wild_noisy_bgm_clipped.wav",
    "ch09_emilia_cleaned_speech.wav",
    "ch09_collapse_gen0_natural_prosody.wav",
    "ch09_collapse_gen8_monotone.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _load_real_wav(name: str) -> np.ndarray:
    """Load a mono 16 kHz 16-bit PCM WAV from assets/audio/real_voice/downloaded/."""
    path = REAL_VOICE_DIR / name
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Unexpected real WAV format for {name}")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0


def _fade_edges(sig: np.ndarray, fade_samples: int = 240) -> np.ndarray:
    out = sig.copy()
    f = min(fade_samples, out.size // 4)
    if f > 1:
        ramp = 0.5 - 0.5 * np.cos(math.pi * np.arange(f, dtype=np.float64) / f)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def _estimate_f0_track_hz(sig: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Simple autocorrelation pitch tracker on voiced frames for diagnostic reporting."""
    frame_len = int(round(0.032 * sample_rate))
    hop = int(round(0.010 * sample_rate))
    min_lag = int(sample_rate / 290.0)
    max_lag = int(sample_rate / 95.0)
    f0s: list[float] = []
    global_rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    win = np.hanning(frame_len)
    for start in range(0, sig.size - frame_len, hop):
        seg = sig[start : start + frame_len]
        if float(np.sqrt(np.mean(seg ** 2))) < 0.30 * global_rms:
            continue
        seg_w = (seg - float(np.mean(seg))) * win
        ac = np.correlate(seg_w, seg_w, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-12:
            continue
        search = ac[min_lag : max_lag + 1]
        best_rel = int(np.argmax(search))
        if search[best_rel] >= 0.45 * ac[0]:
            f0s.append(sample_rate / float(min_lag + best_rel))
    return np.asarray(f0s, dtype=np.float64) if f0s else np.array([164.0], dtype=np.float64)


def _synthesize_emilia_cleaning_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Construct wild clipped noisy mixture and clean real reference from real Mandarin female speech."""
    rng = np.random.default_rng(SEED + 1)

    # 1. Clean 1.92 s real Mandarin female speech reference
    n_clean = int(round(1.92 * sample_rate))  # 30720
    zf = _load_real_wav("zh_female_clean.wav")
    s_src = int(round(0.15 * sample_rate))
    clean_vocal = zf[s_src : s_src + n_clean].copy()
    clean_vocal -= float(np.mean(clean_vocal))
    clean_vocal = _fade_edges(clean_vocal, fade_samples=240)
    clean_vocal = clean_vocal / (float(np.max(np.abs(clean_vocal))) + 1e-12) * 0.58
    clean_out = _fade_edges(clean_vocal + 0.0005 * rng.standard_normal(n_clean), fade_samples=160)

    # 2. Wild 3.20 s recording: speech embedded at [0.26, 2.18] s + real cafe babble + piano bed + hum + clipping
    n_wild = int(round(3.20 * sample_rate))  # 51200
    t_w = np.arange(n_wild, dtype=np.float64) / sample_rate
    wild_speech_bed = np.zeros(n_wild, dtype=np.float64)
    lead_samples = int(round(0.26 * sample_rate))
    wild_speech_bed[lead_samples : lead_samples + n_clean] = clean_vocal * 1.45

    # Real cafe babble across the entire 3.20 s clip (continues through trailing 1.02 s dead air)
    babble = _load_real_wav("env_cafe_babble_real.wav")[:n_wild].copy()
    babble -= float(np.mean(babble))
    babble *= 0.14 / (float(np.sqrt(np.mean(babble ** 2))) + 1e-12)

    # Real piano BGM bed across the full 3.20 s clip
    piano_bgm = _load_real_wav("music_harmonic_real.wav")[:n_wild].copy()
    piano_bgm -= float(np.mean(piano_bgm))
    piano_bgm *= 0.085 / (float(np.sqrt(np.mean(piano_bgm ** 2))) + 1e-12)

    # 60 Hz AC mains hum + harmonics
    hum = (
        0.055 * np.sin(2.0 * math.pi * 60.0 * t_w)
        + 0.035 * np.sin(2.0 * math.pi * 120.0 * t_w + 0.6)
        + 0.025 * np.sin(2.0 * math.pi * 180.0 * t_w + 1.1)
    )

    interference = babble + piano_bgm + hum
    wild_pre_clip = wild_speech_bed + interference

    # Real hard digital ADC clipping at +/- 0.58
    clip_thresh = 0.58
    wild_clipped = np.clip(wild_pre_clip, -clip_thresh, clip_thresh)
    clipped_ratio = float(np.mean(np.abs(wild_pre_clip) >= clip_thresh))

    act_s0 = lead_samples + int(round(0.05 * sample_rate))
    act_s1 = lead_samples + n_clean - int(round(0.05 * sample_rate))
    p_sp = float(np.mean(wild_speech_bed[act_s0:act_s1] ** 2)) + 1e-12
    p_int = float(np.mean(interference[act_s0:act_s1] ** 2)) + 1e-12
    wild_snr_db = 10.0 * math.log10(p_sp / p_int)

    p_clean_sp = float(np.mean(clean_vocal[int(0.05 * sample_rate) : -int(0.05 * sample_rate)] ** 2)) + 1e-12
    p_clean_floor = float(np.mean((clean_out - clean_vocal) ** 2)) + 1e-12
    clean_snr_db = 10.0 * math.log10(p_clean_sp / p_clean_floor)

    wild_clipped = _fade_edges(wild_clipped, fade_samples=240)

    diag = {
        "wild_speech_to_bgm_snr_db": round(wild_snr_db, 2),
        "cleaned_speech_snr_db": round(clean_snr_db, 2),
        "wild_clipped_sample_ratio": round(clipped_ratio, 4),
        "wild_trailing_dead_air_s": 1.02,
        "duration_trimmed_s": round((n_wild - n_clean) / sample_rate, 2),
    }
    return wild_clipped, clean_out, diag


def _recursive_collapse_degrade(sig: np.ndarray, sample_rate: int = SAMPLE_RATE, generations: int = 8) -> np.ndarray:
    """Apply multi-generation recursive spectral rolloff, temporal smearing, and dynamic flattening."""
    x = sig.copy()
    n = x.size
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    # 8 recursive generations of lossy codec bandwidth erosion + dynamic-range compression
    for gen in range(generations):
        # Progressive low-pass & high-pass narrowing per generation
        cutoff = 4200.0 * (0.91 ** gen)
        sp = np.fft.rfft(x)
        lpf = 1.0 / np.sqrt(1.0 + (freqs / cutoff) ** 4)
        hpf = 1.0 / np.sqrt(1.0 + (150.0 / np.maximum(freqs, 1.0)) ** 4)
        # Gentle resonant spectral tilt toward neutral mid-band (~900 Hz)
        mid_tilt = 0.78 + 0.22 * np.exp(-0.5 * ((freqs - 950.0) / 650.0) ** 2)
        x = np.fft.irfft(sp * lpf * hpf * mid_tilt, n=n)

        # Dynamic-range compression (syllable energy flattening toward mean envelope)
        win_n = int(round(0.040 * sample_rate))
        kern = np.ones(win_n, dtype=np.float64) / win_n
        env = np.sqrt(np.convolve(x * x, kern, mode="same") + 1e-6)
        target_env = float(np.mean(env))
        # Blend envelope toward flat average on active speech regions
        gate = np.clip((env - 0.015) / 0.03, 0.0, 1.0)
        gain_comp = 1.0 + gate * ((target_env / (env + 0.025)) ** 0.22 - 1.0)
        x *= gain_comp

    # STFT temporal magnitude smearing (blurs prosodic pitch/consonant contrast across 9 frames)
    n_fft = 512
    hop = 128
    win = np.hanning(n_fft)
    pad = n_fft
    xp = np.pad(x, (pad, pad), mode="constant")
    n_frames = 1 + (xp.size - n_fft) // hop
    frames = np.stack([xp[i * hop : i * hop + n_fft] * win for i in range(n_frames)], axis=1)
    spec = np.fft.rfft(frames, axis=0)
    mag = np.abs(spec)
    phase = np.angle(spec)

    # 9-frame temporal moving average on magnitude (smears transitions & flattens harmonic peaks)
    sm_k = 9
    p_mag = np.pad(mag, ((0, 0), (sm_k // 2, sm_k // 2)), mode="edge")
    mag_sm = sum(p_mag[:, i : i + n_frames] for i in range(sm_k)) / float(sm_k)
    # 5-bin frequency smoothing (collapses sharp harmonic f0 resolution toward flat formant buzz)
    f_k = 5
    pf_mag = np.pad(mag_sm, ((f_k // 2, f_k // 2), (0, 0)), mode="edge")
    mag_flat = 0.45 * mag_sm + 0.55 * (sum(pf_mag[i : i + mag.shape[0], :] for i in range(f_k)) / float(f_k))

    # Blend 50% flat monotone 164 Hz harmonic phase excitation to collapse pitch variance
    t_p = np.arange(xp.size, dtype=np.float64) / sample_rate
    mono_exc = np.zeros_like(xp)
    for h in range(1, 18):
        mono_exc += (1.0 / (h ** 0.85)) * np.sin(2.0 * math.pi * h * 164.0 * t_p)
    mono_frames = np.stack([mono_exc[i * hop : i * hop + n_fft] * win for i in range(n_frames)], axis=1)
    sp_mono = np.fft.rfft(mono_frames, axis=0)
    mono_norm = np.abs(sp_mono) / (np.mean(np.abs(sp_mono), axis=0, keepdims=True) + 1e-8)
    comb_spec = 0.50 * (mag_flat * np.exp(1j * phase)) + 0.50 * (mag_flat * mono_norm * np.exp(1j * np.angle(sp_mono)))

    rec_frames = np.fft.irfft(comb_spec, n=n_fft, axis=0) * win[:, None]
    out_p = np.zeros_like(xp)
    wsum = np.zeros_like(xp)
    for i in range(n_frames):
        s0 = i * hop
        out_p[s0 : s0 + n_fft] += rec_frames[:, i]
        wsum[s0 : s0 + n_fft] += win ** 2
    out = out_p[pad : pad + n] / np.maximum(wsum[pad : pad + n], 1e-8)

    # Final crisp 2.2 kHz rolloff so Gen-8 high-frequency consonant contrast drops sharply
    sp_f = np.fft.rfft(out)
    lpf_f = 1.0 / np.sqrt(1.0 + (freqs / 2150.0) ** 6)
    out = np.fft.irfft(sp_f * lpf_f, n=n)
    return _fade_edges(out, fade_samples=240)


def _synthesize_model_collapse_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build Gen-0 natural real expressive speech vs. Gen-8 recursively degraded monotone speech."""
    n_samples = int(round(2.56 * sample_rate))  # 40960
    src = _load_real_wav("en_expressive_fast.wav")
    s0 = int(round(0.10 * sample_rate))
    gen0 = src[s0 : s0 + n_samples].copy()
    gen0 -= float(np.mean(gen0))
    gen0 = _fade_edges(gen0, fade_samples=240)
    gen0 /= float(np.max(np.abs(gen0))) + 1e-12
    gen0 *= 0.78

    gen8 = _recursive_collapse_degrade(gen0, sample_rate=sample_rate, generations=8)

    # Match RMS closely so perceptual difference is pure prosody/clarity collapse, not volume
    rms0 = float(np.sqrt(np.mean(gen0 ** 2))) + 1e-12
    rms8 = float(np.sqrt(np.mean(gen8 ** 2))) + 1e-12
    gen8 *= (rms0 / rms8) * 0.96

    f0_0 = _estimate_f0_track_hz(gen0, sample_rate)
    f0_8 = _estimate_f0_track_hz(gen8, sample_rate)
    f0_std_0 = float(np.std(f0_0))
    f0_std_8 = float(np.std(f0_8))
    var_collapse_pct = max(0.0, 100.0 * (1.0 - (f0_std_8 ** 2) / (f0_std_0 ** 2 + 1e-12)))

    def _hf_ratio(x: np.ndarray, cutoff: float = 3000.0) -> float:
        sp = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        fr = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
        return float(np.sum(sp[fr >= cutoff]) / (np.sum(sp) + 1e-18))

    hf0 = _hf_ratio(gen0, 3000.0)
    hf8 = _hf_ratio(gen8, 3000.0)
    hf_drop_pct = 100.0 * (1.0 - hf8 / (hf0 + 1e-12))

    diag = {
        "gen0_f0_std_hz": round(f0_std_0, 2),
        "gen8_f0_std_hz": round(f0_std_8, 2),
        "f0_variance_collapse_pct": round(var_collapse_pct, 2),
        "gen0_hf_gt3khz_ratio": round(hf0, 4),
        "gen8_hf_gt3khz_ratio": round(hf8, 4),
        "hf_consonant_contrast_drop_pct": round(hf_drop_pct, 2),
    }
    return gen0, gen8, diag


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


def synthesize_all_ch09_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 4 deterministic Chapter 9 WAVs + MANIFEST dict in memory."""
    wild_raw, cleaned_raw, diag_a = _synthesize_emilia_cleaning_pair(SAMPLE_RATE)
    group_a_raw = {
        "ch09_wild_noisy_bgm_clipped.wav": wild_raw,
        "ch09_emilia_cleaned_speech.wav": cleaned_raw,
    }
    gain_a = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_a_raw.values()), 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    gen0_raw, gen8_raw, diag_b = _synthesize_model_collapse_pair(SAMPLE_RATE)
    group_b_raw = {
        "ch09_collapse_gen0_natural_prosody.wav": gen0_raw,
        "ch09_collapse_gen8_monotone.wav": gen8_raw,
    }
    gain_b = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_b_raw.values()), 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch09_wild_noisy_bgm_clipped.wav": (
            "emilia_s1_s6_cleaning",
            gain_a,
            "Real Mandarin female speech mixed with real cafe babble, piano bed, and 60 Hz hum, then hard-clipped. The final 1.02 s contains background only.",
        ),
        "ch09_emilia_cleaned_speech.wav": (
            "emilia_s1_s6_cleaning",
            gain_a,
            "Clean real Mandarin female speech reference before interference and clipping (1.92 s trimmed speech window).",
        ),
        "ch09_collapse_gen0_natural_prosody.wav": (
            "recursive_model_collapse",
            gain_b,
            "Real expressive English speech (Gen-0 baseline) preserving full wideband consonants and dynamic prosody.",
        ),
        "ch09_collapse_gen8_monotone.wav": (
            "recursive_model_collapse",
            gain_b,
            "Gen-8 recursive degradation of the same real speech via 8-pass low-pass rolloff, dynamic compression, and STFT spectro-temporal smearing.",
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
        if fname == "ch09_wild_noisy_bgm_clipped.wav":
            entry["speech_to_bgm_snr_db"] = diag_a["wild_speech_to_bgm_snr_db"]
            entry["clipped_sample_ratio"] = diag_a["wild_clipped_sample_ratio"]
            entry["trailing_dead_air_window_s"] = [2.18, 3.20]
        elif fname == "ch09_emilia_cleaned_speech.wav":
            entry["cleaned_speech_snr_db"] = diag_a["cleaned_speech_snr_db"]
            entry["duration_trimmed_s"] = diag_a["duration_trimmed_s"]
        elif fname == "ch09_collapse_gen0_natural_prosody.wav":
            entry["f0_std_hz"] = diag_b["gen0_f0_std_hz"]
            entry["hf_gt3khz_ratio"] = diag_b["gen0_hf_gt3khz_ratio"]
        elif fname == "ch09_collapse_gen8_monotone.wav":
            entry["f0_std_hz"] = diag_b["gen8_f0_std_hz"]
            entry["hf_gt3khz_ratio"] = diag_b["gen8_hf_gt3khz_ratio"]
            entry["f0_variance_collapse_pct"] = diag_b["f0_variance_collapse_pct"]
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch09",
        "generator": "codes/chapters/ch09/examples/generate_ch09_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "emilia_s1_s6_cleaning": gain_a,
            "recursive_model_collapse": gain_b,
        },
        "physical_diagnostics": {**diag_a, **diag_b},
        "files": files_meta,
    }
    return wav_bytes_map, manifest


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
    wav_bytes_map, manifest = synthesize_all_ch09_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch09_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return a three-step listening guide for each real-audio comparison."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 11 Listening Guide (16 kHz, shared gain per pair, Real Recorded Masters) | Lower volume first ===",
                "",
                "[Pair A: Wild Clipped Cafe Mixture vs. Clean Real Speech Reference]",
                "  Files: ch09_wild_noisy_bgm_clipped.wav -> ch09_emilia_cleaned_speech.wav",
                "  1. Play the 3.20 s wild mixture at low volume: hear real Mandarin female speech (0.26-2.18 s) fighting real cafe crowd babble, piano bed, 60 Hz hum, and harsh digital clipping, followed by 1.02 s of trailing background noise.",
                "  2. Play the 1.92 s clean reference at the same volume and compare consonant clarity and quiet room floor against the clipped mixture.",
                "  3. Both tracks originate from the same real speech master; the pair illustrates what Emilia S1-S6 cleaning must remove rather than benchmarking an external denoiser.",
                "",
                "[Pair B: Gen-0 Expressive Real Speech vs. Gen-8 Recursive Collapse Degradation]",
                "  Files: ch09_collapse_gen0_natural_prosody.wav -> ch09_collapse_gen8_monotone.wav",
                "  1. In Gen-0, listen to the lively pitch dynamics, crisp high-frequency consonants, and natural energy contrast of real expressive speech.",
                "  2. In Gen-8, listen to how 8-pass recursive bandwidth erosion, dynamic flattening, and STFT smearing collapse the same utterance into muffled, flattened delivery.",
                "  3. This acoustic demonstration accompanies the recursive variance-collapse recurrence in Figure 156.",
            ]
        )
    return "\n".join(
        [
            "=== 第 11 章盲听指南（16 kHz，每对共享增益，真实录音母源）| 请先调低播放音量 ===",
            "",
            "[Pair A：野生带噪削波混合与洁净真实人声参考]",
            "  文件：ch09_wild_noisy_bgm_clipped.wav -> ch09_emilia_cleaned_speech.wav",
            "  1. 低音量播放 3.20 s 野生混合音频，聆听 0.26-2.18 s 内的真实中文女声如何被真实餐厅人群噪、钢琴底噪、交流声与硬削波污染，并在语音结束后残留 1.02 s 纯噪尾部。",
            "  2. 保持同一音量播放 1.92 s 洁净参考音频，对比清晰的辅音起音与干净底噪。",
            "  3. 两条音轨来自同一真实人声母源，用于直观展示 Emilia S1-S6 清洗要剔除的污染类型，而非实测外部降噪模型。",
            "",
            "[Pair B：Gen-0 自然生动人声与 Gen-8 递归退化单调对比]",
            "  文件：ch09_collapse_gen0_natural_prosody.wav -> ch09_collapse_gen8_monotone.wav",
            "  1. 在 Gen-0 中感受真实生动人声的宽频辅音清晰度、自然重音对比与丰富韵律起伏。",
            "  2. 在 Gen-8 中聆听同一段人声经多代递归低通滤波、动态压平与 STFT 频谱涂抹后变得沉闷、扁平且缺乏表现力。",
            "  3. 该听感对比与图 156 的八代递归方差坍缩模型相互印证。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print the three-step listening guide for each pair")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide(lang=args.lang))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch09 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    diag = manifest["physical_diagnostics"]
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    print(
        f"  Wild SNR before clipping={diag['wild_speech_to_bgm_snr_db']:+.2f} dB (clip={diag['wild_clipped_sample_ratio']*100:.1f}%)"
        f" and clean ref={diag['cleaned_speech_snr_db']:+.2f} dB | Gen0->Gen8: f0 std {diag['gen0_f0_std_hz']:.1f}->{diag['gen8_f0_std_hz']:.1f} Hz"
        f" (HF drop {diag['hf_consonant_contrast_drop_pct']:.1f}%)"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<40} dur={item['duration_s']:.2f}s gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
