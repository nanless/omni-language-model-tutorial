"""Generate 4 deterministic Chapter 10 audio demonstrations + MANIFEST.json (zero GPU).

Group A (wer_reward_hacking_vs_kl_guardrail, shared export gain):
    - ch10_wer_reward_hacking_robotic.wav   : Real Mandarin female speech stretched into slow, flattened, robotic monotone segments with 240 ms mechanical pauses (3.20 s).
    - ch10_prosody_kl_guarded_natural.wav   : Clean natural real Mandarin female speech preserving fluid rhythm and expressive prosody (2.20 s).

Group B (grpo_high_temp_jitter_vs_gspo_smooth, shared export gain):
    - ch10_grpo_collapse_high_temp_jitter.wav : Real expressive English speech corrupted by 40 ms frame-level pitch/speed warble, amplitude flutter, and two 64 ms stutter-repeat windows (2.56 s).
    - ch10_gspo_aligned_smooth_speech.wav     : Clean smooth real expressive English speech control (2.56 s).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio
    .venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --check
    .venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --guide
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
SEED = 202611

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
REAL_VOICE_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch10_wer_reward_hacking_robotic.wav",
    "ch10_prosody_kl_guarded_natural.wav",
    "ch10_grpo_collapse_high_temp_jitter.wav",
    "ch10_gspo_aligned_smooth_speech.wav",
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


def _estimate_f0_track_hz(sig: np.ndarray, sample_rate: int = SAMPLE_RATE, hop_s: float = 0.040) -> np.ndarray:
    """Autocorrelation pitch tracker on voiced frames for diagnostic reporting."""
    frame_len = int(round(0.036 * sample_rate))
    hop = int(round(hop_s * sample_rate))
    min_lag = int(sample_rate / 380.0)
    max_lag = int(sample_rate / 75.0)
    f0s: list[float] = []
    global_rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    win = np.hanning(frame_len)
    for start in range(0, sig.size - frame_len, hop):
        seg = sig[start : start + frame_len]
        if float(np.sqrt(np.mean(seg ** 2))) < 0.22 * global_rms:
            continue
        seg_w = (seg - float(np.mean(seg))) * win
        ac = np.correlate(seg_w, seg_w, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-12:
            continue
        search = ac[min_lag : max_lag + 1]
        best_rel = int(np.argmax(search))
        if search[best_rel] >= 0.30 * ac[0]:
            f0s.append(sample_rate / float(min_lag + best_rel))
    return np.asarray(f0s, dtype=np.float64) if f0s else np.array([180.0], dtype=np.float64)


def _robotic_monotone_vocode(seg: np.ndarray, sample_rate: int = SAMPLE_RATE, f0_hz: float = 175.0) -> np.ndarray:
    """Flatten prosody of a real speech chunk into an over-articulated robotic monotone delivery."""
    n = seg.size
    n_fft = 512
    hop = 128
    win = np.hanning(n_fft)
    pad = n_fft
    xp = np.pad(seg, (pad, pad), mode="constant")
    n_frames = 1 + (xp.size - n_fft) // hop

    # Generate flat harmonic pulse-train excitation at constant f0_hz
    t = np.arange(xp.size, dtype=np.float64) / sample_rate
    carrier = np.zeros_like(xp)
    for h in range(1, 24):
        carrier += (1.0 / (h ** 0.75)) * np.sin(2.0 * math.pi * h * f0_hz * t)
    carrier /= float(np.max(np.abs(carrier))) + 1e-12

    out_p = np.zeros_like(xp)
    wsum = np.zeros_like(xp)
    # Extract smoothed spectral envelope of real speech and impose onto flat monotone carrier
    for i in range(n_frames):
        s0 = i * hop
        xf = xp[s0 : s0 + n_fft] * win
        cf = carrier[s0 : s0 + n_fft] * win
        sp_x = np.fft.rfft(xf)
        sp_c = np.fft.rfft(cf)
        mag_x = np.abs(sp_x)
        # 7-bin spectral envelope smoothing captures real Mandarin formants cleanly
        pm = np.pad(mag_x, (3, 3), mode="edge")
        env = sum(pm[k : k + mag_x.size] for k in range(7)) / 7.0
        # Blend 55% monotone carrier + 45% original phase so words stay crisp yet unmistakably robotic
        mag_c = np.abs(sp_c)
        rob_sp = env * np.exp(1j * np.angle(sp_c)) * (mag_c / (np.mean(mag_c) + 1e-8))
        mix_sp = 0.55 * rob_sp + 0.45 * sp_x
        rec = np.fft.irfft(mix_sp, n=n_fft) * win
        out_p[s0 : s0 + n_fft] += rec
        wsum[s0 : s0 + n_fft] += win ** 2

    out = out_p[pad : pad + n] / np.maximum(wsum[pad : pad + n], 1e-8)
    # Heavy dynamic compression into flat mechanical plateau envelope
    w_n = int(round(0.030 * sample_rate))
    env_t = np.sqrt(np.convolve(out * out, np.ones(w_n) / w_n, mode="same") + 1e-5)
    target = float(np.mean(env_t))
    out *= (target / (env_t + 0.015)) ** 0.55
    # Crisp box-like syllable boundary envelope + soft peak ceiling for clean shared export gain
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    att = np.clip(u / 0.04, 0.0, 1.0)
    rel = np.clip((1.0 - u) / 0.05, 0.0, 1.0)
    box = (0.5 * (1.0 - np.cos(math.pi * att))) * (0.5 * (1.0 - np.cos(math.pi * rel)))
    out = out * box
    out /= float(np.max(np.abs(out))) + 1e-12
    return 0.78 * np.tanh(out * 1.15)


def _ola_time_stretch(seg: np.ndarray, target_len: int, frame_len: int = 512) -> np.ndarray:
    """Simple Hann overlap-add time stretch without changing spectral timbre."""
    if seg.size <= frame_len or target_len <= frame_len:
        idx = np.linspace(0.0, max(seg.size - 1, 1), target_len)
        return np.interp(idx, np.arange(seg.size), seg)
    hop_out = frame_len // 4
    win = np.hanning(frame_len)
    n_frames = max(1, (target_len - frame_len) // hop_out + 1)
    out = np.zeros(target_len, dtype=np.float64)
    wsum = np.zeros(target_len, dtype=np.float64)
    max_in = seg.size - frame_len
    for i in range(n_frames):
        o0 = i * hop_out
        if o0 + frame_len > target_len:
            break
        in_pos = int(round((i / max(n_frames - 1, 1)) * max_in))
        chunk = seg[in_pos : in_pos + frame_len] * win
        out[o0 : o0 + frame_len] += chunk
        wsum[o0 : o0 + frame_len] += win ** 2
    return out / np.maximum(wsum, 1e-8)


def _synthesize_wer_hacking_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build WER reward-hacking robotic slow drawl vs. natural KL-guarded real Mandarin speech."""
    zf = _load_real_wav("zh_female_clean.wav")
    n_guard = int(round(2.20 * sample_rate))  # 35200
    s_base = int(round(0.15 * sample_rate))
    guard_sig = zf[s_base : s_base + n_guard].copy()
    guard_sig -= float(np.mean(guard_sig))
    guard_sig = _fade_edges(guard_sig, fade_samples=240)
    guard_sig = guard_sig / (float(np.max(np.abs(guard_sig))) + 1e-12) * 0.80

    # Robotic WER-hacking version (3.20 s): 4 stretched monotone chunks separated by 240 ms gaps
    n_hack = int(round(3.20 * sample_rate))  # 51200
    hack_sig = np.zeros(n_hack, dtype=np.float64)
    hack_onsets = (0.12, 0.88, 1.64, 2.40)
    hack_dur = 0.52
    chunk_src_len = n_guard // 4

    for idx_c, onset_s in enumerate(hack_onsets):
        c_raw = guard_sig[idx_c * chunk_src_len : (idx_c + 1) * chunk_src_len]
        s0 = int(round(onset_s * sample_rate))
        s1 = min(n_hack, s0 + int(round(hack_dur * sample_rate)))
        stretched = _ola_time_stretch(c_raw, s1 - s0, frame_len=512)
        robotic = _robotic_monotone_vocode(stretched, sample_rate=sample_rate, f0_hz=175.0)
        hack_sig[s0:s1] += robotic

    hack_sig = _fade_edges(hack_sig, fade_samples=240)
    rms_h = float(np.sqrt(np.mean(hack_sig ** 2))) + 1e-12
    rms_g = float(np.sqrt(np.mean(guard_sig ** 2))) + 1e-12
    hack_sig *= (rms_g / rms_h) * 0.96

    f0_std_hack = float(np.std(_estimate_f0_track_hz(hack_sig, sample_rate, hop_s=0.020)))
    f0_std_guard = float(np.std(_estimate_f0_track_hz(guard_sig, sample_rate, hop_s=0.020)))
    diag = {
        "hacked_duration_s": round(n_hack / sample_rate, 2),
        "guarded_duration_s": round(n_guard / sample_rate, 2),
        "tempo_stretch_ratio": round(n_hack / float(n_guard), 3),
        "hacked_inter_syllable_pause_ms": 240.0,
        "guarded_inter_syllable_pause_ms": 60.0,
        "hacked_f0_std_hz": round(f0_std_hack, 2),
        "guarded_f0_std_hz": round(f0_std_guard, 2),
    }
    return hack_sig, guard_sig, diag


def _synthesize_grpo_jitter_vs_gspo_pair(
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build GRPO high-temp frame-jitter/stutter vs. GSPO smooth real expressive English speech."""
    rng = np.random.default_rng(SEED + 2)
    n_samples = int(round(2.56 * sample_rate))  # 40960

    src = _load_real_wav("en_expressive_fast.wav")
    s0 = int(round(0.10 * sample_rate))
    smooth_sig = src[s0 : s0 + n_samples].copy()
    smooth_sig -= float(np.mean(smooth_sig))
    smooth_sig = _fade_edges(smooth_sig, fade_samples=240)
    smooth_sig = smooth_sig / (float(np.max(np.abs(smooth_sig))) + 1e-12) * 0.80

    # Apply 40 ms token-level pitch/speed warble + spectral tilt jumps + amplitude flutter
    frame_step = int(round(0.040 * sample_rate))  # 640 samples = 40 ms
    n_tok = int(math.ceil(n_samples / frame_step))
    rates = 1.0 + rng.uniform(0.11, 0.21, size=n_tok) * np.where(np.arange(n_tok) % 2 == 0, 1.0, -1.0)
    tilts = rng.uniform(-0.35, 0.35, size=n_tok)

    jitter_sig = np.zeros(n_samples, dtype=np.float64)
    xfade = int(round(0.006 * sample_rate))
    for k in range(n_tok):
        a = k * frame_step
        b = min(n_samples, a + frame_step)
        seg_n = b - a
        if seg_n <= 4:
            continue
        # Resample locally around midpoint at jittered speed rate -> audible pitch warble
        mid = 0.5 * (a + b)
        offs = (np.arange(seg_n, dtype=np.float64) - 0.5 * seg_n) * rates[k]
        src_idx = np.clip(mid + offs, 0.0, float(n_samples - 1))
        warped = np.interp(src_idx, np.arange(n_samples, dtype=np.float64), smooth_sig)
        # Random high-frequency tilt jump per 40 ms token
        diff_w = np.diff(warped, prepend=warped[0])
        warped = warped + tilts[k] * diff_w
        # Smooth short edge blend to avoid harsh DC click while keeping strong warble
        e = min(xfade, seg_n // 3)
        if e > 1:
            r = 0.5 - 0.5 * np.cos(math.pi * np.arange(e, dtype=np.float64) / e)
            warped[:e] *= r
            warped[-e:] *= r[::-1]
        jitter_sig[a:b] = warped

    # 15.5 Hz unstable amplitude flutter from MoE routing jitter
    t_arr = np.arange(n_samples, dtype=np.float64) / sample_rate
    jitter_sig *= 0.72 + 0.28 * np.sin(2.0 * math.pi * 15.5 * t_arr)

    # Inject two unmistakable 64 ms chopped token-repeat stutters at [0.86, 1.06] and [1.62, 1.82] s
    stutter_windows = [(0.86, 1.06), (1.62, 1.82)]
    for t_st, t_en in stutter_windows:
        g0 = int(round(t_st * sample_rate))
        g1 = int(round(t_en * sample_rate))
        chunk_n = int(round(0.064 * sample_rate))
        chunk = jitter_sig[g0 : g0 + chunk_n].copy()
        edge = int(round(0.004 * sample_rate))
        tr = np.linspace(0.0, 1.0, edge)
        chunk[:edge] *= tr
        chunk[-edge:] *= tr[::-1]
        pos = g0
        while pos < g1:
            put = min(chunk_n, g1 - pos)
            jitter_sig[pos : pos + put] = chunk[:put]
            pos += put

    jitter_sig = _fade_edges(jitter_sig, fade_samples=240)
    rms_sm = float(np.sqrt(np.mean(smooth_sig ** 2))) + 1e-12
    rms_jt = float(np.sqrt(np.mean(jitter_sig ** 2))) + 1e-12
    jitter_sig *= (rms_sm / rms_jt) * 0.98

    sm_f0 = _estimate_f0_track_hz(smooth_sig, sample_rate, hop_s=0.040)
    jt_f0 = _estimate_f0_track_hz(jitter_sig, sample_rate, hop_s=0.040)
    sm_delta_rms = float(np.sqrt(np.mean(np.diff(sm_f0) ** 2))) if sm_f0.size > 1 else 5.0
    jt_delta_rms = float(np.sqrt(np.mean(np.diff(jt_f0) ** 2))) if jt_f0.size > 1 else 25.0
    diag = {
        "smooth_frame_f0_delta_rms_hz": round(sm_delta_rms, 2),
        "jitter_frame_f0_delta_rms_hz": round(jt_delta_rms, 2),
        "pitch_roughness_inflation_x": round(jt_delta_rms / max(sm_delta_rms, 1e-6), 2),
        "stutter_glitch_windows_s": [[round(a, 2), round(b, 2)] for a, b in stutter_windows],
    }
    return jitter_sig, smooth_sig, diag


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


def synthesize_all_ch10_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 4 deterministic Chapter 10 WAVs + MANIFEST dict in memory."""
    hack_raw, guard_raw, diag_a = _synthesize_wer_hacking_pair(SAMPLE_RATE)
    group_a_raw = {
        "ch10_wer_reward_hacking_robotic.wav": hack_raw,
        "ch10_prosody_kl_guarded_natural.wav": guard_raw,
    }
    gain_a = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_a_raw.values()), 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    jitter_raw, smooth_raw, diag_b = _synthesize_grpo_jitter_vs_gspo_pair(SAMPLE_RATE)
    group_b_raw = {
        "ch10_grpo_collapse_high_temp_jitter.wav": jitter_raw,
        "ch10_gspo_aligned_smooth_speech.wav": smooth_raw,
    }
    gain_b = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_b_raw.values()), 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch10_wer_reward_hacking_robotic.wav": (
            "wer_reward_hacking_vs_kl_guardrail",
            gain_a,
            "Real Mandarin female speech stretched into slow robotic monotone segments with 240 ms mechanical pauses to illustrate WER reward hacking.",
        ),
        "ch10_prosody_kl_guarded_natural.wav": (
            "wer_reward_hacking_vs_kl_guardrail",
            gain_a,
            "Clean natural real Mandarin female speech control preserving fluent cadence and expressive prosody under KL regularization.",
        ),
        "ch10_grpo_collapse_high_temp_jitter.wav": (
            "grpo_high_temp_jitter_vs_gspo_smooth",
            gain_b,
            "Real expressive English speech corrupted by 40 ms frame-level pitch/speed warble, amplitude flutter, and 64 ms repeats at 0.86-1.06 s and 1.62-1.82 s.",
        ),
        "ch10_gspo_aligned_smooth_speech.wav": (
            "grpo_high_temp_jitter_vs_gspo_smooth",
            gain_b,
            "Clean smooth real expressive English speech control without frame-level routing jitter or stutter repeats.",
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
        if fname == "ch10_wer_reward_hacking_robotic.wav":
            entry["f0_std_hz"] = diag_a["hacked_f0_std_hz"]
            entry["inter_syllable_pause_ms"] = diag_a["hacked_inter_syllable_pause_ms"]
            entry["syllable_onsets_s"] = [0.12, 0.88, 1.64, 2.40]
        elif fname == "ch10_prosody_kl_guarded_natural.wav":
            entry["f0_std_hz"] = diag_a["guarded_f0_std_hz"]
            entry["inter_syllable_pause_ms"] = diag_a["guarded_inter_syllable_pause_ms"]
        elif fname == "ch10_grpo_collapse_high_temp_jitter.wav":
            entry["frame_f0_delta_rms_hz"] = diag_b["jitter_frame_f0_delta_rms_hz"]
            entry["stutter_glitch_windows_s"] = diag_b["stutter_glitch_windows_s"]
        elif fname == "ch10_gspo_aligned_smooth_speech.wav":
            entry["frame_f0_delta_rms_hz"] = diag_b["smooth_frame_f0_delta_rms_hz"]
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch10",
        "generator": "codes/chapters/ch10/examples/generate_ch10_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "wer_reward_hacking_vs_kl_guardrail": gain_a,
            "grpo_high_temp_jitter_vs_gspo_smooth": gain_b,
        },
        "physical_diagnostics": {**diag_a, **diag_b},
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for legacy callers (ISS-P2-03).
synthesize_all_ch11_assets = synthesize_all_ch10_assets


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
    wav_bytes_map, manifest = synthesize_all_ch10_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch10_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return a three-step listening guide for each real-voice RL alignment comparison."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    if lang == "en":
        return "\n".join(
            [
                "=== Chapters 12-13 Listening Guide (16 kHz, shared gain per pair, Real Voice Masters) | Lower volume first ===",
                "",
                "[Pair A: WER Reward-Hacking Robotic Drawl vs. KL-Guarded Natural Speech]",
                "  Files: ch10_wer_reward_hacking_robotic.wav -> ch10_prosody_kl_guarded_natural.wav",
                "  1. Play ch10_wer_reward_hacking_robotic.wav (3.20 s, chunks at 0.12, 0.88, 1.64, 2.40 s) first, then play ch10_prosody_kl_guarded_natural.wav (2.20 s).",
                "  2. Compare the flattened monotone vocoded drawl and 240 ms mechanical gaps against the natural connected rhythm of the same real Mandarin female speaker.",
                "  3. Both clips come from the same real recording processed deterministically to illustrate WER hacking vs. KL-protected prosody.",
                "",
                "[Pair B: High-Temperature GRPO Frame Jitter vs. GSPO Smooth Speech]",
                "  Files: ch10_grpo_collapse_high_temp_jitter.wav -> ch10_gspo_aligned_smooth_speech.wav",
                "  1. Play ch10_grpo_collapse_high_temp_jitter.wav first, listening closely to the 40 ms pitch/speed warble and choppy stutter repeats at 0.86-1.06 s and 1.62-1.82 s, then play ch10_gspo_aligned_smooth_speech.wav.",
                "  2. Notice how three consecutive copies of a 64 ms excerpt repeat in each stutter window while the GSPO control preserves smooth real speech.",
                "  3. These controlled real-voice DSP comparisons illustrate acoustic failure modes discussed alongside GRPO and GSPO stability theory.",
            ]
        )
    return "\n".join(
        [
            "=== 第 12–13 章盲听指南（16 kHz，每对共享增益，真实人声母源）| 请先调低播放音量 ===",
            "",
            "[Pair A：WER 奖励黑客机械拖腔对比 KL 保护自然人声]",
            "  文件：ch10_wer_reward_hacking_robotic.wav -> ch10_prosody_kl_guarded_natural.wav",
            "  1. 先播放 ch10_wer_reward_hacking_robotic.wav（3.20 s，语音段位于 0.12、0.88、1.64、2.40 s），再播放 ch10_prosody_kl_guarded_natural.wav（2.20 s）。",
            "  2. 对比单调声码器压平后的拖腔与 240 ms 机械停顿，以及同一真实中文女声自然连贯的韵律起伏。",
            "  3. 两条音频基于同一真实人声母源做确定性声学处理，用于直观展示 WER hacking 与 KL 保护下的听感反差。",
            "",
            "[Pair B：GRPO 高温帧级抖动坍塌对比 GSPO 平滑输出]",
            "  文件：ch10_grpo_collapse_high_temp_jitter.wav -> ch10_gspo_aligned_smooth_speech.wav",
            "  1. 先播放 ch10_grpo_collapse_high_temp_jitter.wav，重点留意 40 ms 帧级音高/语速抖动以及 0.86-1.06 s、1.62-1.82 s 处的结巴重复，再播放 ch10_gspo_aligned_smooth_speech.wav。",
            "  2. 在每处故障窗口内可听到同一 64 ms 片段连续重复三次，对比平滑对照音轨中的流畅真实人声。",
            "  3. 该组真实人声对比用于直观呈现策略路由抖动与平滑序列级优化的听感差异。",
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
            print(f"[FAIL] ch10 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    diag = manifest["physical_diagnostics"]
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    print(
        f"  Pacing: dur={diag['hacked_duration_s']}s vs {diag['guarded_duration_s']}s"
        f" (f0 std {diag['hacked_f0_std_hz']}->{diag['guarded_f0_std_hz']} Hz)"
        f" | Jitter vs smooth: |df0|_rms {diag['jitter_frame_f0_delta_rms_hz']}->{diag['smooth_frame_f0_delta_rms_hz']} Hz"
        f" ({diag['pitch_roughness_inflation_x']:.1f}x)"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<42} dur={item['duration_s']:.2f}s gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
