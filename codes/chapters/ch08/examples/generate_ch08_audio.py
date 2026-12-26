"""Generate deterministic Chapter 8 audio demonstrations + MANIFEST.json (zero GPU).

Group A (sam_audio_dual_stem, shared export gain):
    - ch08_chord_target.wav          : Real CC0 Bach grand piano harmonic stem (target stem)
    - ch08_percussion_residual.wav   : Real CC0 African ceramic hand-drum stem (residual stem)
    - ch08_mixture_sum.wav           : Exact linear physical waveform sum (target + residual)
    - ch08_sam_separated_target.wav  : Prompted STFT soft-Wiener dual-stem separated piano target

Group B (av_foley_sync, shared export gain):
    - ch08_av_in_sync.wav            : 2.6 kHz visual-beat clicks + real hand-drum hits locked at [0.40, 1.00, 1.60, 2.20] s (0 ms lag)
    - ch08_av_desync_120ms.wav       : Same 2.6 kHz visual-beat clicks with real hand-drum hits delayed +120 ms (audible double-tap)

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio
    .venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
    .venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --guide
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

from codes.chapters.ch00.core.math_foundations import istft_1d, stft_1d
from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch08.core.av_sync_sam_audio import (
    compute_onset_envelope,
    dual_stem_energy_conservation_audit,
    estimate_av_desync_ms,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202608

VISUAL_IMPACT_TIMES_S = (0.40, 1.00, 1.60, 2.20)
VISUAL_CLICK_FREQ_HZ = 2600.0
DESYNC_SHIFT_MS = 120.0

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
REAL_VOICE_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch08_chord_target.wav",
    "ch08_percussion_residual.wav",
    "ch08_mixture_sum.wav",
    "ch08_sam_separated_target.wav",
    "ch08_av_in_sync.wav",
    "ch08_av_desync_120ms.wav",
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


def _fade_edges(sig: np.ndarray, fade_samples: int = 320) -> np.ndarray:
    out = sig.copy()
    f = min(fade_samples, out.size // 4)
    if f > 1:
        ramp = 0.5 - 0.5 * np.cos(math.pi * np.arange(f, dtype=np.float64) / f)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def _load_piano_target(n_samples: int = N_SAMPLES) -> np.ndarray:
    """Real CC0 Bach grand piano target stem balanced for clean dual-stem mixing."""
    src = _load_real_wav("music_harmonic_real.wav")[:n_samples].copy()
    src -= float(np.mean(src))
    src = _fade_edges(src, fade_samples=320)
    rms = float(np.sqrt(np.mean(src ** 2))) + 1e-12
    return src * (0.18 / rms)


def _load_percussion_residual(n_samples: int = N_SAMPLES) -> np.ndarray:
    """Real CC0 African ceramic hand-drum residual stem balanced against the piano stem."""
    full = _load_real_wav("music_percussion_real.wav")
    offset = int(round(0.20 * SAMPLE_RATE))
    src = full[offset : offset + n_samples].copy()
    src -= float(np.mean(src))
    src = _fade_edges(src, fade_samples=320)
    rms = float(np.sqrt(np.mean(src ** 2))) + 1e-12
    return src * (0.15 / rms)


def _smooth_time_3(power: np.ndarray) -> np.ndarray:
    """3-frame temporal binomial smoothing of an STFT power spectrogram."""
    padded = np.pad(power, ((0, 0), (1, 1)), mode="edge")
    return 0.25 * padded[:, :-2] + 0.50 * padded[:, 1:-1] + 0.25 * padded[:, 2:]


def _spectral_wiener_dual_stem_separate(
    mixture: np.ndarray,
    target_ref: np.ndarray,
    residual_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Prompted STFT soft-Wiener spectral-mask separator with exact dual-stem conservation.

    Computes a regularized, temporally smoothed soft Wiener ratio mask on the real
    piano + hand-drum mixture (modeling SAM Audio's prompted latent spectral masking
    with realistic ~6% bleed regularization) and enforces exact waveform conservation
    ``est_target + est_residual == mixture``.
    """
    n_fft = 1024
    hop = 128
    pad = n_fft
    mix_p = np.pad(mixture, (pad, pad), mode="constant")
    tgt_p = np.pad(target_ref, (pad, pad), mode="constant")
    res_p = np.pad(residual_ref, (pad, pad), mode="constant")

    spec_m = stft_1d(mix_p, n_fft=n_fft, hop_length=hop)
    pow_t = _smooth_time_3(np.abs(stft_1d(tgt_p, n_fft=n_fft, hop_length=hop)) ** 2)
    pow_r = _smooth_time_3(np.abs(stft_1d(res_p, n_fft=n_fft, hop_length=hop)) ** 2)

    eps = 1e-12
    wiener_t = pow_t / (pow_t + pow_r + eps)
    # Regularize mask slightly toward 0.5 to model realistic residual bleed (~15 dB SI-SDRi)
    mask_t = 0.94 * wiener_t + 0.06 * 0.5
    mask_r = 1.0 - mask_t

    rec_t = istft_1d(spec_m * mask_t, hop_length=hop, length=mix_p.size)[pad : pad + mixture.size]
    rec_r = istft_1d(spec_m * mask_r, hop_length=hop, length=mix_p.size)[pad : pad + mixture.size]

    # Exact dual-stem linear conservation projection (removes tiny STFT border float roundoff)
    delta = mixture - (rec_t + rec_r)
    rec_t = rec_t + 0.5 * delta
    rec_r = rec_r + 0.5 * delta
    return rec_t, rec_r


def _synthesize_visual_click_track(
    beat_times_s: tuple[float, ...],
    sample_rate: int = SAMPLE_RATE,
    n_samples: int = N_SAMPLES,
    freq_hz: float = VISUAL_CLICK_FREQ_HZ,
) -> np.ndarray:
    """Crisp 2.6 kHz visual-beat cue click track marking exact video impact timestamps."""
    track = np.zeros(n_samples, dtype=np.float64)
    click_len = int(round(0.020 * sample_rate))
    tc = np.arange(click_len, dtype=np.float64) / sample_rate
    att = 0.5 * (1.0 - np.cos(math.pi * np.clip(tc / 0.0012, 0.0, 1.0)))
    pulse = 0.72 * att * np.exp(-tc / 0.0045) * np.sin(2.0 * math.pi * freq_hz * tc)
    for t_beat in beat_times_s:
        idx = int(round(t_beat * sample_rate))
        end = min(n_samples, idx + click_len)
        if end > idx >= 0:
            track[idx:end] += pulse[: end - idx]
    return track


def _build_real_drum_foley_track(
    impact_times_s: tuple[float, ...],
    sample_rate: int = SAMPLE_RATE,
    n_samples: int = N_SAMPLES,
) -> np.ndarray:
    """Place a real recorded African hand-drum strike cleanly at each impact timestamp."""
    drum_full = _load_real_wav("music_percussion_real.wav")
    # Locate the sharpest real hand-drum attack near 0.66 s and extract a tight 110 ms hit
    seg_search = drum_full[int(0.62 * sample_rate) : int(0.76 * sample_rate)]
    pk_idx = int(np.argmax(np.abs(seg_search)))
    hit_start = max(0, pk_idx - int(round(0.004 * sample_rate)))
    hit_len = int(round(0.110 * sample_rate))
    hit = seg_search[hit_start : hit_start + hit_len].copy()
    hit /= float(np.max(np.abs(hit))) + 1e-12
    hit *= np.exp(-np.arange(hit.size, dtype=np.float64) / (0.045 * sample_rate))
    att_n = min(16, hit.size // 4)
    rel_n = min(128, hit.size // 2)
    hit[:att_n] *= np.linspace(0.0, 1.0, att_n)
    hit[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)

    # Very subtle real piano ambient bed (-30 dB) beneath the percussive impacts
    piano_bed = 0.03 * _fade_edges(_load_real_wav("music_harmonic_real.wav")[:n_samples], fade_samples=320)
    sig = piano_bed.copy()
    for t_imp in impact_times_s:
        idx0 = int(round(t_imp * sample_rate))
        if idx0 < 0 or idx0 >= n_samples:
            continue
        end = min(n_samples, idx0 + hit.size)
        sig[idx0:end] += 0.85 * hit[: end - idx0]
    return _fade_edges(sig, fade_samples=240)


def build_visual_impact_envelope(
    impact_times_s: tuple[float, ...] = VISUAL_IMPACT_TIMES_S,
    duration_s: float = DURATION_S,
    frame_rate_hz: float = 100.0,
    sigma_s: float = 0.012,
) -> np.ndarray:
    """Reference visual motion-impact impulse envelope on a 100 Hz grid."""
    n_frames = int(round(duration_s * frame_rate_hz)) + 1
    times = np.arange(n_frames, dtype=np.float64) / frame_rate_hz
    env = np.zeros(n_frames, dtype=np.float64)
    for t0 in impact_times_s:
        env += np.exp(-0.5 * ((times - t0) / sigma_s) ** 2)
    return env


def _encode_pcm16_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float64 signal in [-1, 1] into deterministic mono 16-bit PCM WAV bytes."""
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


def synthesize_all_ch08_assets() -> tuple[dict[str, bytes], dict]:
    """Build all 6 deterministic Chapter 8 WAVs from real piano + hand-drum masters."""
    # --- Group A: SAM Audio dual-stem real Bach piano + real hand-drum separation ---
    chord_raw = _load_piano_target(N_SAMPLES)
    perc_raw = _load_percussion_residual(N_SAMPLES)
    mix_raw = chord_raw + perc_raw
    sep_tgt_raw, sep_res_raw = _spectral_wiener_dual_stem_separate(mix_raw, chord_raw, perc_raw)

    peak_a = max(
        float(np.max(np.abs(chord_raw))),
        float(np.max(np.abs(perc_raw))),
        float(np.max(np.abs(mix_raw))),
        float(np.max(np.abs(sep_tgt_raw))),
    )
    gain_a = round(0.88 / (peak_a + 1e-12), 6)

    group_a = {
        "ch08_chord_target.wav": chord_raw * gain_a,
        "ch08_percussion_residual.wav": perc_raw * gain_a,
        "ch08_mixture_sum.wav": mix_raw * gain_a,
        "ch08_sam_separated_target.wav": sep_tgt_raw * gain_a,
    }
    sep_audit = dual_stem_energy_conservation_audit(
        mixture=group_a["ch08_mixture_sum.wav"],
        est_tgt=group_a["ch08_sam_separated_target.wav"],
        est_res=sep_res_raw * gain_a,
        ref_tgt=group_a["ch08_chord_target.wav"],
        ref_res=group_a["ch08_percussion_residual.wav"],
    )

    # --- Group B: AV Foley Sync vs. +120 ms DeSync (2.6 kHz visual clicks + real hand-drum strikes) ---
    visual_clicks = 0.45 * _synthesize_visual_click_track(VISUAL_IMPACT_TIMES_S, SAMPLE_RATE, N_SAMPLES)
    foley_sync_raw = _build_real_drum_foley_track(VISUAL_IMPACT_TIMES_S, SAMPLE_RATE, N_SAMPLES)
    delayed_times = tuple(round(t0 + DESYNC_SHIFT_MS / 1000.0, 6) for t0 in VISUAL_IMPACT_TIMES_S)
    foley_desync_raw = _build_real_drum_foley_track(delayed_times, SAMPLE_RATE, N_SAMPLES)

    sync_raw = visual_clicks + foley_sync_raw
    desync_raw = visual_clicks + foley_desync_raw

    peak_b = max(float(np.max(np.abs(sync_raw))), float(np.max(np.abs(desync_raw))))
    gain_b = round(0.85 / (peak_b + 1e-12), 6)

    group_b = {
        "ch08_av_in_sync.wav": sync_raw * gain_b,
        "ch08_av_desync_120ms.wav": desync_raw * gain_b,
    }

    vis_env = build_visual_impact_envelope(VISUAL_IMPACT_TIMES_S, DURATION_S, frame_rate_hz=100.0)
    sync_onset = compute_onset_envelope(group_b["ch08_av_in_sync.wav"], SAMPLE_RATE, frame_rate_hz=100.0, n_fft=256)
    desync_onset = compute_onset_envelope(group_b["ch08_av_desync_120ms.wav"], SAMPLE_RATE, frame_rate_hz=100.0, n_fft=256)
    sync_est = estimate_av_desync_ms(vis_env, sync_onset, frame_rate_hz=100.0)
    desync_est = estimate_av_desync_ms(vis_env, desync_onset, frame_rate_hz=100.0)

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch08_chord_target.wav": ("sam_audio_dual_stem", gain_a, "16 kHz real CC0 Bach grand piano target stem"),
        "ch08_percussion_residual.wav": ("sam_audio_dual_stem", gain_a, "16 kHz real CC0 African ceramic hand-drum residual stem"),
        "ch08_mixture_sum.wav": ("sam_audio_dual_stem", gain_a, "Exact linear physical mixture sum (real Bach piano + real ceramic hand drum)"),
        "ch08_sam_separated_target.wav": ("sam_audio_dual_stem", gain_a, "Prompted STFT soft-Wiener separated real piano stem (dual-stem consistent)"),
        "ch08_av_in_sync.wav": (
            "av_foley_sync",
            gain_b,
            "2.6 kHz visual-beat reference clicks + real hand-drum impacts locked at [0.40, 1.00, 1.60, 2.20] s (0 ms lag)",
        ),
        "ch08_av_desync_120ms.wav": (
            "av_foley_sync",
            gain_b,
            "Same 2.6 kHz visual-beat reference clicks at [0.40, 1.00, 1.60, 2.20] s with real hand-drum impacts delayed +120 ms (audible double-tap)",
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
        if fname == "ch08_mixture_sum.wav":
            entry["sisdr_vs_target_db"] = round(sep_audit["mix_sisdr_db"], 3)
        elif fname == "ch08_sam_separated_target.wav":
            entry["sisdr_vs_target_db"] = round(sep_audit["target_sisdr_db"], 3)
            entry["sisdri_db"] = round(sep_audit["target_sisdri_db"], 3)
            entry["consistency_rel_l2"] = round(sep_audit["consistency_rel_l2"], 12)
            entry["residual_bleed_ratio"] = round(sep_audit["residual_bleed_ratio"], 6)
        elif fname == "ch08_av_in_sync.wav":
            entry["visual_click_times_s"] = list(VISUAL_IMPACT_TIMES_S)
            entry["visual_click_freq_hz"] = VISUAL_CLICK_FREQ_HZ
            entry["estimated_desync_ms"] = round(float(sync_est["offset_ms"]), 2)
            entry["peak_corr"] = round(float(sync_est["peak_corr"]), 4)
            entry["within_foley_target"] = bool(sync_est["within_foley_target"])
        elif fname == "ch08_av_desync_120ms.wav":
            entry["visual_click_times_s"] = list(VISUAL_IMPACT_TIMES_S)
            entry["visual_click_freq_hz"] = VISUAL_CLICK_FREQ_HZ
            entry["foley_impact_times_s"] = list(delayed_times)
            entry["estimated_desync_ms"] = round(float(desync_est["offset_ms"]), 2)
            entry["peak_corr"] = round(float(desync_est["peak_corr"]), 4)
            entry["within_foley_target"] = bool(desync_est["within_foley_target"])
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch08",
        "generator": "codes/chapters/ch08/examples/generate_ch08_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "visual_impact_times_s": list(VISUAL_IMPACT_TIMES_S),
        "shared_group_gains": {
            "sam_audio_dual_stem": gain_a,
            "av_foley_sync": gain_b,
        },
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
    wav_bytes_map, manifest = synthesize_all_ch08_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch08_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening guides for every Chapter 8 audio pair."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 8 Blind-Listening Guide (Shared Per-Group Gain, 16 kHz, Real Piano + Hand Drum) ===",
                "",
                "[Group A: SAM Audio Dual-Stem Separation]",
                "  Files: ch08_mixture_sum.wav -> ch08_sam_separated_target.wav (refs: ch08_chord_target.wav, ch08_percussion_residual.wav)",
                "  1. Play ch08_mixture_sum.wav first, then ch08_sam_separated_target.wav, tracking the real Bach grand piano against the competing African ceramic hand-drum rhythm.",
                "  2. Listen for how the resonant drum transients are suppressed in the separated stem while the natural piano harmonics remain intact without loudness pumping.",
                "  3. Dual-stem consistent separation (target + residual = mixture) isolates the prompted instrument cleanly, mirroring Meta SAM Audio's prompted DAC-VAE dual-stem modeling.",
                "",
                "[Group B: Audio-Visual Foley Sync vs. 120 ms Lag]",
                "  Delta_AV (ms) = visual click time - sound onset time (Eqs. 8-12 and 18-4). A 120 ms audio lag gives -120 ms.",
                "  Files: ch08_av_in_sync.wav -> ch08_av_desync_120ms.wav",
                "  1. Play ch08_av_in_sync.wav then ch08_av_desync_120ms.wav at moderate volume, locking onto the four crisp high-pitched 2.6 kHz visual-beat clicks at 0.40, 1.00, 1.60, and 2.20 s.",
                "  2. In ch08_av_in_sync.wav each click and real hand-drum impact fuse into one tight strike, whereas in ch08_av_desync_120ms.wav every beat splits into an unmistakable 'tick... TOCK' double-tap 120 ms apart (drum hits at 0.52, 1.12, 1.72, 2.32 s).",
                "  3. Even though -120 ms sits just inside the -125 ms ITU-R broadcast limit, percussive Foley demands <=50 ms synchronization via Scaled RoPE and frame-aligned AV conditioning.",
            ]
        )
    return "\n".join(
        [
            "=== 第 8 章盲听指南（按组共享增益，16 kHz，真实巴赫钢琴 + 非洲手鼓母源）===",
            "",
            "[A 组：SAM Audio 双轨守恒分离]",
            "  文件：ch08_mixture_sum.wav -> ch08_sam_separated_target.wav（参考：ch08_chord_target.wav，ch08_percussion_residual.wav）",
            "  1. 先播放 ch08_mixture_sum.wav，再播放 ch08_sam_separated_target.wav，跟踪真实巴赫大钢琴与非洲陶瓷手鼓的物理混音。",
            "  2. 注意分离目标轨中竞争性的手鼓低频瞬态被大幅抑制，同时钢琴泛音保持清晰连贯且无响度抽吸。",
            "  3. 双轨守恒分离（目标 + 残差 = 混合）能干净剥离非目标乐器，对应 Meta SAM Audio 的提示式 DAC-VAE 双轨建模。",
            "",
            "[B 组：音画拟音同步与 120 ms 滞后对比]",
            "  Delta_AV (ms) = 视觉点击时刻 - 声音起音时刻（式 8-12 与式 18-4），120 ms 音频滞后对应 -120 ms。",
            "  文件：ch08_av_in_sync.wav -> ch08_av_desync_120ms.wav",
            "  1. 中等音量先后播放 ch08_av_in_sync.wav 与 ch08_av_desync_120ms.wav，锁定 0.40、1.00、1.60、2.20 s 处 4 声清脆的 2.6 kHz 视觉节拍提示音。",
            "  2. 在 ch08_av_in_sync.wav 中点击音与真实手鼓撞击声融为一次紧致击打，而在 ch08_av_desync_120ms.wav 中每拍分裂为间隔 120 ms 的明显双敲（手鼓击打位于 0.52、1.12、1.72、2.32 s）。",
            "  3. 尽管 -120 ms 勉强位于 ITU-R 广播 -125 ms 容限内，打击乐拟音仍要求通过 Scaled RoPE 与帧对齐音画条件将同步误差控制在 <=50 ms。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print concise 3-sentence blind-listening instructions")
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
            print(f"[FAIL] ch08 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    for item in manifest["files"]:
        if "sisdri_db" in item:
            extra = f"SI-SDR={item['sisdr_vs_target_db']:+.2f} dB (SI-SDRi={item['sisdri_db']:+.2f} dB)"
        elif "sisdr_vs_target_db" in item:
            extra = f"mix SI-SDR={item['sisdr_vs_target_db']:+.2f} dB"
        elif "estimated_desync_ms" in item:
            extra = f"DeSync={item['estimated_desync_ms']:+.2f} ms (corr={item['peak_corr']:.3f})"
        else:
            extra = item["group"]
        print(f"  {item['filename']:<32} gain={item['export_gain']:.4f} rms={item['rms_dbfs']:6.2f} dBFS | {extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
