"""Generate deterministic Chapter 12 voice-transport & client-audio WAV demos + MANIFEST.json.

Demonstrates 6 production Voice Agent signal-degradation & echo traps under a single shared
explicit export gain (no per-file peak normalization):
  1. ch12_clean_16k_wideband.wav      - Clean 16 kHz wideband syllabic speech with 4.5-6.8 kHz fricatives
  2. ch12_loss5_zerofill.wav          - 5% bursty 20 ms Opus packet loss with naive zero-fill
  3. ch12_loss5_linear_plc.wav        - Exact same 5% packet loss repaired via causal pitch/crossfade PLC
  4. ch12_bluetooth_hfp_cvsd_8k.wav   - Bluetooth HFP 1.5 narrowband CVSD (8 kHz / 3.4 kHz + slope noise)
  5. ch12_pstn_g711_mulaw_3k4.wav     - PSTN G.711 narrowband (300-3400 Hz cutoff + 8-bit ITU-T mu-law)
  6. ch12_aec_echo_bleed.wav          - Unreferenced WebAudio AEC echo bleed (Chromium Bug 687574)

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio
    .venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --check
    .venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --guide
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

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch12.core.latency_simulator import (
    apply_fft_bandpass,
    fricative_band_energy_ratio,
    mulaw_encode_decode,
    simulate_aec_echo_bleed,
    simulate_packet_loss_plc,
    sqnr_db,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960 (128 frames of 20 ms)
SEED = 202610

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch12_clean_16k_wideband.wav",
    "ch12_loss5_zerofill.wav",
    "ch12_loss5_linear_plc.wav",
    "ch12_bluetooth_hfp_cvsd_8k.wav",
    "ch12_pstn_g711_mulaw_3k4.wav",
    "ch12_aec_echo_bleed.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


def _synthesize_wideband_speech_with_fricatives(
    n_samples: int,
    sample_rate: int,
    *,
    f0_base: float,
    formant_scale: float,
    syllables: list[tuple[float, float, list[tuple[float, float]], bool]],
    seed_offset: int,
) -> np.ndarray:
    """Synthesize deterministic 16 kHz wideband speech including 4.4-6.8 kHz voiceless fricatives."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(SEED + seed_offset)
    f0 = (
        f0_base
        + 0.13 * f0_base * np.sin(2.0 * np.pi * 1.2 * t + 0.4 * seed_offset)
        + 0.04 * f0_base * np.cos(2.0 * np.pi * 2.5 * t)
    )
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros(n_samples, dtype=np.float64)
    max_harm = min(26, int((sample_rate * 0.45) / max(f0_base, 80.0)))

    for start_s, end_s, formants, has_fricative in syllables:
        s0 = max(0, int(round(start_s * sample_rate)))
        s1 = min(n_samples, int(round(end_s * sample_rate)))
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
        env = np.sin(np.pi * u) ** 0.85
        f0_seg = f0[s0:s1]
        ph_seg = phase[s0:s1]

        seg_sig = np.zeros(seg_len, dtype=np.float64)
        for h in range(1, max_harm + 1):
            fh = h * f0_seg
            spec_env = np.zeros(seg_len, dtype=np.float64)
            for fc, bw in formants:
                spec_env += 1.0 / (1.0 + ((fh - fc * formant_scale) / (bw * formant_scale)) ** 2)
            seg_sig += (spec_env / (h ** 0.75)) * np.sin(h * ph_seg)

        seg_sig *= env

        # Inject realistic voiceless sibilant fricative (/s/, /f/) in 4.4-6.8 kHz at syllable onset
        if has_fricative:
            fric_n = min(int(0.095 * sample_rate), seg_len)
            white = rng.standard_normal(fric_n)
            fric_band = apply_fft_bandpass(white, sample_rate, 4400.0, 6800.0, transition_hz=250.0)
            fric_band /= (float(np.sqrt(np.mean(fric_band ** 2))) + 1e-12)
            fric_env = np.sin(np.pi * np.linspace(0.0, 1.0, fric_n, dtype=np.float64)) ** 1.1
            seg_sig[:fric_n] += 0.42 * fric_band * fric_env

        sig[s0:s1] += seg_sig

    peak = float(np.max(np.abs(sig))) + 1e-12
    return 0.72 * (sig / peak)


def _simulate_cvsd_slope_codec(signal_8k_band: np.ndarray, sample_rate: int, seed: int) -> np.ndarray:
    """Deterministic Bluetooth HFP 1.5 CVSD proxy: 8 kHz decimation/interp + slope-overload noise."""
    # Decimate 16 kHz -> 8 kHz and reconstruct via FFT band-limited interpolation
    x_8k = signal_8k_band[::2]
    # Lightweight 1-bit adaptive delta-modulation (CVSD) approximation over 8 kHz stream
    # Upsample 4x to 32 kHz (CVSD runs at 64 kbps = 64k bits/s; 32k Proxy captures slope overload)
    n_up = x_8k.size * 4
    spec = np.fft.rfft(x_8k)
    spec_up = np.zeros(n_up // 2 + 1, dtype=np.complex128)
    spec_up[: spec.size] = spec * 4.0
    x_up = np.fft.irfft(spec_up, n=n_up)

    # Smooth adaptive step-size CVSD quantization + granular noise
    rng = np.random.default_rng(seed)
    diff = np.diff(x_up, prepend=x_up[0])
    slope_overload = np.clip(np.abs(diff) - 0.045, 0.0, None)
    # Mild slope-overload distortion + granular floor typical of HFP CVSD
    y_up = x_up - 0.35 * np.sign(diff) * slope_overload + 0.0085 * rng.standard_normal(n_up)

    # Return to 16 kHz container strictly band-limited to [300, 3400] Hz
    y_16k = y_up[::2][: signal_8k_band.size]
    return apply_fft_bandpass(y_16k, sample_rate, 300.0, 3400.0, transition_hz=120.0)


def _simulate_pstn_g711_mulaw(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Exact PSTN G.711 path: 300-3400 Hz cutoff -> 8 kHz -> 8-bit ITU-T mu-law -> 16 kHz container."""
    band = apply_fft_bandpass(signal, sample_rate, 300.0, 3400.0, transition_hz=100.0)
    # Sample at 8 kHz, quantize with exact ITU-T G.711 mu-law (mu=255), reconstruct to 16 kHz
    x_8k = band[::2]
    q_8k = mulaw_encode_decode(x_8k, mu=255.0)
    spec = np.fft.rfft(q_8k)
    spec_16k = np.zeros(signal.size // 2 + 1, dtype=np.complex128)
    spec_16k[: spec.size] = spec * 2.0
    rec_16k = np.fft.irfft(spec_16k, n=signal.size)
    return apply_fft_bandpass(rec_16k, sample_rate, 300.0, 3400.0, transition_hz=100.0)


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


def _transport_demo_signals():
    """Construct the six sources and their shared gain without writing audio."""
    v_a = [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)]
    v_i = [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)]
    v_e = [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)]
    v_u = [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)]
    v_o = [(570.0, 85.0), (840.0, 105.0), (2410.0, 175.0)]

    # 1. Clean 16 kHz wideband speech with distinct 4.4-6.8 kHz fricative bursts
    clean_wb = _synthesize_wideband_speech_with_fricatives(
        N_SAMPLES,
        SAMPLE_RATE,
        f0_base=132.0,
        formant_scale=1.0,
        syllables=[
            (0.08, 0.50, v_i, True),
            (0.56, 0.98, v_a, True),
            (1.06, 1.48, v_e, True),
            (1.56, 1.98, v_o, True),
            (2.06, 2.48, v_u, True),
        ],
        seed_offset=1,
    )

    # 2 & 3. Exact same 5% bursty 20 ms frame packet loss: zero-fill vs causal linear PLC
    loss_zero = simulate_packet_loss_plc(
        clean_wb,
        sample_rate=SAMPLE_RATE,
        frame_ms=20.0,
        loss_rate=0.05,
        burst_prob=0.35,
        mode="zero",
        seed=SEED + 2,
    )
    shared_loss_mask = loss_zero["loss_mask"]
    loss_plc = simulate_packet_loss_plc(
        clean_wb,
        sample_rate=SAMPLE_RATE,
        frame_ms=20.0,
        mode="linear_plc",
        loss_mask=shared_loss_mask,
    )

    # 4. Bluetooth HFP 1.5 CVSD narrowband (8 kHz, 300-3400 Hz + slope noise)
    hfp_band = apply_fft_bandpass(clean_wb, SAMPLE_RATE, 300.0, 3400.0, transition_hz=120.0)
    hfp_cvsd = _simulate_cvsd_slope_codec(hfp_band, SAMPLE_RATE, seed=SEED + 4)

    # 5. PSTN G.711 narrowband (300-3400 Hz cutoff + exact ITU-T 8-bit mu-law)
    pstn_mulaw = _simulate_pstn_g711_mulaw(clean_wb, SAMPLE_RATE)

    # 6. Chromium Bug 687574 unreferenced AEC echo bleed:
    # Far-end agent TTS [0.10-1.90s] (higher pitch f0=225 Hz) leaks into mic before user barge-in [1.55-2.42s]
    far_end_agent = _synthesize_wideband_speech_with_fricatives(
        N_SAMPLES,
        SAMPLE_RATE,
        f0_base=225.0,
        formant_scale=1.20,
        syllables=[
            (0.10, 0.54, v_e, False),
            (0.60, 1.04, v_a, False),
            (1.10, 1.52, v_i, False),
            (1.56, 1.92, v_o, False),
        ],
        seed_offset=6,
    )
    near_end_user = _synthesize_wideband_speech_with_fricatives(
        N_SAMPLES,
        SAMPLE_RATE,
        f0_base=132.0,
        formant_scale=1.0,
        syllables=[
            (1.56, 1.98, v_a, True),
            (2.04, 2.46, v_e, True),
        ],
        seed_offset=7,
    )
    aec_bleed_res = simulate_aec_echo_bleed(
        near_end_user,
        far_end_agent,
        sample_rate=SAMPLE_RATE,
        rir_delay_ms=24.0,
        echo_gain=0.42,
        aec_erle_db=0.0,
    )
    aec_bleed = aec_bleed_res["mic_capture"]

    # Single shared explicit export gain across ALL 6 demos (strictly no per-file peak normalization)
    raw_signals = {
        "ch12_clean_16k_wideband.wav": clean_wb,
        "ch12_loss5_zerofill.wav": loss_zero["signal"],
        "ch12_loss5_linear_plc.wav": loss_plc["signal"],
        "ch12_bluetooth_hfp_cvsd_8k.wav": hfp_cvsd,
        "ch12_pstn_g711_mulaw_3k4.wav": pstn_mulaw,
        "ch12_aec_echo_bleed.wav": aec_bleed,
    }
    global_peak = max(float(np.max(np.abs(s))) for s in raw_signals.values())
    shared_gain = round(0.85 / max(global_peak, 1e-12), 6)
    return raw_signals, shared_gain, loss_zero, loss_plc, aec_bleed_res


def _loss_guide_metrics():
    raw, gain, zero, plc, _ = _transport_demo_signals()
    ref, fill, restored = [raw[name] * gain for name in EXPECTED_WAVS[:3]]
    mask = np.asarray(zero["loss_mask"], dtype=bool)
    # A masked frame of digital silence may be identical after zero-fill.
    changed = (np.rint(ref * 32767) != np.rint(fill * 32767)).reshape(mask.size, -1).any(axis=1)

    def reduction(selected):
        indices = (1 + np.flatnonzero(selected[:-1] | selected[1:])) * (ref.size // mask.size)
        def jumps(signal):
            return np.abs(signal[indices] - signal[indices - 1])
        reference = jumps(ref)
        error = [np.sum((jumps(signal) - reference) ** 2) for signal in (fill, restored)]
        return len(indices), 100 * (1 - error[1] / error[0])

    return int(mask.sum()), int(changed.sum()), reduction(mask), reduction(changed)


def synthesize_all_ch10_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 6 deterministic Chapter 12 WAVs + MANIFEST dict in memory."""
    raw_signals, shared_gain, loss_zero, loss_plc, aec_bleed_res = _transport_demo_signals()
    clean_wb, hfp_cvsd, pstn_mulaw = [raw_signals[EXPECTED_WAVS[i]] for i in (0, 3, 4)]
    scaled_signals = {k: v * shared_gain for k, v in raw_signals.items()}

    # Compute acoustic diagnostics for MANIFEST
    fric_clean = fricative_band_energy_ratio(clean_wb, SAMPLE_RATE)
    fric_hfp = fricative_band_energy_ratio(hfp_cvsd, SAMPLE_RATE)
    fric_pstn = fricative_band_energy_ratio(pstn_mulaw, SAMPLE_RATE)

    descriptions = {
        "ch12_clean_16k_wideband.wav": "Clean 16 kHz wideband speech with 4.4-6.8 kHz voiceless fricative bursts",
        "ch12_loss5_zerofill.wav": "5% bursty 20 ms Opus packet loss concealed by naive zero-fill (audible clicks/dropouts)",
        "ch12_loss5_linear_plc.wav": "Exact same 5% packet loss repaired via causal linear pitch-extrapolated crossfade PLC",
        "ch12_bluetooth_hfp_cvsd_8k.wav": "Bluetooth HFP 1.5 narrowband CVSD simulation (8 kHz, 300-3400 Hz + slope-overload noise)",
        "ch12_pstn_g711_mulaw_3k4.wav": "PSTN G.711 narrowband simulation (300-3400 Hz cutoff + 8-bit ITU-T mu-law companding)",
        "ch12_aec_echo_bleed.wav": "Chromium Bug 687574 unreferenced WebAudio echo bleed (far-end TTS leaking into mic before barge-in)",
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        sig = scaled_signals[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        entry: dict = {
            "filename": fname,
            "group": "voice_transport_client_suite",
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": shared_gain,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": descriptions[fname],
        }
        if fname == "ch12_clean_16k_wideband.wav":
            entry["fricative_band_ratio_pct"] = round(100.0 * fric_clean, 3)
        elif fname == "ch12_loss5_zerofill.wav":
            entry["lost_frames"] = int(loss_zero["n_lost_frames"])
            entry["total_frames"] = int(loss_zero["n_frames"])
            entry["snr_db"] = round(float(loss_zero["snr_db"]), 3)
            entry["lsd_db"] = round(float(loss_zero["lsd_db"]), 3)
            entry["boundary_click_mse"] = round(float(loss_zero["boundary_click_mse"]), 6)
        elif fname == "ch12_loss5_linear_plc.wav":
            entry["lost_frames"] = int(loss_plc["n_lost_frames"])
            entry["total_frames"] = int(loss_plc["n_frames"])
            entry["snr_db"] = round(float(loss_plc["snr_db"]), 3)
            entry["lsd_db"] = round(float(loss_plc["lsd_db"]), 3)
            entry["boundary_click_mse"] = round(float(loss_plc["boundary_click_mse"]), 6)
        elif fname == "ch12_bluetooth_hfp_cvsd_8k.wav":
            entry["fricative_band_ratio_pct"] = round(100.0 * fric_hfp, 4)
            entry["fricative_survival_vs_clean_pct"] = round(100.0 * fric_hfp / max(fric_clean, 1e-12), 3)
            entry["snr_vs_wideband_db"] = round(sqnr_db(clean_wb, hfp_cvsd), 3)
        elif fname == "ch12_pstn_g711_mulaw_3k4.wav":
            entry["fricative_band_ratio_pct"] = round(100.0 * fric_pstn, 4)
            entry["fricative_survival_vs_clean_pct"] = round(100.0 * fric_pstn / max(fric_clean, 1e-12), 3)
            entry["snr_vs_wideband_db"] = round(sqnr_db(clean_wb, pstn_mulaw), 3)
        elif fname == "ch12_aec_echo_bleed.wav":
            entry["far_only_frames"] = int(aec_bleed_res["far_only_frames"])
            entry["false_barge_in_frames"] = int(aec_bleed_res["false_barge_in_frames"])
            entry["false_barge_in_rate"] = round(float(aec_bleed_res["false_barge_in_rate"]), 4)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch12",
        "generator": "codes/chapters/ch12/examples/generate_ch12_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "voice_transport_client_suite": shared_gain,
        },
        "diagnostics": {
            "plc_snr_gain_db": round(float(loss_plc["snr_db"]) - float(loss_zero["snr_db"]), 3),
            "plc_click_reduction_pct": round(
                100.0 * (1.0 - float(loss_plc["boundary_click_mse"]) / max(float(loss_zero["boundary_click_mse"]), 1e-12)),
                2,
            ),
            "pstn_fricative_survival_pct": round(100.0 * fric_pstn / max(fric_clean, 1e-12), 3),
            "hfp_fricative_survival_pct": round(100.0 * fric_hfp / max(fric_clean, 1e-12), 3),
            "aec_bleed_false_barge_in_rate": round(float(aec_bleed_res["false_barge_in_rate"]), 4),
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


def format_listening_guide() -> str:
    """Return structured blind-listening guide & timestamps for all 6 Chapter 12 WAVs."""
    lost, changed, all_edges, visible = _loss_guide_metrics()
    return "\n".join(
        [
            "=== Chapter 12 Blind-Listening Guide (Mono 16 kHz, 2.56 s, shared explicit export gain) ===",
            "  Tip: Use closed-back headphones at fixed volume; all 6 files share one gain so loudness differences reflect real signal physics.",
            "",
            "[Group 1: Clean 16 kHz Wideband Reference & 4.4-6.8 kHz Fricative Onsets]",
            "  File: ch12_clean_16k_wideband.wav",
            "  1. Five vowel syllables sit at 0.08-0.50 s (/i/), 0.56-0.98 s (/a/), 1.06-1.48 s (/e/), 1.56-1.98 s (/o/), and 2.06-2.48 s (/u/) on a 132 Hz pitch contour.",
            "  2. Focus on the crisp 95 ms sibilant hiss ('s'/'f' burst in 4.4-6.8 kHz) leading EVERY syllable onset — this is your high-frequency reference anchor.",
            "",
            "[Group 2: Opus 5% Bursty 20 ms Packet Loss — Naive Zero-Fill vs. Causal Linear PLC]",
            "  Files: ch12_loss5_zerofill.wav -> ch12_loss5_linear_plc.wav (identical drop mask)",
            "  1. In ch12_loss5_zerofill.wav, listen for sharp broadband pops/clicks and choppy 20-40 ms silent holes slicing across the sustained vowels.",
            f"  2. Switch to ch12_loss5_linear_plc.wav. The mask selects {lost} frames, including {lost-changed} silent ones. "
            f"Zero-fill changes {changed} PCM frames. Boundary click MSE drops {all_edges[1]:.2f}% on all {all_edges[0]} edges "
            f"and {visible[1]:.2f}% on the {visible[0]} edges of changed frames.",
            "  3. Notice this requires zero lookahead beyond the past 20 ms frame (Ch. 12 §12.2.4, Eq. 12-8, E12-05).",
            "",
            "[Group 3: Narrowband Fricative Destruction — Bluetooth HFP CVSD vs. PSTN G.711 mu-law]",
            "  Files: ch12_clean_16k_wideband.wav -> ch12_bluetooth_hfp_cvsd_8k.wav -> ch12_pstn_g711_mulaw_3k4.wav",
            "  1. Compare each syllable's first 95 ms (0.08, 0.56, 1.06, 1.56, 2.06 s) against the clean reference: the 300-3400 Hz brick-wall wipes out ~100% of 4.4-6.8 kHz fricative energy.",
            "  2. Between the two narrowband codecs, ch12_bluetooth_hfp_cvsd_8k.wav sounds fuzzier and grittier due to CVSD slope-overload & granular noise, whereas ch12_pstn_g711_mulaw_3k4.wav is cleaner on low-level vowels thanks to ITU-T mu-law logarithmic companding (+17.5 dB soft-level SQNR advantage).",
            "  3. This explains why ASR/S2S models mishear 'six/fix' or 'fifty/sixty' over PSTN and Bluetooth HFP hands-free headsets (Ch. 12 §12.2.4 & §12.3.3, Eq. 12-9, E12-06/E12-07).",
            "",
            "[Group 4: Chromium Bug 687574 Unreferenced WebAudio AEC Echo Bleed]",
            "  File: ch12_aec_echo_bleed.wav",
            "  1. From 0.10-1.92 s, a higher-pitched far-end agent voice (225 Hz) bleeds straight into the microphone capture at a 24 ms room delay because WebAudio output bypassed WebRTC AEC3.",
            "  2. At 1.56-2.46 s, the lower-pitched near-end user (132 Hz) barges in over the tail of the agent echo, creating double-talk between 1.56 s and 1.94 s.",
            "  3. Before 1.56 s, the near-end user is completely silent — yet a naive energy VAD fires false self-barge-ins on the leaked agent TTS (Ch. 12 §12.3.3, Eq. 12-12, E12-08).",
            "",
            "Self-check: Can you hear the 95 ms sibilant hiss disappear completely in Group 3, and tell the exact second when the near-end user enters over the leaked far-end voice in Group 4?",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening guide and exit")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide())
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch12 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    diag = manifest["diagnostics"]
    print(
        f"  PLC gain={diag['plc_snr_gain_db']:+.3f} dB | click_drop={diag['plc_click_reduction_pct']:.2f}% "
        f"| PSTN fric={diag['pstn_fricative_survival_pct']:.3f}% | AEC false_barge={diag['aec_bleed_false_barge_in_rate']:.2%}"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<32} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
