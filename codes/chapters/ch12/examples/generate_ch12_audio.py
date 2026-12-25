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
import html
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

from codes.chapters.audio_inputs import fade_edges, generator_inputs, input_digests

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


def synthesize_all_ch12_assets() -> tuple[dict[str, bytes], dict]:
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


# Backward-compatible alias for legacy callers (ISS-P2-03).
synthesize_all_ch10_assets = synthesize_all_ch12_assets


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
    wav_bytes_map, manifest = synthesize_all_ch12_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch12_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def _is_inside_canonical_audio_dir(target: Path) -> bool:
    """Return True if target resolves inside any canonical chapter or assets audio dir."""
    resolved = target.resolve()
    repo_root = Path(__file__).resolve().parents[4]
    protected: list[Path] = [(repo_root / "assets" / "audio").resolve()]
    chapters_root = repo_root / "codes" / "chapters"
    if chapters_root.is_dir():
        for audio_dir in chapters_root.glob("*/audio"):
            protected.append(audio_dir.resolve())
    for p in protected:
        if resolved == p or resolved.is_relative_to(p):
            return True
    return False


def _render_custom_plc_html(manifest: dict) -> str:
    """Render an offline bilingual HTML comparison page (zero external CDN, zero auto-start)."""
    params = manifest["custom_parameters"]
    diag = manifest["diagnostics"]
    files = manifest["files"]
    shared_gain = manifest["shared_group_gains"]["custom_plc_comparison"]

    loss_pct = params["loss_rate"] * 100.0
    burst_pct = params["burst_prob"] * 100.0

    rows_html = []
    for entry in files:
        fname = html.escape(entry["filename"])
        snr = f"{entry['snr_db']:.3f}" if "snr_db" in entry else "-"
        lsd = f"{entry['lsd_db']:.3f}" if "lsd_db" in entry else "-"
        click_mse = f"{entry['boundary_click_mse']:.6f}" if "boundary_click_mse" in entry else "-"
        lost_f = str(entry["lost_frames"]) if "lost_frames" in entry else "0"
        rows_html.append(
            f"<tr>"
            f"<td><code>{fname}</code></td>"
            f"<td>{entry['rms_dbfs']:.2f}</td>"
            f"<td>{entry['peak_dbfs']:.2f}</td>"
            f"<td>{lost_f}</td>"
            f"<td>{snr}</td>"
            f"<td>{lsd}</td>"
            f"<td>{click_mse}</td>"
            f"</tr>"
        )
    table_rows = "\n      ".join(rows_html)

    cards_html = []
    label_map = {
        "custom_clean_16k_wideband.wav": (
            "1. 16 kHz 宽带干净参考",
            "1. Clean 16 kHz Wideband Reference",
        ),
        "custom_loss_zerofill.wav": (
            "2. 丢包补零（Zero-Fill）",
            "2. Packet Loss with Zero-Fill",
        ),
        "custom_loss_linear_plc.wav": (
            "3. 因果线性 PLC 修复",
            "3. Causal Linear PLC Concealment",
        ),
    }
    for entry in files:
        fname = entry["filename"]
        zh_lbl, en_lbl = label_map.get(fname, (fname, fname))
        ef = html.escape(fname)
        cards_html.append(
            f'<div class="card">'
            f'<h3><span class="zh">{html.escape(zh_lbl)}</span>'
            f'<span class="en">{html.escape(en_lbl)}</span></h3>'
            f'<audio controls preload="metadata" src="{ef}"></audio>'
            f'<div class="meta"><code>{ef}</code> | '
            f'RMS {entry["rms_dbfs"]:.2f} dBFS | Peak {entry["peak_dbfs"]:.2f} dBFS | '
            f'gain={entry["export_gain"]:.6f}</div>'
            f"</div>"
        )
    cards = "\n    ".join(cards_html)

    return f"""<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Ch.12 Custom PLC Comparison</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 920px; margin: 24px auto; padding: 0 16px; color: #1f2937; background: #f9fafb; }}
    .topbar {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
    .lang-btn {{ padding: 6px 12px; border: 1px solid #9ca3af; background: #fff; border-radius: 6px; cursor: pointer; font-size: 14px; }}
    .lang-btn.active {{ background: #1d4ed8; color: #fff; border-color: #1d4ed8; }}
    .vol-warn {{ background: #fef3c7; border: 1px solid #d97706; color: #92400e; padding: 10px 14px; border-radius: 8px; margin: 14px 0; font-weight: 600; }}
    .summary {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; }}
    .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; }}
    .card h3 {{ margin: 0 0 8px 0; font-size: 16px; }}
    audio {{ width: 100%; }}
    .meta {{ margin-top: 6px; font-size: 12px; color: #4b5563; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; overflow: hidden; font-size: 13px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
    th {{ background: #f3f4f6; }}
    html[data-lang="zh"] .en {{ display: none; }}
    html[data-lang="en"] .zh {{ display: none; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h1>
      <span class="zh">第 12 章 自定义丢包与 PLC 对比</span>
      <span class="en">Chapter 12 Custom Packet-Loss &amp; PLC Comparison</span>
    </h1>
    <div>
      <button id="btn-zh" class="lang-btn" type="button" onclick="setLang('zh')">中文</button>
      <button id="btn-en" class="lang-btn" type="button" onclick="setLang('en')">English</button>
    </div>
  </div>

  <div class="vol-warn">
    <span class="zh">音量安全提示：请先将耳机或扬声器音量调低后再点击播放；三条音轨共享同一导出增益（{shared_gain:.6f}），无逐文件峰值归一化。</span>
    <span class="en">Volume Safety Warning: Lower your headphone or speaker volume before playing. All three tracks share one export gain ({shared_gain:.6f}) with zero per-file peak normalization.</span>
  </div>

  <div class="summary">
    <span class="zh">参数：丢包率 {loss_pct:.1f}%（burst_prob={burst_pct:.1f}%，20 ms 帧，seed={params['seed']}）| 实际丢帧：{diag['lost_frames']} / {diag['total_frames']} | PLC SNR 增益：{diag['plc_snr_gain_db']:+.3f} dB | 边界爆音 MSE 降幅：{diag['plc_click_reduction_pct']:.2f}%</span>
    <span class="en">Parameters: loss_rate={loss_pct:.1f}% (burst_prob={burst_pct:.1f}%, 20 ms frame, seed={params['seed']}) | Lost frames: {diag['lost_frames']} / {diag['total_frames']} | PLC SNR gain: {diag['plc_snr_gain_db']:+.3f} dB | Boundary click MSE reduction: {diag['plc_click_reduction_pct']:.2f}%</span>
  </div>

  {cards}

  <h2>
    <span class="zh">客观声学指标（无人类主观 MOS 评分）</span>
    <span class="en">Measured Objective Diagnostics (Zero Human MOS Scores)</span>
  </h2>
  <table>
    <thead>
      <tr>
        <th>File</th>
        <th>RMS (dBFS)</th>
        <th>Peak (dBFS)</th>
        <th>Lost Frames</th>
        <th>SNR (dB)</th>
        <th>LSD (dB)</th>
        <th>Boundary Click MSE</th>
      </tr>
    </thead>
    <tbody>
      {table_rows}
    </tbody>
  </table>

  <script>
    function setLang(lang) {{
      var chosen = (lang === 'en') ? 'en' : 'zh';
      document.documentElement.setAttribute('data-lang', chosen);
      document.documentElement.setAttribute('lang', chosen);
      document.getElementById('btn-zh').classList.toggle('active', chosen === 'zh');
      document.getElementById('btn-en').classList.toggle('active', chosen === 'en');
    }}
    (function() {{
      var q = new URLSearchParams(window.location.search).get('lang');
      setLang(q === 'en' ? 'en' : 'zh');
    }})();
  </script>
</body>
</html>
"""


def generate_custom_plc_audio(
    *,
    loss_rate: float,
    burst_prob: float,
    output_dir: Path,
) -> dict:
    """Synthesize deterministic custom packet-loss & PLC comparison bundle."""
    v_a = [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)]
    v_i = [(270.0, 70.0), (2290.0, 120.0), (3010.0, 190.0)]
    v_e = [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)]
    v_u = [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)]
    v_o = [(570.0, 85.0), (840.0, 105.0), (2410.0, 175.0)]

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
    loss_zero = simulate_packet_loss_plc(
        clean_wb,
        sample_rate=SAMPLE_RATE,
        frame_ms=20.0,
        loss_rate=loss_rate,
        burst_prob=burst_prob,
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

    faded_raw = {
        "custom_clean_16k_wideband.wav": fade_edges(clean_wb, SAMPLE_RATE),
        "custom_loss_zerofill.wav": fade_edges(loss_zero["signal"], SAMPLE_RATE),
        "custom_loss_linear_plc.wav": fade_edges(loss_plc["signal"], SAMPLE_RATE),
    }
    global_peak = max(float(np.max(np.abs(s))) for s in faded_raw.values())
    shared_gain = round(0.85 / max(global_peak, 1e-12), 6)
    if global_peak * shared_gain > 0.999:
        shared_gain = math.floor((0.999 / global_peak) * 1e6) / 1e6

    descriptions = {
        "custom_clean_16k_wideband.wav": "Clean 16 kHz wideband speech reference (20 ms squared-sine endpoint fades)",
        "custom_loss_zerofill.wav": f"Opus 20 ms packet loss (loss_rate={loss_rate}, burst_prob={burst_prob}) with naive zero-fill",
        "custom_loss_linear_plc.wav": f"Identical packet-loss mask (loss_rate={loss_rate}, burst_prob={burst_prob}) repaired via causal linear PLC",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    files_meta: list[dict] = []
    for fname, raw_sig in faded_raw.items():
        sig = raw_sig * shared_gain
        peak_lin = float(np.max(np.abs(sig)))
        if peak_lin > 0.999:
            raise ValueError(f"peak_linear exceeded 0.999 for {fname}: {peak_lin:.6f}")
        wav_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        _atomic_write_bytes(output_dir / fname, wav_bytes)
        rms_db, peak_db = _signal_stats(sig)
        entry: dict = {
            "filename": fname,
            "group": "custom_plc_comparison",
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": shared_gain,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "peak_linear": round(peak_lin, 6),
            "bytes": len(wav_bytes),
            "sha256": hashlib.sha256(wav_bytes).hexdigest(),
            "description": descriptions[fname],
        }
        if fname == "custom_loss_zerofill.wav":
            entry["lost_frames"] = int(loss_zero["n_lost_frames"])
            entry["total_frames"] = int(loss_zero["n_frames"])
            entry["snr_db"] = round(float(loss_zero["snr_db"]), 3)
            entry["lsd_db"] = round(float(loss_zero["lsd_db"]), 3)
            entry["boundary_click_mse"] = round(float(loss_zero["boundary_click_mse"]), 6)
        elif fname == "custom_loss_linear_plc.wav":
            entry["lost_frames"] = int(loss_plc["n_lost_frames"])
            entry["total_frames"] = int(loss_plc["n_frames"])
            entry["snr_db"] = round(float(loss_plc["snr_db"]), 3)
            entry["lsd_db"] = round(float(loss_plc["lsd_db"]), 3)
            entry["boundary_click_mse"] = round(float(loss_plc["boundary_click_mse"]), 6)
        files_meta.append(entry)

    zero_mse = float(loss_zero["boundary_click_mse"])
    plc_mse = float(loss_plc["boundary_click_mse"])
    click_reduction_pct = (
        round(100.0 * (1.0 - plc_mse / zero_mse), 2) if zero_mse > 1e-12 else 0.0
    )
    lost_frames = int(loss_zero["n_lost_frames"])
    total_frames = int(loss_zero["n_frames"])

    manifest = {
        "schema_version": "1.0",
        "chapter": "ch12",
        "mode": "custom_parameterized",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "license": "MIT (original deterministic mathematical synthesis; zero third-party recordings)",
        "generator": "codes/chapters/ch12/examples/generate_ch12_audio.py",
        "generator_inputs": input_digests(INPUTS),
        "custom_parameters": {
            "loss_rate": loss_rate,
            "burst_prob": burst_prob,
            "frame_ms": 20.0,
            "seed": SEED,
        },
        "shared_group_gains": {
            "custom_plc_comparison": shared_gain,
        },
        "diagnostics": {
            "lost_frames": lost_frames,
            "total_frames": total_frames,
            "effective_loss_rate": round(lost_frames / max(total_frames, 1), 4),
            "zerofill_snr_db": round(float(loss_zero["snr_db"]), 3),
            "plc_snr_db": round(float(loss_plc["snr_db"]), 3),
            "plc_snr_gain_db": round(float(loss_plc["snr_db"]) - float(loss_zero["snr_db"]), 3),
            "zerofill_boundary_click_mse": round(zero_mse, 6),
            "plc_boundary_click_mse": round(plc_mse, 6),
            "plc_click_reduction_pct": click_reduction_pct,
        },
        "files": files_meta,
    }
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    _atomic_write_bytes(output_dir / "index.html", _render_custom_plc_html(manifest).encode("utf-8"))
    return manifest


def format_listening_guide(lang: str = "zh") -> str:
    """Return structured blind-listening guide & timestamps for all 6 Chapter 10 (package ch12) WAVs."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    lost, changed, all_edges, visible = _loss_guide_metrics()
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 10 Blind-Listening Guide (Mono 16 kHz, 2.56 s, shared explicit export gain) ===",
                "  Tip: Use closed-back headphones at fixed volume; all 6 files share one gain so loudness differences reflect real signal physics.",
                "",
                "[Group 1: Clean 16 kHz Wideband Reference & 4.4-6.8 kHz Fricative Onsets]",
                "  File: ch12_clean_16k_wideband.wav",
                "  1. Five vowel syllables sit at 0.08-0.50 s (/i/), 0.56-0.98 s (/a/), 1.06-1.48 s (/e/), 1.56-1.98 s (/o/), and 2.06-2.48 s (/u/) on a 132 Hz pitch contour.",
                "  2. Focus on the crisp 95 ms sibilant hiss ('s'/'f' burst in 4.4-6.8 kHz) leading EVERY syllable onset -- this is your high-frequency reference anchor.",
                "",
                "[Group 2: Opus 5% Bursty 20 ms Packet Loss -- Naive Zero-Fill vs. Causal Linear PLC]",
                "  Files: ch12_loss5_zerofill.wav -> ch12_loss5_linear_plc.wav (identical drop mask)",
                "  1. In ch12_loss5_zerofill.wav, listen for sharp broadband pops/clicks and choppy 20-40 ms silent holes slicing across the sustained vowels.",
                f"  2. Switch to ch12_loss5_linear_plc.wav. The mask selects {lost} frames, including {lost-changed} silent ones. "
                f"Zero-fill changes {changed} PCM frames. Boundary click MSE drops {all_edges[1]:.2f}% on all {all_edges[0]} edges "
                f"and {visible[1]:.2f}% on the {visible[0]} edges of changed frames.",
                "  3. Notice this requires zero lookahead beyond the past 20 ms frame (Ch. 10 §10.2.4, Eq. 10-8, E10-05).",
                "",
                "[Group 3: Narrowband Fricative Destruction -- Bluetooth HFP CVSD vs. PSTN G.711 mu-law]",
                "  Files: ch12_clean_16k_wideband.wav -> ch12_bluetooth_hfp_cvsd_8k.wav -> ch12_pstn_g711_mulaw_3k4.wav",
                "  1. Compare each syllable's first 95 ms (0.08, 0.56, 1.06, 1.56, 2.06 s) against the clean reference: the 300-3400 Hz brick-wall wipes out ~100% of 4.4-6.8 kHz fricative energy.",
                "  2. Between the two narrowband codecs, ch12_bluetooth_hfp_cvsd_8k.wav sounds fuzzier and grittier due to CVSD slope-overload & granular noise, whereas ch12_pstn_g711_mulaw_3k4.wav is cleaner on low-level vowels thanks to ITU-T mu-law logarithmic companding (+17.5 dB soft-level SQNR advantage).",
                "  3. This explains why ASR/S2S models mishear 'six/fix' or 'fifty/sixty' over PSTN and Bluetooth HFP hands-free headsets (Ch. 10 §10.2.4 & §10.3.3, Eq. 10-9, E10-06/E10-07).",
                "",
                "[Group 4: Chromium Bug 687574 Unreferenced WebAudio AEC Echo Bleed]",
                "  File: ch12_aec_echo_bleed.wav",
                "  1. From 0.10-1.92 s, a higher-pitched far-end agent voice (225 Hz) bleeds straight into the microphone capture at a 24 ms room delay because WebAudio output bypassed WebRTC AEC3.",
                "  2. At 1.56-2.46 s, the lower-pitched near-end user (132 Hz) barges in over the tail of the agent echo, creating double-talk between 1.56 s and 1.94 s.",
                "  3. Before 1.56 s, the near-end user is completely silent -- yet a naive energy VAD fires false self-barge-ins on the leaked agent TTS (Ch. 10 §10.3.3, Eq. 10-12, E10-08).",
                "",
                "Self-check: Can you hear the 95 ms sibilant hiss disappear completely in Group 3, and tell the exact second when the near-end user enters over the leaked far-end voice in Group 4?",
            ]
        )
    return "\n".join(
        [
            "=== 第 10 章盲听指南（单声道 16 kHz，2.56 s，共享显式导出增益）===",
            "  提示：请佩戴封闭式耳机并固定音量；全部 6 条文件共享同一增益，响度差异反映真实信号物理特性。",
            "",
            "[Group 1：16 kHz 宽带干净参考与 4.4-6.8 kHz 擦音起音]",
            "  文件：ch12_clean_16k_wideband.wav",
            "  1. 五个元音音节位于 0.08-0.50 s (/i/)、0.56-0.98 s (/a/)、1.06-1.48 s (/e/)、1.56-1.98 s (/o/) 与 2.06-2.48 s (/u/)，基频轮廓约 132 Hz。",
            "  2. 重点关注每个音节起音前 95 ms 的清脆齿擦音（4.4-6.8 kHz 的 's'/'f' 爆发），这是后续对比的高频参考锚点。",
            "",
            "[Group 2：Opus 5% 突发 20 ms 丢包 -- 朴素补零对比因果线性 PLC]",
            "  文件：ch12_loss5_zerofill.wav -> ch12_loss5_linear_plc.wav（完全相同的丢包掩码）",
            "  1. 在 ch12_loss5_zerofill.wav 中留意切碎持续元音的尖锐宽带爆音与 20-40 ms 静音空洞。",
            f"  2. 切换至 ch12_loss5_linear_plc.wav。掩码共选中 {lost} 帧，其中 {lost-changed} 帧原本为静音。"
            f"补零实际改动了 {changed} 个 PCM 帧。边界爆音 MSE 在全部 {all_edges[0]} 条边界上降低 {all_edges[1]:.2f}%，"
            f"在发生改动的 {visible[0]} 条边界上降低 {visible[1]:.2f}%。",
            "  3. 该修复仅需上一个 20 ms 帧，零前瞻延迟（第 10 章 §10.2.4，式 10-8，E10-05）。",
            "",
            "[Group 3：窄带擦音毁灭 -- 蓝牙 HFP CVSD 对比 PSTN G.711 mu-law]",
            "  文件：ch12_clean_16k_wideband.wav -> ch12_bluetooth_hfp_cvsd_8k.wav -> ch12_pstn_g711_mulaw_3k4.wav",
            "  1. 将每个音节前 95 ms（0.08、0.56、1.06、1.56、2.06 s）与干净参考对比：300-3400 Hz 砖墙滤波抹除了约 100% 的 4.4-6.8 kHz 擦音能量。",
            "  2. 两种窄带编解码中，ch12_bluetooth_hfp_cvsd_8k.wav 因 CVSD 斜率过载与颗粒噪声更粗糙，而 ch12_pstn_g711_mulaw_3k4.wav 凭借 ITU-T mu-law 对数压扩在弱音段更清晰（+17.5 dB 弱电平 SQNR 优势）。",
            "  3. 这解释了为何 ASR/S2S 在 PSTN 与蓝牙免提耳机上容易混淆 'six/fix' 或 'fifty/sixty'（第 10 章 §10.2.4 与 §10.3.3，式 10-9，E10-06/E10-07）。",
            "",
            "[Group 4：Chromium Bug 687574 未引用 WebAudio AEC 回声泄露]",
            "  文件：ch12_aec_echo_bleed.wav",
            "  1. 在 0.10-1.92 s 内，高音调远端代理语音（225 Hz）因 WebAudio 输出绕过 WebRTC AEC3 而以 24 ms 房间延迟直接泄露进麦克风。",
            "  2. 在 1.56-2.46 s 内，低音调近端用户（132 Hz）在远端回声尾段打断切入，在 1.56-1.94 s 形成双讲。",
            "  3. 1.56 s 之前近端用户完全静音，但朴素能量 VAD 会对泄露的代理 TTS 误触发自打断（第 10 章 §10.3.3，式 10-12，E10-08）。",
            "",
            "自检：你能否听出 Group 3 中 95 ms 擦音嘶嘶声完全消失，并在 Group 4 中准确指出近端用户切入的时刻？",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print structured blind-listening guide and exit")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument(
        "--custom-loss-rate",
        type=float,
        default=None,
        help="Custom Opus 20 ms frame packet loss rate in [0.0, 0.40] for parameterized tweak-and-listen mode.",
    )
    parser.add_argument(
        "--custom-burst-prob",
        type=float,
        default=None,
        help="Custom bursty loss continuation probability in [0.0, 0.80] (default: 0.35 when custom mode is enabled).",
    )
    parser.add_argument(
        "--custom-out",
        type=Path,
        default=None,
        help="Output directory for custom parameterized bundle (must be outside canonical audio dirs).",
    )
    args = parser.parse_args(argv)

    custom_requested = (
        args.custom_loss_rate is not None
        or args.custom_burst_prob is not None
        or args.custom_out is not None
    )
    if custom_requested:
        if args.check:
            parser.error("--check cannot be combined with --custom-* flags")
        loss_rate = 0.05 if args.custom_loss_rate is None else args.custom_loss_rate
        burst_prob = 0.35 if args.custom_burst_prob is None else args.custom_burst_prob
        if not math.isfinite(loss_rate) or not (0.0 <= loss_rate <= 0.40):
            parser.error("--custom-loss-rate must be a finite float in [0.0, 0.40]")
        if not math.isfinite(burst_prob) or not (0.0 <= burst_prob <= 0.80):
            parser.error("--custom-burst-prob must be a finite float in [0.0, 0.80]")
        custom_out = (
            args.custom_out
            if args.custom_out is not None
            else Path(tempfile.gettempdir()) / "omni_custom_audio" / "ch12"
        )
        if _is_inside_canonical_audio_dir(custom_out):
            parser.error("--custom-out must not resolve inside canonical codes/chapters/*/audio or assets/audio")
        manifest = generate_custom_plc_audio(
            loss_rate=loss_rate,
            burst_prob=burst_prob,
            output_dir=custom_out,
        )
        diag = manifest["diagnostics"]
        print(
            f"[OK] Generated custom ch12 PLC bundle (3 WAVs + MANIFEST.json + index.html) in {custom_out}"
        )
        print(
            f"  loss_rate={loss_rate} burst_prob={burst_prob} lost_frames={diag['lost_frames']}/{diag['total_frames']} "
            f"| PLC gain={diag['plc_snr_gain_db']:+.3f} dB | click_drop={diag['plc_click_reduction_pct']:.2f}%"
        )
        return 0

    if args.guide:
        print(format_listening_guide(lang=args.lang))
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
