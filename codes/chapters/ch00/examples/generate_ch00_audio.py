"""Generate deterministic Chapter 0 listening WAVs, or verify them read-only.

Run from the repository root:
    .venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio
    .venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check
    .venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --guide

--check compares generator inputs, MANIFEST.json metadata, and exact WAV byte
content without creating or modifying any files.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.core.math_foundations import pcm_sqnr_db  # noqa: E402
from codes.chapters.ch00.io_contracts import (  # noqa: E402
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    validate_parent_chain,
)

SEED = 2026
DEFAULT_AUDIO_DIR = ROOT / "codes" / "chapters" / "ch00" / "audio"

INPUTS = [
    "codes/chapters/ch00/examples/generate_ch00_audio.py",
    "codes/chapters/ch00/core/math_foundations.py",
    "codes/chapters/ch00/io_contracts.py",
]

EXPECTED_WAVS = (
    "ch00_alias_clean_16k.wav",
    "ch00_alias_folded_4k.wav",
    "ch00_pcm_16bit.wav",
    "ch00_pcm_4bit_quant.wav",
)


def _fade_envelope(n_samples: int, sample_rate: int, fade_s: float = 0.02) -> np.ndarray:
    """Squared-sine fade-in and fade-out envelope (endpoints included)."""
    env = np.ones(n_samples, dtype=np.float64)
    n_fade = min(int(round(fade_s * sample_rate)), n_samples // 4)
    if n_fade > 1:
        ramp = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n_fade, dtype=np.float64)) ** 2
        env[:n_fade] = ramp
        env[-n_fade:] = ramp[::-1]
    return env


def _encode_pcm16_wav(signal: np.ndarray, sample_rate: int, export_gain: float) -> tuple[bytes, dict]:
    """Encode a 1D float64 waveform with explicit shared export_gain into PCM16 WAV bytes."""
    scaled = np.asarray(signal, dtype=np.float64) * float(export_gain)
    if not np.all(np.isfinite(scaled)):
        raise ValueError("Waveform contains non-finite values")
    peak_linear = float(np.max(np.abs(scaled)))
    if peak_linear > 0.999:
        raise ValueError(f"Shared export gain causes clipping (peak={peak_linear:.4f})")
    pcm_int = np.clip(np.rint(scaled * 32768.0), -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_int.tobytes())
    blob = buf.getvalue()
    quant_float = pcm_int.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(quant_float ** 2)))
    peak = float(np.max(np.abs(quant_float)))
    stats = {
        "sample_rate_hz": int(sample_rate),
        "channels": 1,
        "sample_width_bytes": 2,
        "n_samples": int(pcm_int.size),
        "duration_s": round(pcm_int.size / float(sample_rate), 6),
        "export_gain": float(export_gain),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
        "byte_size": len(blob),
    }
    return blob, stats


def _quantize_uniform_pcm(signal: np.ndarray, bits: int) -> np.ndarray:
    """Two's-complement uniform B-bit PCM quantization on [-1, 1] (no dither)."""
    half_levels = 2 ** (bits - 1)
    step = 1.0 / half_levels  # delta_q = 2 / 2^B
    codes = np.clip(np.rint(signal / step), -half_levels, half_levels - 1)
    return codes * step


def _synthesize_chirp_16k(duration_s: float = 2.0, fs: int = 16000) -> np.ndarray:
    """Linear frequency sweep 400 Hz -> 3600 Hz at 16 kHz (crosses 4 kHz Nyquist at t=1.0 s)."""
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    f_start = 400.0
    f_end = 3600.0
    sweep_rate = (f_end - f_start) / duration_s
    phase = 2.0 * np.pi * (f_start * t + 0.5 * sweep_rate * (t ** 2))
    x = np.sin(phase) * _fade_envelope(n, fs, fade_s=0.02)
    return x


def _synthesize_vowel_phrase_16k(duration_s: float = 2.0, fs: int = 16000) -> np.ndarray:
    """Deterministic speech-like harmonic vowel sequence with pitch contour for PCM SQNR demo."""
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    vowels = [(730.0, 1090.0, 2440.0), (270.0, 2290.0, 3010.0), (300.0, 870.0, 2240.0)]
    f0 = 150.0 + 25.0 * np.sin(2.0 * np.pi * 1.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / fs
    seg = np.clip(t / (duration_s / len(vowels)), 0.0, len(vowels) - 1e-6)
    i0 = np.floor(seg).astype(int)
    i1 = np.minimum(i0 + 1, len(vowels) - 1)
    alpha = 0.5 * (1.0 - np.cos(np.pi * (seg - i0)))
    f1 = np.array([vowels[i][0] for i in i0]) * (1.0 - alpha) + np.array([vowels[i][0] for i in i1]) * alpha
    f2 = np.array([vowels[i][1] for i in i0]) * (1.0 - alpha) + np.array([vowels[i][1] for i in i1]) * alpha
    f3 = np.array([vowels[i][2] for i in i0]) * (1.0 - alpha) + np.array([vowels[i][2] for i in i1]) * alpha

    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 22):
        hf = h * f0
        amp = (
            1.0 / np.sqrt(1.0 + ((hf - f1) / 45.0) ** 2)
            + 0.7 / np.sqrt(1.0 + ((hf - f2) / 60.0) ** 2)
            + 0.4 / np.sqrt(1.0 + ((hf - f3) / 80.0) ** 2)
        ) / math.sqrt(h)
        sig += amp * np.sin(h * phase)

    # Gentle dynamic contour so listener hears quantization noise in both loud and soft passages
    contour = (0.35 + 0.65 * (np.sin(np.pi * t / duration_s) ** 2)) * _fade_envelope(n, fs, fade_s=0.02)
    sig = sig * contour
    sig /= float(np.max(np.abs(sig)))
    return sig


def _reconstruct_decimated_sinc(decimated: np.ndarray, factor: int, fs_out: int) -> np.ndarray:
    """Ideal bandlimited sinc DAC reconstruction of naive decimated samples into a universal WAV rate.

    Preserves the exact Nyquist aliasing foldover produced by sampling at fs_out / factor
    (e.g., 4000 Hz sampling folds 2600 Hz -> 1400 Hz) while storing the waveform in a
    universal 16000 Hz browser-compatible PCM16 WAV container without ZOH imaging buzz.
    """
    n_out = int(decimated.size * factor)
    up = np.zeros(n_out, dtype=np.float64)
    up[::factor] = float(factor) * decimated
    spec = np.fft.rfft(up)
    freqs = np.fft.rfftfreq(n_out, d=1.0 / fs_out)
    nyquist_sim = 0.5 * (fs_out / factor)
    # Brick-wall cutoff right at simulated Nyquist with tiny 10 Hz cosine taper to avoid Gibbs ringing
    taper_start = nyquist_sim - 10.0
    mask = np.ones_like(freqs)
    in_taper = (freqs > taper_start) & (freqs < nyquist_sim)
    mask[in_taper] = 0.5 * (1.0 + np.cos(math.pi * (freqs[in_taper] - taper_start) / 10.0))
    mask[freqs >= nyquist_sim] = 0.0
    return np.fft.irfft(spec * mask, n=n_out)


def prepare_exports() -> tuple[dict[str, tuple[bytes, dict]], dict[str, dict]]:
    """Build all 4 Chapter 0 synthetic WAV payloads and group metadata deterministically."""
    alias_gain = 0.50
    pcm_gain = 0.65

    # Group 1: Nyquist sampling vs naive 4x decimation aliasing (same shared export gain)
    # Reconstructed via ideal 2 kHz sinc DAC into a universal 16 kHz WAV container for browser compatibility
    chirp_16k = _synthesize_chirp_16k(duration_s=2.0, fs=16000)
    chirp_4k_decim = chirp_16k[::4]
    chirp_4k_aliased_16k = _reconstruct_decimated_sinc(chirp_4k_decim, factor=4, fs_out=16000)

    blob_clean_16k, info_clean_16k = _encode_pcm16_wav(chirp_16k, 16000, alias_gain)
    blob_folded_4k, info_folded_4k = _encode_pcm16_wav(chirp_4k_aliased_16k, 16000, alias_gain)
    info_clean_16k.update({
        "group": "aliasing_nyquist",
        "description": "400 Hz to 3600 Hz linear chirp sampled cleanly at 16 kHz (Nyquist 8 kHz).",
    })
    info_folded_4k.update({
        "group": "aliasing_nyquist",
        "simulated_sampling_rate_hz": 4000,
        "reconstruction": "ideal_sinc_lpf_2000hz_to_16khz_container",
        "description": (
            "Naive 4x decimation to 4 kHz (Nyquist 2 kHz) without anti-aliasing filter, sinc-reconstructed into a "
            "universal 16 kHz WAV container; 2000-3600 Hz folds cleanly back down to 2000-400 Hz (e.g., 2600 Hz -> 1400 Hz)."
        ),
    })

    # Group 2: 16-bit vs 4-bit uniform PCM quantization (same shared export gain)
    phrase_ref = _synthesize_vowel_phrase_16k(duration_s=2.0, fs=16000)
    phrase_16bit = _quantize_uniform_pcm(phrase_ref, bits=16)
    phrase_4bit = _quantize_uniform_pcm(phrase_ref, bits=4)

    sig_pow = float(np.mean(phrase_ref ** 2))
    err_16 = float(np.mean((phrase_ref - phrase_16bit) ** 2))
    err_4 = float(np.mean((phrase_ref - phrase_4bit) ** 2))
    sqnr_16_meas = 10.0 * math.log10(sig_pow / max(err_16, 1e-18))
    sqnr_4_meas = 10.0 * math.log10(sig_pow / max(err_4, 1e-18))

    blob_pcm16, info_pcm16 = _encode_pcm16_wav(phrase_16bit, 16000, pcm_gain)
    blob_pcm4, info_pcm4 = _encode_pcm16_wav(phrase_4bit, 16000, pcm_gain)
    info_pcm16.update({
        "group": "pcm_bitdepth_sqnr",
        "quant_bits": 16,
        "theoretical_fullscale_sine_sqnr_db": round(pcm_sqnr_db(16), 2),
        "measured_sqnr_db": round(sqnr_16_meas, 2),
        "description": "Speech-like formant phrase quantized to 16-bit uniform PCM.",
    })
    info_pcm4.update({
        "group": "pcm_bitdepth_sqnr",
        "quant_bits": 4,
        "theoretical_fullscale_sine_sqnr_db": round(pcm_sqnr_db(4), 2),
        "measured_sqnr_db": round(sqnr_4_meas, 2),
        "description": "Same phrase quantized to 4-bit (16-level) uniform PCM and stored in 16-bit WAV at identical export gain.",
    })

    groups = {
        "aliasing_nyquist": {
            "export_gain": alias_gain,
            "normalization": "shared_group_gain_no_per_file_peak_norm",
            "signal": "2.0 s linear chirp 400 Hz -> 3600 Hz with 20 ms squared-sine fade",
        },
        "pcm_bitdepth_sqnr": {
            "export_gain": pcm_gain,
            "normalization": "shared_group_gain_no_per_file_peak_norm",
            "signal": "2.0 s 3-vowel harmonic formant phrase at 16 kHz with dynamic contour",
            "crest_factor_db": round(20.0 * math.log10(1.0 / math.sqrt(sig_pow)), 2),
        },
    }
    files = {
        "ch00_alias_clean_16k.wav": (blob_clean_16k, info_clean_16k),
        "ch00_alias_folded_4k.wav": (blob_folded_4k, info_folded_4k),
        "ch00_pcm_16bit.wav": (blob_pcm16, info_pcm16),
        "ch00_pcm_4bit_quant.wav": (blob_pcm4, info_pcm4),
    }
    return files, groups


def build_manifest(files: dict[str, tuple[bytes, dict]], groups: dict[str, dict]) -> dict:
    records = []
    for filename in EXPECTED_WAVS:
        blob, info = files[filename]
        records.append({
            "file": filename,
            "chapter": "ch00",
            "sha256": hashlib.sha256(blob).hexdigest(),
            **info,
        })
    return {
        "schema_version": 1,
        "chapter": "ch00",
        "seed": SEED,
        "origin": "original deterministic mathematical synthesis (pure NumPy)",
        "environment": {
            "backend": "pure_numpy",
            "float_dtype": "float64",
            "pcm_format": "int16_le",
        },
        "rights": "Original mathematical synthesis under repository MIT license; no third-party recordings.",
        "pcm": "signed little-endian 16-bit, round-to-nearest-even; no dither; shared per-group export gain",
        "listening": "Start at low device volume. No automatic playback. Controlled pedagogical synthesis only.",
        "generator_inputs": {
            rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            for rel in INPUTS
        },
        "groups": groups,
        "files": records,
    }


def generate(destination: Path = DEFAULT_AUDIO_DIR, check: bool = False) -> dict:
    if type(check) is not bool:
        raise ValueError("check must be bool")
    destination = validate_parent_chain(destination)
    expected_members = set(EXPECTED_WAVS) | {"MANIFEST.json"}
    validate_asset_directory(destination, expected_members, check=check)

    files, groups = prepare_exports()
    manifest = build_manifest(files, groups)
    manifest_path = destination / "MANIFEST.json"

    if check:
        if not manifest_path.is_file():
            raise ValueError("MANIFEST.json is missing; run generator without --check")
        actual_manifest = strict_json_loads(manifest_path.read_bytes())
        if not same_metadata(actual_manifest, manifest):
            raise ValueError("MANIFEST.json differs from expected deterministic metadata")
        for filename, (expected_blob, _) in files.items():
            wav_path = destination / filename
            if not wav_path.is_file() or wav_path.read_bytes() != expected_blob:
                raise ValueError(f"WAV byte content differs: {filename}")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        for filename, (blob, _) in files.items():
            (destination / filename).write_bytes(blob)
        manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        strict_json_loads(manifest_text)
        manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")

    try:
        dest_label = destination.relative_to(ROOT).as_posix()
    except ValueError:
        dest_label = destination.as_posix()

    return {
        "destination": dest_label,
        "files": len(files),
        "groups": len(groups),
        "total_wav_bytes": sum(len(blob) for blob, _ in files.values()),
        "checked": check,
    }


def _is_canonical_audio_dir(path: Path) -> bool:
    resolved = path.resolve()
    assets_audio = (ROOT / "assets" / "audio").resolve()
    if resolved == assets_audio or assets_audio in resolved.parents:
        return True
    chapters_root = (ROOT / "codes" / "chapters").resolve()
    if chapters_root in resolved.parents:
        rel_parts = resolved.relative_to(chapters_root).parts
        if "audio" in rel_parts:
            return True
    return False


def _simulate_sampling_rate_16k(signal_16k: np.ndarray, target_sr: int, fs_out: int = 16000) -> np.ndarray:
    """Simulate naive sampling at target_sr (Hz) and ideal bandlimited sinc reconstruction to fs_out."""
    if target_sr >= fs_out:
        return signal_16k.copy()
    if fs_out % target_sr == 0:
        factor = fs_out // target_sr
        return _reconstruct_decimated_sinc(signal_16k[::factor], factor=factor, fs_out=fs_out)
    n_out = signal_16k.size
    duration_s = n_out / float(fs_out)
    n_decim = max(2, int(round(duration_s * target_sr)))
    t_decim = np.arange(n_decim, dtype=np.float64) / float(target_sr)
    t_orig = np.arange(n_out, dtype=np.float64) / float(fs_out)
    decim = np.interp(t_decim, t_orig, signal_16k)
    # Zero-order place on nearest 16 kHz sample scaled by density ratio, then brick-wall LPF at target_sr / 2
    up = np.zeros(n_out, dtype=np.float64)
    idx = np.clip(np.rint(t_decim * fs_out).astype(int), 0, n_out - 1)
    np.add.at(up, idx, decim * (float(fs_out) / float(target_sr)))
    spec = np.fft.rfft(up)
    freqs = np.fft.rfftfreq(n_out, d=1.0 / fs_out)
    nyquist_sim = 0.5 * float(target_sr)
    taper_start = max(0.0, nyquist_sim - 10.0)
    mask = np.ones_like(freqs)
    in_taper = (freqs > taper_start) & (freqs < nyquist_sim)
    mask[in_taper] = 0.5 * (1.0 + np.cos(math.pi * (freqs[in_taper] - taper_start) / max(nyquist_sim - taper_start, 1e-6)))
    mask[freqs >= nyquist_sim] = 0.0
    return np.fft.irfft(spec * mask, n=n_out)


def _render_custom_html_player(chapter: str, title_zh: str, title_en: str, entries: list[dict], params: dict) -> str:
    """Render a self-contained offline bilingual HTML player (zero CDN, zero auto-start, .vol-warn)."""
    cards_html = []
    rows_html = []
    for e in entries:
        fname = html.escape(e["filename"])
        grp = html.escape(e["group"])
        desc = html.escape(e["description"])
        metric_pairs = [
            f"rms={e['rms_dbfs']:.2f} dBFS",
            f"peak={e['peak_dbfs']:.2f} dBFS",
            f"gain={e['export_gain']:.4f}",
        ]
        for k in ("simulated_sampling_rate_hz", "quant_bits", "measured_sqnr_db", "theoretical_fullscale_sine_sqnr_db"):
            if k in e:
                metric_pairs.append(f"{k}={e[k]}")
        metrics_str = html.escape(", ".join(metric_pairs))
        cards_html.append(
            f'<div class="card"><div class="meta"><strong>{fname}</strong> <span class="tag">{grp}</span></div>'
            f'<p class="desc">{desc}</p>'
            f'<audio controls preload="metadata" src="{fname}"></audio>'
            f'<div class="metrics">{metrics_str}</div></div>'
        )
        rows_html.append(
            f"<tr><td>{fname}</td><td>{grp}</td><td>{e['export_gain']:.4f}</td>"
            f"<td>{e['rms_dbfs']:.2f}</td><td>{e['peak_dbfs']:.2f}</td>"
            f"<td>{metrics_str}</td></tr>"
        )
    params_json = html.escape(json.dumps(params, ensure_ascii=False))
    return f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>{html.escape(chapter.upper())} Custom Audio Lab</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1e293b;background:#f8fafc;line-height:1.5}}
header{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}}
h1{{font-size:1.35rem;margin:0}}
button{{padding:6px 12px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer}}
.vol-warn{{background:#fef3c7;border-left:4px solid #d97706;padding:10px 14px;border-radius:4px;margin-bottom:16px;font-size:0.95rem}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px;margin-bottom:12px}}
.meta{{display:flex;justify-content:space-between;align-items:center;gap:8px}}
.tag{{font-size:0.75rem;background:#e0f2fe;color:#0369a1;padding:2px 8px;border-radius:999px}}
.desc{{margin:6px 0;font-size:0.9rem;color:#475569}}
.metrics{{font-family:ui-monospace,monospace;font-size:0.8rem;color:#334155;margin-top:6px}}
audio{{width:100%;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#fff;margin-top:16px;font-size:0.85rem}}
th,td{{border:1px solid #e2e8f0;padding:6px 8px;text-align:left}}
th{{background:#f1f5f9}}
</style>
</head>
<body>
<header>
<h1 id="page-title">{html.escape(title_zh)}</h1>
<button id="lang-btn" type="button">English</button>
</header>
<div class="vol-warn" id="vol-warn">安全提示：请先将设备音量调低再手动点击播放；本页不启用自动播放，所有对比音轨共用组内导出增益。</div>
<p class="desc"><strong id="param-label">参数：</strong><code>{params_json}</code></p>
{''.join(cards_html)}
<h2 id="tbl-title" style="font-size:1.05rem;margin-top:20px">实测物理指标表</h2>
<table>
<thead><tr><th>File</th><th>Group</th><th>Gain</th><th>RMS (dBFS)</th><th>Peak (dBFS)</th><th>Measured Metrics</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table>
<script>
(function(){{
  var qs = new URLSearchParams(window.location.search);
  var lang = qs.get("lang") === "en" ? "en" : "zh";
  var copy = {{
    zh: {{
      title: {json.dumps(title_zh, ensure_ascii=False)},
      btn: "English",
      warn: "安全提示：请先将设备音量调低再手动点击播放；本页不启用自动播放，所有对比音轨共用组内导出增益。",
      param: "参数：",
      tbl: "实测物理指标表"
    }},
    en: {{
      title: {json.dumps(title_en, ensure_ascii=False)},
      btn: "中文",
      warn: "Safety notice: Start at low device volume before clicking play. Playback is manual-click only and all paired tracks share one group export gain.",
      param: "Parameters: ",
      tbl: "Measured Physical Metrics"
    }}
  }};
  function apply(){{
    var c = copy[lang];
    document.documentElement.lang = lang;
    document.getElementById("page-title").textContent = c.title;
    document.getElementById("lang-btn").textContent = c.btn;
    document.getElementById("vol-warn").textContent = c.warn;
    document.getElementById("param-label").textContent = c.param;
    document.getElementById("tbl-title").textContent = c.tbl;
  }}
  document.getElementById("lang-btn").addEventListener("click", function(){{
    lang = lang === "zh" ? "en" : "zh";
    apply();
  }});
  apply();
}})();
</script>
</body>
</html>
"""


def generate_custom_ch00(
    out_dir: Path,
    *,
    custom_sr: int | None,
    custom_bits: int | None,
) -> dict:
    """Generate parameterized ch00 trial WAVs, MANIFEST.json, and offline bilingual index.html."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if custom_sr is None and custom_bits is None:
        custom_sr = 4000
        custom_bits = 4

    alias_gain = 0.50
    pcm_gain = 0.65
    files_written: list[dict] = []
    shared_gains: dict[str, float] = {}

    if custom_sr is not None:
        chirp_16k = _synthesize_chirp_16k(duration_s=2.0, fs=16000)
        chirp_trial = _simulate_sampling_rate_16k(chirp_16k, custom_sr, fs_out=16000)
        chirp_trial = chirp_trial * _fade_envelope(chirp_trial.size, 16000, fade_s=0.02)
        peak_pair = max(float(np.max(np.abs(chirp_16k))), float(np.max(np.abs(chirp_trial))), 1e-12)
        gain_alias = alias_gain if peak_pair * alias_gain <= 0.999 else round(0.95 / peak_pair, 6)
        shared_gains["aliasing_nyquist"] = gain_alias

        ref_name = "ref_baseline.wav"
        trial_name = f"custom_alias_{custom_sr}hz.wav"
        for fname, sig, desc, extra in (
            (
                ref_name,
                chirp_16k,
                "Baseline 16 kHz linear chirp (400 Hz -> 3600 Hz, Nyquist 8 kHz).",
                {"simulated_sampling_rate_hz": 16000},
            ),
            (
                trial_name,
                chirp_trial,
                f"Simulated naive sampling at {custom_sr} Hz (Nyquist {custom_sr / 2.0:.1f} Hz), sinc-reconstructed into 16 kHz WAV.",
                {"simulated_sampling_rate_hz": int(custom_sr)},
            ),
        ):
            blob, stats = _encode_pcm16_wav(sig, 16000, gain_alias)
            (out_dir / fname).write_bytes(blob)
            entry = {
                "filename": fname,
                "group": "aliasing_nyquist",
                "sample_rate": 16000,
                "channels": 1,
                "sample_width_bytes": 2,
                "n_samples": stats["n_samples"],
                "duration_s": stats["duration_s"],
                "export_gain": stats["export_gain"],
                "rms_dbfs": stats["rms_dbfs"],
                "peak_dbfs": stats["peak_dbfs"],
                "bytes": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
                "description": desc,
                **extra,
            }
            files_written.append(entry)

    if custom_bits is not None:
        phrase_ref = _synthesize_vowel_phrase_16k(duration_s=2.0, fs=16000)
        phrase_16 = _quantize_uniform_pcm(phrase_ref, bits=16)
        phrase_q = _quantize_uniform_pcm(phrase_ref, bits=custom_bits)
        sig_pow = float(np.mean(phrase_ref ** 2))
        sqnr_16 = 10.0 * math.log10(sig_pow / max(float(np.mean((phrase_ref - phrase_16) ** 2)), 1e-18))
        sqnr_q = 10.0 * math.log10(sig_pow / max(float(np.mean((phrase_ref - phrase_q) ** 2)), 1e-18))
        shared_gains["pcm_bitdepth_sqnr"] = pcm_gain

        ref_pcm_name = "ref_baseline.wav" if custom_sr is None else "ref_pcm_16bit.wav"
        trial_pcm_name = f"custom_pcm_{custom_bits}bit.wav"
        for fname, sig, bits_v, sqnr_v, desc in (
            (
                ref_pcm_name,
                phrase_16,
                16,
                sqnr_16,
                "Baseline 16-bit uniform PCM speech-like vowel phrase.",
            ),
            (
                trial_pcm_name,
                phrase_q,
                int(custom_bits),
                sqnr_q,
                f"Custom {custom_bits}-bit ({2 ** custom_bits}-level) uniform PCM stored in 16-bit WAV at shared gain.",
            ),
        ):
            blob, stats = _encode_pcm16_wav(sig, 16000, pcm_gain)
            (out_dir / fname).write_bytes(blob)
            entry = {
                "filename": fname,
                "group": "pcm_bitdepth_sqnr",
                "sample_rate": 16000,
                "channels": 1,
                "sample_width_bytes": 2,
                "n_samples": stats["n_samples"],
                "duration_s": stats["duration_s"],
                "export_gain": stats["export_gain"],
                "rms_dbfs": stats["rms_dbfs"],
                "peak_dbfs": stats["peak_dbfs"],
                "bytes": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
                "description": desc,
                "quant_bits": bits_v,
                "theoretical_fullscale_sine_sqnr_db": round(pcm_sqnr_db(bits_v), 2),
                "measured_sqnr_db": round(sqnr_v, 2),
            }
            files_written.append(entry)

    custom_params = {
        "custom_sr": custom_sr,
        "custom_bits": custom_bits,
    }
    manifest = {
        "schema_version": "1.0",
        "chapter": "ch00",
        "mode": "custom_parameterized",
        "seed": SEED,
        "sample_rate": 16000,
        "license": "MIT (original deterministic mathematical synthesis; zero third-party recordings)",
        "generator": "codes/chapters/ch00/examples/generate_ch00_audio.py",
        "generator_inputs": {
            rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            for rel in INPUTS
        },
        "custom_parameters": custom_params,
        "shared_group_gains": shared_gains,
        "files": files_written,
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    strict_json_loads(manifest_text)
    (out_dir / "MANIFEST.json").write_text(manifest_text, encoding="utf-8", newline="\n")

    html_doc = _render_custom_html_player(
        chapter="ch00",
        title_zh="第 0 章参数化音频实验台：采样混叠与均匀 PCM 量化",
        title_en="Chapter 0 Parameterized Audio Lab: Aliasing & Uniform PCM Quantization",
        entries=files_written,
        params=custom_params,
    )
    (out_dir / "index.html").write_text(html_doc, encoding="utf-8", newline="\n")
    return {
        "destination": out_dir.as_posix(),
        "mode": "custom_parameterized",
        "files": len(files_written),
        "custom_parameters": custom_params,
    }


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening guides for both Chapter 0 audio pairs."""
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 0 Blind-Listening Guide (Shared Per-Group Gain, Universal 16 kHz WAVs) ===",
                "",
                "[Group 1: Nyquist Sampling vs. 4 kHz Aliasing Foldover]",
                "  Files: ch00_alias_clean_16k.wav -> ch00_alias_folded_4k.wav",
                "  1. Play ch00_alias_clean_16k.wav first, then ch00_alias_folded_4k.wav, keeping your eyes on the exact midpoint t = 1.00 s (and t = 1.38 s where 2600 Hz folds to 1400 Hz).",
                "  2. Listen for the pitch rising continuously across 0.00-2.00 s in the clean 16 kHz sweep, whereas in ch00_alias_folded_4k.wav it bounces off the 2000 Hz Nyquist wall at 1.00 s and glides downward back to 400 Hz.",
                "  3. Any energy above fs/2 folds irreversibly into lower frequencies unless low-pass filtered before downsampling, setting the physical front-end boundary for every speech/audio encoder.",
                "",
                "[Group 2: 16-bit vs. 4-bit Uniform PCM Quantization Noise]",
                "  Files: ch00_pcm_16bit.wav -> ch00_pcm_4bit_quant.wav",
                "  1. Play ch00_pcm_16bit.wav then ch00_pcm_4bit_quant.wav at identical volume, focusing especially on the quiet phrase onset (0.00-0.45 s) and quiet fade-out (1.55-2.00 s).",
                "  2. Hear the smooth clean vowels of 16-bit PCM turn gritty with harsh granular buzz and crackling hiss during soft passages under 4-bit (16-level) uniform quantization.",
                "  3. Raw uniform PCM loses ~6 dB SQNR per dropped bit (~72 dB gap here), motivating Chapter 3's learned neural codecs (RVQ/FSQ) that achieve high fidelity at <1 kbps instead of raw 64 kbps 4-bit PCM.",
            ]
        )
    return "\n".join(
        [
            "=== 第 0 章盲听导览指南（组内共享导出增益，通用 16 kHz WAV） ===",
            "",
            "【第 1 组：奈奎斯特采样 vs. 4 kHz 混叠折叠】",
            "  文件：ch00_alias_clean_16k.wav -> ch00_alias_folded_4k.wav",
            "  1. 先播放 ch00_alias_clean_16k.wav，再播放 ch00_alias_folded_4k.wav，紧盯中点 t = 1.00 s（以及 t = 1.38 s 处 2600 Hz 折叠回 1400 Hz）。",
            "  2. 干净的 16 kHz 扫频在 0.00-2.00 s 内音高持续上升；而 ch00_alias_folded_4k.wav 在 1.00 s 撞上 2000 Hz 奈奎斯特墙后折返下降回 400 Hz。",
            "  3. 降采样前若不先做抗混叠低通滤波，超过 fs/2 的能量将不可逆地折入低频，这是所有语音与音频编码器的物理前端边界。",
            "",
            "【第 2 组：16-bit vs. 4-bit 均匀 PCM 量化噪声】",
            "  文件：ch00_pcm_16bit.wav -> ch00_pcm_4bit_quant.wav",
            "  1. 固定相同音量先后播放 ch00_pcm_16bit.wav 与 ch00_pcm_4bit_quant.wav，重点聆听轻声起音（0.00-0.45 s）与轻声尾音（1.55-2.00 s）。",
            "  2. 16-bit PCM 的元音平滑干净；4-bit（16 级）均匀量化在轻声段会出现刺耳的颗粒嗡鸣与沙沙底噪。",
            "  3. 原始均匀 PCM 每减少 1 bit 损失约 6 dB SQNR（此处相差约 72 dB），这直接催生了第 3 章的神经音频编解码器（RVQ/FSQ），以 <1 kbps 替代原始 64 kbps 的 4-bit PCM。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--check", action="store_true", help="Read-only verification without writing")
    parser.add_argument("--guide", action="store_true", help="Print concise 3-sentence blind-listening instructions")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (default: zh)")
    parser.add_argument("--custom-sr", type=int, default=None, help="Simulated sampling rate in Hz [2000, 16000]")
    parser.add_argument("--custom-bits", type=int, default=None, help="Uniform PCM bit depth [2, 16]")
    parser.add_argument("--custom-out", type=Path, default=None, help="Output directory for custom trial WAVs/MANIFEST/index.html")
    args = parser.parse_args(argv)

    has_custom = (args.custom_sr is not None) or (args.custom_bits is not None) or (args.custom_out is not None)
    if args.check and has_custom:
        parser.error("--check verifies canonical assets only and cannot be combined with --custom-* flags.")
    if has_custom:
        if args.custom_sr is not None and not (2000 <= args.custom_sr <= 16000):
            parser.error(f"--custom-sr must be in [2000, 16000] Hz (got {args.custom_sr}).")
        if args.custom_bits is not None and not (2 <= args.custom_bits <= 16):
            parser.error(f"--custom-bits must be in [2, 16] bits (got {args.custom_bits}).")
        default_tmp = Path(tempfile.gettempdir()) / "omni_custom_audio" / "ch00"
        out_dir = (args.custom_out or default_tmp).resolve()
        if _is_canonical_audio_dir(out_dir):
            parser.error(
                "Refusing to write --custom-* trial WAVs into canonical repository audio directory; "
                "pass a /tmp or scratch path via --custom-out."
            )
        summary = generate_custom_ch00(out_dir, custom_sr=args.custom_sr, custom_bits=args.custom_bits)
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if args.guide:
        print(format_listening_guide(lang=args.lang))
        return 0
    summary = generate(args.output, check=args.check)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
