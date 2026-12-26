---
name: omni-audio-lab-authoring
description: >-
  Guides authoring, updating, and verifying the 18 real-audio masters
  (assets/audio/real_voice/downloaded/), 9 LibriVox human voice clips, 18
  real-master-derived audio suites (112 comparison WAVs; 139 bundled WAVs
  total), and 14 offline bilingual browser tools (6 Labs + 8 Sims). Activate
  when modifying audio generators, WAV manifests, real-voice assets, listening
  walkthroughs, or HTML labs/sims. Do not use for matplotlib figures, chapter
  evidence sync, or PDF/CI releases.
---

# Omni Audio & Browser Lab Authoring Runbook

Ground truth: **18** bundled real-audio master clips (`assets/audio/real_voice/downloaded/`, `2.22 MiB`) + **9** standalone LibriVox real human voice clips (`assets/audio/real_voice/`, `0.66 MiB`) + **18** deterministic audio suites (**112** shared-gain comparison WAVs across **36** groups: **108** real-master-derived + **4** pure physical-mechanism probes) = **139** total bundled WAV clips + **16** planned CC0/CC-BY-4.0 real-anchor specs; local HTTP `206` preview server (`scripts/serve_site.py`) & compact waveform peak bundle (`assets/audio/audio_peaks.json`, **77.1 KiB**, built by `scripts/build_audio_peaks.py` and copied to `site/assets/audio_peaks.json` & `site_en/assets/audio_peaks.json`); semantic chapter router (`omni_lab.py` backed by `book_manifest:code_pkg`); **14** offline bilingual interactive browser tools (**6** full labs `assets/readme/lab/lab01..lab06_*.html`: 1 WebAudio `AudioContext` + 4 PCM16 WAV-Blob + 1 pure Canvas + **8** chapter micro-simulators `assets/readme/lab/sim01..sim16_*.html`; all **14** tools verified by `assets/readme/lab/export-labs.mjs` and `assets/readme/lab/check-labs-browser.mjs`).

## 1. Real-Master-Derived Comparison WAVs (18 Generators, 112 WAVs)

Generators live at `codes/chapters/ch*/examples/generate_ch*_audio.py` and write WAVs + `MANIFEST.json` under `codes/chapters/ch*/audio/` (**108** clips deterministically processed from the 18 real-audio masters + **4** pure physical-mechanism probes = **112** comparison WAVs; **139** bundled WAVs total).

All 18 suites record generator input digests (including referenced real-audio master files under `assets/audio/real_voice/downloaded/` so missing or modified masters fail `--check` immediately) and support **both** module invocation (`.venv/bin/python -m codes.chapters.chNN.examples.generate_chNN_audio --check`) and direct script execution **without setting `PYTHONPATH`** (`.venv/bin/python codes/chapters/chNN/examples/generate_chNN_audio.py --check`). Chapter 0 lists explicit inputs; the other 17 use `codes/chapters/audio_inputs.py` to follow local imports and real-master dependencies. Run each generator’s `--check` after changing shared code or real-audio masters.

Mandatory contracts when authoring audio:

- **Zero GPU & deterministic**: pure NumPy only, fixed `SEED`, every generator and `core/*.py` dependency listed in `INPUTS` (hashed into `MANIFEST.json`).
- **Shared `export_gain` per comparison group (`36` groups total)**: NEVER apply per-file peak normalization—every clip in a comparison group MUST share one explicit `export_gain` so loudness, attenuation, and quantization contrasts remain faithfully audible.
- **PCM16 bounds & click-free fades**: compute in `float64`, verify finite values and `peak_linear <= 0.999` (zero clipping), apply squared-sine fade-in/out (`sin(0.5 * pi * t)^2`, default `0.02 s`) at clip endpoints, encode 16-bit PCM WAV.
- **Required CLI modes**:
  - Default (no flag): regenerate WAVs and `MANIFEST.json`.
  - `--check`: read-only check of `INPUTS` digests, `MANIFEST.json` metadata, and exact WAV bytes (must never create or modify files).
  - `--guide --lang {zh,en}`: print structured bilingual listening walkthrough (`--lang en` MUST emit 0 CJK across all 18 generators).
  - `--custom-*` (6 suites: `ch00`, `ch03`, `ch05`, `ch12`, `ch13`, `ch15`): export shared-gain baseline/tweaked A/B 16 kHz PCM16 WAVs, `MANIFEST.json` (`sha256` & `bytes`, zero fabricated `mos` keys), and offline zero-CDN `index.html` (no `autoplay`, `.vol-warn` present) to `--custom-out` (e.g., `/tmp/omni_custom_audio/<ch>`). Refuse out-of-range values and canonical `audio/` destinations with exit code `2`.
- **Local HTTP `206 Partial Content` preview & waveform seeking (`scripts/serve_site.py` + `assets/audio/audio_peaks.json`)**:
  - Always serve local audio/site previews through `scripts/serve_site.py` (serves from repo root with strict path allowlist so `../codes/` and `../figures/` resolve cleanly, enforces RFC 9110 `Range` `206 Partial Content` seeking, returns `416` on out-of-bounds ranges, and blocks path traversal with `403`).
  - Regenerate the compact 160-point envelope index (`assets/audio/audio_peaks.json`, currently **77.1 KiB** / `< 180 KiB` ceiling across all 139 bundled WAVs, published to `site/assets/audio_peaks.json` & `site_en/assets/audio_peaks.json` during site builds) via `scripts/build_audio_peaks.py` whenever any WAV changes; interactive Canvas waveforms use this bundle for click-to-seek playback and MUST remain strictly Web-only (never embedded into PDF builds). Both `assets/audio/audio_peaks.json` and the shared lab runtime `assets/readme/lab/lab_core.{css,js}` are governed by the `scripts/stage_pages.py` packaging whitelist—keep them present and synced when staging Pages.
- **Chapter routing (`omni_lab.py` & `book_manifest:code_pkg`)**:
  - Preserve underlying legacy directory paths (`codes/chapters/ch*/audio/` and `examples/generate_ch*_audio.py`) for backward compatibility; resolve modern 26-chapter IDs through `scripts/book_manifest.json` (`code_pkg`) and the unified CLI wrapper `omni_lab.py` (under `scripts/`).
- **Overview & handbook table sync**: whenever clip counts, filenames, or suites change, update the 18-row listening map in BOTH `chapters/00_overview.md` and `chapters_en/00_overview.md` (`§4`, `<a id="audio-assets"></a>`), and keep `codes/chapters/ch00/research{,_en}/05_exercises_audio_and_labs.md` (`HB-05`) and `docs/audio-listening.md` synchronized.
- **Downstream filename & digest pins**:
  - `scripts/replay_duplex.py --check reports/replay_duplex.json` pins all **10** `ch11` stereo WAVs (`codes/chapters/ch11/audio/ch11_01..10_*.wav` and `codes/chapters/ch11/audio/MANIFEST.json`).
  - `scripts/listening_panel.py` hardcodes **8** paired WAV filenames across `ch02`/`ch03`/`ch12`/`ch19`: `ch02_vowel_clean.wav`, `ch02_stft_cola_recon.wav`, `ch03_rvq_q1_50bps.wav`, `ch03_rvq_q4_200bps.wav`, `ch12_loss5_zerofill.wav`, `ch12_loss5_linear_plc.wav`, `ch19_mandarin_4tones_collapsed.wav`, and `ch19_mandarin_4tones_clean.wav`.

## 2. Real Human Voice Clips & Planned Anchors

- `assets/audio/real_voice/downloaded/` holds **18** bundled real-audio master clips (`10` voice + `8` scenes, `2.22 MiB`), and `assets/audio/real_voice/` holds **9** standalone LibriVox Public Domain Mark 1.0 clips (`rv_001..003_{20,50,80}.wav`, `0.66 MiB`) indexed by `assets/audio/real_voice/MANIFEST.json`; together with the **112** suite WAVs the repository bundles **139** WAV clips total, while **16** additional real-anchor specifications (CC0/CC-BY-4.0) are tracked separately.
- Never re-license third-party audio or strip provenance fields from `MANIFEST.json`.
- Verify real-voice endpoint fade-in/out zeroing, byte-identical RIFF `LIST/INFO` metadata preservation, and manifest SHA-256 hashes via `scripts/apply_real_voice_fade.py --check`, and audit the 112 comparison WAVs + 9 LibriVox recorded clips via `scripts/audit_audio_inventory.py` (pass `--source-dir` to compare archived MP3s with FFmpeg):
  ```bash
  .venv/bin/python scripts/apply_real_voice_fade.py --check
  .venv/bin/python scripts/audit_audio_inventory.py
  .venv/bin/python scripts/audit_audio_inventory.py --json
  ```

## 3. Offline Bilingual Browser Tools: 6 Labs + 8 Micro-Simulators (`assets/readme/lab/`)

All **14** offline interactive tools share the common framework `assets/readme/lab/lab_core.{css,js}` (packaged by `scripts/stage_pages.py`). Across the 14 tools, **6** include interactive audio playback (**Labs 1, 3, 4, 5, 6** + **`sim16_av_lipsync_estop.html`**), while Lab 2 and the remaining 7 micro-simulators are pure Canvas/DOM visualizations:

| Lab File | Audio Mode | Primary Cross-Checked Mechanism |
|---|---|---|
| `lab01_mel_rvq_codec.html` | PCM16 WAV-Blob (`blob:`) | Mel filterbank & RVQ codebook quantization |
| `lab02_delay_pattern_tmrope.html` | Pure Canvas (`hasAudio: false` in `assets/readme/lab/export-labs.mjs`) | Delay pattern & TMRoPE timeline |
| `lab03_flow_matching_ode.html` | PCM16 WAV-Blob (`blob:`) | OT-CFM NFE & CFG formant overshoot |
| `lab04_duplex_latency_bargein.html` | WebAudio `AudioContext` (`BEEP_GAIN <= 0.1`) | Cascaded (1150 ms) vs duplex (320 ms) barge-in |
| `lab05_grpo_diffro_alignment.html` | PCM16 WAV-Blob (`blob:`) | GRPO collapse, GSPO, DiffRO $T_g$, WER reward hacking (displays simulated scores) |
| `lab06_quantization_vram_spatial.html` | PCM16 WAV-Blob (`blob:`) | Outlier kurtosis INT4, hetero quantization, FOA stereo (separates 50k-step ablations from final models and capacity estimates) |

**8 chapter micro-simulators** (`assets/readme/lab/sim*.html`):
- `sim01_math_sampling_stft_rope.html` (visual), `sim02_frontend_mel_rf.html` (visual), `sim04_ctc_rnnt_lattice.html` (visual), `sim09_data_mix_replay.html` (visual), `sim12_wer_cer_mer_diff.html` (visual), `sim13_watermark_privacy.html` (visual), `sim14_masked_diffusion_lm.html` (visual), and `sim16_av_lipsync_estop.html` (audio-enabled — the 6th audio tool alongside Labs 1/3/4/5/6).

Hard invariants for every lab edit:

- **Zero CDN / 100% offline**: NO external `<script src>`, `<link href>`, or `@import` (`http://`, `https://`, or `//`).
- **Zero autoplay**: NO `autoplay` attribute on `<audio>`/`<video>` and NO `AudioContext` oscillator starts during init (`player.paused === true`).
- **Volume-safety banner**: every audio/WebAudio lab MUST render a visible `.vol-warn` volume-safety notice.
- **Key counterexample switch + Tier A / Tier B rigor**: expose a counterexample toggle illustrating the failure mode with shared-gain synthesis. Strictly separate **Tier A** labs (real math/physics kernels cross-checked against Python `core/*.py` and `assets/readme/lab/export-labs.mjs` within `<= 1e-4`—never substitute hardcoded heuristic SNR formulas for real quantization measurements) from **Tier B** phenomenological system models (must display an explicit non-collapsible badge and state assumptions/equations visibly).
- **Dark-theme active-state contrast (`--lab-on-accent` / `pal.onAccent`)**: keep CSS token `--lab-on-accent` in `assets/readme/lab/lab_core.css` (`#FFFFFF` light / `#101419` dark) synchronized with `pal.onAccent` in `assets/readme/lab/lab_core.js` so active controls and highlighted Canvas labels preserve high contrast in dark mode.
- **Console warning/error fail gate (`assets/readme/lab/check-labs-browser.mjs`)**: headless Chrome CDP checks subscribe to both `Runtime.consoleAPICalled` and `Log.entryAdded` at `warning` and `error` levels—any console warning or error fails the run.
- **Locale normalization & strict zero-CJK parity**: `assets/readme/lab/lab_core.js:normalizeLangTag()` normalizes `?lang=en`, `?lang=en-US`, and `?lang=zh-CN` (plus underscore variants) by prefix. When opened with `?lang=en` (or `?lang=en-US`), assert ZERO stray CJK (`\p{Script=Han}`) across ALL **6 Labs + 8 Sims** in BOTH DOM text AND Canvas draw calls; ensure every EN chapter/site link appends `?lang=en`.

## 4. Validation Gates

```bash
# 1. Verify all 18 audio suites (--check incl. real-master dependency digests, direct script execution
#    without PYTHONPATH, and --guide --lang {zh,en})
for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
  .venv/bin/python "$s" --check
  mod="${s%.py}"; mod="${mod//\//.}"
  .venv/bin/python -m "$mod" --check
  .venv/bin/python -m "$mod" --guide --lang zh >/dev/null
  .venv/bin/python -m "$mod" --guide --lang en >/dev/null
done

# 2. Verify real-voice endpoint fades & manifest SHA-256, waveform peaks bundle, 121 tracked clips
#    (112 comparison WAVs: 108 real-master-derived + 4 pure physical-mechanism probes, plus 9 LibriVox
#    recorded clips; the 18 master clips are cataloged separately in assets/audio/real_voice/downloaded/
#    {speech,scene}_sources.json), and ch11 duplex pins
.venv/bin/python scripts/apply_real_voice_fade.py --check
.venv/bin/python scripts/build_audio_peaks.py --check
.venv/bin/python scripts/audit_audio_inventory.py
.venv/bin/python scripts/replay_duplex.py --check reports/replay_duplex.json

# 3. Verify all 14 offline interactive tools (6 labs + 8 micro-simulators) in Node 22+ static/VM harness (0 CDN, 0 autoplay, oracles, 0 EN CJK)
node assets/readme/lab/export-labs.mjs --check --verbose

# 4. Run headless Chrome CDP checks across all 14 interactive tools (6 labs + 8 sims) + full-site HTTP 206 / SVG / interactive verification
node assets/readme/lab/check-labs-browser.mjs
# With scripts/serve_site.py running on 127.0.0.1:8877 (always pass all 3 viewports explicitly):
# node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site/index.html --viewports 1440x900,1280x800,390x844

# 5. Run audio, frontend/tooling, duplex-replay, listening-panel, guardrail & Phase 4 regression unit tests
.venv/bin/python -m unittest tests/test_revision_audio_inventory.py tests/test_frontend_and_audio_tooling.py tests/test_replay_duplex.py tests/test_listening_panel.py tests/test_pedagogical_guardrails.py tests/test_phase4_regressions.py
```
