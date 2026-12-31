---
name: omni-audio-lab-authoring
description: >-
  Guides authoring, updating, and verifying the 162 bundled WAVs (18 real-audio
  masters, 9 LibriVox human clips, 18 suites / 112 comparison WAVs, Audio Pack
  v2 23 dedicated teaching WAVs verified by scripts/audit_audio_v2.py), 120
  real-world benchmark Opus clips (assets/audio/real_bench/MANIFEST_REAL.json,
  20 shared-gain groups guarded by scripts/audit_audio_real_bench.py), waveform
  peaks (assets/audio/audio_peaks.json and
  assets/audio/real_bench/audio_peaks_opus.json), local HTTP 206 preview
  (scripts/serve_site.py), and 18 offline browser HTML files (14 active
  bilingual interactive tools incl. sim21_token_packing_mask_formats.html plus
  4 fused redirect shells sim02/sim14/sim18/sim19). Activate when modifying
  audio generators, WAV/Opus manifests, real-voice assets, listening
  walkthroughs, or HTML labs/sims. Do not use for matplotlib figures, chapter
  evidence sync, or PDF/CI releases.
---

# Omni Audio & Browser Lab Authoring Runbook

Ground truth (`schema/counts_ssot.json`):
- **162 bundled WAV clips**: **18** real-audio master clips (`assets/audio/real_voice/downloaded/`, `2.22 MiB`) + **9** standalone LibriVox real human voice clips (`assets/audio/real_voice/`, `0.66 MiB`) + **18** deterministic audio suites (**112** shared-gain comparison WAVs across **36** groups: **108** real-master-derived + **4** pure physical-mechanism probes) + **Audio Pack v2** (**23** dedicated teaching WAVs under `assets/audio/v2/{hero,scenes}/` — 5 hero + 18 scenes, with `assets/audio/v2/MANIFEST_V2.json` indexing **37** clips incl. **14** reused real masters).
- **120 real-world benchmark Opus clips**: `assets/audio/real_bench/**/*.ogg` (Opus-in-Ogg physical container suffix `*.ogg`) governed by `assets/audio/real_bench/MANIFEST_REAL.json` (**120** clips across **20** shared-gain groups with explicit license provenance) and guarded by Guard N-05 (`scripts/audit_audio_real_bench.py`), strictly isolated from `assets/audio/v2/MANIFEST_V2.json`.
- **Waveform peak bundles & HTTP `206` preview**: `assets/audio/audio_peaks.json` (**282** merged clip entries = **162** WAVs + **120** Opus clips merged from `assets/audio/real_bench/audio_peaks_opus.json`, `< 256 KiB`, built by `scripts/build_audio_peaks.py`), served via `scripts/serve_site.py` (RFC 9110 `206 Partial Content`, `416`, `403`). Updating `assets/audio/real_bench/audio_peaks_opus.json` MUST also be followed by re-running `scripts/build_audio_peaks.py`; because **neither** peak JSON is hashed into `site_source_digest`, always proactively rebuild `site{,_en}/` afterward.
- **18 offline browser HTML files (`assets/readme/lab/`)**: **14 active bilingual interactive tools** (**6** full labs `lab01..lab06` + **8** chapter micro-simulators `sim01, sim04, sim09, sim12, sim13, sim16, sim17, sim21`, incl. `assets/readme/lab/sim21_token_packing_mask_formats.html`; **9** tools include audio and **8** embed Audio Pack v2 WAV strips incl. `sim17`) + **4 `< 1.5 KB` fused redirect shells** (`sim02`, `sim14`, `sim18`, `sim19`), verified by `assets/readme/lab/export-labs.mjs` and `assets/readme/lab/check-labs-browser.mjs`.

## 1. Real-Master-Derived Comparison WAVs (18 Generators, 112 WAVs)

Generators live at `codes/chapters/ch*/examples/generate_ch*_audio.py` and write WAVs + `MANIFEST.json` under `codes/chapters/ch*/audio/` (**108** clips deterministically processed from the 18 real-audio masters + **4** pure physical-mechanism probes = **112** comparison WAVs; **162** bundled WAVs total across the repository).

All 18 suites record generator input digests (including referenced real-audio master files under `assets/audio/real_voice/downloaded/` so missing or modified masters fail `--check` immediately) and support **both** module invocation (`.venv/bin/python -m codes.chapters.chNN.examples.generate_chNN_audio --check`) and direct script execution **without setting `PYTHONPATH`** (`.venv/bin/python codes/chapters/chNN/examples/generate_chNN_audio.py --check`). Chapter 0 lists explicit inputs; the other 17 use `codes/chapters/audio_inputs.py` to follow local imports and real-master dependencies. Run each generator's `--check` after changing shared code or real-audio masters.

Mandatory contracts when authoring audio:

- **Zero GPU & deterministic**: pure NumPy only, fixed `SEED`, every generator and `core/*.py` dependency listed in `INPUTS` (hashed into `MANIFEST.json`).
- **Shared `export_gain` per comparison group (`36` groups total)**: NEVER apply per-file peak normalization—every clip in a comparison group MUST share one explicit `export_gain` so loudness, attenuation, and quantization contrasts remain faithfully audible.
- **PCM16 bounds & click-free fades**: compute in `float64`, verify finite values and `peak_linear <= 0.999` (zero clipping), apply squared-sine fade-in/out (`sin(0.5 * pi * t)^2`, default `0.02 s`) at clip endpoints, encode 16-bit PCM WAV.
- **Required CLI modes**:
  - Default (no flag): regenerate WAVs and `MANIFEST.json`.
  - `--check`: read-only check of `INPUTS` digests, `MANIFEST.json` metadata, and exact WAV bytes (must never create or modify files).
  - `--guide --lang {zh,en}`: print structured bilingual listening walkthrough (`--lang en` MUST emit 0 CJK across all 18 generators).
  - `--custom-*` (6 suites: `ch00`, `ch03`, `ch05`, `ch12`, `ch13`, `ch15`): export shared-gain baseline/tweaked A/B 16 kHz PCM16 WAVs, `MANIFEST.json` (`sha256` & `bytes`, zero fabricated `mos` keys), and offline zero-CDN `index.html` (no `autoplay`, `.vol-warn` present) to `--custom-out`. Refuse out-of-range values and canonical `audio/` destinations with exit code `2`.
- **Local HTTP `206 Partial Content` preview & waveform seeking (`scripts/serve_site.py` + peak bundles)**:
  - Always serve local audio/site previews through `scripts/serve_site.py` (strict path allowlist, RFC 9110 `Range` `206 Partial Content` seeking, `416` on out-of-bounds ranges, `403` on path traversal).
  - Regenerate `assets/audio/audio_peaks.json` (**282** merged entries: **162** WAVs + **120** Opus clips merged from `assets/audio/real_bench/audio_peaks_opus.json`, `< 256 KiB`) via `scripts/build_audio_peaks.py` whenever any WAV OR `assets/audio/real_bench/audio_peaks_opus.json` changes; interactive Canvas waveforms remain strictly Web-only (never embedded into PDF builds). Because **neither** peak JSON is hashed into `site_source_digest`, always re-run `scripts/build_audio_peaks.py` (and `--check`) followed by `scripts/build_site.py` and `scripts/build_site_en.py`. Both peak bundles and `assets/readme/lab/lab_core.{css,js}` are governed by the `scripts/stage_pages.py` packaging whitelist.
  - **Site audio player `AudioParam` contract (`scripts/site_assets/site.js:ensureGainNodeForAudio()`)**: Follow the `AudioParam` exposure & feature-detection guardrails in [`omni-release-and-ci`](../omni-release-and-ci/SKILL.md) §2 (enforced by `tests/test_frontend_and_audio_tooling.py:TestSiteJsAudioAndDepthGuards`).
- **Chapter routing (`scripts/omni_lab.py` & `book_manifest:code_pkg`)**:
  - Preserve underlying legacy directory paths (`codes/chapters/ch*/audio/` and `examples/generate_ch*_audio.py`) for backward compatibility; resolve modern 44-chapter IDs through `scripts/book_manifest.json` (`code_pkg`) and `scripts/omni_lab.py`.
- **Overview & handbook table sync**: whenever clip counts, filenames, or suites change, keep `chapters{,_en}/00_overview.md`, `codes/chapters/ch00/research{,_en}/05_exercises_audio_and_labs.md` (`HB-05`), `docs/audio-listening.md`, and `schema/counts_ssot.json` synchronized.
- **Downstream filename & digest pins**:
  - `scripts/replay_duplex.py --check reports/replay_duplex.json` pins all **10** `ch11` stereo WAVs (`codes/chapters/ch11/audio/ch11_01..10_*.wav` and `codes/chapters/ch11/audio/MANIFEST.json`).
  - `scripts/listening_panel.py` hardcodes **8** paired WAV filenames across `ch02`/`ch03`/`ch12`/`ch19`: `ch02_vowel_clean.wav`, `ch02_stft_cola_recon.wav`, `ch03_rvq_q1_50bps.wav`, `ch03_rvq_q4_200bps.wav`, `ch12_loss5_zerofill.wav`, `ch12_loss5_linear_plc.wav`, `ch19_mandarin_4tones_collapsed.wav`, and `ch19_mandarin_4tones_clean.wav`.

## 2. Real Human Voice Clips, Audio Pack v2 & Real-Bench Opus Library

- **162 bundled WAVs**: `assets/audio/real_voice/downloaded/` (**18** real-audio masters, `2.22 MiB`), `assets/audio/real_voice/` (**9** LibriVox Public Domain Mark 1.0 clips indexed by `assets/audio/real_voice/MANIFEST.json`), `codes/chapters/ch*/audio/` (**112** suite comparison WAVs), and `assets/audio/v2/{hero,scenes}/` (**23** dedicated Audio Pack v2 teaching WAVs: `5` hero + `18` scenes; `assets/audio/v2/MANIFEST_V2.json` indexes **37** clips: **14** reused `real_public_archive` masters, **4** `real_derived_dsp` clips, and **19** MIT-licensed `controlled_tts_demo` teaching tracks explicitly tagged to never masquerade as human recordings).
- **Audio Pack v2 build contract (`scripts/build_audio_pack_v2.py`)**: all 23 newly built WAVs under `assets/audio/v2/{hero,scenes}/` MUST obey `16000 Hz` `pcm_s16le`, RMS in `[-19.5, -16.5] dBFS` (target `-18.0 +/- 1.5 dBFS`), `peak_linear <= 0.85` with zero rail clipping, `15 ms` (240 samples) half-cosine fade-in/out with exact `0` head/tail PCM samples, and strict shared `export_gain` within every comparison `group_id`. `--check` runs offline read-only SHA-256 and byte-length verification using Python stdlib + NumPy only.
- **9 physical acoustic probes (`scripts/audit_audio_v2.py`)**: independently re-computes PCM physics alongside manifest schema (14 required fields), SHA-256, loudness/fade, and license whitelist across `hero_cafe_snr`, `sarcasm_zh`, `sarcasm_en`, `emo_same_text`, `duplex_stereo`, `broadcast_sibilant_hf_4_8khz`, `estop_urgent`, `rhythm_120bpm`, and `av_sync_desync`.
- **120 real-world benchmark Opus clips (`assets/audio/real_bench/MANIFEST_REAL.json`, Guard N-05)**:
  - Stores **120** real-world benchmark Opus-in-Ogg clips (physical container extension `*.ogg` under `assets/audio/real_bench/`) across **20** shared-gain comparison groups with 12 required provenance/license fields per clip and companion envelope peaks at `assets/audio/real_bench/audio_peaks_opus.json`.
  - Audited by `scripts/audit_audio_real_bench.py` (verifies manifest schema, clip existence/SHA-256, shared group `export_gain`, `audio_peaks_opus.json` parity, strict isolation from `assets/audio/v2/MANIFEST_V2.json`, and Gate (6) forward zero-orphan coverage requiring all **120/120** Opus clips to be referenced by chapter prose or browser tools: `coverage=120/120, 0 orphans`).
- Never re-license third-party audio or strip provenance fields from `MANIFEST.json`, `MANIFEST_V2.json`, or `MANIFEST_REAL.json`.
  ```bash
  .venv/bin/python scripts/apply_real_voice_fade.py --check
  .venv/bin/python scripts/audit_audio_inventory.py
  .venv/bin/python scripts/build_audio_pack_v2.py --check
  .venv/bin/python scripts/audit_audio_v2.py
  .venv/bin/python scripts/audit_audio_real_bench.py
  ```

## 3. Offline Bilingual Browser Tools: 14 Active Tools + 4 Fused Redirect Shells (`assets/readme/lab/`)

`assets/readme/lab/` contains **18** HTML files: **14 active bilingual interactive tools** (**6** full labs + **8** chapter micro-simulators, sharing `assets/readme/lab/lab_core.{css,js}` and supporting `?embed=1&tab=<name>`) plus **4 `< 1.5 KB` fused redirect shells** preserving backward-compatible URLs:

| Active Lab File (6 Labs) | Audio Mode | Primary Cross-Checked Mechanism & Absorbed Tabs |
|---|---|---|
| `assets/readme/lab/lab01_mel_rvq_codec.html` | PCM16 WAV-Blob (`blob:`) + Audio Pack v2 strips | Mel filterbank & RVQ codebook quantization |
| `assets/readme/lab/lab02_delay_pattern_tmrope.html` | Pure Canvas (`hasAudio: false`) | Delay pattern & TMRoPE timeline |
| `assets/readme/lab/lab03_flow_matching_ode.html` | PCM16 WAV-Blob (`blob:`) + Audio Pack v2 strips | OT-CFM NFE, CFG formant overshoot & absorbed `mdlm` tab (from `sim14`) |
| `assets/readme/lab/lab04_duplex_latency_bargein.html` | WebAudio `AudioContext` (`BEEP_GAIN <= 0.1`) + Audio Pack v2 stereo strips | Cascaded vs duplex barge-in & absorbed `microscope` tab (from `sim18`) |
| `assets/readme/lab/lab05_grpo_diffro_alignment.html` | PCM16 WAV-Blob (`blob:`) + Audio Pack v2 sarcasm strips | GRPO collapse, GSPO, DiffRO $T_g$, WER reward hacking & absorbed RL step sandbox (from `sim19`) |
| `assets/readme/lab/lab06_quantization_vram_spatial.html` | PCM16 WAV-Blob (`blob:`) + WebAudio StereoPanner | Outlier kurtosis INT4, hetero quantization, FOA stereo & absorbed serving sandbox (from `sim19`) |

**8 active chapter micro-simulators** (`assets/readme/lab/sim*.html`; across all **14** active tools, **9** include audio—`lab01/03/04/05/06` + `sim01/13/16/17`—and **8** embed Audio Pack v2 WAV strips—`lab01/03/04/05` + `sim01/13/16/17`):
- Audio / Audio Pack v2 enabled (4): `assets/readme/lab/sim01_math_sampling_stft_rope.html` (WebAudio aliasing + absorbed `mel_rf` tab & 3 Audio Pack v2 WAV strips from `sim02`), `assets/readme/lab/sim13_watermark_privacy.html` (Audio Pack v2 clean vs +5 dB strips), `assets/readme/lab/sim16_av_lipsync_estop.html` (beat demo + Audio Pack v2 120 BPM & E-stop strips), and `assets/readme/lab/sim17_audio_reasoning_sarcasm.html` (Audio Pack v2 sarcasm/emotion listening strips).
- Visual-only (4): `assets/readme/lab/sim04_ctc_rnnt_lattice.html`, `assets/readme/lab/sim09_data_mix_replay.html`, `assets/readme/lab/sim12_wer_cer_mer_diff.html`, and `assets/readme/lab/sim21_token_packing_mask_formats.html`.

**4 `< 1.5 KB` fused redirect shells** (1-hop compatibility redirect stubs; do NOT add interactive logic here):
- `assets/readme/lab/sim02_frontend_mel_rf.html` -> `sim01_math_sampling_stft_rope.html` (`tab=mel_rf`)
- `assets/readme/lab/sim14_masked_diffusion_lm.html` -> `lab03_flow_matching_ode.html` (`tab=mdlm`)
- `assets/readme/lab/sim18_duplex_timeline_microscope.html` -> `lab04_duplex_latency_bargein.html` (`tab=microscope`)
- `assets/readme/lab/sim19_serving_rl_step_sandbox.html` -> dual-target dispatch to `lab05_grpo_diffro_alignment.html` (RL) / `lab06_quantization_vram_spatial.html` (Serving)

Hard invariants for every active browser tool edit:

- **Zero CDN / 100% offline**: NO external `<script src>`, `<link href>`, or `@import` (`http://`, `https://`, or `//`).
- **Zero autoplay**: NO `autoplay` attribute on `<audio>`/`<video>` and NO `AudioContext` oscillator starts during init (`player.paused === true`).
- **Volume-safety banner**: every audio/WebAudio tool MUST render a visible `.vol-warn` volume-safety notice.
- **Key counterexample switch + Tier A / Tier B rigor**: expose a counterexample toggle illustrating the failure mode with shared-gain synthesis. Strictly separate **Tier A** tools (real math/physics kernels cross-checked against Python within `<= 1e-4`) from **Tier B** phenomenological system models (explicit non-collapsible badge stating assumptions/equations).
- **Dark-theme active-state contrast (`--lab-on-accent` / `pal.onAccent`)**: keep `--lab-on-accent` in `assets/readme/lab/lab_core.css` synchronized with `pal.onAccent` in `assets/readme/lab/lab_core.js`.
- **Console warning/error fail gate (`assets/readme/lab/check-labs-browser.mjs`)**: headless Chrome CDP checks subscribe to both `Runtime.consoleAPICalled` and `Log.entryAdded` at `warning` and `error` levels—any console warning or error fails the run.
- **Locale normalization & strict zero-CJK parity**: `assets/readme/lab/lab_core.js:normalizeLangTag()` normalizes `?lang=en`, `?lang=en-US`, and `?lang=zh-CN`. When opened with `?lang=en`, assert ZERO stray CJK (`\p{Script=Han}`) across ALL 14 active tools in BOTH DOM text AND Canvas draw calls; ensure every EN chapter/site link appends `?lang=en`.
- **Zero shell leakage & zero duplicate static `id` guards**: `assets/readme/lab/lab_core.js` default `LAB_TOOLS` MUST list exactly the **14** active tools (incl. `sim21_token_packing_mask_formats.html`) with zero retired redirect shells (`sim02/14/18/19`), and all **18** HTML files under `assets/readme/lab/` MUST have zero duplicate static `id` attributes (both enforced by `tests/test_frontend_and_audio_tooling.py:TestSiteJsAudioAndDepthGuards` via `test_lab_core_default_tools_match_14_active_tools_without_retired_shells` and `test_all_18_lab_html_files_have_zero_duplicate_static_ids`).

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

# 2. Verify real-voice fades, Audio Pack v2 (23 dedicated WAVs / 37 indexed), Real-Bench Opus
#    (120 clips / 20 groups, Guard N-05), waveform peaks, full 162-WAV inventory, and ch11 duplex pins
.venv/bin/python scripts/apply_real_voice_fade.py --check
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/audit_audio_v2.py
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/build_audio_peaks.py --check
.venv/bin/python scripts/audit_audio_inventory.py
.venv/bin/python scripts/replay_duplex.py --check reports/replay_duplex.json

# 3. Verify all 18 browser HTML files (14 active tools + 4 fused redirect shells) in Node 22+ & headless Chrome CDP
node assets/readme/lab/export-labs.mjs --check --verbose
node assets/readme/lab/check-labs-browser.mjs
# With scripts/serve_site.py running on 127.0.0.1:8877 (pass all 3 viewports explicitly):
# node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site/index.html --viewports 1440x900,1280x800,390x844

# 4. Run audio, real-bench, frontend/tooling, duplex-replay, listening-panel & guardrail unit tests
.venv/bin/python -m unittest tests/test_revision_audio_inventory.py tests/test_audio_pack_v2.py tests/test_v3_fact_guards.py tests/test_frontend_and_audio_tooling.py tests/test_replay_duplex.py tests/test_listening_panel.py tests/test_pedagogical_guardrails.py tests/test_phase4_regressions.py
```
