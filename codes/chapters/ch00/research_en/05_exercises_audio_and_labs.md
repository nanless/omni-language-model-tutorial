# Handbook 05: Guide to 331 Zero-GPU Exercises, Audio Suites & 6 Browser Labs (HB-05)

🌐 [简体中文](../research/05_exercises_audio_and_labs.md) ｜ **English**

> **Handbook Scope**: Master ledger and verification guide for all Layer-1 zero-GPU reproducible teaching assets backing the book's **25 bilingual chapters** (including dedicated core [Chapter 10a](../../../../chapters_en/10a_data-engineering-and-multimodal-pretraining.md)) and **8 Layer-2 handbooks** (`HB-00`–`HB-07`): **35 pure-NumPy core modules**, **331 stably numbered exercises (`E00`–`E20`)**, **261+ unit tests**, **143 bilingual figures (2 x 143 PNGs) with 88 per-figure JSON reports**, the Appendix C Gate 3 verifier, **102 deterministic synthetic WAVs with read-only `--check` contracts**, **16 CC0 / CC-BY-4.0 real speech anchor rules**, and **6 zero-install offline browser labs**. After completing Layer-1 labs, advance directly to [Handbook 07: Production Capstone](07_capstone_voice_agent_and_omni_sft.md).
>
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`** and **`[C-Isolated GPU Recipe]`**; every path, exercise ID, and audio manifest is verified directly against the current repository tree.

---

## 1. Zero-GPU Base Environment & Quick Full-Suite Commands (`[A-Source Verified]`)

Layer 1 enforces a strict **"zero GPU, zero network, deterministic pure NumPy"** commitment. Installing the six packages in root `requirements.txt` runs all 331 exercises, 261+ unit tests, 88 JSON figure reports, 102 deterministic WAV checks, and 6 browser labs offline:

```bash
# Create and activate the zero-GPU base environment at the repository root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run the 15-minute quickstart demo and Chapter 0 math exercises
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises

# 2. Run the full 261+ unit test suite (ch00-ch18, 3 appendices, and adversarial gates)
.venv/bin/python -m unittest discover -s tests -v

# 3. Run audio, 88-report, 6-lab, style lint, bilingual quality gates, and portable CI
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check
.venv/bin/python scripts/portable_figure_report_checks.py
node assets/readme/lab/export-labs.mjs --check
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

Unit tests enforce **non-circular verification**. Assertions come from closed-form analytic formulas (Nyquist folds, theoretical SQNR, 6-path CTC sums), central finite-difference gradient checks (relative error `< 1e-6`), or physical conservation laws—never from comparing a function to itself.

---

## 2. Canonical Map of 25 Chapters, 331 Exercises & 35 Pure-NumPy Kernels (`[A-Source Verified]`)

Across all 25 bilingual chapters, Overview (`00_overview.md`), Quickstart (`00a_quickstart.md`), and core Chapter `10a` (owning `fig54`/`fig55`/`fig122` and bridging `E11-01`–`E11-05`) have no standalone exercise suite.

Chapters 0–18 and Appendices A–B ship **331 numbered exercises (`E00-01`–`E20-12`)**, while Appendix C ships `verify_gate3.py` over **35 pure-NumPy kernels**.

### 2.1 Overview, Math Foundations & Core Architectures (Chapters 0–4: 80 Exercises)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| `00a_quickstart.md`<br>15-Minute Quickstart | Demo script | `codes.chapters.ch00.quickstart_demo` | Reuses `ch00/core/math_foundations.py` | 4-step chain: waveform → Mel → RVQ → V2V latency intuition |
| `00_math-foundations.md`<br>Ch. 0: Math & DL Foundations | `E00-01`–`E00-16`<br>**16 items** | `codes.chapters.ch00.chapter00_exercises` | `ch00/core/math_foundations.py` | Aliasing fold, PCM SQNR, stable Softmax, RoPE, CTC, 1D OT-CFM; **`E00-12` checks NeuCodec 8D FSQ `[4]*8` ($4^8=65{,}536$)** alongside S3Tokenizer `[3]*8` |
| `01_problem-definition.md`<br>Ch. 1: Problem & Six Paradigms | `E01-01`–`E01-12`<br>**12 items** | `codes.chapters.ch01.chapter01_experiments` | `ch01/core/rate_mismatch.py` | Sample-to-token rate ladder, $O(T^2)$ compute blowup, six-paradigm budgets, speech tax |
| `02_acoustic-frontends-ssl.md`<br>Ch. 2: Front-Ends, SSL & Projectors | `E02-01`–`E02-16`<br>**16 items** | `codes.chapters.ch02.chapter02_experiments` | `ch02/core/stft_mel.py`<br>`ch02/core/receptive_field.py`<br>`ch02/core/ssl_kmeans_projector.py` | COLA perfect reconstruction, HTK vs. Slaney Mel, causal conv receptive fields, k-means units, 5 projector types |
| `03_neural-codecs-tokenizers.md`<br>Ch. 3: Neural Codecs & Vocoders | `E03-01`–`E03-18`<br>**18 items** | `codes.chapters.ch03.chapter03_experiments` | `ch03/core/vq_rvq_fsq.py`<br>`ch03/core/vocoder_gan_flow.py` | STE finite-diff gradients, EMA dead-code revival, RVQ residual decay, **`E03-09` full FSQ utilization & NeuCodec 8D `[4]*8` (800 bps @ 50 Hz, `2509.09550`)**, checkerboard artifacts, OLA de-clicking |
| `04_multistream-omni-architectures.md`<br>Ch. 4: Multi-Stream & Omni Backbones | `E04-01`–`E04-18`<br>**18 items** | `codes.chapters.ch04.chapter04_experiments` | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py`<br>`ch04/core/attention_kv_cache.py` | Pack/unpack & causal cones for 5 schedules, 3D TMRoPE 40 ms clock, incremental GQA KV-cache equivalence |

### 2.2 Core Speech & Auditory Tasks (Chapters 5–8: 68 Exercises)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| `05_asr-translation-speaker.md`<br>Ch. 5: ASR, Translation & Speaker | `E05-01`–`E05-18`<br>**18 items** | `codes.chapters.ch05.chapter05_experiments` | `ch05/core/ctc_rnnt_beam.py`<br>`ch05/core/s2st_waitk_diarize.py` | Log-domain CTC/RNN-T forward-backward gradients, prefix beam counterexample, LCP anti-flicker, Wait-$k$ LAAL, DER/cpWER |
| `06_tts-speech-generation.md`<br>Ch. 6: TTS & Conversational Speech | `E06-01`–`E06-18`<br>**18 items** | `codes.chapters.ch06.chapter06_experiments` | `ch06/core/tts_align_prosody.py`<br>`ch06/core/tts_flow_g2p.py` | AR loop/skip entropy alarm, monotonic duration expansion, chunk-aware flow matching, pre-TTS hygiene, G2P, alignment-free CTC-GOP |
| `07_audio-understanding-reasoning.md`<br>Ch. 7: Understanding, SER & Reasoning | `E07-01`–`E07-16`<br>**16 items** | `codes.chapters.ch07.chapter07_experiments` | `ch07/core/clap_infonce_ser.py`<br>`ch07/core/interp_probing_patching.py` | Symmetric InfoNCE gradients, acoustic-prosodic SER, inverted scaling toy, layer probing, causal activation patching, sparse autoencoder |
| `08_music-sfx-av-generation.md`<br>Ch. 8: Music, SFX, Native AV & Separation | `E08-01`–`E08-16`<br>**16 items** | `codes.chapters.ch08.chapter08_experiments` | `ch08/core/flow_matching_dit.py`<br>`ch08/core/av_sync_sam_audio.py` | OT-CFM straightness vs. VP-SDE curvature, dual-condition CFG overshoot, AV cross-correlation offset, SAM Audio dual-track separation |

### 2.3 Real-Time Dialogue, Training, Serving & Evaluation (Chapters 9–13: 88 Exercises)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| `09_full-duplex-dialogue.md`<br>Ch. 9: Full-Duplex Dialogue & Barge-In | `E09-01`–`E09-18`<br>**18 items** | `codes.chapters.ch09.chapter09_experiments` | `ch09/core/duplex_state_machine.py`<br>`ch09/core/vad_eot_hangover.py` | Five-state duplex trajectories, backchannel vs. true barge-in discrimination, VAD hangover ROC, 440 Hz prefill anchoring |
| `10_voice-agent-engineering.md`<br>Ch. 10: Voice Agent Systems & Economics | `E10-01`–`E10-18`<br>**18 items** | `codes.chapters.ch10.chapter10_experiments` | `ch10/core/latency_simulator.py`<br>`ch10/core/turn_rollback_memory.py` | Monte Carlo 5-stage $p95/p99$ latency, ms-aligned playback truncation, generation fencing, $O(K^2)$ cache-miss billing, breakeven |
| `10a_data-engineering-and-multimodal-pretraining.md`<br>Ch. 10a: Audio Data & Multimodal Pre-Training | 3 worked examples<br>(bridges `E11-01`–`05`) | Reuses `codes.chapters.ch11.chapter11_experiments` | Reuses `ch11/core/data_curriculum_mixer.py` | Owns `fig54`/`fig55`/`fig122`; MinHash dedup collision bounds, 6-stage curation yield, 4-modal mixing; links [Handbook 07 Workshop 2](07_capstone_voice_agent_and_omni_sft.md) |
| `11_sft-preference-and-audio-rl.md`<br>Ch. 11: Alignment & Audio RL | `E11-01`–`E11-18`<br>**18 items** | `codes.chapters.ch11.chapter11_experiments` | `ch11/core/data_curriculum_mixer.py`<br>`ch11/core/grpo_dpo_diffro_toy.py` | Temperature sampling & text-replay forgetting curves, DPO/SimPO gradients, GRPO zero-variance collapse, GSPO ratios, DiffRO Gumbel |
| `12_streaming-serving-edge.md`<br>Ch. 12: Serving, Distillation & Edge | `E12-01`–`E12-18`<br>**18 items** | `codes.chapters.ch12.chapter12_experiments` | `ch12/core/kv_cache_vram.py`<br>`ch12/core/hetero_quantization.py`<br>`ch12/core/consistency_pruning_toy.py` | Multi-stream KV VRAM & Roofline model, frame-hop RTF, three-subsystem heterogeneous quantization SQNR, few-step MeanFlow & pruning |
| `13_evaluation-benchmarks-selection.md`<br>Ch. 13: Benchmarks, Red Lines & Selection | `E13-01`–`E13-16`<br>**16 items** | `codes.chapters.ch13.chapter13_experiments` | `ch13/core/wer_normalizer_traps.py` | Edit distance & >100% insertion WER, 4 pp normalizer phantom shift, cpWER min-permutation, judge bias, constraint-tree selection |

### 2.4 Frontier Extensions & Three Appendices (Chapters 14–21: 95 Exercises + Gate 3 Verifier)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| `14_spatial-array-enhancement-bridge.md`<br>Ch. 14: Spatial Audio & Array Bridge | `E14-01`–`E14-14`<br>**14 items** | `codes.chapters.ch14.chapter14_experiments` | `ch14/core/spatial_foa_bridge.py` | AmbiX FOA active-intensity DOA & diffuseness, mono RVQ spatial collapse, OPD observation addition, <5 ms hearing-aid comb wall |
| `15_continuous-and-diffusion-audio-lm.md`<br>Ch. 15: Continuous & Diffusion Audio LMs | `E15-01`–`E15-14`<br>**14 items** | `codes.chapters.ch15.chapter15_experiments` | `ch15/core/discrete_diffusion_toy.py` | $\sigma$-VAE drift suppression, absorbing-mask forward transitions, continuous-time ELBO weights, parallel unmasking, VRPO variance reduction |
| `16_safety-watermarking-privacy.md`<br>Ch. 16: Safety, Spoof, Watermarks & Law | `E16-01`–`E16-14`<br>**14 items** | `codes.chapters.ch16.chapter16_experiments` | `ch16/core/watermark_forgery_toy.py` | Waveform vs. latent watermark survival through RVQ re-encoding, partial-splice timestamp localization, DET/EER, McAdams anonymization |
| `17_embodied-av-avatars-gui-agents.md`<br>Ch. 17: Avatars, GUI & Audio-VLA | `E17-01`–`E17-12`<br>**12 items** | `codes.chapters.ch17.chapter17_experiments` | `ch17/core/multiclock_avatar_vla.py` | 25 Hz audio x 30 fps lip-sync x 10 Hz robot multi-clock sync, ITU-R BT.1359 sync window, <100 ms VoiceGuard hardware e-stop |
| `18_multilingual-clinical-bioacoustics.md`<br>Ch. 18: Tonal, Clinical, Neural & Bio | `E18-01`–`E18-14`<br>**14 items** | `codes.chapters.ch18.chapter18_experiments` | `ch18/core/tonal_clinical_bio_toy.py` | Mandarin low-bitrate $f_0$ collapse, code-switching eval, stuttering truncation, clinical confounders, 80 ms ECoG, bearing BPFO fault spectra |
| `19_appendix-symbols-math.md`<br>App. A: Notation, Axes & Traps | `E19-01`–`E19-15`<br>**15 items** | `codes.chapters.appendix_a.verify_appendix_a` | `appendix_a/core/numerical_traps.py` | 15 recurring cross-repo numerical traps (Softmax overflow, all-masked NaN, axis swap, non-PSD FAD imaginary drift, CTC blank-ID clash) |
| `20_appendix-guide.md`<br>App. B: Paths, Triage & Capstones | `E20-01`–`E20-12`<br>**12 items** | `codes.chapters.appendix_b.verify_appendix_b` | `appendix_b/core/cascade_triage.py` | Six-level Voice Agent fault triage tree, end-to-end acceptance scoring, quantitative root-cause localization |
| `21_appendix-advanced-math.md`<br>App. C: Gate 3 Advanced Math Toolbox | `§21.1`–`§21.6`<br>**6 theorem checks** | `codes.chapters.appendix_c.verify_gate3` | Self-contained high-precision verifier (scaling-and-squaring Taylor `expm`) | DPO partition cancellation, CTMC semigroup property, InfoNCE MI lower bound, FOA $\mathrm{SO}(3)$ Wigner-D, Kingman G/G/1, KKT bit allocation |

---

## 3. Deterministic Synthetic Audio Suites, `io_contracts.py` & `--check` (`[A-Source Verified]`)

Many central acoustic phenomena—aliasing folds, phase loss, RVQ metallic buzz, chunk-seam clicks, INT4 vocoder ringing, FOA spatial collapse, and Mandarin tone flattening—are far clearer by ear than from plots alone. The repository builds controlled pure-NumPy listening comparisons under strict acoustic and filesystem contracts.

### 3.1 Shared Export Gain & `io_contracts.py` Safety Contracts (`[A-Source Verified]`)

Auditing `codes/chapters/ch00/examples/generate_ch00_audio.py` and `codes/chapters/ch00/io_contracts.py` shows five invariant rules across all repository audio assets:

1. **Shared group export gain (`shared_group_gain_no_per_file_peak_norm`)**: Every WAV in a comparison group multiplies by the exact same `export_gain` with zero per-file peak normalization, preserving relative attenuation, quantization noise floor, and clipping overshoot. Each clip asserts `peak_linear <= 0.999` and applies a 20 ms raised-sine fade-in/out to prevent endpoint clicks.
2. **Bit-exact PCM16 encoding**: Waveforms are synthesized in `float64`, rounded via `np.rint(scaled * 32768.0)` (round-to-even, no dither), clipped to `[-32768, 32767]`, and written as little-endian signed 16-bit WAV so macOS, Linux, and Windows yield byte-identical SHA-256 digests.
3. **Safe playback markup**: All HTML `<audio>` players disable autoplay and display a reminder to lower volume before playing controlled synthetic teaching signals.
4. **Six filesystem & JSON contracts in `io_contracts.py`**:
   - `validate_parent_chain(path)`: Rejects `..` path traversal, symlinks, and anomalous hard links so outputs stay inside regular directories as single-link files;
   - `validate_asset_directory(directory, members, check=...)`: Matches exact directory membership against the expected list to catch orphan or missing WAVs;
   - `strict_json_loads(data)`: Parses UTF-8 JSON while rejecting duplicate keys and non-finite `NaN`/`Infinity` constants;
   - `same_metadata(actual, expected)`: Recursively verifies strict type and value equality;
   - `validate_report_destination(path, forbidden_roots=...)` and `write_json_report(...)`: Serializes, parses back to verify, and atomically publishes via same-directory temporary file plus `os.replace`.
5. **Read-only `--check` protocol**: Running `.venv/bin/python -m codes.chapters.chXX.examples.generate_chXX_audio --check` re-synthesizes every WAV in RAM, verifies generator SHA-256, `MANIFEST.json` metadata, and byte-level disk WAV contents with **zero writes**, plugging directly into CI.

### 3.2 Complete Catalog of 15 Deterministic Audio Suites (102 Generated WAVs) (`[A-Source Verified]`)

Within the 120-WAV book budget, **15 chapters currently ship 102 deterministic WAV clips** with verified `MANIFEST.json` ledgers (the remaining chapters—Overview, Quickstart, Ch. 1, 4, 10a, 11, 13, and Appendices A–C—focus on theory, data pipelines, scheduling, or metrics and omit standalone synthetic clips):

| Chapter Dir | Clips | Generator & `--check` Script Path | Controlled Auditory Comparison & Key Clips |
| :--- | :---: | :--- | :--- |
| `ch00/audio/` | **4** | `codes/chapters/ch00/examples/generate_ch00_audio.py` | 16 kHz clean chirp vs. 4 kHz aliasing fold; 16-bit vs. 4-bit uniform PCM quantization noise |
| `ch02/audio/` | **6** | `codes/chapters/ch02/examples/generate_ch02_audio.py` | Clean vowel, STFT COLA perfect reconstruction, 40-bin vs. 8-bin Mel inversion, 50 Hz vs. 12.5 Hz stride |
| `ch03/audio/` | **8** | `codes/chapters/ch03/examples/generate_ch03_audio.py` | Reference vs. RVQ `Q=1/2/4` (50–200 bps) progression, 3-level vs. 8-level FSQ grid, hard-cut clicks vs. OLA |
| `ch05/audio/` | **6** | `codes/chapters/ch05/examples/generate_ch05_audio.py` | Clean speech, 5 dB noisy speech, silence hallucination trigger, speakers A/B, double-talk overlap mix |
| `ch06/audio/` | **6** | `codes/chapters/ch06/examples/generate_ch06_audio.py` | Neutral, bright high-$f_0$, and slow low prosody; CFG `w=1` under-guided, `w=3` balanced, `w=8` formant overshoot |
| `ch07/audio/` | **6** | `codes/chapters/ch07/examples/generate_ch07_audio.py` | Excited/calm/hesitant paralinguistics, alarm+voice and rain+chimes scenes, temporal order `A->B` vs. `B->A` |
| `ch08/audio/` | **6** | `codes/chapters/ch08/examples/generate_ch08_audio.py` | Chord target + percussion residual → mixture → SAM Audio separated target; AV in-sync vs. 120 ms lag |
| `ch09/audio/` | **10** | `codes/chapters/ch09/examples/generate_ch09_audio.py` | 200 ms smooth turn vs. 1200 ms sluggish VAD, hesitation cut vs. EOT hold, backchannel continue vs. false stop, barge-in yield, echo loop vs. AEC, PersonaPlex 440 Hz prefill |
| `ch10/audio/` | **6** | `codes/chapters/ch10/examples/generate_ch10_audio.py` | 16 kHz wideband, 5% packet-loss zero-fill vs. linear PLC, Bluetooth HFP CVSD 8 kHz, PSTN G.711 3.4 kHz cutoff, AEC echo leak |
| `ch12/audio/` | **8** | `codes/chapters/ch12/examples/generate_ch12_audio.py` | FP32 ref, mixed precision (INT8+FP32 tail) vs. all-INT4 vocoder buzz, W4A8 vs. W4A4 fricative loss, 16-step ODE vs. 2-step Euler collapse vs. 2-step MeanFlow |
| `ch14/audio/` | **8** | `codes/chapters/ch14/examples/generate_ch14_audio.py` | Noisy/reverberant input, aggressive musical noise, observation-addition balance, generative rebuild, FOA $\pm 45^\circ$ binaural vs. mono collapse, 12 ms vs. 2 ms hearing-aid comb |
| `ch15/audio/` | **6** | `codes/chapters/ch15/examples/generate_ch15_audio.py` | Reference phrase, low-rate discrete buzz, continuous AR drift without $\sigma$-VAE vs. stable $\sigma$-VAE, 2-step vs. 8-step parallel discrete unmasking |
| `ch16/audio/` | **8** | `codes/chapters/ch16/examples/generate_ch16_audio.py` | Real ref, partial splice tamper, high-freq adversarial perturbation, ambient prompt injection, waveform watermark clean vs. washed by RVQ vs. latent survival, McAdams anonymization |
| `ch17/audio/` | **4** | `codes/chapters/ch17/examples/generate_ch17_audio.py` | Avatar lip-sync anchor vs. 120 ms lag, robot contact slip/impact acoustics, VoiceGuard emergency stop in shop noise |
| `ch18/audio/` | **10** | `codes/chapters/ch18/examples/generate_ch18_audio.py` | Mandarin 4-tone clear vs. low-bitrate collapse, stuttering block, dysarthric slurring, dry cough & wheeze, bird chirp vs. 8 kHz aliasing, healthy vs. BPFO bearing fault |

---

## 4. Governance Rules for 16 CC0 / CC-BY-4.0 Real Short Speech Anchors (`[A-Source Verified]`)

Pure-NumPy formant synthesis isolates single physical mechanisms at zero GPU or copyright cost, yet sounds clearly synthetic.

Under [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md), the book complements synthetic suites with **16 SHA-256-locked real speech anchors (2–4 s)** spanning read speech, Mandarin tones, code-switching, noise, backchannels, and reverb.

Every real speech anchor must satisfy six hard admission gates before merge:

1. **License allowlist**: Sources must be **CC0 1.0** (e.g., Mozilla Common Voice public-domain subset) or **CC-BY-4.0** (e.g., LibriSpeech, FLEURS, or explicitly CC-BY AISHELL-3/VoxPopuli clips). Never admit **CC-BY-NC** corpora (Emilia, WenetSpeech, Expresso) or gated/paid collections (Fisher, Switchboard, IEMOCAP, CANDOR).
2. **Duration & size cap**: Trim strictly to 2–4 s instructional excerpts encoded as mono 16 kHz or 24 kHz PCM16; never bundle full recordings.
3. **Preserve upstream license**: Retain original license text and full attribution verbatim in [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md); never relicense third-party audio under MIT or CC BY-NC-SA 4.0.
4. **Six-field provenance lock**: Register `source download URL`, `exact license ID`, `crop window (start_s, end_s)`, `WAV SHA-256`, `complete author/corpus attribution`, and `linked chapter & comparison target` in both `MANIFEST.json` and `THIRD_PARTY_EN.md`.
5. **Shared gain & no hidden mastering**: Whenever real anchors appear alongside denoised, quantized, or codec-processed clips, apply the same shared export gain with zero covert loudness maximizing.
6. **Read-only integrity checks**: Once locked into `MANIFEST.json`, quality gates check disk bytes against recorded hashes to block accidental overwrites or re-encoding drift.

---

## 5. Six Zero-Install Offline Browser Labs & Cross-Validation Guide (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

`assets/readme/lab/` ships **6 single-file, zero-CDN bilingual offline browser labs**: **5 audio labs** (`lab01`, `lab03`–`lab06`) plus **1 visual scheduling lab** (`lab02`), verified by `export-labs.mjs --check`.

Each lab provides live `?lang=zh|en` switching over `file://`, fixed gain with autoplay disabled, a volume notice, and a **"Critical Counterexample"** toggle.

### 5.1 Complete Matrix of 6 Browser Labs & Critical Counterexamples

| ID & File Path | Status | Linked Chapters | Shipped Interactive Controls & Visual Canvases | Mandatory "Critical Counterexample" Toggle | Cross-Checked Python Kernel |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Lab 1**<br>`assets/readme/lab/lab01_mel_rvq_codec.html` | Published | `00a`, Ch. 2, 3, 18 | `PCM / Q=1 / Q=2 / Q=4 / Q=8` selector buttons + `toneToggle` Mandarin four-tone checkbox; local 16 kHz PCM16 WAV Blob playback (fixed export gain `0.28`); live $f_0$/$F_1$ quantization canvas with bitrate, spectral SNR, and pitch-retention readouts | **"Switch to Mandarin four-tone contour"**: at `Q=1 (75 bps)`, smooth rising and falling pitch contours flatten into 2 coarse levels (`F0=26.9%`), collapsing lexical tones | `ch02/core/stft_mel.py`<br>`ch03/core/vq_rvq_fsq.py`<br>`ch18/core/tonal_clinical_bio_toy.py` |
| **Lab 2**<br>`assets/readme/lab/lab02_delay_pattern_tmrope.html` | Published | Ch. 4 | `Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen3 3D TMRoPE` modes + duration presets (`30 s / 120 s / 600 s`) + Step / Play / Reset + `ceToggle`; animated $T \times Q$ causal-cone grid and 40 ms 3D TMRoPE clock canvas (**visual-only scheduling lab, no audio**) | **"Extend 30 s to 10 min with 75 Hz x 8 Flatten"**: sequence explodes to 360,000 steps (175.8 GiB MHA KV cache; 20x length over 30 s, 400x self-attention FLOPs) | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py` |
| **Lab 3**<br>`assets/readme/lab/lab03_flow_matching_ode.html` | Published | Ch. 6, 8, 12 | `OT-CFM / VP-SDE / 2-step MeanFlow` modes + NFE slider (`1–32`) with preset chips (`1, 2, 4, 8, 16, 32`) + CFG slider (`1.0–8.0`) + Oracle reference toggle + dual counterexample toggles; 2D $(F_1, F_2)$ formant trajectory and spectrum canvases + fixed-gain (`0.24`) vowel audio | **Dual counterexamples**: A. **CFG $w_{\mathrm{cfg}}=8.0$** triggers formant overshoot and harsh metallic clipping (`clip=42.0%`); B. **2-step naive Euler** collapses on curved diffusion (toggle 2-step MeanFlow to compare) | `ch08/core/flow_matching_dit.py`<br>`ch12/core/consistency_pruning_toy.py` |
| **Lab 4**<br>`assets/readme/lab/lab04_duplex_latency_bargein.html` | Published | `00a`, Ch. 9, 10 | `Cascade 1150 ms` vs. `Native Full-Duplex 320 ms` switch + Run / Barge-In / Reset buttons + `cafeToggle` cafe-noise backchannel toggle; five-state FSM readout, staged V2V waterfall (200 ms human gap), rollback log, and fixed low-gain (`0.06`) WebAudio cue tone | **"Cafe noise + user 'uh-huh / yeah' backchannel"**: cascaded energy VAD triggers `false_barge_in` and truncates 620 ms, whereas native full-duplex enters `DUAL` and continues smoothly | `ch09/core/duplex_state_machine.py`<br>`ch09/core/vad_eot_hangover.py`<br>`ch10/core/latency_simulator.py` |
| **Lab 5**<br>`assets/readme/lab/lab05_grpo_diffro_alignment.html` | Published | Ch. 11, App. C | GRPO / GSPO / DiffRO / DuplexPO modes; group size $G$, Gumbel temperature $T_g$, FCDR weight, four live canvases, and formant audio synthesis | **Dual counterexamples**: A. **All-identical rewards zero-variance collapse** ($\sigma_R=0 \Rightarrow \hat{A}_j \equiv 0$); B. **Over-optimized WER reward hacking** (audible robotic monotone) | `ch11/core/grpo_dpo_diffro_toy.py` |
| **Lab 6**<br>`assets/readme/lab/lab06_quantization_vram_spatial.html` | Published | Ch. 12, 14 | 7B / 30B-A3B presets; per-subsystem precision toggles (LLM / encoder / vocoder) with VRAM/concurrency calculator; 2D FOA azimuth compass & binaural playback | **Dual counterexamples**: A. **All-INT4 vocoder** (PESQ plunges to 2.32 with audible metallic buzz); B. **Stereo-to-mono downmix** (collapses FOA azimuth completely) | `ch12/core/kv_cache_vram.py`<br>`ch12/core/hetero_quantization.py`<br>`ch14/core/spatial_foa_bridge.py` |

### 5.2 Automated Verification Contract & Node.js ↔ Python Parity (`[A-Source Verified]`)

All **6 browser labs (`lab01`–`lab06`)** isolate pure math and DSP inside a `<script id="lab-model">` block exporting **`Lab1`–`Lab6`**.

The zero-dependency Node.js verifier [`assets/readme/lab/export-labs.mjs`](../../../../assets/readme/lab/export-labs.mjs) runs all six models inside a `vm.Context` harness to enforce three gates:

1. **Offline & audio-safety policy**: Asserts zero external CDN links, zero autoplay or init-time audio calls, and visible volume-safety notices with fixed shared export gain across all five audio labs;
2. **Numerical & acoustic invariants**: Exercises `Lab1`–`Lab6` directly to assert RVQ SNR progression, Delay Pattern and 10 min Flatten step/KV totals, OT-CFM/CFG clipping, 1150 ms vs. 320 ms barge-in transitions, GRPO zero-variance and GSPO ratios, T-Mimi PESQ, and FOA mono collapse;
3. **Zero-CJK `?lang=en` bilingual check**: Traverses every mode and counterexample under `?lang=en`, asserting **0 stray CJK characters** across `document.title`, `aria-label`s, DOM text/HTML, and every Canvas `fillText`/`strokeText` call.

```bash
# Canonical one-command verification of all 6 labs (verbose numerical & ?lang=en 0-CJK report)
node assets/readme/lab/export-labs.mjs --check --verbose
```

To run a standalone Node.js ↔ Python cross-check on one pure math kernel, extract `Lab2` from `<script id="lab-model">` and assert exact parity against `generalized_delay_schedule` in `ch04/core/delay_pattern.py`:

```bash
# Extract Lab2 metrics in Node.js and verify exact parity in .venv/bin/python
node --input-type=module -e '
import fs from "node:fs";
import vm from "node:vm";
const html = fs.readFileSync("assets/readme/lab/lab02_delay_pattern_tmrope.html", "utf8");
const m = html.match(/<script[^>]*id=["\x27]lab-model["\x27][^>]*>([\s\S]*?)<\/script>/);
if (!m) throw new Error("Missing <script id=lab-model>");
const ctx = vm.createContext({ Math, Float64Array, Int32Array, Uint8Array, ArrayBuffer, DataView });
vm.runInContext(`${m[1]}; globalThis.__MODEL = Lab2;`, ctx);
const res = {
  delay_30s: ctx.__MODEL.computeMetrics("delay", 30, false),
  steps_375_8: ctx.__MODEL.delayScheduleSteps(375, 8),
};
console.log(JSON.stringify(res));
' | .venv/bin/python -c '
import json, sys
from codes.chapters.ch04.core.delay_pattern import generalized_delay_schedule, make_delay_offsets
js = json.load(sys.stdin)
grid = generalized_delay_schedule(375, make_delay_offsets(8, mode="delay"))
assert js["steps_375_8"] == js["delay_30s"]["steps"] == grid.shape[0] == 382
print("Node Lab2 <-> Python generalized_delay_schedule parity OK:", grid.shape)
'
```

---

## Further Navigation

- Advance from zero-GPU exercises to end-to-end production capstones (Workshop 1: sub-400 ms WebRTC + MCP Voice Agent; Workshop 2: bilingual Omni LoRA fine-tuning and quantized serving): see [Handbook 07: End-to-End Voice Agent & Omni SFT Capstone](07_capstone_voice_agent_and_omni_sft.md).
- Single-source manifest for all 25 chapters, 8 handbooks, 143 bilingual figures, and 88 JSON reports: see [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json) and [`COVERAGE_EN.md`](../COVERAGE_EN.md).
- Third-party components and real short speech anchor licenses: see [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).
- Evaluation red lines, full quantitative snapshots, and four-layer license audit: see [Handbook 06: Corpora, Benchmarks, Licenses & Errata](06_benchmarks_errata_and_licenses.md).
