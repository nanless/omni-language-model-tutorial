# Handbook 05: Guide to 338 Zero-GPU Exercises, 18 Real-Audio Masters / 112 Contrastive WAVs & 14 Offline Interactive Tools (HB-05)

🌐 [简体中文](../research/05_exercises_audio_and_labs.md) ｜ **English**

> **Scope (Information cutoff: 2026-12-25).** Follow the 338 numbered exercises across 23 runners and 36 NumPy kernels. All 18 chapter audio generators deterministically derive 112 contrastive WAVs from 18 bundled real-audio master clips (alongside nine separately indexed LibriVox excerpts), paired with 14 offline interactive tools (6 browser labs + 8 chapter micro-simulators) for listening and numerical checks.
>
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`** and **`[C-Isolated GPU Recipe]`**; every path, exercise ID, CLI flag, and audio manifest is verified directly against the current repository tree.

---

## 1. Learner Onboarding: Unified CLI Cheat Sheet & 30-Minute Route (`[A-Source Verified]`)

Layer 1 enforces a strict **"zero GPU, zero network, deterministic pure NumPy"** commitment. Installing the base packages pinned in root [`requirements.txt`](../../../../requirements.txt) on any macOS, Linux, or Windows laptop runs all **338 exercises**, auditions all **112 real-source contrastive WAVs** (derived from **18 bundled real-audio master clips**), and opens all **14 offline interactive tools (6 browser labs + 8 chapter micro-simulators)** completely offline.

### 1.1 Unified Zero-GPU Runner CLI Cheat Sheet

The [CLI runner](../cli_runner.py) covers the underlying compatibility packages (`ch00` through `ch19` and `appendix_a` through `appendix_c`) backing all 26 core documents. **Prefer the unified semantic CLI `omni-lab`** (routed automatically via `scripts/book_manifest.json` by current 26-document chapter ID so you never have to memorize compatibility package names); when invoking modules directly via `python -m codes.chapters.<code_pkg>.*`, run `--list` first to confirm local keys.

| Unified Entry / Flag | Syntax & Meaning | Typical Beginner Usage |
| :--- | :--- | :--- |
| **`scripts/omni_lab.py run <target>`** | Route by **current 26-chapter ID or exercise ID** to its compatibility package and run one exercise or chapter (supports `--trace`, `--json`, `--mode student`, `--list`; aliased as `omni-lab` after editable install) | `.venv/bin/python scripts/omni_lab.py run E04-01 --trace --lang en` or `run ch04 --list --lang en` |
| **`scripts/omni_lab.py list`** | List all 26 core documents with current chapter IDs, compatibility packages, and exercise counts; use `labs` to list all 14 browser tools | `.venv/bin/python scripts/omni_lab.py list --lang en` or `labs --lang en` |
| **`scripts/omni_lab.py audio <chID>`** | Run the chapter audio generator's blind audition guide (default `--guide`) or zero-write `--check` / `--list-only` by current chapter ID | `.venv/bin/python scripts/omni_lab.py audio ch09 --lang en` |
| `--list` | List chapter exercises without running compute, showing tier, epistemic badge, and equations | Scan `[T1 Warmup]` and `[T2 Derivation]` items before running |
| `-e` / `--exercise` | Run one or comma-separated IDs (case-insensitive, with close-match suggestions on typos) | `--exercise E11-01` or `-e E11-02,E11-03` |
| `--tier` | Filter by difficulty tier: `1`=`T1 Warmup`, `2`=`T2 Derivation`, `3`=`T3 Code Lab`, `4`=`T4 System` | `--tier 1` to warm up, or `--tier 1,2` for hand-check alignment |
| `--trace` | Print step-by-step pedagogical trace (`[Step 01]`) with scalars, units, and tensor shapes | Pair with a single exercise to match paper algebra line by line |
| `--json` | Emit deterministic NumPy-safe JSON for scripted diffs or classroom autograding | `--exercise E11-06 --json` |
| `--lang` | Switch terminal output language: `zh` (default Chinese) or `en` (English) | `--list --lang en` |
| `-q` / `--quiet` | Execute silently and return the result dictionary without stdout printing | Used by unit tests and downstream teaching scripts |
| `--mode` | Execution mode: `ref` (default reference) or `student` (zero-leakage fill-in workbench) | `--mode student --exercise E11-03` |
| `--check-student` | Verify `codes/chapters/<code_pkg>/student/` (`STUDENT_TASKS`) fill-ins (exit code `1` on incomplete/mismatch, zero oracle leak) | `--mode student --check-student` |
| `--param` | `KEY=VAL` parameter override (works in both `ref` and `student` modes; out-of-range exits `2`) | `--exercise E00-01 --param cf_db=15.0` |

```bash
# 0. Create and activate the zero-GPU base environment at the repository root
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Recommended: unified semantic CLI scripts/omni_lab.py (routes by current 26-chapter/exercise ID; run pip install -e . --no-deps to enable `omni-lab`)
.venv/bin/python scripts/omni_lab.py list --lang en                  # List all 26 core documents & compat packages
.venv/bin/python scripts/omni_lab.py run ch04 --list --lang en       # Ch. 4 ASR exercise list (compat pkg ch05)
.venv/bin/python scripts/omni_lab.py run E04-01 --trace --lang en    # Run Ch. 4 Ex. 1 with step-by-step trace
.venv/bin/python scripts/omni_lab.py run E11-01 --json --lang en     # Run Ch. 11 Data Eng. Ex. 1 (compat pkg ch09)
.venv/bin/python scripts/omni_lab.py audio ch09 --lang en            # Ch. 9 full-duplex audio guide (compat pkg ch11)

# 2. Direct module invocation: 15-minute quickstart demo and Chapter 0 foundational math exercises
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises

# 3. Direct module CLI demo (Chapter 11's 8 data-engineering & pretraining labs in compat pkg ch09)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --list --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 1 --trace --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-03 --json --lang en
# Student fill-in workbench (zero oracle leakage) and parameter overrides
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode student --check-student --lang en
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode ref --exercise E00-01 --param cf_db=15.0 --lang en

# 4. Bilingual blind audition guide (--guide --lang {zh,en}) and zero-write integrity check (--check)
# Current chapter <-> compat pkg: Ch. 6 (ch04), Ch. 11 (ch09), Ch. 12-13 (ch10), Ch. 14 (ch13)
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide --lang en
.venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --guide --lang en
.venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --guide --lang zh
.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --guide --lang en
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

> **Difficulty Tiers & Epistemic Badges**: `--list` prints two badge families on every exercise so beginners can separate production-ready algorithms from pedagogical mechanism demos.
>
> - **Four Difficulty Tiers (`--tier 1|2|3|4`)**: `[T1 Warmup]` builds order-of-magnitude intuition; `[T2 Derivation]` cross-checks hand algebra; `[T3 Code Lab]` sweeps parameters to observe degradation; `[T4 System]` budgets cross-module latency, memory, and cost.
> - **Three Epistemic Layers**: `[Exact Algorithm]` ports directly to PyTorch/C++ production code; `[Mechanistic Toy]` reproduces physical effects on small real signals or matrices; `[Stylized Model]` uses analytic response curves to illustrate paper trends for intuition only.

### 1.2 Only 30 Minutes? Three-Step Auditory & Lab Starter Route

1. **Minutes 0–10 (Two Zero-Install Browser Labs)**: Double-click [Lab 1](../../../../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), sweep `Q=1->8`, and toggle the Mandarin four-tone counterexample; then open [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and toggle cafe-noise backchanneling to see 1150 ms cascade cutoff vs. 320 ms full-duplex continuation.
2. **Minutes 10–20**. Follow `--guide` for Chapter 6 (`ch04`) delayed echo, Chapter 11 (`ch09`) recursive collapse, Chapter 13 (`ch10`) frozen-ASR artifacts, and Chapter 14 (`ch13`) vocoder buzz.
3. **Minutes 20–30 (Single-Exercise `--trace` Check)**: Run `.venv/bin/python scripts/omni_lab.py run E11-01 --trace --lang en` (equivalent to `chapter09_experiments --exercise E11-01 --trace --lang en`) and `quickstart_demo` (pipeline map in [`fig165`](../../../../figures_en/fig165_concept_quickstart_lab_pipeline.png)), matching every printed shape and decibel readout against the textbook equations.

---

## 2. Canonical Map of 26 Core Documents, 338 Exercises & 36 Pure-NumPy Kernels (`[A-Source Verified]`)

The table counts **current 26-chapter textbook IDs** while listing each underlying compatibility package (`code_pkg` in `scripts/book_manifest.json`; prefer `.venv/bin/python scripts/omni_lab.py run <EID> --lang en` to avoid memorizing offsets). Chapter 11 has eight numbered exercises and four CLI-only extensions `E11-09` through `E11-12` (in `ch09`). Appendix B (Document 22) separates its 12 textbook exercises (`--exercise E22-01..E22-12`) from 8 on-call triage cards (`--triage-card C01..C08`), each runnable standalone.

For the Appendix B rollback exercise `E22-09`, run `.venv/bin/python scripts/omni_lab.py run E22-09 --lang en` (or directly `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-09 --lang en`; its matching triage card is `--triage-card C05` or `scripts/omni_lab.py run C05 --lang en`). Appendix C (Document 23) maps `E23-01` through `E23-06` to `23.1` through `23.6`. Verify both editions with `.venv/bin/python scripts/check_exercise_catalog.py`.

The complete workbench spans **1 foundational script + 19 chapter runners + 3 appendix verifiers** (**23 suites total**), backed by **36 unique pure-NumPy logical kernels** imported across chapters without duplication. The 6 facade modules in compatibility packages `ch14`–`ch19` (Chapters 15–20) are factored into 20 focused `<= 570`-line sub-modules.

### 2.1 Overview, Math Foundations & Core Architectures (Chapters 0–3: 56 Exercises)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| [`00a_quickstart.md`](../../../../chapters_en/00a_quickstart.md)<br>15-Minute Quickstart | Demo script | `codes.chapters.ch00.quickstart_demo` | Reuses `ch00/core/math_foundations.py` | 4-step chain: waveform → Mel → RVQ → V2V latency intuition (overview in [`fig165`](../../../../figures_en/fig165_concept_quickstart_lab_pipeline.png)) |
| [`00_math-foundations.md`](../../../../chapters_en/00_math-foundations.md)<br>Ch. 0: Math & DL Foundations | `E00-01`–`E00-08`<br>**8 items** | `codes.chapters.ch00.chapter00_exercises` | `ch00/core/math_foundations.py` | PCM SQNR, softmax, KL, STFT/WOLA, Log-Mel, DAC, Mimi, RoPE |
| [`01_problem-definition.md`](../../../../chapters_en/01_problem-definition.md)<br>Ch. 1: Problem & Six Paradigms | `E01-01`–`E01-12`<br>**12 items** | `codes.chapters.ch01.chapter01_experiments` | `ch01/core/rate_mismatch.py` | Sample-to-token rate ladder, $O(T^2)$ compute blowup, six-paradigm budgets, speech tax |
| [`02_acoustic-frontends-ssl.md`](../../../../chapters_en/02_acoustic-frontends-ssl.md)<br>Ch. 2: Front-Ends, SSL & Projectors | `E02-01`–`E02-16`<br>**16 items** | `codes.chapters.ch02.chapter02_experiments` | `ch02/core/stft_mel.py`<br>`ch02/core/receptive_field.py`<br>`ch02/core/ssl_kmeans_projector.py` | COLA perfect reconstruction, HTK vs. Slaney Mel, causal conv receptive fields, k-means units, 5 projector types |
| [`03_neural-codecs-tokenizers.md`](../../../../chapters_en/03_neural-codecs-tokenizers.md)<br>Ch. 3: Neural Codecs & Vocoders | `E03-01`–`E03-20`<br>**20 items** | `codes.chapters.ch03.chapter03_experiments` | `ch03/core/vq_rvq_fsq.py`<br>`ch03/core/vocoder_gan_flow.py`<br>`ch03/core/tonal_pitch_collapse.py` | STE finite-diff gradients, EMA dead-code revival, RVQ residual decay, **`E03-09` full FSQ utilization & NeuCodec 8D `[4]*8` (800 bps @ 50 Hz, `2509.09550`)**, tonal pitch collapse, checkerboard artifacts, OLA de-clicking |

### 2.2 Core Speech & Auditory Tasks (Chapters 4–8: 88 Exercises)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| [`04_asr-translation-speaker.md`](../../../../chapters_en/04_asr-translation-speaker.md)<br>Ch. 4: ASR, Translation & Speaker | `E04-01`–`E04-20`<br>**20 items** | `codes.chapters.ch05.chapter05_experiments` | `ch05/core/ctc_rnnt_beam.py`<br>`ch05/core/s2st_waitk_diarize.py`<br>`ch05/core/codeswitch_lal.py` | Log-domain CTC/RNN-T forward-backward gradients, prefix beam counterexample, LCP anti-flicker, code-switch LAL, Wait-$k$ LAAL, DER/cpWER |
| [`05_tts-speech-generation.md`](../../../../chapters_en/05_tts-speech-generation.md)<br>Ch. 5: TTS & Conversational Speech | `E05-01`–`E05-18`<br>**18 items** | `codes.chapters.ch06.chapter06_experiments` | `ch06/core/tts_align_prosody.py`<br>`ch06/core/tts_flow_g2p.py` | AR loop/skip entropy alarm, monotonic duration expansion, chunk-aware flow matching, pre-TTS hygiene, G2P, alignment-free CTC-GOP |
| [`06_multistream-omni-architectures.md`](../../../../chapters_en/06_multistream-omni-architectures.md)<br>Ch. 6: Multi-Stream & Omni Backbones | `E06-01`–`E06-18`<br>**18 items** | `codes.chapters.ch04.chapter04_experiments` | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py`<br>`ch04/core/attention_kv_cache.py` | Pack/unpack & causal cones for 5 schedules, 3D TMRoPE 40 ms clock, incremental GQA KV-cache equivalence |
| [`07_audio-understanding-reasoning.md`](../../../../chapters_en/07_audio-understanding-reasoning.md)<br>Ch. 7: Understanding, SER & Reasoning | `E07-01`–`E07-16`<br>**16 items** | `codes.chapters.ch07.chapter07_experiments` | `ch07/core/clap_infonce_ser.py`<br>`ch07/core/interp_probing_patching.py` | Symmetric InfoNCE gradients, acoustic-prosodic SER, inverted scaling toy, layer probing, causal activation patching, sparse autoencoder |
| [`08_music-sfx-av-generation.md`](../../../../chapters_en/08_music-sfx-av-generation.md)<br>Ch. 8: Music, SFX, Native AV & Separation | `E08-01`–`E08-16`<br>**16 items** | `codes.chapters.ch08.chapter08_experiments` | `ch08/core/flow_matching_dit.py`<br>`ch08/core/av_sync_sam_audio.py` | OT-CFM straightness vs. VP-SDE curvature, dual-condition CFG overshoot, AV cross-correlation offset, SAM Audio dual-track separation |

### 2.3 Full-Duplex, Voice Agents, Pretraining, SFT, Online Audio RL, Serving, Evaluation & Safety (Chapters 9–16, 110 Exercises)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| [`09_full-duplex-dialogue.md`](../../../../chapters_en/09_full-duplex-dialogue.md)<br>Ch. 9: Full-Duplex Dialogue & Barge-In | `E09-01`–`E09-18`<br>**18 items** | `codes.chapters.ch11.chapter11_experiments` | `ch11/core/duplex_state_machine.py`<br>`ch11/core/vad_eot_hangover.py` | Five-state duplex trajectories, backchannel vs. true barge-in discrimination, VAD hangover ROC, 440 Hz prefill anchoring |
| [`10_voice-agent-engineering.md`](../../../../chapters_en/10_voice-agent-engineering.md)<br>Ch. 10: Voice Agent Systems & Economics | `E10-01`–`E10-18`<br>**18 items** | `codes.chapters.ch12.chapter12_experiments` | `ch12/core/latency_simulator.py`<br>`ch12/core/turn_rollback_memory.py` | Monte Carlo 5-stage $p95/p99$ latency, ms-aligned playback truncation, generation fencing, $O(K^2)$ cache-miss billing, breakeven |
| [`11_data-engineering-and-multimodal-pretraining.md`](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md)<br>Ch. 11: Audio Data & Multimodal Pretraining | **`E11-01`–`E11-08`**<br>**8 items** (incl. 3 worked examples) | `codes.chapters.ch09.chapter09_experiments` | `ch09/core/data_pretraining.py` | SALAD scaling laws & forward KL, 10-clip Emilia `S1–S6` cleaning funnel, 4-gram MinHash LSH, 6-source 4-layer licensing & contamination audit, Synchformer 5-lag AV sync, Gen 0→10 model collapse, 4-modal loss reweighting, ARIA/WebDataset throughput (full unified CLI) |
| [`12_multimodal-sft-and-preference.md`](../../../../chapters_en/12_multimodal-sft-and-preference.md)<br>Ch. 12 · Multimodal SFT, Anti-Forgetting & Offline Preference | `E12-01`–`E12-10`<br>**10 ex.** | `codes.chapters.ch10.chapter10_experiments` | `ch10/core/data_curriculum_mixer.py`, `grpo_dpo_diffro_toy.py` | Temperature mixing, text-replay Pareto anti-forgetting, submodular selection, masked packing, and DPO / SimPO / KTO finite-difference gradients (aliases `E10-01..10`) |
| [`13_audio-reinforcement-learning.md`](../../../../chapters_en/13_audio-reinforcement-learning.md)<br>Ch. 13 · Online Audio RL, Flow-RL & Full-Duplex Alignment | `E13-01`–`E13-08`<br>**8 ex.** | `codes.chapters.ch10.chapter10_experiments` | `ch10/core/grpo_dpo_diffro_toy.py` | GRPO zero-variance collapse, WER reward hacking, GSPO MoE routing variance, DiffRO ST temperature, MGRD, hybrid Audio RLHF, DuplexPO critical windows & ZeRO-2/3 VRAM (aliases `E10-11..18`) |
| [`14_streaming-serving-edge.md`](../../../../chapters_en/14_streaming-serving-edge.md)<br>Ch. 14: Serving, Distillation & Edge | `E14-01`–`E14-18`<br>**18 items** | `codes.chapters.ch13.chapter13_experiments` | `ch13/core/kv_cache_vram.py`<br>`ch13/core/hetero_quantization.py`<br>`ch13/core/consistency_pruning_toy.py` | Multi-stream KV VRAM & Roofline model, frame-hop RTF, three-subsystem heterogeneous quantization SQNR, few-step MeanFlow & pruning |
| [`15_evaluation-benchmarks-selection.md`](../../../../chapters_en/15_evaluation-benchmarks-selection.md)<br>Ch. 15: Benchmarks, Red Lines & Selection | `E15-01`–`E15-16`<br>**16 items** | `codes.chapters.ch14.chapter14_experiments` | `ch14/core/wer_normalizer_traps.py` | Edit distance & >100% insertion WER, 4 pp normalizer phantom shift, cpWER min-permutation, judge bias, constraint-tree selection |
| [`16_safety-watermarking-privacy.md`](../../../../chapters_en/16_safety-watermarking-privacy.md)<br>Ch. 16: Safety, Spoof, Watermarks & Law | `E16-01`–`E16-14`<br>**14 items** | `codes.chapters.ch17.chapter17_experiments` | `ch17/core/{adversarial_pgd, spoof_tdcf_hysteresis, latent_watermarks, privacy_fingerprint}.py` | Waveform vs. latent watermark survival through RVQ re-encoding, PartialSpoof localization, min-tDCF/EER, McAdams anonymization & `SB 942 / AB 853` audit |

### 2.4 Frontier Extensions & Appendices (Chapters 17–23, 84 Exercises)

| Chapter File & Topic | Exercise IDs & Count | Zero-GPU Command (`-m` Module Path) | Underlying Pure-NumPy Kernel (`codes/chapters/...`) | Core Numerical & Mechanistic Checks |
| :--- | :---: | :--- | :--- | :--- |
| [`17_continuous-and-diffusion-audio-lm.md`](../../../../chapters_en/17_continuous-and-diffusion-audio-lm.md)<br>Ch. 17: Continuous & Diffusion Audio LMs | `E17-01`–`E17-14`<br>**14 items** | `codes.chapters.ch16.chapter16_experiments` | `ch16/core/discrete_diffusion_toy.py` | $\sigma$-VAE drift suppression, absorbing-mask forward transitions, continuous-time ELBO weights, parallel unmasking, VRPO variance reduction |
| [`18_spatial-array-enhancement-bridge.md`](../../../../chapters_en/18_spatial-array-enhancement-bridge.md)<br>Ch. 18: Spatial Audio & Array Bridge | `E18-01`–`E18-14`<br>**14 items** | `codes.chapters.ch15.chapter15_experiments` | `ch15/core/spatial_foa_bridge.py` | AmbiX FOA active-intensity DOA & diffuseness, mono RVQ spatial collapse, OPD observation addition, <5 ms hearing-aid comb wall |
| [`19_embodied-av-avatars-gui-agents.md`](../../../../chapters_en/19_embodied-av-avatars-gui-agents.md)<br>Ch. 19: Avatars, GUI & Audio-VLA | `E19-01`–`E19-12`<br>**12 items** | `codes.chapters.ch18.chapter18_experiments` | `ch18/core/{multiclock_sync, avatar_rendering, gui_and_audiovla}.py` | 24 kHz audio master clock × 25–30 fps motion × 10 Hz robot sync, EBU R37 `[-60,+40] ms` / ITU-R BT.1359-1 lip-sync windows, VoiceGuard stop latency. In 20 prototype trials the median from command end to last joint motion was 210 ms. E19-10 assumes 65 ms to braking onset |
| [`20_clinical-neuro-and-scientific-acoustics.md`](../../../../chapters_en/20_clinical-neuro-and-scientific-acoustics.md)<br>Ch. 20: Clinical, Neural, Bio & Industrial | `E20-01`–`E20-11`<br>**11 items** | `codes.chapters.ch19.chapter19_experiments` | `ch19/core/tonal_clinical_bio_toy.py` | Stuttering truncation, clinical confounders, 80 ms ECoG, bearing BPFO fault spectra |
| [`21_appendix-symbols-math.md`](../../../../chapters_en/21_appendix-symbols-math.md)<br>App. A (Reference): Notation, Axes & Traps | `E21-01`–`E21-15`<br>**15 lookup cards** | `codes.chapters.appendix_a.verify_appendix_a` | `appendix_a/core/numerical_traps.py` | 15 verified cross-repo numerical traps (Softmax overflow, Log-Mel floor underflow, HTK/Slaney mismatch, even-FSQ pre-shift, `(B,Q,T)` axis swap, hop RTF, CTC blank collapse, Whisper WER normalizer) |
| [`22_appendix-guide.md`](../../../../chapters_en/22_appendix-guide.md)<br>App. B (Reference): Triage & Capstones | `E22-01`–`E22-12`<br>**12 triage cards** | `codes.chapters.appendix_b.verify_appendix_b` | `appendix_b/core/cascade_triage.py` | Six-level Voice Agent fault triage tree (L1–L6 upstream-physics-first), end-to-end acceptance scoring, quantitative root-cause localization |
| [`23_appendix-advanced-math.md`](../../../../chapters_en/23_appendix-advanced-math.md)<br>App. C (Proofs): Gate 3 Math Toolbox | `E23-01`–`E23-06`<br>**6 items** | `codes.chapters.appendix_c.verify_gate3` | `appendix_c/verify_gate3.py` (scaling-and-squaring Taylor `expm` & PSD-safe Bures FAD) | DPO partition cancellation, CTMC anti-idempotent semigroup, InfoNCE & rank-deficient PSD FAD, FOA $\mathrm{SO}(3)$ Wigner-D, Kingman G/G/1, full-$2^B$ KKT bit allocation |

---

## 3. All 18 Real-Source Deterministic Contrastive Audio Suites (112 WAVs) & `--guide` Audition (`[A-Source Verified]`)

The 18 suites list 112 controlled contrastive WAVs (Chapters 1 and 15, Overview/Quickstart, and Appendices A–C have no separate suite). Every generator follows a unified **real-source master + deterministic DSP mechanism transform** architecture: **108 clips** start from the 18 real recordings and CWRU bearing vibration masters under `assets/audio/real_voice/downloaded/` and apply reproducible quantization, resampling, stream misalignment, noise mixing, packet loss, or spatial rendering for controlled A/B contrasts, alongside **4 pure physical mechanism demo WAVs** (2 Nyquist aliasing sweeps in Chapter 0 and 2 physically synthesized dry-cough/wheeze respiratory clips in Chapter 20). Compare clips at a low fixed volume and use the signal descriptions when audio is unavailable.

The table below maps all **18 suites / 112 WAVs** by **current chapter**, compatibility directory, script path, and controlled auditory contrast; every single one of the **18/18** generators supports zero-write **`--check`** verification and 3-step **`--guide`** blind-audition cards (also routable via `.venv/bin/python scripts/omni_lab.py audio <chID> --lang en`):

| Current Chapter (Compat Audio Dir) | Clips | Generator & Verification Script (All Support `--check` & `--guide`) | Controlled Auditory Comparison & Key Filenames |
| :--- | :---: | :--- | :--- |
| **Ch. 0** (`ch00/audio/`) | **4** | `ch00/examples/generate_ch00_audio.py` (`--check` / `--guide`) | 16 kHz clean physical sweep vs. 4 kHz aliasing fold; real Mandarin female speech (`zh_female_clean.wav`) 16-bit vs. 4-bit uniform PCM quantization noise |
| **Ch. 2** (`ch02/audio/`) | **6** | `ch02/examples/generate_ch02_audio.py` (`--check` / `--guide`) | Real Mandarin female dry speech (`zh_female_clean.wav`), STFT COLA exact reconstruction, 40-bin vs. 8-bin Mel inversion, 50 Hz vs. 12.5 Hz stride compression |
| **Ch. 3** (`ch03/audio/`) | **8** | `ch03/examples/generate_ch03_audio.py` (`--check` / `--guide`) | Real English female reference (`en_female_clean.wav`) vs. RVQ `Q=1/2/4` (50–200 bps, reconstructed with reference phase and controlled phase jitter), 3-level vs. 8-level FSQ grid, hard-cut clicks vs. OLA |
| **Ch. 6** (compat `ch04/audio/`) | **2** | `ch04/examples/generate_ch04_audio.py` (`--check` / `--guide`) | **Real two-speaker multi-stream alignment contrast** (`zh_female_clean.wav` + `zh_male_clean.wav`): `ch04_multistream_aligned.wav` (`q=1` & `q=2..8` 0 ms fused) vs. `ch04_multistream_misaligned.wav` (`+80 ms` 1-Mimi-frame shift causing double-echo metallic smearing) |
| **Ch. 4** (compat `ch05/audio/`) | **6** | `ch05/examples/generate_ch05_audio.py` (`--check` / `--guide`) | Real English male speech (`en_male_clean.wav`), mixed with real restaurant babble (`env_cafe_babble_real.wav`) at 5 dB full-clip SNR, silence hallucination trigger, real speakers A/B reference, and double-talk overlap mix |
| **Ch. 5** (compat `ch06/audio/`) | **6** | `ch06/examples/generate_ch06_audio.py` (`--check` / `--guide`) | Real English neutral (`en_female_clean.wav`), expressive fast (`en_expressive_fast.wav`), and calm slow (`en_calm_slow.wav`) prosody contrasts; CFG `w=1` under-guided, `w=3` balanced, and `w=8` formant overshoot |
| **Ch. 7** (`ch07/audio/`) | **6** | `ch07/examples/generate_ch07_audio.py` (`--check` / `--guide`) | Real high-arousal excited, calm low-arousal, and hesitant English paralinguistics; real siren+voice and real rain+piano polyphonic scenes (shared 0.55 export gain, no per-clip peak matching); temporal order `A->B` vs. `B->A` |
| **Ch. 8** (`ch08/audio/`) | **6** | `ch08/examples/generate_ch08_audio.py` (`--check` / `--guide`) | Real Bach piano harmonic target (`music_harmonic_real.wav`) + real ceramic djembe percussion residual (`music_percussion_real.wav`) → mixture → SAM Audio separated target; AV in-sync vs. 120 ms lag |
| **Ch. 11** (compat `ch09/audio/`) | **4** | `ch09/examples/generate_ch09_audio.py` (`--check` / `--guide`) | **Real-source degradation contrast** (deterministic DSP, no multi-generation model retraining). `ch09_wild_noisy_bgm_clipped.wav` (real Mandarin female + real cafe babble, piano, 60 Hz hum, and hard clipping: `-2.2 dB` SNR, `0.92%` clipping, 1.02 s trailing background) vs. `ch09_emilia_cleaned_speech.wav` (1.92 s clean ref); `ch09_collapse_gen0_natural_prosody.wav` (real English speech, $f_0$ std 44.15 Hz) vs. `ch09_collapse_gen8_monotone.wav` (8 passes of low-pass, compression, and STFT smearing: $f_0$ std 0.79 Hz, variance down 99.97%) |
| **Ch. 12–13** (compat `ch10/audio/`) | **4** | `ch10/examples/generate_ch10_audio.py` (`--check` / `--guide`) | **Real-source perturbation contrast** (controlled DSP, not a direct comparison of training algorithms). `ch10_wer_reward_hacking_robotic.wav` (time-stretched flattened Mandarin female 3.20 s + 240 ms mechanical pauses, $f_0$ std 16.90 Hz) vs. `ch10_prosody_kl_guarded_natural.wav` (2.20 s natural prosody, $f_0$ std 54.69 Hz); `ch10_grpo_collapse_high_temp_jitter.wav` (real English speech with 40 ms frame jitter + two 64 ms stutter repeats, frame-to-frame $f_0$ jump RMS 105.04 Hz) vs. `ch10_gspo_aligned_smooth_speech.wav` (99.89 Hz smooth control) |
| **Ch. 9** (compat `ch11/audio/`) | **10** | `ch11/examples/generate_ch11_audio.py` (`--check` / `--guide`) | Real bilingual multi-speaker stereo dialogue: 200 ms smooth handoff vs. 1200 ms sluggish VAD, hesitation cut vs. EOT hold, backchannel continue vs. false stop, barge-in yield, echo loop vs. AEC, 440 Hz prefill |
| **Ch. 10** (compat `ch12/audio/`) | **6** | `ch12/examples/generate_ch12_audio.py` (`--check` / `--guide`) | Real Mandarin 16 kHz wideband speech, 5% packet-loss zero-fill vs. linear PLC, Bluetooth HFP CVSD 8 kHz, PSTN G.711 3.4 kHz cutoff, and AEC echo leak |
| **Ch. 14** (compat `ch13/audio/`) | **8** | `ch13/examples/generate_ch13_audio.py` (`--check` / `--guide`) | FP32 real speech references (`en_female_clean.wav` / `zh_female_clean.wav`), mixed precision (INT8+FP32 tail) vs. all-INT4 vocoder buzz, W4A8 vs. W4A4 fricative loss, 16-step ODE vs. 2-step Euler collapse vs. 2-step MeanFlow |
| **Ch. 18** (compat `ch15/audio/`) | **8** | `ch15/examples/generate_ch15_audio.py` (`--check` / `--guide`) | Noisy reverberant real Mandarin female input (`zh_female_clean.wav` + `env_cafe_babble_real.wav`), aggressive musical noise, observation-addition balance, dry reference, FOA $\pm 45^\circ$ binaural vs. mono collapse, 12 ms vs. 2 ms hearing-aid comb |
| **Ch. 17** (compat `ch16/audio/`) | **6** | `ch16/examples/generate_ch16_audio.py` (`--check` / `--guide`) | Real English male reference (`en_male_clean.wav`), low-bitrate 12.5 Hz coarse quantization collapse, continuous AR drift without $\sigma$-VAE vs. stable $\sigma$-VAE, 2-step vs. 8-step parallel discrete unmasking |
| **Ch. 16** (compat `ch17/audio/`) | **8** | `ch17/examples/generate_ch17_audio.py` (`--check` / `--guide`) | Real female reference (`en_female_clean.wav`), real male partial splice tamper (`PartialSpoof`), high-freq adversarial perturbation, ambient prompt injection, waveform watermark clean vs. washed by RVQ vs. latent survival, McAdams anonymization |
| **Ch. 19** (compat `ch18/audio/`) | **4** | `ch18/examples/generate_ch18_audio.py` (`--check` / `--guide`) | Real Mandarin male lip-sync anchor vs. 120 ms lag, real CWRU bearing contact/fault acoustics, VoiceGuard emergency stop in shop noise |
| **Ch. 20** (compat `ch19/audio/`; tone theory in Ch. 3 §3.3.4) | **10** | `ch19/examples/generate_ch19_audio.py` (`--check` / `--guide`) | Real Mandarin four-tone recording (`zh_four_tones.wav`) clear vs. flattened-$f_0$ tone collapse, real-speech stuttering block and dysarthria, respiratory sounds, real wild nightingale song (`bio_birdsong_real.wav`) preserving 4–8 kHz highs vs. 8 kHz aliasing, and real CWRU healthy bearing (`97.mat`) vs. outer-race fault BPFO impulses (`135.mat`, measured envelope peak 107.75 Hz matching theoretical BPFO 107.3 Hz) |

> **Listening Safety & Blind-Audition Tip**: Lower device volume and disable OS loudness normalization before auditioning clips. Wear headphones for stereo or binaural suites (Ch. 9 `ch11`, Ch. 18 `ch15`); every file within a comparison group shares one explicit export gain so loudness shifts reflect physical mechanisms rather than player auto-gain.

### 3.1 Parameterized Tweak-and-Listen Workbench (Bitrate, Quantization, Noise, Loss & Reverb/Array)

All **18/18** audio generators now support **`--guide --lang {zh,en}`** bilingual walkthroughs (`--lang en` strictly emits **0 CJK characters**). In addition, six core generators expose **`--custom-*`** tweak-and-listen flags that export shared-gain baseline/tweaked A/B 16 kHz PCM16 WAVs, a verified `MANIFEST.json` (`sha256` and `bytes`, **zero fabricated `mos` keys**), and an offline zero-CDN `index.html` player (no `autoplay`, visible `.vol-warn` banner) to `/tmp/omni_custom_audio/<ch>` **without touching the 112 canonical WAVs**:

| Current Chapter (Compat Dir) | Generator `--custom-*` Flags | Example Tweak-and-Listen Command (Writes to `/tmp/omni_custom_audio/<ch>`) |
| :--- | :--- | :--- |
| **Ch. 0** (`ch00`) | `--custom-sr`, `--custom-bits`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --custom-sr 4000 --custom-bits 4 --custom-out /tmp/omni_custom_audio/ch00` |
| **Ch. 3** (`ch03`) | `--custom-q`, `--custom-fsq-levels`, `--custom-overlap-ms`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --custom-q 2 --custom-fsq-levels 4 --custom-overlap-ms 0 --custom-out /tmp/omni_custom_audio/ch03` |
| **Ch. 4** (`ch05`) | `--custom-snr-db`, `--custom-sir-db`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --custom-snr-db 0 --custom-sir-db -3 --custom-out /tmp/omni_custom_audio/ch05` |
| **Ch. 10** (`ch12`) | `--custom-loss-rate`, `--custom-burst-prob`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --custom-loss-rate 0.15 --custom-burst-prob 0.5 --custom-out /tmp/omni_custom_audio/ch12` |
| **Ch. 14** (`ch13`) | `--custom-vocoder-bits`, `--custom-ode-steps`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --custom-vocoder-bits 4 --custom-ode-steps 2 --custom-out /tmp/omni_custom_audio/ch13` |
| **Ch. 18** (`ch15`) | `--custom-rt60`, `--custom-oa-alpha`, `--custom-azimuth-deg`, `--custom-comb-ms`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --custom-rt60 0.6 --custom-oa-alpha 0.3 --custom-azimuth-deg -60 --custom-comb-ms 10 --custom-out /tmp/omni_custom_audio/ch15` |

Out-of-range values or pointing `--custom-out` at a canonical `audio/` directory are refused with exit code `2`, leaving canonical manifests untouched.

---

## 4. Bundled Real-Audio Source Library (18 Master Clips + 9 LibriVox Excerpts & Admission Rules) (`[A-Source Verified]`)

> **Inventory Boundary.** The repository ships two independently verified real-audio asset tiers that form a two-layer "real master → deterministic DSP → auditory contrast" pipeline alongside the 112 chapter WAVs (see [listening protocol](../../../../docs/audio-listening.md#english) and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md)):
>
> 1. **18 Bundled Real-Audio Master Clips (`assets/audio/real_voice/downloaded/`, 2,324,312 bytes / 2.22 MiB total)**: Uniform 16 kHz mono 16-bit PCM WAV. **10 Mandarin & English speech masters** ([`speech_sources.json`](../../../../assets/audio/real_voice/downloaded/speech_sources.json), 1.24 MiB) comprise 9 LibriVox Public Domain Mark 1.0 readings and 1 Wikimedia Commons CC BY 3.0 Mandarin four-tone clip; **8 real non-speech masters** ([`scene_sources.json`](../../../../assets/audio/real_voice/downloaded/scene_sources.json), 0.98 MiB) cover ESC-50 / Freesound CC0 rain and siren, Wikimedia Commons restaurant ambience, Bach piano, ceramic djembe, wild nightingale song, and 3:1 anti-aliased 16 kHz downsamples of CWRU Bearing Data Center 48 kHz drive-end healthy and outer-race fault vibrations. Complete per-file sources, licenses, and SHA-256 digests are registered in [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).
> 2. **9 Standalone LibriVox Speech Excerpts (`assets/audio/real_voice/`, 693,690 bytes / 0.66 MiB total)**: [`MANIFEST.json`](../../../../assets/audio/real_voice/MANIFEST.json) indexes 9 Public Domain Mark 1.0 2.4 s clips from `sestinas_1808_librivox`, verified separately from both the 112 chapter WAVs and the 18 master clips.

Beyond these 18 bundled master clips and 9 standalone excerpts, any future expansion of the planned 16 real short speech anchors specified in Chapter 15 (`§15.1.2`, excluded from current asset totals) must satisfy six hard admission gates before merge. Each 2–4 s anchor targets clean read speech, Mandarin tones, code-switching, noise, backchannels, or mild reverb:

1. **License allowlist**: Sources must be **CC0 1.0** (e.g., Mozilla Common Voice public-domain subset) or **CC-BY-4.0** (e.g., LibriSpeech, FLEURS, or explicitly CC-BY AISHELL-3/VoxPopuli clips). Never admit **CC-BY-NC** corpora (Emilia, WenetSpeech, Expresso) or gated/paid collections (Fisher, Switchboard, IEMOCAP, CANDOR).
2. **Duration & size cap**: Trim strictly to 2–4 s instructional excerpts encoded as mono 16 kHz or 24 kHz PCM16; never bundle full recordings.
3. **Preserve upstream license**: Retain original license text and full attribution verbatim in [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md); never relicense third-party audio under MIT or CC BY-NC-SA 4.0.
4. **Six-field provenance lock**: Register `source download URL`, `exact license ID`, `crop window (start_s, end_s)`, `WAV SHA-256`, `complete author/corpus attribution`, and `linked chapter & comparison target` in both `MANIFEST.json` and `THIRD_PARTY_EN.md`.
5. **Shared gain & no hidden mastering**: Whenever real anchors appear alongside denoised, quantized, or codec-processed clips, apply the same shared export gain with zero covert loudness maximizing.
6. **Read-only integrity checks**: Once locked into `MANIFEST.json`, quality gates check disk bytes against recorded hashes to block accidental overwrites or re-encoding drift.

---

## 5. 14 Zero-Install Offline Interactive Browser Tools (6 Full Labs + 8 Micro-Simulators) & Verification Guide (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

`assets/readme/lab/` ships **14** zero-build, zero-CDN bilingual offline interactive browser tools (sharing `lab_core.css` and `lab_core.js` in the same directory): **6 full browser labs (`lab01`–`lab06`, §5.1)**—1 WebAudio `AudioContext` lab, 4 PCM16 WAV-Blob labs, and 1 visual Canvas lab (`lab02`)—plus **8 real-kernel chapter micro-simulators (`sim01`, `sim02`, `sim04`, `sim09`, `sim12`, `sim13`, `sim14`, `sim16`)** listed in §5.3.

All 14 interactive tools share four engineering guarantees: accessible high-contrast light/dark styling, live `?lang=zh|en` and in-page language switching over `file://`, autoplay disabled with locked shared export gain and volume notices across all 6 audio-enabled tools (Labs 1, 3, 4, 5, 6 and Sim-16), and at least one one-click **"Critical Counterexample"** toggle. Among the 6 full labs, **Lab 5** organizes the four audio-RL algorithms into **4 focused tabs**, and **Lab 6** splits Chapter 14 heterogeneous quantization VRAM (`6A`) from Chapter 18 FOA spatial acoustics (`6B`) across **2 focused tabs** to prevent cognitive overload.

### 5.1 Complete Matrix of 6 Browser Labs & Critical Counterexamples

| ID & File Path | Level & Tab Layout | Linked Chapters | Shipped Interactive Controls & Visual Canvases | One-Click "Critical Counterexample" Toggle | Cross-Checked Python Kernel |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Lab 1**<br>[`lab01_mel_rvq_codec.html`](../../../../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) | `★ Beginner Essential`<br>Single page | `00a`, Ch. 2, 3, 20 | `PCM / Q=1 / Q=2 / Q=4 / Q=8` switches + `toneToggle` Mandarin four-tone checkbox; local 16 kHz WAV playback (fixed gain `0.28`); $f_0$/$F_1$ quantization canvas & bitrate/SNR readouts | **Mandarin four-tone contour**: at `Q=1 (75 bps)`, smooth rising/falling pitch contours flatten into 2 coarse steps (`F0=26.9%`), collapsing lexical tones | `ch02/core/stft_mel.py`<br>`ch03/core/vq_rvq_fsq.py`<br>`ch19/core/tonal_clinical_bio_toy.py` |
| **Lab 2**<br>[`lab02_delay_pattern_tmrope.html`](../../../../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) | `★★ Architecture`<br>Single page (visual) | Ch. 6 | `Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 TMRoPE (40ms) / Qwen3 TM-RoPE (80ms)` 6 modes + duration presets (`30 s / 120 s / 600 s`) + Step/Play; $T \times Q$ causal-cone grid & `40 ms / 80 ms` clock canvas (visual-only, no audio) | **10-min Flatten blowup**: flattening 75 Hz × 8 codebooks over 600 s explodes to 360,000 steps (175.8 GiB MHA KV cache; 20× length, 400× attention FLOPs vs. 30 s) | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py` |
| **Lab 3**<br>[`lab03_flow_matching_ode.html`](../../../../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) | `★★ Architecture`<br>Single page | Ch. 5, 8, with few-step distillation in Ch. 14 | `OT-CFM / VP-SDE / 2-step MeanFlow` modes + NFE slider (`1–32`) + CFG slider (`1.0–8.0`) + Oracle toggle; 2D $(F_1, F_2)$ formant trajectory & spectrum canvases + fixed-gain (`0.24`) vowel audio | **Dual counterexamples**: A. **CFG $w_{\mathrm{cfg}}=8.0$ overshoot** triggers harsh metallic clipping (`clip=42.0%`); B. **2-step naive Euler** collapses on curved diffusion (compare 2-step MeanFlow) | `ch08/core/flow_matching_dit.py`<br>`ch13/core/consistency_pruning_toy.py` |
| **Lab 4**<br>[`lab04_duplex_latency_bargein.html`](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) | `★ Beginner Essential`<br>Single page | `00a`, Ch. 9, 10 | `Cascade (1150 ms)` vs. `Native Full-Duplex (320 ms)` switch + Send / Barge-In / Reset + `cafeToggle`; five-state FSM readout, V2V waterfall (200 ms human gap), and rollback event log | **Cafe-noise backchannel false cutoff**: user says "uh-huh / yeah" in cafe noise; cascaded energy VAD fires `false_barge_in` and truncates 620 ms, while native full-duplex holds `DUAL` smoothly | `ch11/core/duplex_state_machine.py`<br>`ch11/core/vad_eot_hangover.py`<br>`ch12/core/latency_simulator.py` |
| **Lab 5**<br>[`lab05_grpo_diffro_alignment.html`](../../../../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) | `★★★ Deep Dive`<br>**4 Focused Tabs** | Ch. 13, App. C | **Tab 1** WER, simulated naturalness and DuplexPO masking · **Tab 2** GRPO zero variance · **Tab 3** GSPO and GRPO routing stability · **Tab 4** DiffRO temperature and straight-through variance | A. Tied rewards give zero advantages. B. Proxy WER falls while synthesized pitch flattens. Masking affects local derivatives. Shared weights can still affect outside positions. Simulated reasoning scores are separate from Table 4. | `ch10/core/grpo_dpo_diffro_toy.py` |
| **Lab 6**<br>[`lab06_quantization_vram_spatial.html`](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) | `★★★ Serving Deep Dive`<br>**2 Focused Tabs (`6A / 6B`)** | Ch. 14, 18, App. C | **`6A / 6B` split tabs**: **`6A` (Ch. 14)** 7B / 30B-A3B per-subsystem precision & H100 VRAM concurrency calculator + activation kurtosis slider; **`6B` (Ch. 18)** draggable 2D azimuth compass, AmbiX FOA active intensity, and binaural stereo playback | A. At 50k steps, T-Mimi Table 2 gives PESQ-WB of 2.99 for mixed precision, 2.74 for all INT8 and 2.32 for all INT4. The page synthesizes the buzz. B. Mono downmix removes active intensity. | `ch13/core/kv_cache_vram.py`<br>`ch13/core/hetero_quantization.py`<br>`ch15/core/spatial_foa_bridge.py` |

### 5.2 Automated Verification Contract & Node.js ↔ Python Parity (`[A-Source Verified]`)

All **6 browser labs (`lab01`–`lab06`)** isolate pure math and DSP inside a `<script id="lab-model">` block exporting **`Lab1`–`Lab6`**. The zero-dependency Node.js verifier [`assets/readme/lab/export-labs.mjs`](../../../../assets/readme/lab/export-labs.mjs) executes every model inside a `vm.Context` sandbox to enforce three gates:

1. **Offline & audio-safety policy**: Asserts zero external CDN links, zero autoplay or init-time audio calls, and visible volume-safety notices with fixed shared export gain across all five audio labs;
2. **Numerical and acoustic checks.** The script checks preset SNR, delay schedules, KV memory, estimated CFG clipping, interruption states, tied GRPO rewards and GSPO variance. It also verifies simulated naturalness, local masked derivatives, T-Mimi Table 2 metrics at 50k steps and FOA mono downmixing.
3. **Zero-CJK `?lang=en` bilingual check**: Traverses every mode and counterexample under `?lang=en`, asserting **0 stray CJK characters** across `document.title`, `aria-label`s, DOM text/HTML, and every Canvas `fillText`/`strokeText` call.

```bash
# 1. Node VM contract verifier (offline/switcher/?lang=en 0-CJK across all 14 tools + deterministic math/WAV invariants on 6 labs)
node assets/readme/lab/export-labs.mjs --check --verbose
# 2. Headless Chrome/Chromium CDP integration check (390/1366 live rendering & interactions across all 14 tools, zero npm deps)
node assets/readme/lab/check-labs-browser.mjs
```

Verification scope is complementary: `export-labs.mjs` checks offline/no-CDN policy, the 14-tool switcher, and `?lang=en` zero-CJK across **all 14 interactive tools**, plus deterministic math and WAV invariants for the **6 full labs (`lab01`–`lab06`)**; [`assets/readme/lab/check-labs-browser.mjs`](../../../../assets/readme/lab/check-labs-browser.mjs) verifies live Canvas/SVG rendering, zero horizontal overflow at 390/1366 px, audio safety notices, and interactive round trips across all 14 tools inside a real headless browser.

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
  tiny: ctx.__MODEL.delayGrid(2, 3),
  grid: ctx.__MODEL.delayGrid(375, 8),
  steps_375_8: ctx.__MODEL.delayScheduleSteps(375, 8),
};
console.log(JSON.stringify(res));
' | .venv/bin/python -c '
import json, sys
from codes.chapters.ch04.core.delay_pattern import generalized_delay_schedule, make_delay_offsets
js = json.load(sys.stdin)
grid = generalized_delay_schedule(375, make_delay_offsets(8, mode="delay"))
assert js["steps_375_8"] == js["delay_30s"]["steps"] == grid.shape[0] == 382
tiny = [[0,-1,-1], [1,0,-1], [-1,1,0], [-1,-1,1]]
assert js["tiny"] == tiny == generalized_delay_schedule(2, [0,1,2]).tolist()
assert js["grid"] == grid.tolist()
print("Node Lab2 <-> Python generalized_delay_schedule parity OK:", grid.shape)
'
```

### 5.3 Eight Real-Kernel Chapter Micro-Simulators (14 Interactive Browser Tools Total, `[A-Source Verified]`)

Complementing the 6 full browser labs above, `assets/readme/lab/` ships **8 lightweight real-kernel chapter micro-simulators** (making **14 interactive browser tools** in total). Each micro-simulator runs completely offline in pure HTML/Canvas/JavaScript with zero external CDN dependencies and exposes live bilingual `?lang=en` switching:

| ID & File Path | Linked Chapters | Core Interactive Real-Kernel Mechanics & Counterexamples |
| :--- | :---: | :--- |
| **Sim-01**<br>[`sim01_math_sampling_stft_rope.html`](../../../../assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en) | Ch. 0 | Real-FFT Nyquist aliasing fold, STFT window-length time-frequency trade-off, and 2D complex-plane RoPE rotation |
| **Sim-02**<br>[`sim02_frontend_mel_rf.html`](../../../../assets/readme/lab/sim02_frontend_mel_rf.html?lang=en) | Ch. 2 | HTK vs. Slaney Mel filterbank gain tilt and causal dilated 1D convolution receptive-field growth |
| **Sim-04**<br>[`sim04_ctc_rnnt_lattice.html`](../../../../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en) | Ch. 4 | CTC blank-path collapse and 2D RNN-T / TDT lattice dynamic programming transitions |
| **Sim-09**<br>[`sim09_data_mix_replay.html`](../../../../assets/readme/lab/sim09_data_mix_replay.html?lang=en) | Ch. 11–12 | Multi-domain temperature mixing, text-replay anti-forgetting ODE, and long-utterance DPO vs. SimPO sign flip |
| **Sim-12**<br>[`sim12_wer_cer_mer_diff.html`](../../../../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) | Ch. 15 | True Levenshtein edit-distance diff exposing code-switched Mandarin-English WER/CER/MER normalizer traps |
| **Sim-13**<br>[`sim13_watermark_privacy.html`](../../../../assets/readme/lab/sim13_watermark_privacy.html?lang=en) | Ch. 16 | Three-generation audio watermark BER under codec attacks, McAdams pole-angle warping, and `2026-12-25` global compliance checklist |
| **Sim-14**<br>[`sim14_masked_diffusion_lm.html`](../../../../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en) | Ch. 17 | Absorbing-mask parallel unmasking, $1/\tau$ logit flattening, and $\sigma$-VAE dual-level Shannon band check |
| **Sim-16**<br>[`sim16_av_lipsync_estop.html`](../../../../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) | Ch. 19 | ITU-R BT.1359 lip-sync perceptor and embodied robot voice emergency-stop braking clearance calculator |

---

## 6. Maintainer Reference: `io_contracts.py` Safety Contracts & Repo-Wide CI (`[A-Source Verified]`)

> **For Contributors & Reviewers**: Regular learners get every exercise, audio contrast, and browser lab in §1–§5. Run the full verification gates below only when modifying core kernels, regenerating the 169 figures, or adding WAV assets.

### 6.1 Shared Export Gain, Real-Source Loader & Five Iron Laws of `io_contracts.py`

Chapter 0 and compatibility packages `ch02`–`ch06` load real master WAVs under `assets/audio/real_voice/downloaded/` through [`real_audio_loader.py`](../real_audio_loader.py) and record each master path and SHA-256 inside `generator_inputs` of every chapter `MANIFEST.json` via `merge_generator_inputs`. The remaining 12 suites deterministically read the same master directory with Python stdlib `wave` + pure NumPy while [audio_inputs.py](../../audio_inputs.py) tracks local module dependencies. Byte and SHA-256 integrity of all 18 master WAVs is locked in [`speech_sources.json`](../../../../assets/audio/real_voice/downloaded/speech_sources.json), [`scene_sources.json`](../../../../assets/audio/real_voice/downloaded/scene_sources.json), and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md), while [io_contracts.py](../io_contracts.py) provides filesystem safety checks.

1. **Group gain.** WAVs in a group share an export multiplier. Both Chapter 7 scene mixes use 0.55. Generators apply 20 ms squared-sine fades where needed to limit endpoint jumps.
2. **PCM16 encoding.** Chapter 0 uses `np.rint(scaled * 32768.0)` and clips to `[-32768, 32767]`. The other 17 suites round after scaling by 32767. All write signed little-endian PCM16. Use the appropriate multiplier for byte comparisons.
3. **Safe playback markup**: All HTML `<audio>` players disable autoplay and display a volume safety notice by default.
4. **Six filesystem & JSON contracts in `io_contracts.py`**: `validate_parent_chain` blocks path traversal and symlinks; `validate_asset_directory` enforces exact directory membership; `strict_json_loads` rejects duplicate keys and `NaN`/`Infinity`; `same_metadata` verifies recursive type/value equality; `validate_report_destination` and `write_json_report` publish atomically via same-directory temp files plus `os.replace`.
5. **Read-only checks.** All 18 generators support `--check` to reproduce WAVs in memory and compare manifests and on-disk bytes. Each manifest records SHA-256 digests in `generator_inputs`. Review input changes and update the affected manifest even when the WAV bytes remain identical.

### 6.2 Non-Circular Unit Tests & Portable CI Gate Commands

Unit tests enforce **non-circular verification**: every numerical assertion comes from closed-form analytic formulas (Nyquist folds, theoretical SQNR, 6-path CTC sums), central finite-difference gradient checks (STE, CTC, DPO, SimPO, GRPO, DiffRO relative error `< 1e-6`), or physical conservation laws (Parseval energy, CTMC probability conservation, $\mathrm{SO}(3)$ equivariance)—never from comparing a function to itself.

```bash
# 1. Run all unit tests (covering Chapters 0–20 compatibility packages ch00-ch19, 3 appendices, and adversarial gates)
.venv/bin/python -m unittest discover -s tests -v

# 2. Run audio, 99 per-figure JSON reports (729 numeric schema paths + 54 domain oracles across 169 bilingual figures), 14 browser labs & micro-simulators, layout/evidence audits, and bilingual CI gates
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check
.venv/bin/python scripts/portable_figure_report_checks.py
node assets/readme/lab/export-labs.mjs --check
# Optional headless Chrome/Chromium CDP smoke test
node assets/readme/lab/check-labs-browser.mjs
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

---

## Further Navigation

- 15-minute quickstart pipeline and zero-GPU lab roadmap: see [`00a_quickstart.md`](../../../../chapters_en/00a_quickstart.md) and [`fig165`](../../../../figures_en/fig165_concept_quickstart_lab_pipeline.png).
- Advance from zero-GPU exercises to end-to-end production capstones (Workshop 1: sub-400 ms WebRTC + MCP Voice Agent; Workshop 2: bilingual Omni LoRA fine-tuning and quantized serving): see [Handbook 07: End-to-End Voice Agent & Omni SFT Capstone](07_capstone_voice_agent_and_omni_sft.md).
- Single-source manifest for all 26 chapters, 8 handbooks, 169 bilingual figures, and 99 quantitative reports: see [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json) and [`COVERAGE_EN.md`](../COVERAGE_EN.md); companion maintainer docs live in `docs/figure-evidence.md` and `docs/README.md`, with workspace skills at `.agents/skills/omni-audio-lab-authoring/SKILL.md`, `.agents/skills/omni-figure-pipeline/SKILL.md`, and `.agents/skills/omni-exercises-and-kernels/SKILL.md`.
- Third-party components and real short speech anchor licenses: see [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).
- Evaluation red lines, 60-second beginner quick-card, quantitative snapshots, and four-layer license audit: see [Handbook 06: Corpora, Benchmarks, Licenses & Errata](06_benchmarks_errata_and_licenses.md).
