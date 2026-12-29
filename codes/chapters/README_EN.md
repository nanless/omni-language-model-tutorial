# Master Index of Pedagogical Code, 338 Exercises, and 112 Audio Experiments (By Chapter)

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../../README_EN.md)** · **[Full 26-Doc Overview](../../chapters_en/00_overview.md)** · **[23 Exercise Workbooks](../../exercises_en/README.md)** · **[12 Micro-Toys](../toys/README_EN.md)** · **[4 Workshops](../../workshops/README_EN.md)** · **[Algorithm Coverage (`COVERAGE_EN.md`)](ch00/COVERAGE_EN.md)** · **[Third-Party Notice (`THIRD_PARTY_EN.md`)](ch00/THIRD_PARTY_EN.md)** · **[8 Layer-2 Research Handbooks](ch00/research_en/README.md)** · **[268-Repo Upstream Guide](ch00/upstream/README_EN.md)**

The 23 runners expose 338 registered keys, and [`review_exercises.py`](../../scripts/review_exercises.py) verifies 342 catalog rows (338 textbook IDs plus 4 CLI-only extensions `E11-09–E11-12`). Use `--list --json` to inspect each key, its aliases, chapter section, kernel, and textbook IDs. Appendix B lists 8 triage cards (`C01`–`C08`) by default, while all 12 textbook exercises can also be run individually via `--exercise E22-01`–`E22-12`; in Appendix C, `E23-01` maps to primary key `23.1` (retaining legacy aliases `22.1` / `21.1`).

The table below indexes all **58 `core/*.py` modules** backing the 36 pure-NumPy pedagogical kernels (including `ch03/core/tonal_pitch_collapse.py` for tonal pitch, `ch05/core/codeswitch_lal.py` for code-switching, and 20 modular submodules across `ch14–ch19`). Separately, [`ch00/handbook_inputs.py`](ch00/handbook_inputs.py) provides the HB-01 optional Torch audio adapter tested by `tests/test_revision_handbooks.py`, [`ch00/real_audio_loader.py`](ch00/real_audio_loader.py) provides the deterministic resampler, RMS normalizer, and SHA-256 provenance loader for the 18 real-audio master WAVs under `assets/audio/real_voice/downloaded/`, and top-level [`audio_inputs.py`](audio_inputs.py) supplies audio-input provenance discovery and a shared gain-preserving 20 ms edge taper helper.

## Chapter runners

| Chapter | Core files | CLI keys | WAV | JSON reports | Command |
|---|---|---|---:|---:|---|
| [ch00](ch00/) · [Chapter 0 · Just-in-Time Signal, Information & Sequence Attention Foundations](../../chapters_en/00_math-foundations.md) | [math_foundations](ch00/core/math_foundations.py) | E00-01–E00-08 (8) | [4](ch00/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en` |
| [ch01](ch01/) · [Chapter 1 · From Waveforms to Omni-Modal Intelligence: Rate Mismatch, Cascade Bottlenecks & Six Paradigms](../../chapters_en/01_problem-definition.md) | [rate_mismatch](ch01/core/rate_mismatch.py) | E01-01–E01-12 (12) | — | 3 | `.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --lang en` |
| [ch02](ch02/) · [Chapter 2: Acoustic Front-Ends, Self-Supervised Encoders & Cross-Modal Projectors](../../chapters_en/02_acoustic-frontends-ssl.md) | [receptive_field](ch02/core/receptive_field.py), [ssl_kmeans_projector](ch02/core/ssl_kmeans_projector.py), [stft_mel](ch02/core/stft_mel.py) | E02-01–E02-16 (16) | [6](ch02/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch02.chapter02_experiments --lang en` |
| [ch03](ch03/) · [Chapter 3 · Neural Audio Codecs, Discrete Tokenizers, and Streaming Vocoders](../../chapters_en/03_neural-codecs-tokenizers.md) | [tonal_pitch_collapse](ch03/core/tonal_pitch_collapse.py), [vocoder_gan_flow](ch03/core/vocoder_gan_flow.py), [vq_rvq_fsq](ch03/core/vq_rvq_fsq.py) | E03-01–E03-20 (20) | [8](ch03/audio/MANIFEST.json) | 7 | `.venv/bin/python -m codes.chapters.ch03.chapter03_experiments --lang en` |
| [ch04](ch04/) · [Chapter 6: Multi-Stream Autoregressive & Unified Omni-Modal Backbone Architectures](../../chapters_en/06_multistream-omni-architectures.md) | [attention_kv_cache](ch04/core/attention_kv_cache.py), [delay_pattern](ch04/core/delay_pattern.py), [rope_tmrope](ch04/core/rope_tmrope.py) | E06-01–E06-18 (aliases E04-*, 18) | [2](ch04/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch04.chapter04_experiments --lang en` |
| [ch05](ch05/) · [Chapter 4: ASR, Post-ASR Text Layer, Simultaneous Translation & Speaker Intelligence](../../chapters_en/04_asr-translation-speaker.md) | [codeswitch_lal](ch05/core/codeswitch_lal.py), [ctc_rnnt_beam](ch05/core/ctc_rnnt_beam.py), [s2st_waitk_diarize](ch05/core/s2st_waitk_diarize.py) | E04-01–E04-20 (aliases E05-*, 20) | [6](ch05/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments --lang en` |
| [ch06](ch06/) · [Chapter 5: Text-to-Speech, Zero-Shot Cloning, Flow Matching & Conversational Synthesis](../../chapters_en/05_tts-speech-generation.md) | [tts_align_prosody](ch06/core/tts_align_prosody.py), [tts_flow_g2p](ch06/core/tts_flow_g2p.py) | E05-01–E05-18 (aliases E06-*, 18) | [6](ch06/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch06.chapter06_experiments --lang en` |
| [ch07](ch07/) · [Chapter 7: General Audio Understanding, Paralinguistics, Acoustic Reasoning & Mechanistic Interpretability](../../chapters_en/07_audio-understanding-reasoning.md) | [clap_infonce_ser](ch07/core/clap_infonce_ser.py), [interp_probing_patching](ch07/core/interp_probing_patching.py) | E07-01–E07-16 (16) | [6](ch07/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments --lang en` |
| [ch08](ch08/) · [Chapter 8: Music, Sound Effects, Native Audio-Visual Generation & Prompted Separation](../../chapters_en/08_music-sfx-av-generation.md) | [av_sync_sam_audio](ch08/core/av_sync_sam_audio.py), [flow_matching_dit](ch08/core/flow_matching_dit.py) | E08-01–E08-16 (16) | [6](ch08/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch08.chapter08_experiments --lang en` |
| [ch09](ch09/) · [Chapter 11: Audio Data Engineering, Dataset Curation, and Multimodal Pretraining](../../chapters_en/11_data-engineering-and-multimodal-pretraining.md) | [data_pretraining](ch09/core/data_pretraining.py) | E11-01–E11-12 (aliases E09-*, 12) | [4](ch09/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --lang en` |
| [ch10](ch10/) · [Chapter 12: Multimodal Instruction Tuning, Anti-Forgetting Defenses, and Offline Preference Optimization](../../chapters_en/12_multimodal-sft-and-preference.md) & [Chapter 13: Online Audio Reinforcement Learning, Flow-Matching Policy Optimization, and Full-Duplex Alignment](../../chapters_en/13_audio-reinforcement-learning.md) | [data_curriculum_mixer](ch10/core/data_curriculum_mixer.py), [grpo_dpo_diffro_toy](ch10/core/grpo_dpo_diffro_toy.py) | E12-01–E12-10 + E13-01–E13-08 (aliases E10-01..18, 18) | [4](ch10/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --lang en` |
| [ch11](ch11/) · [Chapter 9: Full-Duplex Dialogue, Turn-Taking & Natural Interruption](../../chapters_en/09_full-duplex-dialogue.md) | [duplex_state_machine](ch11/core/duplex_state_machine.py), [vad_eot_hangover](ch11/core/vad_eot_hangover.py) | E09-01–E09-18 (aliases E11-*, 18) | [10](ch11/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments --lang en` |
| [ch12](ch12/) · [Chapter 10: End-to-End Voice Agent Systems Engineering & Cost Economics](../../chapters_en/10_voice-agent-engineering.md) | [latency_simulator](ch12/core/latency_simulator.py), [turn_rollback_memory](ch12/core/turn_rollback_memory.py) | E10-01–E10-18 (aliases E12-*, 18) | [6](ch12/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments --lang en` |
| [ch13](ch13/) · [Chapter 14 · Streaming Inference Engines, Few-Step Distillation, Heterogeneous Quantization & Edge Deployment](../../chapters_en/14_streaming-serving-edge.md) | [consistency_pruning_toy](ch13/core/consistency_pruning_toy.py), [hetero_quantization](ch13/core/hetero_quantization.py), [kv_cache_vram](ch13/core/kv_cache_vram.py) | E14-01–E14-18 (aliases E13-*, 18) | [8](ch13/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments --lang en` |
| [ch14](ch14/) · [Chapter 15 · Datasets, Quantitative Benchmarks, Evaluation Red Lines & System Selection](../../chapters_en/15_evaluation-benchmarks-selection.md) | [license_and_selection](ch14/core/license_and_selection.py), [proxy_mos_metrics](ch14/core/proxy_mos_metrics.py), [streaming_arena_fad](ch14/core/streaming_arena_fad.py), [text_normalization](ch14/core/text_normalization.py), [wer_normalizer_traps](ch14/core/wer_normalizer_traps.py) | E15-01–E15-16 (aliases E14-*, 16) | — | 5 | `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments --lang en` |
| [ch15](ch15/) · [Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE](../../chapters_en/18_spatial-array-enhancement-bridge.md) | [beamforming_oa](ch15/core/beamforming_oa.py), [foa_ambix_so3](ch15/core/foa_ambix_so3.py), [hearing_aid_comb](ch15/core/hearing_aid_comb.py), [spatial_foa_bridge](ch15/core/spatial_foa_bridge.py) | E18-01–E18-14 (aliases E15-*, 14) | [8](ch15/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch15.chapter15_experiments --lang en` |
| [ch16](ch16/) · [Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs](../../chapters_en/17_continuous-and-diffusion-audio-lm.md) | [absorbing_mdlm_block](ch16/core/absorbing_mdlm_block.py), [continuous_ar_vae](ch16/core/continuous_ar_vae.py), [discrete_diffusion_toy](ch16/core/discrete_diffusion_toy.py), [vrpo_antithetic](ch16/core/vrpo_antithetic.py) | E17-01–E17-14 (aliases E16-*, 14) | [6](ch16/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch16.chapter16_experiments --lang en` |
| [ch17](ch17/) · [Chapter 16 · Audio Safety Jailbreaks, Partial Forgery Localization, Neural Watermarking & Privacy Governance](../../chapters_en/16_safety-watermarking-privacy.md) | [adversarial_pgd](ch17/core/adversarial_pgd.py), [latent_watermarks](ch17/core/latent_watermarks.py), [privacy_fingerprint](ch17/core/privacy_fingerprint.py), [spoof_tdcf_hysteresis](ch17/core/spoof_tdcf_hysteresis.py), [watermark_forgery_toy](ch17/core/watermark_forgery_toy.py) | E16-01–E16-14 (aliases E17-*, 14) | [8](ch17/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch17.chapter17_experiments --lang en` |
| [ch18](ch18/) · [Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA](../../chapters_en/19_embodied-av-avatars-gui-agents.md) | [avatar_rendering](ch18/core/avatar_rendering.py), [gui_and_audiovla](ch18/core/gui_and_audiovla.py), [multiclock_avatar_vla](ch18/core/multiclock_avatar_vla.py), [multiclock_sync](ch18/core/multiclock_sync.py) | E19-01–E19-12 (aliases E18-*, 12) | [4](ch18/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch18.chapter18_experiments --lang en` |
| [ch19](ch19/) · [Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics](../../chapters_en/20_clinical-neuro-and-scientific-acoustics.md) | [clinical_stutter_respiratory](ch19/core/clinical_stutter_respiratory.py), [neuro_bio_industrial](ch19/core/neuro_bio_industrial.py), [tonal_clinical_bio_toy](ch19/core/tonal_clinical_bio_toy.py), [tonal_codeswitch](ch19/core/tonal_codeswitch.py) | E20-01–E20-11 (aliases E19-*, 11) | [10](ch19/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch19.chapter19_experiments --lang en` |
| [appendix_a](appendix_a/) · [Appendix A: Global Notation Standard, Tensor Axis Bridge & Core Formula Pocket Guide](../../chapters_en/21_appendix-symbols-math.md) | [numerical_traps](appendix_a/core/numerical_traps.py) | E21-01–E21-15 (aliases E20-*, 15) | — | 1 | `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --lang en` |
| [appendix_b](appendix_b/) · [Appendix B: Track Picker Card & Six-Layer Fault Triage Tree](../../chapters_en/22_appendix-guide.md) | [cascade_triage](appendix_b/core/cascade_triage.py) | E22-01–E22-08 (aliases E21-*, 8) | — | 1 | `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --lang en` |
| [appendix_c](appendix_c/) · [Appendix C: Gate-3 Advanced Mathematical Toolbox (On-Demand Proofs)](../../chapters_en/23_appendix-advanced-math.md) | — | 23.1–23.6 (aliases 22.*, 6) | — | 3 | `.venv/bin/python -m codes.chapters.appendix_c.verify_gate3 --lang en` |

The [Quickstart: Hear Sound Collapse & Run Your First Zero-GPU Lab in 10 Minutes](../../chapters_en/00a_quickstart.md) pairs with `.venv/bin/python -m codes.chapters.ch00.quickstart_demo` (chaining 16 kHz formant synthesis, 100 Hz Log-Mel, 25 Hz RVQ, and 1150 ms cascaded vs. 320 ms full-duplex latency) and `.venv/bin/python -m codes.chapters.ch00.first_omni_lab`.

All 99 per-figure JSON reports (backing **169 bilingual figures**) are emitted by [`scripts/make_quant_part1.py`](../../scripts/make_quant_part1.py) (44 reports: `figure00`–`figure44`, excl. retired `figure05`) and [`scripts/make_quant_part2.py`](../../scripts/make_quant_part2.py) (55 reports: `figure45`–`figure87` incl. `80b`/`82b`, excl. retired `figure57b`, plus `figure155`–`figure164`).


## Unified CLI Quickstart and Full Zero-GPU Verification

After installing the pure-NumPy core via `pip install -e .` (`pyproject.toml` requires only `numpy>=1.26` on Python `>=3.10`; install `.[publish]` / [`requirements.txt`](../../requirements.txt) for full figure/site/PDF builds), prefer the unified semantic router [`scripts/omni_lab.py`](../../scripts/omni_lab.py) exposing **8 subcommands** (`list / labs / run / audio / doctor / toy / check / workshop`) to route current 26-chapter IDs, micro-toys, and workshops automatically. You can also invoke [`ch00/cli_runner.py`](ch00/cli_runner.py) flags across all **23/23** runners to filter by ID or difficulty tier (`--tier 1|2|3|4` for `T1 Warmup`, `T2 Derivation`, `T3 Code Lab`, `T4 System`), print step-by-step traces, or launch `--guide` audio audition cards:

```bash
# 0. Recommended: unified semantic CLI scripts/omni_lab.py (8 subcommands covering chapters, 12 micro-toys & 4 workshops)
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py list --lang en
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py run E06-01 --trace --lang en
.venv/bin/python scripts/omni_lab.py run ch06 --exercise E06-01 --json --lang en
.venv/bin/python scripts/omni_lab.py audio ch09 --lang en
.venv/bin/python scripts/omni_lab.py workshop smoke

# 1. Starter demos, full chapter suite, and Appendix C theorem checks
# This supplementary demo uses Chinese labels. Read the shapes, bps and SNR columns.
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.first_omni_lab
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3 --lang en

# 2. Unified CLI single-exercise, tier filter, step trace, JSON, and English output (ch09 example)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --list --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 1 --trace --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-03 --json --lang en
# Student fill-in workbench (codes/chapters/ch00..ch19/student/, zero oracle leak) and parameter overrides
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode student --check-student --lang en
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode ref --exercise E00-01 --param cf_db=15.0 --lang en

# 3. Bilingual blind audio guide (--guide --lang {zh,en}), tweak-and-listen (--custom-*), catalog check & CI
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide --lang en
.venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --guide --lang en
.venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --guide --lang zh
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --custom-sr 4000 --custom-bits 4 --custom-out /tmp/omni_custom_audio/ch00
.venv/bin/python scripts/check_exercise_catalog.py --run
.venv/bin/python scripts/review_exercises.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_portable_ci.py
```

These commands run offline on CPU and leave the supplied audio, figures and reports unchanged. `--mode {ref,student}` defaults to `ref`; switching to `student` with `--check-student` validates fill-ins under `codes/chapters/ch00..ch19/student/` with zero oracle leakage. `--param KEY=VAL` overrides tunable parameters in both `ref` and `student` modes (out-of-range values exit `2`). The first audio lab synthesizes a vowel in memory by default. Adding `--save-wav` to the `first_omni_lab` command writes `first_vowel.wav` in the current working directory and **overwrites any existing file with that name**. Save a copy first if you need the old recording.

On Windows PowerShell, set `$env:PYTHONUTF8 = "1"` first and replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

<a id="audio-inventory"></a>

## 18 Deterministic Audio Suites (112 WAVs), `--guide` Audition, and `--check` Contract

The repository ships **18 standalone deterministic contrastive audio suites (112 WAV clips)** generated by `examples/generate_chXX_audio.py`. Of these, 108 clips are deterministically derived via DSP from the 18 bundled real-audio master WAVs under `assets/audio/real_voice/downloaded/` (loaded via [`ch00/real_audio_loader.py`](ch00/real_audio_loader.py) or stdlib `wave`), alongside 4 pure physical mechanism demo WAVs (2 Nyquist aliasing sweeps in Chapter 0 and 2 dry-cough/wheeze respiratory demos in Chapter 20).

Every generator enforces five contracts: shared per-group export gain (no per-file peak normalization), `float64` round-to-even PCM16 parity, disabled HTML autoplay with a volume notice, [`ch00/io_contracts.py`](ch00/io_contracts.py) strict checks, and dual **`--check`** (zero-write read-only replay) plus **`--guide`** (3-step blind-audition card) support across all **18/18** suites.

| Audio Suite & Manifest | WAVs | Read-Only `--check` & `--guide` Module (prefix `.venv/bin/python -m`) | Core Acoustic Contrast & Failure Mode |
|---|---:|---|---|
| [`ch00/audio`](ch00/audio/MANIFEST.json) | 4 | `codes.chapters.ch00.examples.generate_ch00_audio --check` / `--guide` | 16 kHz clean physical sweep vs. 4 kHz aliasing foldback; real Mandarin female speech (`zh_female_clean.wav`) 16-bit vs. 4-bit PCM quantization floor |
| [`ch02/audio`](ch02/audio/MANIFEST.json) | 6 | `codes.chapters.ch02.examples.generate_ch02_audio --check` / `--guide` | Real Mandarin female speech (`zh_female_clean.wav`), STFT COLA round-trip, 40-bin vs. 8-bin Mel inversion, 50 vs. 12.5 Hz stride |
| [`ch03/audio`](ch03/audio/MANIFEST.json) | 8 | `codes.chapters.ch03.examples.generate_ch03_audio --check` / `--guide` | Real English female reference (`en_female_clean.wav`) RVQ `Q=1/2/4` progressive fidelity, 3-level vs. 8-level FSQ grid, hard-chunk clicks vs. OLA |
| [`ch04/audio`](ch04/audio/MANIFEST.json) | 2 | `codes.chapters.ch04.examples.generate_ch04_audio --check` / `--guide` | Real two-speaker speech (`zh_female_clean.wav` + `zh_male_clean.wav`) `q=1` & `q=2..8` 0 ms alignment vs. +80 ms (1-frame) double-echo smearing |
| [`ch05/audio`](ch05/audio/MANIFEST.json) | 6 | `codes.chapters.ch05.examples.generate_ch05_audio --check` / `--guide` | Real male speech, 5 dB SNR real cafe babble mix, silence-hallucination trigger, two real speakers, and overlap mix |
| [`ch06/audio`](ch06/audio/MANIFEST.json) | 6 | `codes.chapters.ch06.examples.generate_ch06_audio --check` / `--guide` | Real English neutral/expressive-fast/calm-slow prosody; CFG `w=1/3/8` under-guidance, balance, and formant overshoot |
| [`ch07/audio`](ch07/audio/MANIFEST.json) | 6 | `codes.chapters.ch07.examples.generate_ch07_audio --check` / `--guide` | Real English excited/calm/hesitant affect, siren+voice & rain+piano soundscapes, and `A->B` vs. `B->A` event order |
| [`ch08/audio`](ch08/audio/MANIFEST.json) | 6 | `codes.chapters.ch08.examples.generate_ch08_audio --check` / `--guide` | Real Bach piano harmonic target + ceramic djembe percussion residual mix + SAM Audio separation; sync vs. 120 ms AV drift |
| [`ch09/audio`](ch09/audio/MANIFEST.json) | 4 | `codes.chapters.ch09.examples.generate_ch09_audio --check` / `--guide` | Real-source wild -2.2 dB noisy/clipped vs. Emilia 44.48 dB cleaned; Gen-0 natural prosody vs. Gen-8 monotone collapse |
| [`ch10/audio`](ch10/audio/MANIFEST.json) | 4 | `codes.chapters.ch10.examples.generate_ch10_audio --check` / `--guide` | Real-speech DSP perturbation: WER reward-hacking robotic monotone vs. KL prosody guard; GRPO high-temp jitter vs. GSPO smooth alignment |
| [`ch11/audio`](ch11/audio/MANIFEST.json) | 10 | `codes.chapters.ch11.examples.generate_ch11_audio --check` / `--guide` | Real bilingual stereo dialogue: 200 vs. 1200 ms turns, backchannel hold vs. false barge-in, true barge-in, echo loop, 440 Hz prefill |
| [`ch12/audio`](ch12/audio/MANIFEST.json) | 6 | `codes.chapters.ch12.examples.generate_ch12_audio --check` / `--guide` | Real 16 kHz wideband speech, 5% packet-loss zero-fill vs. linear PLC, Bluetooth HFP 8 kHz, PSTN 3.4 kHz, AEC leak |
| [`ch13/audio`](ch13/audio/MANIFEST.json) | 8 | `codes.chapters.ch13.examples.generate_ch13_audio --check` / `--guide` | FP32 real speech reference, mixed precision vs. INT4 vocoder buzz, W4A8/W4A4 fricatives, 2-step MeanFlow |
| [`ch15/audio`](ch15/audio/MANIFEST.json) | 8 | `codes.chapters.ch15.examples.generate_ch15_audio --check` / `--guide` | Noisy reverberant real speech, musical noise, observation adding, FOA binaural $\pm 45^\circ$ vs. mono collapse, 2/12 ms comb |
| [`ch16/audio`](ch16/audio/MANIFEST.json) | 6 | `codes.chapters.ch16.examples.generate_ch16_audio --check` / `--guide` | Real male reference phrase, low-rate buzz, unregularized vs. $\sigma$-VAE drift, 2-step vs. 8-step diffusion |
| [`ch17/audio`](ch17/audio/MANIFEST.json) | 8 | `codes.chapters.ch17.examples.generate_ch17_audio --check` / `--guide` | Authentic real speech (`en_female_clean.wav`), partial splice, HF adversarial & prompt injection, waveform vs. latent watermark, McAdams |
| [`ch18/audio`](ch18/audio/MANIFEST.json) | 4 | `codes.chapters.ch18.examples.generate_ch18_audio --check` / `--guide` | Lip-sync anchor vs. 120 ms lag, robotic contact slip/impact, and VoiceGuard emergency stop in noise |
| [`ch19/audio`](ch19/audio/MANIFEST.json) | 10 | `codes.chapters.ch19.examples.generate_ch19_audio --check` / `--guide` | Mandarin four-tone collapse, stutter & dysarthria, cough/wheeze, bird chirp aliasing, bearing BPFO |

Note: All 18 audio generators natively support bilingual listening guides via `--guide --lang zh` and `--lang en`.

Alongside these 112 real-source contrastive WAV clips (derived from 18 bundled real-audio master clips), the repository bundles 9 real human voice clips from LibriVox under [`assets/audio/real_voice/`](../../assets/audio/real_voice/MANIFEST.json) (`0.66 MiB`, Public Domain Mark 1.0) plus 23 dedicated Audio Pack v2 teaching WAVs under [`assets/audio/v2/`](../../assets/audio/v2/README_EN.md) ([`MANIFEST_V2.json`](../../assets/audio/v2/MANIFEST_V2.json) indexes 37 clips incl. 14 reused real masters), totaling **162 bundled WAVs** (18 real masters + 9 LibriVox excerpts + 112 chapter contrastive WAVs + 23 dedicated Audio Pack v2 teaching WAVs), audited offline by [`scripts/audit_audio_inventory.py`](../../scripts/audit_audio_inventory.py) and [`scripts/audit_audio_v2.py`](../../scripts/audit_audio_v2.py). In addition, [`ch00/THIRD_PARTY_EN.md`](ch00/THIRD_PARTY_EN.md) and [HB-05](ch00/research_en/05_exercises_audio_and_labs.md) define the six-field provenance contract for 16 planned CC0 / CC-BY-4.0 real speech short anchors.

Fourteen zero-install bilingual offline interactive tools (6 full browser labs + 8 chapter micro-simulators; [`assets/readme/lab/README_EN.md`](../../assets/readme/lab/README_EN.md)) also provide client-side failure demonstrations—including **9 audio / Audio Pack v2 enabled tools** (Labs 1/3/4/5/6 and Sim-01/02/13/16), all supporting `?embed=1&tab=<name>`, with Lab 5 organized into 4 focused tabs and Lab 6 split into `6A / 6B` tabs.

> **Listening Safety Note**: Lower device volume and disable OS loudness normalization before auditioning clips. Use headphones for stereo and binaural suites (`ch11`, `ch15`) so players do not collapse channels to mono.

## Layer-2 Research Handbooks, 268-Repo Upstream Index, and Dual License

- **8 Layer-2 Source & Capstone Handbooks (`HB-00`–`HB-07`)**: [`ch00/research_en/README.md`](ch00/research_en/README.md)—includes [HB-05 338 Exercises, 18 Real-Audio Masters / 112 WAVs & 14 Offline Interactive Tools Guide](ch00/research_en/05_exercises_audio_and_labs.md), [HB-06 88 Datasets / 88 Benchmarks / 17 Closed-Source Systems / Quantitative Matrices & `L01–L29` Licenses](ch00/research_en/06_benchmarks_errata_and_licenses.md), and [HB-07 End-to-End Full-Duplex Voice Agent & Omni SFT Capstone](ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).
- **Algorithm Coverage & Third-Party License Notice**: [`ch00/COVERAGE_EN.md`](ch00/COVERAGE_EN.md) · [`ch00/THIRD_PARTY_EN.md`](ch00/THIRD_PARTY_EN.md).
- **268-Repo Upstream Lockfile (9 Categories, 5 Tiers, 2026-12-25) & Isolation Guide**: [`ch00/SOURCES.lock.json`](ch00/SOURCES.lock.json) · [`ch00/upstream/README_EN.md`](ch00/upstream/README_EN.md)—all 268 entries (259 GitHub + 9 Hugging Face) pinned to live 40-char Git SHAs across Categories 1–9; **201** default fetchable (`permissive` 197 + `weak_copyleft` 4) and **67** opt-in, including **`strong_copyleft`** (2 GPL-3.0/AGPL-3.0 repos: `seed-vc`, `unsloth`; requires `--allow-copyleft`) and `non_commercial_research` (65 repos, requires `--allow-non-commercial`).
- **Figure (169 PNG pairs + 45 pedagogical SVG pairs), Site (61 live pages + 28 legacy redirect pages = 89 HTML/site) & PDF Build Toolchain**: [`scripts/README_EN.md`](../../scripts/README_EN.md) · [`reports/snapshots/2026-12.json`](../../reports/snapshots/2026-12.json).

**Dual License**: Original numerical kernels, scripts, and tests here use the **MIT License** ([`LICENSE`](../../LICENSE)); original textbook prose, handbooks, and figures use **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](../../LICENSE-DOCS)). All third-party upstream repositories, weights, and public corpora strictly retain their original licenses and are never relicensed.
