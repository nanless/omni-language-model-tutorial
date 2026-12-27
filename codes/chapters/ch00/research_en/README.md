# Source Analysis & GPU Practical Handbooks Index (HB-00)

🌐 [简体中文](../research/README.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Start here after the book overview when moving from textbook equations to micro-toys, upstream repos, workshops, GPU jobs, or edge runtimes.
> - **What you gain**: Pick the right entry handbook for your hardware in three minutes, and map 26 chapters, 14 micro-toys, Audio Pack v2, 4 workshops, and legacy package IDs.
> - **10-minute minimal path**: Run `.venv/bin/python scripts/omni_lab.py doctor`, then try `omni_lab.py toy 02` and `omni_lab.py workshop smoke`. On GPU nodes, create an isolated `uv` venv per §4.
> - **What to skip first**: If you already know which topic you need (such as codecs or SFT troubleshooting), jump straight to its link in §3.

This directory houses all **8 source-code and GPU practical handbooks**. They pair with the book's **26 core documents**, **169 bilingual figures** with **99 JSON reports** (`729` paths / `54` oracles), **45 chapter SVG pairs and 47 architecture SVG pairs**, **338 runnable exercises**, **14 Karpathy-style audible-failure micro-toys** ([`codes/toys/`](../../../toys/README_EN.md)), and **4 zero-GPU-compatible workshops** ([`workshops/01..04/`](../../../../workshops/README_EN.md)). Audio and interactive companions include **Audio Pack v2** ([`assets/audio/v2/`](../../../../assets/audio/v2/README_EN.md), 37 16 kHz assets) plus **18 real masters, 9 LibriVox clips, and 18 suites of 112 WAVs**, **17 offline browser tools**, **268 locked upstream repos**, and **36 pure-NumPy kernels**. Full model lineages, SOTA matrices, and three-track cost comparisons live in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota)** (rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json)).

> **Information cutoff: 2026-12-25**. This catalog tracks full-duplex APIs and open weights released through `2026-12-25`, including `gemini-live-1/duplex-1`, `gpt-live-1.2`, `Meta Muse Realtime Voice`, `Voxtral 3.1`, `ZONOS3-Small`, `LongCat-AudioDiT2`, `Hy-SimulMT`, and `Ming-3.0`. API maturity, experimental tags, and measurement dates are recorded separately.

> **Unified Semantic CLI (`scripts/omni_lab.py` / `omni-lab`) & Legacy Package Map**: Physical directories preserve their original numbers for import stability. Use `.venv/bin/python scripts/omni_lab.py <doctor|toy|check|workshop|list|labs|run|audio>` in daily study so you never have to memorize offsets:
>
> | Current Chapter & Topic | Compatibility Package (`code_pkg`) | Current Chapter & Topic | Compatibility Package (`code_pkg`) |
> | :--- | :---: | :--- | :---: |
> | `00a`, `Ch 00–03` (Math / Def / Front-End / Codec) | `ch00`–`ch03` (exact) | `Ch 12` (SFT & Offline Pref) / `Ch 13` (Online Audio RL) | **`ch10`** (shared) |
> | `Ch 04` (ASR / S2ST / Speaker) | **`ch05`** | `Ch 14` (Streaming Serving & Edge) | **`ch13`** |
> | `Ch 05` (TTS & Speech Generation) | **`ch06`** | `Ch 15` (Evaluation & Selection) | **`ch14`** |
> | `Ch 06` (Multi-Stream Omni Backbones) | **`ch04`** | `Ch 16` (Safety, Watermarking & Privacy) | **`ch17`** |
> | `Ch 07–08` (Audio Understanding / Music & AV) | `ch07`–`ch08` (exact) | `Ch 17` (Continuous & Diffusion LM) | **`ch16`** |
> | `Ch 09` (Full-Duplex Dialogue) | **`ch11`** | `Ch 18` (Spatial Audio & Array Bridge) | **`ch15`** |
> | `Ch 10` (Voice Agent Engineering) | **`ch12`** | `Ch 19` (Embodied Avatars & GUI) | **`ch18`** |
> | `Ch 11` (Data Engineering & Pretraining) | **`ch09`** | `Ch 20` (Clinical, Neuro & Scientific) / `App A–C` | **`ch19`** / `appendix_a..c` |

> **Beginner Reading Convention**: [`HB-01`](01_codecs_and_tokenizers.md#sec-1)–[`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) focus on **20-line runnable Hello-World → core upstream source anatomy → critical flag red-line tables → isolated reproduction recipes**. Redundant reference tables are consolidated into the [Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota) and [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-0).

---

## 1. Hardware-Routed Quickstart (Beginner Gateway)

| Hardware Tier | Typical Device | Recommended Entry Path | Milestones Unlocked |
| :--- | :--- | :--- | :--- |
| **Tier 0 · Zero-GPU Laptop** | Any macOS / Linux / Windows laptop (CPU or Apple Silicon) | `omni-lab doctor` → `omni-lab toy 01..14` → [`HB-05`](05_exercises_audio_and_labs.md#sec-1) → [`workshops/01..04/`](../../../../workshops/README_EN.md) (`--mode cpu-offline`) → [`HB-01`](01_codecs_and_tokenizers.md#sec-1) CPU check | Run 14 audible failure toys, 338 exercises, 20 workshop smoke tests, Audio Pack v2 blind listening, and CPU Mimi or Pocket TTS |
| **Tier 1 · Single 16–24 GiB GPU** | Single RTX 4090 / A10G / L4 / T4 workstation or cloud instance | [`HB-02`](02_asr_tts_and_omni_models.md#sec-1) flagship inference → [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1) single-GPU LoRA → [`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) serving & quantization | Run `Granite 5.0` / `CosyVoice 3` / `F5-TTS` / `MiDashengLM-7B`; finish 3-clip overfit check, single-GPU LoRA, and `vLLM` serving |
| **Tier 2 · Multi-GPU 4×/8× A100/H100** | Multi-GPU training node or high-VRAM serving cluster (48–80 GiB/GPU) | [`HB-03`](03_training_sft_and_rl_recipes.md#sec-2-5) GRPO/GSPO/DiffRO → [`HB-04`](04_serving_edge_and_voice_agents.md#sec-5) disaggregated `vLLM-Omni` | Reproduce `Qwen3-Omni-30B-A3B` ZeRO-3 / Megatron MoE, `verl-omni` RL, and Thinker/Talker disaggregated `vLLM-Omni` & `Gander` |
| **Tier 3 · Release Audit & Production** | Engineering teams preparing commercial rollout | [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-0) licenses & eval discipline → [Ecosystem Dashboard](../../../../site_en/ecosystem.html#tab-license) → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md#sec-1) 4-workshop sign-off | Complete four-layer license review, block NC taint and metric drift, and ship sub-400 ms WebRTC + MCP voice agents |

---

## 2. Bridge Between Pure-NumPy Kernels, Micro-Toys & Upstream Handbooks

| Core Topic & Chapters | Pure-NumPy Kernels / Toys | Upstream Repos & Workshops | Entry Handbook |
| :--- | :--- | :--- | :--- |
| Mel spectra, causal RF & neural codecs (Ch 2–3) | `ch02/ch03` kernels; `toy01`–`toy03` | `kyutai-labs/moshi`, `neuphonic/neucodec`, `Qwen3-TTS`; `workshops/02` | [`HB-01`](01_codecs_and_tokenizers.md#sec-1) |
| Streaming ASR, flow TTS & understanding (Ch 4–8) | `ch05/ch06/ch08` kernels; `toy04`–`toy06`, `toy13` | `CosyVoice`, `F5-TTS`, `pocket-tts`, `Qwen3-Omni` | [`HB-02`](02_asr_tts_and_omni_models.md#sec-1) |
| Data curation, anti-forgetting SFT & RL (Ch 11–13) | `ch09/ch10` kernels; `toy08`–`toy09` | `ms-swift`, `verl-omni`, `Amphion`, `trl`; `workshops/03` | [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1) |
| Full-duplex FSM, serving & safety (Ch 9–10, 14, 16) | `ch11/ch12/ch13/ch17` kernels; `toy07`, `toy10`–`toy12`, `toy14` | `MiniCPM-V`, `llama.cpp-omni`, `vllm-omni`, `pipecat`; `workshops/01 & 04` | [`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) |

---

## 3. Overview of All 8 Handbooks (26 Core Docs + 8 Handbooks + 4 Workshops)

| ID | File | Core Chapters | Scope & Key Upstream Targets | Status |
| :--- | :--- | :--- | :--- | :---: |
| **HB-00** | [`README.md`](README.md) (this page) | Full book | Hardware-routed quickstart, `omni-lab` CLI, 47-diagram architecture index, micro-toys & workshops index | Published |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md#sec-1) | Ch 2–3 | `Mimi`, `S3 Tokenizer`, `X-Codec 2.0`, `Qwen3-TTS-12Hz`, `FocalCodec`, `MOSS-Audio-Tokenizer`, `NeuCodec` & vocoder comparison | Published |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md#sec-1) | Ch 4–8 | Streaming ASR anatomy, `Pocket TTS`, `Granite 5.0 TurboCTC`, `CosyVoice 3`, `Qwen3-Omni`, `AF-Next`, `MiDashengLM`, `SAM Audio` | Published |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md#sec-1) | Ch 11–13 | 3-clip overfit check, `ms-swift` (LoRA / ZeRO-3 / Megatron MoE / GRPO / GSPO), `verl-omni`, `Emilia-Pipe`/`Lhotse` | Published |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md#sec-1) | Ch 9–10, 14 | `MiniCPM-o 4.5`, `llama.cpp-omni`, `Gander`, `vLLM-Omni`, `SGLang-Omni`, `VoxServe`, mixed quant & `LiveKit`/`Pipecat`/MCP | Published |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md#sec-1) | Ch 0–20 & App A–C | `omni-lab doctor/toy/check/workshop`, 14 micro-toys, 338 exercises + 12 `CAP` design problems, Audio Pack v2 (37 clips) + 112 WAVs, 17 offline browser tools & 4 workshops | Published |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md#sec-0) | Ch 15 & full book | Six-track selector, traffic-light checklist, anti-drift eval methodology, safety guardrails & anonymization, `L01`–`L29` ledger, links to `ecosystem.html` | Published |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md#sec-1) | Ch 9–16 & App B | Master guide to [`workshops/01..04/`](../../../../workshops/README_EN.md): duplex MCP, red-lines CI, bilingual SFT stitching & safety gates | Published |

---

## 4. Environment Isolation & Common Setup Troubleshooting

The root `.venv` targets `Python >= 3.10` (`3.12+` recommended) and pins only lightweight zero-GPU dependencies so all 14 micro-toys, 338 exercises, 4 workshops (`--mode cpu-offline`), and offline builds stay deterministic. Create separate external `uv` environments for PyTorch/CUDA, `vLLM-Omni`, `ms-swift`, `llama.cpp-omni`, or `LiveKit`/`Pipecat`:

```bash
# Create an isolated GPU reproduction venv outside the repo (independent of root .venv)
uv venv ~/venvs/omni-layer2 --python 3.11
source ~/venvs/omni-layer2/bin/activate
```

| Common Setup Failure | Root Cause | Quick Diagnosis & Fix |
| :--- | :--- | :--- |
| **PyTorch vs. CUDA driver mismatch** | Default PyPI wheel targets a newer CUDA runtime than host driver | Run `nvidia-smi` to check max CUDA, then pass `--index-url https://download.pytorch.org/whl/cu124` |
| **Hugging Face weight timeout** | Cross-region throttling or missing local cache | Set `export HF_HOME=~/cache/hf` and mirror `export HF_ENDPOINT=https://hf-mirror.com` |
| **Apple Silicon `MPS` op error** | Certain resamplers, complex FFTs, or 1D convs lack Metal kernels | Set `export PYTORCH_ENABLE_MPS_FALLBACK=1`, or switch to `mlx-audio` / `llama.cpp-omni` |
| **`transformers` version clash** | `Qwen2-Audio` pins `4.48.*`, while `Qwen3-ASR`/`Qwen3-Omni` need `>=4.50` | Split into separate `uv venv` envs by model family (see [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1-2) §1.2) |

---

## 5. Four-Level Evidence Badges, Citation Verification & Maintainer Governance

- **`[A-Source Verified]`**: Architecture, class names, and tensor shapes checked line by line against pinned commits or upstream source.
- **`[B-Official Docs & Paper]`**: Verified directly against primary arXiv preprints, technical reports, or official API documentation.
- **`[C-Isolated GPU Recipe]`**: Minimal runnable CLI, YAML, or Python recipe requiring an isolated GPU or client environment.
- **`[D-Indexed Only]`**: Registered in [`SOURCES.lock.json`](../SOURCES.lock.json) without local compilation or weight download yet.

> **Citation Verification & Maintainer Governance**: All 831 active arXiv citations are indexed in [`reports/reference_titles.json`](../../../../reports/reference_titles.json), [`claim_readings.json`](../../../../reports/claim_readings.json), and [`paper_readings.tsv`](../../../../reports/paper_readings.tsv) (review protocol in [`docs/evidence-review.md`](../../../../docs/evidence-review.md#english)). Maintainer-only CI denylist rules—the 21 permanently banned arXiv IDs, 6 retired acronyms, 18 repo migrations, and citation errata—live exclusively in **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md#english)**.

### 5.1 Master Index of All 47 System Architecture Diagrams (`ARCH-01`–`ARCH-47`)

The tutorial ships **47 native bilingual system architecture SVGs** (31 in Vol. 1/Vol. 2 core chapters `ARCH-01..30` and `ARCH-47`, plus 16 in Vol. 2 handbooks `ARCH-31..46`). All diagrams follow a unified five-color role palette and three-line connector grammar for fast lookup across PDF, offline site, and GitHub:

| ID | Covered Systems | Exact Chapter / Handbook Link | Core Architectural Focus |
| :-: | :--- | :--- | :--- |
| **ARCH-01** | `WavLM` / `BEST-RQ` / `BEATs` / `EAT` & `MERT` | [Ch. 2 §2.3](../../../../chapters_en/02_acoustic-frontends-ssl.md#sec-2-3) | Four SSL encoders contrasting masked prediction, random-projection quantization, and music spectrogram pretraining |
| **ARCH-02** | `AuT` / `SALMONN` / `Voxtral` + five adapters | [Ch. 2 §2.4](../../../../chapters_en/02_acoustic-frontends-ssl.md#sec-2-4) | Audio front-ends compressing frame rates into LLMs via linear stacking, convs, Q-Former, and cross-attention |
| **ARCH-03** | `EnCodec` / `DAC` / `S3` / `X-Codec 2.0` / `Voxtral Codec` | [Ch. 3 §3.2](../../../../chapters_en/03_neural-codecs-tokenizers.md#sec-3-2) | Three codec generations from multi-stage RVQ to single-stream 8D FSQ and hybrid semantic-acoustic quantization |
| **ARCH-04** | `Mimi` / `MOSS-Audio-Tokenizer` / `FocalCodec` | [Ch. 3 §3.3](../../../../chapters_en/03_neural-codecs-tokenizers.md#sec-3-3) | Mimi 12.5 Hz parallel Split-RVQ anatomy contrasted with CNN-free causal CAT and single-stream BSQ |
| **ARCH-05** | `Whisper` / `Parakeet-TDT` / `Granite TurboCTC` / `Qwen3-ASR` | [Ch. 4 §4.1](../../../../chapters_en/04_asr-translation-speaker.md#sec-4-1) | Four ASR eras spanning AED, duration-skipping Transducers, high-throughput CTC, and multilingual LLM-ASR |
| **ARCH-06** | `ReDimNet` / `Sortformer` / `PSE` / `AV-TSE` | [Ch. 4 §4.4](../../../../chapters_en/04_asr-translation-speaker.md#sec-4-4) | Speaker enrollment embeddings, arrival-order streaming diarization, and audio-visual target speaker extraction |
| **ARCH-07** | `CosyVoice 2/3` / `Qwen3-TTS-12Hz` / `VALL-E` | [Ch. 5 §5.1](../../../../chapters_en/05_tts-speech-generation.md#sec-5-1) | Flagship AR and hybrid streaming TTS: 25 Hz FSQ flow matching vs. 12.5 Hz strictly causal direct decoding |
| **ARCH-08** | `F5-TTS` / `MaskGCT` / `ZipVoice` / `Kokoro-82M` | [Ch. 5 §5.2](../../../../chapters_en/05_tts-speech-generation.md#sec-5-2) | Non-AR OT-CFM, two-stage masked parallel synthesis, and lightweight fast edge TTS architectures |
| **ARCH-09** | `LLaMA-Omni 1/2` / `Mini-Omni 1/2` | [Ch. 6 §6.1](../../../../chapters_en/06_multistream-omni-architectures.md#sec-6-1) | Early parallel decoupled streaming speech dialogue: leading text driving parallel acoustic codebooks |
| **ARCH-10** | `GLM-4-Voice` / `Step-Audio 2` / `Kimi-Audio` / `MiMo-Audio` | [Ch. 6 §6.2](../../../../chapters_en/06_multistream-omni-architectures.md#sec-6-2) | Four unified backbones trading off interleaved text-speech, dual continuous/discrete inputs, and dual heads |
| **ARCH-11** | `Qwen2.5-Omni` → `Qwen3-Omni` → `Qwen3.5-Omni` | [Ch. 6 §6.3](../../../../chapters_en/06_multistream-omni-architectures.md#sec-6-3) | Three Thinker-Talker generations: MoE sparsity, 3D TMRoPE clocks, and hybrid Gated DeltaNet layers |
| **ARCH-12** | `CLAP` / `SALMONN` / `Qwen2-Audio` / `AF3` / `Emotion2Vec` | [Ch. 7 §7.1](../../../../chapters_en/07_audio-understanding-reasoning.md#sec-7-1) | Four perception topologies across contrastive retrieval, long-audio QA, and paralinguistic emotion sensing |
| **ARCH-13** | `Step-Audio-R1 / R1.5` / `AudioSAE` | [Ch. 7 §7.4](../../../../chapters_en/07_audio-understanding-reasoning.md#sec-7-4) | Acoustically grounded MGRD CoT, Rubric RLHF, and sparse autoencoder inference-time steering |
| **ARCH-14** | `MusicGen` / `Stable Audio` / `DiffRhythm` / `ACE-Step 1.5` | [Ch. 8 §8.1](../../../../chapters_en/08_music-sfx-av-generation.md#sec-8-1) | Full-song music and wideband SFX: delayed AR, latent diffusion, non-AR flows, and hybrid planning DiT |
| **ARCH-15** | `dGSLM` / `OmniFlatten` / `LSLM` | [Ch. 9 §9.3](../../../../chapters_en/09_full-duplex-dialogue.md#sec-9-3) | Three foundational full-duplex roots: dual-tower cross-attention, flattened single stream, and dual-channel fusion |
| **ARCH-16** | `Moshi` / `PersonaPlex-7B` | [Ch. 9 §9.3](../../../../chapters_en/09_full-duplex-dialogue.md#sec-9-3) | 12.5 Hz lockstep dual-stream backbone + depth decoder and PersonaPlex three-cut persona control |
| **ARCH-17** | `MiniCPM-o 4.5 (9B)` 1 Hz TDM | [Ch. 9 §9.3](../../../../chapters_en/09_full-duplex-dialogue.md#sec-9-3) | 1-second proactive audiovisual time-division units, control-first tokens, and async TTS synthesis |
| **ARCH-18** | `Freeze-Omni` / `VITA-1.5` / `FlexDuo` | [Ch. 9 §9.3](../../../../chapters_en/09_full-duplex-dialogue.md#sec-9-3) | Frozen backbone with state sidecar, dual-instance hot-swap listening, and external Idle filtering |
| **ARCH-19** | `SyncLLM` / `SALMONN-omni` / `VoiceChat` / `DuplexSLA` | [Ch. 9 §9.3](../../../../chapters_en/09_full-duplex-dialogue.md#sec-9-3) | Wall-clock chunks, codec-free continuous streams, dual-rate encoders, and three-channel parallel tool duplex |
| **ARCH-20** | `AEC` → `VAD` → `EOT/VAP` → five-state FSM | [Ch. 9 §9.2](../../../../chapters_en/09_full-duplex-dialogue.md#sec-9-2) | Front-end duplex perception and control loop: echo reference, Schmitt hysteresis, and backchannel gating |
| **ARCH-21** | `LiveKit` / `Pipecat` / `TEN` Voice Agent stacks | [Ch. 10 §10.1](../../../../chapters_en/10_voice-agent-engineering.md#sec-10-1) | WebRTC transport, semantic endpointing, persistent memory, and word-timestamp three-way rollback |
| **ARCH-22** | `WebDataset` / `Lhotse` / `varlen` + 5-stage pretraining | [Ch. 11 §11.3](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md#sec-11-3) | Dynamic duration bucketing and block-diagonal padding-free packing feeding progressive 4-modal pretraining |
| **ARCH-23** | Multi-stream SFT mask / `MoLoRA` / `DPO` vs `SimPO` vs `KTO` | [Ch. 12 §12.1](../../../../chapters_en/12_multimodal-sft-and-preference.md#sec-12-1) | Text replay and modular LoRA anti-forgetting stack plus offline preference duration-bias correction |
| **ARCH-24** | `verl-omni` / `GRPO-GSPO` / `DiffRO` / `DuplexPO` | [Ch. 13 §13.1](../../../../chapters_en/13_audio-reinforcement-learning.md#sec-13-1) | Async rollout online RL, differentiable acoustic rewards, flow-matching SDEs, and duplex critical windows |
| **ARCH-25** | `vLLM-Omni` / `SGLang-Omni` / `VoxServe` | [Ch. 14 §14.2](../../../../chapters_en/14_streaming-serving-edge.md#sec-14-2) | Cloud omni serving dual paradigms: cross-GPU stage pools vs. single-GPU spatial SM partitioning |
| **ARCH-26** | Deepfake detection / `TFL` localization / 3-gen watermarks | [Ch. 16 §16.2](../../../../chapters_en/16_safety-watermarking-privacy.md#sec-16-2) | Millisecond partial-spoof localization and waveform, latent, and token-graph codec-robust watermarks |
| **ARCH-27** | `MELLE` / $\sigma$-VAE / `DIFFA-2` / block-diffusion LM | [Ch. 17 §17.2](../../../../chapters_en/17_continuous-and-diffusion-audio-lm.md#sec-17-2) | Paradigm F dual tracks: codec-free continuous latent AR and absorbing-mask parallel discrete diffusion |
| **ARCH-28** | Physical arrays / `Spatial AuT` / open-fit hearing aids | [Ch. 18 §18.1](../../../../chapters_en/18_spatial-array-enhancement-bridge.md#sec-18-1) | Phase-preserving FOA bridge into omni LLMs and the `<= 5 ms` hearing-aid comb-filter latency wall |
| **ARCH-29** | `TaoAvatar` / `UITron-Speech` / `Audio-VLA` | [Ch. 19 §19.2](../../../../chapters_en/19_embodied-av-avatars-gui-agents.md#sec-19-2) | 24 kHz audio master clock syncing 30 fps avatars, screen-aware GUI gates, and embodied E-stop loops |
| **ARCH-30** | Clinical acoustics / `SPARC` / 10 ms BCI / bearing faults | [Ch. 20 §20.1](../../../../chapters_en/20_clinical-neuro-and-scientific-acoustics.md#sec-20-1) | Atypical speech deconfounding, articulatory kinematics, instant BCI decoding, and bio/industrial acoustics |
| **ARCH-31** | `Mimi` / `NeuCodec` / `S3Tokenizer` axis contracts | [HB-01 §2.3](01_codecs_and_tokenizers.md#sec-2-3) | Cross-repo `(B,Q,T) <-> (B,T,Q)` canonicalizer blocking square ambiguity and padded-tail leaks |
| **ARCH-32** | `BigVGAN v2` / `Vocos` / `HiFTNet` / `Code2Wav` | [HB-01 §3.1](01_codecs_and_tokenizers.md#sec-3-1) | Four neural vocoders: anti-aliased periodic activations, iSTFT spectral synthesis, and 97 ms causal streaming |
| **ARCH-33** | `qwen3-asr` / `funasr` / `Qwen3-Omni` / `CosyVoice 3` | [HB-02 §2.3](02_asr_tts_and_omni_models.md#sec-2-3) | Function-level flow across four flagship repos: VAD-LCP stabilizer, three projectors, and 3-way audio flags |
| **ARCH-34** | `SeamlessStreaming` / `Hibiki` | [HB-02 §3.1](02_asr_tts_and_omni_models.md#sec-3-1) | End-to-end S2ST flagships: EMMA monotonic voice-preserving policy vs. dual-stream inner-monologue translation |
| **ARCH-35** | `Sesame CSM` / `Dia` / `IndexTTS 2` / `MegaTTS 3` / `Fish S2-Pro` | [HB-02 §4.3](02_asr_tts_and_omni_models.md#sec-4-3) | Four conversational TTS families: two-speaker dialogue, non-verbal tags, duration decoupling, and sparse flows |
| **ARCH-36** | `Gemma 3n/4` / `Phi-4-Multimodal` / `Voxtral` | [HB-02 §4.7](02_asr_tts_and_omni_models.md#sec-4-7) | MatFormer elastic sub-networks, frozen-base modality LoRAs, and low-latency edge-to-cloud backbones |
| **ARCH-37** | `MMAudio` / `ThinkSound` / `Meta SAM Audio` | [HB-02 §4.5](02_asr_tts_and_omni_models.md#sec-4-5) | 25 Hz frame-synced V2A, script-CoT DiT, and 464D dual-track energy-conserving prompted separation |
| **ARCH-38** | `ms-swift` / `verl-omni` / DeepSpeed ZeRO-2 vs ZeRO-3 | [HB-03 §2.4](03_training_sft_and_rl_recipes.md#sec-2-4) | Omni freezing and three-tower stitching, HybridFlow async RL, and `ENABLE_AUDIO_OUTPUT=0` deadlock root cause |
| **ARCH-39** | `gpt-realtime / gpt-live-1.2` / `gemini-live-1 & duplex-1` | [HB-04 §1.4](04_serving_edge_and_voice_agents.md#sec-1-4) | Closed real-time omni API black-box event contracts vs. white-box self-hosted open stacks |
| **ARCH-40** | `MiniCPM-o 4.5` Gateway / Worker / Backend | [HB-04 §2.3](04_serving_edge_and_voice_agents.md#sec-2-3) | Stateless ingress routing, LRU session affinity, 1 Hz TDM hot-switching, and Python/C++ dual backends |
| **ARCH-41** | `llama.cpp-omni` 5-GGUF + ANE + three-thread queues | [HB-04 §3.2](04_serving_edge_and_voice_agents.md#sec-3-2) | Python-free 16 GiB edge deployment, lock-free ring queues, and 4000/3500 hysteresis RoPE left-shifting |
| **ARCH-42** | `Gander` dual-brain + `TaskLedger` + Stdio MCP | [HB-04 §4.2](04_serving_edge_and_voice_agents.md#sec-4-2) | 1 Hz spoken cerebellum with background cerebrum, `event_gen == active.gen_id` fence, and pull-based MCP |
| **ARCH-43** | 8-element eval pipeline + 268-repo 4-layer license gate | [HB-06 §1.1](06_benchmarks_errata_and_licenses.md#sec-1-1) | Pinned normalization, five-axis confidence checks, and fail-closed `L01–L29` four-layer license enforcement |
| **ARCH-44** | `Workshop 1–4` zero-GPU engineering pipeline | [HB-07 §1.1](07_capstone_voice_agent_and_omni_sft.md#sec-1-1) | Shared real-WAV bus driving duplex, Four-Red-Lines CI, anti-forgetting stitching, and watermark/E-stop gates |
| **ARCH-45** | `QuaRot`/`KIVI`/`SPAR-K`/`IntMeanFlow` + three edge stacks | [HB-04 §5.2](04_serving_edge_and_voice_agents.md#sec-5-2) | Heterogeneous quantization and few-step distillation bridged to `ExecuTorch`/`mlx-audio`/`LiteRT` with OLA |
| **ARCH-46** | `CADV`/`AudioGuard`/`SARSteer` + `McAdams`/`VoicePrivacy` | [HB-06 §3.4](06_benchmarks_errata_and_licenses.md#sec-3-4) | Four-stage real-time audio safety guardrails and LPC pole warping vs. three-way neural voice anonymization |
| **ARCH-47** | Four neural speech enhancement and separation routes | [Ch. 18 §18.2](../../../../chapters_en/18_spatial-array-enhancement-bridge.md#sec-18-2) | Discriminative masking, generative flow matching, target speaker extraction, and observation-addition artifact control |
