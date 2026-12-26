# Layer-2 Source Analysis & GPU Reproduction Handbooks Index (HB-00)

🌐 [简体中文](../research/README.md) ｜ **English**

This directory hosts all **8 Layer-2 source-code and engineering reproduction handbooks**, accompanying the book's **26 core documents, 169 bilingual architecture figures, 99 quantitative JSON reports (729 paths / 54 oracles), 39 paired chapter teaching SVGs, 338 runnable exercises, 840 unit tests (80 modules), 18 bundled real-audio master clips + 9 standalone LibriVox excerpts + 18 suites (112 WAVs), 14 offline interactive tools (6 full labs + 8 chapter micro-simulators), 268 locked upstream repositories (259 GitHub + 9 Hugging Face; 201 default-allowed / 67 explicitly isolated), and 36 pure-NumPy kernels**. Layer-1 chapters focus on durable theory and zero-GPU deterministic experiments, whereas Layer-2 handbooks cover upstream source anatomies, GPU training and serving recipes, four-layer license audits (`L01`–`L29`, 29 traps), and end-to-end delivery.

> **Information cutoff: 2026-12-25**. This directory covers full-duplex APIs and open-weight models released through `2026-12-25`, including `gemini-live-1/duplex-1`, `gpt-live-1.2`, `Meta Muse Realtime Voice`, `Voxtral 3.1`, `ZONOS3-Small`, `LongCat-AudioDiT2`, `Hy-SimulMT`, and `Ming-3.0`. API status, model version, and measurement dates are tracked separately; verify split and input conditions before citing a benchmark or cost estimate.

> **26-Chapter ↔ Compatibility Code Package (`chXX`) Quick Lookup**: To preserve import stability across 7,000+ historical test and script references, physical package directories retain their initial names (`code_pkg` in `scripts/book_manifest.json`). Map current 26-document chapter IDs to compatibility packages below, or invoke the unified semantic CLI `.venv/bin/python scripts/omni_lab.py run <chID|exerciseID>` for automatic routing (for example, `.venv/bin/python scripts/omni_lab.py run E06-01` or `.venv/bin/python scripts/omni_lab.py run ch06 --exercise E06-01`):
>
> | Current Chapter Number & Topic | Compatibility Package (`code_pkg`) | Current Chapter Number & Topic | Compatibility Package (`code_pkg`) |
> | :--- | :---: | :--- | :---: |
> | `00a`, `Ch 00–03` (Math / Problem / Front-Ends / Codecs) | `ch00`–`ch03` (identical) | `Ch 12` (SFT & Offline Pref.) / `Ch 13` (Online Audio RL) | **`ch10`** (shared) |
> | `Ch 04` (ASR / S2ST / Speaker) | **`ch05`** | `Ch 14` (Streaming Serving & Edge) | **`ch13`** |
> | `Ch 05` (TTS Speech Generation) | **`ch06`** | `Ch 15` (Evaluation & Selection) | **`ch14`** |
> | `Ch 06` (Multi-Stream Omni Backbones) | **`ch04`** | `Ch 16` (Safety, Watermarks & Law) | **`ch17`** |
> | `Ch 07–08` (Understanding / Music, SFX & AV) | `ch07`–`ch08` (identical) | `Ch 17` (Continuous & Diffusion LMs) | **`ch16`** |
> | `Ch 09` (Full-Duplex Dialogue) | **`ch11`** | `Ch 18` (Spatial Audio & Array Bridge) | **`ch15`** |
> | `Ch 10` (Voice Agent Engineering) | **`ch12`** | `Ch 19` (Embodied Avatars & GUI) | **`ch18`** |
> | `Ch 11` (Data & Multimodal Pre-Training) | **`ch09`** | `Ch 20` (Clinical, Neural & Bio) / `App A–C` | **`ch19`** / `appendix_a..c` |

> **Beginner Reading Convention**: [`HB-01`](01_codecs_and_tokenizers.md)–[`HB-04`](04_serving_edge_and_voice_agents.md) follow a uniform **four-step progressive structure**: start with a **20-line minimal runnable Hello-World**, walk through a **line-by-line core upstream source anatomy**, review a **critical flag red-line table** (why each flag exists and what breaks when misconfigured), and keep full model-selection and license catalogs at the end as lookup dictionaries so beginners never hit a wall of tables up front.

---

## 1. Three-Minute Hardware-Routed Quickstart (Beginner Gateway)

You do not need a multi-GPU cluster to start experimenting. Match your available hardware to the tier below and open the handbooks in the recommended order:

| Hardware Tier | Target Device | Recommended Starting Path | Milestones Runnable in This Tier |
| :--- | :--- | :--- | :--- |
| **Tier 0 · Zero-GPU Everyday Laptop** | Any macOS / Linux / Windows laptop (CPU-only or Apple Silicon) | [`HB-05`](05_exercises_audio_and_labs.md) → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md) zero-cost dry run → [`HB-01`](01_codecs_and_tokenizers.md) CPU check | Run all 36 pure-NumPy kernels and 338 exercises; execute Mimi encode/decode, Pocket TTS, or `sherpa-onnx` streaming ASR on CPU using bundled repo WAVs |
| **Tier 1 · Single 16–24 GiB GPU** | RTX 4090 / A10G / L4 / T4 workstation or cloud instance | [`HB-02`](02_asr_tts_and_omni_models.md) flagship inference → [`HB-03`](03_training_sft_and_rl_recipes.md) single-GPU LoRA SFT → [`HB-04`](04_serving_edge_and_voice_agents.md) serving & heterogeneous quantization | Run `Granite 5.0` / `CosyVoice 3` / `F5-TTS` / `MiDashengLM-7B`; finish a 10-minute `Qwen3-ASR` or `Qwen2.5-Omni` overfit sanity check and single-GPU LoRA; deploy single-GPU `vLLM` and `optimum-quanto` quantization |
| **Tier 2 · Multi-GPU 4×/8× A100/H100** | Multi-GPU training node or high-VRAM serving cluster (48–80 GiB/GPU) | [`HB-03`](03_training_sft_and_rl_recipes.md) GRPO/GSPO/DiffRO → [`HB-04`](04_serving_edge_and_voice_agents.md) disaggregated `vLLM-Omni` | Reproduce `Qwen3-Omni-30B-A3B` ZeRO-3 / Megatron MoE, `verl-omni` distributed RL, Thinker/Talker stage-disaggregated `vLLM-Omni`, and `Gander` 3-GPU isolated serving |
| **Tier 3 · Production Audit & End-to-End Delivery** | Engineering teams preparing production rollout or commercial release | [`HB-06`](06_benchmarks_errata_and_licenses.md) license & benchmark audit → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md) WebRTC Voice Agent capstone | Complete four-layer open-source license clearance, block NC data taint and benchmark protocol drift, and ship a sub-400 ms WebRTC + MCP voice agent and bilingual fine-tuning acceptance loop |

---

## 2. Bridge Between Layer-1 Pure-NumPy Kernels & Layer-2 Upstream Repos

After reading the textbook equations and running the pure-NumPy experiments, jump straight to the matching upstream open-source codebase and GPU reproduction handbook:

| Core Topic & Companion Chapters | Layer-1 Pure-NumPy Kernels | Layer-2 Upstream Open-Source Targets | Entry Handbook |
| :--- | :--- | :--- | :--- |
| Mel spectrograms, causal receptive fields & neural codecs (Ch. 2–3) | `ch02/core/stft_mel.py`, `ch03/core/vq_rvq_fsq.py`, `ch03/core/vocoder_gan_flow.py` | `kyutai-labs/moshi` (Mimi Split-RVQ), `neuphonic/neucodec` (8D FSQ), `QwenLM/Qwen3-TTS` | [`HB-01`](01_codecs_and_tokenizers.md) |
| Streaming ASR, flow-matching TTS & audio understanding (Ch. 4–8) | `ch05/core/ctc_rnnt_beam.py`, `ch06/core/tts_flow_g2p.py`, `ch08/core/flow_matching_dit.py` | `FunAudioLLM/CosyVoice`, `SWivid/F5-TTS`, `kyutai-labs/pocket-tts`, `QwenLM/Qwen3-Omni` | [`HB-02`](02_asr_tts_and_omni_models.md) |
| Data curation, anti-forgetting SFT & audio RL (Ch. 11–13) | `ch09/core/data_pretraining.py`, `ch10/core/data_curriculum_mixer.py`, `ch10/core/grpo_dpo_diffro_toy.py` | `modelscope/ms-swift`, `verl-project/verl-omni`, `open-mmlab/Amphion`, `huggingface/trl` | [`HB-03`](03_training_sft_and_rl_recipes.md) |
| Full-duplex state machines, serving & heterogeneous quantization (Ch. 9–10, 14) | `ch11/core/duplex_state_machine.py`, `ch12/core/turn_rollback_memory.py`, `ch13/core/hetero_quantization.py` | `OpenBMB/MiniCPM-V`, `OpenBMB/llama.cpp-omni`, `vllm-project/vllm-omni`, `pipecat-ai/pipecat` | [`HB-04`](04_serving_edge_and_voice_agents.md) |

See the table above for spectral calculations. [Analyze the layer chain](../../ch02/core/receptive_field.py) with `analyze_conv1d_chain`. Convert a span of three Mel frames using `mel_rf_to_waveform_samples`. A 400-sample window and 160-sample hop cover 400 + 2 × 160 = 720 samples.

---

## 3. Overview of All 8 Handbooks (26 Core Documents + 8 Handbooks)

| ID | File | Companion Chapters | Topic & Core Source Targets | Status |
| :--- | :--- | :--- | :--- | :---: |
| **HB-00** | [`README.md`](README.md) (this page) | Full book | Hardware-routed quickstart, Layer-1/Layer-2 bridge, environment isolation rules & verification gates | Published |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | Ch. 2–3 | `Mimi`, `S3 Tokenizer`, `X-Codec 2.0`, `Qwen3-TTS-12Hz`, `FocalCodec`, `MOSS-Audio-Tokenizer`, `NeuCodec`, and SSL taxonomy | Published |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | Ch. 4–8 | Streaming ASR source anatomy, `Pocket TTS`, `Granite 5.0 TurboCTC`, `CosyVoice 3`, `Qwen3/3.5/3.8-Omni`, `AF-Next`, `MiDashengLM`, `SAM Audio` | Published |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | Ch. 11–13 | 10-minute overfit check, `ms-swift` (LoRA / ZeRO-3 deadlock anatomy / Megatron MoE / GRPO / GSPO), `verl-omni`, `Emilia-Pipe`/`Lhotse`, `TRL`, `OpenRLHF` | Published |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | Ch. 9–10, 14 | `MiniCPM-o 4.5`, `llama.cpp-omni`, `Gander`, `vLLM-Omni`, `SGLang-Omni`, `VoxServe`, heterogeneous quantization, edge runtimes & `LiveKit`/`Pipecat`/MCP | Published |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | Ch. 0–20 & App. A–C | 338 zero-GPU exercises (with `omni-lab` semantic CLI & `--mode student` workbench), 840 unit tests (80 modules), 36 pure-NumPy kernels, 18 bundled real-audio master clips + 9 standalone LibriVox excerpts + 18 suites (112 WAVs, `--guide --lang {zh,en}` & `--custom-*`), 169 figures, 39 paired chapter teaching SVGs, 99 quantitative JSON reports (729 paths / 54 oracles) & 14 offline interactive tools (6 full labs + 8 chapter micro-simulators) | Published |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | Ch. 15 & full book | Single-entity corpora & benchmark catalogs, `2026-12-25` 7-matrix snapshot, 268 locked-repo four-layer license audit (`L01`–`L29`, 29 traps) & errata ledger | Published |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md) | Ch. 9–16 & App. B | 4-stage beginner capstone roadmap (`Stage A–D`) & 6-dimension acceptance rubric; End-to-End WebRTC Voice Agent (Pipecat/LiveKit + MCP + phantom rollback) & bilingual Omni LoRA fine-tuning and deployment | Published |

---

## 4. Environment Isolation & Common Setup Troubleshooting

The repository root `.venv` requires `Python >= 3.12` and locks only six lightweight zero-GPU packages to keep pure-NumPy exercises and offline builds deterministic across platforms. When reproducing PyTorch/CUDA, `vLLM-Omni`, `ms-swift`, `llama.cpp-omni`, or `LiveKit`/`Pipecat`, create an isolated environment outside the repo with `uv` or `python3 -m venv` rather than modifying the root `.venv`.

```bash
# Example: create an isolated GPU reproduction environment outside the repo
# --python 3.11 here applies only to the external GPU env and is independent of the root .venv (Python >= 3.12)
uv venv ~/venvs/omni-layer2 --python 3.11
source ~/venvs/omni-layer2/bin/activate
```

| Common Setup or Runtime Blocker | Root Cause | Fast Diagnosis & Fix |
| :--- | :--- | :--- |
| **PyTorch vs. host CUDA driver mismatch** | Default PyPI wheels ship a CUDA runtime newer than the host driver, raising `CUDA driver version is insufficient` | Run `nvidia-smi` to check the max supported CUDA version, then install with `--index-url https://download.pytorch.org/whl/cu124` (matching wheel) |
| **Hugging Face weight download stalls or resets** | Transient cross-region drops or missing persistent cache trigger repeated full downloads | Pin cache via `export HF_HOME=~/cache/hf`; in restricted networks set a mirror such as `export HF_ENDPOINT=https://hf-mirror.com` |
| **Apple Silicon raises unsupported `MPS` op errors** | Certain audio resampling, complex FFT, or 1D convolution ops lack Metal backend kernels | Set `export PYTORCH_ENABLE_MPS_FALLBACK=1` before launching scripts, or switch directly to native `mlx-audio` / `llama.cpp-omni` |
| **`transformers` major-version clashes across families** | `Qwen2-Audio` pins `4.48.*`, while `Qwen3-ASR` / `Qwen3-Omni` require `>=4.50` | Split virtual environments strictly by model family (see [`HB-03`](03_training_sft_and_rl_recipes.md) §1.2) instead of mixing packages in one venv |

---

## 5. Four-Level Evidence Badges & Anti-Hallucination Provenance Gates (Reference)

Every handbook in this directory marks verification depth using four standardized evidence badges:

- **`[A-Source Verified]`**: Architecture, classes, and tensor shapes verified line by line against locked commits or local authoritative source files.
- **`[B-Official Docs & Paper]`**: Verified directly from primary arXiv papers, official technical reports, or official API documentation.
- **`[C-Isolated GPU Recipe]`**: Provides runnable minimal CLI, YAML, or Python recipes intended for an isolated GPU or client runtime environment.
- **`[D-Indexed Only]`**: Registered in [`SOURCES.lock.json`](../SOURCES.lock.json) without local compilation or weight download.

> **How do I check a claim?** The [title index](../../../../reports/reference_titles.json) lists 831 active arXiv IDs. The [claim ledger](../../../../reports/claim_readings.json) covers 29 papers and [bilingual passage readings](../../../../reports/paper_readings.tsv) cover the other 802. See the [evidence guide](../../../../docs/evidence-review.md#english) for scope and [HB-06](06_benchmarks_errata_and_licenses.md) for benchmarks, licenses and corrections.

- **Maintainer & Contributor Entry Points**: See [`docs/README.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/docs/README.md) (GitHub source repository) for the companion documentation index, and [`.agents/skills/`](https://github.com/nanless/omni-language-model-tutorial/tree/main/.agents/skills) (GitHub source repository) for the 6 workspace skills (`omni-figure-pipeline`, `omni-chapter-evidence-sync`, `omni-release-and-ci`, `omni-audio-lab-authoring`, `omni-exercises-and-kernels`, and `omni-upstream-and-benchmarks`).
