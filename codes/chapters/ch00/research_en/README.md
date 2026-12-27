# Source Analysis & GPU Practical Handbooks Index (HB-00)

🌐 [简体中文](../research/README.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Start here after the book overview when moving from textbook equations to micro-toys, upstream repos, workshops, GPU jobs, or edge runtimes.
> - **What you gain**: Pick the right entry handbook for your hardware in three minutes, and map 26 chapters, 12 micro-toys, Audio Pack v2, 4 workshops, and legacy package IDs.
> - **10-minute minimal path**: Run `.venv/bin/python scripts/omni_lab.py doctor`, then try `omni_lab.py toy 02` and `omni_lab.py workshop smoke`. On GPU nodes, create an isolated `uv` venv per §4.
> - **What to skip first**: If you already know which topic you need (such as codecs or SFT troubleshooting), jump straight to its link in §3.

This directory houses all **8 source-code and GPU practical handbooks**. They pair with the book's **26 core documents**, **169 bilingual figures** with **99 JSON reports** (`729` paths / `54` oracles), **45 chapter SVG pairs**, **338 runnable exercises**, **12 Karpathy-style audible-failure micro-toys** ([`codes/toys/`](../../../toys/README_EN.md)), and **4 zero-GPU-compatible workshops** ([`workshops/01..04/`](../../../../workshops/README_EN.md)). Audio and interactive companions include **Audio Pack v2** ([`assets/audio/v2/`](../../../../assets/audio/v2/README_EN.md), 37 16 kHz assets) plus **18 real masters, 9 LibriVox clips, and 18 suites of 112 WAVs**, **14 offline browser tools**, **268 locked upstream repos**, and **36 pure-NumPy kernels**. Full model lineages, SOTA matrices, and three-track cost comparisons live in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html)** (rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json)).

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

> **Beginner Reading Convention**: [`HB-01`](01_codecs_and_tokenizers.md)–[`HB-04`](04_serving_edge_and_voice_agents.md) focus on **20-line runnable Hello-World → core upstream source anatomy → critical flag red-line tables → isolated reproduction recipes**. Redundant reference tables are consolidated into the [Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html) and [`HB-06`](06_benchmarks_errata_and_licenses.md).

---

## 1. Hardware-Routed Quickstart (Beginner Gateway)

| Hardware Tier | Typical Device | Recommended Entry Path | Milestones Unlocked |
| :--- | :--- | :--- | :--- |
| **Tier 0 · Zero-GPU Laptop** | Any macOS / Linux / Windows laptop (CPU or Apple Silicon) | `omni-lab doctor` → `omni-lab toy 01..12` → [`HB-05`](05_exercises_audio_and_labs.md) → [`workshops/01..04/`](../../../../workshops/README_EN.md) (`--mode cpu-offline`) → [`HB-01`](01_codecs_and_tokenizers.md) CPU check | Run 12 audible failure toys, 338 exercises, 20 workshop smoke tests, Audio Pack v2 blind listening, and CPU Mimi or Pocket TTS |
| **Tier 1 · Single 16–24 GiB GPU** | Single RTX 4090 / A10G / L4 / T4 workstation or cloud instance | [`HB-02`](02_asr_tts_and_omni_models.md) flagship inference → [`HB-03`](03_training_sft_and_rl_recipes.md) single-GPU LoRA → [`HB-04`](04_serving_edge_and_voice_agents.md) serving & quantization | Run `Granite 5.0` / `CosyVoice 3` / `F5-TTS` / `MiDashengLM-7B`; finish 3-clip overfit check, single-GPU LoRA, and `vLLM` serving |
| **Tier 2 · Multi-GPU 4×/8× A100/H100** | Multi-GPU training node or high-VRAM serving cluster (48–80 GiB/GPU) | [`HB-03`](03_training_sft_and_rl_recipes.md) GRPO/GSPO/DiffRO → [`HB-04`](04_serving_edge_and_voice_agents.md) disaggregated `vLLM-Omni` | Reproduce `Qwen3-Omni-30B-A3B` ZeRO-3 / Megatron MoE, `verl-omni` RL, and Thinker/Talker disaggregated `vLLM-Omni` & `Gander` |
| **Tier 3 · Release Audit & Production** | Engineering teams preparing commercial rollout | [`HB-06`](06_benchmarks_errata_and_licenses.md) licenses & eval discipline → [Ecosystem Dashboard](../../../../site_en/ecosystem.html) → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md) 4-workshop sign-off | Complete four-layer license review, block NC taint and metric drift, and ship sub-400 ms WebRTC + MCP voice agents |

---

## 2. Bridge Between Pure-NumPy Kernels, Micro-Toys & Upstream Handbooks

| Core Topic & Chapters | Pure-NumPy Kernels / Toys | Upstream Repos & Workshops | Entry Handbook |
| :--- | :--- | :--- | :--- |
| Mel spectra, causal RF & neural codecs (Ch 2–3) | `ch02/ch03` kernels; `toy01`–`toy03` | `kyutai-labs/moshi`, `neuphonic/neucodec`, `Qwen3-TTS`; `workshops/02` | [`HB-01`](01_codecs_and_tokenizers.md) |
| Streaming ASR, flow TTS & understanding (Ch 4–8) | `ch05/ch06/ch08` kernels; `toy04`–`toy06` | `CosyVoice`, `F5-TTS`, `pocket-tts`, `Qwen3-Omni` | [`HB-02`](02_asr_tts_and_omni_models.md) |
| Data curation, anti-forgetting SFT & RL (Ch 11–13) | `ch09/ch10` kernels; `toy08`–`toy09` | `ms-swift`, `verl-omni`, `Amphion`, `trl`; `workshops/03` | [`HB-03`](03_training_sft_and_rl_recipes.md) |
| Full-duplex FSM, serving & safety (Ch 9–10, 14, 16) | `ch11/ch12/ch13/ch17` kernels; `toy07`, `toy10`–`toy12` | `MiniCPM-V`, `llama.cpp-omni`, `vllm-omni`, `pipecat`; `workshops/01 & 04` | [`HB-04`](04_serving_edge_and_voice_agents.md) |

---

## 3. Overview of All 8 Handbooks (26 Core Docs + 8 Handbooks + 4 Workshops)

| ID | File | Core Chapters | Scope & Key Upstream Targets | Status |
| :--- | :--- | :--- | :--- | :---: |
| **HB-00** | [`README.md`](README.md) (this page) | Full book | Hardware-routed quickstart, `omni-lab` CLI, micro-toys & workshops index, env isolation, governance | Published |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | Ch 2–3 | `Mimi`, `S3 Tokenizer`, `X-Codec 2.0`, `Qwen3-TTS-12Hz`, `FocalCodec`, `MOSS-Audio-Tokenizer`, `NeuCodec` | Published |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | Ch 4–8 | Streaming ASR anatomy, `Pocket TTS`, `Granite 5.0 TurboCTC`, `CosyVoice 3`, `Qwen3-Omni`, `AF-Next`, `MiDashengLM`, `SAM Audio` | Published |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | Ch 11–13 | 3-clip overfit check, `ms-swift` (LoRA / ZeRO-3 / Megatron MoE / GRPO / GSPO), `verl-omni`, `Emilia-Pipe`/`Lhotse` | Published |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | Ch 9–10, 14 | `MiniCPM-o 4.5`, `llama.cpp-omni`, `Gander`, `vLLM-Omni`, `SGLang-Omni`, `VoxServe`, mixed quant & `LiveKit`/`Pipecat`/MCP | Published |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | Ch 0–20 & App A–C | `omni-lab doctor/toy/check/workshop`, 12 micro-toys, 338 exercises & 36 kernels, Audio Pack v2 (37 clips) + 112 WAVs, 14 labs & 4 workshops | Published |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | Ch 15 & full book | Six-track selector, traffic-light checklist, anti-drift eval methodology, `L01`–`L29` four-layer ledger, links to `ecosystem.html` | Published |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md) | Ch 9–16 & App B | Master guide to [`workshops/01..04/`](../../../../workshops/README_EN.md): duplex MCP, red-lines CI, bilingual SFT stitching & safety gates | Published |

---

## 4. Environment Isolation & Common Setup Troubleshooting

The root `.venv` targets `Python >= 3.10` (`3.12+` recommended) and pins only lightweight zero-GPU dependencies so all 12 micro-toys, 338 exercises, 4 workshops (`--mode cpu-offline`), and offline builds stay deterministic. Create separate external `uv` environments for PyTorch/CUDA, `vLLM-Omni`, `ms-swift`, `llama.cpp-omni`, or `LiveKit`/`Pipecat`:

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
| **`transformers` version clash** | `Qwen2-Audio` pins `4.48.*`, while `Qwen3-ASR`/`Qwen3-Omni` need `>=4.50` | Split into separate `uv venv` envs by model family (see [`HB-03`](03_training_sft_and_rl_recipes.md) §1.2) |

---

## 5. Four-Level Evidence Badges, Citation Verification & Maintainer Governance

- **`[A-Source Verified]`**: Architecture, class names, and tensor shapes checked line by line against pinned commits or upstream source.
- **`[B-Official Docs & Paper]`**: Verified directly against primary arXiv preprints, technical reports, or official API documentation.
- **`[C-Isolated GPU Recipe]`**: Minimal runnable CLI, YAML, or Python recipe requiring an isolated GPU or client environment.
- **`[D-Indexed Only]`**: Registered in [`SOURCES.lock.json`](../SOURCES.lock.json) without local compilation or weight download yet.

> **Citation Verification & Maintainer Governance**: All 831 active arXiv citations are indexed in [`reports/reference_titles.json`](../../../../reports/reference_titles.json), [`claim_readings.json`](../../../../reports/claim_readings.json), and [`paper_readings.tsv`](../../../../reports/paper_readings.tsv) (review protocol in [`docs/evidence-review.md`](../../../../docs/evidence-review.md#english)). Maintainer-only CI denylist rules—the 21 permanently banned arXiv IDs, 6 retired acronyms, 18 repo migrations, and citation errata—live exclusively in **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)**.
