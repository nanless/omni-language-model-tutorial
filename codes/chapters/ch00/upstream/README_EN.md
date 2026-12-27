# Upstream Reference Implementations and Four-Layer License Isolation (Layer 2)

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Code Index](../../README_EN.md)** · **[Fetcher & Verifier `fetch_upstreams.py`](fetch_upstreams.py)** · **[Upstream Lockfile `SOURCES.lock.json`](../SOURCES.lock.json)** · **[Third-Party Notice `THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md)** · **[Coverage Matrix `COVERAGE_EN.md`](../COVERAGE_EN.md)** · **[8 Layer-2 Research Handbooks](../research_en/README.md)**

This directory serves as the local, on-demand isolation workspace for **Layer-2 upstream open-source reference repositories**. Together with [`SOURCES.lock.json`](../SOURCES.lock.json) (268 upstream entries) and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md), it enforces a clean boundary between zero-GPU textbook kernels and external frameworks.

Run `.venv/bin/python scripts/review_evidence.py --upstream C1-20` offline to inspect the pinned revision, selected source passages and reproduction status. See the [evidence guide](../../../../docs/evidence-review.md#english) for the commands and record format. Looking up an entry never fetches code or changes license choices.

## Two-Layer Architecture: Layer-1 Kernels vs. Layer-2 Upstreams

This repository separates instructional code from production frameworks so readers can verify every equation on CPU while studying authoritative open-source repositories on demand:

- **Layer 1 (Zero-GPU Pure-NumPy Textbook Kernels)**: Located under [`codes/chapters/`](../../README_EN.md), containing 36 logical pure-NumPy kernels (58 `core/*.py` modules), 338 stably numbered exercises, 18 deterministic WAV audio suites (112 clips), and 99 per-figure JSON reports. Everything executes offline inside the root `.venv` (only 1 core package `numpy`, or 6 zero-GPU lightweight packages in total including the publication toolchain) without PyTorch, CUDA, model weights, or commercial API keys.
- **Layer 2 (Upstream Reference Repositories & GPU Handbooks)**: Indexed in [`SOURCES.lock.json`](../SOURCES.lock.json) (`schema_version: 2.1`, `verified_date: 2026-12-25`, 268 entries covering 259 GitHub + 9 Hugging Face repos, 100% pinned to real 40-char Git SHAs and 0 `unverified_upstream`), managed by [`fetch_upstreams.py`](fetch_upstreams.py) alongside eight [Layer-2 source and GPU reproduction handbooks](../research_en/README.md).

Local on-demand checkouts live under `_downloads/` inside this directory. Because `codes/chapters/ch00/upstream/_downloads/` is excluded by the root [`.gitignore`](../../../../.gitignore), third-party trees, READMEs, and weights are never committed to this repository and never relicensed under [MIT](../../../../LICENSE) or [CC BY-NC-SA 4.0](../../../../LICENSE-DOCS).

## Five License Tiers and Nine Domain Categories Across 268 Repositories

In speech and omni-modal ecosystems, reading only a root GitHub `LICENSE` file misses weight, corpus, and dependency restrictions.

[`SOURCES.lock.json`](../SOURCES.lock.json) lists code and weight licenses separately. Data and dependency notes share `data_or_dep_notes`. The access date tracks link availability only. Check all four layers against the original terms for the exact version and leave unresolved rights unknown. Use the five tiers below for initial screening.

| License Tier | Scope & Typical Terms | Count | Representative Entries | Isolation & Commercial Audit Guidance |
|---|---|---:|---|---|
| **Tier 1 · Permissive** | MIT, Apache-2.0, BSD-2/3-Clause code and weights, or CC-BY-4.0 weights (including commercial-clean gated checkpoints) | 197 | `descript-audio-codec`, `moshi`, `MOSS-Audio-Tokenizer`, `NeuCodec`, `Qwen3-Omni`, `CosyVoice 3`, `Qwen3-TTS`, `LLaDA`, `mdlm`, `bd3lms`, `Granite 5.0 TurboCTC`, `NVIDIA/NeMo` (Sortformer v2/v2.1), `pyannote-audio`, `smart-turn`, `silero-vad`, `AudioSeal`, `ms-swift` | Preserve attribution and `NOTICE` files; Hugging Face token gating does not imply non-commercial status, but verify exact model cards before shipping |
| **Tier 2 · Weak-Copyleft & Split-Copyleft** | Permissive core libraries paired with optional GPL/LGPL/SA sub-recipes, annotations, or system binaries | 4 | `Zyphra/Zonos` (`espeak-ng` GPLv3 isolation), `X-LANCE/SLAM-LLM` (optional GPL-3.0 sub-recipes), `facebookresearch/SimulEval` (CC-BY-SA-4.0), `mulab-mir/muchomusic` (MIT + CC-BY-SA-4.0) | Depend strictly on permissive core packages and isolate copyleft components across process or container boundaries |
| **Tier 2b · Strong-Copyleft** | Primary source tree or root license uses GPL-3.0 / AGPL-3.0 share-alike terms; checkout refused by default | 2 | `Plachtaa/seed-vc` (`C9-08`, GPL-3.0 voice conversion), `unslothai/unsloth` (`C4-07`, root `COPYING` / Studio AGPL-3.0) | Default `fetch_enabled: false`; requires explicit `--allow-copyleft` flag and process-level isolation or alternative weights for closed-source SaaS |
| **Tier 3 · Non-Commercial-Research & Restricted** | CC-BY-NC weights, corpus-inherited NC terms, framework lock-in, geographic bans, revenue/DAU caps, or missing root `LICENSE` | 65 | `F5-TTS`/`Spark-TTS`/`X-Codec 2.0`/`LLaSE-G1` (Emilia NC inheritance), `EnCodec`/`AudioCraft`, `Voxtral-4B-TTS`, `Baichuan-Omni-1.5`, `HunyuanVideo-Foley`, `DIFFA`, `dynamic-superb` (no root `LICENSE`), `livekit/turn-detector`, `TEN-framework`, `LTX-2/2.5`, `sam-audio`, `SongGeneration` | Refused by default unless `--allow-non-commercial` is passed; substitute clean weights or secure paid licenses before commercial deployment |
| **Tier 4 · Closed-API-Metadata-Only** | Proprietary voice and omni APIs with no public source tree to clone | 0 | `gpt-live-1.2`, `gpt-realtime-2.1`, `gemini-live-1/duplex-1`, `gemini-4-live`, `Nova 2.5 Sonic`, `Grok Voice 3.0`, `Voxtral 3.1`, and retired `Hume AI` notices | Never cloned into `_downloads/`; tracked solely as date-stamped metadata and pricing baselines in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) |

All 268 lockfile repositories are `status: indexed_verified` and `fetch_status: pinned` (0 `unverified_upstream`, verified as of `2026-12-25`) across nine domain categories, with 29 high-risk license gotchas (`L01`–`L29`) and canonical migrations detailed in [HB-06](../research_en/06_benchmarks_errata_and_licenses.md):

| Category | Domain Scope | Indexed Repositories |
|---|---|---:|
| **Cat 1** | Audio Encoders, Codecs & Tokenizers | 31 |
| **Cat 2** | Open-Source Omni & Speech-to-Speech Models | 48 |
| **Cat 3** | ASR, TTS, Music & Audio/AV Generation Models | 68 |
| **Cat 4** | Training, Fine-Tuning & RL Frameworks | 16 |
| **Cat 5** | Inference, Serving & Edge Deployment | 18 |
| **Cat 6** | Voice Agents, Full-Duplex, VAD & Turn-Taking | 23 |
| **Cat 7** | Evaluation, Benchmarks & Metrics | 31 |
| **Cat 8** | Safety, Watermarking, Forensics & Talking Avatars | 16 |
| **Cat 9** | Enhancement, Editing, VC, Clinical & Bioacoustics | 17 |
| **Total** | **Verified Upstream Lockfile Coverage (100% Pinned, 2026-12-25)** | **268** |

## Offline-First Policy, `GIT_LFS_SKIP_SMUDGE=1`, and Sparse Binary Exclusion

To protect local disk space, bandwidth, and cross-platform CI determinism, upstream workflows follow four engineering rules:

1. **Offline-First Default**: All Layer-1 exercises, unit tests, static site builds, and portable CI gates run 100% offline. They never require local `_downloads/` caches or network access.
2. **Disable Git LFS Smudging**: Whenever inspecting an upstream repository locally, export `GIT_LFS_SKIP_SMUDGE=1`, skip recursive submodule fetches (`--no-recurse-submodules`), and clear outer Git environment variables so upstream Git operations never touch the textbook repository.
3. **Sparse Exclusion of Giant Weights and Datasets**: [`fetch_upstreams.py`](fetch_upstreams.py) configures **42 ordered sparse-exclusion rules** so source-reading checkouts retain code, configs, build files, and `LICENSE`/`NOTICE` texts while skipping weights (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.gguf`), media (`*.wav`, `*.flac`, `*.mp3`, `*.mp4`), shared libraries, and archives (`*.so`, `*.dylib`, `*.dll`, `*.tar.*`, `*.zip`, `*.parquet`, `*.arrow`, `*.h5`, `*.npz`). Because inline constants or uncommon extensions can still reside in Git trees, sparse exclusion is an engineering safeguard rather than a legal clearance certificate.
4. **Strict Environment Isolation**: Checking out upstream source never installs PyTorch, CUDA, Rust, or C++ toolchains into the root `.venv`, nor does it imply compilation, execution, or benchmark reproduction. Run heavy GPU recipes only in isolated external environments as guided by the [Layer-2 handbooks](../research_en/README.md).

## Read-Only Verification and Sparse Checkout Workflow (`fetch_upstreams.py`)

This directory provides [`fetch_upstreams.py`](fetch_upstreams.py), a pure-stdlib CLI that reuses [`../io_contracts.py`](../io_contracts.py) for strict UTF-8 JSON validation, parent-chain path preflight checks, and atomic report output.

By default, only pinned `permissive` and `weak_copyleft` repositories (**201** entries) are fetch-enabled.

The script refuses `strong_copyleft` (2 entries; pass `--allow-copyleft`) and `non_commercial_research` (65 entries; pass `--allow-non-commercial`), and always refuses `closed_api_metadata_only` and `unverified_upstream`.

All 268 lockfile entries are live-verified via `git ls-remote` or Hub APIs and pinned to real 40-char commit SHAs with verified root entrypoints.

Canonical pinned locations include `mistralai/mistral-common` (`C2-14`), the official Hugging Face Space `tencent/SongGeneration` (`C3-26`), and live 40-char commit pins for `C2-21` and `C6-02`.

```bash
# 1. List all 268 lockfile entries offline (category, tier, status, SHA, URL)
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --list

# 2. Verify lockfile integrity and any present local checkouts, emitting JSON to stdout
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report

# 3. Preview exact blobless + 42-rule sparse-checkout + detached-SHA commands (zero writes)
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --tier permissive
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C1-01,C1-02

# 4. Strong-copyleft (GPL-3.0/AGPL-3.0) and non-commercial repos require explicit opt-in flags
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C9-08 --allow-copyleft
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C1-03 --allow-non-commercial

# 5. Fetch one permissive reference repository on demand into _downloads/ and re-verify offline
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --ids C1-02
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --ids C1-02

# 6. Full repository offline release gates (lockfile, ZH/EN chapters, figures, sites, PDFs; run_portable_ci.py runs both)
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

Pass a file path to `--report` (such as `--verify --report /tmp/upstream-verify.json`) to write the JSON report atomically outside the repository, or pass `--destination` to both fetch and `--verify` to store checkouts outside `_downloads/`.

- Full build toolchain and CI commands: [`scripts/README_EN.md`](../../../../scripts/README_EN.md).
- Algorithm coverage and explicit exclusions: [`../COVERAGE_EN.md`](../COVERAGE_EN.md).
- Bundled third-party components and short speech anchor rules: [`../THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md); repository-level third-party notice (vendored MathJax/SRE and bundled real-voice clips): root [`THIRD_PARTY.md`](../../../../THIRD_PARTY.md).
