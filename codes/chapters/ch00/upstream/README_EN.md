# Upstream Reference Implementations and Four-Layer License Isolation (Layer 2)

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Code Index](../../README_EN.md)** · **[Fetcher & Verifier `fetch_upstreams.py`](fetch_upstreams.py)** · **[Upstream Lockfile `SOURCES.lock.json`](../SOURCES.lock.json)** · **[Third-Party Notice `THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md)** · **[Coverage Matrix `COVERAGE_EN.md`](../COVERAGE_EN.md)** · **[7 Layer-2 Research Handbooks](../research_en/README.md)**

This directory serves as the local, on-demand isolation workspace for **Layer-2 upstream open-source reference repositories**. Together with [`SOURCES.lock.json`](../SOURCES.lock.json) (141 verified upstream entries) and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md), it enforces a clean boundary between zero-GPU textbook kernels and external frameworks.

## Two-Layer Architecture: Layer-1 Kernels vs. Layer-2 Upstreams

This repository separates instructional code from production frameworks so readers can verify every equation on CPU while studying authoritative open-source repositories on demand:

- **Layer 1 (Zero-GPU Pure-NumPy Textbook Kernels)**: Located under [`codes/chapters/`](../../README_EN.md), containing 35 pure-NumPy core modules, 331 stably numbered exercises, 15 deterministic WAV audio suites (102 clips), and 88 per-figure JSON reports. Everything executes offline inside the root `.venv` (six lightweight packages) without PyTorch, CUDA, model weights, or commercial API keys.
- **Layer 2 (Upstream Reference Repositories & GPU Handbooks)**: Indexed in [`SOURCES.lock.json`](../SOURCES.lock.json) (`schema_version: 2.0`, `commit_verified_date: 2026-12-08`, 141 entries with 138 pinned real 40-char Git SHAs and 3 honestly marked `unverified_upstream`), managed by [`fetch_upstreams.py`](fetch_upstreams.py) alongside seven [Layer-2 source and GPU reproduction handbooks](../research_en/README.md).

Local on-demand checkouts live under `_downloads/` inside this directory. Because `codes/chapters/ch00/upstream/_downloads/` is excluded by the root [`.gitignore`](../../../../.gitignore), third-party trees, READMEs, and weights are never committed to this repository and never relicensed under [MIT](../../../../LICENSE) or [CC BY-NC-SA 4.0](../../../../LICENSE-DOCS).

## Four License Tiers and Eight Domain Categories Across 141 Repositories

In speech and omni-modal ecosystems, reading only a root GitHub `LICENSE` file misses weight and corpus restrictions. [`SOURCES.lock.json`](../SOURCES.lock.json) audits every repository across **four compliance layers** (code license x weight license x training-corpus inheritance x embedded dependencies) and organizes upstream ecosystems into four license tiers:

| License Tier | Scope & Typical Terms | Representative Entries | Isolation & Commercial Audit Guidance |
|---|---|---|---|
| **Tier 1 · Permissive** | MIT, Apache-2.0, BSD-2/3-Clause code and weights (or CC-BY-4.0 weights) | `descriptinc/descript-audio-codec`, `kyutai-labs/moshi`, `Qwen3-Omni-30B-A3B`, `CosyVoice 3`, `Qwen3-TTS`, `pipecat-ai/smart-turn`, `snakers4/silero-vad`, `AudioSeal`, `ms-swift`, `verl-omni` | Preserve attribution and `NOTICE` files; verify exact checkpoint model cards before shipping |
| **Tier 2 · Weak-Copyleft & Split-Copyleft** | Permissive core libraries paired with GPL/AGPL UIs, optional recipes, or system binaries | `unslothai/unsloth` (Apache-2.0 core vs. AGPL-3.0 Studio), `Zyphra/Zonos` (`espeak-ng` GPLv3 isolation), `X-LANCE/SLAM-LLM` (optional GPL-3.0 sub-recipes), `dynamic-superb` (mixed per-task) | Depend strictly on permissive core packages and isolate copyleft components across process or container boundaries |
| **Tier 3 · Non-Commercial-Research & Gated** | CC-BY-NC weights, corpus-inherited NC terms, framework lock-in, revenue/AUP thresholds, or missing root `LICENSE` | `F5-TTS`/`Spark-TTS`/`X-Codec 2.0` (Emilia NC inheritance), `EnCodec`/`AudioCraft`, `Qwen2.5-Omni-3B`, `Voxtral-4B-TTS`, `livekit/turn-detector`, `TEN-framework`, `LTX-2`, `sam-audio`, `pyannote-audio`, `asvspoof5` | Restrict to academic study and evaluation; substitute clean commercial weights or secure paid licenses before production |
| **Tier 4 · Closed-API-Metadata-Only** | Proprietary voice and omni APIs with no public source tree to clone | `gpt-live-1.1`, `gpt-realtime-2.1`, `gemini-4-live`, `gemini-3.8-live`, `AWS Nova 2 Sonic`, and retired `Hume AI` notices | Never cloned into `_downloads/`; tracked solely as date-stamped metadata and pricing baselines in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) |

All 141 verified repositories (`status: indexed_verified`) span eight domain categories, with 14 high-risk license gotchas and canonical repo migrations detailed in [HB-06](../research_en/06_benchmarks_errata_and_licenses.md):

| Category | Domain Scope | Indexed Repositories |
|---|---|---:|
| **Cat 1** | Audio Encoders, Codecs & Tokenizers | 15 |
| **Cat 2** | Open-Source Omni & Speech-to-Speech Models | 25 |
| **Cat 3** | ASR, TTS, Music & Audio/AV Generation Models | 29 |
| **Cat 4** | Training, Fine-Tuning & RL Frameworks | 16 |
| **Cat 5** | Inference, Serving & Edge Deployment | 15 |
| **Cat 6** | Voice Agents, Full-Duplex, VAD & Turn-Taking | 13 |
| **Cat 7** | Evaluation, Benchmarks & Metrics | 17 |
| **Cat 8** | Safety, Watermarking, Forensics & Talking Avatars | 11 |
| **Total** | **Verified Upstream Lockfile Coverage** | **141** |

## Offline-First Policy, `GIT_LFS_SKIP_SMUDGE=1`, and Sparse Binary Exclusion

To protect local disk space, bandwidth, and cross-platform CI determinism, upstream workflows follow four engineering rules:

1. **Offline-First Default**: All Layer-1 exercises, unit tests, static site builds, and portable CI gates run 100% offline. They never require local `_downloads/` caches or network access.
2. **Disable Git LFS Smudging**: Whenever inspecting an upstream repository locally, export `GIT_LFS_SKIP_SMUDGE=1`, skip recursive submodule fetches (`--no-recurse-submodules`), and clear outer Git environment variables so upstream Git operations never touch the textbook repository.
3. **Sparse Exclusion of Giant Weights and Datasets**: [`fetch_upstreams.py`](fetch_upstreams.py) configures **42 ordered sparse-exclusion rules** so source-reading checkouts retain code, configs, build files, and `LICENSE`/`NOTICE` texts while skipping weights (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.gguf`), media (`*.wav`, `*.flac`, `*.mp3`, `*.mp4`), shared libraries, and archives (`*.so`, `*.dylib`, `*.dll`, `*.tar.*`, `*.zip`, `*.parquet`, `*.arrow`, `*.h5`, `*.npz`). Because inline constants or uncommon extensions can still reside in Git trees, sparse exclusion is an engineering safeguard rather than a legal clearance certificate.
4. **Strict Environment Isolation**: Checking out upstream source never installs PyTorch, CUDA, Rust, or C++ toolchains into the root `.venv`, nor does it imply compilation, execution, or benchmark reproduction. Run heavy GPU recipes only in isolated external environments as guided by the [Layer-2 handbooks](../research_en/README.md).

## Read-Only Verification and Sparse Checkout Workflow (`fetch_upstreams.py`)

This directory provides [`fetch_upstreams.py`](fetch_upstreams.py), a pure-stdlib CLI that reuses [`../io_contracts.py`](../io_contracts.py) for strict UTF-8 JSON validation, parent-chain path preflight checks, and atomic report output.

By default, only pinned `permissive` and `weak_copyleft` repositories (110 entries) are fetch-enabled. The script refuses `non_commercial_research` repositories unless `--allow-non-commercial` is passed explicitly, and it always refuses `closed_api_metadata_only` and `unverified_upstream` entries.

Across the 141 lockfile entries, 138 repositories are pinned to verified live 40-char commit SHAs with verified root entrypoints. Three entries remain honestly marked `unverified_upstream` with `commit_sha: null` rather than fabricating hashes: `C3-26` (`tencent-ailab/SongGeneration`, HTTP 404 on GitHub) plus `C2-21` and `C6-02` (Hugging Face Hub TLS handshake failure in the verification environment).

```bash
# 1. List all 141 lockfile entries offline (category, tier, status, SHA, URL)
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --list

# 2. Verify lockfile integrity and any present local checkouts, emitting JSON to stdout
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report

# 3. Preview exact blobless + 42-rule sparse-checkout + detached-SHA commands (zero writes)
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --tier permissive
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C1-01,C1-02

# 4. Fetch one permissive reference repository on demand into _downloads/ and re-verify offline
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --ids C1-02
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --ids C1-02

# 5. Full repository offline release gates (lockfile, chapters, figures, sites, PDFs)
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/run_portable_ci.py
```

Pass a file path to `--report` (such as `--verify --report /tmp/upstream-verify.json`) to write the JSON report atomically outside the repository, or pass `--destination` to both fetch and `--verify` to store checkouts outside `_downloads/`.

- Full build toolchain and CI commands: [`scripts/README_EN.md`](../../../../scripts/README_EN.md).
- Algorithm coverage and explicit exclusions: [`../COVERAGE_EN.md`](../COVERAGE_EN.md).
- Bundled third-party components and short speech anchor rules: [`../THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).
