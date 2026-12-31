# AGENTS_EN.md — Long-Term Collaboration and Quality Governance

🌐 [简体中文](AGENTS.md) ｜ **English**

> Read this document before making any change to the repository. It defines content quality standards, mathematical and experimental conventions, four-layer half-life separation, Single Source of Truth (SSOT) ownership, engineering boundaries, and release verification gates.
> When rules conflict, resolve them strictly by the priority order in Section 2.1 rather than enforcing lower-priority clauses mechanically.

## 1. Project Scope and File Map

### 1.1 Tutorial Positioning and v3.0 Asset Baseline

This bilingual open-source textbook—*Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents* (`omni-language-model-tutorial`)—pairs with *Microphone Array Signal Processing* to serve beginners, researchers, and real-time voice systems engineers.

Edition 3.0 follows a **Thinker-first architecture** organized into **`1 + 8` hardcover volumes (`Vol.0`–`Vol.8`)** with an information cutoff of **`2026-12-25`**. Across the 34-chapter core spine `Vol.1`–`Vol.5` (counting `Ch17` plus Talker sidebars `§24.6`/`§26.5`), non-Talker-to-Talker UTF-8 byte coverage measures **`25.3 : 1`** (ZH, `3.8%` Talker) / **`23.6 : 1`** (EN, `4.1%` Talker), or **`10.4 : 1`** (ZH) / **`9.2 : 1`** (EN) when folding `Vol.6` elective generation `Ch35–36`. The RL chapter pair `Ch25–26` devotes **`97.0%`** (ZH) / **`97.1%`** (EN) to the Thinker (`§26.5` Talker sidebar = `3.0%` / `2.9%` of the pair and `6.1% <= 8%` of `Ch26`), and three electives in `Vol.6` isolate acoustic generation, music separation, and spatial embodied audio. All verified counts anchor to `schema/counts_ssot.json` and `scripts/book_manifest.json`:

- **Bilingual Documents**: **44 + 44 core documents** (`Vol.0` 4 + `Vol.1`–`Vol.5` 34 required spine + `Vol.6` 3 electives + `Vol.7` 3 appendices A/B/C), **38 + 38 standalone workbooks** (420 active CLI exercises plus 82 archived compatibility specs), **16 + 16 system-design capstones** (`exercises{,_en}/capstones.md`, `CAP-01`–`CAP-16`, counted separately), **8 + 8 Layer-2 source handbooks** (`HB-00`–`HB-07`), **1 + 1 web extension** (`docs/extensions/clinical-neuro-scientific-acoustics{,_EN}.md`), and **4 + 4 Layer-4 ecosystem boards** (`ecosystem/`).
- **Visual & Audio Assets**: **145 bilingual SVG pairs (290 SVGs)** (98 teaching pairs + 47 native bilingual architecture pairs `svg_arch_*.svg`; Architecture Atlas showcases 59 exhibits across 12 tracks), **169 bilingual self-drawn PNG pairs** with 99 quantitative JSON reports, **87 primary paper figures** (54 Tier-1 + 33 Tier-2), **162 bundled WAVs** (including Audio Pack v2), and **120 real-benchmark Opus clips** (20 shared-gain groups).
- **Code, Specimens & Ecosystem**: **40 standalone pure-NumPy v3 kernels** (`codes/kernels/g01..g40`) plus **23 legacy packages with 58 unchanged `core/*.py` modules**, **6-station `codes/omni_mini/`**, **10 cloud/single-GPU recipes** (`codes/recipes/`), **18 `<120`-line micro-toys** (`toy01`–`toy18`), **5 zero-GPU workshops** (`workshops/01..05/`, 28 smoke tests: `6+5+5+6+6`), **926 non-circular numerical oracle checks plus 40-kernel / 155 transfer probes and 1,082 unit tests**, **18 browser HTML files** (14 active tools: 6 labs + 8 micro-simulators, plus 4 redirect shells `sim02/14/18/19`), **8 top-level `scripts/omni_lab.py` subcommands**, **278 pinned open-source repositories** (210 default / 68 isolated), **269 active corpora and benchmarks** (144 corpora + 125 active benchmarks + `B46` tombstone), **898 verified arXiv allowlist IDs**, **20 HF Config specimen groups (25 files)**, **21 annotation specimens** (`SPEC-01`–`SPEC-21`), **7 regulations**, **27 API lifecycle notices**, **29 four-layer license checks**, and **18 official PDF/UA-1 volumes** (`v3.0.0` measured `3,829 pages / 178.03 MiB`: 9 ZH at `1,839 pages / 96.72 MiB` + 9 EN at `1,990 pages / 81.31 MiB`, distributed via GitHub Releases with `dist/PDF_MANIFEST.json` and `scripts/download_pdfs.py`).

Every core chapter simultaneously delivers four elements: precise definitions and physical intuition with zero prior-use-before-definition; complete derivations without skipped steps; hand-verifiable numerical examples backed by zero-GPU pure-NumPy code; and explicit validity conditions, one-sentence falsifiable failure boundaries, and engineering selection criteria.

### 1.2 Authoritative Sources vs. Generated Artifacts

Before editing any file, determine whether it is an **authoritative source** or a **generated artifact**. Whenever a generated artifact exhibits an issue, fix the corresponding source file or build script and regenerate rather than hand-editing PNG, WAV, Opus, HTML, or PDF outputs.

| Asset Class | Authoritative Paths & Outputs | Role | Edit & Verification Rules |
|---|---|---|---|
| **Manifests & Count SSOTs** | `scripts/book_manifest.json`, `schema/counts_ssot.json`, `schema/datasets_benchmarks_ssot.json`, `schema/exercise_registry_v3.json`, `schema/arxiv_verified_allowlist.json` | Single authoritative registries for volumes, chapters, 24 denylisted arXiv IDs (21 manifest + 3 permanent historical misattributions), 6 retired acronyms, global counts, corpora/benchmarks, and 420 CLI exercises | Synchronize registries after any asset change and verify with `sync_counts_ssot.py --check` and `sync_ssot_artifacts.py --check` |
| **Core Chapters, Workbooks & Capstones** | `chapters/*.md`, `chapters_en/*.md`, `exercises/*.md`, `exercises_en/*.md` | 44 + 44 main documents, 38 + 38 standalone workbooks (420 CLI exercises), and 16 + 16 system-design capstones in `capstones.md` | Verify cross-links, 90 mutually exclusive equation namespaces, and 1:1 ZH/EN parity; never hardcode exact current PDF page counts in PDF-compiled prose |
| **Pure-NumPy Kernels, Toys, Workshops & Recipes** | `codes/kernels/`, `codes/omni_mini/`, `codes/chapters/`, `codes/toys/`, `workshops/01..05/`, `codes/recipes/`, `scripts/omni_lab.py` | 40 v3 kernels, 6-station `omni_mini`, 23 unchanged legacy packages (58 `core/*.py`), 18 micro-toys, 5 zero-GPU workshops (28 smoke tests), 10 GPU/live recipes, and 8 `omni_lab.py` subcommands | Keep `pyproject.toml` core restricted to `numpy>=1.26` (Python `>=3.10`) with publishing tools in `.[publish]`; isolate GPU/mic scripts inside `codes/recipes/`; anchor tests to independent oracles |
| **Audition & Real-Bench Audio** | `assets/audio/v2/MANIFEST_V2.json`, `assets/audio/audio_peaks.json`, `assets/audio/real_voice/`, `codes/chapters/*/audio/`, `assets/audio/real_bench/MANIFEST_REAL.json` | 162 bundled WAVs (including Audio Pack v2) plus 120 real-benchmark Opus clips across 20 shared-gain groups and waveform peak indices | Share explicit export gain within every comparison group; disable HTML `<audio>` autoplay with volume notices; pass `audit_audio_v2.py` and `audit_audio_real_bench.py` |
| **Handbooks, Specimens, Ecosystem & Ledgers** | `codes/chapters/ch00/research{,_en}/`, `codes/chapters/ch00/SOURCES.lock.json`, `assets/configs/specimens/`, `assets/annotations/specimens/`, `ecosystem/`, `docs/extensions/`, `reports/` | `HB-00`–`HB-07`, 278-repo lockfile, 20 HF Config groups (25 files), 21 annotation specimens, 4 ecosystem boards, 1 web extension, and the 21-file `reports/` lock | Record only first-party official sources and four-layer licenses; isolate volatile pricing in Layer-4 and dated snapshots; preserve the exact 21 files in `reports/` without scratch Markdown |
| **Figures, Bilingual SVGs & Paper Figures** | `scripts/make_quant_part{1,2}.py`, `scripts/concept_part{1..5}.py`, `scripts/make_figures_en.py`, `scripts/svg_kit/`, `scripts/make_svgs_en.py`, `figures/`, `figures_en/`, `figures/papers/MANIFEST.json` | 145 bilingual SVG pairs (98 teaching + 47 architecture), 169 bilingual PNG pairs (99 JSON reports), and 87 primary paper figures (54 Tier-1 + 33 Tier-2) | Save PNGs via `quant_style.save_figure_png` with provenance digests; keep continuous heatmaps in 24-bit `RGB`; validate all paper figures via `audit_paper_figures.py --strict` |
| **Offline Browser Tools** | `assets/readme/lab/lab01..06_*.html`, `sim*.html`, `export-labs.mjs`, `check-labs-browser.mjs` | 18 offline browser HTML files: 14 active interactive tools (6 labs + 8 micro-simulators) plus 4 consolidated redirect shells (`sim02/14/18/19`) | Pair every active tool with a counterexample switch and shared-gain synthesis; verify with `export-labs.mjs` and `check-labs-browser.mjs`; append `?lang=en` on English links |
| **Build Scripts, Guards & Gates** | `scripts/build_{site,pdf}{,_en}.py`, `scripts/stage_pages.py`, `scripts/download_pdfs.py`, `scripts/run_portable_ci.py`, `scripts/style_lint.py`, `scripts/prose_lint_en.py`, `scripts/quality_check{,_en}.py`, `scripts/verify_arxiv_ids.py`, `scripts/sync_counts_ssot.py`, `scripts/audit_arithmetic_consistency.py`, `scripts/audit_paper_figures.py`, `scripts/audit_audio_real_bench.py` | Bilingual static sites, four workbenches, 9-step site-wide content zoom (`70%–150%`, `Alt+-/=/0`, `localStorage.omni_content_zoom` cross-page memory, portable-homepage sync, and print reset), nine-volume PDF/UA-1 builds, S2/S3 `release-manifest` distribution, six zero-hallucination guards (`N-01`–`N-06`), and 3 CI profiles | Keep `scripts/vendor/mathjax-3.2.2/` byte-exact; `quality_check{,_en}.py` default to `--strict-deep-links` and `prose_lint_en.py` defaults to `--strict-fragments`; enforce per-volume PDF size and CTM gates |
| **Workspace Workflow Skills** | [`omni-figure-pipeline`](.agents/skills/omni-figure-pipeline/SKILL.md), [`omni-chapter-evidence-sync`](.agents/skills/omni-chapter-evidence-sync/SKILL.md), [`omni-release-and-ci`](.agents/skills/omni-release-and-ci/SKILL.md), [`omni-audio-lab-authoring`](.agents/skills/omni-audio-lab-authoring/SKILL.md), [`omni-exercises-and-kernels`](.agents/skills/omni-exercises-and-kernels/SKILL.md), [`omni-upstream-and-benchmarks`](.agents/skills/omni-upstream-and-benchmarks/SKILL.md) | 6 standardized workflow skills covering figures, chapter evidence sync, release/CI gates, audio and browser labs, zero-GPU kernels/exercises, and upstream lockfiles | Follow the matching `SKILL.md` before executing its workflow; update skill docs whenever script interfaces change |
| **Generated Outputs** | `site/**`, `site_en/**`, `assets/readme/course-intro{,-en}.html`, `dist/PDF_MANIFEST.json`, 18 PDF/UA-1 volumes | Static course sites, portable homepages, and Releases-hosted bilingual nine-volume PDFs | Never hand-edit generated files; keep `combined*.html` untracked; distribute 18 PDFs via GitHub Releases with SHA-256 checksums in `dist/PDF_MANIFEST.json` |

### 1.3 Frequent Build, Guard, and S2/S3 Release Verification Commands

Run all commands from the repository root using `.venv`:

```bash
# 1. Health check, micro-toy, 5 workshops (28 smoke tests), and unit tests
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s tests -v

# 2. Six zero-hallucination guards (N-01..N-06)
.venv/bin/python scripts/verify_arxiv_ids.py --check                # N-01: arXiv allowlist & denylist
.venv/bin/python scripts/sync_counts_ssot.py --check                # N-02: global counts, registries & 21-file reports/ lock
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict   # N-03: arithmetic & count-closure audit
.venv/bin/python scripts/audit_paper_figures.py --strict            # N-04: 87 primary paper figures compliance
.venv/bin/python scripts/audit_audio_real_bench.py                  # N-05: 120 real-benchmark Opus audit
.venv/bin/python scripts/download_pdfs.py --check-manifest          # N-06: PDF_MANIFEST.json integrity check

# 3. Three CI profiles (zh-dev / ci-headless / full-release; plus auto)
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/run_portable_ci.py --profile full-release

# 4. Static sites, portable intros, and S2/S3 release-manifest PDF workflow
.venv/bin/python scripts/build_site.py && .venv/bin/python scripts/build_site_en.py
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py --check
# Fault-isolated dual-process 9-volume release builds (--fast is draft-only, never for releases)
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait
# S2/S3 release-manifest verification and on-demand verified download
.venv/bin/python scripts/quality_check.py --pdf-mode release-manifest
.venv/bin/python scripts/quality_check_en.py --pdf-mode release-manifest
.venv/bin/python scripts/download_pdfs.py --verify-remote --lang both
```

## 2. Rule Priority, Single-Source Ownership, and Change Boundaries

### 2.1 Three Non-Negotiable Hard Constraints

- **System security and data integrity**: Never execute unauthorized or destructive operations, overwrite existing user work, or corrupt Git history.
- **Task scope and factual honesty**: Never fabricate facts, equations, benchmark scores, page counts, URLs, or arXiv IDs to fill tables or smooth prose; mark undisclosed hyperparameters explicitly.
- **Factual and citation accuracy**: Every citation must map to a verified primary source registered in `schema/arxiv_verified_allowlist.json`. Never insert any of the **24 denylisted arXiv IDs (21 manifest + 3 permanent historical misattributions)** or **6 retired acronyms** enforced by [`scripts/book_manifest.json`](scripts/book_manifest.json), `scripts/verify_arxiv_ids.py`, `docs/maintainers/denylist-and-governance.md`, and `HB-06`.

Once these three constraints hold, quality trade-offs follow strict precedence: **1. Primary-source reliability & reproducibility → 2. Reader comprehension & natural teaching narrative → 3. Cross-chapter consistency & synced build outputs → 4. Layout & local polish**.

### 2.2 Single Source of Truth (SSOT) and Four-Layer Ownership

- **Unique chapter ownership across the 44 v3.0 chapters**: Audio physics and clock drift belong in `Ch02`; front-end denoising, post-AEC dual-path gating, KWS, and VAD in `Ch03`; continuous encoders and eight SSL families in `Ch04–05`; streaming/flagship ASR, alignment, and diarization/AVSR in `Ch06–09`; soundscapes and paralinguistics in `Ch10–11`; TMRoPE, hybrid attention, and Thinker backbones in `Ch12–14`; acoustic reasoning and AudioSAE/SARSteer interpretability in `Ch15–16`; pluggable speech output codecs in `Ch17`; 16-step full-duplex foundations and four duplex architectures in `Ch18–20`; Voice Agent engineering in `Ch21`; streaming serving and heterogeneous quantization in `Ch22`; dual-track curation, pretraining, and SFT in `Ch23–24`; online audio RL optimizers and four Thinker RL battlefields exclusively in `Ch25–26` (no preemptive RL derivations elsewhere); safety guardrails, forgery localization, watermarks, and 7 regulations in `Ch27–28`; 144 corpora, 21 annotation specs, four red lines, and 125 benchmarks in `Ch29–34` plus `HB-06`; acoustic generation, music separation, and spatial embodied audio in electives `Ch35–37`; source walkthroughs and workshops in `Vol.8` (`HB-00`–`HB-07` and `workshops/01..05/`); and volatile pricing, API lifecycles, and quarterly picks in Layer-4 `ecosystem/`.
- **Zero Prior-Use-Before-Definition (Zero-PUBD)**: When a chapter first mentions an evaluation metric, provide a concise operational definition pointing to `Ch31`; never leak Gate 3 proofs from Appendix C into `Vol.0`.
- **Zero-placeholder releases**: Released Markdown, HTML, and PDF files must never retain unfinished placeholders, retired `.md` links, or broken anchors.

## 3. Four Audio Evaluation Red Lines and Eight-Element Reporting Standard

Every quantitative metric in prose or tables must disclose eight elements—dataset and split, acoustic conditions, algorithm and causal/lookahead setup, exact metric definition and direction, like-for-like baseline, statistical aggregation and seeds, compute/latency context, and primary source—while obeying four audio evaluation red lines:

1. **Never compare absolute MOS scores across separate listening panels** (restrict comparisons to same-panel blind tests, CMOS, MUSHRA, or confidence intervals);
2. **Proxy metrics (UTMOS, FAD, Whisper/Audio-LLM judges) never substitute for human blind listening** (distinguish `SIM-o` from `SIM-r` and account for text-normalization traps);
3. **Strictly separate `streaming`, `strictly causal`, and measured real-time operation** (specify lookahead frames, hardware SKU, concurrency, and `RTF` normalized by **incremental frame-hop duration**);
4. **Mandatory artifact probe checks** (denoising, quantization, and low-bitrate codecs must be checked simultaneously for paralinguistic, tonal, and high-frequency fricative degradation).

## 4. Five-Step Math Protocol, Global Notation (`N1–N9`), 90 Namespaces, and Style Charter

- **Five-step derivation protocol**: (1) physical or information-theoretic intuition ($\le 120$ Chinese characters / $\le 75$ English words, zero undefined symbols) → (2) minimal 1D/2D hand-worked toy example → (3) zero-skip `aligned` derivation with limiting-case sanity check → (4) guided walkthrough of the companion figure → (5) one-sentence falsifiable failure boundary.
- **Global notation standard `N1–N9`** (detailed in Appendix A, `chapters_en/38_appendix-symbols-math.md`):
  - `N1`: waveform sample $n$ ($f_s$), STFT $[k,\ell]$, discrete token step $t$ ($f_r$), codebook level $q\in\{1,\dots,Q\}$, text index $i$, RNN-T label $u$;
  - `N2`: continuous flow time $\tau\in[0,1]$ (endpoints $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$), delay offset $\Delta$;
  - `N3`: vector $\mathbf{h}_t$, matrix $\mathbf{W}$, Mel spectrogram $\mathbf{M}_{\mathrm{mel}}$, binary mask $\mathbf{m}_{\mathrm{bin}}$, codebook centroid $\mathbf{e}_{q,k}$;
  - `N4`: dual-stream superscripts $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$, dual-system superscripts $^{\mathrm{think}}, ^{\mathrm{talk}}$;
  - `N5`: guidance strength $w_{\mathrm{cfg}}$, temperatures $T_{\mathrm{temp}}, T_g$, policy $\pi_\theta$, group-relative advantage $\hat{A}_j$;
  - `N6`: fundamental frequency $f_0$, FOA pressure $W_{\mathrm{FOA}}$, discriminator $\mathcal{D}_\phi$ vs. WER deletions $N_D$;
  - `N7`: decimal `bps/kbps`, binary `MiB/GiB`, `RTF` normalized by frame hop;
  - `N8`: `\mathrm{j}`, `^\top`, `^H`, `\mathbb{E}[\cdot]`, only `$`/`$$` math delimiters, zero CJK punctuation inside TeX;
  - `N9`: cross-repo tensor axis conventions mapped explicitly across 11 flagship models in Appendix A (e.g., `(B,T,Q)` vs. `(B,Q,T)`).
- **90 Mutually Exclusive Equation Prefix Namespaces** (detailed in Appendix A, `§A.5`): `Vol.0` (4 files) uses `0-k` and `0a-k`–`0c-k`; `Vol.1`–`Vol.6` (37 chapters) use `1-k`–`37-k` (no leading zeros); `Vol.7` appendices (3 files) use `A-k`, `B-k`, and `C-k`; `Vol.7` standalone workbooks (38 files) use `S1-k`–`S38-k`; and `Vol.8` handbooks (8 files) use `H0-k`–`H7-k`. Together they form `4 + 37 + 3 + 38 + 8 = 90` pairwise-disjoint prefix sets in 1:1 ZH/EN order.
- **Editorial style & four-layer separation**: Keep prose plain and restrained, referring to "this book / this tutorial". Use leading zeros on decimals and follow calibrated paragraph bands: **200–520 Chinese characters** (soft `> 580`, hard ceiling `1,200`) and **60–155 English words** (soft `> 175`, single-sentence soft `> 110`, hard ceiling `360`), with parenthetical soft warnings `> 120` chars (hard ceiling `360`) and tiered citation-density checks (`survey_wall` vs. `citation_dump_wall`). Eliminate nested parentheticals, skipped-step jump phrases, alarmist imperatives, colloquial slang, and repetitive defensive disclaimers. Never leak Layer 2 (SDK boilerplate and multi-GPU commands), Layer 3 (raw SHAs and internal audit IDs), or Layer 4 (volatile pricing) into Layer 1 prose.

## 5. Dual Licensing, `reports/` Lock, and Multi-Round Adversarial Convergence

- **Dual licensing**: Original code, scripts, and tests are released under the **MIT License** ([`LICENSE`](LICENSE)); original prose, research handbooks, and figures are released under **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)). Third-party assets (vendored `scripts/vendor/mathjax-3.2.2/`), bundled real audio (`assets/audio/real_voice/` and `assets/audio/real_bench/`), primary paper figures (`figures/papers/`), and `_downloads/` strictly retain their original upstream licenses; see [`THIRD_PARTY.md`](THIRD_PARTY.md#english).
- **Strict 21-file `reports/` lock**: Keep only the 13 core evidence ledgers and 8 conservation baseline JSONs (21 files exact) under `reports/`, enforced by Guard `N-02`.
- **Multi-round adversarial convergence**: Multi-module or book-wide revisions and blind audits default to **8 parallel independent subagents** with disjoint writable scopes. After parallel edits land, dispatch fresh read-only blind-review subagents for independent cross-verification and iterate until one consecutive round converges to **`0 P0 / 0 P1`** (major release sign-offs clear all actionable **`P2`** findings) and passes all gates: Guards `N-01`–`N-06`, `style_lint.py --strict`, `style_lint.py --strict --en`, `prose_lint_en.py --strict`, `quality_check.py`, `quality_check_en.py`, `run_portable_ci.py`, plus `omni_lab.py workshop smoke`.
