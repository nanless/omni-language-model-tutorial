# AGENTS_EN.md — Long-Term Collaboration & Quality Governance

🌐 [简体中文](AGENTS.md) ｜ **English**

> Read this document before making any change to the repository. It defines content quality standards, mathematical and experimental conventions, three-layer separation, Single Source of Truth (SSOT) ownership, engineering boundaries, and release verification gates.
> When rules conflict, resolve them strictly by the priority order in Section 2.1 rather than enforcing lower-priority clauses mechanically.

## 1. Project Scope & File Map

### 1.1 Tutorial Positioning & Pedagogical Commitment

This bilingual open-source textbook—*Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents* (`omni-language-model-tutorial`)—follows its companion *Microphone Array Signal Processing* to serve beginners, researchers, and voice systems engineers.

Guarded by `scripts/run_portable_ci.py`, the bilingual release delivers **25 ZH + 25 EN chapters** (Overview, Quickstart, Ch. 0, 14 spine chapters (Ch. 1–14), 5 frontier topics, 3 appendices), **8 + 8 Layer-2 handbooks** (`HB-00`–`HB-07`), and **251 pinned repos** (9 categories, 5 tiers incl. `strong_copyleft`; 188 default + 63 opt-in).

The catalog spans **88 datasets + 88 benchmarks**, **17 closed-source systems**, **7 SOTA matrices**, `L01–L25` gotchas, **338 worked exercises**, **169 + 169 bilingual figures** (99 quant + 70 concept), **99 JSON reports**, **112 shipped WAVs** (18 audio suites + 9 separate real clips and 16 real-anchor specs), **6 browser labs**, **33 live HTML pages/site** (+14 legacy redirects), **84 language-bar docs**, and tagged PDF/UA monographs.

Every core chapter simultaneously delivers four elements:

1. **Precise definitions and physical or information-theoretic intuition** (zero prior-use-before-definition);
2. **Complete derivations without skipped steps** (no hand-waving shortcuts such as "obviously", "trivially", or "immediately follows");
3. **Hand-verifiable numerical examples backed by zero-GPU pure-NumPy code** (paired with shared-export-gain WAV clips for key auditory mechanisms);
4. **Explicit validity conditions, one-sentence falsifiable failure boundaries, and engineering selection criteria**.

### 1.2 Authoritative Sources vs. Generated Artifacts

Before editing any file, determine whether it is an **authoritative source** or a **generated artifact**. Whenever a generated artifact exhibits an issue, fix the corresponding source file or build script and regenerate; never hand-edit PNG, WAV, HTML, or PDF outputs.

| Asset Class | Authoritative Paths & Outputs | Role | Edit & Verification Rules |
|---|---|---|---|
| **Book Manifest (SSOT)** | `scripts/book_manifest.json` | Single authoritative config for 25 chapters (Ch. 0–19 with overview, quickstart and appendices), 8 handbooks (`+HB-07`), 6 labs, 169 figures, 21 denylisted arXiv IDs, 6 retired acronyms, and size caps | Update `authored` flags whenever adding or completing chapters/figures; read jointly by builders and gates |
| **Core Chapter Sources** | `chapters/*.md` and `chapters_en/*.md` | 25 + 25 core bilingual documents (Ch. 9 covers audio data engineering & pretraining; refocusing Ch. 10 on SFT & RL) | Soft cap `<= 235 KB` per chapter, **CI hard cap `250 KB`**; verify cross-links, heading levels, and monotonic ZH/EN `\tag{c-k}` parity |
| **Zero-GPU Instructional Kernels** | `codes/chapters/{ch00..ch19,appendix_a..c}/` | 36 logical pure-NumPy kernels (58 `core/*.py` modules), 23 unified `cli_runner.py` suites, 338 stably numbered textbook exercises (incl. standalone `ch09/core/data_pretraining.py`, plus 4 CLI-only extensions `E09-09`–`E09-12`), and `io_contracts.py` | Edit only the single canonical implementation; per-chapter run `<= 0.6 s` on CPU; all 600 unit tests and portable CI run offline without GPU; never write circular self-comparing tests |
| **Audition Audio Assets** | `codes/chapters/ch00/audio/MANIFEST.json`, per-chapter `audio/`, and `assets/audio/real_voice/` | 112 deterministic pure-NumPy synthetic WAV clips (18 suites, all supporting `--guide`) + 9 bundled LibriVox real human voice clips (Public Domain Mark 1.0, `0.66 MiB`) + specs for 16 planned CC0/CC-BY real short anchors | Share an explicit export gain within each comparison group; never per-file peak-normalize; disable HTML `<audio>` autoplay and include volume warnings |
| **Layer-2 Handbooks & Lockfiles** | `codes/chapters/ch00/research/*.md`, `research_en/*.md`, `SOURCES.lock.json`, `COVERAGE{,_EN}.md`, `THIRD_PARTY{,_EN}.md`, root `THIRD_PARTY.md`, `docs/` (`docs/README.md`), and `reports/` (incl. `reports/snapshots/*.json`) | 8 + 8 handbooks (incl. `HB-07`), 251-repo 100%-pinned 5-tier 4-layer lockfile (9 categories incl. `strong_copyleft`, `L01–L25`), 88 datasets + 88 benchmarks + 17 closed-source systems + 7 SOTA matrices, plus `docs/` review guides and `reports/` evidence ledgers | Record only first-party official sources and four-layer licenses (code/weights/data/dependencies); isolate volatile prices and leaderboards in date-stamped snapshots |
| **Figure Scripts & Numbered Figures** | `scripts/make_quant_part{1,2}.py`, `scripts/quant_style.py`, `scripts/concept_part{1..5}.py`, `scripts/make_figures_en.py` → `figures/` & `figures_en/` | 169 + 169 bilingual deterministic numbered PNGs (99 strictly opaque 160-DPI quant PNGs: adaptive 256-color palette `P` with `dither=NONE` for line/bar/scatter plots, 24-bit `RGB` preserved for `imshow`/`pcolormesh`/`contourf` continuous heatmaps incl. `fig02/16/32/34/35/37/40/42/51/71/84/161`; + 70 opaque 256-color `P` concept PNGs) + 99 JSON reports | Route quant saves through `quant_style.save_figure_png(..., palette_quantize="auto")` preserving 160 DPI (`pHYs`), `SourceScript`/`SourceScriptDigest`, `NumericalReportDigest`, and `TranslationTableDigest`; `pdf_optimize.py` losslessly converts `<= 256`-color rasters to PDF `/Indexed` 8-bit; never hand-edit PNGs or bake audit labels into graphics |
| **Interactive Browser Labs** | `assets/readme/lab/lab01..lab06_*.html`, `export-labs.mjs`, `check-labs-browser.mjs` | 6 zero-install offline bilingual interactive browser labs (1 WebAudio `AudioContext` + 4 PCM16 WAV-Blob + 1 visual-only Canvas) | Every lab must include a "critical counterexample" toggle and shared-gain synthesis, cross-validated against its Python kernel, verified offline via `export-labs.mjs`, and smoke-tested with `check-labs-browser.mjs` |
| **Build & Release Gates** | `scripts/build_{site,pdf}{,_en}.py`, `build_pdf_both.py`, `pdf_optimize.py`, `quality_check.py`, `quality_check_en.py`, `portable_figure_report_checks.py`, `style_lint.py`, `chapter_anchors.py`, `language_bars.py`, `audit_figure_layout.py`, `figure_evidence.py`, `review_exercises.py`, `check_exercise_catalog.py`, `review_evidence.py`, `benchmark_evidence.py`, `bilingual_triage.py`, `run_portable_ci.py`, `scripts/vendor/mathjax-3.2.2/` | 33 live pages/site (+14 legacy redirects) bilingual static sites, 84 language-bar docs, offline MathJax SVG tagged PDF/UA monographs, and automated gates | Preserve `scripts/vendor/mathjax-3.2.2/` byte-for-byte under Apache-2.0; enforce PDF `< 50 MiB` and body CTM `>= 0.74` |
| **Workspace Workflow Skills** | `.agents/skills/omni-{figure-pipeline,chapter-evidence-sync,release-and-ci,audio-lab-authoring,exercises-and-kernels,upstream-and-benchmarks}/SKILL.md` | 6 standardized workflow skills covering figure pipelines, chapter evidence sync, release/CI gates, audio/browser labs, zero-GPU kernels/exercises, and upstream lockfiles/benchmarks | Follow the matching `SKILL.md` before executing its workflow; update skill instructions whenever underlying script interfaces change |
| **Compiled Outputs** | `site/**`, `site_en/**`, `dist/combined*.html`, `dist/omni-lm-tutorial.pdf`, `dist/omni-lm-tutorial-en.pdf` | Derived build outputs | Never hand-edit; keep `combined*.html` untracked; commit release PDFs with `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` |

### 1.3 Frequent Build & Verification Commands

Run all commands from the repository root using `.venv` (which locks only six zero-GPU dependencies):

```bash
# 1. Run quickstart demo, Chapter 0 math exercises, and unit tests
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v

# 2. Generate figures, sync chapter anchors, and verify all 84 language bars
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py --check

# 3. Build bilingual static course sites (33 live HTML pages/site + 14 redirects) and offline MathJax tagged A4 PDF
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
# Parallel ZH+EN build (recommended); --fast is draft mode skipping UA tagging/deep checks/optimization
.venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-14
.venv/bin/python scripts/build_pdf_both.py --fast --skip-if-unchanged --build-date 2026-12-14

# 4. Run bilingual style linters, figure/layout/evidence audits, publication gates, and full portable CI
# Bare invocation lints chapters{,_en}/ (25 files); see run_portable_ci.py / omni-chapter-evidence-sync for the full 8-target CI call
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py

# 5. Optional: headless browser smoke checks for all 6 interactive labs (requires Node.js 22+ & Chrome/Chromium via raw CDP, zero npm installs)
node assets/readme/lab/check-labs-browser.mjs
```

#### Workspace Workflow Skills

The repository provides six task-focused skills under `.agents/skills/`; follow the relevant checklist before modifying covered assets:

| Skill | Entry File | Scope |
|---|---|---|
| **Figure Pipeline & Audits** | [`omni-figure-pipeline`](.agents/skills/omni-figure-pipeline/SKILL.md) | Updating quant/concept figure scripts, syncing ZH/EN PNGs & JSON reports, and auditing layout/evidence |
| **Chapter & Evidence Sync** | [`omni-chapter-evidence-sync`](.agents/skills/omni-chapter-evidence-sync/SKILL.md) | Editing bilingual chapters, syncing equation tags/anchors, and verifying citation & benchmark ledgers |
| **Release Build & CI Gates** | [`omni-release-and-ci`](.agents/skills/omni-release-and-ci/SKILL.md) | Building bilingual static sites & PDF/UA monographs, and running quality gates & portable CI |
| **Audio & Browser Lab Authoring** | [`omni-audio-lab-authoring`](.agents/skills/omni-audio-lab-authoring/SKILL.md) | Authoring shared-gain WAV suites, managing real-voice anchors, and verifying/testing browser labs |
| **Exercises & Zero-GPU Kernels** | [`omni-exercises-and-kernels`](.agents/skills/omni-exercises-and-kernels/SKILL.md) | Maintaining 36 pure-NumPy kernels, 23 CLI exercise suites, and independent numeric/transfer checks |
| **Upstreams & Benchmarks** | [`omni-upstream-and-benchmarks`](.agents/skills/omni-upstream-and-benchmarks/SKILL.md) | Pinning 251-repo four-layer lockfiles, upstream readings, date snapshots, SOTA matrices, and `HB-06` |

## 2. Rule Priority, Single-Source Ownership & Change Boundaries

### 2.1 Three Non-Negotiable Hard Constraints

- **System security and data integrity**: Never execute unauthorized or destructive operations, overwrite existing user work, or corrupt Git history.
- **Task scope and factual honesty**: Never fabricate facts, equations, benchmark scores, URLs, or arXiv IDs to fill tables or smooth prose; mark undisclosed hyperparameters explicitly.
- **Factual and mathematical accuracy**: Every citation must map to a verified primary source. Never insert any of the **21 denylisted arXiv IDs** (`denylisted_arxiv_ids`) or **6 retired acronyms** (`retired_acronyms`) registered in [`scripts/book_manifest.json`](scripts/book_manifest.json) and audited in `HB-06`.

Once these three hard constraints hold, quality trade-offs follow strict precedence: **1. Primary-source reliability & reproducibility → 2. Reader comprehension & natural teaching narrative → 3. Cross-chapter consistency & synced build outputs → 4. Layout & local polish**.

### 2.2 Single Source of Truth (SSOT) Anti-Duplication Rules

- **Unique chapter ownership for models, algorithms, and benchmarks**: Each flagship model or pillar gets full anatomical coverage only in its owning chapter—`Mimi`/`NeuCodec` in Ch. 3, `Qwen3/3.5-Omni` in Ch. 4, `Audio Flamingo 3`/`Step-Audio-R1` in Ch. 7, `Meta SAM Audio` in Ch. 8, `Moshi`/`PersonaPlex`/`MiniCPM-o 4.5` in Ch. 11, `Gander` in Ch. 12, audio data engineering & pretraining in **Ch. 9**, multimodal SFT & audio RL derivations exclusively in **Ch. 10** + Appendix C `§22.1` (Chapters 6, 7, and 9 must not preempt RL derivations), 7 SOTA matrices + 88 datasets/88 benchmarks in Ch. 14 + `HB-06`, `VibeVoice`/`VoxCPM2`/`DIFFA-2` in Ch. 16, and end-to-end capstones in **`HB-07`**. Other chapters give at most 1–3 comparative sentences plus a cross-reference. **Ch. 3 §3.3.4** (tone) and **Ch. 5 §5.2.5** (code-switching) are promoted as a Track B Core Extension alongside **Ch. 5 `§5.3`**.
- **Zero Prior-Use-Before-Definition (Zero-PUBD)**: When Chapters 3, 5, 8, or 9 first mention an evaluation metric, they must include a five-line "minimal operational metric box" pointing to Chapter 14; never leak Gate 3 mathematics into Chapter 0.
- **Zero-placeholder releases**: Released Markdown, HTML, and PDF files must never retain unfinished placeholder markers or unfilled links.

## 3. Four Audio Evaluation Red Lines & Eight-Element Reporting Standard

Every quantitative metric in prose or tables must disclose eight elements—dataset and split, acoustic conditions, algorithm and causal/lookahead setup, exact metric definition and direction, like-for-like baseline, statistical aggregation and seeds, compute/latency context, and primary source—while obeying four audio evaluation red lines:

1. **Never compare absolute MOS scores across separate listening panels** (restrict comparisons to same-panel blind tests, CMOS, MUSHRA, or confidence intervals);
2. **Proxy metrics (UTMOS, FAD, Whisper/Audio-LLM judges) never substitute for human blind listening** (always distinguish `SIM-o` from `SIM-r` and account for Whisper text-normalization traps);
3. **Strictly separate `streaming`, `strictly causal`, and measured real-time operation** (specify lookahead frames, hardware SKU, concurrency, and `RTF` normalized by **incremental frame-hop duration**);
4. **Mandatory artifact probe checks** (denoising, quantization, and low-bitrate codecs must be checked simultaneously for paralinguistic, tonal, and high-frequency fricative degradation).

## 4. Five-Step Deep Math Protocol, Global Notation (`N1–N9`) & Style Charter

- **Five-step derivation protocol**: (1) physical or information-theoretic intuition ($\le 120$ Chinese characters / $\le 75$ English words, zero undefined symbols) → (2) minimal 1D/2D hand-worked toy example → (3) zero-skip `aligned` derivation with limiting-case sanity check → (4) guided walkthrough of the companion figure → (5) one-sentence falsifiable failure boundary.
- **Global notation standard `N1–N9`** (detailed in Appendix A, `20_appendix-symbols-math.md`):
  - `N1`: waveform sample $n$ ($f_s$), STFT $[k,\ell]$, discrete token step $t$ ($f_r$), codebook level $q\in\{1,\dots,Q\}$, text index $i$, RNN-T label $u$;
  - `N2`: continuous flow time $\tau\in[0,1]$ (endpoints $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$), delay offset $\Delta$;
  - `N3`: vector $\mathbf{h}_t$, matrix $\mathbf{W}$, Mel spectrogram $\mathbf{M}_{\mathrm{mel}}$, binary mask $\mathbf{m}_{\mathrm{bin}}$, codebook centroid $\mathbf{e}_{q,k}$;
  - `N4`: dual-stream superscripts $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$, dual-system superscripts $^{\mathrm{think}}, ^{\mathrm{talk}}$;
  - `N5`: guidance strength $w_{\mathrm{cfg}}$, temperatures $T_{\mathrm{temp}}, T_g$, policy $\pi_\theta$, group-relative advantage $\hat{A}_j$;
  - `N6`: fundamental frequency $f_0$, FOA pressure $W_{\mathrm{FOA}}$, discriminator $\mathcal{D}_\phi$ vs. WER deletions $N_D$;
  - `N7`: decimal `bps/kbps`, binary `MiB/GiB`, `RTF` normalized by frame hop;
  - `N8`: `\mathrm{j}`, `^\top`, `^H`, `\mathbb{E}[\cdot]`, only `$`/`$$` math delimiters, zero CJK punctuation inside TeX;
  - `N9`: cross-repo tensor axis conventions mapped explicitly in Appendix A (e.g., `(B,T,Q)` vs. `(B,Q,T)`).
- **Editorial style & three-layer separation**: Keep prose plain and restrained, referring to "this book / this tutorial". Use leading zeros on decimals, keep paragraphs compact (120–260 Chinese characters; `<= 100` English words, `<= 75` words for single-sentence paragraphs), and eliminate nested parentheticals, skipped-step jump phrases, alarmist imperatives, colloquial slang, and repetitive defensive disclaimers. Never leak Layer 2 (SDK boilerplate and GPU commands) or Layer 3 (raw Git SHAs, unit-test names, internal audit codes) into Layer 1 chapter prose.

## 5. Dual Licensing & Multi-Round Adversarial Convergence

- **Dual licensing**: Original code, scripts, and tests are released under the **MIT License** ([`LICENSE`](LICENSE)); original prose, research handbooks, and figures are released under **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)). Third-party assets (vendored `scripts/vendor/mathjax-3.2.2/`), bundled real human speech clips (`assets/audio/real_voice/`), planned real short speech anchors, and `_downloads/` strictly retain their original upstream licenses and are never relicensed; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
- **Multi-round adversarial convergence**: Every chapter or book-wide release must pass independent read-only adversarial review and iterate to **`0 P0 / 0 P1`**, passing `style_lint.py --strict`, `portable_figure_report_checks.py`, `quality_check.py`, `quality_check_en.py`, and `run_portable_ci.py` cleanly.
