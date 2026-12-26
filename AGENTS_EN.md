# AGENTS_EN.md — Long-Term Collaboration & Quality Governance

🌐 [简体中文](AGENTS.md) ｜ **English**

> Read this document before making any change to the repository. It defines content quality standards, mathematical and experimental conventions, three-layer separation, Single Source of Truth (SSOT) ownership, engineering boundaries, and release verification gates.
> When rules conflict, resolve them strictly by the priority order in Section 2.1 rather than enforcing lower-priority clauses mechanically.

## 1. Project Scope & File Map

### 1.1 Tutorial Positioning & Pedagogical Commitment

This bilingual open-source textbook—*Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents* (`omni-language-model-tutorial`)—follows its companion *Microphone Array Signal Processing* to serve beginners, researchers, and voice systems engineers.

Guarded by `scripts/run_portable_ci.py`, the bilingual release delivers **26 ZH + 26 EN core documents** (Overview, Quickstart, Ch. 0, 16 spine chapters (Ch. 1–16), 4 frontier topics (Ch. 17–20), 3 appendices (Ch. 21–23)), **8 + 8 Layer-2 handbooks** (`HB-00`–`HB-07`), and **268 pinned repos** (9 categories, 5 license tiers `197/4/2/65/0` incl. `strong_copyleft`; 201 default + 67 opt-in).

The catalog spans **831 active papers**, **88 datasets + 88 benchmarks (1,211 benchmark fields)**, **1,070 evidence locks**, **17 closed-source systems**, **7 SOTA matrices**, `L01–L29` (29) four-layer license gotchas, **338 worked exercises**, **485 standard numbered equation groups (plus 3 parallel blocks in Ch. 15, 488 real `\tag` entries total)**, **39 bilingual chapter teaching SVGs + 169 + 169 bilingual PNG figures** (99 quant + 70 concept), and **99 JSON reports**.

Bundled media and publication outputs include **18 real audio masters (`assets/audio/real_voice/downloaded/`, `2.22 MiB`) + 9 standalone LibriVox excerpts (`0.66 MiB`) + 112 shared-gain audition WAVs (`108 deterministically processed from those real masters + 4 pure physical-mechanism probes`)** across 18 chapter suites (139 bundled WAVs total; 165 site `<audio>` players; plus 16 planned real-anchor specs), **14 offline bilingual interactive browser tools (6 comprehensive labs + 8 chapter micro-simulators)**, **36 live HTML pages/site** (26 core docs + 8 handbooks + `glossary.html` / `ecosystem.html`, plus 28 legacy redirects), **86 language-bar docs**, and 2026-12-25 tagged PDF/UA monographs (Chinese `dist/omni-lm-tutorial.pdf`: `1,031 pages / 44.10 MiB`, English `dist/omni-lm-tutorial-en.pdf`: `1,105 pages / 40.59 MiB`, 575 bookmarks each).

Every core chapter simultaneously delivers four elements:

1. **Precise definitions and physical or information-theoretic intuition** (zero prior-use-before-definition);
2. **Complete derivations without skipped steps** (no hand-waving shortcuts such as "obviously", "trivially", or "immediately follows");
3. **Hand-verifiable numerical examples backed by zero-GPU pure-NumPy code** (paired with shared-export-gain WAV clips for key auditory mechanisms);
4. **Explicit validity conditions, one-sentence falsifiable failure boundaries, and engineering selection criteria**.

### 1.2 Authoritative Sources vs. Generated Artifacts

Before editing any file, determine whether it is an **authoritative source** or a **generated artifact**. Whenever a generated artifact exhibits an issue, fix the corresponding source file or build script and regenerate; never hand-edit PNG, WAV, HTML, or PDF outputs.

| Asset Class | Authoritative Paths & Outputs | Role | Edit & Verification Rules |
|---|---|---|---|
| **Book Manifest (SSOT)** | `scripts/book_manifest.json` | Single authoritative config for 26 chapters (Ch. 0–20 with overview, quickstart and appendices), 8 handbooks (`HB-00`–`HB-07`), 14 interactive tools (6 labs + 8 micro-simulators), 169 figures, 21 denylisted arXiv IDs, 6 retired acronyms, and size caps | Keep `authored` flags synchronized whenever updating chapters or figures; read jointly by builders and gates |
| **Core Chapter Sources** | `chapters/*.md` and `chapters_en/*.md` | 26 + 26 core bilingual documents (Ch. 9–10 cover full-duplex dialogue & Voice Agents, Ch. 11 covers audio data engineering & multimodal pretraining, Ch. 12 covers multimodal SFT & offline preference, and Ch. 13 covers online audio RL; 485 standard numbered equation groups plus 3 parallel blocks in Ch. 15, 488 real `\tag` entries total) | Soft cap `<= 235 KB` per chapter, **CI hard cap `250 KB`**; verify cross-links, heading levels, and monotonic ZH/EN `\tag{c-k}` parity; **never hardcode exact current PDF page counts in PDF-compiled chapter prose** |
| **Zero-GPU Instructional Kernels** | `codes/chapters/{ch00..ch19,appendix_a..c}/`, `codes/chapters/ch00/cli_runner.py`, `scripts/omni_lab.py` | 36 logical pure-NumPy kernels (58 `core/*.py` modules), 23 chapter/appendix entrypoints sharing `codes/chapters/ch00/cli_runner.py` + `scripts/omni_lab.py` unified semantic routing, 338 stably numbered textbook exercises (incl. standalone `codes/chapters/ch09/core/data_pretraining.py`, plus 4 CLI-only extensions `E11-09`–`E11-12`), and `io_contracts.py` | Edit only the single canonical implementation; per-chapter run `<= 0.6 s` on CPU; all 847 unit tests and portable CI run offline without GPU; never write circular self-comparing tests |
| **Audition Audio Assets** | `codes/chapters/ch00/audio/MANIFEST.json`, per-chapter `audio/`, `assets/audio/real_voice/`, and `assets/audio/real_voice/downloaded/` | 18 real audio masters (10 speech + 8 scene, `2.22 MiB`) + 9 standalone LibriVox human voice excerpts (Public Domain Mark 1.0, `0.66 MiB`) + 112 shared-gain audition WAVs across 18 suites (`108 deterministically processed from those real masters + 4 pure physical-mechanism probes`; 139 bundled WAVs total; 165 site `<audio>` players; all supporting `--guide`) + specs for 16 planned CC0/CC-BY real short anchors | Share an explicit export gain within each comparison group; never per-file peak-normalize; disable HTML `<audio>` autoplay and include volume warnings |
| **Layer-2 Handbooks & Lockfiles** | `codes/chapters/ch00/research/*.md`, `research_en/*.md`, `SOURCES.lock.json`, `COVERAGE{,_EN}.md`, `THIRD_PARTY{,_EN}.md`, root `THIRD_PARTY.md`, `docs/` (`docs/README.md`), and `reports/` (incl. `reports/snapshots/2026-12.json`) | 8 + 8 handbooks (`HB-00`–`HB-07`), 268-repo 100%-pinned 5-tier 4-layer lockfile (9 categories, 5-tier distribution `197/4/2/65/0` incl. `strong_copyleft`, `L01–L29` 29 rules), 831 active papers, 88 datasets + 88 benchmarks (1,211 benchmark fields), 1,070 evidence locks, 17 closed-source systems + 7 SOTA matrices, plus `docs/` review guides and 21 `reports/` evidence ledgers | Record only first-party official sources and four-layer licenses (code/weights/data/dependencies); isolate volatile prices and leaderboards in date-stamped snapshots; keep ONLY the 13 core evidence ledgers + 8 Phase 2 conservation JSONs (21 files total) in `reports/`—never add process review Markdown or delete those 21 files |
| **Figure Scripts & Numbered Figures** | `scripts/make_quant_part{1,2}.py`, `scripts/quant_style.py`, `scripts/concept_part{1..5}.py`, `scripts/make_figures_en.py`, `scripts/svg_kit/` (`render_mvp_svgs.py`, `render_pedagogy_svgs.py`, `render_wave{2,3,4}_svgs.py`, `layouts.py`), `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json` → `figures/`, `figures_en/`, `figures/svg/` & `figures_en/svg/` | 39 bilingual chapter teaching SVGs + 169 + 169 bilingual deterministic numbered PNGs (99 strictly opaque 160-DPI quant PNGs: adaptive 256-color palette `P` with `dither=NONE` for line/bar/scatter plots, 24-bit `RGB` preserved for `imshow`/`pcolormesh`/`contourf` continuous heatmaps incl. `fig02/16/32/34/35/37/40/42/51/71/84/161`; + 70 opaque 256-color `P` concept PNGs) + 99 JSON reports | Route quant saves through `quant_style.save_figure_png(..., palette_quantize="auto")` preserving 160 DPI (`pHYs`), `SourceScript`/`SourceScriptDigest`, `NumericalReportDigest`, and `TranslationTableDigest`; `pdf_optimize.py` losslessly converts `<= 256`-color rasters to PDF `/Indexed` 8-bit; never hand-edit PNGs or bake audit labels into graphics |
| **Interactive Browser Tools** | `assets/readme/lab/lab01..lab06_*.html`, `sim01..sim16_*.html`, `export-labs.mjs`, `check-labs-browser.mjs` | 14 zero-install offline bilingual interactive browser tools (6 comprehensive labs + 8 chapter micro-simulators; labs cover 1 WebAudio `AudioContext`, 4 PCM16 WAV-Blob, and 1 visual-only Canvas) | Every lab must include a "critical counterexample" toggle and shared-gain synthesis, cross-validated against its Python kernel, verified offline via `export-labs.mjs`, and smoke-tested with `check-labs-browser.mjs` |
| **Build & Release Gates** | `scripts/build_{site,pdf}{,_en}.py`, `build_pdf_both.py`, `pdf_optimize.py`, `stage_pages.py`, `scripts/site_shell.py`, `scripts/site_data_bundle.py`, `scripts/site_assets/site.js`, `legacy_redirects.json`, `serve_site.py`, `verify_site_browser.mjs`, `omni_lab.py`, `quality_check.py`, `quality_check_en.py`, `portable_figure_report_checks.py`, `style_lint.py`, `chapter_anchors.py`, `language_bars.py`, `sync_glossary.py`, `apply_real_voice_fade.py`, `build_audio_peaks.py`, `audit_figure_layout.py`, `figure_evidence.py`, `review_exercises.py`, `check_exercise_catalog.py`, `review_evidence.py`, `relocate_evidence_lines.py`, `benchmark_evidence.py`, `bilingual_triage.py`, `audit_fact_preservation.py`, `run_portable_ci.py`, `tests/test_frontend_and_audio_tooling.py`, `scripts/vendor/mathjax-3.2.2/` | 36 live pages/site (+28 legacy redirects) bilingual static sites (`site_shell.py` right topbar exposes 5 controls: Search `/`, GitHub button `class="topnav-github"` with `target="_blank" rel="noopener noreferrer"`, `EN`/`ZH`, Dark, Beginner; site-wide GitHub repository links stay synchronized across both bilingual home pages, 8 compiled `docs/*.html` guides, the Pages root portal `index.html`, both PDF covers, and all 14 interactive browser tools; `site.js` serializes math reflow via `mathReflowChain` + `watchMathStartup()` and `fitWideDisplayMath`), GitHub Pages staging (8 compiled `docs/*.html` guides inherit `enhance_tables` + `THEME_INIT_SCRIPT` dark-theme/button styling), local HTTP 206 preview (`serve_site.py` renders `/docs/<stem>.html` in-memory on demand to match staged Pages) & CDP verification (defaults to `1440x900,1280x800`; pass `--viewports 1440x900,1280x800,390x844` for 3-viewport coverage), offline in-memory unit tests (`tests/test_frontend_and_audio_tooling.py`), 86 language-bar docs, evidence line relocation & SHA-256 verification, offline MathJax SVG tagged PDF/UA monographs (ZH `1,031 pages / 44.10 MiB`, EN `1,105 pages / 40.59 MiB`, 575 bookmarks each), and GitHub Actions (Node 24 native `@v6`/`@v5` + Python `3.13` + Node `22`, incl. `candidate.yml` pre-print fast-check guardrails) | Preserve `scripts/vendor/mathjax-3.2.2/` byte-for-byte under Apache-2.0; enforce PDF `< 50 MiB`, body CTM `>= 0.74`, and `--min-pages 950` |
| **Workspace Workflow Skills** | [`omni-figure-pipeline`](.agents/skills/omni-figure-pipeline/SKILL.md), [`omni-chapter-evidence-sync`](.agents/skills/omni-chapter-evidence-sync/SKILL.md), [`omni-release-and-ci`](.agents/skills/omni-release-and-ci/SKILL.md), [`omni-audio-lab-authoring`](.agents/skills/omni-audio-lab-authoring/SKILL.md), [`omni-exercises-and-kernels`](.agents/skills/omni-exercises-and-kernels/SKILL.md), [`omni-upstream-and-benchmarks`](.agents/skills/omni-upstream-and-benchmarks/SKILL.md) | 6 standardized workflow skills covering figure pipelines, chapter evidence sync, release/CI gates, audio/browser labs, zero-GPU kernels/exercises, and upstream lockfiles/benchmarks | Follow the matching `SKILL.md` before executing its workflow; update skill instructions whenever underlying script interfaces change |
| **Compiled Outputs** | `site/**`, `site_en/**`, `dist/combined*.html`, `dist/omni-lm-tutorial.pdf`, `dist/omni-lm-tutorial-en.pdf` | Derived build outputs | Never hand-edit; keep `combined*.html` untracked; commit release PDFs with `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` |

### 1.3 Frequent Build & Verification Commands

Run all commands from the repository root using `.venv` (which locks only six zero-GPU dependencies):

```bash
# 1. Run quickstart demo, Chapter 0 math exercises, and unit tests
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v

# 2. Generate figures, sync chapter anchors, and verify all 86 language bars
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py --check

# 3. Build bilingual static course sites (36 live HTML pages/site + 28 redirects) and offline MathJax tagged A4 PDF
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
# Local interactive release builds MUST use fault-isolated dual-process parallel execution (each commits independently via dist/.publication.lock; --fast is draft-only, never for releases)
# Note: scripts/build_pdf_both.py is restricted to stateless CI workflows (e.g., .github/workflows/candidate.yml) because single-side failure destroys the other edition's finished PDF in its shared staging dir.
.venv/bin/python scripts/build_pdf.py --build-date 2026-12-25 --min-pages 950 &
.venv/bin/python scripts/build_pdf_en.py --build-date 2026-12-25 --min-pages 950 &
wait

# 4. Run bilingual style linters, fact/bundle/SVG/audio/glossary gates, evidence line-relocation check, figure/layout/evidence audits, publication gates, and full portable CI
# Bare invocation lints chapters{,_en}/ (26 files); see run_portable_ci.py / omni-chapter-evidence-sync for the full 8-target CI call
# --strict enforces hard gates & anti-dump ceilings only; soft style warnings print as telemetry unless style_lint.py receives --fail-on-soft or run_portable_ci.py receives --fail-on-soft-style
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
.venv/bin/python scripts/site_data_bundle.py --check
.venv/bin/python scripts/apply_real_voice_fade.py --check
.venv/bin/python scripts/sync_glossary.py --check
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python scripts/build_audio_peaks.py --check
.venv/bin/python scripts/relocate_evidence_lines.py --check
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py

# 5. Optional: headless browser smoke checks for all 14 interactive browser tools (6 labs + 8 chapter micro-simulators; requires Node.js 22+ & Chrome/Chromium via raw CDP, zero npm installs)
node assets/readme/lab/check-labs-browser.mjs
```

## 2. Rule Priority, Single-Source Ownership & Change Boundaries

### 2.1 Three Non-Negotiable Hard Constraints

- **System security and data integrity**: Never execute unauthorized or destructive operations, overwrite existing user work, or corrupt Git history.
- **Task scope and factual honesty**: Never fabricate facts, equations, benchmark scores, URLs, or arXiv IDs to fill tables or smooth prose; mark undisclosed hyperparameters explicitly.
- **Factual and mathematical accuracy**: Every citation must map to a verified primary source. Never insert any of the **21 denylisted arXiv IDs** (`denylisted_arxiv_ids`) or **6 retired acronyms** (`retired_acronyms`) registered in [`scripts/book_manifest.json`](scripts/book_manifest.json) and audited in `HB-06`.

Once these three hard constraints hold, quality trade-offs follow strict precedence: **1. Primary-source reliability & reproducibility → 2. Reader comprehension & natural teaching narrative → 3. Cross-chapter consistency & synced build outputs → 4. Layout & local polish**.

### 2.2 Single Source of Truth (SSOT) Anti-Duplication Rules

- **Unique chapter ownership for models, algorithms, and benchmarks**: Each flagship model or pillar gets full anatomical coverage only in its owning chapter—`Mimi`/`NeuCodec` in Ch. 3, `Qwen3/3.5-Omni` in Ch. 6, `Audio Flamingo 3`/`Step-Audio-R1` in Ch. 7, `Meta SAM Audio` in Ch. 8, `Moshi`/`PersonaPlex`/`MiniCPM-o 4.5` in Ch. 9, `Gander` in Ch. 10, audio data engineering & pretraining in **Ch. 11**, multimodal SFT & audio RL derivations exclusively in **Ch. 12–13** + Appendix C `§23.1` (Chapters 5, 7, and 9 must not preempt RL derivations), 7 SOTA matrices + 88 datasets/88 benchmarks in Ch. 15 + `HB-06`, `VibeVoice`/`VoxCPM2`/`DIFFA-2` in Ch. 17, and end-to-end capstones in **`HB-07`**. Other chapters give at most 1–3 comparative sentences plus a cross-reference. **Ch. 3 §3.3.4** (tone) and **Ch. 4 §4.2.5** (code-switching) are designated as a Track B Core Extension alongside **Ch. 4 `§4.3`**.
- **Zero Prior-Use-Before-Definition (Zero-PUBD)**: When Chapters 3, 4, 8, or 11 first mention an evaluation metric, they must include a five-line "minimal operational metric box" pointing to Chapter 15; never leak Gate 3 mathematics into Chapter 0.
- **Zero-placeholder releases**: Released Markdown, HTML, and PDF files must never retain unfinished placeholder markers or unfilled links.

## 3. Four Audio Evaluation Red Lines & Eight-Element Reporting Standard

Every quantitative metric in prose or tables must disclose eight elements—dataset and split, acoustic conditions, algorithm and causal/lookahead setup, exact metric definition and direction, like-for-like baseline, statistical aggregation and seeds, compute/latency context, and primary source—while obeying four audio evaluation red lines:

1. **Never compare absolute MOS scores across separate listening panels** (restrict comparisons to same-panel blind tests, CMOS, MUSHRA, or confidence intervals);
2. **Proxy metrics (UTMOS, FAD, Whisper/Audio-LLM judges) never substitute for human blind listening** (always distinguish `SIM-o` from `SIM-r` and account for Whisper text-normalization traps);
3. **Strictly separate `streaming`, `strictly causal`, and measured real-time operation** (specify lookahead frames, hardware SKU, concurrency, and `RTF` normalized by **incremental frame-hop duration**);
4. **Mandatory artifact probe checks** (denoising, quantization, and low-bitrate codecs must be checked simultaneously for paralinguistic, tonal, and high-frequency fricative degradation).

## 4. Five-Step Deep Math Protocol, Global Notation (`N1–N9`) & Style Charter

- **Five-step derivation protocol**: (1) physical or information-theoretic intuition ($\le 120$ Chinese characters / $\le 75$ English words, zero undefined symbols) → (2) minimal 1D/2D hand-worked toy example → (3) zero-skip `aligned` derivation with limiting-case sanity check → (4) guided walkthrough of the companion figure → (5) one-sentence falsifiable failure boundary.
- **Global notation standard `N1–N9`** (detailed in Appendix A, `21_appendix-symbols-math.md`):
  - `N1`: waveform sample $n$ ($f_s$), STFT $[k,\ell]$, discrete token step $t$ ($f_r$), codebook level $q\in\{1,\dots,Q\}$, text index $i$, RNN-T label $u$;
  - `N2`: continuous flow time $\tau\in[0,1]$ (endpoints $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$), delay offset $\Delta$;
  - `N3`: vector $\mathbf{h}_t$, matrix $\mathbf{W}$, Mel spectrogram $\mathbf{M}_{\mathrm{mel}}$, binary mask $\mathbf{m}_{\mathrm{bin}}$, codebook centroid $\mathbf{e}_{q,k}$;
  - `N4`: dual-stream superscripts $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$, dual-system superscripts $^{\mathrm{think}}, ^{\mathrm{talk}}$;
  - `N5`: guidance strength $w_{\mathrm{cfg}}$, temperatures $T_{\mathrm{temp}}, T_g$, policy $\pi_\theta$, group-relative advantage $\hat{A}_j$;
  - `N6`: fundamental frequency $f_0$, FOA pressure $W_{\mathrm{FOA}}$, discriminator $\mathcal{D}_\phi$ vs. WER deletions $N_D$;
  - `N7`: decimal `bps/kbps`, binary `MiB/GiB`, `RTF` normalized by frame hop;
  - `N8`: `\mathrm{j}`, `^\top`, `^H`, `\mathbb{E}[\cdot]`, only `$`/`$$` math delimiters, zero CJK punctuation inside TeX;
  - `N9`: cross-repo tensor axis conventions mapped explicitly in Appendix A (e.g., `(B,T,Q)` vs. `(B,Q,T)`).
- **Editorial style & three-layer separation**: Keep prose plain and restrained, referring to "this book / this tutorial". Use leading zeros on decimals and follow calibrated beginner-friendly paragraph target bands: **200–520 Chinese characters** (soft warning `long_para` `> 580`, anti-dump hard ceiling `1,200`) and **60–155 English words** (soft warning `long_para` `> 175`, single-sentence soft warning `> 110`, anti-dump hard ceiling `360`), with parenthetical soft warnings `long_paren` `> 120` chars (expand complex explanations into standalone prose sentences; hard ceiling `360` chars) and tiered citation-density checks (soft `survey_wall`: `>= 5` unique arXiv IDs or `>= 4` years in `> 300` chars; hard `citation_dump_wall`: `>= 8` unique arXiv IDs or `>= 7` years in `> 300` chars). Eliminate nested parentheticals, skipped-step jump phrases, alarmist imperatives, colloquial slang, and repetitive defensive disclaimers. Never leak Layer 2 (SDK boilerplate and GPU commands) or Layer 3 (raw Git SHAs, unit-test names, internal audit codes) into Layer 1 chapter prose.

## 5. Dual Licensing & Multi-Round Adversarial Convergence

- **Dual licensing**: Original code, scripts, and tests are released under the **MIT License** ([`LICENSE`](LICENSE)); original prose, research handbooks, and figures are released under **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)). Third-party assets (vendored `scripts/vendor/mathjax-3.2.2/`), bundled real human speech clips (`assets/audio/real_voice/`), planned real short speech anchors, and `_downloads/` strictly retain their original upstream licenses and are never relicensed; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
- **Multi-round adversarial convergence**: Multi-module or book-wide revisions and blind audits default to **8 parallel independent subagents** with strictly disjoint writable file scopes. After parallel edits land, dispatch fresh read-only blind-review subagents for independent cross-verification and iterate until one consecutive round converges to **`0 P0 / 0 P1`** (major release sign-offs further clear all actionable **`P2`** findings) and re-verify the freshly built outputs against `style_lint.py --strict`, `portable_figure_report_checks.py`, `quality_check.py`, `quality_check_en.py`, and `run_portable_ci.py`.
