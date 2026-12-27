# AGENTS_EN.md — Long-Term Collaboration & Quality Governance

🌐 [简体中文](AGENTS.md) ｜ **English**

> Read this document before making any change to the repository. It defines content quality standards, mathematical and experimental conventions, three-layer separation, Single Source of Truth (SSOT) ownership, engineering boundaries, and release verification gates.
> When rules conflict, resolve them strictly by the priority order in Section 2.1 rather than enforcing lower-priority clauses mechanically.

## 1. Project Scope & File Map

### 1.1 Tutorial Positioning & Pedagogical Commitment

This bilingual open-source textbook—*Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents* (`omni-language-model-tutorial`)—follows its companion *Microphone Array Signal Processing* to serve beginners, researchers, and voice systems engineers.

Guarded by `scripts/run_portable_ci.py`, the bilingual release delivers **26 ZH + 26 EN core documents** (Overview, Quickstart, Ch. 0, 16 spine chapters (Ch. 1–16), 4 frontier topics (Ch. 17–20), 3 appendices (Ch. 21–23)), **8 + 8 Layer-2 handbooks** (`HB-00`–`HB-07`), **23 + 23 standalone exercise workbooks** (`exercises/` & `exercises_en/`, 332 chapter exercises + 6 Appendix C checks = 338 exercises), and **268 pinned repos** (9 categories, 5 license tiers `197/4/2/65/0` incl. `strong_copyleft`; 201 default + 67 opt-in).

The catalog spans **831 active papers**, **88 datasets + 88 benchmarks (1,211 benchmark fields)**, **1,070 evidence locks**, **17 closed-source systems**, **7 SOTA matrices**, `L01–L29` (29) four-layer license gotchas, **338 worked exercises**, **12 `<120`-line micro-toys (`codes/toys/`)**, **4 zero-GPU workshops (`workshops/01..04/`, 20 smoke tests)**, **86 unit-test suites / 893 test cases (`tests/`)**, **443 numbered `\tag` display equations in chapter prose (`min_equations: 420`)**, **45 bilingual chapter teaching SVGs + 169 + 169 bilingual PNG figures** (99 quant + 70 concept), and **99 JSON reports**.

Bundled media and publication outputs include **162 bundled WAVs** (18 real audio masters in `assets/audio/real_voice/downloaded/` at `2.22 MiB` + 9 standalone LibriVox excerpts at `0.66 MiB` + 112 shared-gain chapter contrastive WAVs across 18 suites + 23 dedicated Audio Pack v2 teaching WAVs in `assets/audio/v2/`, where `MANIFEST_V2.json` indexes 37 clips incl. 14 reused real masters; `assets/audio/audio_peaks.json`: `89.8 KiB`; plus 16 planned real-anchor specs), **14 offline bilingual interactive browser tools (6 comprehensive labs + 8 chapter micro-simulators; 9 audio/Audio Pack v2 enabled: Labs 1/3/4/5/6 + Sim-01/02/13/16, all supporting `?embed=1&tab=<name>`)**, **61 live HTML pages + 28 redirects = 89 HTML/site** (including `00_overview.html`, `labs.html`, `ex00..ex22*.html`, 6-Tab ecosystem dashboard, 96-question natural-language search, and **212 `<audio>` players** per site), **138 language-bar docs**, and 2026-12-25 tagged three-volume PDF/UA-1 publications (8 committed PDFs in `dist/`: 6 volume editions + 2 compatible default volumes; ZH three-volume total `901 pp / 42.31 MiB / 735 bookmarks / 8,005 formulas`—Vol. I `dist/omni-lm-tutorial-vol1.pdf` synced to `dist/omni-lm-tutorial.pdf` `406 pp / 24.65 MiB`, Vol. II `219 pp / 9.06 MiB`, Vol. III `276 pp / 8.60 MiB`; EN three-volume total `936 pp / 36.79 MiB / 735 bookmarks / 8,170 formulas`—Vol. I `dist/omni-lm-tutorial-en-vol1.pdf` synced to `dist/omni-lm-tutorial-en.pdf` `438 pp / 21.75 MiB`, Vol. II `226 pp / 7.57 MiB`, Vol. III `272 pp / 7.47 MiB`).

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
| **Core Chapters & Workbooks** | `chapters/*.md`, `chapters_en/*.md`, `exercises/*.md`, and `exercises_en/*.md` | 26 + 26 core bilingual documents + 23 + 23 standalone exercise workbooks (332 chapter exercises + 6 Appendix C checks = 338 exercises; 443 numbered `\tag` display equations in chapter prose, floor `min_equations: 420`) | Soft cap `<= 235 KB` per chapter, **CI hard cap `250 KB`**; verify cross-links, exercise anchors, heading levels, and monotonic ZH/EN `\tag{c-k}` parity; **never hardcode exact current PDF page counts in PDF-compiled chapter prose** |
| **Zero-GPU Kernels, Micro-Toys & Workshops** | `codes/chapters/{ch00..ch19,appendix_a..c}/`, `codes/toys/`, `workshops/01..04/`, `codes/chapters/ch00/cli_runner.py`, `scripts/omni_lab.py` | 36 logical pure-NumPy kernels (58 `core/*.py` modules), 12 `<120`-line micro-toys, 4 workshops (20 smoke tests), 23 chapter/appendix entrypoints sharing `cli_runner.py` + `scripts/omni_lab.py` **8 subcommands** (`list / labs / run / audio / doctor / toy / check / workshop`), 338 stably numbered textbook exercises (+ 4 CLI-only extensions `E11-09`–`E11-12`), and `io_contracts.py` | Edit only the single canonical implementation; per-chapter run `<= 0.6 s` on CPU; `pyproject.toml` core needs only `numpy>=1.26` (Python `>=3.10`) with 5 publish packages under `.[publish]`; all 86 suites / 893 unit tests and 4 workshops / 20 smoke tests run offline on CPU; never write circular self-comparing tests |
| **Audition Audio Assets** | `codes/chapters/ch00/audio/MANIFEST.json`, per-chapter `audio/`, `assets/audio/real_voice/`, `assets/audio/real_voice/downloaded/`, and `assets/audio/v2/MANIFEST_V2.json` | 18 real audio masters (10 speech + 8 scene, `2.22 MiB`) + 9 standalone LibriVox excerpts (Public Domain Mark 1.0, `0.66 MiB`) + 112 shared-gain chapter contrastive WAVs across 18 suites + 23 dedicated Audio Pack v2 teaching WAVs in `assets/audio/v2/` (**162 bundled WAVs total**; `MANIFEST_V2.json` indexes 37 clips incl. 14 reused real masters; `audio_peaks.json`: `89.8 KiB`) + specs for 16 planned CC0/CC-BY real short anchors | Share an explicit export gain within each comparison group; never per-file peak-normalize; disable HTML `<audio>` autoplay and include volume warnings; verify Audio Pack v2 via `build_audio_pack_v2.py --check` and `audit_audio_v2.py` |
| **Layer-2 Handbooks & Lockfiles** | `codes/chapters/ch00/research/*.md`, `research_en/*.md`, `SOURCES.lock.json`, `COVERAGE{,_EN}.md`, `THIRD_PARTY{,_EN}.md`, root `THIRD_PARTY.md`, `docs/` (incl. `docs/beginner_qa.json` & `docs/maintainers/denylist-and-governance.md`), and `reports/` (incl. `reports/snapshots/2026-12.json`) | 8 + 8 handbooks (`HB-00`–`HB-07`), 268-repo 100%-pinned 5-tier 4-layer lockfile (9 categories, 5-tier distribution `197/4/2/65/0` incl. `strong_copyleft`, `L01–L29` 29 rules), 831 active papers, 88 datasets + 88 benchmarks (1,211 benchmark fields), 1,070 evidence locks, 17 closed-source systems + 7 SOTA matrices, plus `docs/` review guides (incl. 96-question search data & maintainer denylist) and 21 `reports/` evidence ledgers | Record only first-party official sources and four-layer licenses (code/weights/data/dependencies); isolate volatile prices and leaderboards in date-stamped snapshots; keep ONLY the 13 core evidence ledgers + 8 Phase 2 conservation JSONs (21 files total) in `reports/`—never add process review Markdown or delete those 21 files |
| **Figure Scripts & Numbered Figures** | `scripts/make_quant_part{1,2}.py`, `scripts/quant_style.py`, `scripts/concept_part{1..5}.py`, `scripts/make_figures_en.py`, `scripts/svg_kit/` (6 renderers incl. `render_wave5_svgs.py`, `layouts.py`, `build_all.py`), `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json` → `figures/`, `figures_en/`, `figures/svg/` & `figures_en/svg/` | **45** bilingual chapter teaching SVGs (`svg_en_translations.json`: `1,990` exact / `4` `svg_overrides`) + 169 + 169 bilingual deterministic numbered PNGs (`figure_en_translations.json`: `3,820` exact; 99 strictly opaque 160-DPI quant PNGs + 70 opaque 256-color `P` concept PNGs) + 99 JSON reports | Route quant saves through `quant_style.save_figure_png(..., palette_quantize="auto")` preserving 160 DPI (`pHYs`), `SourceScript`/`SourceScriptDigest`, `NumericalReportDigest`, and `TranslationTableDigest`; `pdf_optimize.py` losslessly converts `<= 256`-color rasters to PDF `/Indexed` 8-bit; never hand-edit PNGs or bake audit labels into graphics |
| **Interactive Browser Tools** | `assets/readme/lab/lab01..lab06_*.html`, `sim01..sim16_*.html`, `export-labs.mjs`, `check-labs-browser.mjs` | 14 zero-install offline bilingual interactive browser tools (6 comprehensive labs + 8 chapter micro-simulators; **9** audio/Audio Pack v2 enabled: Labs 1/3/4/5/6 + Sim-01/02/13/16; all supporting `?embed=1&tab=<name>`) | Every lab must include a "critical counterexample" toggle and shared-gain synthesis, cross-validated against its Python kernel, verified offline via `export-labs.mjs`, and smoke-tested with `check-labs-browser.mjs` |
| **Build & Release Gates** | 69 top-level `.py` scripts under `scripts/` (incl. `build_{site,pdf}{,_en}.py`, `build_pdf_both.py`, `pdf_optimize.py`, `stage_pages.py`, `site_shell.py`, `site_data_bundle.py`, `omni_lab.py`, `quality_check{,_en}.py`, `portable_figure_report_checks.py`, `style_lint.py`, `prose_lint_en.py`, `sync_ssot_artifacts.py`, `build_audio_pack_v2.py`, `audit_audio_v2.py`, `extract_exercises_v2.py`, `run_portable_ci.py`), `scripts/site_assets/site.js`, `serve_site.py`, `verify_site_browser.mjs`, `scripts/vendor/mathjax-3.2.2/` | **61 live pages + 28 redirects = 89 HTML/site** bilingual static sites (including `00_overview.html`, `labs.html`, `ex00..ex22*.html`, 6-Tab ecosystem dashboard, 96-question search, and 212 `<audio>` players/site; `site_shell.py` 5 right-topbar controls + site-wide GitHub links; `site.js` `mathReflowChain` + `watchMathStartup()` + `fitWideDisplayMath`), GitHub Pages staging, local HTTP 206 preview & 3-viewport CDP verification (`--viewports 1440x900,1280x800,390x844`), 138 language-bar docs, evidence line relocation & SHA-256 verification, offline MathJax SVG tagged three-volume PDF/UA publications (`--volume all`), and GitHub Actions | Preserve `scripts/vendor/mathjax-3.2.2/` byte-for-byte under Apache-2.0; enforce PDF `< 50 MiB`, body CTM `>= 0.74`, `pdf_min_pages: 320`, and `pdf_min_formulas: 2500` |
| **Workspace Workflow Skills** | [`omni-figure-pipeline`](.agents/skills/omni-figure-pipeline/SKILL.md), [`omni-chapter-evidence-sync`](.agents/skills/omni-chapter-evidence-sync/SKILL.md), [`omni-release-and-ci`](.agents/skills/omni-release-and-ci/SKILL.md), [`omni-audio-lab-authoring`](.agents/skills/omni-audio-lab-authoring/SKILL.md), [`omni-exercises-and-kernels`](.agents/skills/omni-exercises-and-kernels/SKILL.md), [`omni-upstream-and-benchmarks`](.agents/skills/omni-upstream-and-benchmarks/SKILL.md) | 6 standardized workflow skills covering figure pipelines, chapter evidence sync, release/CI gates, audio/browser labs, zero-GPU kernels/exercises, and upstream lockfiles/benchmarks | Follow the matching `SKILL.md` before executing its workflow; update skill instructions whenever underlying script interfaces change |
| **Compiled Outputs** | `site/**`, `site_en/**`, `dist/combined*.html`, `dist/omni-lm-tutorial-vol{1,2,3}.pdf`, `dist/omni-lm-tutorial-en-vol{1,2,3}.pdf`, `dist/omni-lm-tutorial.pdf`, `dist/omni-lm-tutorial-en.pdf` | Derived build outputs | Never hand-edit; keep `combined*.html` untracked; commit all 8 release PDFs (6 three-volume editions + 2 compatible default volumes) with `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` |

### 1.3 Frequent Build & Verification Commands

Run all commands from the repository root using `.venv` (`pyproject.toml` core depends only on `numpy>=1.26` for Python `>=3.10`; the 5 publication packages live in `.[publish]`):

```bash
# 1. Run health check, micro-toy, workshop smoke checks, and full unit tests (86 suites / 893 tests + 4 workshops / 20 smoke tests)
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s tests -v

# 2. Generate figures, sync chapter anchors, and verify all 138 language bars
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py --check

# 3. Build bilingual static course sites (61 live HTML pages + 28 redirects = 89 HTML/site) and offline MathJax tagged three-volume A4 PDFs
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
# Local interactive release builds MUST use fault-isolated dual-process parallel execution (each commits independently via dist/.publication.lock; --fast is draft-only, never for releases)
# Note: scripts/build_pdf_both.py is restricted to stateless CI workflows (e.g., .github/workflows/candidate.yml) because single-side failure destroys the other edition's finished PDF in its shared staging dir.
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 4. Run bilingual style/prose linters, fact/SSOT/Audio Pack v2/bundle/SVG/audio/glossary gates, evidence checks, figure audits, publication gates, and portable CI
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/prose_lint_en.py --strict
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/site_data_bundle.py --check
.venv/bin/python scripts/apply_real_voice_fade.py --check
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/audit_audio_v2.py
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
