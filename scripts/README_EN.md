# Scripts: Figures, Static Course Sites, 9-Volume PDFs, and Six Wave-0 Guard Toolchain

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../README_EN.md)** · **[Full 44-Doc Overview](../chapters_en/00_overview.md)** · **[Pedagogical Code & Audio Index](../codes/chapters/README_EN.md)** · **[18-Volume PDF Manifest](../dist/PDF_MANIFEST.json)** · **[PDF Verifier & Downloader](download_pdfs.py)**

This directory hosts **77 top-level toolchain Python scripts** (excluding `__init__.py`) and **four helper subdirectories (`course_home/`, `course_home_en/`, `site_assets/`, and `svg_kit/`, plus `vendor/`)**. Its visual pipeline covers **2 × 169 numbered self-drawn PNGs** (seven Chinese plotters, [`quant_style.py`](quant_style.py), and [`make_figures_en.py`](make_figures_en.py)), **145 bilingual SVG pairs** (98 teaching/v3 native pairs + 47 native architecture pairs) plus **6 README architecture SVGs** ([`svg_kit/`](svg_kit/), [`make_svgs_en.py`](make_svgs_en.py), [`generate_readme_svgs.py`](generate_readme_svgs.py)), and compliance auditing for **87 primary-source paper figures** ([`audit_paper_figures.py`](audit_paper_figures.py)). It also provides the **bilingual offline static site builders and HTTP 206 server** ([`build_site.py`](build_site.py), [`build_site_en.py`](build_site_en.py), [`serve_site.py`](serve_site.py)) alongside the **nine-volume 18-PDF tagged PDF/UA-1 builders and S2/S3 Releases verifier** ([`build_pdf.py`](build_pdf.py), [`build_pdf_en.py`](build_pdf_en.py), [`build_pdf_both.py`](build_pdf_both.py), [`download_pdfs.py`](download_pdfs.py)).

Pure-NumPy algorithmic assets live under [`codes/kernels/`](../codes/kernels/README_EN.md) (40 standalone v3 kernels `g01`–`g40` + 6 fast extension packages totaling 164 new exercises) and [`codes/chapters/`](../codes/chapters/README_EN.md), which houses 23 compatible physical packages (58 `core/*.py` modules), 18 audio suites (112 WAVs), and 99 per-figure JSON reports. Companion hands-on suites include [`codes/omni_mini/`](../codes/omni_mini/README_EN.md) (6-station pipeline), [`codes/recipes/`](../codes/recipes/README_EN.md) (10 GPU/live-mic recipes), [`codes/toys/`](../codes/toys/README_EN.md) (18 `<120`-line micro-toys), and [`workshops/`](../workshops/README_EN.md) (5 workshops / 28 smoke tests: `6+5+5+6+6`). The core learning runtime in [`pyproject.toml`](../pyproject.toml) requires only `numpy>=1.26` (Python `>=3.10`); install `.[publish]` (matching [`requirements.txt`](../requirements.txt)) from the repository root to run full figure, site, and PDF builds.

<a id="course-entrypoints"></a>

## Course Entrypoints, Portable Intros, and Automated Publishing

Readers can browse the hosted [English Course Site](https://nanless.github.io/omni-language-model-tutorial/site_en/) or [Chinese Course Site](https://nanless.github.io/omni-language-model-tutorial/site/) organized by Volumes 0–8 and launch **14 active bilingual interactive browser tools** (6 Labs + 8 Sims, plus 4 fused redirect shells `sim02/14/18/19`, totaling 18 HTML files; see [`assets/readme/lab/README_EN.md`](../assets/readme/lab/README_EN.md)) alongside the four offline workbenches (`labs.html`, `architectures.html`, `ecosystem.html`, and `glossary.html`).

After cloning the repository locally, open [`site_en/index.html`](../site_en/index.html) or [`site/index.html`](../site/index.html) for completely offline reading (**101 live pages + 73 redirects = 174 HTML** per site). Equations render via [local MathJax](vendor/mathjax-3.2.2/README_EN.md). Both sites embed all **162 bundled WAVs** (18 real masters + 9 LibriVox clips + 112 chapter contrastive WAVs + 23 Audio Pack v2 teaching WAVs) and **120 real-world benchmark Opus clips** (20 shared-gain groups), rendering **416 `<audio>` players** per static site. All 18 tagged PDF/UA-1 volumes (9 ZH + 9 EN) are distributed via GitHub Releases, anchored by [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json) and fetched or verified via [`download_pdfs.py`](download_pdfs.py).

Pushes and pull requests targeting `main` run the [CI workflow](../.github/workflows/ci.yml) across `ubuntu-latest`, `macos-15`, and `windows-latest` via [`run_portable_ci.py`](run_portable_ci.py). The [GitHub Pages workflow](../.github/workflows/pages.yml) stages and hashes the release via [`stage_pages.py`](stage_pages.py) and [`release_record.py`](release_record.py); the opt-in [Candidate workflow](../.github/workflows/candidate.yml) reprints the nine-volume bilingual PDFs on `macos-15`.

Landing-page templates live in [`course_home/`](course_home/) and [`course_home_en/`](course_home_en/) (`index.html`, `home.css`, `home.js`, and `export_portable.py`, with standalone portable exports also shipping the 9-step `70%–150%` global content zoom capsule `- / 100% / +`, `Alt+-/=/0` shortcuts, pre-paint anti-FOUC `localStorage.omni_content_zoom` persistence, cross-tab `storage` synchronization, and automatic print reset). After modifying course-home assets or README SVGs, run from the repository root:

```bash
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py --check
.venv/bin/python scripts/build_site.py && .venv/bin/python scripts/build_site_en.py
```

`export_portable.py` emits single-file introductions at [`assets/readme/course-intro.html`](../assets/readme/course-intro.html) and [`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html), enforcing local link validity, zero autoplay, and zero stray CJK in English. Editing `course_home/` alone never invalidates PDF source digests.

## Categorized Script Inventory (77 Top-Level `.py` Files)

### 1. Single Source of Truth (SSOT), Wave-0 Guards, and Document Hygiene

| File | Role & Core Contracts | Flags / Outputs |
|---|---|---|
| [`book_manifest.json`](book_manifest.json) | Canonical manifest registering 44 core documents (`Vol.0`–`Vol.7`), 8 research handbooks (`Vol.8`), 14 active browser tools + 4 redirect shells, 18 micro-toys, 169 PNG figures, 21 denylisted arXiv IDs, and 6 retired acronyms | Read by all builders, linters, and release gates |
| [`manifest_utils.py`](manifest_utils.py) | Shared strict JSON loader (`strict_json_loads` rejecting duplicate keys and non-finite floats) plus `authored_*` and `is_v3_active` helpers | Imported by scripts |
| [`verify_arxiv_ids.py`](verify_arxiv_ids.py) | **Guard N-01**: two-tier arXiv verification gate blocking 24 denylisted IDs (21 manifest + 3 permanent historical misattributions) and requiring every cited ID to exist in `schema/arxiv_verified_allowlist.json` (898 verified IDs) | `--check`, `--json`, `--files`, `--verbose` |
| [`sync_counts_ssot.py`](sync_counts_ssot.py) | **Guard N-02**: recomputes unique-key asset counts from disk and guards `schema/counts_ssot.json`, `datasets_benchmarks_ssot.json` (269 active + `B46` tombstone), `exercise_registry_v3.json` (420 active + 82 archived), and the exact 21-file `reports/` lock | `--check`, `--write`, `--json` |
| [`audit_arithmetic_consistency.py`](audit_arithmetic_consistency.py) | **Guard N-03**: stdlib-only read-only arithmetic and count-closure consistency gate catching cross-file drift across manifests, tables, and prose | `--strict`, `--check`, `--json` |
| [`language_bars.py`](language_bars.py) | Synchronizes top `🌐` language-switch bars across all **220 bilingual Markdown documents** (110 pairs: root/nav/assets, 44 chapters, 38 exercise workbooks + `capstones` + indices, 8 handbooks, 4 ecosystem boards, 1 web extension) | Default writes; `--check` verifies read-only |
| [`chapter_anchors.py`](chapter_anchors.py) | Maintains GitHub-visible `<a name="sec-..."></a>` anchors before numbered headings across `chapters/` and `chapters_en/` | `--write` updates; `--check` verifies read-only |
| [`style_lint.py`](style_lint.py) | Read-only editorial, anti-hallucination, and anti-bloat linter: hard-fails on `>250 KB` bloat, TeX CJK punctuation, 21 denylisted arXiv IDs, 6 retired acronyms, 40-char SHAs, placeholders, `N1–N8` notation collisions, and extreme paragraph or citation walls; calibrated soft telemetry flags long paragraphs and nested parentheticals | `--strict`, `--en`, `--fail-on-soft`, `--verbose` |
| [`prose_lint_en.py`](prose_lint_en.py) | Native-English readability and hygiene linter enforcing standalone `Where ...` fragment checks by default (`--strict-fragments`) and flagging translationese | `--strict`, `--no-strict-fragments`, `--files` |
| [`sync_ssot_artifacts.py`](sync_ssot_artifacts.py) | Validates, renders, and exports bilingual SSOT artifacts (symbols, glossary, and [`docs/beginner_qa.json`](../docs/beginner_qa.json) Q&A dataset) | `--check`, `--render-symbols-md`, `--lang {zh,en}` |
| [`sync_glossary.py`](sync_glossary.py) | Synchronizes and verifies the bilingual glossary in [`docs/glossary.md`](../docs/glossary.md#english) against Appendix A | `--write`, `--check` |
| [`build_markdown_helpers.py`](build_markdown_helpers.py), [`shared_content_render.py`](shared_content_render.py) | Shared Markdown code/math/list shields, anchor strippers, and pure Web/PDF content renderers isolated from site-only navigation | Imported by builders and linters |
| [`omni_lab.py`](omni_lab.py) | Unified semantic CLI exposing **8 top-level subcommands** (`list / labs / run / audio / doctor / toy / check / workshop`) across all 44 chapters, 420 active CLI exercises, 18 micro-toys, 5 workshops (28 smoke tests), 6 Omni-Mini stations, and 14 active browser tools | `omni_lab.py <subcmd> ...` |

### 2. Numbered PNGs, 145 Bilingual SVG Pairs, and 87 Primary-Source Paper Figures

All **169 bilingual self-drawn PNG pairs** are generated deterministically by seven Chinese plotters plus [`make_figures_en.py`](make_figures_en.py), sharing [`quant_style.py`](quant_style.py) and embedding `SourceScript` / `SourceScriptDigest` metadata. The two quantitative scripts emit 99 per-figure JSON reports and two summary files inside the strictly locked 21-file [`reports/`](../reports/) directory:

| Script | Assigned Figures (Count) | Target Scope & Emitted Artifacts |
|---|---|---|
| [`make_quant_part1.py`](make_quant_part1.py) | `fig00`–`fig44` (excl. retired `fig05`, 44 quantitative figures) | Emits 44 JSON reports under `codes/chapters/ch00..ch08/reports/` + [`reports/quant_part1_data.json`](../reports/quant_part1_data.json) |
| [`make_quant_part2.py`](make_quant_part2.py) | `fig45`–`fig87` (`80b`/`82b`, excl. retired `fig57b`) + `fig155`–`fig164` (55 quantitative figures) | Emits 55 per-figure JSON reports + [`reports/quant_part2_data.json`](../reports/quant_part2_data.json) |
| [`concept_part1.py`](concept_part1.py)–[`concept_part5.py`](concept_part5.py) | `fig88`–`fig154` + `fig165`–`fig167` (70 concept/visual-proof diagrams, 256-color palette) | Emit `16 + 12 + 14 + 13 + 15 = 70` compact PNGs |

Companion visual helpers, SVG renderers, and paper-figure compliance gates:

| File | Role | Flags / Outputs |
|---|---|---|
| [`quant_style.py`](quant_style.py), [`asr_plot_data.py`](asr_plot_data.py), [`figure_dependencies.py`](figure_dependencies.py) | Shared typography/saver engine with provenance hashing; Open ASR fixed subset table; static AST dependency resolver | Imported by plotting and evidence scripts |
| [`make_figures_en.py`](make_figures_en.py) & [`figure_en_translations.json`](figure_en_translations.json) | In-process English figure pipeline rendering all 169 PNGs to `figures_en/`, embedding `TranslationTableDigest`, and checking zero CJK and text-box bounds; dictionary holds **`3,943` `exact` entries** plus 3 `figure_overrides` | `--check-layout`, `--strict-layout`, `--extract-missing` |
| [`audit_figure_layout.py`](audit_figure_layout.py) | Read-only bilingual layout auditor checking container overflow, tick crowding, clipped glyphs, legends, and A4 print font floor | `--lang both|zh|en`, `--fail-on-error`, `--strict-crowding` |
| [`audit_paper_figures.py`](audit_paper_figures.py) | **Guard N-04**: compliance, provenance, SHA-256, and print-DPI gate for all **87 third-party paper figures** (54 Tier-1 + 33 Tier-2 in `figures/papers/MANIFEST.json`) | `--strict`, `--check`, `--json` |
| [`generate_readme_svgs.py`](generate_readme_svgs.py) | Deterministic generator/verifier for the 6 README architecture SVGs (4 covers + 2 duplex timing schematics) with `prefers-reduced-motion` | Default builds; `--check` byte-exact verification |
| [`svg_kit/`](svg_kit/) (**27 `.py` files** incl. `__init__.py`, **21 `render_*.py`**) | Deterministically builds all **145 bilingual SVG pairs (290 SVGs)**: 6 base teaching scripts emit 45 teaching SVGs, 8 architecture scripts (`render_arch_01..08_*.py`) emit **47 native bilingual architecture pairs**, and 7 v3 volume scripts (`render_v3_vol{1..6,8}.py`) emit **53 native bilingual v3 pairs** (98 teaching + 47 architecture = 145 pairs); includes `build_all.py`, `layouts.py`, `arch_primitives.py`, `chrome_audit.py`, and `shape_overlap_audit.py` | `scripts/svg_kit/build_all.py [--check]`; `chrome_audit.py` and `shape_overlap_audit.py` run headless Chrome bounds/overlap checks |
| [`make_svgs_en.py`](make_svgs_en.py) & [`svg_en_translations.json`](svg_en_translations.json) | Translates and re-wraps the 45 base Chinese teaching SVGs via `1,994` `exact` entries, then verifies all **145 ZH/EN pairs** (incl. 47 native architecture + 53 v3 native SVGs) for 1:1 parity, zero CJK, and XML validity | Default builds; `--check`; `--chrome-audit` |

### 3. Static Course Sites, Dual Audio Suites, and 9-Volume 18-PDF Release Builders

| File | Role | Outputs / Verification Baseline |
|---|---|---|
| [`course_home/export_portable.py`](course_home/export_portable.py), [`course_home_en/export_portable.py`](course_home_en/export_portable.py) | Export standalone portable course introductions with link checks, autoplay ban, and English zero-CJK verification | [`assets/readme/course-intro.html`](../assets/readme/course-intro.html), [`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html) |
| [`build_site.py`](build_site.py), [`build_site_en.py`](build_site_en.py) | Build bilingual offline static sites: 44 chapters + 38 exercise workbooks + 8 handbooks + 4 ecosystem boards + 1 web extension + 6 top-level workbenches (`index/labs/architectures/glossary/ecosystem/capstones.html`), yielding **101 live pages + 73 redirects = 174 HTML** and **416 `<audio>` players** per site | [`site/`](../site/index.html), [`site_en/`](../site_en/index.html) |
| [`site_shell.py`](site_shell.py), [`site_data_bundle.py`](site_data_bundle.py), [`site_search.py`](site_search.py) | Shared frontend shell & `site_assets/` bundler: ships the 9-step (`70%–150%`) global content zoom capsule (`- / 100% / +`), `Alt+-/=/0` shortcuts, pre-paint anti-FOUC `localStorage.omni_content_zoom` persistence, cross-tab `storage` sync, print reset, and MathJax `fitWideDisplayMath` coordinate calibration; builds XSS-hardened data bundles (278 repos, 269 active corpora/benchmarks, 7 regulations, 27 API notices, 29 license gotchas, 59 architecture exhibits / 12 tracks, 14 active tools) and `\u003c`-escaped offline `search_index.js` | `site{,_en}/assets/*_data.js`, `site{,_en}/search_index.js`; `site_data_bundle.py --check` |
| [`legacy_redirects.py`](legacy_redirects.py), [`serve_site.py`](serve_site.py) | Generates and verifies **73 flat 1-hop legacy redirect pages** (`legacy_redirects.json`); zero-dependency local HTTP preview server with RFC 9110 `206 Partial Content` seeking and `403`/`416` guards | Redirect HTML under `site{,_en}/`; `serve_site.py --host 127.0.0.1 --port 8877` |
| [`build_audio_pack_v2.py`](build_audio_pack_v2.py), [`audit_audio_v2.py`](audit_audio_v2.py), [`audit_audio_real_bench.py`](audit_audio_real_bench.py) | Builds and audits Audio Pack v2 (23 dedicated teaching WAVs; **162 bundled WAVs** total); **Guard N-05** (`audit_audio_real_bench.py`) audits all **120 real-world benchmark Opus clips** (`assets/audio/real_bench/MANIFEST_REAL.json`, 20 shared-gain groups) and `audio_peaks_opus.json` | `--check`, `--json` |
| [`build_audio_peaks.py`](build_audio_peaks.py), [`apply_real_voice_fade.py`](apply_real_voice_fade.py) | Stdlib waveform peak extractor for Web Canvas scrubbing; deterministic 15 ms tail half-cosine fade and manifest sync for `real_voice` clips | `assets/audio/audio_peaks.json`, `assets/audio/real_bench/audio_peaks_opus.json` |
| [`build_pdf.py`](build_pdf.py), [`build_pdf_en.py`](build_pdf_en.py), [`build_pdf_both.py`](build_pdf_both.py), [`download_pdfs.py`](download_pdfs.py) | Build all **18 tagged PDF/UA-1 volumes** (`--volume vol0..vol8\|all`; local builds run isolated dual processes, `build_pdf_both.py` is restricted to stateless CI); **Guard N-06** (`download_pdfs.py`) validates [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json), checks `--verify-remote` HTTP HEAD, and downloads with SHA-256 verification | `2026-12-25` 18-volume baseline: **`3,829 pages / 178.03 MiB`** total; ZH 9 vols **`1,839 pages / 96.72 MiB`** (`Vol.0` 46, `Vol.1` 262, `Vol.2` 211, `Vol.3` 197, `Vol.4` 172, `Vol.5` 194, `Vol.6` 101, `Vol.7` 474, `Vol.8` 182); EN 9 vols **`1,990 pages / 81.31 MiB`** (`Vol.0` 48, `Vol.1` 269, `Vol.2` 223, `Vol.3` 214, `Vol.4` 184, `Vol.5` 208, `Vol.6` 114, `Vol.7` 537, `Vol.8` 193) |
| [`verify_pdf_math_preflight.py`](verify_pdf_math_preflight.py), [`pdf_input_identity.py`](pdf_input_identity.py), [`publication_inputs.py`](publication_inputs.py), [`pdf_optimize.py`](pdf_optimize.py), [`compare_pdf_editions.py`](compare_pdf_editions.py), [`pdf_wrap_audit.py`](pdf_wrap_audit.py) | Vendored MathJax 3.2.2 preflight; `/SourceDigest` and `/HTMLInputSHA256` identity binding; lossless `/ObjStm` + XObject compression preserving PDF/UA-1 tags; cross-host comparison; `<pre>` wrap-fragment audit | Read-only preflight and optimization helpers (`dist/combined*.html` gitignored) |
| [`stage_pages.py`](stage_pages.py), [`release_record.py`](release_record.py), [`evidence_search.py`](evidence_search.py), [`inline_layout.js`](inline_layout.js), [`pdf_math.js`](pdf_math.js) | GitHub Pages staging and immutable release manifest; offline primary-evidence search page; inline math wrap protection and offline MathJax/SRE 4.0.6 accessibility bindings ([`vendor/mathjax-3.2.2/`](vendor/mathjax-3.2.2/README_EN.md)) | `_pages/`, `release-record.json` |

### 4. Automated Quality Gates, v3 Non-Circular Checks, and Three-Profile Portable CI

| Script | Verification Scope | Key Flags / Hard Failure Conditions |
|---|---|---|
| [`run_portable_ci.py`](run_portable_ci.py) | **Single cross-platform CI entrypoint** supporting **three profiles** (`zh-dev` / `ci-headless` / `full-release`, plus `auto`), chaining all six zero-hallucination guards (`N-01`–`N-06`), 220 language bars, strict ZH/EN style and English prose lints, 145 SVG pairs, 14 active browser tools + 4 shells, 278-repo lockfile, 162 WAVs + 120 Opus clips, 95 unit-test suites (1,082 tests), and both publication gates | `--profile zh-dev\|ci-headless\|full-release\|auto`, `--pdf-mode release-manifest\|local`, `--fail-on-soft-style` |
| [`quality_check.py`](quality_check.py), [`quality_check_en.py`](quality_check_en.py) | **Bilingual release gates** (`--strict-deep-links` enabled by default): verify 44+44 chapters, 38+38 workbooks, 8+8 handbooks, 4+4 ecosystem boards, 1+1 extension page, 90 mutually exclusive equation prefix namespaces, Wave 10 paper-figure/Opus/namespace guards, 101 live + 73 redirect = 174 HTML pages, 416 `<audio>` players, and S2/S3 `release-manifest` 18-PDF contracts | `--pdf-mode release-manifest\|local`, `--no-strict-deep-links` |
| [`exercise_numeric_checks_v3.py`](exercise_numeric_checks_v3.py), [`exercise_transfer_checks_v3.py`](exercise_transfer_checks_v3.py) | **Independent non-circular v3 verification**: `exercise_numeric_checks_v3.py` validates all 164 `V3-EXX-YY` exercises (**926 numeric checks**); `exercise_transfer_checks_v3.py` sweeps non-default parameters across all **40 kernel groups (`G01`–`G40`, 155 probes)** | `--check`, `--id <ID>`, `--json` |
| [`check_exercise_catalog.py`](check_exercise_catalog.py), [`review_exercises.py`](review_exercises.py), [`exercise_numeric_checks.py`](exercise_numeric_checks.py), [`exercise_transfer_checks.py`](exercise_transfer_checks.py) | Audits all 420 active CLI exercises plus 82 archived compatible specs (502 registered specs / 506 numeric cases) against both editions' 38 workbooks, with numeric and transfer checks | `check_exercise_catalog.py --run`; `review_exercises.py --verify --transfer` |
| [`portable_figure_report_checks.py`](portable_figure_report_checks.py), [`figure_evidence.py`](figure_evidence.py) | Independent baseline verification of all 169 PNG pairs and 99 JSON reports covering source digests, translation digests, zero EN CJK, and domain assertions | Read-only checks (CI-gated) |
| [`review_evidence.py`](review_evidence.py), [`paper_readings.py`](paper_readings.py), [`relocate_evidence_lines.py`](relocate_evidence_lines.py), [`benchmark_evidence.py`](benchmark_evidence.py), [`review_benchmark_cells.py`](review_benchmark_cells.py) | Offline joins across 278 pinned upstream commits, passage-level paper notes, frozen benchmark ledgers, and digest-verified line relocation | `review_evidence.py --check`, `relocate_evidence_lines.py --check` |
| [`bilingual_triage.py`](bilingual_triage.py), [`review_bilingual.py`](review_bilingual.py), [`audit_fact_preservation.py`](audit_fact_preservation.py), [`verify_phase2_conservation.py`](verify_phase2_conservation.py) | Bilingual section/formula pairing triage, semantic fact and cutoff-date preservation, and historical structural conservation verifier | `--check`, `--verify` |
| [`audit_audio_inventory.py`](audit_audio_inventory.py), [`replay_duplex.py`](replay_duplex.py), [`learning_path.py`](learning_path.py), [`listening_panel.py`](listening_panel.py) | Generator-independent PCM16 audit for 139 core WAVs (+ 23 Audio Pack v2 = 162 WAVs), in-memory stereo duplex replay, and standalone study/blind-audition helpers | `replay_duplex.py --check reports/replay_duplex.json` |
| [`verify_site_browser.mjs`](verify_site_browser.mjs) | Zero-dependency headless Chrome CDP verifier (Node 22+): checks HTTP `206`/`416`/`403`, zero JS errors, zero horizontal overflow across viewports, SVG bounds/overlaps, and search modal | `node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site_en/index.html` |

The [`tests/`](../tests/) directory organizes **95 `test_*.py` suites (1,082 unit tests)** across four layers (alongside **5 workshops / 28 smoke tests: `6+5+5+6+6`** under [`workshops/`](../workshops/README_EN.md)):

| Test Layer | Suites | Representative Files & Scope |
|---|---:|---|
| Legacy chapter suites, 40 v3 kernels, Omni-Mini, recipes & 18 micro-toys | 30 | `test_codes_ch00..ch19.py`, `test_codes_appendices.py`, `test_toys_v2.py`, `test_kernels_g01_g08..g33_g40.py` (5 suites), `test_v3_exercises.py`, `test_omni_mini_and_ws05.py`, `test_recipes_dryrun.py` |
| Evidence, bilingual, exercise, audio & handbook revision suites | 37 | `test_revision_*.py`, `test_audio_pack_v2.py`, `test_audio_guide_freshness.py`, `test_exercise_pedagogy_cli.py`, `test_paper_readings.py`, `test_relocate_evidence_lines.py`, `test_benchmark_*.py`, `test_claim_evidence.py`, `test_exercise_numeric_checks.py`, `test_student_stubs.py`, `test_cli_runner.py`, `test_listening_panel.py`, `test_replay_duplex.py`, `test_learning_path.py`, and companions |
| Publication, site/PDF, v3 fact guards & adversarial quality-gate suites | 27 | `test_v3_fact_guards.py`, `test_build_site_and_pdf.py`, `test_publication_regressions.py`, `test_v2_search_and_ecosystem.py`, `test_v2_ssot_and_lint.py`, `test_phase1a..5_*regressions.py`, `test_edition_contracts.py`, `test_pdf_comparison.py`, `test_pdf_math_preflight.py`, `test_release_record.py`, `test_quality_gates_adversarial.py`, `test_pedagogical_guardrails.py`, `test_toolchain_and_manifest.py`, `test_style_lint_thresholds.py`, `test_quant_style.py`, and companions |
| Workspace skills, layout auditor & Pages staging guard | 1 | `test_skills_and_layout_guards.py` |

<a id="rebuild-and-check"></a>

## Copy-Paste Commands: Six Guards, Read-Only Checks, and Full Rebuild

### Read-Only Verification (Zero Disk Writes)

```bash
# Six Wave-0 zero-hallucination guards (N-01..N-06)
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict
.venv/bin/python scripts/audit_paper_figures.py --strict
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/download_pdfs.py --check-manifest

# Bars, anchors, SVGs, browser tools, 278-repo lockfile, v3 checks, and style lints
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/chapter_anchors.py --check
.venv/bin/python scripts/make_svgs_en.py --check
node assets/readme/lab/export-labs.mjs --check
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report
.venv/bin/python scripts/exercise_numeric_checks_v3.py --check
.venv/bin/python scripts/exercise_transfer_checks_v3.py --check
.venv/bin/python scripts/style_lint.py --strict chapters codes/chapters/ch00/research
.venv/bin/python scripts/style_lint.py --strict --en chapters_en codes/chapters/ch00/research_en
.venv/bin/python scripts/prose_lint_en.py --strict

# Three-profile portable CI and S2/S3 release-manifest publication gates
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/run_portable_ci.py --profile full-release
.venv/bin/python scripts/quality_check.py --pdf-mode release-manifest
.venv/bin/python scripts/quality_check_en.py --pdf-mode release-manifest
.venv/bin/python scripts/download_pdfs.py --verify-remote --lang both
```

### Full Deterministic Regeneration Sequence

```bash
# 1. Regenerate 169 PNG pairs (with 99 JSON reports), 145 bilingual SVG pairs, and 6 README SVGs
.venv/bin/python scripts/make_quant_part1.py && .venv/bin/python scripts/make_quant_part2.py
.venv/bin/python scripts/concept_part1.py && .venv/bin/python scripts/concept_part2.py
.venv/bin/python scripts/concept_part3.py && .venv/bin/python scripts/concept_part4.py && .venv/bin/python scripts/concept_part5.py
.venv/bin/python scripts/make_figures_en.py --strict-layout
.venv/bin/python scripts/svg_kit/build_all.py && .venv/bin/python scripts/make_svgs_en.py
.venv/bin/python scripts/generate_readme_svgs.py

# 2. Synchronize glossary, anchors, 220 language bars, and counts SSOT
.venv/bin/python scripts/sync_glossary.py --write
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py
.venv/bin/python scripts/sync_counts_ssot.py --check

# 3. Build offline static sites (101 live + 73 redirects = 174 HTML each) and 18 PDF/UA-1 volumes
.venv/bin/python scripts/build_site.py && .venv/bin/python scripts/build_site_en.py
.venv/bin/python scripts/course_home/export_portable.py && .venv/bin/python scripts/course_home_en/export_portable.py
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 4. Run full portable CI, all 95 unit-test suites, and 5-workshop 28-smoke verification
.venv/bin/python scripts/run_portable_ci.py --profile full-release
.venv/bin/python scripts/omni_lab.py workshop smoke
```

> **Windows PowerShell Note**: Set `$env:PYTHONUTF8 = "1"` first to preserve UTF-8 byte parity, and replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

## Publication and Typesetting Acceptance Notes

- **Nine-Volume S2/S3 Distribution and Intermediates**: All 18 tagged PDF/UA-1 volumes (`Vol.0`–`Vol.8`, 9 ZH + 9 EN, totaling `3,829 pages / 178.03 MiB`) ship through GitHub Releases, with byte counts, page counts, SHA-256 digests, and `/SourceDigest` anchored in [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json). `dist/combined*.html` and `dist/.publication.lock` are gitignored intermediates. Reserve `--fast` strictly for draft previews and never pass it for release builds.
- **Anti-Shrink Scale Gate and `<pre>` Wrapping**: Body prose renders at `16 px` (Chinese) and `15.5 px` (English) with local `MathJax_Math-Regular.woff` calibrating TeX `ex` metrics; release gates fail if `pypdf` detects a text transformation scale below `0.74`. Overwide `<pre>` blocks auto-shrink down to `9 px` before applying `pre-wrap`, audited for zero stray fragments by `pdf_wrap_audit.py`.
- **Offline Formulas and Accessibility**: All PDF equations render as offline MathJax 3.2.2 SVG paths with non-empty SRE 4.0.6 English `ActualText` inside `/StructTreeRoot`. Any Chinese label inside TeX must be registered in `englishLabels` in [`pdf_math.js`](pdf_math.js), or printing halts.
- **Synchronized Rebuild Discipline**: Editing [`figure_en_translations.json`](figure_en_translations.json) requires a full `make_figures_en.py` run to refresh `TranslationTableDigest` across all 169 English PNGs. Editing any chapter, workbook, or handbook requires rebuilding the static site and refreshing the affected volume PDFs and manifest.
