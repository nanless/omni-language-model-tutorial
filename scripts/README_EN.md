# Scripts: Figure Generation, Course Website, and Combined Monograph PDF Build Toolchain

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../README_EN.md)** · **[Full Curriculum Overview](../chapters_en/00_overview.md)** · **[Pedagogical Code & Audio Index](../codes/chapters/README_EN.md)** · **[English Monograph PDF](../dist/omni-lm-tutorial-en.pdf)**

This directory hosts **70 top-level toolchain Python scripts** (excluding `__init__.py`), accompanied by **four helper subdirectories (`course_home/`, `course_home_en/`, `site_assets/`, and `svg_kit/`, plus `vendor/`)**. Its visual pipeline covers the **2 × 169 figure builders** (seven deterministic Chinese plotting scripts, quantitative [`quant_style.py`](quant_style.py) typography helpers, and [`make_figures_en.py`](make_figures_en.py)), **92 bilingual SVG pairs** (45 pedagogical teaching SVGs + 47 native bilingual architecture SVGs `svg_arch_*.svg`, via [`svg_kit/`](svg_kit/) and [`make_svgs_en.py`](make_svgs_en.py)), and the **six hero/schematic SVG generator** ([`generate_readme_svgs.py`](generate_readme_svgs.py)).

It also houses the **bilingual offline static site builders and HTTP 206 preview server** ([`build_site.py`](build_site.py), [`build_site_en.py`](build_site_en.py), [`serve_site.py`](serve_site.py)), **tagged A4 PDF builders** ([`build_pdf.py`](build_pdf.py), [`build_pdf_en.py`](build_pdf_en.py), [`build_pdf_both.py`](build_pdf_both.py)), Audio Pack v2 build/audit tools, standalone workbook extraction, English prose linting, the 8-subcommand semantic CLI router ([`omni_lab.py`](omni_lab.py)), and automated CI gates.

Pure-NumPy algorithmic kernels live under [`codes/chapters/`](../codes/chapters/README_EN.md), spanning 36 logical kernels across 58 `core/*.py` modules, 23 unified `cli_runner.py` suites, 338 runnable CLI exercises (plus 12 standalone `CAP-XX` system-design capstones counted separately), 18 deterministic audio suites (112 WAV clips), and 99 per-figure reports, paired with [`codes/toys/`](../codes/toys/README_EN.md) (14 `<120`-line micro-toys `toy01..14`) and [`workshops/`](../workshops/README_EN.md) (4 workshops / 20 smoke tests: `6+3+5+6`). In [`pyproject.toml`](../pyproject.toml), the core learning runtime depends only on `numpy>=1.26` (Python `>=3.10`); install `.[publish]` (5 publication packages, matching [`requirements.txt`](../requirements.txt)) to run figure, site, and PDF builds from the **repository root**.

<a id="course-entrypoints"></a>

## Course Entrypoints, Portable Intros, and Automated Publishing

Readers can browse the hosted [English Course Site](https://nanless.github.io/omni-language-model-tutorial/site_en/) or [Chinese Course Site](https://nanless.github.io/omni-language-model-tutorial/site/) by study track and launch all 17 zero-install bilingual interactive browser tools (6 Labs + 11 Sims; see [`assets/readme/lab/README_EN.md`](../assets/readme/lab/README_EN.md)) alongside the four offline workbenches (`labs.html`, `architectures.html`, `ecosystem.html`, and `glossary.html`).

After cloning the repository locally, open [`site_en/index.html`](../site_en/index.html) or [`site/index.html`](../site/index.html) for completely offline reading (**62 live pages + 28 redirects = 90 HTML** per site). The sites use [local MathJax](vendor/mathjax-3.2.2/README_EN.md) and all **162 bundled WAV files** in the repository: 18 real audio masters, 9 standalone LibriVox excerpts, 112 chapter contrastive WAVs, and 23 dedicated Audio Pack v2 teaching WAVs (**315 `<audio>` players** per static site: 12 homepage + 269 chapters & appendices + 6 handbooks + 5 workbooks + 23 labs hub). The PDF volumes link to audio online.

Pushes and pull requests targeting `main` run the [CI workflow](../.github/workflows/ci.yml) across `ubuntu-latest`, `macos-15`, and `windows-latest` via [`run_portable_ci.py`](run_portable_ci.py). The [GitHub Pages workflow](../.github/workflows/pages.yml) re-runs the bilingual publication gates and portable-intro checks before staging via [`stage_pages.py`](stage_pages.py) and [`release_record.py`](release_record.py); the opt-in [Candidate workflow](../.github/workflows/candidate.yml) reprints both tagged PDFs on `macos-15`.

Landing-page templates, CSS, and interactive scripts live in [`course_home/`](course_home/) and [`course_home_en/`](course_home_en/) (`index.html`, `home.css`, `home.js`, and `export_portable.py`). After modifying course-home assets or README diagrams, run from the repository root:

```bash
.venv/bin/python scripts/generate_readme_svgs.py
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/course_home/export_portable.py
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py
.venv/bin/python scripts/course_home_en/export_portable.py --check
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
```

`export_portable.py` emits single-file portable introductions at [`assets/readme/course-intro.html`](../assets/readme/course-intro.html) and [`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html). It validates local relative links and bans media autoplay, while the English exporter also enforces zero stray CJK characters; editing `course_home/` alone does not alter the PDFs.

## Categorized Script Inventory

### 1. Single Source of Truth (SSOT) and Document Hygiene

| File | Role & Core Contracts | Flags / Output |
|---|---|---|
| [`book_manifest.json`](book_manifest.json) | Canonical book manifest registering 26 core documents, 8 research handbooks (incl. `HB-07`), 17 interactive browser tools (6 Labs + 11 Sims), 169 numbered figures, 21 denylisted arXiv IDs, 6 retired acronyms, 250 KB chapter cap, and 50 MiB PDF limit | Read by all builders, linters, and release gates |
| [`manifest_utils.py`](manifest_utils.py) | Shared strict JSON loader (`strict_json_loads`) rejecting duplicate keys and non-finite floats, plus `authored_*` helpers | Imported by scripts; no standalone artifact |
| [`language_bars.py`](language_bars.py) | Synchronizes top `🌐` language-switch bars across all **140 bilingual Markdown documents** (70 pairs: 12 root/index/asset pairs + 26 chapters + 8 research handbooks + 24 exercise workbooks/indices) | Default writes; `--check` verifies read-only |
| [`chapter_anchors.py`](chapter_anchors.py) | Synchronizes GitHub-visible `<a name="sec-..."></a>` anchors immediately before numbered headings across `chapters/` and `chapters_en/` | `--write` updates; `--check` verifies read-only |
| [`style_lint.py`](style_lint.py) | Read-only editorial, anti-hallucination, and anti-bloat linter (decoupled hard gates vs soft telemetry): hard-fails on `>250 KB` bloat, TeX CJK punctuation, 21 denylisted arXiv IDs, 6 retired acronyms, 40-char SHAs, placeholders, harness leaks, Appendix A `N1/N5/N6/N7/N8` notation collisions, and extreme paragraph or citation-dump walls (`>1200` ZH chars, `>360` EN words, `>=8` arXiv IDs/para); calibrated soft telemetry (non-blocking under `--strict`) flags long paragraphs (`>580` ZH chars, `>175` EN words, `>110` EN words/sent.), long or nested parentheticals (`>120` chars), jump/alarmist/slang cues, and moderate survey walls | `--strict`, `--en`, `--verbose`, `--fail-on-soft`, `--max-soft-warnings`, `--max-zh-chars`, `--max-en-words`, `--max-paren-chars`; accepts explicit files or directories |
| [`prose_lint_en.py`](prose_lint_en.py) | Native-English prose readability and hygiene linter for English chapters and guides, enforcing standalone `Where ...` fragment checks by default (`--strict-fragments`, `default=True`) | `--strict`, `--no-strict-fragments` (audit-only), `--files <path...>` |
| [`sync_ssot_artifacts.py`](sync_ssot_artifacts.py) | Validates, renders, and exports Edition 2.0 bilingual SSOT artifacts (symbols, glossary, and the 96-question [`docs/beginner_qa.json`](../docs/beginner_qa.json) dataset) | `--check`, `--render-symbols-md`, `--lang {zh,en}`, `--export-dir <dir>`, `--root <path>` |
| [`extract_exercises_v2.py`](extract_exercises_v2.py) | One-shot Chinese workbook extractor (non-idempotent): extracts exercises from unsplit Chinese chapters into `exercises/` (23 books, 332 exercises; 6 more in Appendix C, totaling 338). Do not re-run on an already-split repository, or it will overwrite the manifest and `exercises/README.md`; bilingual validation is handled by `check_exercise_catalog.py` and `quality_check{,_en}.py` | No CLI flags (one-shot migration only; do not re-run after split) |
| [`build_markdown_helpers.py`](build_markdown_helpers.py) | Shared Markdown code-fence, math, and ordered-list indentation boundary shield (prevents `<ol start="2">` splits on 3-space continuations), heading anchor stripper, and TeX CJK punctuation checker | Imported by builders and linters |
| [`shared_content_render.py`](shared_content_render.py) | Pure Markdown, disclosure, equation-anchor, and figure-reference renderers shared by Web and PDF builds, isolated from site-only navigation so site edits never invalidate PDF digests | Imported by `build_site.py` and `build_pdf.py` |
| [`omni_lab.py`](omni_lab.py) | Unified semantic CLI router exposing **8 subcommands** (`list`, `labs`, `run`, `audio`, `doctor`, `toy`, `check`, `workshop`) for all 26 chapters, 14 micro-toys (`toy01..14`), 4 workshops, and 17 browser tools via `book_manifest.json` (`code_pkg`) | `omni_lab.py list|labs|run|audio|doctor|toy|check|workshop` |
| [`sync_glossary.py`](sync_glossary.py) | Synchronizes and validates the 151-term bilingual table, `## English` section in [`docs/glossary.md`](../docs/glossary.md#english), and Appendix A `§21.3` parity | `--write` updates; `--check` verifies read-only |

### 2. Numbered Figures, Architecture SVGs, and English Figure Pipeline

All **169 numbered figures** are generated deterministically by seven self-contained plotting scripts sharing a unified 6-color academic palette, fixed random seeds, and embedded `SourceScript` / `SourceScriptDigest` metadata.

The two quantitative scripts (`make_quant_part1.py` and `make_quant_part2.py`) share [`quant_style.py`](quant_style.py) typography helpers and emit **99 per-figure JSON reports** (plus two summary bundles) as 160 DPI opaque RGB or indexed PNGs, while the five concept scripts apply 256-color adaptive quantization:

| Script | Assigned Figures (Count) | Target Chapters | Generated Outputs |
|---|---|---|---|
| [`make_quant_part1.py`](make_quant_part1.py) | `fig00`–`fig44` (excl. retired `fig05`, 44 quantitative figures) | Overview, Ch. 0–8 | `figures/fig00`–`fig44_*.png` + 44 JSON reports under `codes/chapters/ch00`–`ch08/reports/` + [`reports/quant_part1_data.json`](../reports/quant_part1_data.json) |
| [`make_quant_part2.py`](make_quant_part2.py) | `fig45`–`fig87` (`fig80b`/`fig82b`, excl. retired `fig57b`) + `fig155`–`fig164` (55 quantitative figures) | Ch. 3/4/7/9–20, Appendices A–C | `figures/fig45`–`fig87_*.png` & `fig155`–`fig164_*.png` + 55 JSON reports under `codes/chapters/ch{03,05,07,09..19,appendix_a..c}/reports/` + [`reports/quant_part2_data.json`](../reports/quant_part2_data.json) |
| [`concept_part1.py`](concept_part1.py) | `fig88`–`fig103` (16 concept/visual-proof diagrams) | Ch. 0–3, 5–6 | `figures/fig88`–`fig103_*.png` (256-color quantized) |
| [`concept_part2.py`](concept_part2.py) | `fig104`–`fig115` (12 concept/visual-proof diagrams) | Ch. 4–5, 7–8 | `figures/fig104`–`fig115_*.png` (256-color quantized) |
| [`concept_part3.py`](concept_part3.py) | `fig116`–`fig129` (14 concept/visual-proof diagrams) | Ch. 9–16 | `figures/fig116`–`fig129_*.png` (256-color quantized) |
| [`concept_part4.py`](concept_part4.py) | `fig130`–`fig142` (13 concept/visual-proof diagrams) | Ch. 17–20, Appendices A–C | `figures/fig130`–`fig142_*.png` (256-color quantized) |
| [`concept_part5.py`](concept_part5.py) | `fig143`–`fig154` + `fig165`–`fig167` (15 beginner concept diagrams) | Overview, Quickstart & Ch. 0–17 intuition bridges | `figures/fig143`–`fig154_*.png` & `fig165`–`fig167_*.png` (256-color quantized) |

Together with those two quantitative summaries, [`reports/`](../reports/) contains 21 files in total: 13 core release-evidence ledgers and snapshots indexed in [`docs/README.md`](../docs/README.md), plus 8 chapter-mapping and structural-conservation baseline JSONs consumed by `verify_phase2_conservation.py` and the portable CI gate. **Eleven** additional modules, translation tables, and SVG tools complete the visual pipeline:

| File | Role | Flags / Outputs |
|---|---|---|
| [`quant_style.py`](quant_style.py) | Shared quantitative figure styling & saver: takeaway suptitles, color-coded dual axes, `better_corner` badges, minimum-font guards, and compact 160 DPI opaque RGB or indexed PNG output | Imported by `make_quant_part1.py`, `make_quant_part2.py`, `make_figures_en.py`, `audit_figure_layout.py`, `figure_evidence.py`, and `portable_figure_report_checks.py` |
| [`asr_plot_data.py`](asr_plot_data.py) | Fixed six-model Open ASR Table 3 data subset shared by `fig26` and `fig67` | Imported by `make_quant_part1.py`, `make_quant_part2.py`, and `portable_figure_report_checks.py` |
| [`figure_dependencies.py`](figure_dependencies.py) | Static AST resolver discovering local Python inputs of per-chart plotting functions without importing them | Used by [`make_quant_part2.py`](make_quant_part2.py) and [`portable_figure_report_checks.py`](portable_figure_report_checks.py) |
| [`make_figures_en.py`](make_figures_en.py) | Non-destructive English figure pipeline: runs all seven plotting scripts in-process, redirects PNGs to `figures_en/`, isolates report writes to a temp dir, enforces zero CJK/fullwidth characters, and checks text-box overflow | Optional script subset; `--check-layout`, `--strict-layout`, `--extract-missing` |
| [`figure_en_translations.json`](figure_en_translations.json) | Translation dictionary for all 169 English figures (`3,820` `exact` entries + `18` `figure_overrides` across 3 figures); its digest is embedded into every English PNG as `TranslationTableDigest` | Re-run full `make_figures_en.py` after any edit |
| [`audit_figure_layout.py`](audit_figure_layout.py) | Read-only bilingual (ZH + EN) figure layout and typography auditor checking `FancyBboxPatch`/`Rectangle`/`Ellipse`/`Circle` and centered bar-label 2D/chord overflow, same-axis tick overlap and crowding (`--strict-crowding`), axes-clipped glyphs, legends, A4 print font-size floor, and font warnings in a temp dir | `--lang both|zh|en`, `--only`, `--fail-on-error`, `--strict-crowding`, optional `--strict-font-floor` |
| [`generate_readme_svgs.py`](generate_readme_svgs.py) | Deterministic generator and verifier for the six README architecture SVGs (4 animated/static covers + 2 duplex timing schematics) with `prefers-reduced-motion` support | Default builds; `--check` verifies byte-exact identity |
| [`svg_kit/`](svg_kit/) (14 render scripts + [`layouts.py`](svg_kit/layouts.py) + [`arch_primitives.py`](svg_kit/arch_primitives.py) + [`build_all.py`](svg_kit/build_all.py) + [`chrome_audit.py`](svg_kit/chrome_audit.py)) | Deterministically renders all **92 bilingual SVG pairs** under `figures/svg/` and `figures_en/svg/`: 6 teaching renderers emit **45** Chinese chapter teaching SVGs ([`render_mvp_svgs.py`](svg_kit/render_mvp_svgs.py) [8], [`render_pedagogy_svgs.py`](svg_kit/render_pedagogy_svgs.py) [8], [`render_wave2_svgs.py`](svg_kit/render_wave2_svgs.py) [8], [`render_wave3_svgs.py`](svg_kit/render_wave3_svgs.py) [6], [`render_wave4_svgs.py`](svg_kit/render_wave4_svgs.py) [9], [`render_wave5_svgs.py`](svg_kit/render_wave5_svgs.py) [6]), while 8 architecture renderers (`render_arch_01..08_*.py`) emit **47** native bilingual architecture SVG pairs (`svg_arch_*.svg`) | Run `scripts/svg_kit/build_all.py` (or `--check`) from repo root; `chrome_audit.py` audits bounds in headless Chrome |
| [`svg_kit/shape_overlap_audit.py`](svg_kit/shape_overlap_audit.py) | Read-only headless-Chrome audit: intersects the rendered bounding box of every non-empty `<text>` with the other non-container `<rect>/<circle>/<ellipse>` shapes in the same SVG, skipping full-canvas backgrounds, cards/pills that fully contain the text, and hairlines; reports any overlap above `--threshold` (default `0.10`) and flags shapes painted above the text (`covers`). Complements `chrome_audit.py`, which only detects text-vs-text collisions | `.venv/bin/python scripts/svg_kit/shape_overlap_audit.py figures/svg` (use `figures_en/svg` for English; optional `--only`, `--threshold`); read-only, intended for manual review, writes no files |
| [`make_svgs_en.py`](make_svgs_en.py) | Deterministically translates and re-wraps all **45** Chinese chapter teaching SVGs from `figures/svg/` into `figures_en/svg/` using [`svg_en_translations.json`](svg_en_translations.json), and verifies all **92** ZH/EN pairs (incl. 47 native architecture SVGs) for 1:1 parity, zero CJK, and strict XML validity | Default builds; `--check` idempotency; `--chrome-audit` headless Chrome bounds check |
| [`svg_en_translations.json`](svg_en_translations.json) | Translation and re-wrap dictionary for chapter teaching SVGs (`1,994` `exact` entries, `7` `svg_overrides`, `7` `style_overrides`) | Re-run `make_svgs_en.py` and `--check` after any edit |

### 3. Course Home, Static Site, and Tagged PDF Builders

| File | Role | Outputs |
|---|---|---|
| [`course_home/export_portable.py`](course_home/export_portable.py), [`course_home_en/export_portable.py`](course_home_en/export_portable.py) | Export `course_home{,_en}/` (`index.html`, `home.css`, `home.js`) into standalone HTML intros with link validation and autoplay ban | [`assets/readme/course-intro.html`](../assets/readme/course-intro.html), [`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html) |
| [`build_site.py`](build_site.py) | Builds the Chinese offline static site: 26 core documents + 8 handbooks + 23 exercise workbooks + `index.html` / `labs.html` / `architectures.html` / `glossary.html` / `ecosystem.html` (**62 live pages + 28 redirects = 90 HTML**), embedding four workbenches (incl. the 59-exhibit / 12-track Architecture Gallery and 6-Tab Ecosystem Dashboard), 96-question search, 315 `<audio>` players, and local MathJax SVG | [`site/`](../site/index.html) (62 live pages + 28 redirects) |
| [`build_site_en.py`](build_site_en.py) | Builds the English offline static site: 26 English documents + 8 English handbooks + 23 English exercise workbooks + `index.html` / `labs.html` / `architectures.html` / `glossary.html` / `ecosystem.html` (**62 live pages + 28 redirects = 90 HTML**), linking `../figures_en/`, 315 `<audio>` players, and local MathJax SVG | [`site_en/`](../site_en/index.html) (62 live pages + 28 redirects) |
| [`site_shell.py`](site_shell.py) | Shared frontend shell and asset bundler copying `site_assets/` (`site.css`, `site.js`, `highlight.js`, `architectures_app.js`, etc.) and rendering navigation bars (5 left-nav entries + 4 right-topbar controls) and page tools | `site{,_en}/assets/` |
| [`site_data_bundle.py`](site_data_bundle.py) | Compiles XSS-hardened offline data bundles for the 151-term glossary, 268-repo lockfile, 88 D2 extended models (`extended_catalog`), 7 global audio AI regulations (`regulations`), 28 API lifecycle notices, 29 license gotchas, 7 SOTA matrices, 6-Tab ecosystem dashboard, 96-question Q&A dataset, 17 browser tools, and `schema/architectures_ssot.json` (59 exhibits / 12 tracks; supports `--check`) | `site{,_en}/assets/{glossary,ecosystem,labs,architectures}_data.js` |
| [`legacy_redirects.py`](legacy_redirects.py) | Generates and verifies all 28 legacy chapter HTML redirect pages and cross-file fragment maps from `legacy_redirects.json` | Legacy redirect HTML under `site{,_en}/` |
| [`serve_site.py`](serve_site.py) | Zero-dependency local HTTP static file server with RFC 9110 `Range` `206 Partial Content` audio seeking, path allowlist, and `403`/`416` guards | `serve_site.py --host 127.0.0.1 --port 8877` |
| [`build_audio_pack_v2.py`](build_audio_pack_v2.py), [`audit_audio_v2.py`](audit_audio_v2.py) | Deterministic builder and read-only acoustic/provenance gate for Audio Pack v2 (23 dedicated teaching WAVs in `assets/audio/v2/`; `MANIFEST_V2.json` indexes 37 clips incl. 14 reused real masters; 162 bundled WAVs total) | `assets/audio/v2/`, `MANIFEST_V2.json`; `build_audio_pack_v2.py --check` and `audit_audio_v2.py [--manifest <path>] [--json]` |
| [`build_audio_peaks.py`](build_audio_peaks.py), [`apply_real_voice_fade.py`](apply_real_voice_fade.py) | Stdlib-only 160-bin waveform peak extractor for Web Canvas scrubbing; deterministic 15 ms tail half-cosine fade and `MANIFEST.json` sync for `real_voice` clips | `assets/audio/audio_peaks.json` (`89.8 KiB` / 162 clips), `assets/audio/real_voice/MANIFEST.json` |
| [`site_search.py`](site_search.py) | Deterministic offline full-text search builder and XSS/digest verifier indexing all 26 chapters, 8 handbooks, 23 exercise workbooks, 151 bilingual glossary terms, 96 beginner Q&A entries, 338 CLI exercises (+ 12 standalone `CAP-XX` capstones), and 17 interactive browser tools into `\u003c`-escaped `search_index.js` plus pure-DOM `site_search.js`, verified by `quality_check{,_en}.py` | `site{,_en}/search_index.js`, `site{,_en}/site_search.js` |
| [`build_pdf.py`](build_pdf.py), [`build_pdf_en.py`](build_pdf_en.py), [`build_pdf_both.py`](build_pdf_both.py) | Build bilingual tagged three-volume A4 PDFs (supporting `--volume vol1_core\|vol2_frontiers_handbooks\|vol3_workbook_reference\|all\|legacy` plus compatible default volumes; 8 PDFs committed in `dist/`; local builds use isolated dual-process parallel runs, while `build_pdf_both.py` is restricted to stateless CI) | `dist/combined*.html` (gitignored), `dist/omni-lm-tutorial-vol{1,2,3}.pdf`, `dist/omni-lm-tutorial-en-vol{1,2,3}.pdf`, [`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf), [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf) |
| [`verify_pdf_math_preflight.py`](verify_pdf_math_preflight.py) | Read-only TeX syntax and vendored MathJax 3.2.2 preflight checker catching double sub/superscripts, unregistered CJK math labels, and `<merror>` nodes before Chrome printing | Read-only preflight report (zero writes to `dist/`) |
| [`pdf_input_identity.py`](pdf_input_identity.py), [`publication_inputs.py`](publication_inputs.py) | Collect shared web/print input dependencies; verify canonical HTML and source digests around printing, embedding `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` | Imported by site, PDF builders, and gates |
| [`pdf_optimize.py`](pdf_optimize.py) | Lossless PDF compression: `/Indexed` 8-bit palette recompression, PNG Up predictor, MathJax SVG glyph Form XObject deduplication, and ISO 32000-1 `/ObjStm` streams while preserving `/Formula`, `/ActualText`, `/LBody`, and XMP PDF/UA-1 tags | Committed `2026-12-25` three-volume baseline: ZH `1,002` pages / `48.61 MiB` (Vol. I `449`, Vol. II `244`, Vol. III `309`); EN `1,056` pages / `41.23 MiB` (Vol. I `481`, Vol. II `256`, Vol. III `319`). See the [PDF reading checklist](../docs/pdf-reading-check-en.md) for full digests. |
| [`compare_pdf_editions.py`](compare_pdf_editions.py) | Compares two builds of a single edition, separating raw byte differences from reading-level checks for cross-host reprints | Comparison summary report |
| [`pdf_wrap_audit.py`](pdf_wrap_audit.py) | Read-only detector for `<pre>` lines that the browser wrapped in compiled PDFs: the fingerprint is a stray fragment made only of rule characters (`=`, `-`, `─`, …) directly under a full-width rule; lists every suspicious page so it can be rendered to PNG and inspected | `0` hits across the current six volumes; run it together with the rendered-image check before release; not wired into the `quality_check` gate |
| [`stage_pages.py`](stage_pages.py), [`release_record.py`](release_record.py) | Stage the offline GitHub Pages bundle with relative-link validation and create/verify an immutable manifest of the staged release | `_pages/` bundle, `release-record.json` |
| [`evidence_search.py`](evidence_search.py) (with [`evidence_search.html`](evidence_search.html)) | Renders a self-contained offline search page for scoped primary-source readings, bundled into `_pages/` by `stage_pages.py` (not emitted into `site/` or `site_en/` by `build_site*.py`) | Bundled into `_pages/` by `stage_pages.py` |
| [`inline_layout.js`](inline_layout.js), [`pdf_math.js`](pdf_math.js) | Shared inline-math/exercise-ID wrap protection; PDF TeX digest binding, MathML-to-SRE structural speech check, and Chinese label translation | Embedded in HTML and hashed into source digests |
| [`vendor/mathjax-3.2.2/`](vendor/mathjax-3.2.2/README_EN.md) | Vendored Apache-2.0 MathJax 3.2.2 SVG, WOFF metric font, and SRE 4.0.6 English rules for offline equation typesetting and accessibility | Loaded locally by site and PDF builders with SHA-256 verification |

### 4. Automated Quality Gates and Cross-Platform Portable CI

| Script | Verification Scope | Hard Failure Conditions |
|---|---|---|
| [`portable_figure_report_checks.py`](portable_figure_report_checks.py) | Independent hardcoded-baseline verifier for all 169 ZH PNGs, 169 EN PNGs, and 99 JSON reports (`729` numeric schema paths, `54` domain oracles, and `2,930` SHA-256 digests) | Stale PNG provenance or translation digests, EN CJK leaks, concept palette `> 256` colors, duplicate JSON keys/non-finite floats, or oracle drift |
| [`fetch_upstreams.py`](../codes/chapters/ch00/upstream/fetch_upstreams.py) (`--verify --report`) | Offline verifier for `SOURCES.lock.json` covering 268 upstream repos (9 categories, 5 tiers incl. `strong_copyleft`; 201 default + 67 opt-in), 268/268 pinned 40-hex SHAs, four-layer license fields, and any local `_downloads/` checkouts | Malformed lockfile JSON, repo or pinned-SHA count below baseline, missing license fields, or checkout SHA drift |
| [`export-labs.mjs`](../assets/readme/lab/export-labs.mjs) (`node ... --check`) & [`check-labs-browser.mjs`](../assets/readme/lab/check-labs-browser.mjs) | Zero-dependency Node contract verifier covering all 17 interactive browser tools (6 Labs + 11 Sims: offline policy, 17-tool switcher, `?lang=en` zero CJK, plus deterministic math/WAV invariants on the 6 full labs); `check-labs-browser.mjs` adds Node 22+ headless Chrome live 390/1366 rendering verification | External CDN URLs, autoplay attributes, missing volume notices, numerical/WAV mismatches, stray CJK in English DOM/Canvas, or headless render failures |
| [`quality_check.py`](quality_check.py) | Chinese and core release gate (`--strict-deep-links` enabled by default; pass `--no-strict-deep-links` for diagnostics): 26 chapters + 8 handbooks + 23 exercise workbooks, monotonic `\tag{c-k[a]}` tags (`441` unique IDs / `444` body formula `\tag`s, incl. alphanumeric sub-tags `#eq-c-ka`), relative links & deep links, 169 ZH figs + 99 reports, 92 bilingual SVG pairs, 17 interactive browser tools (9 audio-enabled), 268-repo `SOURCES.lock.json`, 62 live `site/` pages (+28 legacy redirects = 90 HTML; 315 `<audio>` players/site; 162 bundled WAVs total), and ZH PDF/UA-1 | Broken links or deep-link violations, non-monotonic tags/sub-tags, unlisted `real_voice` WAVs, stale PNG/site digests, autoplay, missing `/StructTreeRoot`, `/Formula`, `/ActualText`, `/LBody`, or XMP, CTM `< 0.74`, PDF `>= 50 MiB` |
| [`quality_check_en.py`](quality_check_en.py) | English and bilingual release gate (`--strict-deep-links` enabled by default; pass `--no-strict-deep-links` for diagnostics): 140 language bars (70 pairs), 26 EN chapters + 8 EN handbooks + 23 EN exercise workbooks, ZH-EN `\tag{c-k[a]}` (`441` unique IDs / `444` body formula `\tag`s) & exercise parity, 169 `figures_en/` PNGs, 92 `figures_en/svg/` SVGs, 62 live `site_en/` pages (+28 legacy redirects = 90 HTML; 315 `<audio>` players/site; 162 bundled WAVs total), and EN PDF/UA-1 | Stale language bars, stray CJK, unconverted `../figures/` links, broken links or deep-link violations, stale translation digests, missing `/Formula`/`/ActualText`/`/LBody`/XMP, or CTM `< 0.74` |
| [`run_portable_ci.py`](run_portable_ci.py) | Single cross-platform CI entrypoint chaining anchors, 140 language bars, strict ZH/EN style & English prose lints (default `--strict-fragments`, optional `--fail-on-soft-style`), intros/92 SVG pairs, 17 browser labs, 268-repo lockfile, `relocate_evidence_lines.py --check`, evidence/benchmark/bilingual/audio & Audio Pack v2/duplex/exercise audits, 169-figure/99-report checks, all zero-GPU suites, 18 audio `--check` suites, 896 unit tests across 86 suites, and both publication gates (default `--strict-deep-links`) | Halts on first non-zero exit code with step label and elapsed runtime; supports `--fail-on-soft-style` |

Additional CI-gated and standalone audit tools cover figure provenance, exercise verification, primary-source readings, benchmarks, bilingual review, and acoustic replay (tools marked **CI** run inside `run_portable_ci.py`):

| Script | Scope & Verification Role | Flags / Companion Modules |
|---|---|---|
| [`figure_evidence.py`](figure_evidence.py) | **CI**: inspects bilingual figure source dependencies, 99 reports, PNG readability cues, and entry SVGs without redrawing | Default read-only check |
| [`check_exercise_catalog.py`](check_exercise_catalog.py), [`review_exercises.py`](review_exercises.py) | **CI** (catalog check) + standalone review: verifies all 342 catalog rows (338 textbook IDs + 4 CLI-only `E11-09–E11-12`, incl. merged cards) against both editions and builds bilingual reading lists with independent numeric/transfer checks | `check_exercise_catalog.py --run`; `review_exercises.py --verify` / `--transfer` / `--json` / `--id`; paired with [`exercise_numeric_checks.py`](exercise_numeric_checks.py) and [`exercise_transfer_checks.py`](exercise_transfer_checks.py) |
| [`review_evidence.py`](review_evidence.py), [`paper_readings.py`](paper_readings.py) | **CI** (`review_evidence.py --check`) + standalone verifier: joins pinned upstream sources, passage-level paper reading notes, and bilingual citation locations offline; `paper_readings.py` is a pure library module imported by `review_evidence.py`, `evidence_search.py`, and `stage_pages.py` | `review_evidence.py` flags: `--check`, `--upstream ID` |
| [`relocate_evidence_lines.py`](relocate_evidence_lines.py) | **CI** (`--check`) + evidence relocator: verifies `reading_sha256` / `text_sha256` content digests and atomically relocates line spans in `paper_readings.tsv` and `catalog_readings.tsv` plus validates `claim_readings.json` after upstream edits (fails safely on zero matches or ambiguous duplicates) | `--check`, `--dry-run`, `--apply`, `--backup` |
| [`benchmark_evidence.py`](benchmark_evidence.py), [`review_benchmark_cells.py`](review_benchmark_cells.py) | **CI**: compares frozen benchmark cells against the versioned source ledger and joins primary readings to follow-up reviews without ranking models | Default read-only check |
| [`bilingual_triage.py`](bilingual_triage.py), [`review_bilingual.py`](review_bilingual.py) | **CI** (triage) + editorial locator: routes bilingual review prompts and pairs sections, displays, and tables without treating lexical matches as sign-off | Default read-only check |
| [`audit_audio_inventory.py`](audit_audio_inventory.py), [`replay_duplex.py`](replay_duplex.py) | **CI**: generator-independent PCM16 inventory audit for the 18 real-audio masters + 9 LibriVox excerpts + 112 chapter contrastive WAVs (139 clips; the 23 dedicated Audio Pack v2 teaching WAVs are verified by `audit_audio_v2.py`, totaling 162 bundled WAVs); in-memory replay of Chapter 9 stereo duplex WAVs | `replay_duplex.py --check reports/replay_duplex.json` |
| [`audit_fact_preservation.py`](audit_fact_preservation.py) | **CI**: semantic fact-preservation, cross-file cutoff-date consistency, and Formula Diff Guard auditing 21 denylisted arXiv IDs and block-equation symbol/operator shifts | `--chapters`, `--baseline-ref`, `--mode check|report` |
| [`verify_phase2_conservation.py`](verify_phase2_conservation.py) | **CI**: chapter structural conservation verifier executed inside `run_portable_ci.py` in both `--mode migration` (verifying chapter-mapping conservation against approved deltas) and `--mode baseline` (verifying the locked structural baseline snapshot) | `--verify --mode baseline|migration` |
| [`verify_site_browser.mjs`](verify_site_browser.mjs) | Zero-dependency headless Chrome CDP site verifier (Node 22+): checks `serve_site.py` HTTP `206 Partial Content` / `416` / `403`, zero JS errors and zero external CDNs, zero horizontal overflow at `1440×900` and `1280×800`, SVG bounds/text-overlap, bare Markdown/angle-bracket leaks, and search modal behavior | `node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site_en/index.html` |
| [`learning_path.py`](learning_path.py), [`listening_panel.py`](listening_panel.py) | Standalone teaching helpers: replay the four orientation cases with feedback; prepare offline blinded listening folders or analyze fixed real-source contrastive WAV comparisons | Invoked on demand from CLI |

The [`tests/`](../tests/) directory organizes **86 `test_*.py` suites (896 unit tests)** into four layers (plus **4 workshop suites / 20 smoke tests: `6+3+5+6`** under [`workshops/`](../workshops/README_EN.md)):

| Test Layer | Suites | Representative Files & Scope |
|---|---:|---|
| Chapter, appendix & micro-toy kernel suites | 22 | Per-chapter suites (`ch00`–`ch19`), the combined appendix suite, and `test_toys_v2.py`, covering all pure-NumPy kernels, exercises, and 14 micro-toy contracts |
| Evidence, bilingual, exercise, audio & handbook revision suites | 37 | `test_revision_*.py`, `test_audio_pack_v2.py`, `test_audio_guide_freshness.py`, `test_exercise_pedagogy_cli.py`, `test_paper_readings.py`, `test_relocate_evidence_lines.py`, `test_benchmark_*.py`, `test_claim_evidence.py`, `test_exercise_numeric_checks.py`, `test_student_stubs.py`, `test_cli_runner.py`, `test_listening_panel.py`, `test_replay_duplex.py`, `test_learning_path.py`, and companions |
| Publication, site/PDF & adversarial quality-gate suites | 26 | `test_build_site_and_pdf.py`, `test_publication_regressions.py`, `test_v2_search_and_ecosystem.py`, `test_v2_ssot_and_lint.py`, `test_phase1a..5_*regressions.py`, `test_edition_contracts.py`, `test_pdf_comparison.py`, `test_pdf_math_preflight.py`, `test_release_record.py`, `test_quality_gates_adversarial.py`, `test_pedagogical_guardrails.py`, `test_toolchain_and_manifest.py`, `test_style_lint_thresholds.py`, `test_quant_style.py`, `test_followup_contracts.py`, `test_frontend_and_audio_tooling.py`, and companions |
| Workspace skills, layout auditor & Pages staging guard | 1 | `test_skills_and_layout_guards.py` (16 fast checks) |

<a id="rebuild-and-check"></a>

## Copy-Paste Commands: Read-Only Verification and Full Rebuild

### Read-Only Verification (Zero Disk Writes)

These commands never modify tracked files and can be run safely before commits or during audits:

```bash
.venv/bin/python scripts/chapter_anchors.py --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python scripts/site_data_bundle.py --check
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py --check
node assets/readme/lab/export-labs.mjs --check
node assets/readme/lab/check-labs-browser.mjs
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/review_exercises.py
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/sync_glossary.py --check
.venv/bin/python scripts/relocate_evidence_lines.py --check
.venv/bin/python scripts/style_lint.py --strict chapters codes/chapters/ch00/research codes/chapters/ch00/COVERAGE.md codes/chapters/ch00/THIRD_PARTY.md README.md scripts/README.md codes/chapters/README.md codes/chapters/ch00/upstream/README.md
.venv/bin/python scripts/style_lint.py --strict --en chapters_en codes/chapters/ch00/research_en codes/chapters/ch00/COVERAGE_EN.md codes/chapters/ch00/THIRD_PARTY_EN.md README_EN.md scripts/README_EN.md codes/chapters/README_EN.md codes/chapters/ch00/upstream/README_EN.md
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
# Optional: after starting local HTTP 206 server (serve_site.py --port 8877), run real-browser CDP site verification
node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site_en/index.html
```

### Full Deterministic Regeneration Sequence

After modifying audio generators, figure scripts, translation dictionaries, or source Markdown, rebuild downstream assets in order from the repository root:

```bash
# 1. Regenerate all 18 deterministic contrastive audio suites (112 WAVs; add --check to verify read-only, --guide for listening notes) and web waveform peaks
for m in ch00 ch02 ch03 ch04 ch05 ch06 ch07 ch08 ch09 ch10 ch11 ch12 ch13 ch15 ch16 ch17 ch18 ch19; do
  .venv/bin/python -m "codes.chapters.${m}.examples.generate_${m}_audio"
done
.venv/bin/python scripts/build_audio_peaks.py

# 2. Regenerate all 169 Chinese figures (plus 99 JSON reports) and 169 English figures
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/make_quant_part2.py
.venv/bin/python scripts/concept_part1.py
.venv/bin/python scripts/concept_part2.py
.venv/bin/python scripts/concept_part3.py
.venv/bin/python scripts/concept_part4.py
.venv/bin/python scripts/concept_part5.py
.venv/bin/python scripts/make_figures_en.py --strict-layout

# 3. Regenerate all 92 bilingual SVG pairs (45 pedagogical + 47 native architecture SVGs across 14 renderers via build_all.py + EN re-wrapper), 6 README SVGs, 151-term glossary, chapter anchors, and 140 bilingual bars
.venv/bin/python scripts/svg_kit/build_all.py
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py
.venv/bin/python scripts/generate_readme_svgs.py
.venv/bin/python scripts/sync_glossary.py --write
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py

# 4. Build both offline static websites (62 live HTML + 28 redirects = 90 HTML each) and tagged three-volume A4 PDFs (use fault-isolated dual-process parallel runs locally)
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
.venv/bin/python scripts/course_home/export_portable.py
.venv/bin/python scripts/course_home_en/export_portable.py
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 5. Execute the full portable CI verification gate and workshop smoke checks
.venv/bin/python scripts/run_portable_ci.py
.venv/bin/python scripts/omni_lab.py workshop smoke
```

> **Windows PowerShell Note**: Set `$env:PYTHONUTF8 = "1"` first to preserve UTF-8 byte parity, and replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`. For the 18-suite audio loop, run `foreach ($m in 'ch00','ch02','ch03','ch04','ch05','ch06','ch07','ch08','ch09','ch10','ch11','ch12','ch13','ch15','ch16','ch17','ch18','ch19') { .\.venv\Scripts\python.exe -m "codes.chapters.$m.examples.generate_${m}_audio" }`.

## Publication and Typesetting Acceptance Notes

- **PDF Flags and Intermediate Files**: Both `build_pdf.py` and `build_pdf_en.py` accept `--build-date YYYY-MM-DD` (pin cover date), `--fast` (draft build skipping PDF/UA tagging, verification, and lossless compression), `--html-only` (inspect intermediate HTML without printing), `--min-pages N` (minimum page gate), `--skip-if-unchanged` (cache-based skip when sources are unchanged), and internal `--stage-directory` (used by `build_pdf_both.py` for atomic parallel publishing). `dist/combined.html` and `dist/combined_en.html` are print intermediates and `dist/.publication.lock` is the atomic concurrent-publication lock file; all three are [`.gitignore`](../.gitignore)-excluded and never committed. Committed PDFs embed `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` so cross-day CI recomputes canonical HTML using each PDF's recorded date.
- **Anti-Shrink Scale Gate**: Body prose renders at `16 px` (Chinese) and `15.5 px` (English) with `MathJax_Math-Regular.woff` calibrating TeX `ex` metrics. Release gates inspect PDF text transformation matrices (nominal CSS-px-to-PDF-pt scale `0.75`) and fail below `0.74` to catch Chrome shrink-to-fit caused by overflowing tables or wide equations.
- **Overwide `<pre>` handling**: when a `<pre>` block (code, rule lines) exceeds the A4 text column, its font size is first reduced automatically (floor `9 px`); if it still does not fit at the floor, it wraps with `pre-wrap`. `scripts/pdf_wrap_audit.py` detects the leftover rule-line fragments of a broken line; the current six volumes show `0` hits.
- **Offline Formulas and Accessibility**: Combined PDFs draw formulas as offline MathJax 3.2.2 SVG paths annotated with non-empty SRE 4.0.6 English `ActualText` inside `/StructTreeRoot`. Any Chinese annotation inside a TeX expression must be registered in `englishLabels` inside [`pdf_math.js`](pdf_math.js), or printing halts; see [`vendor/mathjax-3.2.2/README_EN.md`](vendor/mathjax-3.2.2/README_EN.md) for full asset digests and assistive-technology boundaries.
- **Synchronized Rebuild Discipline**: Editing [`figure_en_translations.json`](figure_en_translations.json) requires a full `make_figures_en.py` run to update `TranslationTableDigest` across all 169 English PNGs. Editing any chapter or research handbook requires rebuilding the corresponding static website, and editing any chapter also requires rebuilding that language's PDF so embedded source digests remain valid.
