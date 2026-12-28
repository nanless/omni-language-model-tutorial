---
name: omni-release-and-ci
description: >-
  Orchestrates the strict upstream-to-downstream rebuild sequence for static
  course sites, portable course intros, tagged PDF/UA-1 volumes, and the full
  release CI gate stack. Activate before cutting a release, rebuilding sites or
  PDFs, staging GitHub Pages, or running end-to-end verification. Do not use
  for authoring individual chapters, figures, kernels, or upstream lockfiles.
---

# Omni Release & CI Runbook

Ground truth: **62** live HTML pages + **28** redirects = **90** HTML per site (`site/`, `site_en/`, incl. `00_overview.html`, four workbenches `labs.html` / `architectures.html` [SSOT `schema/architectures_ssot.json`, **59** exhibits / **12** tracks, `scripts/site_assets/architectures_app.js`] / 6-Tab `ecosystem.html` [268 repos + **88** D2 `extended_catalog` + **7** `regulations` + 28 API lifecycle notices + 29 license gotchas] / `glossary.html`, `ex00..ex22*.html`, 96-question search, and **315** `<audio>` players/site: 12 homepage + 269 chapters & appendices + 6 handbooks + 5 workbooks + 23 labs hub), **140** language-bar docs (**70** bilingual pairs), **92 + 92** bilingual SVGs (**45** pedagogical + **47** native architecture `svg_arch_*.svg`), **162** bundled WAVs (`assets/audio/audio_peaks.json`: `89.8 KiB`), **17** offline interactive browser tools (6 labs + 11 micro-simulators `sim01..19`), **14** `<120`-line micro-toys (`codes/toys/toy01..14`), **70** runnable top-level `*.py` scripts under `scripts/` (excl. `__init__.py`), `edition_cutoff_date: "2026-12-25"`, **2** portable course intros, tagged three-volume PDF/UA-1 publications (8 committed PDFs in `git ls-files dist/`: 6 three-volume editions `dist/omni-lm-tutorial-vol{1,2,3}.pdf` & `dist/omni-lm-tutorial-en-vol{1,2,3}.pdf` plus 2 compatible default volumes `dist/omni-lm-tutorial.pdf` & `dist/omni-lm-tutorial-en.pdf`; 2026-12-25 measured baseline [verified 2026-12-28]: ZH 3-volume total **1,002** pp / **48.61 MiB** (`49,776.6 KiB`) / **764** bookmarks / **8,952** formulas—Vol. I `449` pp / `27.00 MiB` / `430` bookmarks / `/Formula=4,128`, Vol. II `244` pp / `12.12 MiB` / `239` bookmarks / `/Formula=1,034`, Vol. III `309` pp / `9.49 MiB` / `95` bookmarks / `/Formula=3,790`; EN 3-volume total **1,056** pp / **41.23 MiB** (`42,223.9 KiB`) / **764** bookmarks / **8,897** formulas—Vol. I `481` pp / `23.56 MiB` / `430` bookmarks / `/Formula=4,094`, Vol. II `256` pp / `9.25 MiB` / `239` bookmarks / `/Formula=1,005`, Vol. III `319` pp / `8.42 MiB` / `95` bookmarks / `/Formula=3,798`, `min_CTM = 0.7500`; hard limits `< 50 MiB`, `min_CTM >= 0.74`, per-volume release floors: Vol. I / default `320` pp / `2500` formulas / `500` LBody, Vol. II `150` pp / `500` formulas / `200` LBody, Vol. III `180` pp / `2000` formulas / `250` LBody, built with `--volume all`), and **86** unit test suites / **896** test cases under `tests/` plus **4** workshops / **20** smoke tests (`6+3+5+6`) under `workshops/`. Default strict gates: `scripts/quality_check{,_en}.py` enable `--strict-deep-links` (`default=True`) and `scripts/prose_lint_en.py` enables `--strict-fragments` (`default=True`; pass `--no-strict-*` for audit-only diagnostics).

> **Active gates & floor contracts**: Under v2.0 (`v2_architecture` active in `scripts/book_manifest.json`), `scripts/run_portable_ci.py` automatically **skips** the legacy 1.x `scripts/verify_phase2_conservation.py` gate—the **8** Phase 2 conservation JSONs under `reports/` are retained strictly as part of the 21-file archival ledger (do NOT run `verify_phase2_conservation.py` on v2.0). Active release verification enforces per-volume PDF lower-bound constants in `scripts/quality_check{,_en}.py` (Vol. I / default: `EXPECTED_PDF_MIN_PAGES=320`, `EXPECTED_PDF_MIN_FORMULAS=2500`, `EXPECTED_PDF_MIN_LBODY=500`; Vol. II `vol2_frontiers_handbooks`: `150` pp / `500` formulas / `200` LBody; Vol. III `vol3_workbook_reference`: `180` pp / `2000` formulas / `250` LBody), semantic fact preservation (`scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check` + Formula Diff Guard), and real browser CDP verification (`scripts/verify_site_browser.mjs`); `min_equations: 420` (**441** single-numbered `\tag{c-k}` + 3 grouped Ch. 15 = **444** total chapter-prose `\tag` equations) and `min_bundled_audio_wavs: 162` in `scripts/book_manifest.json:quality_floors` are strictly enforced by `scripts/quality_check.py` and `scripts/quality_check_en.py`.

## 1. Strict Upstream-to-Downstream Rebuild Order

Never invert stages—downstream digests (`MANIFEST.json`, PNG `tEXt`, HTML assets, PDF `/SourceDigest` & `/HTMLInputSHA256`) depend strictly on upstream outputs:

1. **18 Audio Manifests, Audio Pack v2 & Waveform Peaks** (if any audio script, `core/*.py`, or bundled WAV changed):
   ```bash
   for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
     mod="${s%.py}"; mod="${mod//\//.}"
     .venv/bin/python -m "$mod" && .venv/bin/python -m "$mod" --check
   done
   .venv/bin/python scripts/build_audio_pack_v2.py --check
   .venv/bin/python scripts/audit_audio_v2.py
   .venv/bin/python scripts/build_audio_peaks.py
   .venv/bin/python scripts/build_audio_peaks.py --check
   ```
2. **Anchors, 140 Language Bars & v2 SSOT** (if chapters/handbooks/exercises changed):
   ```bash
   .venv/bin/python scripts/chapter_anchors.py --write
   .venv/bin/python scripts/language_bars.py --check
   .venv/bin/python scripts/sync_ssot_artifacts.py --check
   ```
3. **169 ZH + 169 EN Figures & 92 ZH + 92 EN Bilingual SVGs (45 Pedagogical + 47 Native Architecture)** (if plot scripts, `quant_style.py`, `book_manifest.json`, `SOURCES.lock.json`, snapshots, `core/*.py`, `figure_en_translations.json`, `scripts/svg_kit/*.py`, `scripts/make_svgs_en.py`, or `scripts/svg_en_translations.json` changed):
   ```bash
   .venv/bin/python scripts/make_quant_part1.py
   .venv/bin/python scripts/make_quant_part2.py
   for i in 1 2 3 4 5; do .venv/bin/python "scripts/concept_part${i}.py"; done
   .venv/bin/python scripts/make_figures_en.py --strict-layout
   .venv/bin/python scripts/svg_kit/build_all.py
   .venv/bin/python scripts/svg_kit/build_all.py --check
   .venv/bin/python scripts/make_svgs_en.py
   .venv/bin/python scripts/make_svgs_en.py --check
   ```
4. **6 README SVGs**:
   ```bash
   .venv/bin/python scripts/generate_readme_svgs.py
   .venv/bin/python scripts/generate_readme_svgs.py --check
   ```
5. **Static Course Sites** (`site/` + `site_en/`, 62 live HTML + 28 redirects = 90 HTML each):
   ```bash
   .venv/bin/python scripts/build_site.py
   .venv/bin/python scripts/build_site_en.py
   ```
6. **2 Portable Course Intros**:
   ```bash
   .venv/bin/python scripts/course_home/export_portable.py
   .venv/bin/python scripts/course_home_en/export_portable.py
   .venv/bin/python scripts/course_home/export_portable.py --check
   .venv/bin/python scripts/course_home_en/export_portable.py --check
   ```
7. **Tagged Three-Volume PDF/UA-1 Publications** (release date aligned to `edition_cutoff_date: "2026-12-25"`, `--volume all` with dynamic `book_manifest.json` per-volume gates):
   ```bash
   # Local interactive release builds MUST use fault-isolated dual-process parallel rebuild
   # (each process commits independently through dist/.publication.lock; --fast is draft-only, never for releases).
   # Note: scripts/build_pdf_both.py is restricted to stateless CI workflows (e.g., .github/workflows/candidate.yml).
   .venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
   .venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
   wait
   ```

## 2. Digest Invalidation Map & Release Traps

| Modified Paths | Invalidated Outputs |
|---|---|
| `scripts/vendor/mathjax-3.2.2/**` (EVERY non-dotfile, incl. `README*.md`), `scripts/publication_inputs.py`, `scripts/shared_content_render.py`, `figures{,_en}/*.png`, `figures{,_en}/svg/*.svg` (generated by `scripts/svg_kit/*.py`, `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json`), `scripts/book_manifest.json`, `scripts/build_markdown_helpers.py`, `scripts/inline_layout.js` | **BOTH `site{,_en}/` AND all 3 volumes of `dist/*.pdf`** |
| `chapters{,_en}/*.md` | **`site{,_en}/` + corresponding volume PDF** (Vol. I: `overview`, `quickstart`, `ch00`–`ch16`; Vol. II: `ch17`–`ch20`; Vol. III: `appendix_a`–`appendix_c`) |
| `codes/chapters/ch00/research{,_en}/*.md` (ALL 8 handbooks, incl. `research{,_en}/README.md` / `hb00`) | **`site{,_en}/` + Vol. II PDF** (`vol2_frontiers_handbooks`) |
| `exercises{,_en}/*.md` (23 + 23 standalone exercise workbooks) | **`site{,_en}/` + Vol. III PDF** (`vol3_workbook_reference`) |
| `reports/snapshots/2026-12.json` | **`site{,_en}/` + ALL 3 volumes of `dist/*.pdf` + 5 quant figures** (`fig26/49/52/53/67` + EN twins; see [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6) |
| `scripts/build_pdf.py`, `scripts/build_pdf_en.py`, `scripts/pdf_optimize.py`, `scripts/pdf_input_identity.py`, `scripts/pdf_math.js` | **ONLY `dist/*.pdf`** (no site rebuild) |
| `scripts/build_site_en.py` | **ONLY `site_en/`** (no `site/` or PDF rebuild) |
| `scripts/build_site.py`, `scripts/legacy_redirects.{json,py}`, `codes/chapters/ch00/SOURCES.lock.json`, `scripts/site_search.py`, `scripts/site_shell.py`, `scripts/site_data_bundle.py`, `scripts/site_assets/{glossary_app.js,ecosystem_app.js,architectures_app.js}`, `schema/symbols_ssot.json`, `schema/glossary_ssot.json`, `schema/architectures_ssot.json`, `assets/audio/v2/MANIFEST_V2.json`, `docs/glossary.md` | **ONLY `site{,_en}/`** (all hashed into `site_source_digest`; rebuilds pages/redirects/architectures/ecosystem/SSOT/Audio Pack v2 metadata & refreshes `search_index.js` / `site_search.js`; `SOURCES.lock.json` also invalidates `fig68` per [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6) |
| `scripts/site_assets/{site.css,site.js,highlight.js}`, `scripts/build_audio_peaks.py`, `assets/audio/audio_peaks.json`, `docs/beginner_qa.json` | **ONLY `site{,_en}/`** (**NOT** hashed into `site_source_digest`, so editing them will not trip stale-digest checks—always proactively re-run `scripts/build_site.py` + `scripts/build_site_en.py` to refresh runtime assets and `search_index.js`, plus `scripts/sync_ssot_artifacts.py --check` / `scripts/build_audio_peaks.py --check` / `scripts/verify_site_browser.mjs`) |
| `scripts/course_home{,_en}/{index.html,home.css,home.js}` | **BOTH `site{,_en}/` AND portable course intros (`assets/readme/course-intro{,-en}.html`)** checked by `export_portable.py --check` |
| `docs/*.md` (excl. `docs/glossary.md`), `README*.md`, `AGENTS*.md`, `codes/chapters/ch00/COVERAGE*.md`, `THIRD_PARTY.md`, `codes/chapters/ch00/THIRD_PARTY*.md`, `.agents/skills/*`, `.github/workflows/*` | **NEITHER** site NOR PDF digests |

- **NEVER pass `--fast` for a release PDF**: `--fast` is draft-only—it skips PDF/UA-1 tagging, deep CTM checks, and lossless `/Indexed` 8-bit optimization.
- **Fatal `build_pdf_both.py` rollback trap & strict CI-only scope**: `scripts/build_pdf_both.py` stages both editions inside one temporary directory (`dist/.pair-*`) and only publishes when BOTH exit `0`. If one language fails, the temporary directory is deleted and the other language's already-completed PDF is destroyed. Local interactive release builds MUST always launch `scripts/build_pdf.py` and `scripts/build_pdf_en.py` as two independent parallel processes (each acquires `dist/.publication.lock` to commit atomically); reserve `scripts/build_pdf_both.py` strictly for stateless CI workflows (such as `.github/workflows/candidate.yml`).
- **NEVER mutate inputs while PDF builds are running**: concurrent edits invalidate `/SourceDigest` and `/HTMLInputSHA256` and trigger publication-lock rollback or stale-digest CI failure.
- **No hardcoded PDF page counts in compiled chapter prose**: `chapters/*.md` and `chapters_en/*.md` compiled into PDFs MUST NOT hardcode exact current PDF page numbers (page counts shift under layout adjustments; cite exact page counts only in release notes, README summaries, or the PDF's own generated TOC).
- **Site-wide topbar, reading-depth & GitHub link contract (`scripts/site_shell.py`) + local `/docs/<stem>.html` preview**: `scripts/site_shell.py` renders **5** primary left-nav entries (`首页`/`课程大纲`/`实验室`/`生态选型`/`术语问答`; EN: `Home`/`Syllabus`/`Labs`/`Ecosystem`/`Glossary`) + **4** right-side topbar controls (`搜索/提问 /` | `EN`/`ZH` | `暗黑`/`Dark` | `GitHub` `class="topnav-github"` with `target="_blank" rel="noopener noreferrer"`), while `render_page_tools_bar()` renders the in-page **3-tier** reading depth capsule (`beginner` / `delta` / `full`, `.depth-pill`, persisted in `omni_progress_v1.readingDepth` with backward compatibility for `localStorage['omni_tutorial_beginner']`). Keep the GitHub repository entry link (`https://github.com/nanless/omni-language-model-tutorial`, `target="_blank" rel="noopener noreferrer"`) synchronized across the topbar, both bilingual home pages (`scripts/course_home{,_en}/index.html` & `assets/readme/course-intro{,-en}.html`), all 8 compiled `docs/*.html` guides, the Pages root portal `index.html` generated by `scripts/stage_pages.py`, both PDF covers (`scripts/build_pdf{,_en}.py`), and all 17 interactive browser tools (`assets/readme/lab/`). Local previews via `scripts/serve_site.py` render `/docs/<stem>.html` on demand in memory from `docs/<stem>.md` (and `302`-redirect registered `/docs/<stem>.md` requests to `/docs/<stem>.html` unless `?raw=1` is passed) to match the staged Pages output; `tests/test_frontend_and_audio_tooling.py` verifies `serve_site.py`, `site_data_bundle.py`, `site_shell.py` (including the 5 left-nav entries, 4 right-side topbar controls with `topnav-github`, and 3-tier `.depth-pill` bar), `build_audio_peaks.py`, `apply_real_voice_fade.py`, and `make_svgs_en.py` offline in memory.
- **Frontend runtime regression guardrails (`scripts/site_assets/site.js`)**: `site.js` serializes MathJax startup and post-toggle/resize typesetting through a `mathReflowChain` promise queue + `watchMathStartup()`, calling `window.fitWideDisplayMath()` (including labeled-equation tag collision refinement) to prevent horizontal overflow; auto-opens collapsed ancestor `<details>` on `#hash` navigation via `ensureArchiveOpenForTarget` (`hashchange` + `toggle` scoped reflow); enforces mutually exclusive audio playback with deterministic fallback waveforms when `assets/audio/audio_peaks.json` is unavailable; enforces mutually exclusive topbar dropdowns + `Escape` dismissal and auto-dismisses glossary tooltips on scroll/Escape; displays a clear preference-saved toast when toggling Beginner mode on pages without collapsible proof/reading blocks; and wraps `localStorage` access plus print-mode `<details>` open/restore safely.
- **macOS `PingFang SC`/`Songti SC` Kangxi radical corruption gate**: on macOS, Chrome PDF export with `PingFang SC` or `Songti SC` corrupts `/ToUnicode` maps into Kangxi radicals (`U+2E80..U+2FDF`). `scripts/build_pdf.py` MUST bridge HTML and embedded SVG CJK fonts to `STHeiti` and enforce its hard radical-corruption check rejecting any `U+2E80..U+2FDF` codepoints.
- **Keep `dist/` clean (8 tracked PDFs), MathJax untouched & `reports/` 21-file red line**: `git ls-files dist/` tracks exactly 8 release PDFs—the 6 three-volume editions (`dist/omni-lm-tutorial-vol{1,2,3}.pdf`, `dist/omni-lm-tutorial-en-vol{1,2,3}.pdf`) plus 2 compatible default volumes (`dist/omni-lm-tutorial.pdf`, `dist/omni-lm-tutorial-en.pdf`); never commit `dist/combined*.html`, `printed-*.pdf`, `validated-*.pdf`, or `draft-*.pdf`. Keep `scripts/vendor/mathjax-3.2.2/` byte-identical and never drop stray files inside it. Under `reports/`, keep ONLY the **13 core evidence ledgers** (including `reports/snapshots/2026-12.json`) + **8 Phase 2 conservation JSONs** (`reports/carbon_phase2_chapter_mapping_2026-12-21.json` and the 7 `reports/phase2_*.json` files — **21 files total**): NEVER write process review Markdown into `reports/`, and NEVER delete any of these 21 files.
- **PDF hard gates & mandatory rendered-image visual inspection (2026-12-25 three-volume baseline [verified 2026-12-28]: ZH `1,002` pp / `48.61 MiB` / `764` bookmarks / `8,952` formulas [Vol. I `449` pp / `27.00 MiB` / `/Formula=4,128`, Vol. II `244` pp / `12.12 MiB` / `/Formula=1,034`, Vol. III `309` pp / `9.49 MiB` / `/Formula=3,790`]; EN `1,056` pp / `41.23 MiB` / `764` bookmarks / `8,897` formulas [Vol. I `481` pp / `23.56 MiB` / `/Formula=4,094`, Vol. II `256` pp / `9.25 MiB` / `/Formula=1,005`, Vol. III `319` pp / `8.42 MiB` / `/Formula=3,798`], `min_CTM = 0.7500`)**: per-volume size `< 50 MiB`, `min_CTM >= 0.74`, per-volume release floors in `scripts/quality_check{,_en}.py` (Vol. I / default: `320` pp / `2500` formulas / `500` LBody; Vol. II `vol2_frontiers_handbooks`: `150` pp / `500` formulas / `200` LBody; Vol. III `vol3_workbook_reference`: `180` pp / `2000` formulas / `250` LBody), `/DisplayDocTitle=true`, clickable right-aligned TOC page numbers (`validate_pdf_toc_page_numbers`, conserved dynamically with authored headings across all 3 volumes: `430` Vol. I + `239` Vol. II + `95` Vol. III = `764` bookmarks, with embedded `/FontFile2` + `/ToUnicode` TrueType digits and `/Artifact /Layout` vector dotted leaders), zero narrow-column short-reference orphan wraps (`validate_pdf_no_orphan_wraps`), valid `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` (verified by `tests/test_phase5_pdf_regressions.py` + `scripts/quality_check{,_en}.py`). **Mandatory post-export PDF-to-image visual QA**: after compiling release PDFs, render representative pages (cover, TOC, dense math/table pages, SVG figures, CJK headings) to images and visually inspect them to verify zero global scale-factor anomalies, zero page clipping, zero broken SVGs, and zero CJK / Kangxi radical (`U+2E80–U+2FDF`) corruption before sign-off.
- **Overwide `<pre>` handling & wrap audit**: `build_pdf.py` shrinks a `<pre>` block that exceeds the A4 text column (font size capped at `11.3 px`, floor `9 px`); lines still too wide at the floor wrap under `pre-wrap`. `scripts/pdf_wrap_audit.py` (read-only, not wired into `quality_check`) detects the broken rule-line fragments such a wrap leaves; the current six volumes show `0` hits. **Known open item**: on a few Ch. 7 §7.4.2 lines with inline math the right end sits against the text-column edge in the rendered image; it is not yet confirmed as a real overflow, so never report it as "zero clipping" until a reliable method (e.g. reading actual glyph right edges) settles it. Record only pages that were actually rendered to PNG and viewed in `docs/pdf-reading-check{,-en}.md`.
- **Equation sub-tags & `real_voice` whitelist**: `build_site.py`, `quality_check{,_en}.py`, `review_bilingual.py`, and `check_exercise_catalog.py` enforce the `\tag{c-ka}` monotonic sub-tag and `assets/audio/real_voice/MANIFEST.json` contracts—see [`omni-chapter-evidence-sync`](../omni-chapter-evidence-sync/SKILL.md) §5 and [`omni-audio-lab-authoring`](../omni-audio-lab-authoring/SKILL.md) §2 for full rules.
- **Portable home authoring**: edit `scripts/course_home{,_en}/{index.html,home.css,home.js}` and validate via `export_portable.py --check` (zero autoplay, valid `site/` links, zero EN CJK outside the `简体中文` switcher).
- **PDF regression diffing**: run `scripts/compare_pdf_editions.py` after changing `scripts/pdf_math.js` or `scripts/pdf_optimize.py`, and verify visual checklists in `docs/pdf-reading-check.md` and `docs/pdf-reading-check-en.md`.
- **GitHub Actions runtime & candidate pre-print guardrails**: `.github/workflows/ci.yml`, `.github/workflows/pages.yml`, and `.github/workflows/candidate.yml` pin Node 24 native Actions (`actions/checkout@v6`, `actions/setup-python@v6`, `actions/setup-node@v6`, `actions/configure-pages@v6`, `actions/upload-artifact@v6`, `actions/upload-pages-artifact@v5`, `actions/deploy-pages@v5`) with Python `3.13` and Node `22`. `.github/workflows/candidate.yml` runs a mandatory pre-print fast-check stage (fact preservation, anchors, language bars, `scripts/verify_pdf_math_preflight.py`, `quality_check.check_chapters` / `quality_check_en.check_chapters_en`, forbidden-term unit test, and headless Chrome `assets/readme/lab/check-labs-browser.mjs`) before invoking Chromium PDF compilation (`build_pdf_both.py --volume all --build-date ... --min-pages "$MIN_PAGES"` using dynamic `book_manifest.json` thresholds), then runs the full unmodified `scripts/run_portable_ci.py` gate stack.
- **Operational gotchas & `stage_pages.py` whitelist**: `scripts/run_portable_ci.py` skips `export-labs.mjs --check` locally if `node` is absent from `PATH` (hard-fails only when `CI` is set), so always run Tier 3 explicitly; `scripts/stage_pages.py` packages a strict whitelist—including `assets/audio/audio_peaks.json`, `assets/audio/real_voice/downloaded/*.{wav,json}`, `assets/audio/v2/{hero,scenes}/*.wav`, `assets/audio/v2/MANIFEST_V2.json`, `assets/readme/lab/lab_core.{css,js}`, `scripts/omni_lab.py`, `exercises{,_en}/*.md`, `codes/toys/`, `workshops/`, `schema/{symbols,glossary,architectures}_ssot.json`, and 8 compiled `docs/*.html` guides (`glossary`, `learning-path`, `learning-path-en`, `audio-listening`, `evidence-review`, `replay-duplex`, `source-authority`, `benchmark-sources`) wrapped with `enhance_tables()` and `THEME_INIT_SCRIPT` so both the 8 guides and root `index.html` inherit main-site dark theme & dark-mode button/card styling from `localStorage['omni_tutorial_theme']`—and verifies every local `href`/`src`/`poster`/`meta refresh` URL and `#fragment` resolves inside the staged bundle (NEVER author relative links in chapters or handbooks such as `codes/chapters/ch00/research{,_en}/README.md` pointing to unstaged directories outside this whitelist); `scripts/release_record.py _pages <record.json> --create` opens its target with mode `"x"` and fails if the file already exists.

## 3. Full Release Gate Stack (`--profile zh-dev | full-release`, 8-Way Review & Browser CDP)

- **Multi-agent revision & blind-review convergence**: multi-module or book-wide revisions and audits default to **8 parallel independent subagents** with disjoint writable file scopes. After parallel edits complete, dispatch fresh read-only blind-review subagents for independent cross-verification and fix findings by severity until one consecutive blind-review round converges to **`0 P0 / 0 P1`** (clearing all actionable **`P2`** findings for major release sign-offs) and re-verify the newly built outputs.

Run verification matching the active workflow profile (`zh-dev` during Phase A Chinese rewrites; `full-release` before bilingual release):

```bash
# 1. Master portable CI with explicit profile selection:
#    --profile zh-dev       : Phase A fast gate (ZH style_lint, fact preservation via audit_fact_preservation.py,
#                             G3/G7 hard checks, 55 Class A+B evergreen unit test suites [86 - 31],
#                             skips EN 1:1 & PDF locks)
#    --profile full-release : Full bilingual gate (fact preservation, anchors, 140 language bars, ZH/EN style_lint
#                             --strict, portable course homes, README SVGs, svg_kit/build_all.py --check,
#                             make_svgs_en.py --check, build_audio_peaks.py --check, site_data_bundle.py --check,
#                             apply_real_voice_fade.py --check, sync_glossary.py --check, sync_ssot_artifacts.py --check,
#                             audit_audio_v2.py [does NOT run build_audio_pack_v2.py --check], prose_lint_en.py --strict
#                             --files across 59 EN files [default --strict-fragments; 26 chapters_en + 8 research_en +
#                             24 exercises_en + README_EN.md], export-labs --check [17 tools], 268-repo lockfile,
#                             benchmark/bilingual/figure/duplex/audio/evidence/exercise gates, 99 reports,
#                             audit_figure_layout.py --lang both --fail-on-error, auto-skips legacy 1.x
#                             verify_phase2_conservation.py under v2_architecture [8 Phase 2 JSONs retained as archival
#                             files only], all 86 unit test suites / 896 test cases under tests/ [does NOT run
#                             workshops/ 4 workshops / 20 smoke tests], ZH/EN quality_check [default --strict-deep-links])
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile full-release

# 2. Mandatory supplements NOT covered (or needing explicit flags) in run_portable_ci.py:
#    - audit_fact_preservation.py: MUST pass --baseline-ref HEAD --mode check to enable per-chapter
#      number+unit diffing and Formula Diff Guard (omitting --baseline-ref skips Section [C] baseline diffing).
#    - build_audio_pack_v2.py --check: byte/SHA-256 read-only check (CI only runs audit_audio_v2.py).
#    - omni_lab.py workshop smoke: runs all 4 workshops / 20 smoke tests (not invoked by run_portable_ci.py).
#    - prose_lint_en.py: standalone full-scope check across all 59 EN files requires explicit --files.
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python scripts/prose_lint_en.py --strict --files chapters_en/*.md codes/chapters/ch00/research_en/*.md exercises_en/*.md README_EN.md

# 3. Deep exercise field verification & independent transfer probes (not run by run_portable_ci.py)
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer

# 4. Browser lab static/VM harness (Node 22+) & lab CDP smoke test
node assets/readme/lab/export-labs.mjs --check
node assets/readme/lab/check-labs-browser.mjs

# 5. Real browser full-site CDP acceptance (Node 22+ native fetch/WebSocket, zero npm deps):
#    Start local HTTP 206 server via scripts/serve_site.py, then verify HTTP 206/416/403,
#    0 pageerror/console.error/HTTP>=400/external CDN, inline SVG getBBox(), zero raw Markdown/
#    swallowed angle brackets, button types, <details> anchor auto-open, and / or Cmd+K search.
#    NOTE: verify_site_browser.mjs defaults to 1440x900,1280x800 ONLY—explicitly pass
#    --viewports 1440x900,1280x800,390x844 for full 3-viewport coverage (and also test mobile
#    navigation drawer open/close whenever navigation chrome changes).
.venv/bin/python scripts/serve_site.py --host 127.0.0.1 --port 8877 &
node scripts/verify_site_browser.mjs \
  --url http://127.0.0.1:8877/site/index.html \
  --viewports 1440x900,1280x800,390x844 \
  --pages 00_math-foundations.html,00a_quickstart.html \
  --screenshots-dir /tmp/omni-cdp-shots
```

## 4. Optional Staging & Release Provenance

When preparing a GitHub Pages deployment bundle or release snapshot:
```bash
.venv/bin/python scripts/stage_pages.py _pages
.venv/bin/python scripts/stage_pages.py --check _pages
.venv/bin/python scripts/release_record.py _pages /tmp/release_record.json --create
```
Verify `git status` shows zero stray scratch files (`_pages/`, `dist/combined*.html`, `dist/draft-*.pdf`) before committing.
