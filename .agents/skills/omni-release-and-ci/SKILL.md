---
name: omni-release-and-ci
description: >-
  Orchestrates the strict upstream-to-downstream rebuild sequence for static
  course sites, portable course intros, tagged PDF/UA-1 volumes, and the full
  release CI gate stack. Activate before cutting a release, rebuilding sites or
  PDFs, staging GitHub Pages, or running end-to-end verification.
---

# Omni Release & CI Runbook

Ground truth: **36** live HTML pages + **28** redirects per site (`site/`, `site_en/`), **86** language-bar docs, `edition_cutoff_date: "2026-12-25"`, **2** portable course intros, **2** tagged PDF/UA-1 volumes (`dist/omni-lm-tutorial.pdf` & `dist/omni-lm-tutorial-en.pdf`; 2026-12-25 measured baseline: ZH **1,030** pages / **43.84 MiB**, EN **1,101** pages / **40.30 MiB**, **575** bookmarks each, `min_CTM = 0.7500`; hard limits `< 50 MiB`, `min_CTM >= 0.74`, release floor `pdf_min_pages: 950` via `--min-pages 950`, clickable right-aligned TOC page numbers), and **79** unit test suites / **820** test cases (tiered into **52** always-green Class A+B suites and **27** Phase B release-restored Class C suites).

> **Active gates & floor updates**: `scripts/verify_phase2_conservation.py` and the PDF lower-bound constants in `scripts/quality_check{,_en}.py` (`EXPECTED_PDF_MIN_PAGES=950` read from `scripts/book_manifest.json:quality_floors.pdf_min_pages` with `950` fallback, `EXPECTED_PDF_MIN_FORMULAS=10000`, `EXPECTED_PDF_MIN_LBODY=500`) remain **active** in current release verification alongside semantic fact-preservation (`scripts/audit_fact_preservation.py` + Formula Diff Guard) and real browser CDP verification (`scripts/verify_site_browser.mjs`); the legacy `min_equations: 520` display-block count floor was lowered to `min_equations: 200` in `scripts/book_manifest.json:quality_floors` and remains strictly enforced by `scripts/quality_check.py` and `scripts/quality_check_en.py`.

## 1. Strict Upstream-to-Downstream Rebuild Order

Never invert stages—downstream digests (`MANIFEST.json`, PNG `tEXt`, HTML assets, PDF `/SourceDigest` & `/HTMLInputSHA256`) depend strictly on upstream outputs:

1. **18 Audio Manifests & Waveform Peaks** (if any audio script, `core/*.py`, or bundled WAV changed):
   ```bash
   for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
     mod="${s%.py}"; mod="${mod//\//.}"
     .venv/bin/python -m "$mod" && .venv/bin/python -m "$mod" --check
   done
   .venv/bin/python scripts/build_audio_peaks.py
   .venv/bin/python scripts/build_audio_peaks.py --check
   ```
2. **Anchors & 86 Language Bars** (if chapters/handbooks changed):
   ```bash
   .venv/bin/python scripts/chapter_anchors.py --write
   .venv/bin/python scripts/language_bars.py --check
   ```
3. **169 ZH + 169 EN Figures & 39 ZH + 39 EN Pedagogical SVGs** (if plot scripts, `quant_style.py`, `book_manifest.json`, `SOURCES.lock.json`, snapshots, `core/*.py`, `figure_en_translations.json`, `scripts/svg_kit/*.py`, `scripts/make_svgs_en.py`, or `scripts/svg_en_translations.json` changed):
   ```bash
   .venv/bin/python scripts/make_quant_part1.py
   .venv/bin/python scripts/make_quant_part2.py
   for i in 1 2 3 4 5; do .venv/bin/python "scripts/concept_part${i}.py"; done
   .venv/bin/python scripts/make_figures_en.py --strict-layout
   for s in scripts/svg_kit/render_*.py; do .venv/bin/python "$s"; done
   .venv/bin/python scripts/make_svgs_en.py
   .venv/bin/python scripts/make_svgs_en.py --check
   ```
4. **6 README SVGs**:
   ```bash
   .venv/bin/python scripts/generate_readme_svgs.py
   .venv/bin/python scripts/generate_readme_svgs.py --check
   ```
5. **Static Course Sites** (`site/` + `site_en/`, 36 live HTML + 28 redirects each):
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
7. **Tagged PDF/UA-1 Volumes** (release date aligned to `edition_cutoff_date: "2026-12-25"`, release floor `--min-pages 950`):
   ```bash
   # Atomic pair build (CAUTION: if either language fails, build_pdf_both.py tears down its
   # shared staging directory and discards the other language's finished PDF):
   .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-25 --min-pages 950

   # Fault-isolated parallel rebuild (recommended when recovering or avoiding cross-language loss;
   # each process commits independently through dist/.publication.lock):
   .venv/bin/python scripts/build_pdf.py --build-date 2026-12-25 --min-pages 950 &
   .venv/bin/python scripts/build_pdf_en.py --build-date 2026-12-25 --min-pages 950 &
   wait
   ```

## 2. Digest Invalidation Map & Release Traps

| Modified Paths | Invalidated Outputs |
|---|---|
| `scripts/vendor/mathjax-3.2.2/**` (EVERY non-dotfile, incl. `README*.md`), `scripts/publication_inputs.py`, `scripts/shared_content_render.py`, `chapters{,_en}/*.md`, `figures{,_en}/*.png`, `figures{,_en}/svg/*.svg` (generated by `scripts/svg_kit/*.py`, `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json`), `scripts/book_manifest.json`, `scripts/build_markdown_helpers.py`, `scripts/inline_layout.js` | **BOTH `site{,_en}/` AND `dist/*.pdf`** |
| `scripts/build_pdf.py`, `scripts/build_pdf_en.py`, `scripts/pdf_optimize.py`, `scripts/pdf_input_identity.py`, `scripts/pdf_math.js` | **ONLY `dist/*.pdf`** (no site rebuild) |
| `scripts/build_site_en.py` | **ONLY `site_en/`** (no `site/` or PDF rebuild) |
| `scripts/build_site.py`, `scripts/legacy_redirects.{json,py}`, `codes/chapters/ch00/research{,_en}/*.md` (ALL 8 handbooks, incl. `research{,_en}/README.md` / `hb00`), `codes/chapters/ch00/SOURCES.lock.json`, `reports/snapshots/2026-12.json`, `scripts/site_search.py`, `scripts/site_shell.py`, `scripts/site_data_bundle.py`, `scripts/site_assets/*`, `scripts/build_audio_peaks.py`, `assets/audio/audio_peaks.json`, `docs/glossary.md` | **ONLY `site{,_en}/`** (rebuilds pages/redirects/ecosystem data, copies runtime `scripts/site_assets/*` & `assets/audio/audio_peaks.json` into `site{,_en}/assets/`, & refreshes `search_index.js` / `site_search.js`; no PDF rebuild required—note lockfile/snapshot changes also invalidate specific quant figures per [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6) |
| `scripts/course_home{,_en}/{index.html,home.css,home.js}` | **BOTH `site{,_en}/` AND portable course intros (`assets/readme/course-intro{,-en}.html`)** checked by `export_portable.py --check` |
| `docs/*.md`, `README*.md`, `AGENTS*.md`, `codes/chapters/ch00/COVERAGE*.md`, `THIRD_PARTY.md`, `codes/chapters/ch00/THIRD_PARTY*.md`, `.agents/skills/*`, `.github/workflows/*` | **NEITHER** site NOR PDF digests |

- **NEVER pass `--fast` for a release PDF**: `--fast` is draft-only—it skips PDF/UA-1 tagging, deep CTM checks, and lossless `/Indexed` 8-bit optimization.
- **Fatal `build_pdf_both.py` rollback trap**: `scripts/build_pdf_both.py` stages both editions inside one temporary directory (`dist/.pair-*`) and only publishes when BOTH exit `0`. If one language fails, the temporary directory is deleted and the other language's already-completed PDF is destroyed. Prefer launching `scripts/build_pdf.py` and `scripts/build_pdf_en.py` as two independent parallel processes (each acquires `dist/.publication.lock` to commit atomically) whenever single-edition fault isolation matters.
- **NEVER mutate inputs while PDF builds are running**: concurrent edits invalidate `/SourceDigest` and `/HTMLInputSHA256` and trigger publication-lock rollback or stale-digest CI failure.
- **macOS `PingFang SC`/`Songti SC` Kangxi radical corruption gate**: on macOS, Chrome PDF export with `PingFang SC` or `Songti SC` corrupts `/ToUnicode` maps into Kangxi radicals (`U+2E80..U+2FDF`). `scripts/build_pdf.py` MUST bridge HTML and embedded SVG CJK fonts to `STHeiti` and enforce its hard radical-corruption check rejecting any `U+2E80..U+2FDF` codepoints.
- **Keep `dist/` clean, MathJax untouched & `reports/` red line**: only `dist/omni-lm-tutorial.pdf` and `dist/omni-lm-tutorial-en.pdf` belong in Git (never commit `dist/combined*.html`, `printed-*.pdf`, `validated-*.pdf`, or `draft-*.pdf`); keep `scripts/vendor/mathjax-3.2.2/` byte-identical and never drop stray files inside it. Under `reports/`, process Markdown logs are cleared to zero—**NEVER delete `reports/carbon_phase2_chapter_mapping_2026-12-21.json` or any of the 7 `reports/phase2_*.json` ledgers**.
- **PDF hard gates (2026-12-25 baseline: ZH `1,030` pp / `43.84 MiB`, EN `1,101` pp / `40.30 MiB`, `575` bookmarks each, `min_CTM = 0.7500`)**: size `< 50 MiB`, `min_CTM >= 0.74`, release build floor `pdf_min_pages: 950` (`--min-pages 950`), `/DisplayDocTitle=true`, clickable right-aligned TOC page numbers (`validate_pdf_toc_page_numbers`, currently `575/575` H1/H2/H3 entries—conserved dynamically with authored chapter headings—with embedded `/FontFile2` + `/ToUnicode` TrueType digits and `/Artifact /Layout` vector dotted leaders), zero narrow-column short-reference orphan wraps (`validate_pdf_no_orphan_wraps`), valid `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` (verified by `tests/test_phase5_pdf_regressions.py` + `scripts/quality_check{,_en}.py`).
- **Equation sub-tags & `real_voice` whitelist**: `build_site.py`, `quality_check{,_en}.py`, `review_bilingual.py`, and `check_exercise_catalog.py` enforce the `\tag{c-ka}` monotonic sub-tag and `assets/audio/real_voice/MANIFEST.json` contracts—see [`omni-chapter-evidence-sync`](../omni-chapter-evidence-sync/SKILL.md) (Phase 3 Extensions) and [`omni-audio-lab-authoring`](../omni-audio-lab-authoring/SKILL.md) §2 for full rules.
- **Portable home authoring**: edit `scripts/course_home{,_en}/{index.html,home.css,home.js}` and validate via `export_portable.py --check` (zero autoplay, valid `site/` links, zero EN CJK outside the `简体中文` switcher).
- **PDF regression diffing**: run `scripts/compare_pdf_editions.py` after changing `scripts/pdf_math.js` or `scripts/pdf_optimize.py`, and verify visual checklists in `docs/pdf-reading-check.md` and `docs/pdf-reading-check-en.md`.
- **Operational gotchas & `stage_pages.py` whitelist**: `scripts/run_portable_ci.py` skips `export-labs.mjs --check` locally if `node` is absent from `PATH` (hard-fails only when `CI` is set), so always run Tier 3 explicitly; `scripts/stage_pages.py` packages a strict whitelist—including `assets/audio/audio_peaks.json`, `assets/audio/real_voice/downloaded/*.{wav,json}`, `assets/readme/lab/lab_core.{css,js}`, `scripts/omni_lab.py`, and 8 compiled `docs/*.html` guides (`glossary`, `learning-path`, `learning-path-en`, `audio-listening`, `evidence-review`, `replay-duplex`, `source-authority`, `benchmark-sources`)—and verifies every local `href`/`src`/`poster`/`meta refresh` URL and `#fragment` resolves inside the staged bundle (NEVER author relative links in chapters or handbooks such as `codes/chapters/ch00/research{,_en}/README.md` pointing to unstaged directories outside this whitelist); `scripts/release_record.py _pages <record.json> --create` opens its target with mode `"x"` and fails if the file already exists.

## 3. Full Release Gate Stack (`--profile zh-dev | full-release` & Browser CDP)

Run verification matching the active workflow profile (`zh-dev` during Phase A Chinese rewrites; `full-release` before bilingual release):

```bash
# 1. Master portable CI with explicit profile selection:
#    --profile zh-dev       : Phase A fast gate (ZH style_lint, fact preservation via audit_fact_preservation.py,
#                             G3/G7 hard checks, 52 Class A+B unit test suites, skips EN 1:1 & PDF locks)
#    --profile full-release : Full bilingual gate (anchors, 86 language bars, ZH/EN style_lint --strict,
#                             portable course homes, README SVGs, export-labs --check, 268-repo lockfile,
#                             benchmark/bilingual/figure/duplex/audio/evidence/exercise gates, 99 reports,
#                             all 79 unit test suites / 820 test cases, ZH/EN quality_check)
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile full-release

# 2. Semantic fact preservation, Formula Diff Guard & active conservation audit
#    Run scripts/audit_fact_preservation.py (number+unit sets, citation keys, Formula Diff Guard)
#    and scripts/verify_phase2_conservation.py when validating release conservation invariants.

# 3. Deep exercise field verification & independent transfer probes
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer

# 4. Browser lab static/VM harness (Node 22+) & lab CDP smoke test
node assets/readme/lab/export-labs.mjs --check
node assets/readme/lab/check-labs-browser.mjs

# 5. Real browser full-site CDP acceptance (Node 22+ native fetch/WebSocket, zero npm deps):
#    Start local HTTP 206 server via scripts/serve_site.py, then verify HTTP 206/416/403,
#    0 pageerror/console.error/HTTP>=400/external CDN, 1440x900 & 1280x800 zero overflow,
#    inline SVG getBBox(), zero raw Markdown/swallowed angle brackets, button types,
#    <details> anchor auto-open, and / or Cmd+K search modal.
.venv/bin/python scripts/serve_site.py --host 127.0.0.1 --port 8877 &
node scripts/verify_site_browser.mjs \
  --url http://127.0.0.1:8877/site/index.html \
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
