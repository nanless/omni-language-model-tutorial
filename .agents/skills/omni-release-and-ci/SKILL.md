---
name: omni-release-and-ci
description: >-
  Orchestrates the strict upstream-to-downstream rebuild sequence for static
  course sites, portable course intros, tagged PDF/UA-1 volumes, and the full
  release CI gate stack. Activate before cutting a release, rebuilding sites or
  PDFs, staging GitHub Pages, or running end-to-end verification.
---

# Omni Release & CI Runbook

Ground truth: **36** live HTML pages + **28** redirects per site (`site/`, `site_en/`), **86** language-bar docs, `edition_cutoff_date: "2026-12-25"`, **2** portable course intros, **2** tagged PDF/UA-1 volumes (`dist/omni-lm-tutorial.pdf` & `dist/omni-lm-tutorial-en.pdf`; hard limits `< 50 MiB`, `min_CTM >= 0.74`, clickable right-aligned TOC page numbers), and **79** unit test suites (tiered into 39 always-green Class A kernel/audio suites, 18 manifest-driven Class B suites, and 22 Phase B release-restored Class C suites).

> **Retired legacy locks**: byte-conservation snapshot checking (`verify_phase2_conservation.py`) and artificial volume floors (`min_equations: 520`, `EXPECTED_PDF_MIN_PAGES`, `EXPECTED_PDF_MIN_FORMULAS`) are retired in favor of semantic fact-preservation (`audit_fact_preservation.py` + Formula Diff Guard) and real browser CDP verification (`scripts/verify_site_browser.mjs`).

## 1. Strict Upstream-to-Downstream Rebuild Order

Never invert stages—downstream digests (`MANIFEST.json`, PNG `tEXt`, HTML assets, PDF `/SourceDigest` & `/HTMLInputSHA256`) depend strictly on upstream outputs:

1. **18 Audio Manifests** (if any audio script or `core/*.py` changed):
   ```bash
   for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
     mod="${s%.py}"; mod="${mod//\//.}"
     .venv/bin/python -m "$mod" && .venv/bin/python -m "$mod" --check
   done
   ```
2. **Anchors & 86 Language Bars** (if chapters/handbooks changed):
   ```bash
   .venv/bin/python scripts/chapter_anchors.py --write
   .venv/bin/python scripts/language_bars.py --check
   ```
3. **169 ZH + 169 EN Figures** (if plot scripts, `quant_style.py`, `book_manifest.json`, `SOURCES.lock.json`, snapshots, `core/*.py`, or `figure_en_translations.json` changed):
   ```bash
   .venv/bin/python scripts/make_quant_part1.py
   .venv/bin/python scripts/make_quant_part2.py
   for i in 1 2 3 4 5; do .venv/bin/python "scripts/concept_part${i}.py"; done
   .venv/bin/python scripts/make_figures_en.py --strict-layout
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
7. **Tagged PDF/UA-1 Volumes** (parallel ZH + EN; release date aligned to `edition_cutoff_date: "2026-12-25"`):
   ```bash
   .venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-25
   ```

## 2. Digest Invalidation Map & Release Traps

| Modified Paths | Invalidated Outputs |
|---|---|
| `scripts/vendor/mathjax-3.2.2/**` (EVERY non-dotfile, incl. `README*.md`), `scripts/publication_inputs.py`, `chapters{,_en}/*.md`, `figures{,_en}/*.png`, `scripts/book_manifest.json`, `scripts/build_site.py`, `scripts/build_markdown_helpers.py`, `scripts/inline_layout.js` | **BOTH `site{,_en}/` AND `dist/*.pdf`** |
| `scripts/build_pdf.py`, `scripts/build_pdf_en.py`, `scripts/pdf_optimize.py`, `scripts/pdf_input_identity.py`, `scripts/pdf_math.js` | **ONLY `dist/*.pdf`** (no site rebuild) |
| `scripts/build_site_en.py` | **ONLY `site_en/`** (no `site/` or PDF rebuild) |
| `codes/chapters/ch00/research{,_en}/*.md` (ALL 8 handbooks, incl. `research{,_en}/README.md` / `hb00`), `scripts/site_search.py`, `docs/glossary.md` | **ONLY `site{,_en}/`** (rebuilds top-bar pages + `search_index.js` & `site_search.js`; no PDF rebuild required) |
| `scripts/course_home{,_en}/{index.html,home.css,home.js}` | **BOTH `site{,_en}/` AND portable course intros (`assets/readme/course-intro{,-en}.html`)** checked by `export_portable.py --check` |
| `docs/*.md`, `README*.md`, `AGENTS*.md`, `COVERAGE*.md`, `THIRD_PARTY*.md`, `.agents/skills/*`, `.github/workflows/*` | **NEITHER** site NOR PDF digests |

- **NEVER pass `--fast` for a release PDF**: `--fast` is draft-only—it skips PDF/UA-1 tagging, deep CTM checks, and lossless `/Indexed` 8-bit optimization.
- **NEVER mutate inputs while `build_pdf_both.py` is running**: concurrent edits invalidate `/SourceDigest` and `/HTMLInputSHA256` and trigger publication-lock rollback or stale-digest CI failure.
- **Keep `dist/` clean & MathJax untouched**: only `dist/omni-lm-tutorial.pdf` and `dist/omni-lm-tutorial-en.pdf` belong in Git (never commit `dist/combined*.html`, `printed-*.pdf`, `validated-*.pdf`, or `draft-*.pdf`); keep `scripts/vendor/mathjax-3.2.2/` byte-identical and never drop stray files inside it.
- **PDF hard gates**: size `< 50 MiB`, `min_CTM >= 0.74`, `/DisplayDocTitle=true`, clickable right-aligned TOC page numbers (`validate_pdf_toc_page_numbers`, `632/632` H1/H2/H3 entries with embedded `/FontFile2` + `/ToUnicode` TrueType digits and `/Artifact /Layout` vector dotted leaders), zero narrow-column short-reference orphan wraps (`validate_pdf_no_orphan_wraps`), valid `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` (verified by `tests/test_phase5_pdf_regressions.py` + `scripts/quality_check{,_en}.py`).
- **Alphanumeric equation sub-tags & real-voice audio whitelist**: `build_site.py`, `quality_check{,_en}.py`, `review_bilingual.py`, and `check_exercise_catalog.py` accept alphanumeric equation sub-tags (`\tag{c-ka}`, `#eq-c-ka`) validated by `validate_monotonic_equation_tags` (`4-27 -> 4-27a -> 4-27b -> 4-28`); `quality_check.py` partitions WAV references into `codes/chapters/ch*/audio/*.wav` (strict 1:1) and `assets/audio/real_voice/*.wav` (whitelisted strictly against `assets/audio/real_voice/MANIFEST.json`, `> 44` bytes).
- **Portable home authoring**: edit `scripts/course_home{,_en}/{index.html,home.css,home.js}` and validate via `export_portable.py --check` (zero autoplay, valid `site/` links, zero EN CJK outside the `简体中文` switcher).
- **PDF regression diffing**: run `scripts/compare_pdf_editions.py` after changing `scripts/pdf_math.js` or `scripts/pdf_optimize.py`, and verify visual checklists in `docs/pdf-reading-check.md` and `docs/pdf-reading-check-en.md`.
- **Operational gotchas**: `scripts/run_portable_ci.py` skips `export-labs.mjs --check` locally if `node` is absent from `PATH` (hard-fails only when `CI` is set), so always run Tier 3 explicitly; `scripts/stage_pages.py` compiles 6 reader guides from `docs/*.md` (`glossary`, `learning-path`, `learning-path-en`, `audio-listening`, `evidence-review`, `replay-duplex`) and verifies every local `href`/`src`/`poster`/`meta refresh` URL and `#fragment` resolves inside the staged bundle; `scripts/release_record.py --create` opens its target with mode `"x"` and fails if the file already exists.

## 3. Full Release Gate Stack (`--profile zh-dev | full-release` & Browser CDP)

Run verification matching the active workflow profile (`zh-dev` during Phase A Chinese rewrites; `full-release` before bilingual release):

```bash
# 1. Master portable CI with explicit profile selection:
#    --profile zh-dev       : Phase A fast gate (ZH style_lint, fact preservation via audit_fact_preservation.py,
#                             G3/G7 hard checks, 57 Class A+B unit tests, skips EN 1:1 & PDF locks)
#    --profile full-release : Full bilingual gate (anchors, 86 language bars, ZH/EN style_lint --strict,
#                             portable course homes, README SVGs, export-labs --check, 268-repo lockfile,
#                             benchmark/bilingual/figure/duplex/audio/evidence/exercise gates, 99 reports,
#                             all 79 unit test suites, ZH/EN quality_check)
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile full-release

# 2. Semantic fact preservation & Formula Diff Guard (replaces retired byte-conservation snapshot lock)
#    Run audit_fact_preservation.py (under scripts/) to verify number+unit sets, citation keys, and formula parity.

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
.venv/bin/python scripts/release_record.py --create _pages /tmp/release_record.json
```
Verify `git status` shows zero stray scratch files (`_pages/`, `dist/combined*.html`, `dist/draft-*.pdf`) before committing.
