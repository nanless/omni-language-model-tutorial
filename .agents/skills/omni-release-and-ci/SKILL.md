---
name: omni-release-and-ci
description: >-
  Orchestrates the strict upstream-to-downstream rebuild sequence for static
  course sites, portable course intros, tagged PDF/UA-1 volumes, and the full
  release CI gate stack. Activate before cutting a release, rebuilding sites or
  PDFs, staging GitHub Pages, or running end-to-end verification.
---

# Omni Release & CI Runbook

Ground truth: **33** live HTML pages + **14** redirects per site (`site/`, `site_en/`), **2** portable course intros, **2** tagged PDF/UA-1 volumes (`dist/omni-lm-tutorial.pdf` & `dist/omni-lm-tutorial-en.pdf`; hard limits `< 50 MiB`, `min_CTM >= 0.74`, `632/632` clickable right-aligned TOC page numbers), and **755** unit tests across **72** suites (including `tests/test_phase5_pdf_regressions.py`).

## 1. Strict Upstream-to-Downstream Rebuild Order

Never invert stages—downstream digests (`MANIFEST.json`, PNG `tEXt`, HTML assets, PDF `/SourceDigest` & `/HTMLInputSHA256`) depend strictly on upstream outputs:

1. **18 Audio Manifests** (if any audio script or `core/*.py` changed):
   ```bash
   for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
     mod="${s%.py}"; mod="${mod//\//.}"
     .venv/bin/python -m "$mod" && .venv/bin/python -m "$mod" --check
   done
   ```
2. **Anchors & 84 Language Bars** (if chapters/handbooks changed):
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
5. **Static Course Sites** (`site/` + `site_en/`, 33 live HTML + 14 redirects each):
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
7. **Tagged PDF/UA-1 Volumes** (parallel ZH + EN):
   ```bash
   .venv/bin/python scripts/build_pdf_both.py --build-date YYYY-MM-DD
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

## 3. Full Release Gate Stack

Run ALL four verification tiers after the downstream build completes:

```bash
# 1. Master portable CI (anchors, language bars, ZH/EN style_lint --strict hard gates + soft telemetry,
#    portable course homes, README SVGs, export-labs --check, 251-repo lockfile,
#    benchmark/bilingual/figure/duplex/audio/evidence/relocate_evidence_lines/exercise gates, 99 reports,
#    quickstart + ch00 + 19 experiments + 3 appendices + 18 audio --check,
#    unit tests, ZH/EN quality_check; pass --fail-on-soft-style for zero-soft-warning audit)
.venv/bin/python scripts/run_portable_ci.py

# 2. Deep exercise field verification & independent transfer probes
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer

# 3. Browser lab static/VM harness (Node 22+)
node assets/readme/lab/export-labs.mjs --check

# 4. Headless Chrome CDP integration check (24 muted offline runs across 6 labs)
node assets/readme/lab/check-labs-browser.mjs
```

## 4. Optional Staging & Release Provenance

When preparing a GitHub Pages deployment bundle or release snapshot:
```bash
.venv/bin/python scripts/stage_pages.py _pages
.venv/bin/python scripts/stage_pages.py --check _pages
.venv/bin/python scripts/release_record.py --create _pages /tmp/release_record.json
```
Verify `git status` shows zero stray scratch files (`_pages/`, `dist/combined*.html`, `dist/draft-*.pdf`) before committing.
