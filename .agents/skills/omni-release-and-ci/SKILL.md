---
name: omni-release-and-ci
description: >-
  Orchestrates the strict upstream-to-downstream rebuild sequence for static
  course sites, portable course intros, manifest-driven tagged PDF/UA-1 volumes,
  Wave-0 fact/integrity guards, and the full release CI gate stack. Activate
  before cutting a release, rebuilding sites or PDFs, staging GitHub Pages, or
  running end-to-end verification. Do not use for authoring individual chapters,
  figures, kernels, or upstream lockfiles.
---

# Omni Release & CI Runbook

Ground truth & live SSOT pointers:
- **Live counts & manifest SSOT**: Always treat `schema/counts_ssot.json` (generated and verified by `scripts/sync_counts_ssot.py`) and `scripts/book_manifest.json` (`edition_cutoff_date`, `workflow_stage`, `pdf_delivery_mode`, `quality_floors`, and volume definitions) as the canonical source of truth instead of hardcoding edition totals.
- **Static course sites & media assets**: Dual offline course sites (`site/`, `site_en/`, incl. `00_overview.html`, four workbenches `labs.html` / `architectures.html` [SSOT `schema/architectures_ssot.json`, `scripts/site_assets/architectures_app.js`] / `ecosystem.html` / `glossary.html`, standalone exercise workbooks, full-text search, and embedded `<audio>` players), bilingual language-bar docs, bilingual SVGs (`scripts/svg_kit/`, `scripts/make_svgs_en.py`), bundled WAVs (`assets/audio/audio_peaks.json`, `assets/audio/v2/MANIFEST_V2.json`) plus real-bench Opus audio (`assets/audio/real_bench/MANIFEST_REAL.json`, `assets/audio/real_bench/audio_peaks_opus.json`), third-party paper figures (`figures/papers/MANIFEST.json`), offline interactive browser tools (`assets/readme/lab/`), pure-NumPy micro-toys (`codes/toys/`), zero-GPU workshops (`workshops/`), **76** runnable top-level `*.py` scripts under `scripts/` (excl. `__init__.py`), **2** portable course intros, and unit test suites under `tests/`.
- **Manifest-driven multi-volume PDF/UA-1 publications**: Volume topology, per-volume floors (`min_pages`, `min_formulas`, `min_lbody`, `min_ctm >= 0.74`, size caps), and delivery mode (`pdf_delivery_mode`) are read dynamically from `scripts/book_manifest.json` and tracked in `dist/PDF_MANIFEST.json` (current v2 baseline defines 3 bilingual volumes + 2 compatible default volumes; v3 architecture in `scripts/book_manifest.json` defines `Vol.0`–`Vol.8` for GitHub Releases distribution—do NOT hardcode a fixed 3-volume layout or legacy `dist/*.pdf` filenames in gates or scripts).
- **Default strict gates**: `scripts/quality_check{,_en}.py` enable `--strict-deep-links` (`default=True`) and `--pdf-mode {auto,local,release-manifest}` (`default="auto"`), and `scripts/prose_lint_en.py` enables `--strict-fragments` (`default=True`; pass `--no-strict-*` for audit-only diagnostics).

> **Active Wave-0 zero-hallucination guards (`N-01`..`N-06`) & floor contracts**:
> 1. `scripts/verify_arxiv_ids.py --check` (**Guard N-01**): Two-tier arXiv ID gateway—hard-blocks denylisted IDs in `scripts/book_manifest.json` and requires all cited arXiv IDs to match `schema/arxiv_verified_allowlist.json` (`--bootstrap` refreshes the allowlist).
> 2. `scripts/sync_counts_ssot.py --check` (**Guard N-02**): Recomputes unique-key repo counts from disk against `schema/counts_ssot.json`, validates `schema/datasets_benchmarks_ssot.json` and `schema/exercise_registry_v3.json`, and enforces the exact 21-file `reports/` red line (`--write` / `--bootstrap-registries` update schemas).
> 3. `scripts/audit_arithmetic_consistency.py --strict` (**Guard N-03**): Verifies Markdown table sum closures, SSOT count closures, and audio header/manifest duration arithmetic.
> 4. `scripts/audit_paper_figures.py --strict` (**Guard N-04**): Audits third-party paper figure compliance and metadata in `figures/papers/MANIFEST.json`.
> 5. `scripts/audit_audio_real_bench.py` (**Guard N-05**): Audits real-world Opus benchmark clips against `assets/audio/real_bench/MANIFEST_REAL.json`, `assets/audio/real_bench/audio_peaks_opus.json`, and isolation from `assets/audio/v2/MANIFEST_V2.json`.
> 6. `scripts/download_pdfs.py --check-manifest` (**Guard N-06**): Validates `dist/PDF_MANIFEST.json` schema and required fields offline; in `local` mode verifies exact local byte length and SHA-256, and in `release-manifest` mode supports `--verify-remote` (HTTP HEAD `200` + `Content-Length`) and on-demand verified downloads (`--all`, `--vol <key>`, `--lang {zh,en,both}`).
>
> Under active v2/v3 architecture in `scripts/book_manifest.json`, `scripts/run_portable_ci.py` automatically **skips** the legacy 1.x `scripts/verify_phase2_conservation.py` gate—the **8** Phase 2 conservation JSONs under `reports/` are retained strictly as part of the 21-file archival ledger (do NOT run `verify_phase2_conservation.py` manually). Active release verification enforces manifest-driven per-volume PDF floors in `scripts/quality_check{,_en}.py`, semantic fact preservation (`scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check` + Formula Diff Guard), real browser CDP verification (`scripts/verify_site_browser.mjs`), and `scripts/book_manifest.json:quality_floors`.

## 1. Strict Upstream-to-Downstream Rebuild Order

Never invert stages—downstream digests (`MANIFEST.json`, PNG `tEXt`, HTML assets, PDF `/SourceDigest` & `/HTMLInputSHA256`, `schema/counts_ssot.json`, `dist/PDF_MANIFEST.json`) depend strictly on upstream outputs:

1. **18 Audio Manifests, Audio Pack v2, Real-Bench Opus & Waveform Peaks** (if any audio script, `core/*.py`, or bundled WAV/Opus asset changed):
   ```bash
   for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
     mod="${s%.py}"; mod="${mod//\//.}"
     .venv/bin/python -m "$mod" && .venv/bin/python -m "$mod" --check
   done
   .venv/bin/python scripts/build_audio_pack_v2.py --check
   .venv/bin/python scripts/audit_audio_v2.py
   .venv/bin/python scripts/audit_audio_real_bench.py
   .venv/bin/python scripts/build_audio_peaks.py
   .venv/bin/python scripts/build_audio_peaks.py --check
   ```
2. **Anchors, Language Bars, v2/v3 SSOT Schemas & arXiv/Arithmetic Guards** (if chapters/handbooks/exercises/registries changed):
   ```bash
   .venv/bin/python scripts/chapter_anchors.py --write
   .venv/bin/python scripts/language_bars.py --check
   .venv/bin/python scripts/sync_ssot_artifacts.py --check
   .venv/bin/python scripts/sync_counts_ssot.py --check
   .venv/bin/python scripts/verify_arxiv_ids.py --check
   .venv/bin/python scripts/audit_arithmetic_consistency.py --strict
   ```
3. **Bilingual PNG Figures, Bilingual SVGs & Paper Figure Compliance** (if plot scripts, `quant_style.py`, `book_manifest.json`, `SOURCES.lock.json`, snapshots, `core/*.py`, `figure_en_translations.json`, `scripts/svg_kit/*.py`, `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json`, or `figures/papers/MANIFEST.json` changed):
   ```bash
   .venv/bin/python scripts/make_quant_part1.py
   .venv/bin/python scripts/make_quant_part2.py
   for i in 1 2 3 4 5; do .venv/bin/python "scripts/concept_part${i}.py"; done
   .venv/bin/python scripts/make_figures_en.py --strict-layout
   .venv/bin/python scripts/svg_kit/build_all.py
   .venv/bin/python scripts/svg_kit/build_all.py --check
   .venv/bin/python scripts/make_svgs_en.py
   .venv/bin/python scripts/make_svgs_en.py --check
   .venv/bin/python scripts/audit_paper_figures.py --strict
   ```
4. **6 README SVGs**:
   ```bash
   .venv/bin/python scripts/generate_readme_svgs.py
   .venv/bin/python scripts/generate_readme_svgs.py --check
   ```
5. **Static Course Sites** (`site/` + `site_en/`):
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
7. **Manifest-Driven Multi-Volume PDF/UA-1 Publications & `dist/PDF_MANIFEST.json`** (release date aligned to `edition_cutoff_date` in `scripts/book_manifest.json`, `--volume all` reads active volume definitions dynamically):
   ```bash
   # Local interactive release builds MUST use fault-isolated dual-process parallel rebuild
   # (each process commits independently through dist/.publication.lock; --fast is draft-only, never for releases).
   # Note: scripts/build_pdf_both.py is restricted to stateless CI workflows (e.g., .github/workflows/candidate.yml).
   .venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
   .venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
   wait
   # Refresh/verify dist/PDF_MANIFEST.json after any PDF rebuild or GitHub Release publication:
   .venv/bin/python scripts/download_pdfs.py --check-manifest
   ```

## 2. Digest Invalidation Map, `dist/PDF_MANIFEST.json` Lifecycle & Release Traps

| Modified Paths | Invalidated Outputs |
|---|---|
| `scripts/vendor/mathjax-3.2.2/**` (EVERY non-dotfile, incl. `README*.md`), `scripts/publication_inputs.py`, `scripts/shared_content_render.py`, `figures{,_en}/*.png`, `figures{,_en}/svg/*.svg` (generated by `scripts/svg_kit/*.py`, `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json`), `scripts/book_manifest.json`, `scripts/build_markdown_helpers.py`, `scripts/inline_layout.js` | **BOTH `site{,_en}/` AND all manifest-configured PDF volumes (+ `dist/PDF_MANIFEST.json`)** |
| `chapters{,_en}/*.md` | **`site{,_en}/` + owning volume PDF(s)** defined in `scripts/book_manifest.json` (+ `schema/counts_ssot.json` if chapter count changes) |
| `codes/chapters/ch00/research{,_en}/*.md` (ALL 8 handbooks, incl. `research{,_en}/README.md` / `hb00`) | **`site{,_en}/` + handbook volume PDF** defined in `scripts/book_manifest.json` |
| `exercises{,_en}/*.md` (standalone exercise workbooks) | **`site{,_en}/` + workbook volume PDF** defined in `scripts/book_manifest.json` |
| `reports/snapshots/2026-12.json` | **`site{,_en}/` + all manifest-configured PDF volumes + 5 quant figures** (`fig26/49/52/53/67` + EN twins; see [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6) |
| `scripts/build_pdf.py`, `scripts/build_pdf_en.py`, `scripts/pdf_optimize.py`, `scripts/pdf_input_identity.py`, `scripts/pdf_math.js` | **ONLY compiled PDFs & `dist/PDF_MANIFEST.json`** (no site rebuild) |
| `scripts/build_site_en.py` | **ONLY `site_en/`** (no `site/` or PDF rebuild) |
| `scripts/build_site.py`, `scripts/legacy_redirects.{json,py}`, `codes/chapters/ch00/SOURCES.lock.json`, `scripts/site_search.py`, `scripts/site_shell.py`, `scripts/site_data_bundle.py`, `scripts/site_assets/{glossary_app.js,ecosystem_app.js,architectures_app.js}`, `schema/symbols_ssot.json`, `schema/glossary_ssot.json`, `schema/architectures_ssot.json`, `assets/audio/v2/MANIFEST_V2.json`, `docs/glossary.md` | **ONLY `site{,_en}/`** (all hashed into `site_source_digest`; rebuilds pages/redirects/architectures/ecosystem/SSOT/Audio Pack v2 metadata & refreshes `search_index.js` / `site_search.js`; `SOURCES.lock.json` also invalidates `fig68` per [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6 and `schema/counts_ssot.json`) |
| `scripts/site_assets/{site.css,site.js,highlight.js}`, `scripts/build_audio_peaks.py`, `assets/audio/audio_peaks.json`, `docs/beginner_qa.json` | **ONLY `site{,_en}/`** (**NOT** hashed into `site_source_digest`, so editing them will not trip stale-digest checks—always proactively re-run `scripts/build_site.py` + `scripts/build_site_en.py` to refresh runtime assets and `search_index.js`, plus `scripts/sync_ssot_artifacts.py --check` / `scripts/build_audio_peaks.py --check` / `scripts/verify_site_browser.mjs`) |
| `schema/counts_ssot.json`, `schema/arxiv_verified_allowlist.json`, `schema/datasets_benchmarks_ssot.json`, `schema/exercise_registry_v3.json`, `figures/papers/MANIFEST.json`, `assets/audio/real_bench/MANIFEST_REAL.json`, `assets/audio/real_bench/audio_peaks_opus.json`, `dist/PDF_MANIFEST.json` | **Wave-0 fact/integrity guards (`N-01`..`N-06`) & `--pdf-mode release-manifest`** (re-run the corresponding guard scripts and `scripts/run_portable_ci.py`) |
| `scripts/course_home{,_en}/{index.html,home.css,home.js}` | **BOTH `site{,_en}/` AND portable course intros (`assets/readme/course-intro{,-en}.html`)** checked by `export_portable.py --check` |
| `docs/*.md` (excl. `docs/glossary.md`), `README*.md`, `AGENTS*.md`, `codes/chapters/ch00/COVERAGE*.md`, `THIRD_PARTY.md`, `codes/chapters/ch00/THIRD_PARTY*.md`, `.agents/skills/*`, `.github/workflows/*` | **NEITHER** site NOR PDF digests |

- **`dist/PDF_MANIFEST.json` & `--pdf-mode {auto,local,release-manifest}` lifecycle**:
  - `dist/PDF_MANIFEST.json` is the single publication manifest describing every active volume entry (`id`, `file`, `path`, `lang`, `volume`, `role`, `bytes`, `sha256`, `pages`, `source_digest`, `html_input_sha256`, `build_date`, and optional Release `url`) and its distribution mode (`mode: "local"` vs `mode: "release-manifest"`).
  - `--pdf-mode auto` (default in `scripts/quality_check{,_en}.py`): reads `pdf_delivery_mode` from `scripts/book_manifest.json` and dispatches to `local` or `release-manifest`.
  - `--pdf-mode local`: inspects local PDF binaries under `dist/` against manifest per-volume gates (pages, formulas, LBody, CTM, Kangxi radicals, PDF/UA-1 tags, `/SourceDigest`, `/HTMLInputSHA256`). Pass `--allow-baseline-pdf-digest-drift` ONLY when inspecting unmodified baseline PDFs whose bytes and SHA-256 match `dist/PDF_MANIFEST.json` exactly (provenance drift check is skipped while all structural/PDF-UA/CTM/Kangxi gates remain enforced).
  - `--pdf-mode release-manifest` (default under `scripts/run_portable_ci.py --profile ci-headless`): validates `dist/PDF_MANIFEST.json` schema, volume coverage, and SHA-256/byte or Release URL contracts without requiring large PDF binaries in a headless Git checkout. Use `scripts/download_pdfs.py --verify-remote` to verify live GitHub Releases HTTP `200` + `Content-Length`, and `scripts/download_pdfs.py --all` (or `--vol <key> --lang {zh,en,both}`) to fetch and SHA-256-verify PDFs on demand.
- **NEVER pass `--fast` for a release PDF**: `--fast` is draft-only—it skips PDF/UA-1 tagging, deep CTM checks, and lossless `/Indexed` 8-bit optimization.
- **Fatal `build_pdf_both.py` rollback trap & strict CI-only scope**: `scripts/build_pdf_both.py` stages both editions inside one temporary directory (`dist/.pair-*`) and only publishes when BOTH exit `0`. If one language fails, the temporary directory is deleted and the other language's already-completed PDF is destroyed. Local interactive release builds MUST always launch `scripts/build_pdf.py` and `scripts/build_pdf_en.py` as two independent parallel processes (each acquires `dist/.publication.lock` to commit atomically); reserve `scripts/build_pdf_both.py` strictly for stateless CI workflows (such as `.github/workflows/candidate.yml`).
- **NEVER mutate inputs while PDF builds are running**: concurrent edits invalidate `/SourceDigest` and `/HTMLInputSHA256` and trigger publication-lock rollback or stale-digest CI failure.
- **No hardcoded PDF page counts in compiled chapter prose**: `chapters/*.md` and `chapters_en/*.md` compiled into PDFs MUST NOT hardcode exact current PDF page numbers (page counts shift under layout adjustments; cite exact page counts only in release notes, README summaries, `dist/PDF_MANIFEST.json`, or the PDF's own generated TOC).
- **Site-wide topbar, reading-depth & GitHub link contract (`scripts/site_shell.py`) + local `/docs/<stem>.html` preview**: `scripts/site_shell.py` renders **5** primary left-nav entries (`首页`/`课程大纲`/`实验室`/`生态选型`/`术语问答`; EN: `Home`/`Syllabus`/`Labs`/`Ecosystem`/`Glossary`) + **4** right-side topbar controls (`搜索/提问 /` | `EN`/`ZH` | `暗黑`/`Dark` | `GitHub` `class="topnav-github"` with `target="_blank" rel="noopener noreferrer"`), while `render_page_tools_bar()` renders the in-page **3-tier** reading depth capsule (`beginner` / `delta` / `full`, `.depth-pill`, persisted in `omni_progress_v1.readingDepth` with backward compatibility for `localStorage['omni_tutorial_beginner']`). Keep the GitHub repository entry link (`https://github.com/nanless/omni-language-model-tutorial`, `target="_blank" rel="noopener noreferrer"`) synchronized across the topbar, both bilingual home pages (`scripts/course_home{,_en}/index.html` & `assets/readme/course-intro{,-en}.html`), all 8 compiled `docs/*.html` guides, the Pages root portal `index.html` generated by `scripts/stage_pages.py`, both PDF covers (`scripts/build_pdf{,_en}.py`), and all interactive browser tools (`assets/readme/lab/`). Local previews via `scripts/serve_site.py` render `/docs/<stem>.html` on demand in memory from `docs/<stem>.md` (and `302`-redirect registered `/docs/<stem>.md` requests to `/docs/<stem>.html` unless `?raw=1` is passed) to match the staged Pages output; `tests/test_frontend_and_audio_tooling.py` verifies `serve_site.py`, `site_data_bundle.py`, `site_shell.py` (including the 5 left-nav entries, 4 right-side topbar controls with `topnav-github`, and 3-tier `.depth-pill` bar), `build_audio_peaks.py`, `apply_real_voice_fade.py`, and `make_svgs_en.py` offline in memory.
- **Frontend runtime regression guardrails (`scripts/site_assets/site.js`)**: `site.js` serializes MathJax startup and post-toggle/resize typesetting through a `mathReflowChain` promise queue + `watchMathStartup()`, calling `window.fitWideDisplayMath()` (including labeled-equation tag collision refinement) to prevent horizontal overflow; auto-opens collapsed ancestor `<details>` on `#hash` navigation via `ensureArchiveOpenForTarget` (`hashchange` + `toggle` scoped reflow); enforces mutually exclusive audio playback with deterministic fallback waveforms when `assets/audio/audio_peaks.json` is unavailable; enforces mutually exclusive topbar dropdowns + `Escape` dismissal and auto-dismisses glossary tooltips on scroll/Escape; displays a clear preference-saved toast when toggling Beginner mode on pages without collapsible proof/reading blocks; and wraps `localStorage` access plus print-mode `<details>` open/restore safely.
- **macOS `PingFang SC`/`Songti SC` Kangxi radical corruption gate**: on macOS, Chrome PDF export with `PingFang SC` or `Songti SC` corrupts `/ToUnicode` maps into Kangxi radicals (`U+2E80..U+2FDF`). `scripts/build_pdf.py` MUST bridge HTML and embedded SVG CJK fonts to `STHeiti` and enforce its hard radical-corruption check rejecting any `U+2E80..U+2FDF` codepoints.
- **Keep `dist/` clean, MathJax untouched & `reports/` 21-file red line**: `dist/PDF_MANIFEST.json` is always tracked in Git; when `pdf_delivery_mode` is `"local"`, `dist/` tracks only the manifest-listed release PDFs (never commit `dist/combined*.html`, `printed-*.pdf`, `validated-*.pdf`, or `draft-*.pdf`); once switched to `"release-manifest"` (GitHub Releases distribution), release PDFs live on GitHub Releases and are fetched via `scripts/download_pdfs.py` rather than committed to Git. Keep `scripts/vendor/mathjax-3.2.2/` byte-identical and never drop stray files inside it. Under `reports/`, keep ONLY the **13 core evidence ledgers** (including `reports/snapshots/2026-12.json`) + **8 Phase 2 conservation JSONs** (`reports/carbon_phase2_chapter_mapping_2026-12-21.json` and the 7 `reports/phase2_*.json` files — **21 files total**, enforced by Guard N-02 `scripts/sync_counts_ssot.py --check`): NEVER write process review Markdown into `reports/`, and NEVER delete any of these 21 files.
- **PDF hard gates & mandatory rendered-image visual inspection**: Every manifest-defined volume must satisfy its per-volume floors in `scripts/book_manifest.json` (`min_pages`, `min_formulas`, `min_lbody`, size cap `< 50 MiB` or volume-specific `max_bytes`, `min_CTM >= 0.74`), `/DisplayDocTitle=true`, clickable right-aligned TOC page numbers (`validate_pdf_toc_page_numbers`, with embedded `/FontFile2` + `/ToUnicode` TrueType digits and `/Artifact /Layout` vector dotted leaders), zero narrow-column short-reference orphan wraps (`validate_pdf_no_orphan_wraps`), and valid `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` (verified by `tests/test_phase5_pdf_regressions.py` + `scripts/quality_check{,_en}.py`). **Mandatory post-export PDF-to-image visual QA**: after compiling release PDFs, render representative pages (cover, TOC, dense math/table pages, SVG figures, CJK headings) to images and visually inspect them to verify zero global scale-factor anomalies, zero page clipping, zero broken SVGs, and zero CJK / Kangxi radical (`U+2E80–U+2FDF`) corruption before sign-off.
- **Overwide `<pre>` handling & wrap audit**: `build_pdf.py` shrinks a `<pre>` block that exceeds the A4 text column (font size capped at `11.3 px`, floor `9 px`); lines still too wide at the floor wrap under `pre-wrap`. `scripts/pdf_wrap_audit.py` (read-only, not wired into `quality_check`) detects the broken rule-line fragments such a wrap leaves. **Known open item**: on a few Ch. 7 §7.4.2 lines with inline math the right end sits against the text-column edge in the rendered image; it is not yet confirmed as a real overflow, so never report it as "zero clipping" until a reliable method (e.g. reading actual glyph right edges) settles it. Record only pages that were actually rendered to PNG and viewed in `docs/pdf-reading-check{,-en}.md`.
- **Equation sub-tags & `real_voice` whitelist**: `build_site.py`, `quality_check{,_en}.py`, `review_bilingual.py`, and `check_exercise_catalog.py` enforce the `\tag{c-ka}` monotonic sub-tag and `assets/audio/real_voice/MANIFEST.json` contracts—see [`omni-chapter-evidence-sync`](../omni-chapter-evidence-sync/SKILL.md) §5 and [`omni-audio-lab-authoring`](../omni-audio-lab-authoring/SKILL.md) §2 for full rules.
- **Portable home authoring**: edit `scripts/course_home{,_en}/{index.html,home.css,home.js}` and validate via `export_portable.py --check` (zero autoplay, valid `site/` links, zero EN CJK outside the `简体中文` switcher).
- **PDF regression diffing**: run `scripts/compare_pdf_editions.py` after changing `scripts/pdf_math.js` or `scripts/pdf_optimize.py`, and verify visual checklists in `docs/pdf-reading-check.md` and `docs/pdf-reading-check-en.md`.
- **GitHub Actions runtime & candidate pre-print guardrails**: `.github/workflows/ci.yml`, `.github/workflows/pages.yml`, and `.github/workflows/candidate.yml` pin Node 24 native Actions (`actions/checkout@v6`, `actions/setup-python@v6`, `actions/setup-node@v6`, `actions/configure-pages@v6`, `actions/upload-artifact@v6`, `actions/upload-pages-artifact@v5`, `actions/deploy-pages@v5`) with Python `3.13` and Node `22`. Headless CI runs `scripts/run_portable_ci.py --profile ci-headless` (validating `dist/PDF_MANIFEST.json` via `--pdf-mode release-manifest`). `.github/workflows/candidate.yml` runs a mandatory pre-print fast-check stage (fact preservation, anchors, language bars, `scripts/verify_pdf_math_preflight.py`, `quality_check.check_chapters` / `quality_check_en.check_chapters_en`, forbidden-term unit test, and headless Chrome `assets/readme/lab/check-labs-browser.mjs`) before invoking Chromium PDF compilation (`build_pdf_both.py --volume all --build-date ... --min-pages "$MIN_PAGES"` using dynamic `book_manifest.json` thresholds), then runs the full unmodified `scripts/run_portable_ci.py` gate stack.
- **Operational gotchas & `stage_pages.py` whitelist**: `scripts/run_portable_ci.py` skips `export-labs.mjs --check` locally if `node` is absent from `PATH` (hard-fails only when `CI` is set), so always run Tier 4 explicitly; `scripts/stage_pages.py` packages a strict whitelist—including `assets/audio/audio_peaks.json`, `assets/audio/real_voice/downloaded/*.{wav,json}`, `assets/audio/v2/{hero,scenes}/*.wav`, `assets/audio/v2/MANIFEST_V2.json`, `assets/readme/lab/lab_core.{css,js}`, `scripts/omni_lab.py`, `exercises{,_en}/*.md`, `codes/toys/`, `workshops/`, `schema/{symbols,glossary,architectures}_ssot.json`, and 8 compiled `docs/*.html` guides (`glossary`, `learning-path`, `learning-path-en`, `audio-listening`, `evidence-review`, `replay-duplex`, `source-authority`, `benchmark-sources`) wrapped with `enhance_tables()` and `THEME_INIT_SCRIPT` so both the 8 guides and root `index.html` inherit main-site dark theme & dark-mode button/card styling from `localStorage['omni_tutorial_theme']`—and verifies every local `href`/`src`/`poster`/`meta refresh` URL and `#fragment` resolves inside the staged bundle (NEVER author relative links in chapters or handbooks such as `codes/chapters/ch00/research{,_en}/README.md` pointing to unstaged directories outside this whitelist); `scripts/release_record.py _pages <record.json> --create` opens its target with mode `"x"` and fails if the file already exists.

## 3. Full Release Gate Stack (`--profile zh-dev | ci-headless | full-release`, 8-Way Review & Browser CDP)

- **Multi-agent revision & blind-review convergence**: multi-module or book-wide revisions and audits default to **8 parallel independent subagents** with disjoint writable file scopes. After parallel edits complete, dispatch fresh read-only blind-review subagents for independent cross-verification and fix findings by severity until one consecutive blind-review round converges to **`0 P0 / 0 P1`** (clearing all actionable **`P2`** findings for major release sign-offs) and re-verify the newly built outputs.

Run verification matching the active workflow profile (`zh-dev` during Chinese-first rewrites; `ci-headless` in GitHub Actions / manifest-only PDF verification; `full-release` before local bilingual release; `--profile auto` resolves from `scripts/book_manifest.json:workflow_stage`):

```bash
# 1. Master portable CI with explicit 3-tier profile selection (--list-steps / --dry-run previews the plan):
#    --profile zh-dev       : Fast Chinese-first gate (audit_fact_preservation.py, ALL 6 Wave-0 fact guards
#                             N-01..N-06, ZH style_lint --strict, anchors/language_bars/glossary/SSOT sync,
#                             upstream lockfile, omni_lab.py doctor --audio, and A+B evergreen unit test
#                             suites; skips review_evidence.py, untranslated EN prose lint & heavy local PDF locks)
#    --profile ci-headless  : Headless CI bilingual gate (audit_fact_preservation.py, ALL 6 Wave-0 fact guards
#                             N-01..N-06, ZH/EN style_lint --strict, portable course homes, README/teaching/EN SVGs,
#                             audio peaks/fade/site bundle/glossary/SSOT/Audio Pack v2/doctor --audio,
#                             prose_lint_en.py --strict across all discovered EN files, export-labs --check,
#                             upstream lockfile, benchmark/bilingual/figure/duplex/audio/evidence/exercise gates,
#                             99 quant reports, canonical-font-gated audit_figure_layout.py, experiments/appendices/
#                             audio manifests, full unittest suite, and quality_check{,_en}.py --pdf-mode release-manifest)
#    --profile full-release : Complete local bilingual publication CI (same full stack as ci-headless, forwarding
#                             --pdf-mode or manifest pdf_delivery_mode to quality_check{,_en}.py for local or
#                             release-manifest PDF verification; auto-skips legacy 1.x verify_phase2_conservation.py)
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/run_portable_ci.py --profile full-release
# Optional explicit PDF mode override ({auto,local,release-manifest}) or plan inspection:
.venv/bin/python scripts/run_portable_ci.py --profile full-release --pdf-mode local
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless --list-steps

# 2. Standalone Wave-0 zero-hallucination guards (N-01..N-06) — also wired into ALL 3 CI profiles:
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict
.venv/bin/python scripts/audit_paper_figures.py --strict
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/download_pdfs.py --check-manifest

# 3. Mandatory supplements NOT covered (or needing explicit flags) in run_portable_ci.py:
#    - audit_fact_preservation.py: MUST pass --baseline-ref HEAD --mode check (or --baseline-ref to run_portable_ci.py)
#      to enable per-chapter number+unit diffing and Formula Diff Guard.
#    - build_audio_pack_v2.py --check: byte/SHA-256 read-only check (CI only runs audit_audio_v2.py).
#    - omni_lab.py workshop smoke: runs all zero-GPU workshop smoke tests (not invoked by run_portable_ci.py).
#    - prose_lint_en.py: standalone full-scope check across EN files requires explicit --files.
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python scripts/prose_lint_en.py --strict --files chapters_en/*.md codes/chapters/ch00/research_en/*.md exercises_en/*.md README_EN.md

# 4. Deep exercise field verification & independent transfer probes (not run by run_portable_ci.py)
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer

# 5. Browser lab static/VM harness (Node 22+) & lab CDP smoke test
node assets/readme/lab/export-labs.mjs --check
node assets/readme/lab/check-labs-browser.mjs

# 6. Real browser full-site CDP acceptance (Node 22+ native fetch/WebSocket, zero npm deps):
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

When preparing a GitHub Pages deployment bundle, PDF manifest check, or release snapshot:
```bash
.venv/bin/python scripts/stage_pages.py _pages
.venv/bin/python scripts/stage_pages.py --check _pages
.venv/bin/python scripts/download_pdfs.py --check-manifest
.venv/bin/python scripts/release_record.py _pages /tmp/release_record.json --create
```
Verify `git status` shows zero stray scratch files (`_pages/`, `dist/combined*.html`, `dist/draft-*.pdf`) before committing.
