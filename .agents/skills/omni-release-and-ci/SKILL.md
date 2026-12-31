---
name: omni-release-and-ci
description: >-
  Orchestrates the strict upstream-to-downstream rebuild sequence for v3.0
  9-volume (Vol.0-Vol.8) bilingual static course sites, portable course intros,
  18 GitHub-Releases tagged PDF/UA-1 volumes (dist/PDF_MANIFEST.json plus
  scripts/download_pdfs.py), 73 flat 1-hop legacy redirects, 6 Wave-0
  fact/integrity guards (N-01..N-06), 3-profile CI (zh-dev / ci-headless /
  full-release), and the 21-file reports/ red line. Activate before cutting a
  release, rebuilding sites or PDFs, staging GitHub Pages, or running
  end-to-end verification. Do not use for authoring individual chapters,
  figures, kernels, or upstream lockfiles.
---

# Omni Release & CI Runbook

Ground truth & live SSOT pointers:
- **Live counts & manifest SSOT**: Always treat `schema/counts_ssot.json` (generated and verified by `scripts/sync_counts_ssot.py`) and `scripts/book_manifest.json` (`edition_cutoff_date: "2026-12-25"`, `v3_architecture.active = true`, `workflow_stage = "bilingual_release"`, `pdf_delivery_mode = "release-manifest"`, `pdf_release_tag = "v3.0.0"`, `quality_floors`, and 9-volume `Vol.0`–`Vol.8` definitions) as the canonical source of truth. The repository is in post-`v3.0.0` (S3) single-`main` bilingual maintenance mode (`zh_rewrite` / `--profile zh-dev` is an optional local temporary mode only).
- **Static course sites, redirects & deliverables**: Dual offline course sites (`site/`, `site_en/`, covering **44 + 44** chapters, **38 + 38** standalone pure-solution workbooks `ex01..ex38` + **16 + 16** capstones `exercises{,_en}/capstones.md`, **8 + 8** Layer-2 handbooks `HB-00`–`HB-07`, **1 + 1** extension page `docs/extensions/clinical-neuro-scientific-acoustics{,_EN}.md`, **4 + 4** Layer-4 `ecosystem/` boards, four workbenches `labs.html` / `architectures.html` [59 exhibits / 12 tracks via `schema/architectures_ssot.json` & `scripts/site_assets/architectures_app.js`] / `ecosystem.html` / `glossary.html`, full-text search, and **73** flat 1-hop legacy redirects in `scripts/legacy_redirects.json`), **77** runnable top-level `*.py` scripts under `scripts/` (excl. `__init__.py`), **2** portable course intros, **5** zero-GPU workshops (**28** smoke tests: `6+5+5+6+6`), and **1,082** unit tests under `tests/`. For per-domain asset breakdowns (figures/SVGs/paper figures, WAV/Opus/browser labs, kernels/toys/exercises, and upstream/benchmark specimens), defer to `schema/counts_ssot.json` and the domain skills ([`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md), [`omni-audio-lab-authoring`](../omni-audio-lab-authoring/SKILL.md), [`omni-exercises-and-kernels`](../omni-exercises-and-kernels/SKILL.md), [`omni-upstream-and-benchmarks`](../omni-upstream-and-benchmarks/SKILL.md)).
- **18 Manifest-Driven PDF/UA-1 Publications (`Vol.0`–`Vol.8`, 9 ZH + 9 EN)**: Volume topology, per-volume floors (`min_pages`, `min_formulas`, `min_lbody`, `min_ctm >= 0.74`, size caps), release tag (`pdf_release_tag = "v3.0.0"`), and delivery mode (`pdf_delivery_mode = "release-manifest"`) are read dynamically from `scripts/book_manifest.json` and tracked in `dist/PDF_MANIFEST.json` (`v3.0.0` measured total across all **18** volumes: **3,829 pages / 178.03 MiB**). All **18** tagged PDF/UA-1 volumes are distributed via GitHub Releases and fetched/verified on demand with `scripts/download_pdfs.py` rather than committing large PDF binaries to Git.
- **Default strict gates**: `scripts/quality_check{,_en}.py` enable `--strict-deep-links` (`default=True`) and `--pdf-mode {auto,local,release-manifest}` (`default="auto"`), with `scripts/quality_check_en.py:check_en_cross_language_links()` forbidding English prose from linking non-`_EN` Chinese pages; `scripts/prose_lint_en.py` enables `--strict-fragments` (`default=True`; pass `--no-strict-*` for audit-only diagnostics).

> **Active Wave-0 zero-hallucination guards (`N-01`..`N-06`) & floor contracts**:
> 1. `scripts/verify_arxiv_ids.py --check` (**Guard N-01**): Two-tier arXiv ID gateway scanning **239** files including `docs/*.md` (exempting `docs/maintainers/denylist-and-governance.md` and `docs/errata-*.md`)—hard-blocks **24** denylisted IDs (**21** in `scripts/book_manifest.json` + **3** R8) plus **6** retired acronyms, and requires all cited arXiv IDs to match `schema/arxiv_verified_allowlist.json` (**898** verified IDs; `--bootstrap` refreshes the allowlist).
> 2. `scripts/sync_counts_ssot.py --check` (**Guard N-02**): Recomputes unique-key repo counts from disk against `schema/counts_ssot.json`, validates `schema/datasets_benchmarks_ssot.json` (**269** active + `B46` tombstone) and `schema/exercise_registry_v3.json` (**420** active + **82** archived = **502** specs / **48** mapped student tasks: **46** active + **2** archived `E00-08`, `E20-10`), and enforces the exact **21-file** `reports/` red line (`--write` / `--bootstrap-registries` update schemas).
> 3. `scripts/audit_arithmetic_consistency.py --strict` (**Guard N-03**): Verifies Markdown table sum closures, SSOT count closures, audio header/manifest duration arithmetic, and `check_thinker_talker_ratios()` auto-recomputation (`Vol.1–5 >= 20.0:1`, measured `25.35:1` ZH / `23.60:1` EN; `Ch25–26 >= 95%`, measured `97.0%`; `Ch26 §26.5 <= 8%`).
> 4. `scripts/audit_paper_figures.py --strict` (**Guard N-04**): Audits all **87** third-party paper figures (**54** Tier-1 + **33** Tier-2) and license/attribution metadata in `figures/papers/MANIFEST.json`, enforcing bidirectional zero-orphan coverage (**87/87** across 88 ZH/EN chapters, zero unregistered disk images).
> 5. `scripts/audit_audio_real_bench.py` (**Guard N-05**): Audits all **120** real-world Opus benchmark clips (**20** shared-gain groups) against `assets/audio/real_bench/MANIFEST_REAL.json`, `assets/audio/real_bench/audio_peaks_opus.json`, forward zero-orphan coverage (**120/120** referenced by prose or browser tools), and isolation from `assets/audio/v2/MANIFEST_V2.json`.
> 6. `scripts/download_pdfs.py --check-manifest` (**Guard N-06**): Validates `dist/PDF_MANIFEST.json` schema and required fields offline across all **18** volumes; in `local` mode verifies exact local byte length and SHA-256, and in `release-manifest` mode supports `--verify-remote` (HTTP HEAD `200` + `Content-Length`) and on-demand verified downloads (`--all`, `--vol <key>`, `--lang {zh,en,both}`).
>
> Under active `v3_architecture`, `scripts/run_portable_ci.py` automatically **skips** the legacy 1.x `scripts/verify_phase2_conservation.py` gate—the **8** Phase 2 conservation JSONs under `reports/` are retained strictly as part of the 21-file archival ledger (do NOT run `verify_phase2_conservation.py` manually). Active release verification enforces manifest-driven per-volume PDF floors in `scripts/quality_check{,_en}.py`, semantic fact preservation (`scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check` + Formula Diff Guard), real browser CDP verification (`scripts/verify_site_browser.mjs`), and `scripts/book_manifest.json:quality_floors`.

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
2. **Anchors, Language Bars, v3 SSOT Schemas & Wave-0 Guards (N-01..N-03)** (if chapters/handbooks/exercises/registries changed):
   ```bash
   .venv/bin/python scripts/chapter_anchors.py --write
   .venv/bin/python scripts/language_bars.py --check
   .venv/bin/python scripts/sync_ssot_artifacts.py --check
   .venv/bin/python scripts/sync_counts_ssot.py --check
   .venv/bin/python scripts/verify_arxiv_ids.py --check
   .venv/bin/python scripts/audit_arithmetic_consistency.py --strict
   ```
3. **Bilingual PNG Figures (169 pairs), Bilingual SVGs (145 pairs) & Paper Figure Compliance (87 items)**:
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
5. **Static Course Sites** (`site/` + `site_en/`, incl. 73 1-hop legacy redirects):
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
7. **18 Tagged PDF/UA-1 Publications (`Vol.0`–`Vol.8`, 9 ZH + 9 EN) & `dist/PDF_MANIFEST.json`**:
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
| `scripts/vendor/mathjax-3.2.2/**` (EVERY non-dotfile, incl. `README*.md`), `scripts/publication_inputs.py`, `scripts/shared_content_render.py`, `figures{,_en}/*.png`, `figures{,_en}/svg/*.svg` (145 pairs generated by `scripts/svg_kit/*.py`, `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json`), `figures/papers/**`, `scripts/book_manifest.json`, `scripts/build_markdown_helpers.py`, `scripts/inline_layout.js` | **BOTH `site{,_en}/` AND all 18 manifest-configured PDF volumes (+ `dist/PDF_MANIFEST.json`)** |
| `chapters{,_en}/*.md` | **`site{,_en}/` + owning volume PDF(s)** defined in `scripts/book_manifest.json` (+ `schema/counts_ssot.json` if chapter count changes) |
| `codes/chapters/ch00/research{,_en}/*.md` (ALL 8 handbooks, incl. `research{,_en}/README.md` / `hb00`) | **`site{,_en}/` + `vol8_handbooks_workshops` PDF** |
| `exercises{,_en}/*.md` (38+38 pure-solution workbooks + `capstones.md`) | **`site{,_en}/` + `vol7_workbook_appendices` PDF** |
| `reports/snapshots/2026-12.json` | **`site{,_en}/` + manifest-configured PDF volumes + 5 quant figures** (`fig26/49/52/53/67` + EN twins; see [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6) |
| `scripts/build_pdf.py`, `scripts/build_pdf_en.py`, `scripts/pdf_optimize.py`, `scripts/pdf_input_identity.py`, `scripts/pdf_math.js` | **ONLY compiled PDFs & `dist/PDF_MANIFEST.json`** (no site rebuild) |
| `scripts/build_site_en.py` | **ONLY `site_en/`** (no `site/` or PDF rebuild) |
| `scripts/build_site.py`, `scripts/legacy_redirects.{json,py}`, `codes/chapters/ch00/SOURCES.lock.json`, `scripts/site_search.py`, `scripts/site_shell.py`, `scripts/site_data_bundle.py`, `scripts/site_assets/{glossary_app.js,ecosystem_app.js,architectures_app.js}`, `schema/symbols_ssot.json`, `schema/glossary_ssot.json`, `schema/architectures_ssot.json`, `schema/counts_ssot.json`, `dist/PDF_MANIFEST.json`, `assets/audio/v2/MANIFEST_V2.json`, `assets/audio/real_bench/MANIFEST_REAL.json`, `docs/glossary.md`, `ecosystem/*.md`, `docs/extensions/*.md` | **ONLY `site{,_en}/`** (rebuilds pages, 73 1-hop redirects, architectures/ecosystem/SSOT/Audio Pack v2/real-bench/PDF manifest metadata & refreshes `search_index.js` / `site_search.js`; `SOURCES.lock.json` also invalidates `fig68` and `schema/counts_ssot.json`; `schema/counts_ssot.json`, `assets/audio/real_bench/MANIFEST_REAL.json`, and `dist/PDF_MANIFEST.json` also trigger Wave-0 Guards `N-02`/`N-05`/`N-06` and `--pdf-mode release-manifest`) |
| `scripts/site_assets/{site.css,site.js,highlight.js}`, `scripts/build_audio_peaks.py`, `assets/audio/audio_peaks.json`, `assets/audio/real_bench/audio_peaks_opus.json`, `docs/beginner_qa.json` | **ONLY `site{,_en}/`** (**NOT** hashed into `site_source_digest`—always proactively re-run `scripts/build_site.py` + `scripts/build_site_en.py` and verify via `scripts/verify_site_browser.mjs`) |
| `schema/arxiv_verified_allowlist.json`, `schema/datasets_benchmarks_ssot.json`, `schema/exercise_registry_v3.json` | **Wave-0 fact/integrity guards (`N-01`/`N-02`)** (not hashed directly into `site_source_digest`; re-run corresponding guards and `scripts/run_portable_ci.py`; note `figures/papers/MANIFEST.json` is governed by the top `figures/papers/**` row + Guard `N-04`) |
| `scripts/course_home{,_en}/{index.html,home.css,home.js}` | **BOTH `site{,_en}/` AND portable course intros (`assets/readme/course-intro{,-en}.html`)** checked by `export_portable.py --check` |
| `docs/*.md` (excl. `docs/glossary.md` & `docs/extensions/*.md`), `README*.md`, `AGENTS*.md`, `codes/chapters/ch00/COVERAGE*.md`, `THIRD_PARTY.md`, `codes/chapters/ch00/THIRD_PARTY*.md`, `.agents/skills/*`, `.github/workflows/*` | **NEITHER** site NOR PDF digests |

- **`dist/PDF_MANIFEST.json` & `--pdf-mode {auto,local,release-manifest}` lifecycle**:
  - `dist/PDF_MANIFEST.json` is the single publication manifest describing all **18** volume entries (`Vol.0`–`Vol.8`, 9 ZH + 9 EN; `v3.0.0` measured total **3,829 pages / 178.03 MiB**, `pdf_release_tag = "v3.0.0"`: `id`, `slug`, `title`, `creator`, `file`, `path`, `lang`, `volume`, `role`, `bytes`, `sha256`, `pages`, `source_digest`, `html_input_sha256`, `build_date`, and immutable tag `release_url`—rejecting mutable `/releases/latest/download/` URLs) with atomic writes (`os.chmod(tmp_path, 0o644)`), deterministic `(volume_index, zh→en, id)` ordering, and active distribution mode (`mode: "release-manifest"`).
  - `--pdf-mode auto` (default in `scripts/quality_check{,_en}.py`): reads `pdf_delivery_mode` from `scripts/book_manifest.json` and dispatches to `release-manifest` or `local`.
  - `--pdf-mode local`: inspects local PDF binaries under `dist/` against manifest per-volume gates (pages, formulas, LBody, CTM `>= 0.74`, Kangxi radicals, PDF/UA-1 tags, `/SourceDigest`, `/HTMLInputSHA256`). Pass `--allow-baseline-pdf-digest-drift` ONLY when inspecting unmodified baseline PDFs whose bytes and SHA-256 match `dist/PDF_MANIFEST.json` exactly.
  - `--pdf-mode release-manifest` (default in `pdf_delivery_mode = "release-manifest"` and `--profile ci-headless`): validates `dist/PDF_MANIFEST.json` schema, 18-volume coverage, and SHA-256/byte or Release URL contracts without requiring large PDF binaries in Git. Use `scripts/download_pdfs.py --verify-remote` to verify live GitHub Releases HTTP `200` + `Content-Length`, and `scripts/download_pdfs.py --all` (or `--vol <key> --lang {zh,en,both}`) to fetch and SHA-256-verify PDFs on demand.
- **NEVER pass `--fast` for a release PDF**: `--fast` is draft-only—it skips PDF/UA-1 tagging, deep CTM checks, and lossless `/Indexed` 8-bit optimization.
- **Fatal `build_pdf_both.py` rollback trap & strict CI-only scope**: `scripts/build_pdf_both.py` stages both editions inside one temporary directory (`dist/.pair-*`) and destroys both if one fails. Local interactive release builds MUST launch `scripts/build_pdf.py` and `scripts/build_pdf_en.py` as two independent parallel processes (each acquires `dist/.publication.lock` to commit atomically); reserve `scripts/build_pdf_both.py` strictly for stateless CI workflows (`.github/workflows/candidate.yml`).
- **NEVER mutate inputs while PDF builds are running**: concurrent edits invalidate `/SourceDigest` and `/HTMLInputSHA256` and trigger publication-lock rollback or stale-digest CI failure.
- **No hardcoded PDF page counts in compiled chapter prose**: `chapters/*.md` and `chapters_en/*.md` compiled into PDFs MUST NOT hardcode exact current PDF page numbers.
- **Site-wide topbar, reading-depth, global content zoom & GitHub link contract (`scripts/site_shell.py`) + local `/docs/<stem>.html` preview**: `scripts/site_shell.py` renders **5** primary left-nav entries + **6** right-side topbar controls (reading mode, search, language switch, `class="topnav-zoom"` `- / 100% / +`, dark theme, and `class="topnav-github"` with `target="_blank" rel="noopener noreferrer"`), and `render_page_tools_bar()` renders the in-page **3-tier** reading depth capsule (`beginner` / `delta` / `full`, `.depth-pill`). Local previews via `scripts/serve_site.py` render `/docs/<stem>.html` on demand in memory from `docs/<stem>.md` (and `302`-redirect `/docs/<stem>.md` unless `?raw=1`) to match staged Pages output.
- **Global content zoom contract (`localStorage.omni_content_zoom`)**:
  - **9 steps (`70%`–`150%`, `10%` increments, default `100%`)** persisted in `localStorage.omni_content_zoom` (removed at `100%`).
  - **Scoped zoom targets**: On site pages, topbar `.topnav-zoom` scales ONLY `.main` (`html[data-content-zoom] .main { zoom: var(--omni-content-zoom, 1); }`, leaving topbar and sidebar unscaled). On standalone portable course intros (`scripts/course_home{,_en}/`), `.course-zoom` scales ONLY `body:not(.course-page) .course > :not(.course-header)` (site-hosted `index.html` carries `.course-page` and uses `.topnav-zoom`).
  - **Pre-paint anti-FOUC, shortcuts, cross-tab sync, print & math calibration**: `scripts/site_shell.py:_THEME_PREPAINT_JS` (and portable home pre-paint `<script>`) restores `data-content-zoom` and `--omni-content-zoom` before first paint; keyboard shortcuts `Alt+-` / `Alt+=` / `Alt+0` step/reset zoom; `storage` event listeners keep zoom synchronized across tabs; `@media print` forces `zoom: 1 !important` and hides `.topnav-zoom` / `.course-zoom`; `fitWideDisplayMath` calibrates coordinates via `getZoomScaleForEl` and triggers `redrawAllWaveforms()`. Enforced by `tests/test_frontend_and_audio_tooling.py:TestSiteJsAudioAndDepthGuards.test_global_content_zoom_topbar_css_prepaint_and_js_contract`.
- **Frontend runtime regression guardrails (`scripts/site_assets/site.js`, `site{,_en}/assets/v2_shell_enhancer.js`, `architectures.html`, portable course homes)**:
  - `scripts/site_assets/site.js` serializes MathJax startup/reflow via `mathReflowChain` + `watchMathStartup()` calling `window.fitWideDisplayMath()`; auto-opens collapsed ancestor `<details>` on `#hash` via `ensureArchiveOpenForTarget`; enforces mutually exclusive audio playback with deterministic fallback waveforms; enforces mutually exclusive topbar dropdowns + `Escape` dismissal; and wraps `localStorage` access plus print-mode `<details>` open/restore safely.
  - **Root click-capture & WebAudio `AudioParam` guards** (enforced by `tests/test_frontend_and_audio_tooling.py:TestSiteJsAudioAndDepthGuards`): NEVER bind reading-depth click listeners with bare `querySelectorAll("[data-reading-depth]")` (which matches `<html data-reading-depth="...">` and fires on every page click)—ALWAYS scope to `button[data-reading-depth], .depth-pill[data-reading-depth]`; `ensureGainNodeForAudio()` MUST expose the `AudioParam` (`gain: gainNode.gain`, NOT `GainNode` itself), and callers MUST feature-detect `typeof gn.gain.cancelScheduledValues === "function"` before scheduling gain with safe fallback to `audio.volume = 1`.
  - **Three-end `omni_progress_v1` compatibility, sidebar track filter & portable PDF manifest hydration**: `site.js` (`loadProgressState`/`saveProgressState`) stays bidirectionally compatible with `scripts/course_home{,_en}/home.js` (`track` & `completed` fields, no stale 12-station completion strings—guarded by `tests/test_frontend_and_audio_tooling.py:TestSiteJsAudioAndDepthGuards.test_site_js_progress_compat_and_no_stale_12_station_string`) and `v2_shell_enhancer.js` (emitted by `scripts/build_site{,_en}.py` into `site{,_en}/assets/v2_shell_enhancer.js`), which filters sidebar tracks against v3 `window.OMNI_SITE_TRACKS` keys (`zero_ramp` / `llm_builder` / `tech_lead` / `full_research`, matching `4/9/5/44` chapters with legacy alias normalization). `scripts/course_home{,_en}/export_portable.py` inlines `dist/PDF_MANIFEST.json` as `window.OMNI_PDF_MANIFEST` (zero-CJK sanitized for EN) so portable course intros render live 9-volume PDF cards offline.
  - **`architectures.html` 87/87 paper figures & 31/59 Config Diff linkage guards**: `tests/test_frontend_and_audio_tooling.py:TestSiteJsAudioAndDepthGuards.test_architectures_bundle_paper_figures_and_config_diff_linkage` verifies all **87/87** paper figures resolve on disk with non-empty `chapter_href`/`volume` and maintain live `config_specimens` Config Diff linkage across **31/59** architecture exhibits, complemented by Node runtime checks in `tests/test_v3_fact_guards.py:test_architectures_app_source_and_node_runtime_contracts`.
- **macOS `PingFang SC`/`Songti SC` Kangxi radical corruption gate**: `scripts/build_pdf.py` MUST bridge HTML and embedded SVG CJK fonts to `STHeiti` during Chrome PDF export and reject any `U+2E80..U+2FDF` Kangxi radical codepoints.
- **Keep `dist/` clean, MathJax untouched & `reports/` exact 21-file red line**: `dist/PDF_MANIFEST.json` is tracked in Git; under `pdf_delivery_mode = "release-manifest"`, all 18 release PDFs live on GitHub Releases and are fetched via `scripts/download_pdfs.py` (never commit `dist/combined*.html`, `printed-*.pdf`, `validated-*.pdf`, or `draft-*.pdf`). Keep `scripts/vendor/mathjax-3.2.2/` byte-identical. Under `reports/`, keep ONLY the **13 core evidence ledgers** (including `reports/snapshots/2026-12.json`) + **8 Phase 2 conservation JSONs** = **21 files exact** (enforced by Guard N-02 `scripts/sync_counts_ssot.py --check`): NEVER write process review Markdown into `reports/`, and NEVER delete any of these 21 files.
- **PDF hard gates & mandatory rendered-image visual inspection**: Every manifest-defined volume must satisfy per-volume floors in `scripts/book_manifest.json` (`min_pages`, `min_formulas`, `min_lbody`, size cap `< 50 MiB` or volume-specific `max_bytes`, `min_CTM >= 0.74`), `/DisplayDocTitle=true`, clickable right-aligned TOC page numbers, zero narrow-column short-reference orphan wraps, and valid `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate`. After compiling release PDFs, render representative pages to PNG and visually inspect them (record only actually rendered & viewed pages in `docs/pdf-reading-check{,-en}.md`).
- **Overwide `<pre>` handling & wrap audit**: `build_pdf.py` shrinks overwide `<pre>` blocks (`11.3 px` cap, `9 px` floor, then `pre-wrap`); `scripts/pdf_wrap_audit.py` (read-only) inspects broken rule-line fragments.
- **Portable home authoring & PDF diffing**: edit `scripts/course_home{,_en}/{index.html,home.css,home.js}` and validate via `export_portable.py --check`; run `scripts/compare_pdf_editions.py` after changing `scripts/pdf_math.js` or `scripts/pdf_optimize.py`.
- **GitHub Actions runtime & `stage_pages.py` whitelist**: `.github/workflows/ci.yml`, `.github/workflows/pages.yml`, and `.github/workflows/candidate.yml` pin Node 24 native Actions with Python `3.13` and Node `22`. Headless CI runs `scripts/run_portable_ci.py --profile ci-headless`. `scripts/stage_pages.py` packages a strict whitelist—including `dist/PDF_MANIFEST.json`, `ecosystem/*.md`, `docs/extensions/*.md`, `docs/maintainers/denylist-and-governance.md`, `figures/papers/MANIFEST.json`, `figures/papers/**/*`, `assets/audio/audio_peaks.json`, `assets/audio/real_bench/MANIFEST_REAL.json`, `assets/audio/real_bench/audio_peaks_opus.json`, `assets/audio/real_bench/**/*.ogg`, `assets/audio/real_voice/downloaded/*.{wav,json}`, `assets/audio/v2/{hero,scenes}/*.wav`, `assets/audio/v2/MANIFEST_V2.json`, `assets/annotations/specimens/**/*`, `assets/configs/specimens/**/*`, `assets/eval_recipes/**/*`, `assets/readme/lab/lab_core.{css,js}`, `scripts/omni_lab.py`, `exercises{,_en}/*.md`, `codes/toys/`, `workshops/`, `schema/{symbols,glossary,architectures,counts,datasets_benchmarks}_ssot.json`, `schema/arxiv_verified_allowlist.json`, `schema/exercise_registry_v3.json`, and 8 compiled `docs/*.html` guides—and verifies every local `href`/`src`/`poster`/`meta refresh` URL and `#fragment` resolves inside the staged bundle. `scripts/release_record.py _pages <record.json> --create` uses `"x"` mode and fails if target exists.

## 3. Full Release Gate Stack (`--profile zh-dev | ci-headless | full-release`, 8-Way Review & Browser CDP)

- **Multi-agent revision & blind-review convergence**: multi-module or book-wide revisions and audits default to **8 parallel independent subagents** with disjoint writable file scopes. After parallel edits complete, dispatch fresh read-only blind-review subagents for independent cross-verification and fix findings by severity until one consecutive blind-review round converges to **`0 P0 / 0 P1`** (clearing all actionable **`P2`** findings for major release sign-offs) and re-verify the newly built outputs.

Run verification matching the active workflow profile (the repository operates in post-`v3.0.0` / S3 single-`main` bilingual maintenance mode: `ci-headless` in GitHub Actions / manifest-only PDF verification and `full-release` before local bilingual release, with `zh-dev` / `zh_rewrite` retained only as an optional local temporary mode; `--profile auto` resolves from `scripts/book_manifest.json:workflow_stage`):

```bash
# 1. Master portable CI with explicit 3-tier profile selection (--list-steps / --dry-run previews the plan):
#    --profile zh-dev       : Fast Chinese-first gate (16 active steps: audit_fact_preservation.py, ALL 6
#                             Wave-0 fact guards N-01..N-06, ZH style_lint --strict, anchors/language_bars/glossary/
#                             SSOT sync, upstream lockfile, omni_lab.py doctor --audio, omni_lab.py workshop smoke,
#                             and evergreen unit test suites)
#    --profile ci-headless  : Headless CI bilingual gate (83 runnable steps, incl. omni_lab.py workshop smoke across
#                             all 5 workshops / 28 smoke tests: audit_fact_preservation.py, ALL 6 Wave-0 fact guards
#                             N-01..N-06, ZH/EN style_lint --strict, portable course homes, README/teaching/v3/EN SVGs,
#                             audio peaks/fade/site bundle/glossary/SSOT/Audio Pack v2/doctor --audio,
#                             prose_lint_en.py --strict across all 99 discovered EN files, export-labs --check,
#                             upstream lockfile, benchmark/bilingual/figure/duplex/audio/evidence/exercise gates,
#                             99 quant reports, canonical-font-gated audit_figure_layout.py, experiments/appendices/
#                             audio manifests, full unittest suite, and quality_check{,_en}.py --pdf-mode release-manifest)
#    --profile full-release : Complete local bilingual publication CI (83 runnable steps; same full stack + workshop
#                             smoke integration as ci-headless, forwarding --pdf-mode or manifest pdf_delivery_mode to
#                             quality_check{,_en}.py)
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/run_portable_ci.py --profile full-release
# Optional explicit PDF mode override ({auto,local,release-manifest}) or plan inspection:
.venv/bin/python scripts/run_portable_ci.py --profile full-release --pdf-mode local
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless --list-steps

# 2. Standalone Wave-0 zero-hallucination guards (N-01..N-06) — wired into ALL 3 CI profiles:
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict
.venv/bin/python scripts/audit_paper_figures.py --strict
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/download_pdfs.py --check-manifest

# 3. Mandatory supplements NOT covered (or needing explicit flags) in run_portable_ci.py:
#    - audit_fact_preservation.py: MUST pass --baseline-ref HEAD --mode check for number+unit & Formula Diff Guard.
#    - build_audio_pack_v2.py --check: byte/SHA-256 read-only check (CI only runs audit_audio_v2.py).
#    - omni_lab.py workshop smoke: runs all 5 zero-GPU workshops / 28 smoke tests (integrated into CI alongside
#      standalone verification; run explicitly whenever editing workshops or previewing with --list-steps).
#    - prose_lint_en.py: `--all-en` covers 98 EN Markdown files (omitting root `README_EN.md`); to match CI's full
#      99-file scope (`collect_prose_lint_en_targets`), explicitly append `README_EN.md` via `--files` as below.
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python scripts/prose_lint_en.py --strict --files chapters_en/*.md codes/chapters/ch00/research_en/*.md exercises_en/*.md ecosystem/*_EN.md docs/extensions/*_EN.md README_EN.md

# 4. Deep exercise field verification & independent transfer probes (v3 926 numeric + 40 groups / 155 transfer)
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer

# 5. Browser lab static/VM harness (Node 22+) & lab CDP smoke test (14 active tools + 4 redirect shells)
node assets/readme/lab/export-labs.mjs --check
node assets/readme/lab/check-labs-browser.mjs

# 6. Real browser full-site CDP acceptance (Node 22+ native fetch/WebSocket, zero npm deps):
#    Always pass --viewports 1440x900,1280x800,390x844 explicitly for full 3-viewport coverage.
#    Note: verify_site_browser.mjs checks the default 100% zoom state and does NOT auto-cycle
#    content-zoom steps; whenever editing content-zoom code (site_shell.py / site.css / site.js /
#    course_home{,_en}), manually verify multiple zoom levels (e.g., 70%, 100%, 150%) across all
#    three viewports (1440x900, 1280x800, 390x844) in a real browser.
.venv/bin/python scripts/serve_site.py --host 127.0.0.1 --port 8877 &
node scripts/verify_site_browser.mjs \
  --url http://127.0.0.1:8877/site/index.html \
  --viewports 1440x900,1280x800,390x844 \
  --pages 00_overview.html,00a_quickstart.html \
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
